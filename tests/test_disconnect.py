"""
Test ConOps fail-fast behavior after a TCP disconnection.

Two worker processes communicate through a local TCP proxy. At exchange ID 3,
the proxy drops both DATA frames and closes the TCP connection.

The current exchange must fail, and subsequent exchanges must be rejected.

Run: python -m pytest -v tests/test_disconnect.py
"""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import socket
import struct
import threading

import numpy as np
import pytest

from conops import Network

CUT_EXCHANGE = 3
EXCHANGE_TIMEOUT = 20.0


def available_ports() -> tuple[int, int]:
    """Pick two distinct local ports for the worker TCP listeners."""
    reservations = [socket.socket(), socket.socket()]
    try:
        for sock in reservations:
            sock.bind(("127.0.0.1", 0))
        return tuple(sock.getsockname()[1] for sock in reservations)
    finally:
        for sock in reservations:
            sock.close()


def recv_exact(sock: socket.socket, length: int) -> bytes:
    data = bytearray(length)
    view = memoryview(data)
    offset = 0
    while offset < length:
        count = sock.recv_into(view[offset:])
        if count == 0:
            raise EOFError("TCP connection closed")
        offset += count
    return bytes(data)


class FaultProxy:
    """TCP forwarding proxy that drops both DATA frames of one exchange."""

    def __init__(self, target_port: int, cut_exchange: int):
        self.target_port = target_port
        self.cut_exchange = cut_exchange
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen()
        self.listener.settimeout(0.2)
        self.port = self.listener.getsockname()[1]

        self._stop = threading.Event()
        self._cut = threading.Event()
        self._lock = threading.Lock()
        self._seen: set[str] = set()
        self._connections: list[tuple[socket.socket, socket.socket]] = []
        self._accept_thread = threading.Thread(target=self._accept, daemon=True)

    def __enter__(self):
        self._accept_thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop.set()
        self.listener.close()
        with self._lock:
            pairs = list(self._connections)
        for pair in pairs:
            self._close_pair(pair)
        self._accept_thread.join(timeout=2)

    @property
    def did_cut(self) -> bool:
        return self._cut.is_set()

    @staticmethod
    def _close_pair(pair: tuple[socket.socket, socket.socket]) -> None:
        for sock in pair:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                client, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return

            try:
                server = socket.create_connection(
                    ("127.0.0.1", self.target_port), timeout=5
                )
                client.settimeout(None)
                server.settimeout(None)
            except OSError:
                # The target node may not have started yet.
                client.close()
                continue

            pair = (client, server)
            with self._lock:
                if self._stop.is_set():
                    self._close_pair(pair)
                    return
                self._connections.append(pair)

            threading.Thread(
                target=self._relay,
                args=(client, server, "1->2", pair),
                daemon=True,
            ).start()

            threading.Thread(
                target=self._relay,
                args=(server, client, "2->1", pair),
                daemon=True,
            ).start()

    def _relay(
        self,
        source: socket.socket,
        destination: socket.socket,
        direction: str,
        pair: tuple[socket.socket, socket.socket],
    ) -> None:
        try:
            while not self._stop.is_set():
                prefix = recv_exact(source, 4)
                size = struct.unpack("!I", prefix)[0]
                frame = recv_exact(source, size)

                # DATA: type (u8) | exchange ID (u64 BE) |
                #       metadata length (u32 BE) | metadata | payload.
                target_data = (
                    not self._cut.is_set()
                    and len(frame) >= 13
                    and frame[0] == 0
                    and struct.unpack_from("!Q", frame, 1)[0] == self.cut_exchange
                )

                if target_data:
                    with self._lock:
                        self._seen.add(direction)
                        print(
                            f"[proxy] Intercepted exchange "
                            f"{self.cut_exchange} ({direction})",
                            flush=True,
                        )

                        if len(self._seen) == 2:
                            print(
                                "[proxy] Dropping both DATA frames "
                                "and disconnecting TCP",
                                flush=True,
                            )
                            self._cut.set()

                    # Neither DATA frame is forwarded.
                    # Wait until both directions have been intercepted.
                    self._cut.wait(timeout=EXCHANGE_TIMEOUT)
                    return

                destination.sendall(prefix)
                destination.sendall(frame)

        except (OSError, EOFError):
            pass
        finally:
            self._close_pair(pair)


def worker(node_id: str, endpoints: dict[str, str]) -> str:
    peer_id = "2" if node_id == "1" else "1"
    network = Network(
        node_id=node_id,
        neighbors={peer_id: 1.0},
        group_id="disconnect-smoke-test",
        peer_endpoints=endpoints,
    )

    try:
        network.start()
        network.wait_connected(timeout=20)

        # Exchanges before the injected fault must succeed.
        for k in range(CUT_EXCHANGE):
            state = np.array([int(node_id), k], dtype=np.int64)
            received = network.exchange(state, timeout=EXCHANGE_TIMEOUT)

            assert set(received) == {peer_id}
            expected = np.array([int(peer_id), k], dtype=np.int64)
            np.testing.assert_array_equal(received[peer_id], expected)

        # The proxy drops both DATA frames and disconnects TCP.
        state = np.array([int(node_id), CUT_EXCHANGE], dtype=np.int64)

        with pytest.raises(RuntimeError, match=f"Peer {peer_id} disconnected"):
            network.exchange(state, timeout=EXCHANGE_TIMEOUT)

        # A failed session must reject subsequent exchanges.
        with pytest.raises(RuntimeError):
            network.exchange(state, timeout=EXCHANGE_TIMEOUT)

        return node_id

    finally:
        # Failed sessions must be closed without a FINISH handshake.
        network.close(timeout=0)


def test_disconnect() -> None:
    node1_port, node2_port = available_ports()
    addr1 = f"tcp://127.0.0.1:{node1_port}"
    addr2 = f"tcp://127.0.0.1:{node2_port}"

    with FaultProxy(node2_port, CUT_EXCHANGE) as proxy:
        # Only node 1 actively connects (smaller ID).
        # Route that connection through the fault proxy.
        endpoints1 = {
            "1": addr1,
            "2": f"tcp://127.0.0.1:{proxy.port}",
        }
        endpoints2 = {
            "1": addr1,
            "2": addr2,
        }

        ctx = get_context("spawn")
        with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as executor:
            futures = [
                executor.submit(worker, "1", endpoints1),
                executor.submit(worker, "2", endpoints2),
            ]
            results = [future.result(timeout=90) for future in futures]

        assert set(results) == {"1", "2"}
        assert proxy.did_cut, "The proxy did not drop DATA in both directions"
