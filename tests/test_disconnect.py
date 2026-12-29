"""Test fail-fast behavior after a TCP disconnection.

The proxy drops both DATA frames at a chosen exchange ID. The two-node
test checks broadcast failure. The three-node chain also checks how
failure propagates to a neighbor outside the interrupted link.

Run: python -m pytest -v tests/test_disconnect.py
"""

import socket
import struct
import threading
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pytest

from conops import Network

BROADCAST_CUT_ID = 3
BROADCAST_TIMEOUT = 20.0
NEIGHBORWISE_CUT_ID = 2
NEIGHBORWISE_TIMEOUT = 25.0

NODE_IDS = ("1", "2", "3")
NEIGHBORS = {"1": ("2",), "2": ("1", "3"), "3": ("2",)}


def available_ports(count: int) -> list[int]:
    sockets = [socket.socket() for _ in range(count)]
    try:
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()


def recv_exact(sock: socket.socket, count: int) -> bytes:
    result = bytearray(count)
    view = memoryview(result)
    offset = 0
    while offset < count:
        size = sock.recv_into(view[offset:])
        if size == 0:
            raise EOFError("TCP connection closed before frame was complete")
        offset += size
    return bytes(result)


class FaultProxy:
    """TCP forwarding proxy that drops both DATA frames of one exchange."""

    def __init__(self, target_port: int, cut_id: int, timeout: float) -> None:
        self.target_port = target_port
        self.cut_id = cut_id
        self.timeout = timeout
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

    def __enter__(self) -> "FaultProxy":
        self._accept_thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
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

    def _is_cut_data(self, frame: bytes) -> bool:
        # DATA: type (u8) | exchange ID (u64 BE) |
        #       metadata length (u32 BE) | metadata | payload.
        return (
            len(frame) >= 13
            and frame[0] == 0
            and struct.unpack_from("!Q", frame, 1)[0] == self.cut_id
        )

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
                args=(client, server, "client->server", pair),
                daemon=True,
            ).start()

            threading.Thread(
                target=self._relay,
                args=(server, client, "server->client", pair),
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

                if not self._cut.is_set() and self._is_cut_data(frame):
                    with self._lock:
                        self._seen.add(direction)
                        if len(self._seen) == 2:
                            self._cut.set()

                    # Neither DATA frame is forwarded.
                    # Wait until both directions have been intercepted.
                    self._cut.wait(timeout=self.timeout)
                    return

                destination.sendall(prefix)
                destination.sendall(frame)

        except (OSError, EOFError):
            pass
        finally:
            self._close_pair(pair)


def broadcast_worker(node_id: str, endpoints: dict[str, str]) -> str:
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
        for k in range(BROADCAST_CUT_ID):
            state = np.array([int(node_id), k], dtype=np.int64)
            received = network.exchange(state, timeout=BROADCAST_TIMEOUT)

            assert set(received) == {peer_id}
            expected = np.array([int(peer_id), k], dtype=np.int64)
            np.testing.assert_array_equal(received[peer_id], expected)

        # The proxy drops both DATA frames and disconnects TCP.
        state = np.array([int(node_id), BROADCAST_CUT_ID], dtype=np.int64)

        with pytest.raises(RuntimeError, match=f"Peer {peer_id} disconnected"):
            network.exchange(state, timeout=BROADCAST_TIMEOUT)

        # A failed session must reject subsequent exchanges.
        with pytest.raises(RuntimeError):
            network.exchange(state, timeout=BROADCAST_TIMEOUT)

        return node_id

    finally:
        # Failed sessions must be closed without a FINISH handshake.
        network.close(timeout=0)


def test_disconnect() -> None:
    """Both peers must reject the interrupted broadcast and later exchanges."""
    node1_port, node2_port = available_ports(2)
    addr1 = f"tcp://127.0.0.1:{node1_port}"
    addr2 = f"tcp://127.0.0.1:{node2_port}"

    with FaultProxy(node2_port, BROADCAST_CUT_ID, BROADCAST_TIMEOUT) as proxy:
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
                executor.submit(broadcast_worker, "1", endpoints1),
                executor.submit(broadcast_worker, "2", endpoints2),
            ]
            results = [future.result(timeout=90) for future in futures]

        assert set(results) == {"1", "2"}
        assert proxy.did_cut, "The proxy did not drop DATA in both directions"


def make_data(sender: str, destination: str, step: int) -> np.ndarray:
    # The destination field makes an accidental broadcast detectable.
    return np.array([int(sender), int(destination), step], dtype=np.int64)


def neighborwise_worker(
    node_id: str,
    endpoints: dict[str, str],
) -> tuple[str, int]:
    neighbors = {peer: 0.5 for peer in NEIGHBORS[node_id]}

    # Static endpoints must cover only self + actual neighbors.
    local_endpoints = {peer: endpoints[peer] for peer in (node_id, *neighbors)}
    network = Network(node_id, neighbors, peer_endpoints=local_endpoints)

    try:
        network.start()
        network.wait_connected(timeout=20)

        # Node 1 may observe the failure one exchange later than nodes 2 and 3.
        for step in range(NEIGHBORWISE_CUT_ID + 2):
            to_neighbors = {peer: make_data(node_id, peer, step) for peer in neighbors}

            try:
                received = network.neighborwise_exchange(
                    to_neighbors,
                    timeout=NEIGHBORWISE_TIMEOUT,
                )

            except RuntimeError as exc:
                reason = str(exc)

                if node_id == "2":
                    assert "Peer 3 disconnected" in reason, reason

                elif node_id == "3":
                    assert "Peer 2 disconnected" in reason, reason

                else:
                    # The writer may close before its disconnect event
                    # is processed by the network worker.
                    assert "Peer 2 disconnected" in reason or (
                        "Cannot queue message to 2:" in reason and "closed" in reason
                    ), reason

                # A failed session must reject subsequent exchanges.
                with pytest.raises(RuntimeError):
                    network.neighborwise_exchange(
                        to_neighbors,
                        timeout=NEIGHBORWISE_TIMEOUT,
                    )

                return node_id, step

            assert set(received) == set(neighbors)

            for peer, actual in received.items():
                np.testing.assert_array_equal(
                    actual,
                    make_data(peer, node_id, step),
                )

        raise AssertionError(f"Node {node_id} did not fail after disconnection")

    finally:
        # Failed sessions must be closed without a FINISH handshake.
        network.close(timeout=0)


def test_neighborwise_disconnect() -> None:
    """A broken link between nodes 2 and 3 must also invalidate node 1."""
    ports = available_ports(len(NODE_IDS))
    endpoints = {node: f"tcp://127.0.0.1:{port}" for node, port in zip(NODE_IDS, ports)}

    with FaultProxy(ports[2], NEIGHBORWISE_CUT_ID, NEIGHBORWISE_TIMEOUT) as proxy:
        # Node 2 initiates the connection to node 3.
        # Only this connection is routed through the fault proxy.
        node2_endpoints = dict(endpoints)
        node2_endpoints["3"] = f"tcp://127.0.0.1:{proxy.port}"

        ctx = get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=len(NODE_IDS),
            mp_context=ctx,
        ) as pool:
            futures = [
                pool.submit(
                    neighborwise_worker,
                    node,
                    node2_endpoints if node == "2" else endpoints,
                )
                for node in NODE_IDS
            ]
            results = [future.result(timeout=90) for future in futures]

        failed_at = dict(results)

        assert set(failed_at) == set(NODE_IDS)
        assert proxy.did_cut, "The proxy did not drop DATA in both directions"

        # Both directly affected nodes must fail at the injected exchange.
        assert failed_at["2"] == NEIGHBORWISE_CUT_ID
        assert failed_at["3"] == NEIGHBORWISE_CUT_ID

        # Node 1 observes the failure indirectly through node 2.
        assert NEIGHBORWISE_CUT_ID - 1 <= failed_at["1"] <= NEIGHBORWISE_CUT_ID + 1
