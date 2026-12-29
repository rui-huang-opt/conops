"""
Smoke tests for ConOps shutdown on persistent loopback connections.

Run: python -m pytest -v tests/test_graceful_close.py

Requires the ConOps extension built with maturin develop --release.

The multi-process tests deliberately add no barrier or fixed sleep:
each node closes immediately after its final exchange. The scripted
TCP peer separately checks that Rust graceful shutdown waits for
the peer's matching FINISH.
"""

import socket
import struct
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, TimeoutError
from multiprocessing import get_context

import numpy as np
import pytest

from conops import Network

NODES = ["1", "2", "3"]
NEIGHBORS = {"1": {"2": 0.5}, "2": {"1": 0.5, "3": 0.5}, "3": {"2": 0.5}}
N_EXCHANGES = 8
TIMEOUT = 15.0


def available_ports(n: int) -> list[int]:
    """Find available localhost TCP ports (released before child bind)."""
    sockets = [socket.socket() for _ in range(n)]
    try:
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()


def run_node(backend: str, node_id: str, endpoints: dict[str, str]) -> bool:
    neighbors = NEIGHBORS[node_id]
    local_endpoints = {peer: endpoints[peer] for peer in (node_id, *neighbors)}

    if backend == "Rust":
        network = Network(
            node_id=node_id,
            neighbors=tuple(neighbors),
            peer_endpoints=local_endpoints,
        )

        success = False
        try:
            network.start()
            network.wait_connected(timeout=TIMEOUT)

            for k in range(N_EXCHANGES):
                state = np.full(4096, 100 * int(node_id) + k, dtype=np.float64)
                received = network.exchange(state, timeout=TIMEOUT)

                assert set(received) == set(neighbors)
                for peer_id, value in received.items():
                    np.testing.assert_array_equal(
                        value,
                        np.full_like(state, 100 * int(peer_id) + k),
                    )

            success = True

        finally:
            # No inter-node synchronization before closing.
            network.close(timeout=10.0 if success else 0.0)

        return True

    if backend == "Legacy":
        from conops.legacy import Network as LegacyNetwork

        network = LegacyNetwork(
            node_id=node_id,
            neighbors=neighbors,
            peer_endpoints=local_endpoints,
        )

        try:
            for k in range(N_EXCHANGES):
                state = np.full(4096, 100 * int(node_id) + k, dtype=np.float64)
                received = network.exchange(state)

                assert set(received) == set(neighbors)
                for peer_id, value in received.items():
                    np.testing.assert_array_equal(
                        value,
                        np.full_like(state, 100 * int(peer_id) + k),
                    )

            return True

        finally:
            # LegacyNetwork does not use a FINISH handshake.
            network.close()

    raise ValueError(f"Unknown backend: {backend}")


def run_processes(backend: str) -> None:
    endpoints = {
        node_id: f"tcp://127.0.0.1:{port}"
        for node_id, port in zip(NODES, available_ports(len(NODES)))
    }

    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(NODES), mp_context=ctx) as executor:
        tasks = [
            executor.submit(run_node, backend, node_id, endpoints) for node_id in NODES
        ]
        assert all(task.result(timeout=90) for task in tasks)


def test_rust_close_after_exchange() -> None:
    run_processes("Rust")


def test_legacy_close_after_exchange() -> None:
    pytest.importorskip("zmq")
    pytest.importorskip("pyre")
    run_processes("Legacy")


def recv_exact(sock: socket.socket, n: int) -> bytes:
    data = bytearray(n)
    view = memoryview(data)
    offset = 0

    while offset < n:
        received = sock.recv_into(view[offset:])
        if received == 0:
            raise EOFError("TCP connection closed")
        offset += received

    return bytes(data)


def recv_frame(sock: socket.socket) -> bytes:
    size = struct.unpack("!I", recv_exact(sock, 4))[0]
    if size > 1024 * 1024:
        raise AssertionError(f"Unexpected TCP frame size: {size}")
    return recv_exact(sock, size)


def send_frame(sock: socket.socket, frame: bytes) -> None:
    sock.sendall(struct.pack("!I", len(frame)) + frame)


def test_rust_close_waits_for_finish() -> None:
    """Closing must wait for the peer's matching FINISH."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(TIMEOUT)

    port1 = available_ports(1)[0]
    port2 = listener.getsockname()[1]
    endpoints = {
        "1": f"tcp://127.0.0.1:{port1}",
        "2": f"tcp://127.0.0.1:{port2}",
    }

    got_local_finish = threading.Event()
    release_finish = threading.Event()

    def fake_peer() -> None:
        try:
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(TIMEOUT)

                assert recv_frame(conn) == b"HELLO4 0 1"
                send_frame(conn, b"HELLO4 0 2")

                # DATA: type | exchange ID | metadata length |
                #       metadata | payload.
                data = recv_frame(conn)
                assert len(data) >= 13
                assert data[0] == 0

                exchange_id = struct.unpack_from("!Q", data, 1)[0]
                assert exchange_id == 0

                meta_size = struct.unpack_from("!I", data, 9)[0]
                end_of_meta = 13 + meta_size
                assert end_of_meta <= len(data)

                # Reply using the same metadata and a different value.
                response = (
                    data[:end_of_meta] + np.array([222.0], dtype=np.float64).tobytes()
                )
                send_frame(conn, response)

                # One completed exchange: next_id == 1.
                finish = struct.pack("!BQ", 2, 1)

                assert recv_frame(conn) == finish
                got_local_finish.set()

                # Deliberately withhold the peer's FINISH.
                assert release_finish.wait(
                    TIMEOUT
                ), "Test did not release the withheld FINISH"

                send_frame(conn, finish)
                conn.shutdown(socket.SHUT_WR)

        finally:
            listener.close()

    network = Network(
        node_id="1",
        neighbors=("2",),
        peer_endpoints=endpoints,
    )

    close_future = None

    with ThreadPoolExecutor(max_workers=2) as executor:
        peer_future = executor.submit(fake_peer)

        try:
            network.start()
            network.wait_connected(timeout=TIMEOUT)

            received = network.exchange(np.array([111.0]), timeout=TIMEOUT)
            assert set(received) == {"2"}
            np.testing.assert_array_equal(received["2"], [222.0])

            close_future = executor.submit(network.close, timeout=10.0)

            assert got_local_finish.wait(TIMEOUT)

            # Closing must remain blocked until the peer sends FINISH.
            with pytest.raises(TimeoutError):
                close_future.result(timeout=0.2)

            assert not close_future.done()

            release_finish.set()
            close_future.result(timeout=TIMEOUT)

        finally:
            release_finish.set()

            if close_future is None:
                network.close(timeout=0)

        peer_future.result(timeout=TIMEOUT)


def test_close_without_start() -> None:
    """Closing an inactive network must be safe and idempotent."""
    network = Network(node_id="1", neighbors=())

    network.close()
    network.close()


def test_close_before_connected() -> None:
    """An incompletely initialized network must close without FINISH."""
    port1, port2 = available_ports(2)
    endpoints = {
        "1": f"tcp://127.0.0.1:{port1}",
        "2": f"tcp://127.0.0.1:{port2}",
    }

    network = Network(
        node_id="2",
        neighbors=("1",),
        peer_endpoints=endpoints,
    )

    try:
        network.start()
    finally:
        network.close()
