"""Regression tests for epoch-based topology reconfiguration.

Run with: python -m pytest -v tests/test_reconfigure.py

Static loopback endpoints avoid multicast discovery. A scripted TCP peer
also checks that SWITCH preserves the existing connection and buffered DATA.
"""

import socket
import struct
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import pytest

from conops import Network

TIMEOUT = 10.0

GRAPHS = (
    {"1": {"2": 0.25}, "2": {"1": 0.25, "3": 0.25}, "3": {"2": 0.25}},
    {"1": {"2": 0.5, "3": 0.25}, "2": {"1": 0.5}, "3": {"1": 0.25}},
    {"1": {"2": 0.125}, "2": {"1": 0.125}, "3": {}},
    {"1": {}, "2": {}, "3": {}},
)

PAIR = {"1": {"2": 1.0}, "2": {"1": 1.0}}


def available_endpoints(node_ids: tuple[str, ...]) -> dict[str, str]:
    sockets = [socket.socket() for _ in node_ids]
    try:
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return {
            node: f"tcp://127.0.0.1:{sock.getsockname()[1]}"
            for node, sock in zip(node_ids, sockets)
        }
    finally:
        for sock in sockets:
            sock.close()


def local_endpoints(
    endpoints: dict[str, str],
    node_id: str,
    neighbors: dict[str, float],
) -> dict[str, str]:
    return {node: endpoints[node] for node in (node_id, *neighbors)}


@contextmanager
def running_networks(graph: dict[str, dict[str, float]]):
    endpoints = available_endpoints(tuple(graph))
    networks = {
        node: Network(
            node_id=node,
            neighbors=neighbors,
            peer_endpoints=local_endpoints(endpoints, node, neighbors),
        )
        for node, neighbors in graph.items()
    }

    try:
        for network in networks.values():
            network.start()
        for network in networks.values():
            network.wait_connected(timeout=TIMEOUT)

        with ThreadPoolExecutor(max_workers=len(networks)) as pool:
            yield networks, endpoints, pool
    finally:
        for network in networks.values():
            network.close(timeout=0)


def reconfigure_all(
    networks: dict[str, Network],
    endpoints: dict[str, str],
    pool: ThreadPoolExecutor,
    graph: dict[str, dict[str, float]],
    epoch: int,
) -> None:
    futures = [
        pool.submit(
            network.reconfigure,
            graph[node],
            epoch=epoch,
            peer_endpoints=local_endpoints(endpoints, node, graph[node]),
            timeout=TIMEOUT,
        )
        for node, network in networks.items()
    ]

    for future in futures:
        future.result(timeout=2 * TIMEOUT)


def test_reconfigure_changes_edges_weights_and_isolation() -> None:
    """Exercise retained, removed, added, and temporarily isolated nodes."""
    with running_networks(GRAPHS[0]) as (networks, endpoints, pool):
        # Reintroduce the initial topology after a completely disconnected epoch.
        for epoch, graph in enumerate((*GRAPHS, GRAPHS[0])):
            if epoch:
                reconfigure_all(networks, endpoints, pool, graph, epoch)

            for node, network in networks.items():
                assert network.epoch == epoch
                assert set(network.neighbors) == set(graph[node])
                assert set(network.peers()) == set(graph[node])

            futures = {
                node: pool.submit(
                    network.neighborwise_exchange,
                    {
                        peer: np.array([epoch, int(node), int(peer)], dtype=np.int64)
                        for peer in graph[node]
                    },
                    timeout=TIMEOUT,
                    copy=False,
                )
                for node, network in networks.items()
            }

            for node, future in futures.items():
                received = future.result(timeout=2 * TIMEOUT)
                assert set(received) == set(graph[node])
                for peer, state in received.items():
                    np.testing.assert_array_equal(state, [epoch, int(peer), int(node)])

            # Verify that Python-side weights are also updated.
            futures = {
                node: pool.submit(
                    network.weighted_mix,
                    np.array([float(node)]),
                    timeout=TIMEOUT,
                )
                for node, network in networks.items()
            }

            for node, future in futures.items():
                expected = float(node) + sum(
                    weight * (int(peer) - int(node))
                    for peer, weight in graph[node].items()
                )
                np.testing.assert_allclose(
                    future.result(timeout=2 * TIMEOUT), [expected]
                )

        # Graceful shutdown must still work after multiple epochs.
        futures = [
            pool.submit(network.close, timeout=TIMEOUT) for network in networks.values()
        ]
        for future in futures:
            future.result(timeout=2 * TIMEOUT)


def recv_exact(sock: socket.socket, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise EOFError("TCP connection closed")
        data.extend(chunk)
    return bytes(data)


def recv_frame(sock: socket.socket) -> bytes:
    (size,) = struct.unpack("!I", recv_exact(sock, 4))
    assert size <= 1024 * 1024, f"Unexpected frame size: {size}"
    return recv_exact(sock, size)


def framed(body: bytes) -> bytes:
    return struct.pack("!I", len(body)) + body


def test_reconfigure_reuses_connection_and_resets_exchange_ids() -> None:
    """Verify SWITCH and DATA on a single TCP session, including early DATA."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(TIMEOUT)

        endpoints = available_endpoints(("1",))
        endpoints["2"] = f"tcp://127.0.0.1:{listener.getsockname()[1]}"

        network = Network("1", {"2": 1.0}, peer_endpoints=endpoints)

        try:
            network.start()
            conn, _ = listener.accept()
            with conn, ThreadPoolExecutor(max_workers=1) as pool:
                conn.settimeout(TIMEOUT)
                assert recv_frame(conn) == b"HELLO4 0 1"
                conn.sendall(framed(b"HELLO4 0 2"))
                network.wait_connected(timeout=TIMEOUT)

                first = np.array([111], dtype=np.int64)
                future = pool.submit(network.exchange, first, timeout=TIMEOUT)

                data = recv_frame(conn)
                kind, exchange_id, meta_size = struct.unpack_from("!BQI", data)
                assert (kind, exchange_id) == (0, 0)
                end_of_meta = 13 + meta_size
                assert data[end_of_meta:] == first.tobytes()

                response = (
                    data[:end_of_meta] + np.array([222], dtype=np.int64).tobytes()
                )
                conn.sendall(framed(response))
                np.testing.assert_array_equal(
                    future.result(timeout=2 * TIMEOUT)["2"], [222]
                )

                future = pool.submit(
                    network.reconfigure,
                    {"2": 0.5},
                    epoch=1,
                    peer_endpoints=endpoints,
                    timeout=TIMEOUT,
                )

                switch = struct.pack("!BQQ", 3, 1, 1)
                assert recv_frame(conn) == switch

                # Send epoch-1 DATA immediately behind SWITCH in the same
                # write. A retained reader must not discard prefetched bytes.
                early = data[:end_of_meta] + np.array([333], dtype=np.int64).tobytes()
                conn.sendall(framed(switch) + framed(early))

                future.result(timeout=2 * TIMEOUT)
                assert network.epoch == 1
                assert set(network.peers()) == {"2"}

                second = np.array([444], dtype=np.int64)
                future = pool.submit(network.exchange, second, timeout=TIMEOUT)

                # The very same socket must carry DATA for the new epoch.
                data = recv_frame(conn)
                kind, exchange_id, meta_size = struct.unpack_from("!BQI", data)
                assert (kind, exchange_id) == (0, 0)
                assert data[13 + meta_size :] == second.tobytes()
                np.testing.assert_array_equal(
                    future.result(timeout=2 * TIMEOUT)["2"], [333]
                )

                future = pool.submit(network.close, timeout=TIMEOUT)
                finish = struct.pack("!BQ", 2, 1)
                assert recv_frame(conn) == finish
                conn.sendall(framed(finish))
                future.result(timeout=2 * TIMEOUT)
        finally:
            network.close(timeout=0)


def test_invalid_epoch_preserves_session() -> None:
    """Local validation errors must not invalidate a healthy session."""
    with running_networks(PAIR) as (networks, endpoints, pool):
        reconfigure_all(networks, endpoints, pool, PAIR, epoch=2)
        a, b = networks["1"], networks["2"]

        for epoch in (0, 1, 2):
            with pytest.raises(ValueError):
                a.reconfigure(
                    {"2": 0.5},
                    epoch=epoch,
                    peer_endpoints=endpoints,
                    timeout=TIMEOUT,
                )

        # A retained connection cannot silently change its endpoint.
        with pytest.raises(ValueError):
            a.reconfigure(
                {"2": 0.5},
                epoch=3,
                peer_endpoints={**endpoints, "2": endpoints["1"]},
                timeout=TIMEOUT,
            )

        assert a.epoch == b.epoch == 2

        future = pool.submit(a.exchange, np.array([11]), timeout=TIMEOUT)
        received_b = b.exchange(np.array([22]), timeout=TIMEOUT)
        np.testing.assert_array_equal(received_b["1"], [11])
        np.testing.assert_array_equal(future.result(timeout=2 * TIMEOUT)["2"], [22])


def test_mismatched_epochs_invalidate_session() -> None:
    with running_networks(PAIR) as (networks, endpoints, pool):
        futures = [
            pool.submit(
                networks[node].reconfigure,
                PAIR[node],
                epoch=epoch,
                peer_endpoints=endpoints,
                timeout=TIMEOUT,
            )
            for node, epoch in (("1", 1), ("2", 2))
        ]

        for future in futures:
            with pytest.raises((RuntimeError, TimeoutError)):
                future.result(timeout=2 * TIMEOUT)
            assert future.done()

        for network in networks.values():
            assert network.epoch == 0
            with pytest.raises(RuntimeError):
                network.exchange(np.ones(1), timeout=TIMEOUT)


def test_reconfigure_timeout_waiting_for_old_peer() -> None:
    with running_networks(PAIR) as (networks, endpoints, _):
        a = networks["1"]

        # Node 2 deliberately does not participate in the transition.
        with pytest.raises(TimeoutError):
            a.reconfigure(
                PAIR["1"],
                epoch=1,
                peer_endpoints=endpoints,
                timeout=0.2,
            )

        assert a.epoch == 0
        with pytest.raises(RuntimeError):
            a.exchange(np.ones(1), timeout=TIMEOUT)


def test_reconfigure_timeout_waiting_for_new_peer() -> None:
    endpoints = available_endpoints(("1", "2"))

    # Node 1 is absent. Node 2 starts isolated and later waits for node 1.
    network = Network("2", {}, peer_endpoints={"2": endpoints["2"]})
    try:
        network.start()
        network.wait_connected(timeout=TIMEOUT)

        with pytest.raises(TimeoutError):
            network.reconfigure(
                {"1": 1.0},
                epoch=1,
                peer_endpoints=endpoints,
                timeout=0.2,
            )

        assert network.epoch == 0
        assert not network.neighbors
        with pytest.raises(RuntimeError):
            network.exchange(np.ones(1), timeout=TIMEOUT)
    finally:
        network.close(timeout=0)
