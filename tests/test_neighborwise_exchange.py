"""
Integration test for per-neighbor DATA frames and ordinary exchanges.

Run: python -m pytest -v tests/test_neighborwise_exchange.py
"""

import socket
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from conops import Network

NODE_IDS = ("1", "2", "3")


def available_ports(count: int) -> list[int]:
    sockets = [socket.socket() for _ in range(count)]
    try:
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()


def worker(node_id: str, endpoints: dict[str, str]) -> str:
    neighbors = {peer_id: 0.25 for peer_id in NODE_IDS if peer_id != node_id}
    network = Network(node_id, neighbors, peer_endpoints=endpoints)

    success = False
    try:
        network.start()
        network.wait_connected(timeout=20)

        for k in range(5):
            # Each neighbor receives a different array from this node.
            state_map = {
                peer_id: np.array([int(node_id), int(peer_id), k], dtype=np.float64)
                for peer_id in neighbors
            }

            incoming = network.neighborwise_exchange(state_map, timeout=15)

            assert set(incoming) == set(neighbors)
            for peer_id, state in incoming.items():
                expected = np.array(
                    [int(peer_id), int(node_id), k],
                    dtype=np.float64,
                )
                np.testing.assert_array_equal(state, expected)

            # Broadcast and neighborwise exchanges share the same ID counter.
            incoming = network.exchange(
                np.array([int(node_id), k], dtype=np.int64),
                timeout=15,
            )

            assert set(incoming) == set(neighbors)
            for peer_id, state in incoming.items():
                expected = np.array([int(peer_id), k], dtype=np.int64)
                np.testing.assert_array_equal(state, expected)

        success = True

    finally:
        network.close(timeout=5.0 if success else 0.0)

    return node_id


def test_neighborwise_exchange() -> None:
    ports = available_ports(len(NODE_IDS))
    endpoints = {
        node_id: f"tcp://127.0.0.1:{port}" for node_id, port in zip(NODE_IDS, ports)
    }

    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(NODE_IDS), mp_context=ctx) as executor:
        futures = [executor.submit(worker, node_id, endpoints) for node_id in NODE_IDS]
        results = [future.result(timeout=90) for future in futures]

    assert set(results) == set(NODE_IDS)
