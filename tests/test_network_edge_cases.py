"""
Boundary tests for ConOps network communication with automatic exchange IDs.

Uses static loopback endpoints without requiring multicast or mDNS.

Run: python -m pytest -v tests/test_network_edge_cases.py
"""

import socket
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from unittest.mock import patch

import numpy as np
import pytest

from conops import Network
from conops.transform import Identity, UniformQuantize

NODE_IDS = ("1", "2", "3")
EXCHANGE_TIMEOUT = 15.0


def available_ports(count: int) -> list[int]:
    sockets = [socket.socket() for _ in range(count)]
    try:
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()


def test_local_validation() -> None:
    """Invalid inputs must fail locally without requiring a TCP connection."""
    network = Network("1", neighbors={"2": 0.5, "3": 0.5})
    state = np.array([1.0], dtype=np.float64)
    valid = {"2": state, "3": state}

    try:
        for state_map in (
            {},
            {"2": state},
            {**valid, "4": state},
        ):
            with pytest.raises(ValueError, match="state_map must cover exactly"):
                network.neighborwise_exchange(state_map)

        # Valid input cannot be exchanged before the network is started.
        with pytest.raises(RuntimeError, match="Node is not started"):
            network.neighborwise_exchange(valid)

        with pytest.raises(TypeError):
            network.neighborwise_exchange(
                {"2": np.array([object()], dtype=object), "3": state}
            )

    finally:
        network.close(timeout=0)

    # A small frame limit must be checked before queuing DATA.
    limited = Network(
        "1",
        neighbors={"2": 0.5},
        max_message_size=128,
    )

    try:
        with pytest.raises(ValueError, match="Message too large"):
            limited.neighborwise_exchange({"2": np.arange(100, dtype=np.float64)})
    finally:
        limited.close(timeout=0)


def make_state(sender: str, destination: str, case: int) -> np.ndarray:
    """Use deterministic arrays; some inputs are deliberately non-contiguous."""
    marker = 10 * int(sender) + int(destination)

    if case == 0:
        return np.array(marker + 0.25, dtype=np.float64)  # 0-D scalar
    if case == 1:
        return np.empty((0, 3), dtype=np.float32)  # Empty 2-D array
    if case == 2:
        return np.arange(12, dtype=np.int16).reshape(3, 4) + marker
    if case == 3:
        base = np.arange(24, dtype=np.float64).reshape(4, 6) + marker
        return base[:, ::2]  # Strided two-dimensional view
    if case == 4:
        dtype = np.float32 if int(destination) % 2 else np.int64
        return np.array([marker, marker + 1, marker + 2], dtype=dtype)
    if case == 5:
        return (np.arange(16, dtype=np.int64) + marker)[::-1]  # Negative stride

    raise ValueError(f"Unknown test case: {case}")


def worker(node_id: str, endpoints: dict[str, str]) -> str:
    neighbors = {other: 0.25 for other in NODE_IDS if other != node_id}
    network = Network(node_id, neighbors, peer_endpoints=endpoints)

    success = False
    try:
        network.start()
        network.wait_connected(timeout=20)

        for case in range(6):
            state_map = {peer: make_state(node_id, peer, case) for peer in neighbors}

            received = network.neighborwise_exchange(
                state_map,
                timeout=EXCHANGE_TIMEOUT,
            )

            assert set(received) == set(neighbors)
            for peer, actual in received.items():
                expected = make_state(peer, node_id, case)
                assert actual.shape == expected.shape, (node_id, peer, case, "shape")
                assert actual.dtype == expected.dtype, (node_id, peer, case, "dtype")
                np.testing.assert_array_equal(actual, expected)

        # Only node 1 makes invalid calls. These must not consume an
        # exchange ID or invalidate the session.
        if node_id == "1":
            with pytest.raises(ValueError, match="state_map must cover exactly"):
                network.neighborwise_exchange({})

            with pytest.raises(ValueError, match="timeout"):
                network.neighborwise_exchange(
                    {peer: make_state(node_id, peer, 0) for peer in neighbors},
                    timeout=-1,
                )

        # Every node must still use the same next internal exchange ID.
        state_map = {peer: make_state(node_id, peer, 0) for peer in neighbors}

        received = network.neighborwise_exchange(
            state_map,
            timeout=EXCHANGE_TIMEOUT,
        )

        assert set(received) == set(neighbors)
        for peer, actual in received.items():
            expected = make_state(peer, node_id, 0)
            assert actual.shape == expected.shape
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)

        success = True

    finally:
        network.close(timeout=5.0 if success else 0.0)

    return node_id


def test_array_roundtrips() -> None:
    ports = available_ports(len(NODE_IDS))
    endpoints = {node: f"tcp://127.0.0.1:{port}" for node, port in zip(NODE_IDS, ports)}

    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(NODE_IDS), mp_context=ctx) as pool:
        futures = [pool.submit(worker, node_id, endpoints) for node_id in NODE_IDS]
        results = [future.result(timeout=90) for future in futures]

    assert set(results) == set(NODE_IDS)


def test_exchange_timeout() -> None:
    """A submitted exchange that times out must invalidate the session."""
    port1, port2 = available_ports(2)
    endpoints = {
        "1": f"tcp://127.0.0.1:{port1}",
        "2": f"tcp://127.0.0.1:{port2}",
    }

    network1 = Network("1", {"2": 1.0}, peer_endpoints=endpoints)
    network2 = Network("2", {"1": 1.0}, peer_endpoints=endpoints)

    try:
        network1.start()
        network2.start()

        network1.wait_connected(timeout=20)
        network2.wait_connected(timeout=20)

        state = np.array([1.0], dtype=np.float64)

        # Node 2 remains connected but does not participate in the exchange.
        with pytest.raises(TimeoutError, match="Exchange timed out"):
            network1.exchange(state, timeout=0.5)

        # The timed-out exchange must invalidate the session.
        with pytest.raises(RuntimeError):
            network1.exchange(state, timeout=EXCHANGE_TIMEOUT)

    finally:
        network1.close(timeout=0)
        network2.close(timeout=0)


def exchange_with_local_worker(
    node_id: str,
    endpoints: dict[str, str],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    neighbors = {other: 0.5 for other in NODE_IDS if other != node_id}
    transform = UniformQuantize(dtype="int8")

    network = Network(
        node_id,
        neighbors,
        peer_endpoints=endpoints,
        transform=transform,
    )

    states = {
        node: np.array([0.123, -0.456, 1.0], dtype=np.float64) * int(node)
        for node in NODE_IDS
    }
    state = states[node_id]

    success = False
    try:
        network.start()
        network.wait_connected(timeout=20)

        with patch.object(transform, "encode", wraps=transform.encode) as encode:
            local, received = network.exchange_with_local(
                state,
                timeout=EXCHANGE_TIMEOUT,
            )

            # Each state must be encoded exactly once.
            encode.assert_called_once()

        assert set(received) == set(neighbors)

        # Lossy quantization must produce a reconstructed state.
        assert local.shape == state.shape
        assert local.dtype == state.dtype
        assert not np.array_equal(local, state)

        # Override the default transform for a single exchange.
        original, incoming = network.exchange_with_local(
            state,
            transform=Identity(),
            timeout=EXCHANGE_TIMEOUT,
        )

        np.testing.assert_array_equal(original, state)
        for nbr in neighbors:
            np.testing.assert_array_equal(incoming[nbr], states[nbr])

        # The default transform must remain unchanged.
        restored, incoming = network.exchange_with_local(
            state,
            timeout=EXCHANGE_TIMEOUT,
        )

        np.testing.assert_array_equal(restored, local)
        for nbr in neighbors:
            np.testing.assert_array_equal(incoming[nbr], received[nbr])

        success = True

    finally:
        network.close(timeout=5.0 if success else 0.0)

    return local, received


def test_exchange_with_local() -> None:
    """Verify local reconstruction and per-call transform overrides."""
    ports = available_ports(len(NODE_IDS))
    endpoints = {node: f"tcp://127.0.0.1:{port}" for node, port in zip(NODE_IDS, ports)}

    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(NODE_IDS), mp_context=ctx) as pool:
        futures = {
            node: pool.submit(exchange_with_local_worker, node, endpoints)
            for node in NODE_IDS
        }
        results = {node: future.result(timeout=90) for node, future in futures.items()}

    for node, (local, received) in results.items():
        for nbr in received:
            _, peer_received = results[nbr]
            np.testing.assert_array_equal(local, peer_received[node])
