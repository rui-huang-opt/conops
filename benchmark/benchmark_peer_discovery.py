"""
Compare startup and exchange timing in ConOps Network and LegacyNetwork.

Examples:
    python benchmark/benchmark_peer_discovery.py --case ring
    python benchmark/benchmark_peer_discovery.py --case delayed
    python benchmark/benchmark_peer_discovery.py --case delayed --backend network
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import queue
import time
import traceback
import uuid
from collections.abc import Iterable
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Barrier
from typing import Literal, TypedDict, cast

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


Backend = Literal["network", "legacy"]
Case = Literal["ring", "delayed"]
LegacyNeighbors = dict[str, float]
Topology = dict[str, LegacyNeighbors]


class Args(argparse.Namespace):
    backend: Literal["both", "network", "legacy"]
    case: Case
    n_iter: int
    delay: float
    timeout: float


class NodeIdentity(TypedDict):
    node_id: str


class WorkerResult(NodeIdentity, total=False):
    start: float
    ready: float
    first: float
    finish: float
    close_s: float
    error: str
    close_error: str


class CompletedResult(NodeIdentity):
    start: float
    ready: float
    first: float
    finish: float
    close_s: float


def make_topology(case: Case) -> Topology:
    if case == "delayed":
        # 2 -- 1 -- 3. Equal edge weights; weights are not used by exchange().
        return {
            "1": {"2": 0.5, "3": 0.5},
            "2": {"1": 0.5},
            "3": {"1": 0.5},
        }

    # The same eight-node, degree-four ring as in the optimization experiment.
    return {
        str(i + 1): {str((i + offset) % 8 + 1): 0.25 for offset in (-2, -1, 1, 2)}
        for i in range(8)
    }


def worker(
    node_id: str,
    legacy_neighbors: LegacyNeighbors,
    backend: Backend,
    group_id: str,
    n_iter: int,
    delay: float,
    launch_barrier: Barrier | None,
    timeout: float,
    results: Queue[WorkerResult],
) -> None:
    network: Network | LegacyNetwork | None = None
    result: WorkerResult = {"node_id": node_id}

    try:
        import numpy as np
        from numpy.typing import NDArray
        from conops import Network
        from conops.legacy import Network as LegacyNetwork

        neighbors = tuple(legacy_neighbors)
        x: NDArray[np.float64] = np.full(20, float(node_id), dtype=np.float64)

        # Only the controlled case synchronizes process launch, BEFORE networking.
        # There is deliberately no barrier after the network becomes ready.
        if launch_barrier is not None:
            launch_barrier.wait(timeout=timeout)

        if delay:
            time.sleep(delay)

        result["start"] = time.perf_counter()
        if backend == "network":
            network = Network(node_id=node_id, neighbors=neighbors, group_id=group_id)
            network.start()
            network.wait_connected(timeout=timeout)
        else:
            # LegacyNetwork performs discovery and its initial handshake in __init__.
            network = LegacyNetwork(
                node_id=node_id,
                neighbors=legacy_neighbors,
                group_id=group_id,
            )

        result["ready"] = time.perf_counter()
        network.exchange(x)
        result["first"] = time.perf_counter()

        for _ in range(n_iter - 1):
            network.exchange(x)

        result["finish"] = time.perf_counter()

    except Exception:
        result["error"] = traceback.format_exc()

    finally:
        if network is not None:
            t_close = time.perf_counter()

            try:
                network.close()
            except Exception:
                result["close_error"] = traceback.format_exc()

            result["close_s"] = time.perf_counter() - t_close

        results.put(result)


def run(
    backend: Backend,
    case: Case,
    n_iter: int,
    delay: float,
    timeout: float,
) -> bool:
    ctx = mp.get_context("spawn")
    topology = make_topology(case)
    group_id = f"bench-{uuid.uuid4().hex[:12]}"
    results: Queue[WorkerResult] = ctx.Queue()
    barrier: Barrier | None = ctx.Barrier(len(topology)) if case == "delayed" else None
    # Start higher-ID leaf 2 first, then center 1, then higher-ID leaf 3.
    delays = {"2": 0.0, "1": delay, "3": 2 * delay} if barrier else {}
    processes = [
        ctx.Process(
            target=worker,
            args=(
                node_id,
                neighbors,
                backend,
                group_id,
                n_iter,
                delays.get(node_id, 0.0),
                barrier,
                timeout,
                results,
            ),
        )
        for node_id, neighbors in topology.items()
    ]

    print(f"\n{backend} | {case} | {n_iter} exchanges", flush=True)
    collected: list[WorkerResult] = []
    try:
        deadline = time.monotonic() + timeout

        for process in processes:
            process.start()

        for _ in processes:
            collected.append(results.get(timeout=max(0.0, deadline - time.monotonic())))

    except queue.Empty:
        print(
            f"Timed out after {timeout:g} s; collected {len(collected)} of "
            f"{len(processes)} results.",
            flush=True,
        )

    finally:
        for process in processes:
            if process.pid is not None:
                process.join(timeout=0.5)
                if process.is_alive():
                    process.terminate()
                    process.join()

        results.close()
        results.join_thread()

    failed = len(collected) != len(processes)
    error_keys = ("error", "close_error")

    for row in collected:
        for key in error_keys:
            error = row.get(key)
            if error is not None:
                failed = True
                print(f"Node {row['node_id']} {key}:\n{error}")

    # The worker records start, ready and first before finish, and always
    # records close_s in its finally block after a successful finish.
    rows: list[CompletedResult] = sorted(
        (cast(CompletedResult, r) for r in collected if "finish" in r),
        key=lambda r: int(r["node_id"]),
    )

    if not rows:
        return False

    # perf_counter is comparable across processes on the same host.
    # Absolute event times below are relative to the earliest network start.
    origin = min(r["start"] for r in rows)
    print("All times in seconds; start/ready/first/end share the same origin.")
    print(
        f"{'node':>4} {'start':>8} {'ready':>8} {'first':>8} {'end':>8} "
        f"{'setup':>8} {'first_dt':>9} {'loop':>8} {'steady':>8} {'close':>8}"
    )
    for r in rows:
        start, ready, first, end = r["start"], r["ready"], r["first"], r["finish"]
        print(
            f"{r['node_id']:>4} {start-origin:8.4f} {ready-origin:8.4f} "
            f"{first-origin:8.4f} {end-origin:8.4f} {ready-start:8.4f} "
            f"{first-ready:9.4f} {end-ready:8.4f} {end-first:8.4f} "
            f"{r['close_s']:8.4f}"
        )

    def spread(values: Iterable[float]) -> float:
        samples = list(values)
        return max(samples) - min(samples)

    print(f"Ready spread:  {spread(r['ready'] for r in rows):.4f} s")
    print(f"First spread:  {spread(r['first'] for r in rows):.4f} s")
    print(f"Finish spread: {spread(r['finish'] for r in rows):.4f} s")
    print(f"Loop spread:   {spread(r['finish'] - r['ready'] for r in rows):.4f} s")
    print(f"Steady spread: {spread(r['finish'] - r['first'] for r in rows):.4f} s")

    if failed:
        print("WARNING: incomplete or failed run; do not use as a clean benchmark.")

    return not failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        type=lambda value: "legacy" if value == "lite" else value,
        choices=("both", "network", "legacy"),
        default="both",
    )
    parser.add_argument("--case", choices=("ring", "delayed"), default="ring")
    parser.add_argument("--n-iter", type=int, default=2048)
    parser.add_argument(
        "--delay",
        type=float,
        default=0.3,
        help="Gap between successive node starts in the delayed case (seconds).",
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args(namespace=Args())

    if args.n_iter < 1:
        parser.error("n-iter must be positive")

    if args.delay < 0:
        parser.error("delay must be non-negative")

    if args.timeout <= 0:
        parser.error("timeout must be positive")

    if args.backend == "both":
        backends = ("legacy", "network")
    else:
        backends = (args.backend,)

    success = True
    for backend in backends:
        success = (
            run(
                backend,
                args.case,
                args.n_iter,
                args.delay,
                args.timeout,
            )
            and success
        )

    raise SystemExit(0 if success else 1)


if __name__ == "__main__":
    main()
