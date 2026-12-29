"""Benchmark ConOps exchange() on a persistent five-node localhost ring.

Each subprocess starts Rust and Legacy once, reuses both connections for every
repeat, and excludes setup and same-size warmup from the measurements.
The --copy / --no-copy option applies only to Rust. Legacy is unchanged.
No process barrier is used.

Examples
--------
python benchmark_exchange.py --n-state 5 --n-iter 10000
python benchmark_exchange.py --n-state 2000000 --n-iter 100 --no-copy
python benchmark_exchange.py --n-state 2000000 --n-iter 100 --copy
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from statistics import median

import numpy.random as npr

from conops import Graph, Network
from conops.legacy import Graph as LegacyGraph
from conops.legacy import Network as LegacyNetwork

NODES = ["1", "2", "3", "4", "5"]
EDGES = [("1", "2"), ("2", "3"), ("3", "4"), ("4", "5"), ("5", "1")]
GRAPH = Graph(NODES, EDGES)
LEGACY_GRAPH = LegacyGraph(NODES, EDGES)


def measure_rust(
    network: Network,
    node_id: str,
    n_state: int,
    n_iter: int,
    n_warmup: int,
    copy: bool,
) -> float:
    # Identical initial values for each repeat and for both backends.
    npr.seed(int(node_id))
    x = npr.uniform(-100.0, 100.0, n_state)
    y = npr.uniform(-100.0, 100.0, n_state)

    for _ in range(n_warmup):
        network.exchange(x, copy=copy)

    before = time.perf_counter()
    for _ in range(n_iter - 1):
        x = x - 0.45 * network.laplacian(x, copy=copy)
        y = y - 0.20 * network.laplacian(y, copy=copy)
    return time.perf_counter() - before


def measure_legacy(
    network: LegacyNetwork,
    node_id: str,
    n_state: int,
    n_iter: int,
    n_warmup: int,
) -> float:
    npr.seed(int(node_id))
    x = npr.uniform(-100.0, 100.0, n_state)
    y = npr.uniform(-100.0, 100.0, n_state)

    for _ in range(n_warmup):
        network.exchange(x)

    before = time.perf_counter()
    for _ in range(n_iter - 1):
        x = x - 0.45 * network.laplacian(x)
        y = y - 0.20 * network.laplacian(y)
    return time.perf_counter() - before


def benchmark_node(
    node_id: str,
    group_id: str,
    n_iter: int,
    n_state: int,
    n_warmup: int,
    repeats: int,
    copy: bool,
) -> dict[str, list[float]]:
    """One subprocess per node; both connections persist across repeats."""
    results: dict[str, list[float]] = {"Rust": [], "Legacy": []}
    rust: Network | None = None
    legacy: LegacyNetwork | None = None
    rust_started = False

    try:
        rust = Network(
            node_id=node_id,
            neighbors=GRAPH[node_id],
            group_id=f"{group_id}-rust",
        )
        rust.start()
        rust_started = True
        rust.wait_connected(timeout=30)

        legacy = LegacyNetwork(
            node_id=node_id,
            neighbors=LEGACY_GRAPH[node_id],
            group_id=f"{group_id}-legacy",
        )
        print(f"Node {node_id} | Rust and Legacy connected", flush=True)

        for repeat in range(repeats):
            if repeat % 2 == 0:
                rust_elapsed = measure_rust(
                    network=rust,
                    node_id=node_id,
                    n_state=n_state,
                    n_iter=n_iter,
                    n_warmup=n_warmup,
                    copy=copy,
                )
                results["Rust"].append(rust_elapsed)

                legacy_elapsed = measure_legacy(
                    network=legacy,
                    node_id=node_id,
                    n_state=n_state,
                    n_iter=n_iter,
                    n_warmup=n_warmup,
                )
                results["Legacy"].append(legacy_elapsed)
            else:
                legacy_elapsed = measure_legacy(
                    network=legacy,
                    node_id=node_id,
                    n_state=n_state,
                    n_iter=n_iter,
                    n_warmup=n_warmup,
                )
                results["Legacy"].append(legacy_elapsed)

                rust_elapsed = measure_rust(
                    network=rust,
                    node_id=node_id,
                    n_state=n_state,
                    n_iter=n_iter,
                    n_warmup=n_warmup,
                    copy=copy,
                )
                results["Rust"].append(rust_elapsed)

        return results

    finally:
        # Drain/close are outside every timed interval; no barrier is added.
        try:
            if legacy is not None:
                legacy.close(timeout=10.0)
        finally:
            if rust is not None:
                rust.close(timeout=10.0 if rust_started else 0.0)


def run_benchmark(
    group_id: str,
    n_iter: int,
    n_state: int,
    n_warmup: int,
    repeats: int,
    copy: bool,
) -> list[dict[str, list[float]]]:
    with ProcessPoolExecutor(
        max_workers=len(NODES),
        mp_context=get_context("spawn"),
    ) as executor:
        tasks = [
            executor.submit(
                benchmark_node,
                node_id,
                group_id,
                n_iter,
                n_state,
                n_warmup,
                repeats,
                copy,
            )
            for node_id in NODES
        ]
        return [task.result() for task in tasks]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Persistent five-node localhost exchange benchmark"
    )
    parser.add_argument("--n-iter", type=int, default=1000)
    parser.add_argument("--n-state", type=int, default=5)
    parser.add_argument("--n-warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--group-id", "--group_id", default=None)
    parser.add_argument(
        "--copy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Rust only: copy payload into a send snapshot (default: true). "
        "Use --no-copy to borrow the NumPy payload; Legacy is unchanged.",
    )

    args = parser.parse_args()

    if args.n_iter < 2 or args.n_state < 1 or args.n_warmup < 0 or args.repeats < 1:
        parser.error("Require n_iter >= 2, n_state >= 1, n_warmup >= 0, repeats >= 1")

    group_id = args.group_id or f"bench-{os.getpid()}"
    print(
        f"Five-node ring | persistent connections | Rust copy={args.copy} | "
        f"group={group_id}",
        flush=True,
    )
    node_results = run_benchmark(
        group_id=group_id,
        n_iter=args.n_iter,
        n_state=args.n_state,
        n_warmup=args.n_warmup,
        repeats=args.repeats,
        copy=args.copy,
    )

    results: dict[str, list[float]] = {"Rust": [], "Legacy": []}
    print("\nPer-repeat maximum node times")
    for repeat in range(args.repeats):
        order = ("Rust", "Legacy") if repeat % 2 == 0 else ("Legacy", "Rust")
        for kind in order:
            times = [node[kind][repeat] for node in node_results]
            elapsed = max(times)
            results[kind].append(elapsed)
            print(
                f"Run {repeat + 1:02d} | {kind:6s} | "
                f"max={elapsed:.3f}s | "
                f"nodes={[round(t, 3) for t in times]}",
                flush=True,
            )

    print(f"\nSummary (median of maximum node times; Rust copy={args.copy})")
    for kind, times in results.items():
        print(
            f"{kind:6s}: {median(times):.3f}s "
            f"(min={min(times):.3f}s, max={max(times):.3f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
