import logging

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import matplotlib.pyplot as plt
import numpy as np
import numpy.random as npr
import numpy.typing as npt

from conops import Graph, Network

logging.basicConfig(level=logging.INFO)

N_STATE = 3
N_ITER = 50
SWITCH_INTERVAL = 5
ALPHA = 0.3

NODES = ["1", "2", "3", "4", "5"]

# Disconnected components: {1, 2, 3}, {4, 5}
EDGES_A = [
    ("1", "2"),
    ("2", "3"),
    ("3", "1"),
    ("4", "5"),
]

# Disconnected components: {1, 4}, {2, 3, 5}
EDGES_B = [
    ("1", "4"),
    ("2", "3"),
    ("3", "5"),
    ("5", "2"),
]

graph_a = Graph(NODES, EDGES_A)
graph_b = Graph(NODES, EDGES_B)


def consensus(
    idx: str,
    neighbors_a: dict[str, float],
    neighbors_b: dict[str, float],
    n_state: int,
    n_iter: int = N_ITER,
) -> npt.NDArray[np.float64]:
    x = np.zeros((n_iter, n_state))

    npr.seed(int(idx))
    x[0] = npr.uniform(-100.0, 100.0, n_state)

    network = Network(
        node_id=idx,
        neighbors=neighbors_a,
        group_id="dynamic-consensus",
    )

    try:
        network.start()
        network.wait_connected(timeout=30)

        print(
            f"Node {idx} | Epoch {network.epoch} | "
            f"Neighbors: {list(network.neighbors)}",
            flush=True,
        )

        for k in range(n_iter - 1):
            if k > 0 and k % SWITCH_INTERVAL == 0:
                epoch = k // SWITCH_INTERVAL

                neighbors = neighbors_a if epoch % 2 == 0 else neighbors_b

                network.reconfigure(neighbors=neighbors, epoch=epoch, timeout=30)

                print(
                    f"Node {idx} | Epoch {network.epoch} | "
                    f"Neighbors: {list(network.neighbors)}",
                    flush=True,
                )

            x[k + 1] = x[k] - ALPHA * network.laplacian(x[k])

    finally:
        network.close()

    return x


def main() -> None:
    ctx = get_context("spawn")

    with ProcessPoolExecutor(max_workers=len(NODES), mp_context=ctx) as executor:
        tasks = [
            executor.submit(consensus, idx, graph_a[idx], graph_b[idx], N_STATE)
            for idx in NODES
        ]

        node_states = [task.result() for task in tasks]

    initial_average = np.mean(
        [states[0] for states in node_states],
        axis=0,
    )

    print(f"\nInitial average: {initial_average}")

    for idx, states in zip(NODES, node_states):
        print(f"Node {idx} final state: {states[-1]}")

    _, ax = plt.subplots()

    colors = [
        "tab:blue",
        "tab:orange",
        "tab:green",
        "tab:red",
        "tab:purple",
    ]

    for i, states in enumerate(node_states):
        for j in range(N_STATE):
            (line,) = ax.plot(states[:, j], color=colors[i])

            if j == 0:
                line.set_label(f"Node {NODES[i]}")

    for k in range(SWITCH_INTERVAL, N_ITER - 1, SWITCH_INTERVAL):
        ax.axvline(
            k,
            color="black",
            linestyle="--",
            alpha=0.4,
            label="Topology change" if k == SWITCH_INTERVAL else None,
        )

    ax.set_xlabel("Iteration")
    ax.set_ylabel("State Value")
    ax.set_title("Laplacian Consensus over Jointly Connected Graphs")
    ax.legend()
    ax.grid()

    plt.show()


if __name__ == "__main__":
    main()
