"""Exchange two states at different precisions over the same network."""

import logging
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import numpy.random as npr
import numpy.typing as npt

from conops import Graph, Network
from conops.transform import UniformQuantize

logging.basicConfig(level=logging.INFO)

N_STATE = 3
NODES = ["1", "2", "3", "4", "5"]
EDGES = [("1", "2"), ("2", "3"), ("3", "4"), ("4", "5"), ("5", "1")]

graph = Graph(NODES, EDGES)


def consensus(
    idx: str,
    neighbors: tuple[str, ...],
    n_state: int,
    alpha1: float,
    alpha2: float,
    n_iter: int = 50,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    x = np.zeros((n_iter, n_state))
    y = np.zeros((n_iter, n_state))

    npr.seed(int(idx))
    x[0] = npr.uniform(-100.0, 100.0, n_state)
    y[0] = npr.uniform(-100.0, 100.0, n_state)

    q8 = UniformQuantize(dtype="int8")
    q16 = UniformQuantize(dtype="int16")
    network = Network(node_id=idx, neighbors=neighbors)

    try:
        network.start()
        network.wait_connected(timeout=30)

        for k in range(n_iter - 1):
            # All nodes must exchange x and y in the same order.
            x[k + 1] = x[k] - alpha1 * network.laplacian(x[k], transform=q8)
            y[k + 1] = y[k] - alpha2 * network.laplacian(y[k], transform=q16)
    finally:
        network.close()

    return x, y


def main() -> None:
    with ProcessPoolExecutor(max_workers=graph.num_nodes) as executor:
        tasks = [
            executor.submit(consensus, idx, graph[idx], N_STATE, 0.35, 0.1)
            for idx in NODES
        ]
        results = [task.result() for task in tasks]

    fig = plt.figure(figsize=(11, 4))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2, sharey=ax1)

    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]

    for idx, (x, y), color in zip(NODES, results, colors):
        lines_x = ax1.plot(x, color=color)
        lines_y = ax2.plot(y, color=color)

        lines_x[0].set_label(f"Node {idx}")
        lines_y[0].set_label(f"Node {idx}")

    ax1.set_title(r"$x$ (INT8, $\alpha = 0.35$)")
    ax2.set_title(r"$y$ (INT16, $\alpha = 0.10$)")

    ax1.set_ylabel("State value")

    for ax in (ax1, ax2):
        ax.set_xlabel("Iteration")
        ax.grid()
        ax.legend()

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
