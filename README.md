# ConOps (Consensus Operations)

[English](README.md) | [简体中文](README.zh-CN.md)

**ConOps** lets Python processes exchange NumPy arrays with their neighbors on a graph. Each node runs independently, so you can run a consensus or decentralized optimization algorithm on one machine or across several machines without a central server.

Use **`Network`** for new experiments. Its Rust backend uses TCP for data exchange and supports automatic discovery, per-call transforms, and topology changes. **`LiteNetwork`** keeps the original Python/ZeroMQ implementation available for existing code and earlier experiments.

## Installation

ConOps requires Python 3.10 or later. For Linux x86-64 and Python 3.10–3.12, download a compatible wheel from [GitHub Releases](https://github.com/rui-huang-opt/conops/releases). Installing a wheel requires no Rust toolchain.

```bash
pip install ./conops-*.whl
```

To build the Rust extension from source, install directly from GitHub.

```bash
pip install git+https://github.com/rui-huang-opt/conops.git
```

For development, run `pip install -e .` in a local clone. With Rust and Maturin installed, use `maturin develop --release` for an optimized build.

## Graph Topology

An undirected communication graph is represented by

$$
\mathcal{G} = (\mathcal{V}, \mathcal{E}),
$$

where $\mathcal{V}$ is the set of nodes and $\mathcal{E}$ is the set of unordered edges.

In a five-node ring, node 1 exchanges data only with nodes 2 and 5. `graph["1"]` gives the neighbor IDs and weights for that node.

![Ring topology](docs/images/ring_topology.png)

## Quick Start

For a connected undirected graph, a standard Laplacian consensus iteration is

$$
x(k+1) = x(k) - \alpha Lx(k).
$$

Here $L$ is the unweighted graph Laplacian. With $\alpha=0.45$ on this ring, the nodes converge to the average of their initial states.

Save the following as `ring.py`. Each process uses its own node ID to select its neighbors.

```python
import sys

import numpy as np

from conops import Graph, Network

nodes = ["1", "2", "3", "4", "5"]
edges = [("1", "2"), ("2", "3"), ("3", "4"), ("4", "5"), ("5", "1")]
graph = Graph(nodes, edges)

node_id = sys.argv[1]
network = Network(node_id, graph[node_id], group_id="ring-demo")
rng = np.random.default_rng(int(node_id))
x = rng.uniform(-100.0, 100.0, 3)

try:
    network.start()
    network.wait_connected()
    for k in range(50):
        x = x - 0.45 * network.laplacian(x)
finally:
    network.close()

print(f"Node {node_id}: {x}")
```

Launch all five nodes from the same directory in Bash.

```bash
for id in 1 2 3 4 5; do
    python ring.py "$id" &
done
wait
```

The five printed vectors should be nearly identical. Discovery uses UDP multicast by default. If multicast is unavailable, configure [static TCP endpoints](docs/network.md#static-endpoints).

By default, `wait_connected()`, exchanges and `reconfigure()` can wait indefinitely. To limit the wait, see [Timeouts and failures](docs/network.md#timeouts-and-failures).

![Laplacian consensus](docs/images/consensus.png)

## Communication Operations

Each call performs one exchange. Neighbors must exchange compatible data in the same logical order.

| Method | Result |
|---|---|
| `exchange(x)` | A dictionary of neighbor states keyed by node ID |
| `exchange_with_local(x)` | The local reconstruction and the neighbor dictionary |
| `neighborwise_exchange(state_map)` | A neighbor dictionary after sending a distinct array to each neighbor |
| `laplacian(x)` | The local graph Laplacian applied to the states |
| `weighted_mix(x)` | A weighted combination of local and neighbor states |

## Data Transforms

All five methods accept a per-call `transform`. For example, use the following calls inside a connected session to quantize one exchange and then return to the network default.

```python
from conops.transform import UniformQuantize

q8 = UniformQuantize(dtype="int8")
local, received = network.exchange_with_local(x, transform=q8)
received = network.exchange(x)
```

## Dynamic Topology

To switch the ring to a chain after ten exchanges, insert this block inside the loop, before the Laplacian update. All nodes must switch at the same exchange boundary with the same target epoch, greater than the current one.

```python
if k == 10:
    chain = Graph(nodes, edges[:-1])
    network.reconfigure(chain[node_id], epoch=1)
```

## Documentation

- [Network](docs/network.md) covers connections, exchange ordering, topology changes, failures, and buffer ownership.
- [Data transform guide](docs/transforms.md) covers quantization, noise, and custom transforms.
- [Architecture](docs/architecture.md) describes the Rust backend and wire protocol.
- Browse [complete examples](examples/) for more experiments.
