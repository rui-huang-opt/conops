# ConOps (Consensus Operations)

[English](README.md) | [简体中文](README.zh-CN.md)

**ConOps** is a Python package providing graph abstractions and synchronous neighbor-to-neighbor communication primitives for distributed consensus and optimization algorithms.

It provides two communication implementations:

- **`Network`** — a Rust-backed TCP implementation with neighbor discovery, dynamic topology reconfiguration, automatic exchange IDs, fail-fast communication, and graceful shutdown.
- **`LiteNetwork`** — the original Python/ZeroMQ-based implementation, retained for lightweight experiments, backward compatibility, and reproducibility of earlier research results.

Both implementations provide a similar interface for exchanging NumPy arrays and performing common consensus operations.

## Installation

### Prebuilt Wheels

Precompiled wheels are available from [GitHub Releases](https://github.com/rui-huang-opt/conops/releases).

Download a compatible wheel and install it using:

```bash
pip install ./conops-*.whl
```

Prebuilt wheels do not require a Rust toolchain. Currently, wheels are provided for Linux x86-64 with Python 3.10, 3.11, and 3.12.

### Installation from Source

Install directly from GitHub:

```bash
pip install git+https://github.com/rui-huang-opt/conops.git
```

Or install in editable mode for development:

```bash
git clone https://github.com/rui-huang-opt/conops.git
cd conops
pip install -e .
```

Installing from source builds the Rust extension. The build backend may automatically provision a Rust toolchain. For local development with Rust and Maturin installed, `maturin develop --release` can be used to build an optimized version.

## Graph Topology

An undirected communication graph is represented by

$$
\mathcal{G} = (\mathcal{V}, \mathcal{E}),
$$

where $\mathcal{V}$ is the set of nodes and $\mathcal{E}$ is the set of unordered edges.

For example, a five-node ring can be constructed using `Graph`:

```python
from conops import Graph

nodes = ["1", "2", "3", "4", "5"]
edges = [("1", "2"), ("2", "3"), ("3", "4"), ("4", "5"), ("5", "1")]

graph = Graph(nodes, edges)

# Each node only needs its own neighbors and edge weights.
print(graph["1"])
```

![Ring topology](docs/images/ring_topology.png)

## Quick Start

For a connected undirected graph, a standard Laplacian consensus iteration is

$$
x(k+1) = x(k) - \alpha Lx(k),
$$

where $L$ is the graph Laplacian and $\alpha>0$ is a suitable step size. Under the usual step-size conditions, the node states converge to the average of their initial values.

Each node runs independently and communicates only with its neighbors, without a central communication server.

Run the following code in a separate process or machine for **each** node, changing `node_id` and its corresponding `neighbors` dictionary:

```python
import numpy as np

from conops import Network

node_id = "1"
neighbors = {"2": 0.45, "5": 0.45}

network = Network(node_id=node_id, neighbors=neighbors)

rng = np.random.default_rng(int(node_id))
x = rng.uniform(-100.0, 100.0, 3)
alpha = 0.45

print(f"Node {node_id} initial state: {x}")

try:
    network.start()
    network.wait_connected()

    for k in range(50):
        x = x - alpha * network.laplacian(x)

finally:
    network.close()

print(f"Node {node_id} final state: {x}")
```

For complete examples that launch all nodes as separate processes, see the `examples` directory.

![Laplacian consensus](docs/images/consensus.png)

## Network Configuration

Each node requires its own `node_id` and a dictionary mapping neighbor IDs to edge weights.

The Rust-backed `Network` supports automatic discovery and manual endpoint configuration.

### Automatic Discovery

By default, UDP scouting discovers neighbors through multicast SCOUT messages and unicast HELLO responses, both carrying TCP listening port information.

```python
network = Network(node_id="1", neighbors={"2": 0.45, "5": 0.45})
```

The optional `group_id` separates independent discovery groups. Nodes participating in the same network should use the same group ID.

### Manual Configuration

When multicast discovery is unavailable, TCP endpoints can be supplied explicitly through `peer_endpoints`:

```python
peer_endpoints = {
    "1": "tcp://node-1:5001",
    "2": "tcp://node-2:5002",
    "5": "tcp://node-5:5005",
}

network = Network(
    node_id="1",
    neighbors={"2": 0.45, "5": 0.45},
    peer_endpoints=peer_endpoints,
)
```

The mapping must contain exactly the local node and its configured neighbors. The hostnames in this example must resolve to reachable machines or containers.

### Selecting a Network Interface

On machines with multiple network interfaces, use `interface` to specify the interface for UDP discovery and TCP communication:

```python
network = Network(
    node_id="1",
    neighbors={"2": 0.45, "5": 0.45},
    interface="wlan1",
)
```

The specified interface must have exactly one IPv4 address. This option applies to both automatic discovery and manually configured TCP connections.

For cross-platform compatibility, interface selection uses the assigned IPv4 address rather than direct physical device binding. The actual network path remains subject to the operating system's routing configuration.

When `interface` is omitted, network interface selection follows the operating system's defaults.

## Communication Semantics

The following sections describe the behavior of the Rust-backed `Network`.

### Exchange Ordering

`Network` provides the following communication operations:

- `exchange()` — exchange the same state with all neighbors.
- `exchange_with_local()` — exchange the same state with all neighbors and also return its local reconstruction.
- `neighborwise_exchange()` — exchange distinct states with individual neighbors.
- `laplacian()` — compute the local graph Laplacian operation.
- `weighted_mix()` — compute the weighted combination of local and neighboring states.

Exchange IDs are assigned automatically. No explicit `key` argument is required or supported.

Within each topology epoch, exchange IDs start at zero. Each completed exchange advances the internal exchange ID. Participating neighbors must use the same epoch and perform compatible exchanges in the same logical order.

### Local Reconstruction

`exchange_with_local()` returns both the locally reconstructed state and the same neighbor dictionary as `exchange()`.

```python
local, received = network.exchange_with_local(x, timeout=30)
```

ConOps decodes `local` from the exact payload sent to neighbors. This lets compression and error-feedback algorithms reuse the same encoding even when the encoder is randomized. No second encoding or extra communication round is needed.

### Dynamic Topology

The neighbor set remains fixed within each epoch but can be changed between exchanges using `reconfigure()`. For example, while node 1 is running, replace neighbor 5 with neighbor 3:

```python
network.reconfigure(
    neighbors={"2": 0.45, "3": 0.45},
    epoch=1,
    timeout=30,
)
```

The initial epoch defaults to `0` and can be set when constructing `Network`. The current epoch is available through `network.epoch`. Each reconfiguration must explicitly specify an epoch greater than the current one.

During reconfiguration:

- TCP connections to retained neighbors are reused.
- Connections to removed neighbors are closed gracefully.
- Connections to new neighbors are established.
- The neighbor mapping (including weights) is updated, and exchange IDs restart at zero.
- The local listening port and discovery mode remain unchanged.

In automatic discovery mode, omit `peer_endpoints`. In manual configuration mode, provide the updated mapping containing the local node and exactly its new neighbors. The local port and addresses of retained neighbors must remain unchanged.

Reconfiguration requires a healthy network with all old neighbors connected and no exchange in progress. The application must coordinate continuing participants at a common logical exchange boundary using the same target epoch. Departing nodes may close gracefully, and joining nodes may construct a network with the new epoch.

`reconfigure()` returns when the node's new neighbors are connected; it is not a global barrier. Do not overlap reconfiguration with other operations on the same network. If the application needs global readiness before resuming computation, it must coordinate that separately.

The optional `timeout` covers the entire reconfiguration, including the old topology handshake and new connection setup. It defaults to `None` (no timeout). If reconfiguration fails after submission, the session is invalidated; close the network and coordinate recovery before continuing.

See the [architecture documentation](docs/architecture.md) for implementation details.

### Failure Handling

Connection attempts are retried automatically while configuring a topology. Once a connection is established, communication follows a fail-fast design.

Established connection failures, protocol errors, and failed submitted exchanges invalidate the current session. No transparent reconnection or message replay is performed.

Local input validation errors before submission do not consume exchange IDs or invalidate the session.

All of these operations support an optional `timeout` parameter:

```python
received = network.exchange(x, timeout=30)
```

By default, `timeout=None` allows an exchange to wait indefinitely. Specifying a timeout is recommended when bounded waiting is required, since some network failures may not immediately result in a TCP disconnection.

After a session failure, the application must coordinate a new communication session across the participating nodes.

### Copy Behavior

All of these operations support an optional `copy` parameter.

By default, `copy=True` creates an independent snapshot of the outgoing payload for transmission.

Setting `copy=False` avoids this additional payload copy and may reduce memory overhead:

```python
network.exchange(x, copy=False)
network.laplacian(x, copy=False)
```

With `copy=False`, the underlying payload must remain unchanged while the communication backend may still use it. Neither exchange completion nor timeout guarantees that the outgoing buffer is no longer in use.

Out-of-place updates are generally compatible with this requirement:

```python
x = x - alpha * grad
```

In-place updates, modifications through shared views, and reuse of buffers by custom transforms may be unsafe.

```python
# Potentially unsafe with copy=False
x -= alpha * grad
```

Use the default `copy=True` when payload immutability cannot be guaranteed. Avoiding copies does not necessarily improve overall communication performance.

### Graceful Shutdown

By default, `close()` performs a graceful shutdown by exchanging FINISH messages with all neighbors after previously queued DATA messages have been sent.

```python
network.close(timeout=5.0)
```

Normal shutdown requires neighboring nodes to complete the same number of exchanges and participate in the FINISH handshake. Nodes do not need to call `close()` simultaneously, and no additional synchronization barrier is required.

Inactive, already closed, failed, or incompletely initialized sessions skip the FINISH handshake and release their resources directly.

If graceful shutdown fails or times out, an exception is raised, but the backend is still closed.

To stop immediately without performing the FINISH handshake:

```python
network.close(timeout=0)
```

This option can be used to abort an active session or clean up after an application error.

## LiteNetwork

`LiteNetwork` is the original Python/ZeroMQ implementation of ConOps, previously provided under the name `Network`.

It uses Pyre for neighbor discovery and ZeroMQ ROUTER/DEALER sockets for direct communication. Explicit `peer_endpoints` can also be provided to bypass Pyre discovery.

Unlike the Rust-backed `Network`, initialization is performed during construction:

```python
from conops import LiteNetwork

network = LiteNetwork(node_id=node_id, neighbors=neighbors)

try:
    for k in range(50):
        x = x - alpha * network.laplacian(x)

finally:
    network.close()
```

`LiteNetwork` does not provide dynamic topology reconfiguration, exchange ID tracking, application-level acknowledgments, message replay, or a FINISH handshake.

Outgoing payloads use `copy=False`. ZeroMQ may continue accessing the underlying buffers after an exchange returns, so in-place modifications and buffer reuse may be unsafe.

The Rust-backed `Network` is recommended for new applications. `LiteNetwork` remains available for lightweight experiments and reproduction of earlier research results.
