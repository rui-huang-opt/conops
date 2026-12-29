# Network

[Quick start](../README.md#quick-start) · [Data transforms](transforms.md) · [Architecture](architecture.md)

`Network` exchanges NumPy arrays over persistent TCP connections. Give each node a unique string ID. Both endpoints of an undirected edge must include each other. For changes from earlier releases, see [Migration](#migration).

## Graph and neighbor IDs

`Graph` stores undirected edges. It adds nodes mentioned only in edges, ignores repeated edges in either direction and rejects self-loops. List isolated nodes explicitly.

```python
from conops import Graph

graph = Graph(["1", "2", "3", "4"], [("1", "3"), ("2", "1")])
print(graph["1"])            # ("3", "2")
print(graph["4"])            # ()
print(graph.is_connected())  # False
```

Neighbors follow edge insertion order. Use `graph.nodes`, `graph.edges`, `graph.num_nodes` and the read-only `graph.adj` to inspect the graph.

Pass an iterable of distinct string IDs to `Network` and `reconfigure()`. Prefer `graph[node_id]` or a tuple. If you have a weight dictionary, pass its keys explicitly with `tuple(weights)`. For a single neighbor use `("12",)`. A bare string can be interpreted as individual characters. IDs must be nonempty, contain no whitespace and differ from the local ID.

## Start a session

This two-node example uses static endpoints on one machine. Save it as `pair.py` and run `python pair.py 1` and `python pair.py 2` in separate terminals within 30 seconds of each other. Choose two unused ports.

```python
import sys

import numpy as np

from conops import Network

node_id = sys.argv[1]
peer = {"1": "2", "2": "1"}[node_id]
endpoints = {"1": "tcp://127.0.0.1:5001", "2": "tcp://127.0.0.1:5002"}
network = Network(node_id, (peer,), peer_endpoints=endpoints)
x = np.array([float(node_id)])

try:
    network.start()
    network.wait_connected(timeout=30)
    received = network.exchange(x, timeout=30)
    print(node_id, received[peer])
finally:
    network.close()
```

Node 1 receives `[2.]` and node 2 receives `[1.]`.

`start()` starts the local backend. `wait_connected()` waits for the configured neighbors. When hosting several nodes in one process, start all of them before waiting on any of them.

| Accessor | Meaning |
|---|---|
| `network.node_id` | Local node ID |
| `network.neighbors` | Tuple of configured neighbor IDs in input order |
| `network.degree` | Number of configured neighbors |
| `network.peers()` | Query the backend for currently connected peer IDs |
| `network.epoch` | Current topology version |

## Connection options

### Automatic discovery

Omit `peer_endpoints` to enable UDP scouting. A multicast SCOUT and a unicast HELLO advertise TCP listening ports. The configured neighbor list determines which peers to connect to. Discovery does not add edges to the graph.

```python
network = Network("1", ("2", "5"), group_id="ring-demo")
```

Use the same `group_id` for all participants and a different one for each independent experiment. The default group is `"default"`. A listening port of `0` lets the operating system choose an available port.

### Static endpoints

Use `peer_endpoints` to bypass UDP discovery. Supply exactly the local node and its neighbors. For a shared deployment map, select only the entries required on this node.

```python
neighbors = ("2", "5")
endpoints = {
    "1": "tcp://node-1:5001",
    "2": "tcp://node-2:5002",
    "5": "tcp://node-5:5005",
}
network = Network("1", neighbors, peer_endpoints=endpoints)
```

Use reachable hostnames or IPv4 addresses. Loopback addresses work only when the peers share the same host network. The local endpoint supplies the listening port. If you also pass a nonzero `port`, it must match.

### Network interface

Pass `interface="wlan1"` to select an interface with exactly one IPv4 address. ConOps uses that address for TCP and, when enabled, UDP discovery. The operating system still determines the route. Omit `interface` to use system defaults.

### Message limits

Limits apply to each `Network` instance. Set them at construction and allow enough capacity on every participant.

| Option | Default | What counts |
|---|---:|---|
| `max_message_size` | 64 MiB | One encoded DATA frame including its header and metadata, excluding the outer TCP length prefix |
| `max_early_bytes` | 128 MiB | Total buffered bytes for messages that arrive before the local exchange is ready |

`max_early_bytes` must be at least `max_message_size`. Several neighbors can send early, so allow headroom for their combined messages. See [Measuring encoded size](transforms.md#measuring-encoded-size).

## Exchange operations

Every operation accepts the keyword arguments `transform=None`, `timeout=None` and `copy=True`. The following examples assume a connected network and a local NumPy array `x`.

| Call | What it does |
|---|---|
| `network.exchange(x)` | Encode once, send the same state to every neighbor, and return a dictionary keyed by neighbor ID. |
| `network.exchange_with_local(x)` | Return `(local, received)` using the same outgoing encoding for [local reconstruction](transforms.md#local-reconstruction). |
| `network.neighborwise_exchange(state_map)` | Encode and send a separate array to each neighbor. The keys must match `network.neighbors` exactly. |
| `network.laplacian(x)` | Compute the unweighted Laplacian at this node. |

For example, send a different residual to each neighbor by keeping one estimate per neighbor in `estimates`.

```python
state_map = {nbr: x - estimates[nbr] for nbr in network.neighbors}
received = network.neighborwise_exchange(state_map, timeout=30)
```

### Exchange ordering

Each epoch starts at exchange ID zero. All four operations share one counter. Each completed exchange advances it once. There is no user-supplied `key`.

Neighbors must agree on the epoch, the logical order of variables, and compatible transforms. If one node sends a model followed by a tracker while another sends them in reverse order, matching exchange IDs alone cannot detect the mistake.

### Laplacian

`network.laplacian(x)` performs one exchange. It uses the original local array $x_i$ and each decoded neighbor array $z_j$.

$$
L_i = |\mathcal N_i| x_i - \sum_{j\in\mathcal N_i} z_j.
$$

Use compatible shapes and dtypes. If the local term must also be reconstructed, call `exchange_with_local()` and compute the result from its two outputs. Calling `laplacian()` afterward would start another exchange.

### Weighted aggregation

Keep weights in the application. For node 1 in the ring, this example gives each neighbor weight 0.45 and the original local state the remaining 0.10. Use a floating-point array and have all nodes participate in the exchange.

```python
weights = {"2": 0.45, "5": 0.45}
received = network.exchange(x, timeout=30)
mixed = (1.0 - sum(weights.values())) * x
for nbr, weight in weights.items():
    mixed += weight * received[nbr]
```

Changing weights alone requires no topology update. A neighbor with zero weight still participates in every exchange. To stop communicating over an edge, coordinate a topology change.

## Dynamic topology

Call `reconfigure()` between exchanges on a healthy network once all old neighbors are connected. Coordinate the same exchange boundary and target epoch across continuing participants. Do not overlap this call with other operations on the same instance.

For the [five-node ring](../README.md#quick-start), removing the last edge produces a chain. All five nodes run the following block, including those whose neighbors stay the same.

```python
chain = Graph(nodes, edges[:-1])
network.reconfigure(chain[node_id], epoch=1, timeout=30)
```

The initial `epoch` defaults to `0`. Each new epoch must be explicitly specified and greater than the current one. A departing node can close gracefully. A joining node can start with the target epoch.

ConOps reuses TCP connections to retained neighbors, gracefully closes removed connections and connects new neighbors. Exchange IDs restart at zero. Pass `neighbors=()` for an isolated node. After a switch, update any application-managed weights or per-neighbor history by node ID.

The local listening port and discovery mode stay fixed. In automatic mode omit `peer_endpoints`. In static mode pass the updated endpoint mapping, preserving the local port and the addresses of retained neighbors.

`reconfigure()` returns when this node has connected to all its new neighbors. If the application needs all nodes ready at once, coordinate that separately. A positive `timeout` covers both the old topology handshake and new connection setup.

## Timeouts and failures

Timeouts are in seconds. `wait_connected()`, the exchange methods and `reconfigure()` default to `None`, which permits indefinite waiting. Set a deadline when a silent peer could otherwise stall an experiment.

| Situation | Behavior |
|---|---|
| Initial connection attempt fails | The backend retries while configuring the topology. |
| Local input validation fails before submission | The session remains usable. No exchange ID is consumed. Correct the input before retrying. |
| An established connection breaks or the protocol fails | The session fails. ConOps does not reconnect transparently or replay messages. |
| A submitted exchange or reconfiguration fails or times out | Close the failed network and coordinate a fresh session before resuming. |

## Buffer ownership

`copy=True` creates an independent send snapshot. Keep this default when you reuse writable arrays or transform scratch buffers.

`copy=False` lets the sender borrow the prepared payload. Encoding or making an array contiguous may still allocate memory. The backend may continue reading the payload after the call returns or times out. Keep the storage unchanged, including through aliases and shared views.

```python
received = network.exchange(x, copy=False, timeout=30)
x = x - alpha * grad  # Allocate a new array and leave the old storage intact.
```

An in-place update such as `x -= alpha * grad` can corrupt a pending send. Custom transforms must also keep outstanding payloads valid. Treat decoded views as read-only and call `.copy()` if you need independent writable storage.

## Graceful shutdown

`network.close()` defaults to a five-second timeout. The backend sends queued DATA before FINISH and waits for matching FINISH messages from its neighbors. Neighbors must complete the same number of exchanges. They can close at different times without an extra barrier.

Inactive, already closed, failed or incompletely initialized sessions skip the handshake. Even if the handshake fails or times out, the backend releases its resources and reports the error. Use `network.close(timeout=0)` to abort immediately.

## Migration

| Earlier usage | Current usage |
|---|---|
| Rust `Network` with a neighbor weight dictionary | Pass `tuple(weights)` to the constructor and to `reconfigure()`. Keep the weights for aggregation. |
| `graph[node_id].keys()` | Use `graph[node_id]` directly. |
| `Graph.from_mixing_matrix(W)` | For a symmetric matrix, construct the graph from its off-diagonal edges. Keep the matrix for the update. |
| Rust `network.weighted_mix(x)` | Use one `exchange(x)` and [apply the weights locally](#weighted-aggregation). |
| Python/ZeroMQ `LiteNetwork` | Import `Network` from `conops.legacy` together with the legacy graph. |

For example, if the rows of a symmetric matrix `W` correspond to the ordered list `nodes`, build one edge per nonzero off-diagonal pair.

```python
from conops import Graph

edges = [
    (u, nodes[j])
    for i, u in enumerate(nodes)
    for j in range(i + 1, len(nodes))
    if W[i, j] != 0
]
graph = Graph(nodes, edges)
```

The application is responsible for checking any stochasticity or symmetry conditions required by the algorithm.

## Legacy API

### Installation

Starting with ConOps 0.10.1, install the `legacy` extra before importing `conops.legacy`. It adds `pyzmq` and `zeromq-pyre`. The Rust backend works with the default installation. Choose the command that matches your installation source.

**Local checkout** — Run from the repository root.

```bash
pip install -e ".[legacy]"
```

**Local wheel** — Replace the example path with the exact filename of your downloaded wheel. Keep the quotes and the `[legacy]` suffix.

```bash
pip install "./conops-0.10.1-cp310-cp310-manylinux_2_17_x86_64.whl[legacy]"
```

**GitHub** — Build from the repository with the legacy dependencies enabled.

```bash
pip install "conops[legacy] @ git+https://github.com/rui-huang-opt/conops.git"
```

The `zeromq-pyre` dependency is fetched from GitHub, including when you install ConOps from a local wheel. For both backends, examples and tests in a local checkout, use `pip install -e ".[legacy,examples,test]"`.

### Usage

`conops.legacy.Graph` retains weighted neighbor dictionaries and `from_mixing_matrix()`. Its companion `conops.legacy.Network` initializes during construction and uses Pyre discovery or static endpoints with ZeroMQ ROUTER/DEALER sockets.

For a two-node experiment, run this snippet with a distinct `node_id` on each process (`"1"` and `"2"`) and a local NumPy array `x`.

```python
from conops.legacy import Graph as LegacyGraph
from conops.legacy import Network as LegacyNetwork

graph = LegacyGraph(["1", "2"], [("1", "2")])
network = LegacyNetwork(node_id=node_id, neighbors=graph[node_id])
try:
    for _ in range(50):
        x = x - 0.45 * network.laplacian(x)
finally:
    network.close()
```

Use one backend throughout a communication group. The protocols are incompatible. The legacy implementation has no topology reconfiguration, automatic exchange IDs or FINISH handshake. Its sends use `copy=False`, so keep outgoing buffers unchanged while ZeroMQ may still reference them.

For wall-clock comparisons, record the ConOps revision, dependency versions, hardware and network setup. Pin the original environment when reproducing historical runs.
