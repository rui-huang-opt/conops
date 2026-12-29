# Network

[Quick start](../README.md#quick-start) · [Data transforms](transforms.md) · [Architecture](architecture.md)

`Network` exchanges NumPy arrays over persistent TCP connections. Give each node a unique string ID and a mapping from neighbor IDs to weights. Both endpoints of an undirected edge must include each other.

## Start a session

This two-node example uses static endpoints on one machine. Save it as `pair.py` and run `python pair.py 1` and `python pair.py 2` in separate terminals within 30 seconds of each other. Choose two unused ports.

```python
import sys

import numpy as np

from conops import Network

node_id = sys.argv[1]
peer = {"1": "2", "2": "1"}[node_id]
endpoints = {"1": "tcp://127.0.0.1:5001", "2": "tcp://127.0.0.1:5002"}
network = Network(node_id, {peer: 0.5}, peer_endpoints=endpoints)
x = np.array([float(node_id)])

try:
    network.start()
    network.wait_connected(timeout=30)
    received = network.exchange(x, timeout=30)
    print(node_id, received[peer])
finally:
    network.close()
```

Node 1 receives `[2.]` and node 2 receives `[1.]`. The weight affects `weighted_mix()` only. It does not scale the arrays sent by `exchange()`.

`start()` starts the local backend. `wait_connected()` waits for the configured neighbors. When hosting several nodes in one process, start all of them before waiting on any of them.

| Accessor | Meaning |
|---|---|
| `network.node_id` | Local node ID |
| `network.neighbors` | View of configured neighbor IDs |
| `network.degree` | Number of configured neighbors |
| `network.peers()` | Query the backend for currently connected peer IDs |
| `network.epoch` | Current topology version |

## Connection options

### Automatic discovery

Omit `peer_endpoints` to enable UDP scouting. A multicast SCOUT and a unicast HELLO advertise TCP listening ports. The configured neighbor mapping determines which peers to connect to. Discovery does not add edges to the graph.

```python
network = Network("1", {"2": 0.5, "5": 0.5}, group_id="ring-demo")
```

Use the same `group_id` for all participants and a different one for each independent experiment. The default group is `"default"`. A listening port of `0` lets the operating system choose an available port.

### Static endpoints

Use `peer_endpoints` to bypass UDP discovery. Supply exactly the local node and its neighbors. For a shared deployment map, select only the entries required on this node.

```python
neighbors = {"2": 0.5, "5": 0.5}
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
| `network.weighted_mix(x)` | Mix the original local state with decoded neighbor states using the configured weights. |

For example, send a different residual to each neighbor by keeping one estimate per neighbor in `estimates`.

```python
state_map = {nbr: x - estimates[nbr] for nbr in network.neighbors}
received = network.neighborwise_exchange(state_map, timeout=30)
```

### Exchange ordering

Each epoch starts at exchange ID zero. All five operations share one counter. Each completed exchange advances it once. There is no user-supplied `key`.

Neighbors must agree on the epoch, the logical order of variables, and compatible transforms. If one node sends a model followed by a tracker while another sends them in reverse order, matching exchange IDs alone cannot detect the mistake.

### Mixing and the Laplacian

Let $x_i$ be the original local array and $z_j$ the decoded array from neighbor $j$. The two operations compute

$$
\begin{aligned}
\mathrm{laplacian}_i &= |\mathcal N_i| x_i - \sum_{j\in\mathcal N_i} z_j, \\
\mathrm{weighted\_mix}_i &=
\left(1-\sum_{j\in\mathcal N_i} w_{ij}\right)x_i
+ \sum_{j\in\mathcal N_i} w_{ij}z_j.
\end{aligned}
$$

Use compatible shapes and dtypes for arithmetic. If the algorithm also needs the reconstructed local value, call `exchange_with_local()` and compute the update from its two results. Calling another communication method would advance the exchange counter again.

## Dynamic topology

Call `reconfigure()` between exchanges on a healthy network once all old neighbors are connected. Coordinate the same exchange boundary and target epoch across continuing participants. Do not overlap this call with other operations on the same instance.

For the [five-node ring](../README.md#quick-start), removing the last edge produces a chain. All five nodes run the following block, including those whose neighbors stay the same.

```python
chain = Graph(nodes, edges[:-1])
network.reconfigure(chain[node_id], epoch=1, timeout=30)
```

The initial `epoch` defaults to `0`. Each new epoch must be explicitly specified and greater than the current one. A departing node can close gracefully. A joining node can start with the target epoch.

ConOps reuses TCP connections to retained neighbors, gracefully closes removed connections and connects new neighbors. It updates weights and resets exchange IDs to zero. An isolated node can use an empty neighbor mapping.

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

## LiteNetwork

`LiteNetwork` retains the Python/ZeroMQ implementation for existing experiments. It initializes during construction, discovers neighbors with Pyre unless given static endpoints, and communicates through ROUTER/DEALER sockets.

```python
from conops import LiteNetwork

network = LiteNetwork(node_id=node_id, neighbors=neighbors)
try:
    for _ in range(50):
        x = x - alpha * network.laplacian(x)
finally:
    network.close()
```

LiteNetwork has no dynamic topology reconfiguration, automatic exchange ID tracking, application-level acknowledgments, replay or FINISH handshake. Its sends use `copy=False`, so keep outgoing buffers unchanged while ZeroMQ may still reference them.
