# ConOps Architecture

ConOps provides synchronous, neighbor-to-neighbor communication for distributed
consensus and optimization. Each node runs independently and keeps one
bidirectional TCP connection per neighbor. The neighbor set stays fixed
within a topology epoch.

This document covers `conops.Network`. The [legacy API](network.md#legacy-api)
uses an independent Python/ZeroMQ implementation.

## Public API

[Graph](../python/conops/graph.py) describes an undirected topology.
`graph[node_id]` supplies an ordered tuple of neighbor IDs. Applications can
also provide IDs directly. The Python network retains the order for local
operations. Rust validates membership and assigns local peer indices.

The application owns aggregation weights and any per-neighbor history.
Changing weights leaves the TCP connections and exchange counter untouched.
Changing communication edges requires a coordinated [topology update](network.md#dynamic-topology).

## 1. Runtime

```mermaid
flowchart TB
    P["Python Network"] <-->|"Encoded states and received views"| F["PyO3 CoreNetwork"]
    F <-->|"Commands and replies"| W["Network worker"]
    F -. stop_tx .-> W
    F --- E["Shared SessionFailure"]
    W --- E
    W --- S["ConnectionSetup"]
    S --- D["UDP discovery"]
    W --- X["ExchangeContext"]
    W --- C["PeerConnections"]
    C -->|"Outbound frames"| T["Per-peer reader and writer tasks"]
    T -->|"Peer events"| W
    T <--> TCP["Persistent TCP connections"]
```

The [Python layer](../python/conops/network.py) selects the default or per-call
transform, prepares payloads and decodes received arrays. The [PyO3 frontend](../src/network.rs) validates inputs, manages
buffer lifetimes, and detaches from the Python interpreter while waiting for
worker replies. A network session spans one worker lifetime and may include
multiple topology epochs.

Each network runs a single-threaded Tokio runtime on a dedicated background
thread. The worker drives a reader and a writer task per connection and owns
three main pieces of state.

| Component | Responsibility |
| --- | --- |
| `ConnectionSetup` | Discovery, candidate addresses, connection attempts, retries, and one pending connection waiter. |
| `PeerConnections` | Live connections and the mapping from peer IDs to local indices. |
| `ExchangeContext` | Next exchange ID, pending batch, reusable receive slots, and early messages. |

## 2. Connection setup

`start()` starts the worker and TCP listener. In automatic mode,
[UDP discovery](../src/discovery.rs) uses multicast SCOUT requests and unicast
HELLO replies within a discovery group. Static endpoints bypass discovery.

The node with the lexicographically smaller ID initiates TCP. Both endpoints
send `HELLO4 <epoch> <node_id>`. Registration checks the epoch, peer identity,
neighbor set, connection direction, and duplicates. These checks do not
authenticate peers.

`wait_connected()` sends one command. The worker checks readiness and registers
a waiter in the same event, so the last connection cannot arrive between
those steps. It replies immediately if all neighbors are registered, or
when the last neighbor registers.

Only one wait may be pending. A second concurrent wait raises `RuntimeError`.
A timeout or interruption ends only the wait. Connection attempts can
continue, and the caller can retry. `timeout=0` requests a single status check.

## 3. Worker state machine

```mermaid
stateDiagram-v2
    [*] --> Configuring
    Configuring --> Exchanging: First exchange accepted
    Configuring --> Draining: Close or reconfigure when ready
    Exchanging --> Draining: Close or reconfigure
    Draining --> Configuring: Install new epoch
    Draining --> Drained: Shutdown handshake complete
    Drained --> [*]: Stop
```

In `Configuring`, the worker accepts connections, discovers peers, and retries
failed attempts. Once it accepts the first exchange, it stops connection setup.
During `Exchanging`, it handles commands and peer events. All four phases
listen on `stop_rx`, so the frontend can request shutdown independently of
the command queue.

## 4. Synchronous exchanges

The frontend uses `Mutex<ExchangeSession>` to allow one exchange at a time
and prevent new exchanges during shutdown. `ExchangeSession` tracks the next
exchange ID and the closing flag. All exchange operations share one ID
sequence starting at zero in each epoch.

`exchange()` and `exchange_with_local()` encode once for all neighbors.
The latter also decodes the outgoing payload locally. `neighborwise_exchange()`
prepares a separate payload per neighbor. `laplacian()` calls `exchange()`
once and combines decoded neighbor states with the original local array.
All four operations use the same Rust exchange machinery.

Neighbors must exchange compatible states in the same order. Synchronization
is local to each edge.

```mermaid
sequenceDiagram
    participant P as PyO3 frontend
    participant W as Worker
    participant T as Peer tasks
    P->>W: Exchange(id, data)
    W->>W: Validate and reserve one send slot per peer
    W->>T: Queue DATA frames
    T-->>W: Incoming DATA
    W->>W: Complete batch and advance ID
    W-->>P: Received states keyed by peer ID
```

Reserving all slots before sending prevents a full queue from causing a partial
broadcast. A [batch](../src/exchange.rs) completes with exactly one DATA frame
from each neighbor. The worker reuses its slot vector across exchanges.

A peer can send its next frame before the local application submits that
exchange. `EarlyMessages` buffers at most one such frame per peer. Duplicate
or unexpected exchange IDs are protocol errors.

## 5. Wire protocol and limits

Each [TCP frame](../src/tcp.rs) starts with a four-byte body length that
excludes the prefix itself. All integers are unsigned and big-endian.
After the TCP handshake, [message bodies](../src/message.rs) use these layouts.

| Message | Type (u8) | Fields after type |
| --- | ---: | --- |
| DATA | 0 | Exchange ID (u64), metadata length (u32), metadata, payload |
| FINISH | 2 | Next exchange ID (u64) |
| SWITCH | 3 | Next exchange ID (u64), new epoch (u64) |

FINISH and SWITCH carry the number of exchanges completed in the old epoch.
HELLO and SWITCH establish the epoch, so DATA frames omit it. There are no
per-DATA acknowledgments at the application layer.

The default limits per network are 64 MiB per message body and 128 MiB for
all early frames combined. `max_early_bytes` must be at least
`max_message_size`. DATA requires at least 13 bytes. Retaining a connection
across epochs requires room for a 17-byte SWITCH.

## 6. Buffer ownership

- **Send with `copy=True` (default).** Rust snapshots the encoded state.
  A broadcast shares the same reference-counted frame across writers.
- **Send with `copy=False`.** Rust owns the header and metadata and borrows
  the prepared NumPy payload. A private memoryview keeps its storage alive.
- **Receive.** A read-only `ReceivedBuffer` keeps Rust storage alive while
  Python memoryviews or NumPy views reference it. Transforms may allocate
  their own arrays.

**Borrowed storage must remain valid and unchanged until every writer releases
it.** Returning from an exchange or timing out does not guarantee this.
Mutating a shared view, resizing the array, or reusing a transform buffer
can cause undefined behavior. Use `copy=True` if storage may be reused.

## 7. Topology changes

The application coordinates `reconfigure()` at an idle exchange boundary.
All old neighbors must be connected. Participants choose the same strictly
increasing epoch. Joining nodes start at the new epoch. Departing nodes
can close gracefully. The listener, local port, and discovery mode stay unchanged.

| Neighbor | Action |
| --- | --- |
| Removed | Exchange FINISH and close the connection. |
| Retained | Exchange SWITCH and reuse the connection. Static addresses must stay unchanged. |
| Added | Connect with HELLO for the new epoch. |

The worker queues FINISH or SWITCH behind earlier DATA.
`DrainRequest.remaining` tracks neighbors still awaiting completion of
the local write or the matching peer message. The worker waits for both
conditions on every edge. It then creates a new peer layout, event
channel, and exchange context. Events from retired tasks must never enter
the new epoch.

Retained peers keep the **entire buffered reader** and TCP write half.
The reader may already hold bytes from the next epoch. Replacing it with
a fresh reader could lose those bytes.

Exchange IDs restart at zero. `reconfigure()` returns once all local neighbors
are registered. If retained connections cover the new set, even an empty one,
no additional connection events are needed.

## 8. Failure and shutdown

### Session failure

Local validation errors before submission leave the session usable. Losing an
established connection, violating the protocol, or failing an exchange or
reconfiguration after submission invalidates the session.

The frontend and worker share `SessionFailure`, an `Arc<OnceLock<String>>`.
The first recorded failure wins. A successful `reconfigure()` resets exchange
IDs and keeps the same failure record. A new `start()` creates a fresh record.

- If the worker detects a terminal error, it records the reason before
  replying to the caller and exits the event loop.
- If the frontend records the first failure, it calls `NetworkWorker::stop()`.
  The session remains invalid even if the worker just completed the operation.

On exit, the worker notifies pending callers and stops its peer tasks.
Applications must coordinate a restart. There is no transparent reconnection
or message replay.

### Graceful shutdown

By default, Python's `Network.close()` requests a drain. The worker queues
FINISH behind pending DATA and waits for local writes and matching FINISH
messages from neighbors. Neighbors may close at different times.

An incomplete initial setup, a failed session, or `close(timeout=0)` skips
the handshake. Even if the drain fails or times out, `CoreNetwork.close()`
requests a stop and joins the worker thread.

Both frontend failure and normal close use the same one-shot `stop_tx`.
A mutex protects the sender only during stop requests. The first call takes
the sender, so a later close can safely join the thread without signaling
again.
