# ConOps Architecture

This document describes the Rust-backed `Network` implementation and the design
invariants that should be preserved when modifying it. The public API and usage
examples are documented in the [README](../README.md).

## 1. Design goals

ConOps provides synchronous, decentralized, neighbor-to-neighbor exchanges for
distributed consensus, optimization, and learning.

The design is based on:

- Persistent TCP connections between neighboring nodes, with no central server.
- Automatic exchange IDs and one synchronous exchange at a time per node.
- A fixed neighbor set within each topology epoch, with coordinated changes
  between exchanges.
- Low communication overhead, including shared send buffers and optional
  payload borrowing.
- Fail-fast behavior after an established connection or a submitted operation
  fails.

The Rust backend separates connection configuration from normal data exchange.
Node discovery, topology changes, and graceful shutdown are control operations,
not part of every DATA exchange.

`LiteNetwork` is the independent Python/ZeroMQ implementation retained for
compatibility. The rest of this document covers only `Network`.

## 2. Architectural overview

Each `Network` has a Python interface and a Rust runtime running on a dedicated
background thread. The public API is synchronous even though the backend uses
asynchronous I/O.

```mermaid
flowchart TB
    P["Python Network<br/>Transforms and consensus operations"]
    F["PyO3 CoreNetwork<br/>Validation, exchange IDs, buffer ownership"]
    W["Network worker<br/>Tokio current-thread runtime"]
    S["ConnectionSetup"]
    D["UDP discovery"]
    X["ExchangeContext"]
    C["PeerConnections"]
    R["Reader and writer tasks"]
    T["Persistent TCP connections"]

    P <-->|"NumPy arrays"| F
    F <-->|"Commands and replies"| W
    W --- S
    S --- D
    W --- X
    W --- C
    C <-->|"Outbound frames and peer events"| R
    R <--> T
```

The Python layer prepares outgoing arrays and reconstructs incoming arrays
using the configured transform. The PyO3 layer validates inputs, manages Python
buffer ownership, and submits commands to the backend. Rust releases its
attachment to the Python interpreter while waiting for blocking command replies.

The worker owns connection management, the exchange context, and the network
state machine. Each TCP connection is split into a reader task and a writer
task. They communicate with the worker through Tokio channels. A single
current-thread Tokio runtime can drive all the peer tasks of one network
instance without creating an operating-system thread per connection.

### Source layout

| File | Responsibility |
| --- | --- |
| `python/conops/network.py` | Public Rust-backed API, transforms, endpoint preparation, and consensus helpers. |
| `python/conops/_core.pyi` | Python type declarations for the Rust extension. |
| `python/conops/graph.py` | Convenience representation of graph topologies and weights. |
| `python/conops/transform.py` | Encoding and decoding of application states. |
| `src/lib.rs` | PyO3 extension registration. |
| `src/network.rs` | Python/Rust boundary, worker, connection management, exchange coordination, and topology reconfiguration. |
| `src/exchange.rs` | Peer layouts, exchange batches, and early-message buffering. |
| `src/discovery.rs` | UDP neighbor discovery. |
| `src/message.rs` | Binary DATA, FINISH, and SWITCH message encoding and decoding. |
| `src/tcp.rs` | Length-prefixed TCP framing, buffered reads, and vectored writes. |

The graph and transform utilities remain separate from the transport. The Rust
backend exchanges encoded states rather than implementing optimization algorithms.

## 3. Connection setup

A node starts a TCP listener and establishes one connection with each configured
neighbor. Connections are bidirectional. To avoid simultaneous connection
attempts for the same edge, the node with the lexicographically smaller ID
initiates the connection.

There are two configuration modes:

- **Automatic discovery:** UDP scouting locates neighbors. Multicast SCOUT
  messages and unicast HELLO responses advertise TCP listening endpoints.
  Discovery messages are filtered by group ID and node ID.
- **Static configuration:** the application supplies TCP endpoints explicitly,
  bypassing UDP discovery.

UDP HELLO messages are part of discovery and are distinct from the TCP
handshake. Once a TCP connection is established, each endpoint sends a
length-prefixed UTF-8 handshake:

```text
HELLO4 <epoch> <node_id>
```

The handshake checks the remote epoch and identity. Peer registration also
checks the configured neighbor set, connection direction, and duplicate
connections. The node ID and group ID are protocol identifiers, not
authentication credentials.

When a network interface is specified, its IPv4 address is used for binding;
the operating system still determines the actual routing path. TCP_NODELAY is
enabled on connected sockets.

`start()` starts the worker and listener. It does not imply that all neighbors
are connected. `wait_connected()` waits for the configured neighbor set to be
registered. Connection attempts can be retried during configuration; normal
exchange does not transparently reconnect failed peers.

## 4. Wire protocol

TCP provides an ordered byte stream, not application message boundaries.
Every frame begins with a four-byte unsigned big-endian length describing
the number of following bytes, excluding the length prefix itself.

After the TCP handshake, message bodies use the following layouts. All
multi-byte integer fields are big-endian.

| Message | Type (u8) | Body after type | Body size including type |
| --- | ---: | --- | --- |
| DATA | 0 | exchange ID (u64), metadata length (u32), metadata, payload | 13 bytes + metadata + payload |
| FINISH | 2 | next exchange ID (u64) | 9 bytes |
| SWITCH | 3 | next exchange ID (u64), new epoch (u64) | 17 bytes |

Type 1 is unused (formerly ACK).

- **DATA** carries one encoded state associated with an exchange ID.
- **FINISH** terminates the current connection after both sides have agreed
  on the final exchange count.
- **SWITCH** terminates the current epoch without closing the TCP connection.

The next exchange ID in FINISH and SWITCH is the number of completed
exchanges in the old epoch, counting from zero. A newly configured epoch starts
its exchange IDs again at zero. The epoch is negotiated during HELLO or SWITCH;
it is not repeated in each DATA frame.

`FrameReader` must be maintained for the entire underlying TCP connection.
Its buffered reader may already contain bytes from the next frame. A
successful write may also be partial, so the TCP helpers ensure that all
remaining prefix, metadata, and payload bytes are written before returning.

## 5. Worker state machine

The main event loop in `run_network()` selects events according to its current
phase.

```mermaid
stateDiagram-v2
    [*] --> Configuring
    Configuring --> Exchanging: First successful exchange submission
    Configuring --> Draining: Close or reconfigure from ready topology
    Exchanging --> Draining: Close or reconfigure
    Draining --> Configuring: Reconfigure and install new epoch
    Draining --> Drained: Graceful shutdown complete
    Drained --> [*]: Stop
```

| Phase | Responsibility |
| --- | --- |
| `Configuring` | Accept connections, perform discovery and retries, and register the configured neighbors. During reconfiguration, wait for the new neighbor set before replying to the caller. |
| `Exchanging` | Process application commands and peer events. The topology is frozen; discovery and connection setup are inactive. |
| `Draining` | Finish the old exchange epoch using FINISH or SWITCH and wait for the corresponding peer boundaries. |
| `Drained` | Graceful shutdown is complete; await resource cleanup. |

The diagram represents normal transitions. An explicit stop or terminal error
can also terminate the worker. Closing an incompletely initialized network
does not require a FINISH handshake.

The main worker has three primary state holders:

- `ConnectionSetup`: discovery, candidate addresses, and in-progress
  connections.
- `PeerConnections`: local peer indices, live connections, and the peer
  layout for the current epoch.
- `ExchangeContext`: the next exchange ID, pending batch, reusable receive
  slots, and early messages.

## 6. Synchronous exchanges

All communication operations share one internal exchange-ID sequence per
epoch. `exchange()` sends the same state to every neighbor, while
`neighborwise_exchange()` can send different states to different neighbors.
The Python consensus helpers use these exchange operations internally.

```mermaid
sequenceDiagram
    participant P as Python caller
    participant W as Network worker
    participant N as Neighbor tasks
    P->>W: Exchange(exchange_id, data)
    W->>W: Prepare batch and reserve send slots
    W->>N: Queue DATA frames
    N-->>W: Peer DATA events
    W->>W: Complete batch and advance exchange ID
    W-->>P: Received states
```

The Rust frontend serializes exchanges and the worker maintains one pending
batch. Before submitting DATA, the worker validates the session and reserves
an outbound queue slot for every neighbor. This avoids submitting only part
of a broadcast when a queue cannot accept a frame.

Peer IDs are mapped to local integer indices, not sent on the wire for every
exchange. A shared `PeerLayout` is used to index batch slots. A complete batch
moves the received `Bytes` into a result map keyed by node ID and recycles
the slot vector for the next exchange.

Neighboring nodes must perform compatible exchanges in the same logical order.
A node can receive DATA for the next local exchange before its application
has submitted that exchange. `EarlyMessages` stores at most one such frame
per peer, subject to an aggregate byte budget. Unexpected, duplicate, or
out-of-order exchange IDs are treated as protocol errors.

This is neighbor-local synchronization, not a global process barrier.

## 7. Memory ownership and copy behavior

### Outgoing DATA

The Python transform produces metadata and a contiguous prepared NumPy payload
viewed as bytes. A non-contiguous input or a transform may require its own
allocation regardless of the Rust copy option.

| Mode | Sender ownership |
| --- | --- |
| `copy=True` (default) | An independent Rust `Bytes` snapshot containing the DATA header, metadata, and payload. |
| `copy=False` | An owned protocol header and metadata, plus a borrowed prepared NumPy payload. |

Broadcasting an owned frame clones reference-counted `Bytes`, not its complete
allocation. Broadcasting a borrowed frame shares an `Arc<BorrowedFrame>`.
Each writer retains its frame until it finishes using it. Vectored writes
allow the length prefix, frame header, and payload to be submitted without
concatenating them into another large buffer.

`BorrowedFrame` contains a private Python memoryview, a raw payload pointer,
and a payload length. The memoryview keeps the actual prepared array and its
storage alive. The writer reads the underlying bytes directly without calling
Python APIs. The `Send` and `Sync` implementations depend on the storage
remaining valid, stable, and immutable throughout its use.

**Important:** a buffer export preserves lifetime, not immutability.
`copy=False` is an opt-in borrowing contract, not a Python or Rust write
lock. Callers must not mutate, resize, or invalidate the exported storage,
including through aliases or reused transform buffers. Returning from an
exchange or receiving a timeout does not establish that background writers
have released the payload. Use new arrays for updates, or retain `copy=True`
when reusing writable storage. Violating the borrowing contract may cause
undefined behavior, not just corrupted messages.

### Incoming DATA

Rust receives a frame into `Bytes` storage. Message decoding and batch
collection move or slice that storage without copying the DATA body. The
frontend wraps the received storage in a read-only `ReceivedBuffer`, exposing
Python's buffer protocol so that Python memoryviews and NumPy views can keep
the backing allocation alive.

Metadata is extracted on the Python side and transforms may allocate their
decoded results. This design avoids unnecessary copies at the Python/Rust
boundary; it does not imply kernel-level zero-copy TCP or allocation-free
application processing.

The unsafe memory operations are concentrated in the FFI and borrowed-buffer
interfaces. Changes there must preserve the ownership, lifetime, and
immutability invariants.

## 8. Dynamic topology

A topology epoch identifies a frozen communication graph. The application is
responsible for coordinating topology changes at compatible exchange
boundaries and choosing the same increasing epoch for participating neighbors.

`reconfigure()` accepts a new neighbor set and waits for its required
connections. It preserves the listener, runtime, and discovery mode.

For a change from neighbor set `N_old` to `N_new`:

| Neighbor category | Operation |
| --- | --- |
| Removed: `N_old - N_new` | Exchange FINISH and close the old TCP connection. |
| Retained: `N_old & N_new` | Exchange SWITCH with the final exchange count and new epoch; preserve the TCP connection. |
| Added: `N_new - N_old` | Establish a new TCP connection with a HELLO handshake for the new epoch. |

Reconfiguration consists of the following steps:

1. Validate the proposed epoch, topology, and endpoint configuration.
2. At an idle exchange boundary, enqueue FINISH or SWITCH for each old
   neighbor. An early boundary message is recorded and checked against the
   local transition when it is requested.
3. Wait for local boundary writes and matching incoming boundary messages.
   FINISH and SWITCH are ordered behind previously queued DATA.
4. Stop old reader and writer tasks. For retained peers, recover the buffered
   reader and the TCP write half without closing the connection.
5. Create a new peer layout, peer-event channel, and exchange context.
   Reattach retained connections to new tasks with the new local peer indices.
6. Configure newly added neighbors and return once all locally required
   connections are registered.

Reusing the whole buffered reader is essential: the remote endpoint may
already have transmitted data for the new epoch. Dropping or rewrapping only
the TCP read half could discard prefetched bytes.

If no new connections are required, the reconfiguration can complete without
waiting for connection events. This includes a transition to an empty
neighbor set.

Retained peers keep their existing endpoints; in static mode their configured
addresses must not change during reconfiguration. The same discovery mode
and local listening port are retained. A newly joining node can start at the
new epoch, while a departing node can gracefully close. Applications must
coordinate these changes; ConOps does not implement distributed topology
agreement or a separate control-plane service.

## 9. Failure handling and shutdown

The backend is fail-fast rather than a transparent recovery layer. Established
connection loss, malformed messages, inconsistent exchange or epoch
boundaries, and failed submitted exchanges or reconfigurations invalidate the
current communication session. A terminal failure is published to the
frontend, pending callers are notified, and the worker stops its peer tasks.

Initial connection failures may be retried while configuring. Local input
validation failures can be rejected before changing backend state. Once a
transition is submitted, recovery from failure requires application-level
coordination and a restart.

For normal shutdown, `Network.close()` first attempts a graceful drain and
then stops the runtime and closes resources. FINISH is queued after previously
submitted DATA. The worker waits for local FINISH writes and matching remote
FINISH messages, checking the final exchange counts. There is no per-DATA
application-level ACK or message replay. An immediate close skips the drain.

Graceful shutdown does not guarantee delivery after a process crash or an
unrecoverable network failure.

## 10. Resource limits

The default maximum encoded message body is 64 MiB, excluding the four-byte
TCP frame length. The default aggregate early-message budget is 128 MiB.
Both are configurable per network instance. The message limit must accommodate
the protocol header; reconfiguration with retained connections also requires
room for a 17-byte SWITCH body.

Bounded outbound and peer-event channels provide queue limits. Early-message
limits are independent of those queue capacities. These are safeguards, not a
guarantee of a fixed total process memory bound.

In steady-state exchange, the implementation reuses TCP connections, reader
buffers, peer layouts, and batch slot storage. Connection setup, peer-index
remapping, and epoch coordination remain off the normal DATA path.

## 11. Maintenance invariants

When changing the implementation, preserve the following properties:

- At most one local exchange is active, with one ordered DATA stream per peer.
- Every completed exchange contains exactly one message from each expected
  neighbor.
- Peer indices and event channels belong to their current topology layout;
  events from retired tasks must not affect a new epoch.
- Each reader retains its buffered input for the lifetime of its TCP connection,
  including across SWITCH.
- Boundary messages are not per-DATA acknowledgments. FINISH closes the
  connection; SWITCH retains it only when both sides agree on the transition.
- Borrowed Python storage remains valid and immutable until all Rust frame
  references are released; received views retain their backing storage.
- Timeouts and terminal errors must unblock waiting callers rather than silently
  continue a failed session.
- New control features should not add per-exchange coordination or payload
  copies without a clear need.

These invariants are more important than individual implementation details,
which may evolve as the backend is refined.
