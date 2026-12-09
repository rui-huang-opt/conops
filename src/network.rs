use std::{
    collections::{HashMap, HashSet},
    ffi::{c_int, c_void},
    future, io,
    net::Ipv4Addr,
    ptr,
    sync::{Arc, Mutex, MutexGuard, mpsc},
    thread,
    time::{Duration, Instant},
};

use bytes::Bytes;
use log::{info, warn};
use numpy::PyReadonlyArray1;
use pyo3::{
    exceptions::{PyBufferError, PyRuntimeError, PyTimeoutError, PyValueError},
    ffi,
    prelude::*,
    types::{PyBytes, PyDict, PyMemoryView, PyTuple},
};
use tokio::{
    io::AsyncWriteExt,
    net::{TcpListener, TcpSocket, TcpStream, tcp::OwnedReadHalf, tcp::OwnedWriteHalf},
    sync::{mpsc as async_mpsc, oneshot},
    task::JoinHandle,
    time::{MissedTickBehavior, interval, timeout},
};

use crate::discovery::Discovery;
use crate::exchange::{Batch, EarlyMessages, PeerIndex, PeerLayout};
use crate::message;
use crate::tcp::{FrameReader, recv_message, send_message, send_message_parts};

const HELLO_MAX_SIZE: usize = 1024;
const DEFAULT_MAX_MESSAGE_SIZE: usize = 64 * 1024 * 1024;
const SEND_QUEUE_SIZE: usize = 32;
const EVENT_QUEUE_SIZE: usize = 64;

// Drain only already-ready events, without delaying the first message.
const EVENT_BATCH_LIMIT: usize = 16;

const EARLY_MAX_MESSAGES: usize = 128;
const DEFAULT_MAX_EARLY_BYTES: usize = 128 * 1024 * 1024;

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const COMMAND_TIMEOUT: Duration = Duration::from_secs(2);
const CONNECT_RETRY_INTERVAL: Duration = Duration::from_secs(2);

/// Limits are per Network instance, not global process settings.
#[derive(Clone, Copy)]
struct NetworkConfig {
    max_message_size: usize,
    max_early_bytes: usize,
}

impl NetworkConfig {
    fn validate(&self) -> PyResult<()> {
        if self.max_message_size < message::HEADER_SIZE + 4
            || self.max_message_size > u32::MAX as usize
        {
            return Err(PyValueError::new_err(
                "max_message_size must be between 13 and 4294967295 bytes",
            ));
        }

        if self.max_early_bytes < self.max_message_size {
            return Err(PyValueError::new_err(
                "max_early_bytes must be >= max_message_size",
            ));
        }

        Ok(())
    }
}

type Reply = mpsc::Sender<Result<(), String>>;
type ExchangeResult = Result<HashMap<String, Bytes>, String>;
type ExchangeReply = mpsc::Sender<ExchangeResult>;

/// A read-only Python buffer backed by a Rust Bytes allocation.
/// Python memoryview and NumPy references keep this owner alive.
#[pyclass(frozen)]
struct ReceivedBuffer {
    data: Bytes,
}

#[pymethods]
impl ReceivedBuffer {
    // SAFETY: `data` is immutable and owned by this object.
    // The exported Py_buffer holds a strong reference to `slf`,
    // so `data` cannot be freed until the consumer releases its view.
    // No reallocations are possible.
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("Null buffer view"));
        }
        if flags & ffi::PyBUF_WRITABLE != 0 {
            return Err(PyBufferError::new_err("Buffer is read-only"));
        }

        let (data_ptr, data_len) = {
            let owner = slf.borrow();
            (owner.data.as_ptr(), owner.data.len() as isize)
        };

        unsafe {
            (*view).buf = data_ptr as *mut c_void;
            (*view).len = data_len;
            (*view).readonly = 1;
            (*view).itemsize = 1;
            (*view).format = if flags & ffi::PyBUF_FORMAT != 0 {
                c"B".as_ptr() as *mut _
            } else {
                ptr::null_mut()
            };
            (*view).ndim = 1;
            (*view).shape = if flags & ffi::PyBUF_ND != 0 {
                &mut (*view).len
            } else {
                ptr::null_mut()
            };
            (*view).strides = if flags & ffi::PyBUF_STRIDES == ffi::PyBUF_STRIDES {
                &mut (*view).itemsize
            } else {
                ptr::null_mut()
            };
            (*view).suboffsets = ptr::null_mut();
            (*view).internal = ptr::null_mut();
            // Move a strong Python reference into the Py_buffer.
            (*view).obj = slf.into_any().into_ptr();
        }
        Ok(())
    }
}

enum Command {
    Connect {
        peer_id: String,
        address: String,
        reply: Reply,
    },
    Peers {
        reply: mpsc::Sender<Vec<String>>,
    },
    Exchange {
        exchange_id: u64,
        data: ExchangeData,
        reply: ExchangeReply,
    },
    CancelExchange {
        exchange_id: u64,
    },
    Drain {
        deadline: Instant,
        reply: Reply,
    },
}

// Owned frames keep the existing copy=True / broadcast representation.
// Borrowed frames keep their actual Python exporter alive through a private
// memoryview. Clones share one owner through Arc.
#[derive(Clone)]
enum DataFrame {
    Owned(Bytes),
    Borrowed(Arc<BorrowedFrame>),
}

impl From<Bytes> for DataFrame {
    fn from(frame: Bytes) -> Self {
        Self::Owned(frame)
    }
}

/// A small owned protocol head plus an exported, immutable-by-contract payload.
///
/// The private memoryview owns a buffer export of the *prepared* NumPy uint8
/// array, not merely the user's original state. It keeps temporary contiguous
/// arrays and their base owners alive. It is never exposed to Python callers,
/// so callers cannot release this memoryview while a writer still uses it.
///
/// This is an opt-in borrowing contract, NOT a lock: copy=False callers must
/// not mutate, resize, or invalidate the exported storage (including through
/// aliases / reused Transform buffers), even after exchange return or timeout.
/// In this first API there is no send-completion handle: use fresh arrays for
/// subsequent updates, or keep copy=True when reusing writable storage.
struct BorrowedFrame {
    head: Bytes,
    _owner: Py<PyMemoryView>,
    payload_ptr: *const u8,
    payload_len: usize,
}

// SAFETY: new() requires the exporter to remain immutable and at a stable
// address until the last Arc is dropped. _owner keeps the export alive, and
// worker threads only read its bytes; they never call Python APIs through it.
// Py<T> handles deferred decref when dropped on a detached worker thread.
// Python references alone do NOT provide immutability: this relies on the
// explicitly documented copy=False caller contract (as non-copy I/O does).
unsafe impl Send for BorrowedFrame {}
// SAFETY: the same ownership / immutability invariant permits concurrent reads.
unsafe impl Sync for BorrowedFrame {}

impl BorrowedFrame {
    /// # Safety
    /// `payload` must be the contiguous byte storage exported by `object`.
    /// Its contents and address must not change, even via an alias, until all
    /// queue and writer references have been released.
    unsafe fn new(head: Bytes, object: &Bound<'_, PyAny>, payload: &[u8]) -> PyResult<Self> {
        let owner = PyMemoryView::from(object)?.unbind();
        Ok(Self {
            head,
            _owner: owner,
            payload_ptr: payload.as_ptr(),
            payload_len: payload.len(),
        })
    }

    fn payload(&self) -> &[u8] {
        if self.payload_len == 0 {
            return &[];
        }
        // SAFETY: new() established the buffer/export invariants above. The
        // returned slice is tied to &self; the writer holds its Arc across the
        // entire async send, including partial writes and backpressure waits.
        unsafe { std::slice::from_raw_parts(self.payload_ptr, self.payload_len) }
    }
}

// Both broadcast and neighborwise can borrow their prepared payloads;
// the same frame representation and wire protocol are used for both.
enum ExchangeData {
    Broadcast(DataFrame),
    Neighborwise(HashMap<String, DataFrame>),
}

impl ExchangeData {
    fn for_peer(&self, peer_id: &str) -> Option<&DataFrame> {
        match self {
            Self::Broadcast(frame) => Some(frame),
            Self::Neighborwise(frames) => frames.get(peer_id),
        }
    }
}

struct Established {
    peer_id: String,
    stream: TcpStream,
    outgoing: bool,
    reply: Option<Reply>,
}

// A connection attempt always reports completion, so 'connecting' gets cleared even if TCP/HELLO fails.
// Incoming accepted connections have no attempt ID.
enum ConnectEvent {
    Established(Established),
    Failed {
        peer_id: String,
        reason: String,
        reply: Option<Reply>,
    },
}

async fn connect_tcp(address: &str, interface: Option<Ipv4Addr>) -> io::Result<TcpStream> {
    let Some(ip) = interface else {
        return TcpStream::connect(address).await;
    };

    let mut last_error = io::Error::new(
        io::ErrorKind::AddrNotAvailable,
        "No IPv4 address available for TCP connection",
    );

    for target in tokio::net::lookup_host(address)
        .await?
        .filter(|addr| addr.is_ipv4())
    {
        let socket = TcpSocket::new_v4()?;
        socket.bind((ip, 0).into())?;

        match socket.connect(target).await {
            Ok(stream) => return Ok(stream),
            Err(err) => last_error = err,
        }
    }

    Err(last_error)
}

// Connection setup is shared by explicit and discovered connections.
fn start_connect(
    my_id: &str,
    peer_id: String,
    addresses: Vec<String>,
    events: async_mpsc::UnboundedSender<ConnectEvent>,
    reply: Option<Reply>,
    interface: Option<Ipv4Addr>,
) {
    let my_id = my_id.to_owned();
    tokio::spawn(async move {
        let mut last_error = "No candidate addresses".to_owned();
        let mut connected = None;

        for address in addresses {
            let attempt = timeout(CONNECT_TIMEOUT, async {
                let stream = connect_tcp(&address, interface).await?;
                handshake(stream, &my_id).await
            })
            .await;

            match attempt {
                Ok(Ok((actual_id, stream))) if actual_id == peer_id => {
                    connected = Some(stream);
                    break;
                }
                Ok(Ok((actual_id, _))) => {
                    last_error = format!("Expected {peer_id}, got {actual_id} at {address}");
                }
                Ok(Err(err)) => last_error = format!("{address}: {err}"),
                Err(_) => last_error = format!("{address}: connection timed out"),
            }
        }

        let event = match connected {
            Some(stream) => ConnectEvent::Established(Established {
                peer_id,
                stream,
                outgoing: true,
                reply,
            }),
            None => ConnectEvent::Failed {
                peer_id,
                reason: last_error,
                reply,
            },
        };

        if let Err(err) = events.send(event) {
            // Ensure a blocking Python connect() does not wait unnecessarily
            // when the Tokio event loop has already shut down.
            match err.0 {
                ConnectEvent::Established(e) => {
                    if let Some(reply) = e.reply {
                        let _ = reply.send(Err("Network is stopping".into()));
                    }
                }
                ConnectEvent::Failed {
                    reply: Some(reply), ..
                } => {
                    let _ = reply.send(Err("Network is stopping".into()));
                }
                _ => {}
            }
        }
    });
}

enum PeerEvent {
    Data {
        peer: PeerIndex,
        session: u64,
        exchange_id: u64,
        data: Bytes,
    },
    Finish {
        peer: PeerIndex,
        session: u64,
        next_id: u64,
    },
    FinishSent {
        peer: PeerIndex,
        session: u64,
    },
    Closed {
        peer: PeerIndex,
        session: u64,
        reason: String,
    },
}

// DATA retains an owned snapshot or a borrowed exporter.
enum Outbound {
    Data(DataFrame),
    Finish(u64),
}

struct PeerConnection {
    sender: async_mpsc::Sender<Outbound>,
    reader: JoinHandle<()>,
    writer: JoinHandle<()>,
    session: u64,
    next_recv_id: u64,
    received_finish: Option<u64>,
    finish_sent: bool,
}

/// Stable names/indices plus the currently live sessions. The fixed layout is
/// shared by all exchanges; manual-mode layouts change only at connect/close.
struct PeerConnections {
    ids: Vec<String>,
    indices: HashMap<String, PeerIndex>,
    live: HashMap<PeerIndex, PeerConnection>,
    layout: Arc<PeerLayout>,
    fixed: bool,
}

impl PeerConnections {
    fn new(expected: Option<&HashSet<String>>) -> Self {
        let mut ids: Vec<String> = expected
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default();
        ids.sort();
        let indices = ids
            .iter()
            .enumerate()
            .map(|(i, id)| (id.clone(), i))
            .collect();
        let layout = Arc::new(PeerLayout::new(
            ids.iter()
                .enumerate()
                .map(|(i, id)| (i, id.clone()))
                .collect(),
        ));
        Self {
            ids,
            indices,
            live: HashMap::new(),
            layout,
            fixed: expected.is_some(),
        }
    }

    fn index(&self, id: &str) -> Option<PeerIndex> {
        self.indices.get(id).copied()
    }

    fn intern(&mut self, id: &str) -> PeerIndex {
        if let Some(index) = self.index(id) {
            return index;
        }
        let index = self.ids.len();
        self.ids.push(id.to_owned());
        self.indices.insert(id.to_owned(), index);
        index
    }

    fn contains_id(&self, id: &str) -> bool {
        self.index(id)
            .is_some_and(|index| self.live.contains_key(&index))
    }

    fn refresh_manual_layout(&mut self) {
        if !self.fixed {
            self.layout = Arc::new(PeerLayout::new(
                self.live
                    .keys()
                    .map(|&i| (i, self.ids[i].clone()))
                    .collect(),
            ));
        }
    }
}

struct PendingExchange {
    batch: Batch,
    reply: ExchangeReply,
}

/// Terminal operation for graceful session shutdown.
struct DrainRequest {
    deadline: Instant,
    reply: Reply,
    next_id: u64,
}

async fn handshake(mut stream: TcpStream, my_id: &str) -> io::Result<(String, TcpStream)> {
    stream.set_nodelay(true)?;
    // The DATA/ACK frame layout changed: reject peers speaking the old protocol.
    let hello = format!("HELLO3 {my_id}");
    send_message(&mut stream, hello.as_bytes(), HELLO_MAX_SIZE).await?;

    let buffer = recv_message(&mut stream, HELLO_MAX_SIZE).await?;
    let text = std::str::from_utf8(&buffer)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Invalid UTF-8 in HELLO"))?;
    let peer_id = text
        .strip_prefix("HELLO3 ")
        .filter(|id| !id.is_empty() && !id.contains(char::is_whitespace))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Invalid HELLO"))?;

    if peer_id == my_id {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Self connection",
        ));
    }
    Ok((peer_id.to_owned(), stream))
}

// The buffered reader lives for the entire TCP session.
async fn read_peer(
    reader: OwnedReadHalf,
    peer: PeerIndex,
    session: u64,
    max_message_size: usize,
    events: async_mpsc::Sender<PeerEvent>,
) {
    let mut reader = FrameReader::new(reader);

    loop {
        let received = async {
            let frame = reader.recv(max_message_size).await?;
            message::decode(frame)
        }
        .await;

        let event = match received {
            Ok(message::Message::Data {
                exchange_id,
                payload,
            }) => PeerEvent::Data {
                peer,
                session,
                exchange_id,
                data: payload,
            },

            Ok(message::Message::Finish { next_id }) => {
                let _ = events
                    .send(PeerEvent::Finish {
                        peer,
                        session,
                        next_id,
                    })
                    .await;

                return;
            }

            Err(err) => {
                let _ = events
                    .send(PeerEvent::Closed {
                        peer,
                        session,
                        reason: err.to_string(),
                    })
                    .await;

                return;
            }
        };

        if events.send(event).await.is_err() {
            return;
        }
    }
}

async fn write_peer(
    mut writer: OwnedWriteHalf,
    mut outbound: async_mpsc::Receiver<Outbound>,
    peer: PeerIndex,
    session: u64,
    max_message_size: usize,
    events: async_mpsc::Sender<PeerEvent>,
) {
    while let Some(frame) = outbound.recv().await {
        let result = match frame {
            Outbound::Data(DataFrame::Owned(data)) => {
                send_message(&mut writer, &data, max_message_size).await
            }

            Outbound::Data(DataFrame::Borrowed(frame)) => {
                send_message_parts(&mut writer, &frame.head, frame.payload(), max_message_size)
                    .await
            }

            Outbound::Finish(next_id) => {
                let frame = message::encode_finish(next_id);

                let result = async {
                    send_message(&mut writer, &frame, max_message_size).await?;

                    writer.shutdown().await
                }
                .await;

                let event = match result {
                    Ok(()) => PeerEvent::FinishSent { peer, session },

                    Err(err) => PeerEvent::Closed {
                        peer,
                        session,
                        reason: err.to_string(),
                    },
                };

                let _ = events.send(event).await;

                return;
            }
        };

        if let Err(err) = result {
            let _ = events
                .send(PeerEvent::Closed {
                    peer,
                    session,
                    reason: err.to_string(),
                })
                .await;

            return;
        }
    }
}

fn register_peer(
    node_id: &str,
    expected: Option<&HashSet<String>>,
    peers: &mut PeerConnections,
    next_session: &mut u64,
    max_message_size: usize,
    events: &async_mpsc::Sender<PeerEvent>,
    established: Established,
) -> Option<PeerIndex> {
    let Established {
        peer_id,
        stream,
        outgoing,
        reply,
    } = established;

    let mut registered = None;

    let result = if expected.is_some_and(|allowed| !allowed.contains(&peer_id)) {
        Err(format!("Peer {peer_id} is not in configured neighbors"))
    } else if outgoing != (node_id < peer_id.as_str()) {
        Err("Unexpected connection direction".to_owned())
    } else if peers.contains_id(&peer_id) {
        Err(format!("Duplicate connection: {peer_id}"))
    } else {
        let index = peers.intern(&peer_id);

        *next_session += 1;
        let session = *next_session;

        let (reader, writer) = stream.into_split();
        let (sender, outbound) = async_mpsc::channel(SEND_QUEUE_SIZE);

        let reader_task = tokio::spawn(read_peer(
            reader,
            index,
            session,
            max_message_size,
            events.clone(),
        ));

        let writer_task = tokio::spawn(write_peer(
            writer,
            outbound,
            index,
            session,
            max_message_size,
            events.clone(),
        ));

        peers.live.insert(
            index,
            PeerConnection {
                sender,
                reader: reader_task,
                writer: writer_task,
                session,
                next_recv_id: 0,
                received_finish: None,
                finish_sent: false,
            },
        );

        peers.refresh_manual_layout();

        registered = Some(index);

        info!("[{node_id}] Connected to {peer_id}");

        Ok(())
    };

    if let Some(reply) = reply {
        let _ = reply.send(result);
    }

    registered
}

fn complete_exchange(
    pending: &mut Option<PendingExchange>,
    next_exchange_id: &mut u64,
    recycled_slots: &mut Vec<Option<Bytes>>,
) -> Result<(), String> {
    if !pending
        .as_ref()
        .is_some_and(|active| active.batch.is_complete())
    {
        return Ok(());
    }

    let active = pending.take().expect("checked pending exchange");

    debug_assert_eq!(active.batch.exchange_id(), *next_exchange_id);

    let (results, slots) = active.batch.take().expect("checked complete batch");

    *recycled_slots = slots;
    *next_exchange_id += 1;

    active
        .reply
        .send(Ok(results))
        .map_err(|_| "Exchange caller stopped waiting".to_owned())
}

fn queue_finish(peers: &PeerConnections, next_id: u64) -> Result<(), String> {
    let mut permits = Vec::with_capacity(peers.live.len());

    for (&index, peer) in &peers.live {
        if peer.next_recv_id != next_id {
            return Err(format!(
                "Cannot finish: exchange count mismatch with {}",
                peers.ids[index]
            ));
        }

        if peer.received_finish.is_some_and(|id| id != next_id) {
            return Err(format!(
                "Final exchange count mismatch with {}",
                peers.ids[index]
            ));
        }

        let permit = peer
            .sender
            .try_reserve()
            .map_err(|err| format!("Cannot queue FINISH to {}: {err}", peers.ids[index]))?;

        permits.push(permit);
    }

    for permit in permits {
        permit.send(Outbound::Finish(next_id));
    }

    Ok(())
}

fn drain_complete(drain: &DrainRequest, peers: &PeerConnections) -> bool {
    peers
        .live
        .values()
        .all(|peer| peer.finish_sent && peer.received_finish == Some(drain.next_id))
}

fn handle_peer_event(
    event: PeerEvent,
    peers: &mut PeerConnections,
    early: &mut EarlyMessages,
    pending: &mut Option<PendingExchange>,
    next_exchange_id: &mut u64,
    recycled_slots: &mut Vec<Option<Bytes>>,
    quiescing: bool,
) -> Result<(), String> {
    let (peer, session) = match &event {
        PeerEvent::Data { peer, session, .. }
        | PeerEvent::Finish { peer, session, .. }
        | PeerEvent::FinishSent { peer, session }
        | PeerEvent::Closed { peer, session, .. } => (*peer, *session),
    };

    let Some(connection) = peers.live.get_mut(&peer) else {
        return Ok(());
    };

    if connection.session != session {
        return Ok(());
    }

    let peer_id = &peers.ids[peer];

    match event {
        PeerEvent::Data {
            exchange_id, data, ..
        } => {
            if quiescing {
                return Err(format!("Received DATA from {peer_id} during shutdown"));
            }

            if connection.received_finish.is_some() {
                return Err(format!("Received DATA from {peer_id} after FINISH"));
            }

            if exchange_id != connection.next_recv_id {
                return Err(format!(
                    "Unexpected exchange ID from {peer_id}: \
                     expected {}, got {exchange_id}",
                    connection.next_recv_id
                ));
            }

            let next_recv_id = exchange_id
                .checked_add(1)
                .ok_or_else(|| format!("Exchange ID exhausted for {peer_id}"))?;

            let current = *next_exchange_id;

            let result = match pending.as_mut() {
                Some(active) if exchange_id == current => active.batch.insert(peer, data),

                Some(active)
                    if current.checked_add(1) == Some(exchange_id)
                        && active.batch.has_received(peer) =>
                {
                    early.insert(exchange_id, peer, data)
                }

                None if exchange_id == current => early.insert(exchange_id, peer, data),

                _ => {
                    return Err(format!(
                        "Unexpected exchange ID from {peer_id}: \
                         local exchange is {current}, \
                         received {exchange_id}"
                    ));
                }
            };

            result.map_err(|err| format!("Invalid DATA from {peer_id}: {err}"))?;

            connection.next_recv_id = next_recv_id;

            complete_exchange(pending, next_exchange_id, recycled_slots)?;
        }

        PeerEvent::Finish { next_id, .. } => {
            if connection.received_finish.is_some() {
                return Err(format!("Duplicate FINISH from {peer_id}"));
            }

            if next_id != connection.next_recv_id {
                return Err(format!(
                    "Invalid FINISH from {peer_id}: \
                     expected {}, got {next_id}",
                    connection.next_recv_id
                ));
            }

            let expected = match pending.as_ref() {
                Some(active) if active.batch.has_received(peer) => next_exchange_id
                    .checked_add(1)
                    .ok_or_else(|| "Exchange ID exhausted".to_owned())?,

                Some(_) => {
                    return Err(format!(
                        "Peer {peer_id} finished before providing \
                         DATA for exchange {}",
                        *next_exchange_id
                    ));
                }

                None => *next_exchange_id,
            };

            if next_id != expected {
                return Err(format!(
                    "Final exchange count mismatch with {peer_id}: \
                     expected {expected}, got {next_id}"
                ));
            }

            connection.received_finish = Some(next_id);
        }

        PeerEvent::FinishSent { .. } => {
            if !quiescing || connection.finish_sent {
                return Err(format!("Unexpected FINISH completion for {peer_id}"));
            }

            connection.finish_sent = true;
        }

        PeerEvent::Closed { reason, .. } => {
            return Err(format!("Peer {peer_id} disconnected: {reason}"));
        }
    }

    Ok(())
}

type SessionFailure = Arc<Mutex<Option<String>>>;

async fn run_network(
    node_id: String,
    port: u16,
    neighbors: Option<HashSet<String>>,
    group_id: String,
    peer_endpoints: Option<HashMap<String, String>>,
    interface: Option<Ipv4Addr>,
    config: NetworkConfig,
    failure: SessionFailure,
    mut stop_rx: oneshot::Receiver<()>,
    mut command_rx: async_mpsc::UnboundedReceiver<Command>,
    ready_tx: oneshot::Sender<Result<(), String>>,
) {
    let listen_ip = interface.unwrap_or(Ipv4Addr::UNSPECIFIED);

    let listener = match TcpListener::bind((listen_ip, port)).await {
        Ok(listener) => listener,
        Err(err) => {
            let _ = ready_tx.send(Err(err.to_string()));
            return;
        }
    };

    let actual_port = match listener.local_addr() {
        Ok(addr) => addr.port(),
        Err(err) => {
            let _ = ready_tx.send(Err(err.to_string()));
            return;
        }
    };

    // UDP scouting is used only for automatic discovery.
    let mut discovery = if neighbors.is_some() && peer_endpoints.is_none() {
        match Discovery::new(&node_id, actual_port, &group_id, interface) {
            Ok(discovery) => Some(discovery),
            Err(err) => {
                let _ = ready_tx.send(Err(format!("Cannot start UDP scouting: {err}")));
                return;
            }
        }
    } else {
        None
    };

    info!(
        "[{node_id}] Listening on {}",
        listener
            .local_addr()
            .expect("listener address already checked")
    );

    let _ = ready_tx.send(Ok(()));

    let (established_tx, mut established_rx) = async_mpsc::unbounded_channel::<ConnectEvent>();

    let (event_tx, mut event_rx) = async_mpsc::channel::<PeerEvent>(EVENT_QUEUE_SIZE);

    let mut peers = PeerConnections::new(neighbors.as_ref());
    let mut recycled_slots = Vec::<Option<Bytes>>::new();
    let mut next_session = 0u64;
    let mut connecting = HashSet::<String>::new();

    // Retry initial connections using discovered or static addresses.
    let mut addresses: HashMap<String, Vec<String>> = peer_endpoints
        .unwrap_or_default()
        .into_iter()
        .map(|(peer_id, address)| (peer_id, vec![address]))
        .collect();

    let mut retry = interval(CONNECT_RETRY_INTERVAL);
    retry.set_missed_tick_behavior(MissedTickBehavior::Skip);

    let mut next_exchange_id = 0u64;
    let mut pending: Option<PendingExchange> = None;
    let mut draining: Option<DrainRequest> = None;

    let mut topology_frozen = false;
    let mut quiescing = false;
    let mut drained = false;

    let mut early = EarlyMessages::new(EARLY_MAX_MESSAGES, config.max_early_bytes);

    early.reserve_peers(peers.ids.len());

    let terminal_error = 'network: loop {
        let drain_deadline = draining.as_ref().map(|request| request.deadline);

        tokio::select! {
            _ = &mut stop_rx => {
                break 'network None;
            }

            _ = async {
                match drain_deadline {
                    Some(deadline) => {
                        tokio::time::sleep_until(
                            tokio::time::Instant::from_std(deadline)
                        ).await;
                    }
                    None => future::pending::<()>().await,
                }
            } => {
                break 'network Some("Drain timed out".to_owned());
            }

            accepted = listener.accept(), if !topology_frozen => {
                match accepted {
                    Ok((stream, _)) => {
                        let my_id = node_id.clone();
                        let events = established_tx.clone();

                        tokio::spawn(async move {
                            match timeout(
                                HANDSHAKE_TIMEOUT,
                                handshake(stream, &my_id),
                            ).await {
                                Ok(Ok((peer_id, stream))) => {
                                    let _ = events.send(
                                        ConnectEvent::Established(
                                            Established {
                                                peer_id,
                                                stream,
                                                outgoing: false,
                                                reply: None,
                                            }
                                        )
                                    );
                                }

                                Ok(Err(err)) => {
                                    warn!("[{my_id}] HELLO failed: {err}");
                                }

                                Err(_) => {
                                    warn!("[{my_id}] HELLO timed out");
                                }
                            }
                        });
                    }

                    Err(err) => {
                        break 'network Some(format!(
                            "Accept failed: {err}"
                        ));
                    }
                }
            }

            command = command_rx.recv() => {
                match command {
                    Some(Command::Connect {
                        peer_id,
                        address,
                        reply,
                    }) => {
                        if topology_frozen {
                            let _ = reply.send(Err(
                                "Peer set is frozen".into()
                            ));
                            continue;
                        }

                        if neighbors
                            .as_ref()
                            .is_some_and(|ids| !ids.contains(&peer_id))
                        {
                            let _ = reply.send(Err(format!(
                                "Peer {peer_id} is not a configured neighbor"
                            )));
                        } else if peers.contains_id(&peer_id)
                            || !connecting.insert(peer_id.clone())
                        {
                            let _ = reply.send(Err(format!(
                                "Already connected or connecting to {peer_id}"
                            )));
                        } else {
                            addresses.insert(
                                peer_id.clone(),
                                vec![address.clone()],
                            );

                            start_connect(
                                &node_id,
                                peer_id,
                                vec![address],
                                established_tx.clone(),
                                Some(reply),
                                interface,
                            );
                        }
                    }

                    Some(Command::Peers { reply }) => {
                        let mut ids: Vec<_> = peers
                            .live
                            .keys()
                            .map(|&index| peers.ids[index].clone())
                            .collect();

                        ids.sort();

                        let _ = reply.send(ids);
                    }

                    Some(Command::Exchange {
                        exchange_id,
                        data,
                        reply,
                    }) => {
                        if quiescing {
                            let _ = reply.send(Err(
                                "Network is shutting down".into()
                            ));
                            continue;
                        }

                        let result = (|| -> Result<Batch, String> {
                            if pending.is_some() {
                                return Err(
                                    "Another exchange is in progress".into()
                                );
                            }

                            if exchange_id != next_exchange_id {
                                return Err(format!(
                                    "Unexpected exchange ID: \
                                     expected {next_exchange_id}, \
                                     got {exchange_id}"
                                ));
                            }

                            if exchange_id == u64::MAX {
                                return Err("Exchange ID exhausted".into());
                            }

                            if let Some(expected) = &neighbors {
                                if peers.live.len() != expected.len() {
                                    return Err(
                                        "Not all configured neighbors \
                                         are connected".into()
                                    );
                                }
                            } else if !connecting.is_empty() {
                                return Err(
                                    "Connections are still being established"
                                        .into()
                                );
                            }

                            if let Some((&index, _)) = peers
                                .live
                                .iter()
                                .find(|(_, peer)| {
                                    peer.received_finish.is_some()
                                })
                            {
                                return Err(format!(
                                    "Peer {} has finished its exchange session",
                                    peers.ids[index]
                                ));
                            }

                            if let ExchangeData::Neighborwise(frames) = &data {
                                if frames.len() != peers.live.len()
                                    || frames.keys().any(|id| {
                                        !peers.contains_id(id)
                                    })
                                {
                                    return Err(
                                        "Neighborwise states must match \
                                         connected peers".into()
                                    );
                                }
                            }

                            let mut batch = Batch::new(
                                exchange_id,
                                peers.layout.clone(),
                                std::mem::take(&mut recycled_slots),
                            );

                            early
                                .check_batch(&batch)
                                .map_err(str::to_owned)?;

                            // Reserve every outbound slot before submitting DATA.
                            let mut permits =
                                Vec::with_capacity(peers.live.len());

                            for (&index, peer) in &peers.live {
                                let permit =
                                    peer.sender.try_reserve().map_err(|err| {
                                        format!(
                                            "Cannot queue message to {}: {err}",
                                            peers.ids[index]
                                        )
                                    })?;

                                permits.push((index, permit));
                            }

                            early
                                .fill_batch(&mut batch)
                                .map_err(str::to_owned)?;

                            for (index, permit) in permits {
                                let frame = data
                                    .for_peer(&peers.ids[index])
                                    .expect("checked peers");

                                permit.send(Outbound::Data(frame.clone()));
                            }

                            Ok(batch)
                        })();

                        match result {
                            Ok(batch) => {
                                // The peer set cannot change after exchange starts.
                                topology_frozen = true;
                                discovery = None;

                                pending = Some(PendingExchange {
                                    batch,
                                    reply,
                                });

                                if let Err(reason) = complete_exchange(
                                    &mut pending,
                                    &mut next_exchange_id,
                                    &mut recycled_slots,
                                ) {
                                    break 'network Some(reason);
                                }
                            }

                            Err(reason) => {
                                let _ = reply.send(Err(reason.clone()));
                                break 'network Some(reason);
                            }
                        }
                    }

                    Some(Command::CancelExchange { exchange_id }) => {
                        // Cancellation invalidates the entire session, even if
                        // the exchange completed just before cancellation arrived.
                        break 'network Some(format!(
                            "Exchange {exchange_id} cancelled \
                             after timeout or interruption"
                        ));
                    }

                    Some(Command::Drain { deadline, reply }) => {
                        if drained {
                            let _ = reply.send(Ok(()));
                            continue;
                        }

                        if draining.is_some() {
                            let _ = reply.send(Err(
                                "Another drain is already in progress".into()
                            ));
                            continue;
                        }

                        if pending.is_some() {
                            let _ = reply.send(Err(
                                "Cannot drain while an exchange is in progress"
                                    .into()
                            ));
                            continue;
                        }

                        // An incomplete initial connection does not require a FINISH handshake.
                        let initializing = match &neighbors {
                            Some(expected) => peers.live.len() != expected.len(),
                            None => !connecting.is_empty(),
                        };

                        if initializing {
                            let _ = reply.send(Ok(()));
                            break 'network None;
                        }

                        let result = if Instant::now() >= deadline {
                            Err("Drain timed out".into())
                        } else {
                            queue_finish(&peers, next_exchange_id)
                        };

                        match result {
                            Ok(()) => {
                                topology_frozen = true;
                                quiescing = true;
                                discovery = None;

                                draining = Some(DrainRequest {
                                    deadline,
                                    reply,
                                    next_id: next_exchange_id,
                                });
                            }

                            Err(reason) => {
                                let _ = reply.send(Err(reason.clone()));
                                break 'network Some(reason);
                            }
                        }
                    }

                    None => {
                        break 'network None;
                    }
                }
            }

            established = established_rx.recv() => {
                match established {
                    Some(ConnectEvent::Established(established)) => {
                        let peer_id = established.peer_id.clone();

                        if established.outgoing {
                            connecting.remove(&peer_id);
                        }

                        if topology_frozen {
                            if let Some(reply) = established.reply {
                                let _ = reply.send(Err(
                                    "Peer set is frozen".into()
                                ));
                            }

                            continue;
                        }

                        if register_peer(
                            &node_id,
                            neighbors.as_ref(),
                            &mut peers,
                            &mut next_session,
                            config.max_message_size,
                            &event_tx,
                            established,
                        ).is_some() {
                            early.reserve_peers(peers.ids.len());
                        }
                    }

                    Some(ConnectEvent::Failed {
                        peer_id,
                        reason,
                        reply,
                    }) => {
                        connecting.remove(&peer_id);

                        if reply.is_some() && neighbors.is_none() {
                            addresses.remove(&peer_id);
                        }

                        if let Some(reply) = reply {
                            let _ = reply.send(Err(reason));
                        }

                        // Initial automatic connections remain retryable.
                    }

                    None => {
                        break 'network Some(
                            "Connection event channel stopped".into()
                        );
                    }
                }
            }

            discovered_peer = async {
                match discovery.as_mut() {
                    Some(discovery) => discovery.next().await,
                    None => future::pending().await,
                }
            }, if !topology_frozen => {
                match discovered_peer {
                    Some(peer) => {
                        let peer_id = peer.node_id;

                        if neighbors
                            .as_ref()
                            .is_some_and(|ids| ids.contains(&peer_id))
                        {
                            let candidates = peer
                                .addresses
                                .into_iter()
                                .map(|addr| addr.to_string())
                                .collect::<Vec<_>>();

                            addresses.insert(
                                peer_id.clone(),
                                candidates.clone(),
                            );

                            if node_id.as_str() < peer_id.as_str()
                                && !peers.contains_id(&peer_id)
                                && connecting.insert(peer_id.clone())
                            {
                                start_connect(
                                    &node_id,
                                    peer_id,
                                    candidates,
                                    established_tx.clone(),
                                    None,
                                    interface,
                                );
                            }
                        }
                    }

                    None => {
                        break 'network Some(
                            "UDP scouting stopped".into()
                        );
                    }
                }
            }

            _ = retry.tick(),
                if !topology_frozen && !addresses.is_empty() =>
            {
                for (peer_id, candidates) in &addresses {
                    if node_id.as_str() < peer_id.as_str()
                        && !peers.contains_id(peer_id)
                        && connecting.insert(peer_id.clone())
                    {
                        start_connect(
                            &node_id,
                            peer_id.clone(),
                            candidates.clone(),
                            established_tx.clone(),
                            None,
                            interface,
                        );
                    }
                }
            }

            event = event_rx.recv() => {
                let Some(event) = event else {
                    break 'network Some(
                        "Peer event channel stopped".into()
                    );
                };

                if let Err(reason) = handle_peer_event(
                    event,
                    &mut peers,
                    &mut early,
                    &mut pending,
                    &mut next_exchange_id,
                    &mut recycled_slots,
                    quiescing,
                ) {
                    break 'network Some(reason);
                }

                // Batch only events that are already available.
                for _ in 1..EVENT_BATCH_LIMIT {
                    let Ok(event) = event_rx.try_recv() else {
                        break;
                    };

                    if let Err(reason) = handle_peer_event(
                        event,
                        &mut peers,
                        &mut early,
                        &mut pending,
                        &mut next_exchange_id,
                        &mut recycled_slots,
                        quiescing,
                    ) {
                        break 'network Some(reason);
                    }
                }
            }
        }

        if let Some(request) = draining.as_ref() {
            if Instant::now() >= request.deadline {
                break 'network Some("Drain timed out".into());
            }

            if drain_complete(request, &peers) {
                drained = true;

                let request = draining.take().expect("completed drain");

                let _ = request.reply.send(Ok(()));
            }
        }
    };

    // Publish the failure independently of the Python exchange mutex.
    if let Some(reason) = terminal_error.as_ref() {
        *failure.lock().expect("failure mutex poisoned") = Some(reason.clone());

        warn!("[{node_id}] Network session failed: {reason}");
    }

    let reason = terminal_error.unwrap_or_else(|| "Network stopped".into());

    if let Some(active) = pending.take() {
        let _ = active.reply.send(Err(reason.clone()));
    }

    if let Some(request) = draining.take() {
        let _ = request.reply.send(Err(reason.clone()));
    }

    for (_, peer) in peers.live.drain() {
        peer.reader.abort();
        peer.writer.abort();
    }

    info!("[{node_id}] Stopped");
}

#[derive(Default)]
struct ExchangeSession {
    next_id: u64,
    failed: bool,
    closing: bool,
}

#[pyclass]
pub struct CoreNetwork {
    node_id: String,
    port: u16,
    neighbors: Option<HashSet<String>>,
    group_id: String,
    peer_endpoints: Option<HashMap<String, String>>,
    interface: Option<Ipv4Addr>,
    config: NetworkConfig,
    exchange_session: Mutex<ExchangeSession>,
    failure: SessionFailure,
    commands: Option<async_mpsc::UnboundedSender<Command>>,
    stop_tx: Option<oneshot::Sender<()>>,
    worker: Option<thread::JoinHandle<()>>,
}

impl CoreNetwork {
    /// Retrieve a terminal error published by the network worker.
    fn failure_reason(&self) -> Option<String> {
        self.failure.lock().expect("failure mutex poisoned").clone()
    }

    fn worker_error(&self, fallback: &str) -> PyErr {
        PyRuntimeError::new_err(self.failure_reason().unwrap_or_else(|| fallback.to_owned()))
    }

    fn check_failure(&self) -> PyResult<()> {
        match self.failure_reason() {
            Some(reason) => Err(PyRuntimeError::new_err(reason)),
            None => Ok(()),
        }
    }

    fn command_sender(&self) -> PyResult<&async_mpsc::UnboundedSender<Command>> {
        self.check_failure()?;
        self.commands
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("Node is not started"))
    }

    /// Permit one synchronous exchange at a time and reject a terminal session.
    fn lock_exchange(&self) -> PyResult<MutexGuard<'_, ExchangeSession>> {
        let session = self
            .exchange_session
            .try_lock()
            .map_err(|_| PyRuntimeError::new_err("Another exchange or drain is in progress"))?;

        self.command_sender()?;

        if session.failed {
            return Err(PyRuntimeError::new_err(
                "Exchange session has failed; close and restart the network",
            ));
        }
        if session.closing {
            return Err(PyRuntimeError::new_err("Network is shutting down"));
        }
        if session.next_id == u64::MAX {
            return Err(PyRuntimeError::new_err("Exchange ID exhausted"));
        }
        Ok(session)
    }

    /// A failure after submission is terminal, even if the worker had just
    /// completed the exchange before the caller timed out or conversion failed.
    fn finish_exchange<T>(
        &self,
        session: &mut ExchangeSession,
        exchange_id: u64,
        result: PyResult<T>,
    ) -> PyResult<T> {
        match result {
            Ok(value) => {
                session.next_id += 1;
                Ok(value)
            }
            Err(err) => {
                session.failed = true;
                if let Some(commands) = &self.commands {
                    let _ = commands.send(Command::CancelExchange { exchange_id });
                }
                Err(err)
            }
        }
    }

    fn exchange_duration(timeout: Option<f64>) -> PyResult<Option<Duration>> {
        timeout
            .map(|timeout| {
                Duration::try_from_secs_f64(timeout).map_err(|_| {
                    PyValueError::new_err("timeout must be finite, nonnegative, and representable")
                })
            })
            .transpose()
    }

    fn exchange_deadline(duration: Option<Duration>) -> PyResult<Option<Instant>> {
        duration
            .map(|duration| {
                Instant::now()
                    .checked_add(duration)
                    .ok_or_else(|| PyValueError::new_err("timeout is too large"))
            })
            .transpose()
    }

    /// Shared blocking exchange path; frames own snapshots or retain their exporters.
    fn exchange_encoded(
        &self,
        py: Python<'_>,
        exchange_id: u64,
        data: ExchangeData,
        deadline: Option<Instant>,
    ) -> PyResult<HashMap<String, Py<PyMemoryView>>> {
        let commands = self.command_sender()?;
        let (reply, mut result_rx) = mpsc::channel();
        commands
            .send(Command::Exchange {
                exchange_id,
                data,
                reply,
            })
            .map_err(|_| self.worker_error("Network worker has stopped"))?;

        // finish_exchange() invalidates the session on any returned error.
        // Periodically check Python signals so Ctrl+C can interrupt exchange().
        let messages = loop {
            let wait = match deadline {
                Some(deadline) => deadline
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(100)),
                None => Duration::from_millis(100),
            };

            let rx = &mut result_rx;
            match py.detach(move || rx.recv_timeout(wait)) {
                Ok(Ok(messages)) => break messages,
                Ok(Err(reason)) => return Err(PyRuntimeError::new_err(reason)),
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(self.worker_error("Network worker stopped during exchange"));
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    py.check_signals()?;
                    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                        return Err(PyTimeoutError::new_err("Exchange timed out"));
                    }
                }
            }
        };

        let mut received = HashMap::with_capacity(messages.len());
        for (peer_id, payload) in messages {
            let owner = Py::new(py, ReceivedBuffer { data: payload })?;
            let view = PyMemoryView::from(owner.bind(py).as_any())?;
            received.insert(peer_id, view.unbind());
        }
        Ok(received)
    }
}

#[pymethods]
impl CoreNetwork {
    #[new]
    #[pyo3(signature = (
        node_id,
        port=0,
        *,
        neighbors=None,
        group_id="default",
        peer_endpoints=None,
        interface=None,
        max_message_size=DEFAULT_MAX_MESSAGE_SIZE,
        max_early_bytes=DEFAULT_MAX_EARLY_BYTES,
    ))]
    pub fn new(
        node_id: String,
        port: u16,
        neighbors: Option<Vec<String>>,
        group_id: &str,
        peer_endpoints: Option<HashMap<String, String>>,
        interface: Option<String>,
        max_message_size: usize,
        max_early_bytes: usize,
    ) -> PyResult<Self> {
        if node_id.is_empty() || node_id.contains(char::is_whitespace) {
            return Err(PyValueError::new_err(
                "node_id must be nonempty and contain no whitespace",
            ));
        }
        if group_id.is_empty() {
            return Err(PyValueError::new_err("group_id must not be empty"));
        }
        let neighbors = neighbors
            .map(|ids| -> PyResult<HashSet<String>> {
                let mut expected = HashSet::new();
                for id in ids {
                    if id.is_empty() || id.contains(char::is_whitespace) || id == node_id {
                        return Err(PyValueError::new_err("Invalid neighbor ID"));
                    }
                    if !expected.insert(id) {
                        return Err(PyValueError::new_err("Duplicate neighbor ID"));
                    }
                }
                Ok(expected)
            })
            .transpose()?;

        if let Some(endpoints) = peer_endpoints.as_ref() {
            let expected = neighbors.as_ref().ok_or_else(|| {
                PyValueError::new_err("peer_endpoints requires configured neighbors")
            })?;
            if endpoints.len() != expected.len()
                || endpoints.keys().any(|id| !expected.contains(id))
                || endpoints.values().any(String::is_empty)
            {
                return Err(PyValueError::new_err(
                    "peer_endpoints must contain exactly the configured neighbors with nonempty addresses",
                ));
            }
        }

        let interface = interface
            .as_deref()
            .map(|name| {
                let mut addresses = if_addrs::get_if_addrs()
                    .map_err(|err| PyRuntimeError::new_err(err.to_string()))?
                    .into_iter()
                    .filter(|iface| iface.name == name)
                    .filter_map(|iface| match iface.addr {
                        if_addrs::IfAddr::V4(addr) => Some(addr.ip),
                        _ => None,
                    });

                let ip = addresses.next().ok_or_else(|| {
                    PyValueError::new_err(format!("No IPv4 address found for interface '{name}'"))
                })?;

                if addresses.next().is_some() {
                    return Err(PyValueError::new_err(format!(
                        "Multiple IPv4 addresses found for interface '{name}'"
                    )));
                }

                Ok(ip)
            })
            .transpose()?;

        let config = NetworkConfig {
            max_message_size,
            max_early_bytes,
        };
        config.validate()?;

        Ok(Self {
            node_id,
            port,
            neighbors,
            group_id: group_id.to_owned(),
            peer_endpoints,
            interface,
            config,
            exchange_session: Mutex::new(ExchangeSession::default()),
            failure: Arc::new(Mutex::new(None)),
            commands: None,
            stop_tx: None,
            worker: None,
        })
    }

    pub fn start(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.worker.is_some() {
            return Err(PyRuntimeError::new_err("Node already started"));
        }
        // A new start is a new training session; all nodes must start together.
        self.exchange_session = Mutex::new(ExchangeSession::default());
        self.failure = Arc::new(Mutex::new(None));
        let (stop_tx, stop_rx) = oneshot::channel();
        let (ready_tx, ready_rx) = oneshot::channel();
        let (command_tx, command_rx) = async_mpsc::unbounded_channel();

        let node_id = self.node_id.clone();
        let port = self.port;
        let neighbors = self.neighbors.clone();
        let group_id = self.group_id.clone();
        let peer_endpoints = self.peer_endpoints.clone();
        let interface = self.interface;
        let config = self.config;
        let failure = Arc::clone(&self.failure);
        let worker = thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build();
            match rt {
                Ok(rt) => rt.block_on(run_network(
                    node_id,
                    port,
                    neighbors,
                    group_id,
                    peer_endpoints,
                    interface,
                    config,
                    failure,
                    stop_rx,
                    command_rx,
                    ready_tx,
                )),
                Err(err) => {
                    let _ = ready_tx.send(Err(err.to_string()));
                }
            }
        });

        match py.detach(move || ready_rx.blocking_recv()) {
            Ok(Ok(())) => {
                self.commands = Some(command_tx);
                self.stop_tx = Some(stop_tx);
                self.worker = Some(worker);
                Ok(())
            }
            other => {
                let _ = stop_tx.send(());
                let _ = py.detach(move || worker.join());
                Err(PyRuntimeError::new_err(format!(
                    "Failed to start node: {other:?}"
                )))
            }
        }
    }

    pub fn connect(&self, py: Python<'_>, peer_id: String, address: String) -> PyResult<()> {
        if self.node_id.as_str() >= peer_id.as_str() {
            return Err(PyValueError::new_err(
                "Only the lexicographically smaller node ID may initiate the connection",
            ));
        }
        let commands = self.command_sender()?;
        let (reply, result_rx) = mpsc::channel();
        commands
            .send(Command::Connect {
                peer_id,
                address,
                reply,
            })
            .map_err(|_| self.worker_error("Network worker has stopped"))?;
        let result = py
            .detach(move || result_rx.recv_timeout(Duration::from_secs(8)))
            .map_err(|err| self.worker_error(&format!("Connect response failed: {err}")))?;
        result.map_err(PyRuntimeError::new_err)
    }

    pub fn peers(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        let commands = self.command_sender()?;
        let (reply, result_rx) = mpsc::channel();
        commands
            .send(Command::Peers { reply })
            .map_err(|_| self.worker_error("Network worker has stopped"))?;
        py.detach(move || result_rx.recv_timeout(COMMAND_TIMEOUT))
            .map_err(|err| self.worker_error(&format!("Peers query failed: {err}")))
    }

    /// Wait for all configured neighbors to finish HELLO; this does not change the topology.
    /// This method is intended for initialization, so a short polling loop is sufficient.
    #[pyo3(signature = (timeout=None))]
    pub fn wait_connected(&self, py: Python<'_>, timeout: Option<f64>) -> PyResult<()> {
        let expected = self.neighbors.as_ref().ok_or_else(|| {
            PyValueError::new_err("wait_connected requires a configured neighbors list")
        })?;
        let deadline = match timeout {
            Some(seconds) => {
                if !seconds.is_finite() || seconds < 0.0 {
                    return Err(PyValueError::new_err("timeout must be finite and >= 0"));
                }
                let duration = Duration::try_from_secs_f64(seconds)
                    .map_err(|_| PyValueError::new_err("timeout is too large"))?;
                Some(
                    Instant::now()
                        .checked_add(duration)
                        .ok_or_else(|| PyValueError::new_err("timeout is too large"))?,
                )
            }
            None => None,
        };

        loop {
            py.check_signals()?;

            let connected: HashSet<String> = self.peers(py)?.into_iter().collect();

            if expected.is_subset(&connected) {
                return Ok(());
            }

            if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                return Err(PyTimeoutError::new_err(
                    "Not all neighbors connected before timeout",
                ));
            }

            py.detach(|| thread::sleep(Duration::from_millis(50)));
        }
    }

    /// Broadcast one NumPy payload to all neighbors. By default it is copied
    /// once into an owned DATA snapshot; opt-in copy=false borrows its storage.
    #[pyo3(signature = (meta, payload, timeout=None, *, copy=true))]
    pub fn exchange_array(
        &self,
        py: Python<'_>,
        meta: &Bound<'_, PyBytes>,
        payload: PyReadonlyArray1<'_, u8>,
        timeout: Option<f64>,
        copy: bool,
    ) -> PyResult<HashMap<String, Py<PyMemoryView>>> {
        let duration = Self::exchange_duration(timeout)?;
        let meta = meta.as_bytes();
        let payload_bytes = payload.as_slice().map_err(|_| {
            PyValueError::new_err("payload must be a contiguous 1-D uint8 NumPy array")
        })?;
        let size = message::HEADER_SIZE
            .checked_add(4)
            .and_then(|size| size.checked_add(meta.len()))
            .and_then(|size| size.checked_add(payload_bytes.len()))
            .ok_or_else(|| PyValueError::new_err("Message too large"))?;
        if size > self.config.max_message_size {
            return Err(PyValueError::new_err("Message too large"));
        }
        let mut session = self.lock_exchange()?;
        let exchange_id = session.next_id;
        let frame = if copy {
            // Keep the existing broadcast path: one shared Rust-owned snapshot.
            DataFrame::Owned(
                message::encode_state(exchange_id, meta, payload_bytes)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?,
            )
        } else {
            // Borrow the *prepared* NumPy view, shared by all peer writers.
            let head = message::encode_state(exchange_id, meta, &[])
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
            // SAFETY: copy=false callers must not change the exported storage
            // through any alias while background writers may access it.
            let borrowed = unsafe { BorrowedFrame::new(head, payload.as_any(), payload_bytes)? };
            DataFrame::Borrowed(Arc::new(borrowed))
        };
        let deadline = Self::exchange_deadline(duration)?;
        let result =
            self.exchange_encoded(py, exchange_id, ExchangeData::Broadcast(frame), deadline);
        self.finish_exchange(&mut session, exchange_id, result)
    }

    /// Send a different NumPy state to each peer under one internal exchange ID.
    #[pyo3(signature = (states, timeout=None, *, copy=true))]
    pub fn neighborwise_exchange_array(
        &self,
        py: Python<'_>,
        states: &Bound<'_, PyDict>,
        timeout: Option<f64>,
        copy: bool,
    ) -> PyResult<HashMap<String, Py<PyMemoryView>>> {
        let duration = Self::exchange_duration(timeout)?;
        if let Some(expected) = &self.neighbors {
            if states.len() != expected.len() {
                return Err(PyValueError::new_err(
                    "Neighborwise states must match configured neighbors",
                ));
            }
        }

        // Validate every neighbor's input before checking the network session.
        let mut prepared = Vec::with_capacity(states.len());
        for (peer_id, state) in states.iter() {
            let peer_id: String = peer_id.extract()?;
            if self
                .neighbors
                .as_ref()
                .is_some_and(|ids| !ids.contains(&peer_id))
            {
                return Err(PyValueError::new_err(format!(
                    "Unexpected neighbor: {peer_id}"
                )));
            }

            let pair = state.cast::<PyTuple>().map_err(|_| {
                PyValueError::new_err("Neighborwise values must be (metadata, payload) pairs")
            })?;
            if pair.len() != 2 {
                return Err(PyValueError::new_err(
                    "Neighborwise values must contain two items",
                ));
            }
            let meta_obj = pair.get_item(0)?;
            let meta = meta_obj.cast::<PyBytes>()?;
            let payload_obj = pair.get_item(1)?;
            let payload = payload_obj.extract::<PyReadonlyArray1<'_, u8>>()?;
            let payload_bytes = payload.as_slice().map_err(|_| {
                PyValueError::new_err("payload must be a contiguous 1-D uint8 NumPy array")
            })?;

            let size = message::HEADER_SIZE
                .checked_add(4)
                .and_then(|size| size.checked_add(meta.as_bytes().len()))
                .and_then(|size| size.checked_add(payload_bytes.len()))
                .ok_or_else(|| PyValueError::new_err("Message too large"))?;
            if size > self.config.max_message_size {
                return Err(PyValueError::new_err("Message too large"));
            }

            prepared.push((peer_id, meta_obj, payload_obj, payload));
        }

        let mut session = self.lock_exchange()?;
        let exchange_id = session.next_id;
        let mut frames = HashMap::with_capacity(prepared.len());
        for (peer_id, meta_obj, payload_obj, payload) in prepared {
            let meta = meta_obj.cast::<PyBytes>()?;
            let payload_bytes = payload.as_slice().map_err(|_| {
                PyValueError::new_err("payload must be a contiguous 1-D uint8 NumPy array")
            })?;
            let frame = if copy {
                // Default: preserve the original independent DATA snapshot.
                DataFrame::Owned(
                    message::encode_state(exchange_id, meta.as_bytes(), payload_bytes)
                        .map_err(|err| PyValueError::new_err(err.to_string()))?,
                )
            } else {
                // encode_state(exchange_id, meta, &[]) creates the unchanged DATA head.
                // The TCP length prefix accounts for head + borrowed payload.
                let head = message::encode_state(exchange_id, meta.as_bytes(), &[])
                    .map_err(|err| PyValueError::new_err(err.to_string()))?;
                // SAFETY: The exporter is this exact contiguous NumPy uint8 view.
                // copy=False callers promise no writes or storage invalidation
                // through any alias until the last retained reference is gone.
                let frame = unsafe { BorrowedFrame::new(head, &payload_obj, payload_bytes)? };
                DataFrame::Borrowed(Arc::new(frame))
            };
            frames.insert(peer_id, frame);
        }

        let deadline = Self::exchange_deadline(duration)?;
        let result = self.exchange_encoded(
            py,
            exchange_id,
            ExchangeData::Neighborwise(frames),
            deadline,
        );
        self.finish_exchange(&mut session, exchange_id, result)
    }

    /// Gracefully finish an active session by exchanging FINISH messages.
    /// Inactive, failed, or incompletely initialized sessions skip the handshake.
    /// Call close() afterwards, even on error.
    #[pyo3(signature = (timeout=5.0))]
    pub fn drain(&self, py: Python<'_>, timeout: f64) -> PyResult<()> {
        if !timeout.is_finite() || timeout < 0.0 {
            return Err(PyValueError::new_err("timeout must be finite and >= 0"));
        }
        let duration = Duration::try_from_secs_f64(timeout)
            .map_err(|_| PyValueError::new_err("timeout is too large"))?;
        let deadline = Instant::now()
            .checked_add(duration)
            .ok_or_else(|| PyValueError::new_err("timeout is too large"))?;
        // Do not allow an exchange to start concurrently with graceful shutdown.
        // Unlike lock_exchange(), this permits finishing at next_id == u64::MAX.
        let mut session = self
            .exchange_session
            .try_lock()
            .map_err(|_| PyRuntimeError::new_err("Another exchange or drain is in progress"))?;

        // No graceful shutdown is needed for an inactive or failed session.
        let Some(commands) = &self.commands else {
            return Ok(());
        };

        if session.failed || self.failure_reason().is_some() {
            return Ok(());
        }

        session.closing = true;

        let (reply, mut result_rx) = mpsc::channel();
        commands
            .send(Command::Drain { deadline, reply })
            .map_err(|_| self.worker_error("Network worker has stopped"))?;

        loop {
            py.check_signals()?;
            let rx = &mut result_rx;
            let result = py.detach(move || rx.recv_timeout(Duration::from_millis(100)));
            match result {
                Ok(Ok(())) => return Ok(()),
                Ok(Err(reason)) if reason == "Drain timed out" => {
                    return Err(PyTimeoutError::new_err(reason));
                }
                Ok(Err(reason)) => return Err(PyRuntimeError::new_err(reason)),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(self.worker_error("Network worker stopped during drain"));
                }
            }
        }
    }

    /// Unconditional resource cleanup. Does not initiate a FINISH handshake.
    pub fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        self.commands.take();
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(worker) = self.worker.take() {
            py.detach(move || worker.join())
                .map_err(|_| PyRuntimeError::new_err("Network worker panicked"))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_TIMEOUT: Duration = Duration::from_secs(10);

    fn config() -> NetworkConfig {
        NetworkConfig {
            max_message_size: DEFAULT_MAX_MESSAGE_SIZE,
            max_early_bytes: DEFAULT_MAX_EARLY_BYTES,
        }
    }

    fn core() -> CoreNetwork {
        CoreNetwork::new(
            "A".into(),
            0,
            None,
            "test",
            None,
            None,
            DEFAULT_MAX_MESSAGE_SIZE,
            DEFAULT_MAX_EARLY_BYTES,
        )
        .unwrap()
    }

    #[test]
    fn exchange_id_is_committed_only_after_success() {
        let mut network = core();
        assert!(network.lock_exchange().is_err());

        let (tx, mut rx) = async_mpsc::unbounded_channel();
        network.commands = Some(tx);
        {
            let session = network.lock_exchange().unwrap();
            assert_eq!(session.next_id, 0);
            // Local preparation failure does not consume an exchange ID.
        }
        {
            let mut session = network.lock_exchange().unwrap();
            assert_eq!(session.next_id, 0);
            network.finish_exchange(&mut session, 0, Ok(())).unwrap();
            assert_eq!(session.next_id, 1);
        }
        {
            let mut session = network.lock_exchange().unwrap();
            let result: PyResult<()> = Err(PyRuntimeError::new_err("test failure"));
            assert!(network.finish_exchange(&mut session, 1, result).is_err());
            assert_eq!(session.next_id, 1);
            assert!(session.failed);
        }
        assert!(matches!(
            rx.try_recv(),
            Ok(Command::CancelExchange { exchange_id: 1 })
        ));
        assert!(network.lock_exchange().is_err());
    }

    #[test]
    fn worker_failure_and_closing_reject_new_exchanges() {
        let mut network = core();
        let (tx, _rx) = async_mpsc::unbounded_channel();
        network.commands = Some(tx);

        network.exchange_session.lock().unwrap().closing = true;
        assert!(network.lock_exchange().is_err());
        network.exchange_session.lock().unwrap().closing = false;
        assert!(network.lock_exchange().is_ok());

        *network.failure.lock().unwrap() = Some("Peer B disconnected".into());
        assert!(network.lock_exchange().is_err());
        assert!(network.command_sender().is_err());
        assert_eq!(
            network.failure_reason().as_deref(),
            Some("Peer B disconnected")
        );
    }

    #[test]
    fn configurable_limits_are_validated() {
        let good = config();
        assert!(good.validate().is_ok());
        assert!(
            NetworkConfig {
                max_early_bytes: 1,
                ..good
            }
            .validate()
            .is_err()
        );
        assert!(
            NetworkConfig {
                max_message_size: 12,
                ..good
            }
            .validate()
            .is_err()
        );
        #[cfg(target_pointer_width = "64")]
        assert!(
            NetworkConfig {
                max_message_size: u32::MAX as usize + 1,
                ..good
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn exchange_data_selects_per_peer_frames() {
        let broadcast = ExchangeData::Broadcast(Bytes::from_static(b"same").into());
        assert!(
            matches!(broadcast.for_peer("A"), Some(DataFrame::Owned(f)) if f.as_ref() == b"same")
        );
        assert!(
            matches!(broadcast.for_peer("B"), Some(DataFrame::Owned(f)) if f.as_ref() == b"same")
        );

        let frames = HashMap::from([
            ("A".into(), DataFrame::Owned(Bytes::from_static(b"to A"))),
            ("B".into(), DataFrame::Owned(Bytes::from_static(b"to B"))),
        ]);
        let neighborwise = ExchangeData::Neighborwise(frames);
        assert!(
            matches!(neighborwise.for_peer("A"), Some(DataFrame::Owned(f)) if f.as_ref() == b"to A")
        );
        assert!(
            matches!(neighborwise.for_peer("B"), Some(DataFrame::Owned(f)) if f.as_ref() == b"to B")
        );
        assert!(neighborwise.for_peer("C").is_none());
    }

    #[test]
    fn fixed_peer_indices_and_layout_do_not_depend_on_hash_order() {
        let expected = HashSet::from(["z".to_owned(), "a".to_owned()]);
        let mut peers = PeerConnections::new(Some(&expected));
        assert_eq!(peers.index("a"), Some(0));
        assert_eq!(peers.index("z"), Some(1));
        let layout = peers.layout.clone();
        assert_eq!(peers.intern("z"), 1);
        peers.refresh_manual_layout();
        assert!(Arc::ptr_eq(&layout, &peers.layout));
        assert_eq!(peers.ids.len(), 2);
    }

    #[test]
    fn manual_mode_indices_are_never_recycled() {
        let mut peers = PeerConnections::new(None);
        let first = peers.intern("A");
        let second = peers.intern("B");
        peers.refresh_manual_layout();
        assert!(peers.layout.is_empty());
        assert_eq!(peers.intern("A"), first);
        assert_ne!(first, second);
    }

    async fn reply_value<T>(rx: mpsc::Receiver<T>) -> T {
        timeout(TEST_TIMEOUT, async move {
            loop {
                match rx.try_recv() {
                    Ok(value) => return value,
                    Err(mpsc::TryRecvError::Empty) => {
                        tokio::time::sleep(Duration::from_millis(1)).await;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        panic!("test reply sender disconnected");
                    }
                }
            }
        })
        .await
        .expect("test response timed out")
    }

    struct RunningNode {
        commands: async_mpsc::UnboundedSender<Command>,
        stop: oneshot::Sender<()>,
        worker: JoinHandle<()>,
        failure: SessionFailure,
    }

    impl RunningNode {
        async fn start(node_id: &str, port: u16, endpoints: HashMap<String, String>) -> Self {
            let (commands, command_rx) = async_mpsc::unbounded_channel();
            let (stop, stop_rx) = oneshot::channel();
            let (ready, ready_rx) = oneshot::channel();
            let failure = Arc::new(Mutex::new(None));
            let expected = endpoints.keys().cloned().collect();
            let worker = tokio::spawn(run_network(
                node_id.into(),
                port,
                Some(expected),
                "test".into(),
                Some(endpoints),
                None,
                config(),
                failure.clone(),
                stop_rx,
                command_rx,
                ready,
            ));
            timeout(TEST_TIMEOUT, ready_rx)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            Self {
                commands,
                stop,
                worker,
                failure,
            }
        }

        async fn wait_connected(&self, expected: &[&str]) {
            let mut expected: Vec<String> = expected.iter().map(|id| (*id).into()).collect();
            expected.sort();
            timeout(TEST_TIMEOUT, async {
                loop {
                    let (reply, rx) = mpsc::channel();
                    assert!(self.commands.send(Command::Peers { reply }).is_ok());
                    if reply_value(rx).await == expected {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("test peers did not connect");
        }

        fn exchange(&self, exchange_id: u64, data: ExchangeData) -> mpsc::Receiver<ExchangeResult> {
            let (reply, rx) = mpsc::channel();
            assert!(
                self.commands
                    .send(Command::Exchange {
                        exchange_id,
                        data,
                        reply
                    })
                    .is_ok()
            );
            rx
        }

        fn broadcast(&self, exchange_id: u64, payload: &[u8]) -> mpsc::Receiver<ExchangeResult> {
            let frame = message::encode_state(exchange_id, b"", payload).unwrap();
            self.exchange(exchange_id, ExchangeData::Broadcast(frame.into()))
        }

        fn drain(&self) -> mpsc::Receiver<Result<(), String>> {
            let (reply, rx) = mpsc::channel();
            assert!(
                self.commands
                    .send(Command::Drain {
                        deadline: Instant::now() + TEST_TIMEOUT,
                        reply,
                    })
                    .is_ok()
            );
            rx
        }

        async fn wait_failure(&mut self) -> String {
            timeout(TEST_TIMEOUT, &mut self.worker)
                .await
                .expect("worker did not terminate after failure")
                .unwrap();
            assert!(self.commands.is_closed());
            self.failure
                .lock()
                .unwrap()
                .clone()
                .expect("missing failure reason")
        }

        async fn stop(self) {
            let _ = self.stop.send(());
            timeout(TEST_TIMEOUT, self.worker).await.unwrap().unwrap();
            assert!(self.failure.lock().unwrap().is_none());
        }
    }

    // Bind real loopback listeners before the worker starts, so the raw peers
    // can control exactly when DATA, FINISH, or connection loss occurs.
    async fn raw_peers(ids: &[&str]) -> (RunningNode, Vec<TcpStream>) {
        let mut listeners = Vec::new();
        let mut endpoints = HashMap::new();
        for &id in ids {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            endpoints.insert(id.to_owned(), listener.local_addr().unwrap().to_string());
            listeners.push((id, listener));
        }
        let node = RunningNode::start("A", 0, endpoints).await;
        let mut streams = Vec::new();
        for (id, listener) in listeners {
            let (stream, _) = timeout(TEST_TIMEOUT, listener.accept())
                .await
                .unwrap()
                .unwrap();
            let (remote_id, stream) = timeout(TEST_TIMEOUT, handshake(stream, id))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(remote_id, "A");
            streams.push(stream);
        }
        node.wait_connected(ids).await;
        (node, streams)
    }

    async fn recv_remote(stream: &mut TcpStream) -> message::Message {
        let frame = timeout(TEST_TIMEOUT, recv_message(stream, DEFAULT_MAX_MESSAGE_SIZE))
            .await
            .unwrap()
            .unwrap();
        message::decode(frame).unwrap()
    }

    async fn send_remote(stream: &mut TcpStream, frame: Bytes) {
        timeout(
            TEST_TIMEOUT,
            send_message(stream, &frame, DEFAULT_MAX_MESSAGE_SIZE),
        )
        .await
        .unwrap()
        .unwrap();
    }

    #[tokio::test]
    async fn disconnect_during_exchange_fails_session() {
        let (mut node, mut streams) = raw_peers(&["B"]).await;
        let mut b = streams.pop().unwrap();
        let rx = node.broadcast(0, b"local");
        assert!(matches!(
            recv_remote(&mut b).await,
            message::Message::Data { exchange_id: 0, .. }
        ));
        drop(b);
        let reason = reply_value(rx).await.unwrap_err();
        assert!(reason.contains("Peer B disconnected"), "{reason}");
        assert_eq!(node.wait_failure().await, reason);
    }

    #[tokio::test]
    async fn disconnect_between_exchanges_fails_session() {
        let (mut node, mut streams) = raw_peers(&["B"]).await;
        let mut b = streams.pop().unwrap();
        let rx = node.broadcast(0, b"local");
        assert!(matches!(
            recv_remote(&mut b).await,
            message::Message::Data { exchange_id: 0, .. }
        ));
        send_remote(&mut b, message::encode_state(0, b"", b"remote").unwrap()).await;
        assert_eq!(&reply_value(rx).await.unwrap()["B"][4..], b"remote");
        drop(b);
        let reason = node.wait_failure().await;
        assert!(reason.contains("Peer B disconnected"), "{reason}");
    }

    #[tokio::test]
    async fn cancel_during_exchange_fails_session() {
        let (mut node, mut streams) = raw_peers(&["B"]).await;
        let mut b = streams.pop().unwrap();
        let rx = node.broadcast(0, b"local");
        assert!(matches!(
            recv_remote(&mut b).await,
            message::Message::Data { exchange_id: 0, .. }
        ));
        assert!(
            node.commands
                .send(Command::CancelExchange { exchange_id: 0 })
                .is_ok()
        );
        let reason = reply_value(rx).await.unwrap_err();
        assert!(reason.contains("cancelled"), "{reason}");
        assert_eq!(node.wait_failure().await, reason);
    }

    #[tokio::test]
    async fn late_cancel_after_completed_exchange_still_fails_session() {
        let (mut node, mut streams) = raw_peers(&["B"]).await;
        let mut b = streams.pop().unwrap();
        let rx = node.broadcast(0, b"local");
        assert!(matches!(
            recv_remote(&mut b).await,
            message::Message::Data { exchange_id: 0, .. }
        ));
        send_remote(&mut b, message::encode_state(0, b"", b"remote").unwrap()).await;
        assert!(reply_value(rx).await.is_ok());
        assert!(
            node.commands
                .send(Command::CancelExchange { exchange_id: 0 })
                .is_ok()
        );
        assert!(node.wait_failure().await.contains("cancelled"));
    }

    #[tokio::test]
    async fn duplicate_and_skipped_exchange_ids_fail_session() {
        for ids in [vec![0, 0], vec![1]] {
            let (mut node, mut streams) = raw_peers(&["B"]).await;
            let mut b = streams.pop().unwrap();
            for id in ids {
                send_remote(&mut b, message::encode_state(id, b"", b"bad").unwrap()).await;
            }
            let reason = node.wait_failure().await;
            assert!(reason.contains("Unexpected exchange ID"), "{reason}");
        }
    }

    #[tokio::test]
    async fn invalid_finish_fails_session() {
        let (mut node, mut streams) = raw_peers(&["B"]).await;
        let mut b = streams.pop().unwrap();
        send_remote(&mut b, message::encode_finish(1)).await;
        let reason = node.wait_failure().await;
        assert!(reason.contains("Invalid FINISH"), "{reason}");
    }

    #[tokio::test]
    async fn finish_before_last_local_batch_completes_is_legal() {
        // Directly control event ordering; no timing assumptions between readers.
        let expected = HashSet::from(["B".to_owned(), "C".to_owned()]);
        let mut peers = PeerConnections::new(Some(&expected));
        let mut receivers = Vec::new();
        for (index, session) in [(0, 1), (1, 2)] {
            let (sender, receiver) = async_mpsc::channel(SEND_QUEUE_SIZE);
            receivers.push(receiver);
            peers.live.insert(
                index,
                PeerConnection {
                    sender,
                    reader: tokio::spawn(future::pending::<()>()),
                    writer: tokio::spawn(future::pending::<()>()),
                    session,
                    next_recv_id: 0,
                    received_finish: None,
                    finish_sent: false,
                },
            );
        }
        let mut early = EarlyMessages::new(EARLY_MAX_MESSAGES, DEFAULT_MAX_EARLY_BYTES);
        early.reserve_peers(2);
        let mut slots = Vec::new();
        let mut next_id = 0;
        let (reply, rx) = mpsc::channel();
        let mut pending = Some(PendingExchange {
            batch: Batch::new(0, peers.layout.clone(), Vec::new()),
            reply,
        });

        handle_peer_event(
            PeerEvent::Data {
                peer: 0,
                session: 1,
                exchange_id: 0,
                data: Bytes::from_static(b"B"),
            },
            &mut peers,
            &mut early,
            &mut pending,
            &mut next_id,
            &mut slots,
            false,
        )
        .unwrap();
        handle_peer_event(
            PeerEvent::Finish {
                peer: 0,
                session: 1,
                next_id: 1,
            },
            &mut peers,
            &mut early,
            &mut pending,
            &mut next_id,
            &mut slots,
            false,
        )
        .unwrap();
        assert!(pending.is_some());
        assert_eq!(next_id, 0);
        handle_peer_event(
            PeerEvent::Data {
                peer: 1,
                session: 2,
                exchange_id: 0,
                data: Bytes::from_static(b"C"),
            },
            &mut peers,
            &mut early,
            &mut pending,
            &mut next_id,
            &mut slots,
            false,
        )
        .unwrap();
        assert!(pending.is_none());
        assert_eq!(next_id, 1);
        let received = reply_value(rx).await.unwrap();
        assert_eq!(received["B"].as_ref(), b"B");
        assert_eq!(received["C"].as_ref(), b"C");

        for (_, peer) in peers.live.drain() {
            peer.reader.abort();
            peer.writer.abort();
        }
        drop(receivers);
    }

    #[tokio::test]
    async fn normal_finish_and_drain() {
        let (node, mut streams) = raw_peers(&["B"]).await;
        let mut b = streams.pop().unwrap();
        let rx = node.broadcast(0, b"local");
        assert!(matches!(
            recv_remote(&mut b).await,
            message::Message::Data { exchange_id: 0, .. }
        ));
        send_remote(&mut b, message::encode_state(0, b"", b"remote").unwrap()).await;
        assert!(reply_value(rx).await.is_ok());

        let drained = node.drain();
        assert_eq!(
            recv_remote(&mut b).await,
            message::Message::Finish { next_id: 1 }
        );
        send_remote(&mut b, message::encode_finish(1)).await;
        b.shutdown().await.unwrap();
        assert!(reply_value(drained).await.is_ok());
        node.stop().await;
    }

    #[tokio::test]
    async fn drain_times_out_without_peer_finish() {
        let (mut node, streams) = raw_peers(&["B"]).await;
        let (reply, rx) = mpsc::channel();
        assert!(
            node.commands
                .send(Command::Drain {
                    deadline: Instant::now() + Duration::from_millis(100),
                    reply,
                })
                .is_ok()
        );
        assert_eq!(reply_value(rx).await.unwrap_err(), "Drain timed out");
        assert_eq!(node.wait_failure().await, "Drain timed out");
        // Keep the peer alive until the timeout, not a TCP disconnect.
        drop(streams);
    }

    #[tokio::test]
    async fn loopback_broadcast_neighborwise_and_concurrent_finish() {
        // The port probe has the same bind-race limitation as the old test.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let b = RunningNode::start(
            "B",
            port,
            HashMap::from([("A".into(), "127.0.0.1:1".into())]),
        )
        .await;
        let a = RunningNode::start(
            "A",
            0,
            HashMap::from([("B".into(), format!("127.0.0.1:{port}"))]),
        )
        .await;
        a.wait_connected(&["B"]).await;
        b.wait_connected(&["A"]).await;

        let mut retained = Vec::new();
        let sizes = [0, 5, 256, 8191, 8192, 128 * 1024, 5];
        for (iteration, size) in sizes.into_iter().enumerate() {
            let exchange_id = iteration as u64;
            let left = vec![0x31; size];
            let right = vec![0x52; size];
            let result_a = a.broadcast(exchange_id, &left);
            tokio::time::sleep(Duration::from_millis(2)).await;
            let frame_b = message::encode_state(exchange_id, b"", &right).unwrap();
            let result_b = b.exchange(
                exchange_id,
                ExchangeData::Neighborwise(HashMap::from([("A".into(), frame_b.into())])),
            );
            let received_a = reply_value(result_a).await.unwrap();
            let received_b = reply_value(result_b).await.unwrap();
            assert_eq!(&received_a["B"][4..], right.as_slice());
            assert_eq!(&received_b["A"][4..], left.as_slice());
            retained.push((received_a["B"].clone(), right));
        }
        for (frame, expected) in retained {
            assert_eq!(&frame[4..], expected.as_slice());
        }

        // Both FINISH requests must be submitted before either wait completes.
        let drain_a = a.drain();
        let drain_b = b.drain();
        assert!(reply_value(drain_a).await.is_ok());
        assert!(reply_value(drain_b).await.is_ok());
        a.stop().await;
        b.stop().await;
    }

    #[test]
    fn borrowed_frame_is_shared_until_last_writer_reference_drops() {
        Python::initialize();
        Python::attach(|py| {
            let exporter = PyBytes::new(py, b"shared-payload");
            let original_ptr = exporter.as_bytes().as_ptr();
            let head = message::encode_state(0, b"meta", &[]).unwrap();
            let borrowed = unsafe {
                BorrowedFrame::new(head, exporter.as_any(), exporter.as_bytes()).unwrap()
            };
            assert_eq!(borrowed.payload().as_ptr(), original_ptr);
            let frame = DataFrame::Borrowed(Arc::new(borrowed));
            let writer = frame.clone();
            let weak = match &writer {
                DataFrame::Borrowed(borrowed) => Arc::downgrade(borrowed),
                _ => unreachable!(),
            };
            drop(exporter);
            drop(frame);
            assert!(weak.upgrade().is_some());
            match &writer {
                DataFrame::Borrowed(frame) => assert_eq!(frame.payload(), b"shared-payload"),
                _ => unreachable!(),
            }
            drop(writer);
            assert!(weak.upgrade().is_none());
        });
    }

    #[test]
    fn borrowed_and_owned_frames_have_identical_wire_content() {
        Python::initialize();
        Python::attach(|py| {
            for payload in [b"".as_slice(), b"content".as_slice()] {
                let exporter = PyBytes::new(py, payload);
                let meta = b"metadata";
                let owned = message::encode_state(42, meta, payload).unwrap();
                let head = message::encode_state(42, meta, &[]).unwrap();
                let borrowed = unsafe {
                    BorrowedFrame::new(head, exporter.as_any(), exporter.as_bytes()).unwrap()
                };
                let mut assembled = borrowed.head.to_vec();
                assembled.extend_from_slice(borrowed.payload());
                assert_eq!(assembled.as_slice(), owned.as_ref());
            }
        });
    }
}
