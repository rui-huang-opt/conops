use std::{
    collections::{HashMap, HashSet},
    ffi::{c_int, c_void},
    future, io,
    net::{Ipv4Addr, SocketAddr},
    ptr,
    sync::{Arc, Mutex, MutexGuard, OnceLock, Weak, mpsc},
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
    time::{Interval, MissedTickBehavior, interval, timeout},
};

use crate::discovery::{DiscoveredPeer, Discovery};
use crate::exchange::{Batch, EarlyMessages, PeerIndex, PeerLayout};
use crate::message;
use crate::tcp::{FrameReader, recv_message, send_message, send_message_parts};

const HELLO_MAX_SIZE: usize = 1024;
const SEND_QUEUE_SIZE: usize = 32;
const EVENT_QUEUE_SIZE: usize = 64;
const EVENT_BATCH_LIMIT: usize = 16;

const DEFAULT_MAX_MESSAGE_SIZE: usize = 64 * 1024 * 1024;
const DEFAULT_MAX_EARLY_BYTES: usize = 128 * 1024 * 1024;

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const COMMAND_TIMEOUT: Duration = Duration::from_secs(2);
const CONNECT_RETRY_INTERVAL: Duration = Duration::from_secs(2);

const WAIT_CONNECTED_TIMEOUT_ERROR: &str = "Not all neighbors connected before timeout";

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

type CommandSender = async_mpsc::UnboundedSender<Command>;

enum Command {
    Connect {
        peer_id: String,
        address: String,
        reply: mpsc::Sender<Result<(), String>>,
    },
    Peers {
        reply: mpsc::Sender<Vec<String>>,
    },
    WaitConnected {
        waiter: ConnectionWaiter,
        check_only: bool,
    },
    Exchange {
        exchange_id: u64,
        data: ExchangeData,
        reply: mpsc::Sender<Result<HashMap<String, Bytes>, String>>,
    },
    Drain {
        deadline: Instant,
        reply: mpsc::Sender<Result<(), String>>,
    },
    Reconfigure {
        topology: Box<TopologyUpdate>,
        deadline: Option<Instant>,
        reply: mpsc::Sender<Result<(), String>>,
    },
}

/// An owned protocol header with a borrowed NumPy payload.
///
/// The private memoryview keeps the prepared array and its underlying
/// storage alive. With copy=False, callers must not modify or invalidate
/// the storage, including through aliases or reused transform buffers,
/// while any frame reference remains alive, even after exchange returns
/// or times out.
struct BorrowedFrame {
    head: Bytes,
    _owner: Py<PyMemoryView>,
    payload_ptr: *const u8,
    payload_len: usize,
}

// SAFETY: The owner keeps the storage alive, and new() requires it to
// remain immutable at a stable address. Worker threads only read its bytes,
// and Py<T> handles deferred reference counting on detached threads.
unsafe impl Send for BorrowedFrame {}
unsafe impl Sync for BorrowedFrame {}

impl BorrowedFrame {
    /// # Safety
    /// The payload must be contiguous storage exported by object and remain
    /// immutable at a stable address until all frame references are dropped.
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

        // SAFETY: new() guarantees valid, immutable storage for the lifetime of self.
        unsafe { std::slice::from_raw_parts(self.payload_ptr, self.payload_len) }
    }
}

struct Established {
    peer_id: String,
    stream: TcpStream,
    outgoing: bool,
    reply: Option<mpsc::Sender<Result<(), String>>>,
}

// A connection attempt always reports completion, so 'connecting' gets cleared even if TCP/HELLO fails.
// Incoming accepted connections have no attempt ID.
enum ConnectEvent {
    Established(Established),
    Failed {
        peer_id: String,
        reason: String,
        reply: Option<mpsc::Sender<Result<(), String>>>,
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
    epoch: u64,
    peer_id: String,
    addresses: Vec<String>,
    events: async_mpsc::UnboundedSender<ConnectEvent>,
    reply: Option<mpsc::Sender<Result<(), String>>>,
    interface: Option<Ipv4Addr>,
) {
    let my_id = my_id.to_owned();
    tokio::spawn(async move {
        let mut last_error = "No candidate addresses".to_owned();
        let mut connected = None;

        for address in addresses {
            let attempt = timeout(CONNECT_TIMEOUT, async {
                let stream = connect_tcp(&address, interface).await?;
                handshake(stream, &my_id, epoch).await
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

fn start_handshake(
    my_id: &str,
    epoch: u64,
    stream: TcpStream,
    events: async_mpsc::UnboundedSender<ConnectEvent>,
) {
    let my_id = my_id.to_owned();

    tokio::spawn(async move {
        match timeout(HANDSHAKE_TIMEOUT, handshake(stream, &my_id, epoch)).await {
            Ok(Ok((peer_id, stream))) => {
                let _ = events.send(ConnectEvent::Established(Established {
                    peer_id,
                    stream,
                    outgoing: false,
                    reply: None,
                }));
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

#[derive(Clone, Copy, PartialEq, Eq)]
struct EpochBoundary {
    next_id: u64,
    next_epoch: Option<u64>,
}

impl EpochBoundary {
    fn name(&self) -> &'static str {
        if self.next_epoch.is_some() {
            "SWITCH"
        } else {
            "FINISH"
        }
    }
}

enum PeerEvent {
    Data {
        peer: PeerIndex,
        exchange_id: u64,
        data: Bytes,
    },
    Boundary {
        peer: PeerIndex,
        boundary: EpochBoundary,
    },
    BoundarySent {
        peer: PeerIndex,
    },
    Closed {
        peer: PeerIndex,
        reason: String,
    },
}

// DATA retains an owned snapshot or a borrowed exporter.
enum Outbound {
    Data(DataFrame),
    Boundary(EpochBoundary),
}

struct PeerConnection {
    sender: async_mpsc::Sender<Outbound>,
    reader: JoinHandle<Option<FrameReader<OwnedReadHalf>>>,
    writer: JoinHandle<Option<OwnedWriteHalf>>,
    next_recv_id: u64,
    received_boundary: Option<EpochBoundary>,
    boundary_sent: bool,
}

/// Stable names/indices plus the currently live sessions. The fixed layout is
/// shared by all exchanges; manual-mode layouts change only at connect/close.
struct PeerConnections {
    ids: Vec<String>,
    indices: HashMap<String, PeerIndex>,
    live: HashMap<PeerIndex, PeerConnection>,
    layout: Arc<PeerLayout>,
    fixed: bool,
    first_boundary_peer: Option<PeerIndex>,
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
            first_boundary_peer: None,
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

    fn all_connected(&self) -> bool {
        // Registration admits only distinct peers from the configured set.
        self.fixed && self.live.len() == self.ids.len()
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

    /// Reuse shared connections after the old tasks reach the epoch boundary.
    /// Keep each reader intact so buffered input survives the switch.
    async fn reuse_connections(
        &mut self,
        old_peers: PeerConnections,
        max_message_size: usize,
        events: &async_mpsc::Sender<PeerEvent>,
    ) -> Result<(), String> {
        for (old_index, peer) in old_peers.live {
            let peer_id = &old_peers.ids[old_index];
            let Some(index) = self.index(peer_id) else {
                peer.reader.abort();
                peer.writer.abort();
                continue;
            };

            let (Ok(Some(reader)), Ok(Some(writer))) = (peer.reader.await, peer.writer.await)
            else {
                return Err(format!("Cannot retain connection to {peer_id}"));
            };

            let connection = spawn_peer(reader, writer, index, max_message_size, events);
            self.live.insert(index, connection);
        }

        Ok(())
    }
}

struct PendingExchange {
    batch: Batch,
    reply: mpsc::Sender<Result<HashMap<String, Bytes>, String>>,
}

struct ExchangeContext {
    next_id: u64,
    pending: Option<PendingExchange>,
    recycled_slots: Vec<Option<Bytes>>,
    early: EarlyMessages,
}

impl ExchangeContext {
    fn new(max_early_bytes: usize, peer_count: usize) -> Self {
        let mut early = EarlyMessages::new(max_early_bytes);
        early.reserve_peers(peer_count);

        Self {
            next_id: 0,
            pending: None,
            recycled_slots: Vec::new(),
            early,
        }
    }
}

struct TopologyUpdate {
    epoch: u64,
    neighbors: HashSet<String>,
    addresses: Option<HashMap<String, String>>,
}

enum DrainPurpose {
    Shutdown,
    Reconfigure(Box<TopologyUpdate>),
}

impl DrainPurpose {
    fn boundary(&self, peer_id: &str, next_id: u64) -> EpochBoundary {
        let next_epoch = match self {
            Self::Reconfigure(topology) if topology.neighbors.contains(peer_id) => {
                Some(topology.epoch)
            }
            _ => None,
        };

        EpochBoundary {
            next_id,
            next_epoch,
        }
    }
}

struct DrainRequest {
    deadline: Option<Instant>,
    next_id: u64,
    purpose: DrainPurpose,
    remaining: usize,
    reply: mpsc::Sender<Result<(), String>>,
}

impl DrainRequest {
    fn timeout_reason(&self) -> String {
        match &self.purpose {
            DrainPurpose::Shutdown => "Drain timed out".into(),
            DrainPurpose::Reconfigure(_) => "Reconfiguration timed out".into(),
        }
    }
}

/// Pending until all retained and newly connected peers are ready.
struct ConfigureRequest {
    deadline: Option<Instant>,
    reply: mpsc::Sender<Result<(), String>>,
}

enum NetworkPhase {
    Configuring(Option<ConfigureRequest>),
    Exchanging,
    Draining(DrainRequest),
    Drained,
}

enum NetworkEvent {
    Accepted(io::Result<(TcpStream, SocketAddr)>),
    Command(Option<Command>),
    Connect(Option<ConnectEvent>),
    Discovered(Option<DiscoveredPeer>),
    Retry,
    Peer(Option<PeerEvent>),
}

struct ConnectionWaiter {
    // The caller owns the strong reference for the duration of the wait.
    lifetime: Weak<()>,
    reply: mpsc::Sender<Result<(), String>>,
}

struct ConnectionSetup {
    discovery: Option<Discovery>,
    waiter: Option<ConnectionWaiter>,
    connecting: HashSet<String>,
    addresses: HashMap<String, Vec<String>>,
    retry: Interval,
    event_tx: async_mpsc::UnboundedSender<ConnectEvent>,
    event_rx: async_mpsc::UnboundedReceiver<ConnectEvent>,
}

impl ConnectionSetup {
    fn new(
        discovery: Option<Discovery>,
        static_addresses: Option<HashMap<String, String>>,
    ) -> Self {
        let (event_tx, event_rx) = async_mpsc::unbounded_channel();

        let addresses = static_addresses
            .unwrap_or_default()
            .into_iter()
            .map(|(peer_id, address)| (peer_id, vec![address]))
            .collect();

        let mut retry = interval(CONNECT_RETRY_INTERVAL);
        retry.set_missed_tick_behavior(MissedTickBehavior::Skip);

        Self {
            discovery,
            waiter: None,
            connecting: HashSet::new(),
            addresses,
            retry,
            event_tx,
            event_rx,
        }
    }

    fn notify_waiter(&mut self, result: Result<(), String>) {
        if let Some(waiter) = self.waiter.take() {
            // A caller may already have timed out or been interrupted.
            let _ = waiter.reply.send(result);
        }
    }

    /// Close configuration-only inputs and release any unregistered connections.
    fn freeze(&mut self) {
        self.discovery = None;
        self.event_rx.close();

        while let Ok(event) = self.event_rx.try_recv() {
            match event {
                ConnectEvent::Established(established) => {
                    if let Some(reply) = established.reply {
                        let _ = reply.send(Err("Peer set is frozen".into()));
                    }
                }
                ConnectEvent::Failed { reason, reply, .. } => {
                    if let Some(reply) = reply {
                        let _ = reply.send(Err(reason));
                    }
                }
            }
        }
    }
}

async fn handshake(
    mut stream: TcpStream,
    my_id: &str,
    epoch: u64,
) -> io::Result<(String, TcpStream)> {
    stream.set_nodelay(true)?;
    let hello = format!("HELLO4 {epoch} {my_id}");
    send_message(&mut stream, hello.as_bytes(), HELLO_MAX_SIZE).await?;

    let buffer = recv_message(&mut stream, HELLO_MAX_SIZE).await?;
    let text = std::str::from_utf8(&buffer)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Invalid UTF-8 in HELLO"))?;
    let (remote_epoch, peer_id) = text
        .strip_prefix("HELLO4 ")
        .and_then(|hello| hello.split_once(' '))
        .filter(|(_, id)| !id.is_empty() && !id.contains(char::is_whitespace))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Invalid HELLO"))?;
    let remote_epoch = remote_epoch
        .parse::<u64>()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Invalid HELLO epoch"))?;

    if remote_epoch != epoch {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("HELLO epoch mismatch: expected {epoch}, got {remote_epoch}"),
        ));
    }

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
    mut reader: FrameReader<OwnedReadHalf>,
    peer: PeerIndex,
    max_message_size: usize,
    events: async_mpsc::Sender<PeerEvent>,
) -> Option<FrameReader<OwnedReadHalf>> {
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
                exchange_id,
                data: payload,
            },

            Ok(message::Message::Finish { next_id }) => {
                let boundary = EpochBoundary {
                    next_id,
                    next_epoch: None,
                };
                let _ = events.send(PeerEvent::Boundary { peer, boundary }).await;
                return None;
            }

            Ok(message::Message::Switch { next_id, epoch }) => {
                let boundary = EpochBoundary {
                    next_id,
                    next_epoch: Some(epoch),
                };
                if events
                    .send(PeerEvent::Boundary { peer, boundary })
                    .await
                    .is_err()
                {
                    return None;
                }

                // Keep any bytes already buffered for the next epoch.
                return Some(reader);
            }

            Err(err) => {
                let _ = events
                    .send(PeerEvent::Closed {
                        peer,
                        reason: err.to_string(),
                    })
                    .await;

                return None;
            }
        };

        if events.send(event).await.is_err() {
            return None;
        }
    }
}

async fn write_peer(
    mut writer: OwnedWriteHalf,
    mut outbound: async_mpsc::Receiver<Outbound>,
    peer: PeerIndex,
    max_message_size: usize,
    events: async_mpsc::Sender<PeerEvent>,
) -> Option<OwnedWriteHalf> {
    while let Some(frame) = outbound.recv().await {
        let result = match frame {
            Outbound::Data(DataFrame::Owned(data)) => {
                send_message(&mut writer, &data, max_message_size).await
            }

            Outbound::Data(DataFrame::Borrowed(frame)) => {
                send_message_parts(&mut writer, &frame.head, frame.payload(), max_message_size)
                    .await
            }

            Outbound::Boundary(boundary) => {
                let frame = match boundary.next_epoch {
                    Some(epoch) => message::encode_switch(boundary.next_id, epoch),
                    None => message::encode_finish(boundary.next_id),
                };

                let result = async {
                    send_message(&mut writer, &frame, max_message_size).await?;
                    if boundary.next_epoch.is_none() {
                        writer.shutdown().await?;
                    }
                    Ok::<(), io::Error>(())
                }
                .await;

                let event = match result {
                    Ok(()) => PeerEvent::BoundarySent { peer },
                    Err(err) => {
                        let _ = events
                            .send(PeerEvent::Closed {
                                peer,
                                reason: err.to_string(),
                            })
                            .await;
                        return None;
                    }
                };

                if events.send(event).await.is_err() {
                    return None;
                }

                return boundary.next_epoch.map(|_| writer);
            }
        };

        if let Err(err) = result {
            let _ = events
                .send(PeerEvent::Closed {
                    peer,
                    reason: err.to_string(),
                })
                .await;

            return None;
        }
    }

    None
}

fn spawn_peer(
    reader: FrameReader<OwnedReadHalf>,
    writer: OwnedWriteHalf,
    index: PeerIndex,
    max_message_size: usize,
    events: &async_mpsc::Sender<PeerEvent>,
) -> PeerConnection {
    let (sender, outbound) = async_mpsc::channel(SEND_QUEUE_SIZE);
    let reader = tokio::spawn(read_peer(reader, index, max_message_size, events.clone()));
    let writer = tokio::spawn(write_peer(
        writer,
        outbound,
        index,
        max_message_size,
        events.clone(),
    ));

    PeerConnection {
        sender,
        reader,
        writer,
        next_recv_id: 0,
        received_boundary: None,
        boundary_sent: false,
    }
}

fn register_peer(
    node_id: &str,
    expected: Option<&HashSet<String>>,
    peers: &mut PeerConnections,
    max_message_size: usize,
    events: &async_mpsc::Sender<PeerEvent>,
    established: Established,
) -> bool {
    let Established {
        peer_id,
        stream,
        outgoing,
        reply,
    } = established;

    let result = if expected.is_some_and(|allowed| !allowed.contains(&peer_id)) {
        Err(format!("Peer {peer_id} is not in configured neighbors"))
    } else if outgoing != (node_id < peer_id.as_str()) {
        Err("Unexpected connection direction".to_owned())
    } else if peers.contains_id(&peer_id) {
        Err(format!("Duplicate connection: {peer_id}"))
    } else {
        let index = peers.intern(&peer_id);

        let (reader, writer) = stream.into_split();
        peers.live.insert(
            index,
            spawn_peer(
                FrameReader::new(reader),
                writer,
                index,
                max_message_size,
                events,
            ),
        );

        peers.refresh_manual_layout();

        info!("[{node_id}] Connected to {peer_id}");

        Ok(())
    };

    let registered = result.is_ok();
    if let Some(reply) = reply {
        let _ = reply.send(result);
    }

    registered
}

fn prepare_exchange(
    exchange_id: u64,
    data: &ExchangeData,
    neighbors: Option<&HashSet<String>>,
    connecting: &HashSet<String>,
    peers: &PeerConnections,
    exchange: &mut ExchangeContext,
) -> Result<Batch, String> {
    const NEIGHBORWISE_MISMATCH: &str = "Neighborwise states must match connected peers";

    // lock_exchange serializes submissions and rejects exhausted IDs.
    debug_assert!(exchange.pending.is_none());
    debug_assert_ne!(exchange_id, u64::MAX);

    let next_exchange_id = exchange.next_id;
    if exchange_id != next_exchange_id {
        return Err(format!(
            "Unexpected exchange ID: expected {next_exchange_id}, got {exchange_id}"
        ));
    }

    if let Some(expected) = neighbors {
        if peers.live.len() != expected.len() {
            return Err("Not all configured neighbors are connected".into());
        }
    } else if !connecting.is_empty() {
        return Err("Connections are still being established".into());
    }

    if let Some(index) = peers.first_boundary_peer {
        return Err(format!(
            "Peer {} has finished its exchange epoch",
            peers.ids[index]
        ));
    }

    if let ExchangeData::Neighborwise(frames) = data
        && frames.len() != peers.live.len()
    {
        return Err(NEIGHBORWISE_MISMATCH.into());
    }

    // Resolve every frame and reserve every queue slot before sending any DATA.
    let mut permits = Vec::with_capacity(peers.live.len());

    for (&index, peer) in &peers.live {
        let peer_id = &peers.ids[index];
        let frame = data.for_peer(peer_id).ok_or(NEIGHBORWISE_MISMATCH)?;
        let permit = peer
            .sender
            .try_reserve()
            .map_err(|err| format!("Cannot queue message to {peer_id}: {err}"))?;

        permits.push((permit, frame));
    }

    let mut batch = Batch::new(
        exchange_id,
        peers.layout.clone(),
        std::mem::take(&mut exchange.recycled_slots),
    );

    exchange
        .early
        .fill_batch(&mut batch)
        .map_err(str::to_owned)?;

    for (permit, frame) in permits {
        permit.send(Outbound::Data(frame.clone()));
    }

    Ok(batch)
}

fn complete_exchange(exchange: &mut ExchangeContext) -> Result<(), String> {
    let Some(active) = exchange
        .pending
        .take_if(|active| active.batch.is_complete())
    else {
        return Ok(());
    };

    debug_assert_eq!(active.batch.exchange_id(), exchange.next_id);

    let (results, slots) = active.batch.take().expect("checked complete batch");

    exchange.recycled_slots = slots;
    exchange.next_id += 1;

    active
        .reply
        .send(Ok(results))
        .map_err(|_| "Exchange caller stopped waiting".to_owned())
}

fn queue_boundary(
    peers: &PeerConnections,
    next_id: u64,
    purpose: &DrainPurpose,
) -> Result<(), String> {
    let mut permits = Vec::with_capacity(peers.live.len());

    for (&index, peer) in &peers.live {
        let peer_id = &peers.ids[index];
        let boundary = purpose.boundary(peer_id, next_id);

        if peer.next_recv_id != next_id {
            return Err(format!(
                "Cannot finish: exchange count mismatch with {peer_id}"
            ));
        }

        if peer
            .received_boundary
            .is_some_and(|received| received != boundary)
        {
            return Err(format!("Epoch boundary mismatch with {peer_id}"));
        }

        let permit = peer
            .sender
            .try_reserve()
            .map_err(|err| format!("Cannot queue {} to {peer_id}: {err}", boundary.name()))?;

        permits.push((permit, boundary));
    }

    for (permit, boundary) in permits {
        permit.send(Outbound::Boundary(boundary));
    }

    Ok(())
}

fn try_complete_configuration(
    phase: &mut NetworkPhase,
    peers: &PeerConnections,
    setup: &mut ConnectionSetup,
) -> Result<(), String> {
    let NetworkPhase::Configuring(pending) = phase else {
        return Ok(());
    };

    if pending
        .as_ref()
        .and_then(|request| request.deadline)
        .is_some_and(|deadline| Instant::now() >= deadline)
    {
        return Err("Reconfiguration timed out".into());
    }

    if !peers.all_connected() {
        return Ok(());
    }

    if let Some(request) = pending.take() {
        request
            .reply
            .send(Ok(()))
            .map_err(|_| "Reconfiguration caller stopped waiting".to_owned())?;
    }

    setup.notify_waiter(Ok(()));
    Ok(())
}

fn handle_peer_event(
    event: PeerEvent,
    peers: &mut PeerConnections,
    exchange: &mut ExchangeContext,
    epoch: u64,
    draining: Option<&mut DrainRequest>,
) -> Result<(), String> {
    let peer = match &event {
        PeerEvent::Data { peer, .. }
        | PeerEvent::Boundary { peer, .. }
        | PeerEvent::BoundarySent { peer }
        | PeerEvent::Closed { peer, .. } => *peer,
    };

    let Some(connection) = peers.live.get_mut(&peer) else {
        return Ok(());
    };

    let peer_id = &peers.ids[peer];

    match event {
        PeerEvent::Data {
            exchange_id, data, ..
        } => {
            if draining.is_some() {
                return Err(format!("Received DATA from {peer_id} during shutdown"));
            }

            // read_peer exits after emitting a boundary for this epoch.
            debug_assert!(connection.received_boundary.is_none());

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

            let current = exchange.next_id;

            let result = match exchange.pending.as_mut() {
                Some(active) if exchange_id == current => active.batch.insert(peer, data),

                Some(active)
                    if current.checked_add(1) == Some(exchange_id)
                        && active.batch.has_received(peer) =>
                {
                    exchange.early.insert(exchange_id, peer, data)
                }

                None if exchange_id == current => exchange.early.insert(exchange_id, peer, data),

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

            complete_exchange(exchange)?;
        }

        PeerEvent::Boundary { boundary, .. } => {
            let next_id = boundary.next_id;
            let kind = boundary.name();

            if connection.received_boundary.is_some() {
                return Err(format!("Duplicate {kind} from {peer_id}"));
            }

            if next_id != connection.next_recv_id {
                return Err(format!(
                    "Invalid {kind} from {peer_id}: \
                     expected {}, got {next_id}",
                    connection.next_recv_id
                ));
            }

            if boundary
                .next_epoch
                .is_some_and(|next_epoch| next_epoch <= epoch)
            {
                return Err(format!("Invalid SWITCH epoch from {peer_id}"));
            }

            let expected = match exchange.pending.as_ref() {
                Some(active) if active.batch.has_received(peer) => exchange
                    .next_id
                    .checked_add(1)
                    .ok_or_else(|| "Exchange ID exhausted".to_owned())?,

                Some(_) => {
                    return Err(format!(
                        "Peer {peer_id} finished before providing \
                         DATA for exchange {}",
                        exchange.next_id
                    ));
                }

                None => exchange.next_id,
            };

            if next_id != expected {
                return Err(format!(
                    "Final exchange count mismatch with {peer_id}: \
                     expected {expected}, got {next_id}"
                ));
            }

            // Boundaries received before draining are checked by queue_boundary.
            if let Some(request) = draining {
                if boundary != request.purpose.boundary(peer_id, request.next_id) {
                    return Err(format!("Epoch boundary mismatch with {peer_id}"));
                }

                if connection.boundary_sent {
                    request.remaining -= 1;
                }
            }

            connection.received_boundary = Some(boundary);
            peers.first_boundary_peer.get_or_insert(peer);
        }

        PeerEvent::BoundarySent { .. } => {
            let Some(request) = draining.filter(|_| !connection.boundary_sent) else {
                return Err(format!(
                    "Unexpected epoch boundary completion for {peer_id}"
                ));
            };

            connection.boundary_sent = true;
            if connection.received_boundary.is_some() {
                request.remaining -= 1;
            }
        }

        PeerEvent::Closed { reason, .. } => {
            return Err(format!("Peer {peer_id} disconnected: {reason}"));
        }
    }

    Ok(())
}

/// First terminal error for one worker lifetime, shared across topology epochs.
type SessionFailure = Arc<OnceLock<String>>;

/// Publish before replying so the frontend cannot replace a worker error
/// with a generic abort when it wakes up.
fn fail_request<T>(
    failure: &OnceLock<String>,
    reply: mpsc::Sender<Result<T, String>>,
    reason: String,
) {
    let first = failure.get_or_init(|| reason);
    let _ = reply.send(Err(first.clone()));
}

async fn wait_deadline(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => {
            tokio::time::sleep_until(deadline.into()).await;
        }
        None => future::pending::<()>().await,
    }
}

async fn run_network(
    node_id: String,
    port: u16,
    mut neighbors: Option<HashSet<String>>,
    group_id: String,
    mut epoch: u64,
    addresses: Option<HashMap<String, String>>,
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

    let local_addr = match listener.local_addr() {
        Ok(addr) => addr,
        Err(err) => {
            let _ = ready_tx.send(Err(err.to_string()));
            return;
        }
    };

    let actual_port = local_addr.port();

    // UDP scouting is used only for automatic discovery.
    let discovery = if neighbors.is_some() && addresses.is_none() {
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

    info!("[{node_id}] Listening on {local_addr}");

    let _ = ready_tx.send(Ok(()));

    let mut setup = ConnectionSetup::new(discovery, addresses);

    let (mut peer_event_tx, mut peer_event_rx) = async_mpsc::channel::<PeerEvent>(EVENT_QUEUE_SIZE);

    let mut peers = PeerConnections::new(neighbors.as_ref());
    let mut exchange = ExchangeContext::new(config.max_early_bytes, peers.ids.len());
    let mut phase = NetworkPhase::Configuring(None);

    'network: loop {
        let event = match &phase {
            NetworkPhase::Configuring(request) => tokio::select! {
                _ = &mut stop_rx => break 'network,
                command = command_rx.recv() => NetworkEvent::Command(command),
                peer_event = peer_event_rx.recv() => NetworkEvent::Peer(peer_event),
                accepted = listener.accept() => NetworkEvent::Accepted(accepted),
                connect_event = setup.event_rx.recv() => NetworkEvent::Connect(connect_event),
                discovered_peer = async {
                    match setup.discovery.as_mut() {
                        Some(discovery) => discovery.next().await,
                        None => future::pending().await,
                    }
                } => NetworkEvent::Discovered(discovered_peer),
                _ = setup.retry.tick(), if !setup.addresses.is_empty() => NetworkEvent::Retry,
                _ = wait_deadline(request.as_ref().and_then(|request| request.deadline)) => {
                    let _ = failure.set("Reconfiguration timed out".into());
                    break 'network;
                }
            },

            NetworkPhase::Exchanging => tokio::select! {
                _ = &mut stop_rx => break 'network,
                command = command_rx.recv() => NetworkEvent::Command(command),
                peer_event = peer_event_rx.recv() => NetworkEvent::Peer(peer_event),
            },

            NetworkPhase::Draining(request) => tokio::select! {
                _ = &mut stop_rx => break 'network,
                command = command_rx.recv() => NetworkEvent::Command(command),
                peer_event = peer_event_rx.recv() => NetworkEvent::Peer(peer_event),
                _ = wait_deadline(request.deadline) => {
                    let _ = failure.set(request.timeout_reason());
                    break 'network;
                }
            },

            NetworkPhase::Drained => tokio::select! {
                _ = &mut stop_rx => break 'network,
                command = command_rx.recv() => NetworkEvent::Command(command),
            },
        };

        match event {
            NetworkEvent::Accepted(accepted) => match accepted {
                Ok((stream, _)) => {
                    start_handshake(&node_id, epoch, stream, setup.event_tx.clone());
                }

                Err(err) => {
                    let _ = failure.set(format!("Accept failed: {err}"));
                    break 'network;
                }
            },

            NetworkEvent::Command(command) => {
                match command {
                    Some(Command::Connect {
                        peer_id,
                        address,
                        reply,
                    }) => {
                        if !matches!(phase, NetworkPhase::Configuring(None)) {
                            let _ = reply.send(Err("Peer set is frozen".into()));
                            continue;
                        }

                        if neighbors
                            .as_ref()
                            .is_some_and(|ids| !ids.contains(&peer_id))
                        {
                            let _ = reply
                                .send(Err(format!("Peer {peer_id} is not a configured neighbor")));
                        } else if peers.contains_id(&peer_id)
                            || !setup.connecting.insert(peer_id.clone())
                        {
                            let _ = reply
                                .send(Err(format!("Already connected or connecting to {peer_id}")));
                        } else {
                            setup
                                .addresses
                                .insert(peer_id.clone(), vec![address.clone()]);

                            start_connect(
                                &node_id,
                                epoch,
                                peer_id,
                                vec![address],
                                setup.event_tx.clone(),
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

                    Some(Command::WaitConnected { waiter, check_only }) => {
                        // Reclaim a previous wait that timed out or was interrupted.
                        let _ = setup.waiter.take_if(|old| old.lifetime.upgrade().is_none());

                        // Check and subscribe in the same event to avoid missing the last HELLO.
                        if setup.waiter.is_some() {
                            let _ = waiter.reply.send(Err(
                                "Another wait_connected call is already in progress".into(),
                            ));
                        } else if peers.all_connected() {
                            let _ = waiter.reply.send(Ok(()));
                        } else if check_only {
                            let _ = waiter.reply.send(Err(WAIT_CONNECTED_TIMEOUT_ERROR.into()));
                        } else if waiter.lifetime.upgrade().is_some() {
                            setup.waiter = Some(waiter);
                        }
                    }

                    Some(Command::Exchange {
                        exchange_id,
                        data,
                        reply,
                    }) => {
                        match &phase {
                            NetworkPhase::Exchanging | NetworkPhase::Configuring(None) => {}
                            NetworkPhase::Configuring(Some(_)) => {
                                let _ = reply.send(Err("Network is reconfiguring".into()));
                                continue;
                            }
                            NetworkPhase::Draining(_) | NetworkPhase::Drained => {
                                let _ = reply.send(Err("Network is shutting down".into()));
                                continue;
                            }
                        }

                        let result = prepare_exchange(
                            exchange_id,
                            &data,
                            neighbors.as_ref(),
                            &setup.connecting,
                            &peers,
                            &mut exchange,
                        );

                        match result {
                            Ok(batch) => {
                                // The peer set cannot change after exchange starts.
                                if matches!(phase, NetworkPhase::Configuring(None)) {
                                    setup.freeze();
                                    phase = NetworkPhase::Exchanging;
                                }

                                exchange.pending = Some(PendingExchange { batch, reply });

                                if let Err(reason) = complete_exchange(&mut exchange) {
                                    let _ = failure.set(reason);
                                    break 'network;
                                }
                            }

                            Err(reason) => {
                                fail_request(&failure, reply, reason);
                                break 'network;
                            }
                        }
                    }

                    Some(Command::Drain { deadline, reply }) => {
                        if matches!(phase, NetworkPhase::Drained) {
                            let _ = reply.send(Ok(()));
                            continue;
                        }

                        if matches!(phase, NetworkPhase::Draining(_)) {
                            let _ = reply.send(Err("Another drain is already in progress".into()));
                            continue;
                        }

                        if matches!(phase, NetworkPhase::Configuring(Some(_))) {
                            let _ = reply.send(Err("Network is reconfiguring".into()));
                            continue;
                        }

                        if exchange.pending.is_some() {
                            let _ = reply
                                .send(Err("Cannot drain while an exchange is in progress".into()));
                            continue;
                        }

                        // An incomplete initial connection does not require a FINISH handshake.
                        let initializing = match &neighbors {
                            Some(expected) => peers.live.len() != expected.len(),
                            None => !setup.connecting.is_empty(),
                        };

                        if initializing {
                            let _ = reply.send(Ok(()));
                            break 'network;
                        }

                        let result = if Instant::now() >= deadline {
                            Err("Drain timed out".into())
                        } else {
                            queue_boundary(&peers, exchange.next_id, &DrainPurpose::Shutdown)
                        };

                        match result {
                            Ok(()) => {
                                if matches!(phase, NetworkPhase::Configuring(None)) {
                                    setup.freeze();
                                }

                                phase = NetworkPhase::Draining(DrainRequest {
                                    deadline: Some(deadline),
                                    next_id: exchange.next_id,
                                    purpose: DrainPurpose::Shutdown,
                                    remaining: peers.live.len(),
                                    reply,
                                });
                            }

                            Err(reason) => {
                                fail_request(&failure, reply, reason);
                                break 'network;
                            }
                        }
                    }

                    Some(Command::Reconfigure {
                        topology,
                        deadline,
                        reply,
                    }) => {
                        // A planned topology change requires a healthy, idle old topology.
                        let new_epoch = topology.epoch;
                        let purpose = DrainPurpose::Reconfigure(topology);
                        let result = if new_epoch <= epoch {
                            Err("New epoch must be greater than the current epoch".into())
                        } else if !matches!(
                            phase,
                            NetworkPhase::Configuring(None) | NetworkPhase::Exchanging
                        ) {
                            Err("Network is not ready for reconfiguration".into())
                        } else if exchange.pending.is_some() {
                            Err("Cannot reconfigure during an exchange".into())
                        } else if !peers.all_connected() {
                            Err("All old neighbors must be connected before reconfiguration".into())
                        } else if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                            Err("Reconfiguration timed out".into())
                        } else {
                            queue_boundary(&peers, exchange.next_id, &purpose)
                        };

                        if let Err(reason) = result {
                            fail_request(&failure, reply, reason);
                            break 'network;
                        }

                        if matches!(phase, NetworkPhase::Configuring(None)) {
                            setup.freeze();
                        }

                        phase = NetworkPhase::Draining(DrainRequest {
                            deadline,
                            next_id: exchange.next_id,
                            purpose,
                            remaining: peers.live.len(),
                            reply,
                        });
                    }

                    None => break 'network,
                }
            }

            NetworkEvent::Connect(connect_event) => match connect_event {
                Some(ConnectEvent::Established(established)) => {
                    if established.outgoing {
                        setup.connecting.remove(&established.peer_id);
                    }

                    if register_peer(
                        &node_id,
                        neighbors.as_ref(),
                        &mut peers,
                        config.max_message_size,
                        &peer_event_tx,
                        established,
                    ) {
                        exchange.early.reserve_peers(peers.ids.len());

                        if let Err(reason) =
                            try_complete_configuration(&mut phase, &peers, &mut setup)
                        {
                            let _ = failure.set(reason);
                            break 'network;
                        }
                    }
                }

                Some(ConnectEvent::Failed {
                    peer_id,
                    reason,
                    reply,
                }) => {
                    setup.connecting.remove(&peer_id);

                    if reply.is_some() && neighbors.is_none() {
                        setup.addresses.remove(&peer_id);
                    }

                    if let Some(reply) = reply {
                        let _ = reply.send(Err(reason));
                    }
                }

                None => {
                    let _ = failure.set("Connection event channel stopped".into());
                    break 'network;
                }
            },

            NetworkEvent::Discovered(discovered_peer) => match discovered_peer {
                Some(peer) => {
                    let peer_id = peer.node_id;

                    if node_id.as_str() < peer_id.as_str()
                        && neighbors.as_ref().is_some_and(|ids| ids.contains(&peer_id))
                        && !peers.contains_id(&peer_id)
                    {
                        let candidates = peer
                            .addresses
                            .into_iter()
                            .map(|addr| addr.to_string())
                            .collect::<Vec<_>>();

                        if !setup.connecting.contains(&peer_id) {
                            setup.connecting.insert(peer_id.clone());
                            start_connect(
                                &node_id,
                                epoch,
                                peer_id.clone(),
                                candidates.clone(),
                                setup.event_tx.clone(),
                                None,
                                interface,
                            );
                        }

                        // Keep the latest addresses for retries, even during an active attempt.
                        setup.addresses.insert(peer_id, candidates);
                    }
                }

                None => {
                    let _ = failure.set("UDP scouting stopped".into());
                    break 'network;
                }
            },

            NetworkEvent::Retry => {
                for (peer_id, candidates) in &setup.addresses {
                    if node_id.as_str() < peer_id.as_str()
                        && !peers.contains_id(peer_id)
                        && setup.connecting.insert(peer_id.clone())
                    {
                        start_connect(
                            &node_id,
                            epoch,
                            peer_id.clone(),
                            candidates.clone(),
                            setup.event_tx.clone(),
                            None,
                            interface,
                        );
                    }
                }
            }

            NetworkEvent::Peer(peer_event) => {
                let mut draining = match &mut phase {
                    NetworkPhase::Draining(request) => Some(request),
                    _ => None,
                };
                let Some(peer_event) = peer_event else {
                    let _ = failure.set("Peer event channel stopped".into());
                    break 'network;
                };

                if let Err(reason) = handle_peer_event(
                    peer_event,
                    &mut peers,
                    &mut exchange,
                    epoch,
                    draining.as_deref_mut(),
                ) {
                    let _ = failure.set(reason);
                    break 'network;
                }

                // Batch only events that are already available.
                for _ in 1..EVENT_BATCH_LIMIT {
                    let Ok(peer_event) = peer_event_rx.try_recv() else {
                        break;
                    };

                    if let Err(reason) = handle_peer_event(
                        peer_event,
                        &mut peers,
                        &mut exchange,
                        epoch,
                        draining.as_deref_mut(),
                    ) {
                        let _ = failure.set(reason);
                        break 'network;
                    }
                }
            }
        }

        if let NetworkPhase::Draining(request) = &phase {
            if request
                .deadline
                .is_some_and(|deadline| Instant::now() >= deadline)
            {
                let _ = failure.set(request.timeout_reason());
                break 'network;
            }

            if request.remaining == 0 {
                let NetworkPhase::Draining(request) =
                    std::mem::replace(&mut phase, NetworkPhase::Drained)
                else {
                    unreachable!("checked draining phase");
                };

                match request.purpose {
                    DrainPurpose::Shutdown => {
                        let _ = request.reply.send(Ok(()));
                    }

                    DrainPurpose::Reconfigure(topology) => {
                        let TopologyUpdate {
                            epoch: new_epoch,
                            neighbors: new_neighbors,
                            addresses,
                        } = *topology;

                        let discovery = if addresses.is_none() {
                            match Discovery::new(&node_id, actual_port, &group_id, interface) {
                                Ok(discovery) => Some(discovery),
                                Err(err) => {
                                    let reason = format!("Cannot restart UDP scouting: {err}");
                                    fail_request(&failure, request.reply, reason);
                                    break 'network;
                                }
                            }
                        } else {
                            None
                        };

                        epoch = new_epoch;
                        neighbors = Some(new_neighbors);
                        setup = ConnectionSetup::new(discovery, addresses);
                        (peer_event_tx, peer_event_rx) =
                            async_mpsc::channel::<PeerEvent>(EVENT_QUEUE_SIZE);
                        let old_peers =
                            std::mem::replace(&mut peers, PeerConnections::new(neighbors.as_ref()));
                        exchange = ExchangeContext::new(config.max_early_bytes, peers.ids.len());

                        if let Err(reason) = peers
                            .reuse_connections(old_peers, config.max_message_size, &peer_event_tx)
                            .await
                        {
                            fail_request(&failure, request.reply, reason);
                            break 'network;
                        }

                        phase = NetworkPhase::Configuring(Some(ConfigureRequest {
                            deadline: request.deadline,
                            reply: request.reply,
                        }));

                        // Retained connections may already cover the entire new topology.
                        if let Err(reason) =
                            try_complete_configuration(&mut phase, &peers, &mut setup)
                        {
                            let _ = failure.set(reason);
                            break 'network;
                        }
                    }
                }
            }
        }
    }

    let reason = match failure.get() {
        Some(reason) => {
            warn!("[{node_id}] Network session failed: {reason}");
            reason.clone()
        }
        None => "Network stopped".into(),
    };

    if let Some(active) = exchange.pending.take() {
        let _ = active.reply.send(Err(reason.clone()));
    }

    match phase {
        NetworkPhase::Draining(request) => {
            let _ = request.reply.send(Err(reason.clone()));
        }
        NetworkPhase::Configuring(Some(request)) => {
            let _ = request.reply.send(Err(reason.clone()));
        }
        _ => {}
    }

    setup.notify_waiter(Err(reason));

    for (_, peer) in peers.live.drain() {
        peer.reader.abort();
        peer.writer.abort();
    }

    info!("[{node_id}] Stopped");
}

#[derive(Default)]
struct ExchangeSession {
    next_id: u64,
    closing: bool,
}

struct NetworkWorker {
    commands: CommandSender,
    stop_tx: Mutex<Option<oneshot::Sender<()>>>,
    thread: thread::JoinHandle<()>,
}

impl NetworkWorker {
    // A frontend failure and a later close share the same one-shot signal.
    fn stop(&self) {
        let stop_tx = self
            .stop_tx
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .take();

        if let Some(tx) = stop_tx {
            let _ = tx.send(());
        }
    }
}

#[pyclass]
pub struct CoreNetwork {
    node_id: String,
    port: u16,
    epoch: u64,
    neighbors: Option<HashSet<String>>,
    group_id: String,
    addresses: Option<HashMap<String, String>>,
    interface: Option<Ipv4Addr>,
    config: NetworkConfig,
    exchange_session: Mutex<ExchangeSession>,
    failure: SessionFailure,
    worker: Option<NetworkWorker>,
}

impl CoreNetwork {
    fn validate_neighbors(node_id: &str, ids: Vec<String>) -> PyResult<HashSet<String>> {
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
    }

    fn validate_addresses(
        neighbors: &HashSet<String>,
        addresses: &HashMap<String, String>,
    ) -> PyResult<()> {
        if addresses.len() != neighbors.len()
            || addresses.keys().any(|id| !neighbors.contains(id))
            || addresses.values().any(String::is_empty)
        {
            return Err(PyValueError::new_err(
                "addresses must contain exactly the configured neighbors with nonempty addresses",
            ));
        }

        Ok(())
    }

    fn resolve_interface(name: &str) -> PyResult<Ipv4Addr> {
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
    }

    fn worker_error(&self, fallback: &str) -> PyErr {
        PyRuntimeError::new_err(
            self.failure
                .get()
                .cloned()
                .unwrap_or_else(|| fallback.to_owned()),
        )
    }

    fn command_sender(&self) -> PyResult<&CommandSender> {
        if let Some(reason) = self.failure.get() {
            return Err(PyRuntimeError::new_err(reason.clone()));
        }

        self.worker
            .as_ref()
            .map(|worker| &worker.commands)
            .ok_or_else(|| PyRuntimeError::new_err("Node is not started"))
    }

    // Only the first frontend failure needs to wake the worker. If the worker
    // published the failure first, it is already stopping.
    fn abort_session(&self, reason: String) {
        if self.failure.set(reason).is_ok()
            && let Some(worker) = &self.worker
        {
            worker.stop();
        }
    }

    /// Check session health before encoding and keep the sender for submission.
    fn lock_exchange(&self) -> PyResult<(MutexGuard<'_, ExchangeSession>, &CommandSender)> {
        let session = self
            .exchange_session
            .try_lock()
            .map_err(|_| PyRuntimeError::new_err("Another exchange or drain is in progress"))?;

        let commands = self.command_sender()?;

        if session.closing {
            return Err(PyRuntimeError::new_err("Network is shutting down"));
        }

        if session.next_id == u64::MAX {
            return Err(PyRuntimeError::new_err("Exchange ID exhausted"));
        }

        Ok((session, commands))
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
                self.abort_session(format!("Exchange {exchange_id} failed after submission"));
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

    fn validate_message_size(&self, meta_len: usize, payload_len: usize) -> PyResult<()> {
        let size = message::HEADER_SIZE
            .checked_add(4)
            .and_then(|size| size.checked_add(meta_len))
            .and_then(|size| size.checked_add(payload_len))
            .ok_or_else(|| PyValueError::new_err("Message too large"))?;

        if size > self.config.max_message_size {
            return Err(PyValueError::new_err("Message too large"));
        }

        Ok(())
    }

    /// Encode an owned DATA snapshot or retain a borrowed payload.
    ///
    /// # Safety
    /// When copy is false, payload must be the contiguous storage exported
    /// by exporter and remain immutable at a stable address until all
    /// retained frame references have been released.
    unsafe fn encode_frame(
        exchange_id: u64,
        meta: &[u8],
        exporter: &Bound<'_, PyAny>,
        payload: &[u8],
        copy: bool,
    ) -> PyResult<DataFrame> {
        if copy {
            let frame = message::encode_state(exchange_id, meta, payload)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;

            Ok(DataFrame::Owned(frame))
        } else {
            let head = message::encode_state(exchange_id, meta, &[])
                .map_err(|err| PyValueError::new_err(err.to_string()))?;

            // SAFETY: Guaranteed by the caller's borrowing contract.
            let frame = unsafe { BorrowedFrame::new(head, exporter, payload)? };

            Ok(DataFrame::Borrowed(Arc::new(frame)))
        }
    }

    /// Shared blocking exchange path; frames own snapshots or retain their exporters.
    fn exchange_encoded(
        &self,
        py: Python<'_>,
        commands: &CommandSender,
        exchange_id: u64,
        data: ExchangeData,
        deadline: Option<Instant>,
    ) -> PyResult<Py<PyDict>> {
        // The worker may have stopped while the caller prepared the frame.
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

        let received = PyDict::new(py);
        for (peer_id, payload) in messages {
            let owner = Py::new(py, ReceivedBuffer { data: payload })?;
            let view = PyMemoryView::from(owner.bind(py).as_any())?;
            received.set_item(peer_id, view)?;
        }
        Ok(received.unbind())
    }

    // A single worker reply wakes the caller immediately. Short receive timeouts
    // let Python handle signals without sending more commands to the worker.
    fn wait_worker_reply(
        &self,
        py: Python<'_>,
        mut result_rx: mpsc::Receiver<Result<(), String>>,
        deadline: Option<Instant>,
        timeout_error: &'static str,
        stopped_error: &'static str,
    ) -> PyResult<()> {
        loop {
            py.check_signals()?;

            let wait = match deadline {
                Some(deadline) => deadline
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(100)),
                None => Duration::from_millis(100),
            };

            let rx = &mut result_rx;

            match py.detach(move || rx.recv_timeout(wait)) {
                Ok(Ok(())) => return Ok(()),

                Ok(Err(reason)) if reason == timeout_error => {
                    return Err(PyTimeoutError::new_err(reason));
                }

                Ok(Err(reason)) => {
                    return Err(PyRuntimeError::new_err(reason));
                }

                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(self.worker_error(stopped_error));
                }

                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                        return Err(PyTimeoutError::new_err(timeout_error));
                    }
                }
            }
        }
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
        addresses=None,
        interface=None,
        max_message_size=DEFAULT_MAX_MESSAGE_SIZE,
        max_early_bytes=DEFAULT_MAX_EARLY_BYTES,
        epoch=0,
    ))]
    pub fn new(
        node_id: String,
        port: u16,
        neighbors: Option<Vec<String>>,
        group_id: &str,
        addresses: Option<HashMap<String, String>>,
        interface: Option<String>,
        max_message_size: usize,
        max_early_bytes: usize,
        epoch: u64,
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
            .map(|ids| Self::validate_neighbors(&node_id, ids))
            .transpose()?;

        if let Some(addresses) = &addresses {
            let expected = neighbors
                .as_ref()
                .ok_or_else(|| PyValueError::new_err("addresses require configured neighbors"))?;
            Self::validate_addresses(expected, addresses)?;
        }

        let interface = interface
            .as_deref()
            .map(Self::resolve_interface)
            .transpose()?;

        let config = NetworkConfig {
            max_message_size,
            max_early_bytes,
        };
        config.validate()?;

        Ok(Self {
            node_id,
            port,
            epoch,
            neighbors,
            group_id: group_id.to_owned(),
            addresses,
            interface,
            config,
            exchange_session: Mutex::new(ExchangeSession::default()),
            failure: SessionFailure::default(),
            worker: None,
        })
    }

    pub fn start(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.worker.is_some() {
            return Err(PyRuntimeError::new_err("Node already started"));
        }

        // Only a new start clears a terminal failure.
        self.exchange_session = Mutex::new(ExchangeSession::default());
        self.failure = SessionFailure::default();

        let (stop_tx, stop_rx) = oneshot::channel();
        let (ready_tx, ready_rx) = oneshot::channel();
        let (command_tx, command_rx) = async_mpsc::unbounded_channel();

        let node_id = self.node_id.clone();
        let port = self.port;
        let neighbors = self.neighbors.clone();
        let group_id = self.group_id.clone();
        let epoch = self.epoch;
        let addresses = self.addresses.clone();
        let interface = self.interface;
        let config = self.config;
        let failure = Arc::clone(&self.failure);

        let worker = thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build();

            match rt {
                Ok(rt) => rt.block_on(run_network(
                    node_id, port, neighbors, group_id, epoch, addresses, interface, config,
                    failure, stop_rx, command_rx, ready_tx,
                )),

                Err(err) => {
                    let _ = ready_tx.send(Err(err.to_string()));
                }
            }
        });

        match py.detach(move || ready_rx.blocking_recv()) {
            Ok(Ok(())) => {
                self.worker = Some(NetworkWorker {
                    commands: command_tx,
                    stop_tx: Mutex::new(Some(stop_tx)),
                    thread: worker,
                });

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

    /// Wait for all configured neighbors without changing the topology.
    /// Raise RuntimeError if another wait is already pending on this network.
    /// A timeout or interrupt ends only this wait, leaving the session active.
    #[pyo3(signature = (timeout=None))]
    pub fn wait_connected(&self, py: Python<'_>, timeout: Option<f64>) -> PyResult<()> {
        if self.neighbors.is_none() {
            return Err(PyValueError::new_err(
                "wait_connected requires a configured neighbors list",
            ));
        }

        // A zero timeout requests one immediate status check. Give the worker
        // time to answer the command, but never register a pending wait.
        let check_only = timeout == Some(0.0);
        let deadline = match timeout {
            Some(seconds) => {
                if !seconds.is_finite() || seconds < 0.0 {
                    return Err(PyValueError::new_err("timeout must be finite and >= 0"));
                }
                let duration = if check_only {
                    COMMAND_TIMEOUT
                } else {
                    Duration::try_from_secs_f64(seconds)
                        .map_err(|_| PyValueError::new_err("timeout is too large"))?
                };
                Some(
                    Instant::now()
                        .checked_add(duration)
                        .ok_or_else(|| PyValueError::new_err("timeout is too large"))?,
                )
            }
            None => None,
        };

        let commands = self.command_sender()?;
        let (reply, result_rx) = mpsc::channel();
        let lifetime = Arc::new(());
        commands
            .send(Command::WaitConnected {
                waiter: ConnectionWaiter {
                    lifetime: Arc::downgrade(&lifetime),
                    reply,
                },
                check_only,
            })
            .map_err(|_| self.worker_error("Network worker has stopped"))?;

        let result = self.wait_worker_reply(
            py,
            result_rx,
            deadline,
            WAIT_CONNECTED_TIMEOUT_ERROR,
            "Network worker stopped while waiting for neighbors",
        );
        drop(lifetime);
        result
    }

    #[getter]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Replace a healthy old topology, retaining shared TCP connections.
    /// The caller coordinates all affected nodes at an exchange boundary.
    #[pyo3(signature = (neighbors, *, epoch, addresses=None, timeout=None))]
    pub fn reconfigure(
        &mut self,
        py: Python<'_>,
        neighbors: Vec<String>,
        epoch: u64,
        addresses: Option<HashMap<String, String>>,
        timeout: Option<f64>,
    ) -> PyResult<()> {
        if epoch <= self.epoch {
            return Err(PyValueError::new_err(
                "New epoch must be greater than the current epoch",
            ));
        }

        if self.neighbors.is_none() {
            return Err(PyValueError::new_err(
                "reconfigure requires configured neighbors",
            ));
        }

        let neighbors = Self::validate_neighbors(&self.node_id, neighbors)?;

        // Keep the listener and discovery mode fixed in this API.
        if addresses.is_some() != self.addresses.is_some() {
            return Err(PyValueError::new_err(
                "reconfigure must preserve discovery mode; static mode requires new addresses",
            ));
        }
        if let Some(new_addresses) = &addresses {
            Self::validate_addresses(&neighbors, new_addresses)?;

            // Retained peers must keep their existing addresses.
            if let Some(old_addresses) = &self.addresses {
                for (peer_id, address) in new_addresses {
                    if old_addresses.get(peer_id).is_some_and(|old| old != address) {
                        return Err(PyValueError::new_err(
                            "Cannot change addresses of retained neighbors",
                        ));
                    }
                }
            }
        }

        if self.config.max_message_size < message::SWITCH_SIZE
            && self
                .neighbors
                .as_ref()
                .is_some_and(|old| !old.is_disjoint(&neighbors))
        {
            return Err(PyValueError::new_err(
                "Retained connections require max_message_size >= 17 bytes",
            ));
        }

        let deadline = match timeout {
            Some(seconds) => {
                if !seconds.is_finite() || seconds <= 0.0 {
                    return Err(PyValueError::new_err("timeout must be finite and positive"));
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

        // PyO3's exclusive mutable borrow prevents overlap with exchange/drain.
        if self
            .exchange_session
            .get_mut()
            .map_err(|_| PyRuntimeError::new_err("Exchange mutex poisoned"))?
            .closing
        {
            return Err(PyRuntimeError::new_err("Network is shutting down"));
        }

        let commands = self.command_sender()?;
        let (reply, result_rx) = mpsc::channel();
        commands
            .send(Command::Reconfigure {
                topology: Box::new(TopologyUpdate {
                    epoch,
                    neighbors: neighbors.clone(),
                    addresses: addresses.clone(),
                }),
                deadline,
                reply,
            })
            .map_err(|_| self.worker_error("Network worker has stopped"))?;

        match self.wait_worker_reply(
            py,
            result_rx,
            deadline,
            "Reconfiguration timed out",
            "Network worker stopped during reconfiguration",
        ) {
            Ok(()) => {
                self.epoch = epoch;
                self.neighbors = Some(neighbors);
                self.addresses = addresses;
                self.exchange_session = Mutex::new(ExchangeSession::default());
                Ok(())
            }
            Err(err) => {
                self.abort_session(format!(
                    "Reconfiguration to epoch {epoch} failed after submission"
                ));
                Err(err)
            }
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
    ) -> PyResult<Py<PyDict>> {
        let duration = Self::exchange_duration(timeout)?;

        let meta = meta.as_bytes();

        let payload_bytes = payload.as_slice().map_err(|_| {
            PyValueError::new_err("payload must be a contiguous 1-D uint8 NumPy array")
        })?;

        self.validate_message_size(meta.len(), payload_bytes.len())?;

        let (mut session, commands) = self.lock_exchange()?;
        let exchange_id = session.next_id;

        // SAFETY: The exporter is the exact contiguous NumPy view.
        // copy=false callers must keep its storage immutable.
        let frame = unsafe {
            Self::encode_frame(exchange_id, meta, payload.as_any(), payload_bytes, copy)?
        };

        let deadline = Self::exchange_deadline(duration)?;

        let result = self.exchange_encoded(
            py,
            commands,
            exchange_id,
            ExchangeData::Broadcast(frame),
            deadline,
        );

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
    ) -> PyResult<Py<PyDict>> {
        let duration = Self::exchange_duration(timeout)?;

        if let Some(expected) = &self.neighbors
            && states.len() != expected.len()
        {
            return Err(PyValueError::new_err(
                "Neighborwise states must match configured neighbors",
            ));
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

            self.validate_message_size(meta.as_bytes().len(), payload_bytes.len())?;

            prepared.push((peer_id, meta_obj, payload_obj, payload));
        }

        let (mut session, commands) = self.lock_exchange()?;
        let exchange_id = session.next_id;

        let mut frames = HashMap::with_capacity(prepared.len());

        for (peer_id, meta_obj, payload_obj, payload) in prepared {
            let meta = meta_obj.cast::<PyBytes>()?;

            let payload_bytes = payload.as_slice().map_err(|_| {
                PyValueError::new_err("payload must be a contiguous 1-D uint8 NumPy array")
            })?;

            // SAFETY: The exporter is the exact contiguous NumPy view.
            // copy=false callers must keep its storage immutable.
            let frame = unsafe {
                Self::encode_frame(
                    exchange_id,
                    meta.as_bytes(),
                    &payload_obj,
                    payload_bytes,
                    copy,
                )?
            };

            frames.insert(peer_id, frame);
        }

        let deadline = Self::exchange_deadline(duration)?;

        let result = self.exchange_encoded(
            py,
            commands,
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
        let Some(worker) = &self.worker else {
            return Ok(());
        };

        if self.failure.get().is_some() {
            return Ok(());
        }

        session.closing = true;

        let (reply, result_rx) = mpsc::channel();

        worker
            .commands
            .send(Command::Drain { deadline, reply })
            .map_err(|_| self.worker_error("Network worker has stopped"))?;

        // The worker enforces the drain deadline.
        self.wait_worker_reply(
            py,
            result_rx,
            None,
            "Drain timed out",
            "Network worker stopped during drain",
        )
    }

    /// Unconditional resource cleanup. Does not initiate a FINISH handshake.
    pub fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(worker) = self.worker.take() {
            worker.stop();
            drop(worker.commands);

            py.detach(move || worker.thread.join())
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
            0,
        )
        .unwrap()
    }

    fn mock_worker(commands: CommandSender) -> (NetworkWorker, oneshot::Receiver<()>) {
        let (stop_tx, stop_rx) = oneshot::channel();
        let worker = NetworkWorker {
            commands,
            stop_tx: Mutex::new(Some(stop_tx)),
            thread: thread::spawn(|| {}),
        };
        (worker, stop_rx)
    }

    #[test]
    fn exchange_id_is_committed_only_after_success() {
        let mut network = core();
        assert!(network.lock_exchange().is_err());

        let (tx, rx) = async_mpsc::unbounded_channel();
        let (worker, mut stop_rx) = mock_worker(tx);
        network.worker = Some(worker);

        {
            let (session, _) = network.lock_exchange().unwrap();
            assert_eq!(session.next_id, 0);
            // Local preparation failure does not consume an exchange ID.
        }

        {
            let (mut session, _) = network.lock_exchange().unwrap();

            assert_eq!(session.next_id, 0);

            network.finish_exchange(&mut session, 0, Ok(())).unwrap();

            assert_eq!(session.next_id, 1);
        }

        {
            let (mut session, _) = network.lock_exchange().unwrap();

            let result: PyResult<()> = Err(PyRuntimeError::new_err("test failure"));

            assert!(network.finish_exchange(&mut session, 1, result).is_err());

            assert_eq!(session.next_id, 1);
            assert_eq!(
                network.failure.get().map(String::as_str),
                Some("Exchange 1 failed after submission")
            );
        }

        assert!(stop_rx.try_recv().is_ok());
        assert!(rx.is_empty());
        assert!(network.lock_exchange().is_err());

        // Closing after a frontend failure must tolerate an already sent stop.
        network.worker.as_ref().unwrap().stop();
    }

    #[test]
    fn worker_failure_and_closing_reject_new_exchanges() {
        let mut network = core();

        let (tx, _rx) = async_mpsc::unbounded_channel();
        let (worker, _stop_rx) = mock_worker(tx);
        network.worker = Some(worker);

        network.exchange_session.lock().unwrap().closing = true;
        assert!(network.lock_exchange().is_err());

        network.exchange_session.lock().unwrap().closing = false;
        assert!(network.lock_exchange().is_ok());

        let (reply, rx) = mpsc::channel::<Result<(), String>>();
        fail_request(&network.failure, reply, "Peer B disconnected".into());
        assert_eq!(rx.recv().unwrap().unwrap_err(), "Peer B disconnected");
        network.abort_session("Later frontend failure".into());

        assert!(network.lock_exchange().is_err());
        assert!(network.command_sender().is_err());

        assert_eq!(
            network.failure.get().map(String::as_str),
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
        commands: CommandSender,
        stop_tx: Option<oneshot::Sender<()>>,
        worker: JoinHandle<()>,
        failure: SessionFailure,
    }

    impl RunningNode {
        async fn start(node_id: &str, port: u16, endpoints: HashMap<String, String>) -> Self {
            let (commands, command_rx) = async_mpsc::unbounded_channel();
            let (stop_tx, stop_rx) = oneshot::channel();
            let (ready, ready_rx) = oneshot::channel();
            let failure = SessionFailure::default();
            let expected = endpoints.keys().cloned().collect();
            let worker = tokio::spawn(run_network(
                node_id.into(),
                port,
                Some(expected),
                "test".into(),
                0,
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
                stop_tx: Some(stop_tx),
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

        fn exchange(
            &self,
            exchange_id: u64,
            data: ExchangeData,
        ) -> mpsc::Receiver<Result<HashMap<String, Bytes>, String>> {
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

        fn broadcast(
            &self,
            exchange_id: u64,
            payload: &[u8],
        ) -> mpsc::Receiver<Result<HashMap<String, Bytes>, String>> {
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
            self.failure.get().expect("missing failure reason").clone()
        }

        fn abort(&mut self, reason: &str) {
            self.failure.set(reason.into()).unwrap();
            self.stop_tx.take().unwrap().send(()).unwrap();
        }

        async fn stop(self) {
            if let Some(tx) = self.stop_tx {
                let _ = tx.send(());
            }
            timeout(TEST_TIMEOUT, self.worker).await.unwrap().unwrap();
            assert!(self.failure.get().is_none());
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
            let (remote_id, stream) = timeout(TEST_TIMEOUT, handshake(stream, id, 0))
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
    async fn abort_during_exchange_fails_session() {
        let (mut node, mut streams) = raw_peers(&["B"]).await;
        let mut b = streams.pop().unwrap();
        let rx = node.broadcast(0, b"local");
        assert!(matches!(
            recv_remote(&mut b).await,
            message::Message::Data { exchange_id: 0, .. }
        ));
        let reason = "Exchange 0 aborted";
        node.abort(reason);
        assert_eq!(reply_value(rx).await.unwrap_err(), reason);
        assert_eq!(node.wait_failure().await, reason);
    }

    #[tokio::test]
    async fn late_abort_after_completed_exchange_still_fails_session() {
        let (mut node, mut streams) = raw_peers(&["B"]).await;
        let mut b = streams.pop().unwrap();
        let rx = node.broadcast(0, b"local");
        assert!(matches!(
            recv_remote(&mut b).await,
            message::Message::Data { exchange_id: 0, .. }
        ));
        send_remote(&mut b, message::encode_state(0, b"", b"remote").unwrap()).await;
        assert!(reply_value(rx).await.is_ok());
        let reason = "Exchange 0 aborted";
        node.abort(reason);
        assert_eq!(node.wait_failure().await, reason);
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
        for index in [0, 1] {
            let (sender, receiver) = async_mpsc::channel(SEND_QUEUE_SIZE);
            receivers.push(receiver);
            peers.live.insert(
                index,
                PeerConnection {
                    sender,
                    reader: tokio::spawn(future::pending()),
                    writer: tokio::spawn(future::pending()),
                    next_recv_id: 0,
                    received_boundary: None,
                    boundary_sent: false,
                },
            );
        }
        let mut exchange = ExchangeContext::new(DEFAULT_MAX_EARLY_BYTES, peers.ids.len());
        let (reply, rx) = mpsc::channel();
        exchange.pending = Some(PendingExchange {
            batch: Batch::new(0, peers.layout.clone(), Vec::new()),
            reply,
        });

        handle_peer_event(
            PeerEvent::Data {
                peer: 0,
                exchange_id: 0,
                data: Bytes::from_static(b"B"),
            },
            &mut peers,
            &mut exchange,
            0,
            None,
        )
        .unwrap();
        handle_peer_event(
            PeerEvent::Boundary {
                peer: 0,
                boundary: EpochBoundary {
                    next_id: 1,
                    next_epoch: None,
                },
            },
            &mut peers,
            &mut exchange,
            0,
            None,
        )
        .unwrap();
        assert!(exchange.pending.is_some());
        assert_eq!(exchange.next_id, 0);
        handle_peer_event(
            PeerEvent::Data {
                peer: 1,
                exchange_id: 0,
                data: Bytes::from_static(b"C"),
            },
            &mut peers,
            &mut exchange,
            0,
            None,
        )
        .unwrap();
        assert!(exchange.pending.is_none());
        assert_eq!(exchange.next_id, 1);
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
