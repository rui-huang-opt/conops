use std::collections::HashMap;
use std::sync::Arc;

use bytes::Bytes;

/// Stable peer index within a Network session.
/// Indices are local to a Network and are never sent on the wire.
pub type PeerIndex = usize;

/// Immutable topology snapshot. Fixed-topology networks create this only once;
/// manual-mode networks rebuild it only when their connected peer set changes.
#[derive(Debug)]
pub struct PeerLayout {
    peers: Vec<(PeerIndex, String)>,
    slots: Vec<Option<usize>>,
}

impl PeerLayout {
    pub fn new(mut peers: Vec<(PeerIndex, String)>) -> Self {
        peers.sort_unstable_by_key(|(index, _)| *index);
        let capacity = peers.last().map_or(0, |(index, _)| index + 1);
        let mut slots = vec![None; capacity];
        for (slot, (index, _)) in peers.iter().enumerate() {
            assert!(
                slots[*index].replace(slot).is_none(),
                "Duplicate peer index"
            );
        }
        Self { peers, slots }
    }

    pub fn len(&self) -> usize {
        self.peers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.peers.is_empty()
    }

    pub fn slot(&self, index: PeerIndex) -> Option<usize> {
        self.slots.get(index).copied().flatten()
    }

    pub fn peers(&self) -> &[(PeerIndex, String)] {
        &self.peers
    }
}

type CompletedExchange = (HashMap<String, Bytes>, Vec<Option<Bytes>>);

/// One payload per neighbor, without rebuilding a String HashSet/HashMap for
/// every exchange. Payloads are moved, not copied; slot storage can be recycled.
#[derive(Debug)]
pub struct Batch {
    exchange_id: u64,
    layout: Arc<PeerLayout>,
    received: Vec<Option<Bytes>>,
    remaining: usize,
}

impl Batch {
    pub fn new(
        exchange_id: u64,
        layout: Arc<PeerLayout>,
        mut recycled: Vec<Option<Bytes>>,
    ) -> Self {
        recycled.clear();
        recycled.resize_with(layout.len(), || None);

        let remaining = layout.len();

        Self {
            exchange_id,
            layout,
            received: recycled,
            remaining,
        }
    }

    pub fn exchange_id(&self) -> u64 {
        self.exchange_id
    }

    pub fn expects(&self, peer: PeerIndex) -> bool {
        self.layout.slot(peer).is_some()
    }

    pub fn has_received(&self, peer: PeerIndex) -> bool {
        self.layout
            .slot(peer)
            .is_some_and(|slot| self.received[slot].is_some())
    }

    pub fn insert(&mut self, peer: PeerIndex, payload: Bytes) -> Result<(), &'static str> {
        let slot = self.layout.slot(peer).ok_or("Unexpected peer")?;

        if self.received[slot].is_some() {
            return Err("Duplicate exchange message");
        }

        self.received[slot] = Some(payload);
        self.remaining -= 1;

        Ok(())
    }

    pub fn is_complete(&self) -> bool {
        self.remaining == 0
    }

    /// String keys are materialized only at the Python-facing result boundary.
    /// The returned slot vector has retained capacity and contains no payloads.
    pub fn take(mut self) -> Result<CompletedExchange, Self> {
        if !self.is_complete() {
            return Err(self);
        }
        let mut result = HashMap::with_capacity(self.layout.len());
        for (slot, (_, name)) in self.layout.peers().iter().enumerate() {
            result.insert(
                name.clone(),
                self.received[slot].take().expect("complete batch"),
            );
        }
        self.received.clear();
        Ok((result, self.received))
    }
}

#[derive(Debug)]
struct EarlyEntry {
    exchange_id: u64,
    payload: Bytes,
}

/// At most one early DATA frame per peer, indexed by stable peer index.
/// The byte budget applies across all occupied slots.
#[derive(Debug)]
pub struct EarlyMessages {
    entries: Vec<Option<EarlyEntry>>,
    bytes: usize,
    max_bytes: usize,
}

impl EarlyMessages {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            bytes: 0,
            max_bytes,
        }
    }

    /// Called on registration, never with an index supplied by a remote peer.
    pub fn reserve_peers(&mut self, count: usize) {
        if self.entries.len() < count {
            self.entries.resize_with(count, || None);
        }
    }

    pub fn insert(
        &mut self,
        exchange_id: u64,
        peer: PeerIndex,
        payload: Bytes,
    ) -> Result<(), &'static str> {
        if let Some(Some(_)) = self.entries.get(peer) {
            return Err("Peer already has an early exchange message");
        }

        if payload.len() > self.max_bytes.saturating_sub(self.bytes) {
            return Err("Early message buffer full");
        }

        self.reserve_peers(peer + 1);

        self.bytes += payload.len();

        self.entries[peer] = Some(EarlyEntry {
            exchange_id,
            payload,
        });

        Ok(())
    }

    /// Non-destructive validation before moving early DATA.
    pub fn check_batch(&self, batch: &Batch) -> Result<(), &'static str> {
        for (peer, entry) in self.entries.iter().enumerate() {
            if let Some(entry) = entry {
                if entry.exchange_id != batch.exchange_id() {
                    return Err("Unexpected early exchange ID");
                }

                if !batch.expects(peer) {
                    return Err("Unexpected peer in early message cache");
                }

                if batch.has_received(peer) {
                    return Err("Duplicate exchange message");
                }
            }
        }

        Ok(())
    }

    /// Transactional with respect to validation errors.
    /// Call only after every outbound permit has been reserved.
    pub fn fill_batch(&mut self, batch: &mut Batch) -> Result<(), &'static str> {
        self.check_batch(batch)?;

        for (peer, slot) in self.entries.iter_mut().enumerate() {
            if let Some(entry) = slot.take() {
                self.bytes -= entry.payload.len();

                batch
                    .insert(peer, entry.payload)
                    .expect("validated early message");
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> Arc<PeerLayout> {
        Arc::new(PeerLayout::new(vec![(2, "B".into()), (7, "C".into())]))
    }

    #[test]
    fn indexed_batch_duplicate_and_unexpected_peer() {
        let mut b = Batch::new(0, layout(), Vec::new());

        assert!(!b.has_received(2));
        assert_eq!(b.insert(2, Bytes::from_static(b"first")), Ok(()));
        assert!(b.has_received(2));

        assert!(b.insert(2, Bytes::from_static(b"duplicate")).is_err());
        assert!(b.insert(1, Bytes::from_static(b"bad")).is_err());
        assert!(!b.has_received(1));
        assert!(!b.is_complete());

        assert_eq!(b.insert(7, Bytes::from_static(b"second")), Ok(()));
        assert!(b.is_complete());

        let (r, slots) = b.take().unwrap();

        assert_eq!(&r["B"][..], b"first");
        assert_eq!(&r["C"][..], b"second");
        assert!(slots.is_empty());
        assert!(slots.capacity() >= 2);
    }

    #[test]
    fn storage_is_reused_without_retaining_old_payloads() {
        let mut b = Batch::new(0, layout(), Vec::new());

        b.insert(2, Bytes::from_static(b"a")).unwrap();
        b.insert(7, Bytes::from_static(b"b")).unwrap();

        let ptr = b.received.as_ptr();
        let (_, recycled) = b.take().unwrap();

        let b = Batch::new(1, layout(), recycled);

        assert_eq!(b.exchange_id(), 1);
        assert_eq!(b.received.as_ptr(), ptr);
        assert!(b.received.iter().all(Option::is_none));
        assert!(!b.is_complete());
    }

    #[test]
    fn empty_batch_completes() {
        let b = Batch::new(0, Arc::new(PeerLayout::new(Vec::new())), Vec::new());

        assert!(b.is_complete());
        assert!(b.take().unwrap().0.is_empty());
    }

    #[test]
    fn early_message_byte_limit_and_duplicates() {
        let mut e = EarlyMessages::new(5);

        assert_eq!(e.insert(0, 2, Bytes::from_static(b"123")), Ok(()));

        // Duplicate message from the same peer.
        assert!(e.insert(0, 2, Bytes::from_static(b"duplicate")).is_err());

        // Only one early message per peer is allowed.
        assert!(e.insert(1, 2, Bytes::new()).is_err());

        // Byte budget exceeded.
        assert!(e.insert(0, 7, Bytes::from_static(b"456")).is_err());

        // An exact fit must succeed after the rejected insertions.
        assert_eq!(e.insert(0, 7, Bytes::from_static(b"45")), Ok(()));
        assert_eq!(e.bytes, 5);

        let mut b = Batch::new(0, layout(), Vec::new());

        e.fill_batch(&mut b).unwrap();

        assert!(b.is_complete());
        assert_eq!(e.bytes, 0);
        assert!(e.entries.iter().all(Option::is_none));

        let (r, _) = b.take().unwrap();

        assert_eq!(&r["B"][..], b"123");
        assert_eq!(&r["C"][..], b"45");
    }

    #[test]
    fn early_messages_accept_more_than_128_distinct_peers() {
        let peers = 129;
        let mut early = EarlyMessages::new(1024);
        early.reserve_peers(peers);

        for peer in 0..peers {
            early.insert(0, peer, Bytes::from_static(b"x")).unwrap();
        }

        assert_eq!(early.bytes, peers);
        assert!(early.entries.iter().all(Option::is_some));

        let layout = Arc::new(PeerLayout::new(
            (0..peers).map(|peer| (peer, peer.to_string())).collect(),
        ));
        let mut batch = Batch::new(0, layout, Vec::new());
        early.fill_batch(&mut batch).unwrap();

        assert!(batch.is_complete());
        assert_eq!(early.bytes, 0);
        assert!(early.entries.iter().all(Option::is_none));
    }

    #[test]
    fn early_message_exchange_id_must_match_batch() {
        let mut e = EarlyMessages::new(1024);

        e.insert(1, 2, Bytes::from_static(b"a")).unwrap();

        let mut b = Batch::new(0, layout(), Vec::new());

        assert!(e.check_batch(&b).is_err());
        assert!(e.fill_batch(&mut b).is_err());

        assert_eq!(e.bytes, 1);
        assert!(e.entries[2].is_some());
        assert!(!b.has_received(2));

        let mut b = Batch::new(1, layout(), Vec::new());

        e.fill_batch(&mut b).unwrap();

        assert!(b.has_received(2));
        assert!(!b.is_complete());
        assert_eq!(e.bytes, 0);
        assert!(e.entries.iter().all(Option::is_none));
    }

    #[test]
    fn early_message_must_not_duplicate_received_data() {
        let mut e = EarlyMessages::new(1024);

        e.insert(0, 2, Bytes::from_static(b"early")).unwrap();

        let mut b = Batch::new(0, layout(), Vec::new());

        b.insert(2, Bytes::from_static(b"received")).unwrap();

        assert!(e.check_batch(&b).is_err());
        assert!(e.fill_batch(&mut b).is_err());

        assert_eq!(e.bytes, 5);
        assert!(e.entries[2].is_some());

        b.insert(7, Bytes::from_static(b"other")).unwrap();

        let (r, _) = b.take().unwrap();

        assert_eq!(&r["B"][..], b"received");
    }
}
