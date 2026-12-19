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
    /// Pass a fresh vector or the empty slots returned by Batch::take.
    pub fn new(
        exchange_id: u64,
        layout: Arc<PeerLayout>,
        mut recycled: Vec<Option<Bytes>>,
    ) -> Self {
        let remaining = layout.len();
        recycled.resize_with(remaining, || None);
        debug_assert!(recycled.iter().all(Option::is_none));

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
    /// Taking each payload leaves its slot empty for the next exchange.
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
    // A cached message may have an empty payload.
    has_messages: bool,
    bytes: usize,
    max_bytes: usize,
}

impl EarlyMessages {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            has_messages: false,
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
        self.has_messages = true;

        Ok(())
    }

    /// Transfer early DATA after reserving all outbound permits.
    /// On error, the transfer may be partial. Discard both the cache and the batch.
    pub fn fill_batch(&mut self, batch: &mut Batch) -> Result<(), &'static str> {
        if !self.has_messages {
            return Ok(());
        }

        for (peer, slot) in self.entries.iter_mut().enumerate() {
            let Some(entry) = slot.take() else {
                continue;
            };

            if entry.exchange_id != batch.exchange_id() {
                return Err("Unexpected early exchange ID");
            }

            batch.insert(peer, entry.payload)?;
        }

        self.has_messages = false;
        self.bytes = 0;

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
        assert_eq!(slots.len(), 2);
        assert!(slots.iter().all(Option::is_none));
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
        assert!(e.has_messages);
        assert_eq!(e.bytes, 5);

        let mut b = Batch::new(0, layout(), Vec::new());

        e.fill_batch(&mut b).unwrap();

        assert!(b.is_complete());
        assert_eq!(e.bytes, 0);
        assert!(!e.has_messages);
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

        assert!(early.has_messages);
        assert_eq!(early.bytes, peers);
        assert!(early.entries.iter().all(Option::is_some));

        let layout = Arc::new(PeerLayout::new(
            (0..peers).map(|peer| (peer, peer.to_string())).collect(),
        ));
        let mut batch = Batch::new(0, layout, Vec::new());
        early.fill_batch(&mut batch).unwrap();

        assert!(batch.is_complete());
        assert!(!early.has_messages);
        assert_eq!(early.bytes, 0);
        assert!(early.entries.iter().all(Option::is_none));
    }

    #[test]
    fn empty_payload_fills_one_slot() {
        let mut e = EarlyMessages::new(0);
        e.insert(1, 2, Bytes::new()).unwrap();
        let mut b = Batch::new(1, layout(), Vec::new());

        e.fill_batch(&mut b).unwrap();

        assert!(b.has_received(2));
        assert!(!b.is_complete());
        assert_eq!(e.bytes, 0);
        assert!(!e.has_messages);
        assert!(e.entries.iter().all(Option::is_none));
    }

    #[test]
    fn early_message_exchange_id_must_match_batch() {
        let mut e = EarlyMessages::new(1024);
        e.insert(0, 2, Bytes::from_static(b"first")).unwrap();
        e.insert(1, 7, Bytes::from_static(b"wrong ID")).unwrap();
        let mut b = Batch::new(0, layout(), Vec::new());

        assert_eq!(e.fill_batch(&mut b), Err("Unexpected early exchange ID"));
    }

    #[test]
    fn early_message_from_unexpected_peer_is_rejected() {
        let mut e = EarlyMessages::new(1024);
        e.insert(0, 1, Bytes::from_static(b"unknown")).unwrap();
        let mut b = Batch::new(0, layout(), Vec::new());

        assert_eq!(e.fill_batch(&mut b), Err("Unexpected peer"));
    }

    #[test]
    fn early_message_must_not_duplicate_received_data() {
        let mut e = EarlyMessages::new(1024);
        e.insert(0, 2, Bytes::from_static(b"early")).unwrap();
        let mut b = Batch::new(0, layout(), Vec::new());
        b.insert(2, Bytes::from_static(b"received")).unwrap();

        assert_eq!(e.fill_batch(&mut b), Err("Duplicate exchange message"));
    }
}
