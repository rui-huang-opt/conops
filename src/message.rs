use bytes::{Buf, BufMut, Bytes, BytesMut};
use std::io;

// Outer: u32 big-endian length.
// DATA: type (u8) | exchange ID (u64 BE) | metadata length (u32 BE) | metadata | payload.
// FINISH: type (u8) | next exchange ID (u64 BE).
// SWITCH: type (u8) | next exchange ID (u64 BE) | new epoch (u64 BE).
const TYPE_DATA: u8 = 0;
const TYPE_FINISH: u8 = 2;
const TYPE_SWITCH: u8 = 3;

pub const HEADER_SIZE: usize = 1 + std::mem::size_of::<u64>();
pub const SWITCH_SIZE: usize = HEADER_SIZE + std::mem::size_of::<u64>();

#[derive(Debug, PartialEq, Eq)]
pub enum Message {
    Data { exchange_id: u64, payload: Bytes },
    Finish { next_id: u64 },
    Switch { next_id: u64, epoch: u64 },
}

/// One allocation for broadcast; Bytes clones share the allocation.
pub fn encode_state(exchange_id: u64, meta: &[u8], payload: &[u8]) -> io::Result<Bytes> {
    let meta_len = u32::try_from(meta.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "Metadata exceeds u32"))?;

    let capacity = HEADER_SIZE
        .checked_add(4)
        .and_then(|size| size.checked_add(meta.len()))
        .and_then(|size| size.checked_add(payload.len()))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Message too large"))?;

    let mut buffer = BytesMut::with_capacity(capacity);

    buffer.put_u8(TYPE_DATA);
    buffer.put_u64(exchange_id);
    buffer.put_u32(meta_len);
    buffer.extend_from_slice(meta);
    buffer.extend_from_slice(payload);

    Ok(buffer.freeze())
}

/// Advertise the number of completed exchanges before normal shutdown.
pub fn encode_finish(next_id: u64) -> Bytes {
    let mut buffer = BytesMut::with_capacity(HEADER_SIZE);

    buffer.put_u8(TYPE_FINISH);
    buffer.put_u64(next_id);

    buffer.freeze()
}

/// End an epoch while keeping the TCP connection open.
pub fn encode_switch(next_id: u64, epoch: u64) -> Bytes {
    let mut buffer = BytesMut::with_capacity(SWITCH_SIZE);

    buffer.put_u8(TYPE_SWITCH);
    buffer.put_u64(next_id);
    buffer.put_u64(epoch);

    buffer.freeze()
}

/// Decode a message without copying its DATA payload.
pub fn decode(mut buffer: Bytes) -> io::Result<Message> {
    if buffer.len() < HEADER_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Message too short",
        ));
    }

    let kind = buffer.get_u8();
    let exchange_id = buffer.get_u64();

    match kind {
        TYPE_DATA => {
            if buffer.len() < 4 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Missing DATA metadata length",
                ));
            }

            let meta_len = u32::from_be_bytes(buffer[..4].try_into().expect("four bytes")) as usize;

            if meta_len > buffer.len() - 4 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Truncated DATA metadata",
                ));
            }

            Ok(Message::Data {
                exchange_id,
                payload: buffer,
            })
        }

        TYPE_FINISH if buffer.is_empty() => Ok(Message::Finish {
            next_id: exchange_id,
        }),

        TYPE_FINISH => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "FINISH must have no payload",
        )),

        TYPE_SWITCH if buffer.len() == std::mem::size_of::<u64>() => Ok(Message::Switch {
            next_id: exchange_id,
            epoch: buffer.get_u64(),
        }),

        TYPE_SWITCH => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "SWITCH must carry exactly one epoch",
        )),

        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Unknown message type",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_roundtrip_and_wire_format() {
        let exchange_id = 42u64;
        let meta = b"meta";
        let payload = b"\x00\x01\xff";

        let encoded = encode_state(exchange_id, meta, payload).unwrap();

        let mut expected = vec![TYPE_DATA];
        expected.extend_from_slice(&exchange_id.to_be_bytes());
        expected.extend_from_slice(&(meta.len() as u32).to_be_bytes());
        expected.extend_from_slice(meta);
        expected.extend_from_slice(payload);

        assert_eq!(encoded.as_ref(), expected.as_slice());

        let mut state = Vec::new();
        state.extend_from_slice(&(meta.len() as u32).to_be_bytes());
        state.extend_from_slice(meta);
        state.extend_from_slice(payload);

        assert_eq!(
            decode(encoded).unwrap(),
            Message::Data {
                exchange_id,
                payload: Bytes::from(state),
            }
        );
    }

    #[test]
    fn finish_roundtrip() {
        for next_id in [0, 1, 100, u64::MAX] {
            let encoded = encode_finish(next_id);

            assert_eq!(encoded.len(), HEADER_SIZE);
            assert_eq!(decode(encoded).unwrap(), Message::Finish { next_id });
        }
    }

    #[test]
    fn empty_payload_is_legal() {
        let encoded = encode_state(0, b"", b"").unwrap();

        assert_eq!(encoded.len(), HEADER_SIZE + 4);
        assert_eq!(
            decode(encoded).unwrap(),
            Message::Data {
                exchange_id: 0,
                payload: Bytes::from_static(&[0, 0, 0, 0]),
            }
        );
    }

    #[test]
    fn data_payload_is_not_copied() {
        let encoded = encode_state(0, b"", &vec![0; 1024]).unwrap();

        let original_payload = encoded[HEADER_SIZE..].as_ptr();

        match decode(encoded).unwrap() {
            Message::Data { payload, .. } => {
                assert_eq!(payload.as_ptr(), original_payload);
            }
            _ => panic!("expected DATA"),
        }
    }

    #[test]
    fn invalid_frames() {
        assert!(decode(Bytes::from_static(b"x")).is_err());

        let mut extra = encode_finish(0).to_vec();
        extra.push(0);
        assert!(decode(Bytes::from(extra)).is_err());

        let mut unknown = encode_finish(0).to_vec();
        unknown[0] = 255;
        assert!(decode(Bytes::from(unknown)).is_err());

        let mut old_ack = encode_finish(0).to_vec();
        old_ack[0] = 1;
        assert!(decode(Bytes::from(old_ack)).is_err());

        let encoded = encode_state(0, b"meta", b"").unwrap();

        assert!(decode(encoded.slice(..HEADER_SIZE)).is_err());
        assert!(decode(encoded.slice(..encoded.len() - 1)).is_err());
    }
}
