//! Protocol-independent envelopes. Raw routing does not need to decode these.

use std::collections::HashSet;
use std::fmt;
use std::io::Cursor;

use ciborium::Value;
use serde::de::{
    self, DeserializeOwned, DeserializeSeed, EnumAccess, MapAccess, SeqAccess, VariantAccess,
    Visitor,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::codec::{MAX_FRAME_SIZE, RawFrame};

//--------------------------------------------------------------------------------------------------
// Constants
//--------------------------------------------------------------------------------------------------

const MAX_CBOR_DEPTH: usize = 128;
const STACK_KEY_LIMIT: usize = 16;

//--------------------------------------------------------------------------------------------------
// Types
//--------------------------------------------------------------------------------------------------

/// A decoded envelope without a closed application-message enum.
///
/// Keep the original frame when forwarding: re-encoding this view would discard
/// unknown envelope fields. Debug output deliberately omits the payload.
#[derive(Clone, Serialize, Deserialize)]
pub struct Envelope {
    /// Protocol generation.
    pub v: u8,
    /// Application-defined wire name, including unknown future names.
    pub t: String,
    /// Independently CBOR-encoded payload bytes.
    #[serde(with = "serde_bytes")]
    pub p: Vec<u8>,
}

/// Errors from checked envelope/payload decoding, with no untrusted values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum WireError {
    /// The input is not exactly one complete CBOR value.
    #[error("invalid or trailing CBOR data")]
    InvalidCbor,
    /// Input exceeds the outer frame's byte limit.
    #[error("CBOR data exceeds the frame limit")]
    TooLarge,
    /// A checked record does not match its field contract.
    #[error("invalid protocol record")]
    InvalidRecord,
    /// Duplicate keys make a checked record ambiguous.
    #[error("duplicate protocol record key")]
    DuplicateKey,
    /// A native payload could not be serialized.
    #[error("could not encode protocol record")]
    Encode,
}

struct CanonicalEnvelopeParts<'a> {
    v: u8,
    t: &'a str,
    p: &'a [u8],
}

//--------------------------------------------------------------------------------------------------
// Methods
//--------------------------------------------------------------------------------------------------

impl Envelope {
    /// Encode a native payload while retaining an explicit wire name.
    pub fn new(v: u8, t: impl Into<String>, payload: &impl Serialize) -> Result<Self, WireError> {
        Ok(Self {
            v,
            t: t.into(),
            p: encode(payload)?,
        })
    }

    /// Encode just the envelope, preserving its already-encoded payload.
    pub fn encode(&self) -> Result<Vec<u8>, WireError> {
        encode_envelope_bytes(self.v, &self.t, &self.p)
    }

    /// Decode an envelope without restricting application message names.
    pub fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        decode_envelope_slice(bytes)
    }

    /// Decode the payload as a checked record. Never required for raw routing.
    pub fn payload<T: DeserializeOwned>(&self) -> Result<T, WireError> {
        decode_record(&self.p)
    }

    /// Attach caller-selected frame routing metadata.
    pub fn frame(&self, id: u32, flags: u8) -> Result<RawFrame, WireError> {
        Ok(RawFrame {
            id,
            flags,
            body: self.encode()?,
        })
    }
}

//--------------------------------------------------------------------------------------------------
// Trait Implementations
//--------------------------------------------------------------------------------------------------

impl std::fmt::Debug for Envelope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Envelope")
            .field("generation", &self.v)
            .field("payload_bytes", &self.p.len())
            .finish_non_exhaustive()
    }
}

//--------------------------------------------------------------------------------------------------
// Functions
//--------------------------------------------------------------------------------------------------

/// Serialize a record without including serializer diagnostics in errors.
pub fn encode(value: &impl Serialize) -> Result<Vec<u8>, WireError> {
    let mut bytes = Vec::with_capacity(256);
    ciborium::ser::into_writer(value, &mut bytes).map_err(|_| WireError::Encode)?;
    if bytes.len() > MAX_FRAME_SIZE as usize {
        return Err(WireError::TooLarge);
    }
    Ok(bytes)
}

/// Decode exactly one record, rejecting duplicate keys and trailing data.
///
/// Unknown fields are ignored by the target type. Their values are not
/// interpreted as application records; this permits future extension values.
pub fn decode_record<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, WireError> {
    if bytes.len() > MAX_FRAME_SIZE as usize {
        return Err(WireError::TooLarge);
    }
    validate_cbor_record_bytes(bytes)?;
    deserialize_cbor_slice_wire(bytes)
}

/// Decode one CBOR value with the same outer byte bound as framing.
pub fn decode_value(bytes: &[u8]) -> Result<Value, WireError> {
    if bytes.len() > MAX_FRAME_SIZE as usize {
        return Err(WireError::TooLarge);
    }
    let mut reader = Cursor::new(bytes);
    let value = ciborium::de::from_reader(&mut reader).map_err(|_| WireError::InvalidCbor)?;
    if reader.position() != bytes.len() as u64 {
        return Err(WireError::InvalidCbor);
    }
    Ok(value)
}

/// Validate keys of a single record without interpreting unknown field values.
pub fn validate_record(value: &Value) -> Result<(), WireError> {
    let Value::Map(fields) = value else {
        return Err(WireError::InvalidRecord);
    };
    if fields.len() <= STACK_KEY_LIMIT {
        let mut seen = [""; STACK_KEY_LIMIT];
        for (index, (key, _)) in fields.iter().enumerate() {
            let Value::Text(name) = key else {
                return Err(WireError::InvalidRecord);
            };
            let name = name.as_str();
            if seen[..index].contains(&name) {
                return Err(WireError::DuplicateKey);
            }
            seen[index] = name;
        }
        return Ok(());
    }

    let mut names = HashSet::with_capacity(fields.len());
    for (key, _) in fields {
        let Value::Text(name) = key else {
            return Err(WireError::InvalidRecord);
        };
        if !names.insert(name.as_str()) {
            return Err(WireError::DuplicateKey);
        }
    }
    Ok(())
}

//--------------------------------------------------------------------------------------------------
// Internal CBOR Wire Primitives
//--------------------------------------------------------------------------------------------------

/// Returns the encoded byte length of a CBOR type+argument header for `value`.
#[inline]
pub(crate) const fn cbor_arg_len(value: u64) -> usize {
    if value <= 23 {
        1
    } else if value <= 0xff {
        2
    } else if value <= 0xffff {
        3
    } else if value <= 0xffff_ffff {
        5
    } else {
        9
    }
}

/// Appends a CBOR major-type header and shortest big-endian argument to `buf`.
#[inline]
pub(crate) fn push_cbor_arg(buf: &mut Vec<u8>, major: u8, value: u64) {
    let prefix = major << 5;
    if value <= 23 {
        buf.push(prefix | value as u8);
    } else if value <= 0xff {
        buf.extend_from_slice(&[prefix | 24, value as u8]);
    } else if value <= 0xffff {
        buf.push(prefix | 25);
        buf.extend_from_slice(&(value as u16).to_be_bytes());
    } else if value <= 0xffff_ffff {
        buf.push(prefix | 26);
        buf.extend_from_slice(&(value as u32).to_be_bytes());
    } else {
        buf.push(prefix | 27);
        buf.extend_from_slice(&value.to_be_bytes());
    }
}

/// Writes a CBOR major-type header and shortest big-endian argument into `dst`.
#[inline]
pub(crate) fn write_cbor_arg(dst: &mut [u8], major: u8, value: u64) -> usize {
    let prefix = major << 5;
    if value <= 23 {
        dst[0] = prefix | value as u8;
        1
    } else if value <= 0xff {
        dst[0] = prefix | 24;
        dst[1] = value as u8;
        2
    } else if value <= 0xffff {
        dst[0] = prefix | 25;
        dst[1..3].copy_from_slice(&(value as u16).to_be_bytes());
        3
    } else if value <= 0xffff_ffff {
        dst[0] = prefix | 26;
        dst[1..5].copy_from_slice(&(value as u32).to_be_bytes());
        5
    } else {
        dst[0] = prefix | 27;
        dst[1..9].copy_from_slice(&value.to_be_bytes());
        9
    }
}

/// Encodes an `{v, t, p}` envelope directly into a single exact-sized buffer.
pub(crate) fn encode_envelope_bytes(v: u8, t: &str, p: &[u8]) -> Result<Vec<u8>, WireError> {
    let total = 1
        + 2
        + cbor_arg_len(u64::from(v))
        + 2
        + cbor_arg_len(t.len() as u64)
        + t.len()
        + 2
        + cbor_arg_len(p.len() as u64)
        + p.len();
    if total > MAX_FRAME_SIZE as usize {
        return Err(WireError::TooLarge);
    }

    let mut out = Vec::with_capacity(total);
    out.push(0xa3);
    out.extend_from_slice(&[0x61, b'v']);
    push_cbor_arg(&mut out, 0, u64::from(v));
    out.extend_from_slice(&[0x61, b't']);
    push_cbor_arg(&mut out, 3, t.len() as u64);
    out.extend_from_slice(t.as_bytes());
    out.extend_from_slice(&[0x61, b'p']);
    push_cbor_arg(&mut out, 2, p.len() as u64);
    out.extend_from_slice(p);
    Ok(out)
}

/// Computes the encoded outer frame length (excluding the 4-byte length prefix) for `message`.
#[inline]
pub(crate) fn message_frame_len(message: &crate::message::Message) -> usize {
    let t_len = message.t.as_str().len();
    let p_len = message.p.len();
    crate::message::FRAME_HEADER_SIZE
        + 1
        + 2
        + cbor_arg_len(u64::from(message.v))
        + 2
        + cbor_arg_len(t_len as u64)
        + t_len
        + 2
        + cbor_arg_len(p_len as u64)
        + p_len
}

/// Encodes the frame header + CBOR `{v, t, p}` prefix into `dst`, leaving `message.p` separate.
pub(crate) fn encode_message_prefix(
    message: &crate::message::Message,
    dst: &mut [u8; 64],
) -> usize {
    let t = message.t.as_str();
    let p_len = message.p.len();
    let frame_len = message_frame_len(message);

    dst[0..4].copy_from_slice(&(frame_len as u32).to_be_bytes());
    dst[4..8].copy_from_slice(&message.id.to_be_bytes());
    dst[8] = message.flags;

    let mut pos = 9;
    dst[pos] = 0xa3;
    pos += 1;

    dst[pos..pos + 2].copy_from_slice(&[0x61, b'v']);
    pos += 2;
    pos += write_cbor_arg(&mut dst[pos..], 0, u64::from(message.v));

    dst[pos..pos + 2].copy_from_slice(&[0x61, b't']);
    pos += 2;
    pos += write_cbor_arg(&mut dst[pos..], 3, t.len() as u64);
    dst[pos..pos + t.len()].copy_from_slice(t.as_bytes());
    pos += t.len();

    dst[pos..pos + 2].copy_from_slice(&[0x61, b'p']);
    pos += 2;
    pos += write_cbor_arg(&mut dst[pos..], 2, p_len as u64);
    pos
}

/// Reads a definite CBOR argument starting at `bytes[0]` (the initial byte).
/// Returns `(argument, total_header_bytes_including_initial_byte)`.
#[inline]
fn read_cbor_arg(bytes: &[u8], additional: u8) -> Result<(u64, usize), WireError> {
    match additional {
        0..=23 => Ok((u64::from(additional), 1)),
        24 => Ok((u64::from(*bytes.get(1).ok_or(WireError::InvalidCbor)?), 2)),
        25 => {
            let raw = bytes.get(1..3).ok_or(WireError::InvalidCbor)?;
            Ok((u64::from(u16::from_be_bytes([raw[0], raw[1]])), 3))
        }
        26 => {
            let raw = bytes.get(1..5).ok_or(WireError::InvalidCbor)?;
            Ok((
                u64::from(u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]])),
                5,
            ))
        }
        27 => {
            let raw = bytes.get(1..9).ok_or(WireError::InvalidCbor)?;
            Ok((
                u64::from_be_bytes([
                    raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                ]),
                9,
            ))
        }
        _ => Err(WireError::InvalidCbor),
    }
}

/// Reads a definite CBOR byte or text string (major 2 or 3) at `pos`.
#[inline]
fn read_definite_slice(
    bytes: &[u8],
    pos: usize,
    expected_major: u8,
) -> Result<Option<(&[u8], usize)>, WireError> {
    let first = *bytes.get(pos).ok_or(WireError::InvalidCbor)?;
    if (first >> 5) != expected_major || (first & 0x1f) == 31 {
        return Ok(None);
    }
    let (len, hdr) = read_cbor_arg(&bytes[pos..], first & 0x1f)?;
    let len = usize::try_from(len).map_err(|_| WireError::InvalidCbor)?;
    let start = pos + hdr;
    let end = start.checked_add(len).ok_or(WireError::InvalidCbor)?;
    let slice = bytes.get(start..end).ok_or(WireError::InvalidCbor)?;
    Ok(Some((slice, end)))
}

/// Reads a definite CBOR text string (major 3) at `pos`.
#[inline]
fn read_definite_text(bytes: &[u8], pos: usize) -> Result<Option<(&str, usize)>, WireError> {
    let Some((slice, end)) = read_definite_slice(bytes, pos, 3)? else {
        return Ok(None);
    };
    let text = std::str::from_utf8(slice).map_err(|_| WireError::InvalidCbor)?;
    Ok(Some((text, end)))
}

/// Reads an indefinite-length CBOR byte or text string (major 2 or 3, additional 31).
fn read_indefinite_chunks(
    bytes: &[u8],
    mut pos: usize,
    expected_major: u8,
    depth: usize,
) -> Result<(Vec<u8>, usize), WireError> {
    if depth > MAX_CBOR_DEPTH {
        return Err(WireError::InvalidCbor);
    }
    pos += 1;
    let mut out = Vec::new();
    loop {
        let first = *bytes.get(pos).ok_or(WireError::InvalidCbor)?;
        if first == 0xff {
            return Ok((out, pos + 1));
        }
        let Some((chunk, next_pos)) = read_definite_slice(bytes, pos, expected_major)? else {
            return Err(WireError::InvalidCbor);
        };
        if expected_major == 3 {
            std::str::from_utf8(chunk).map_err(|_| WireError::InvalidCbor)?;
        }
        out.extend_from_slice(chunk);
        pos = next_pos;
    }
}

/// Validates and skips one complete CBOR data item starting at `pos`, returning the offset
/// immediately after the item.
pub(crate) fn skip_cbor_item(
    bytes: &[u8],
    mut pos: usize,
    depth: usize,
) -> Result<usize, WireError> {
    if depth > MAX_CBOR_DEPTH {
        return Err(WireError::InvalidCbor);
    }
    let first = *bytes.get(pos).ok_or(WireError::InvalidCbor)?;
    let major = first >> 5;
    let additional = first & 0x1f;

    match major {
        0 | 1 => {
            let (_, hdr) = read_cbor_arg(&bytes[pos..], additional)?;
            Ok(pos + hdr)
        }
        2 | 3 => {
            if additional == 31 {
                let (_, next_pos) = read_indefinite_chunks(bytes, pos, major, depth)?;
                return Ok(next_pos);
            }
            let (_, next_pos) =
                read_definite_slice(bytes, pos, major)?.ok_or(WireError::InvalidCbor)?;
            if major == 3 {
                std::str::from_utf8(&bytes[pos..next_pos]).map_err(|_| WireError::InvalidCbor)?;
            }
            Ok(next_pos)
        }
        4 => {
            if additional == 31 {
                pos += 1;
                loop {
                    if *bytes.get(pos).ok_or(WireError::InvalidCbor)? == 0xff {
                        return Ok(pos + 1);
                    }
                    pos = skip_cbor_item(bytes, pos, depth + 1)?;
                }
            }
            let (count, hdr) = read_cbor_arg(&bytes[pos..], additional)?;
            pos += hdr;
            if count > (bytes.len() - pos) as u64 {
                return Err(WireError::InvalidCbor);
            }
            for _ in 0..count {
                pos = skip_cbor_item(bytes, pos, depth + 1)?;
            }
            Ok(pos)
        }
        5 => {
            if additional == 31 {
                pos += 1;
                loop {
                    if *bytes.get(pos).ok_or(WireError::InvalidCbor)? == 0xff {
                        return Ok(pos + 1);
                    }
                    pos = skip_cbor_item(bytes, pos, depth + 1)?;
                    pos = skip_cbor_item(bytes, pos, depth + 1)?;
                }
            }
            let (count, hdr) = read_cbor_arg(&bytes[pos..], additional)?;
            pos += hdr;
            if count.saturating_mul(2) > (bytes.len() - pos) as u64 {
                return Err(WireError::InvalidCbor);
            }
            for _ in 0..count {
                pos = skip_cbor_item(bytes, pos, depth + 1)?;
                pos = skip_cbor_item(bytes, pos, depth + 1)?;
            }
            Ok(pos)
        }
        6 => {
            if additional == 31 {
                return Err(WireError::InvalidCbor);
            }
            let (_, hdr) = read_cbor_arg(&bytes[pos..], additional)?;
            skip_cbor_item(bytes, pos + hdr, depth + 1)
        }
        7 => match additional {
            0..=23 => Ok(pos + 1),
            24 => {
                let val = *bytes.get(pos + 1).ok_or(WireError::InvalidCbor)?;
                if val < 32 {
                    return Err(WireError::InvalidCbor);
                }
                Ok(pos + 2)
            }
            25 => (pos + 3 <= bytes.len())
                .then_some(pos + 3)
                .ok_or(WireError::InvalidCbor),
            26 => (pos + 5 <= bytes.len())
                .then_some(pos + 5)
                .ok_or(WireError::InvalidCbor),
            27 => (pos + 9 <= bytes.len())
                .then_some(pos + 9)
                .ok_or(WireError::InvalidCbor),
            _ => Err(WireError::InvalidCbor),
        },
        _ => unreachable!(),
    }
}

/// Fast path for the canonical 3-field `{v, t, p}` CBOR map emitted by both `Message` and
/// `Envelope`. Any non-canonical encoding, extra field, or invalid input returns `None` so the
/// general map parser handles it with exact error classification.
#[inline]
fn parse_canonical_envelope_parts(bytes: &[u8]) -> Option<CanonicalEnvelopeParts<'_>> {
    if bytes.len() < 12 || bytes[0] != 0xa3 || bytes[1] != 0x61 || bytes[2] != b'v' {
        return None;
    }
    if (bytes[3] >> 5) != 0 {
        return None;
    }
    let (raw_v, v_hdr) = read_cbor_arg(&bytes[3..], bytes[3] & 0x1f).ok()?;
    if raw_v > u64::from(u8::MAX) {
        return None;
    }

    let pos = 3 + v_hdr;
    if bytes.get(pos..pos + 2) != Some(&[0x61, b't']) {
        return None;
    }
    let (t_bytes, t_end) = read_definite_slice(bytes, pos + 2, 3).ok()??;
    if bytes.get(t_end..t_end + 2) != Some(&[0x61, b'p']) {
        return None;
    }
    let (p_bytes, p_end) = read_definite_slice(bytes, t_end + 2, 2).ok()??;
    if p_end != bytes.len() {
        return None;
    }
    let t_str = std::str::from_utf8(t_bytes).ok()?;
    Some(CanonicalEnvelopeParts {
        v: raw_v as u8,
        t: t_str,
        p: p_bytes,
    })
}

/// Validates that `bytes` is exactly one well-formed CBOR map with unique text keys,
/// matching the exact error precedence of `decode_value` followed by `validate_record`.
fn validate_cbor_record_bytes(bytes: &[u8]) -> Result<(), WireError> {
    let Some(&first) = bytes.first() else {
        return Err(WireError::InvalidCbor);
    };
    let major = first >> 5;
    let additional = first & 0x1f;
    if major != 5 {
        let end = skip_cbor_item(bytes, 0, 0)?;
        return if end == bytes.len() {
            Err(WireError::InvalidRecord)
        } else {
            Err(WireError::InvalidCbor)
        };
    }

    if additional != 31 && additional <= 27 {
        let (count, hdr) = read_cbor_arg(bytes, additional)?;
        let mut pos = hdr;
        if count.saturating_mul(2) > (bytes.len() - pos) as u64 {
            return Err(WireError::InvalidCbor);
        }
        let count = count as usize;
        if count <= STACK_KEY_LIMIT {
            let mut keys = [""; STACK_KEY_LIMIT];
            let mut all_text = true;
            for key_slot in &mut keys[..count] {
                if all_text {
                    if let Some((text, next_pos)) = read_definite_text(bytes, pos)? {
                        *key_slot = text;
                        pos = next_pos;
                    } else {
                        all_text = false;
                        pos = skip_cbor_item(bytes, pos, 1)?;
                    }
                } else {
                    pos = skip_cbor_item(bytes, pos, 1)?;
                }
                pos = skip_cbor_item(bytes, pos, 1)?;
            }
            if pos != bytes.len() {
                return Err(WireError::InvalidCbor);
            }
            if !all_text {
                return Err(WireError::InvalidRecord);
            }
            for i in 1..count {
                if keys[..i].contains(&keys[i]) {
                    return Err(WireError::DuplicateKey);
                }
            }
            return Ok(());
        }

        let mut seen: HashSet<&str> = HashSet::with_capacity(count.min(1024));
        for idx in 0..count {
            let Some((text, next_pos)) = read_definite_text(bytes, pos)? else {
                let end = skip_cbor_map_pairs(bytes, pos, idx, count)?;
                return if end == bytes.len() {
                    Err(WireError::InvalidRecord)
                } else {
                    Err(WireError::InvalidCbor)
                };
            };
            if !seen.insert(text) {
                let end = skip_cbor_map_pairs(bytes, next_pos, idx + 1, count)?;
                return if end == bytes.len() {
                    Err(WireError::DuplicateKey)
                } else {
                    Err(WireError::InvalidCbor)
                };
            }
            pos = skip_cbor_item(bytes, next_pos, 1)?;
        }
        return if pos == bytes.len() {
            Ok(())
        } else {
            Err(WireError::InvalidCbor)
        };
    }

    // Indefinite-length map or malformed header: full CBOR validation first, then key check.
    let end = skip_cbor_item(bytes, 0, 0)?;
    if end != bytes.len() || additional != 31 {
        return Err(WireError::InvalidCbor);
    }

    let mut pos = 1usize;
    let mut stack_keys = [""; STACK_KEY_LIMIT];
    let mut stack_len = 0usize;
    let mut heap_keys: Option<HashSet<&str>> = None;
    loop {
        if *bytes.get(pos).ok_or(WireError::InvalidCbor)? == 0xff {
            return Ok(());
        }
        let Some((text, next_pos)) = read_definite_text(bytes, pos)? else {
            return Err(WireError::InvalidRecord);
        };
        if let Some(ref mut set) = heap_keys {
            if !set.insert(text) {
                return Err(WireError::DuplicateKey);
            }
        } else if stack_keys[..stack_len].contains(&text) {
            return Err(WireError::DuplicateKey);
        } else if stack_len < STACK_KEY_LIMIT {
            stack_keys[stack_len] = text;
            stack_len += 1;
        } else {
            let mut set = HashSet::with_capacity(STACK_KEY_LIMIT * 2);
            set.extend(stack_keys.iter().copied());
            set.insert(text);
            heap_keys = Some(set);
        }
        pos = skip_cbor_item(bytes, next_pos, 1)?;
    }
}

/// Validates remaining key-value pairs of a definite map starting at the value of `current_idx`.
fn skip_cbor_map_pairs(
    bytes: &[u8],
    mut pos: usize,
    start_idx: usize,
    total_count: usize,
) -> Result<usize, WireError> {
    pos = skip_cbor_item(bytes, pos, 1)?;
    for _ in start_idx + 1..total_count {
        pos = skip_cbor_item(bytes, pos, 1)?;
        pos = skip_cbor_item(bytes, pos, 1)?;
    }
    Ok(pos)
}

/// Decodes an `Envelope` in a single pass without constructing a `ciborium::Value` AST.
fn decode_envelope_slice(bytes: &[u8]) -> Result<Envelope, WireError> {
    if bytes.len() > MAX_FRAME_SIZE as usize {
        return Err(WireError::TooLarge);
    }

    if let Some(parts) = parse_canonical_envelope_parts(bytes) {
        return Ok(Envelope {
            v: parts.v,
            t: parts.t.to_owned(),
            p: parts.p.to_vec(),
        });
    }

    validate_cbor_record_bytes(bytes)?;
    if bytes
        .first()
        .is_none_or(|&b| (b >> 5) != 5 || (b & 0x1f) > 27 || (b & 0x1f) == 31)
    {
        // Indefinite-length envelope (rare): reuse ciborium AST decoding.
        let value = decode_value(bytes)?;
        validate_record(&value)?;
        let Value::Map(fields) = &value else {
            unreachable!()
        };
        if !fields
            .iter()
            .any(|(key, value)| key.as_text() == Some("p") && matches!(value, Value::Bytes(_)))
        {
            return Err(WireError::InvalidRecord);
        }
        return value.deserialized().map_err(|_| WireError::InvalidRecord);
    }

    let (count, hdr) = read_cbor_arg(bytes, bytes[0] & 0x1f)?;
    let mut pos = hdr;
    let mut v_val: Option<u8> = None;
    let mut t_val: Option<String> = None;
    let mut p_val: Option<Vec<u8>> = None;

    for _ in 0..count {
        let (key, next_pos) = read_definite_text(bytes, pos)?.ok_or(WireError::InvalidRecord)?;
        pos = next_pos;
        match key {
            "v" => {
                let vf = *bytes.get(pos).ok_or(WireError::InvalidCbor)?;
                if (vf >> 5) == 0
                    && let Ok((raw, vhdr)) = read_cbor_arg(&bytes[pos..], vf & 0x1f)
                    && raw <= u64::from(u8::MAX)
                {
                    v_val = Some(raw as u8);
                    pos += vhdr;
                } else {
                    pos = skip_cbor_item(bytes, pos, 1)?;
                    v_val = None;
                }
            }
            "t" => {
                if let Some((text, next_pos)) = read_definite_text(bytes, pos)? {
                    t_val = Some(text.to_owned());
                    pos = next_pos;
                } else if bytes.get(pos) == Some(&0x7f) {
                    let (raw, next_pos) = read_indefinite_chunks(bytes, pos, 3, 1)?;
                    t_val = Some(String::from_utf8(raw).map_err(|_| WireError::InvalidCbor)?);
                    pos = next_pos;
                } else {
                    pos = skip_cbor_item(bytes, pos, 1)?;
                    t_val = None;
                }
            }
            "p" => {
                if let Some((slice, next_pos)) = read_definite_slice(bytes, pos, 2)? {
                    p_val = Some(slice.to_vec());
                    pos = next_pos;
                } else if bytes.get(pos) == Some(&0x5f) {
                    let (raw, next_pos) = read_indefinite_chunks(bytes, pos, 2, 1)?;
                    p_val = Some(raw);
                    pos = next_pos;
                } else {
                    pos = skip_cbor_item(bytes, pos, 1)?;
                }
            }
            _ => {
                pos = skip_cbor_item(bytes, pos, 1)?;
            }
        }
    }

    match (v_val, t_val, p_val) {
        (Some(v), Some(t), Some(p)) => Ok(Envelope { v, t, p }),
        _ => Err(WireError::InvalidRecord),
    }
}

/// Decodes a CBOR-encoded [`crate::message::Message`] body directly without `ciborium` overhead.
/// Returns `Ok(None)` if the input uses an uncommon representation or invalid structure that
/// should fall back to `ciborium::from_reader`.
pub(crate) fn try_decode_message_body_fast(
    body: &[u8],
) -> Result<Option<crate::message::Message>, WireError> {
    if let Some(parts) = parse_canonical_envelope_parts(body)
        && let Some(kind) = crate::message::MessageType::from_wire_str(parts.t)
    {
        return Ok(Some(crate::message::Message {
            v: parts.v,
            t: kind,
            id: 0,
            flags: 0,
            p: parts.p.to_vec(),
        }));
    }

    let Some(&first) = body.first() else {
        return Ok(None);
    };
    if (first >> 5) != 5 || (first & 0x1f) > 27 || (first & 0x1f) == 31 {
        return Ok(None);
    }

    let (count, hdr) = read_cbor_arg(body, first & 0x1f)?;
    let mut pos = hdr;
    if count.saturating_mul(2) > (body.len() - pos) as u64 {
        return Ok(None);
    }

    let mut v: Option<u8> = None;
    let mut t: Option<crate::message::MessageType> = None;
    let mut p: Option<Vec<u8>> = None;

    for _ in 0..count {
        let Some((key, next_pos)) = read_definite_text(body, pos)? else {
            return Ok(None);
        };
        pos = next_pos;

        match key {
            "v" => {
                let vf = *body.get(pos).ok_or(WireError::InvalidCbor)?;
                if (vf >> 5) != 0 || (vf & 0x1f) > 27 {
                    return Ok(None);
                }
                let (raw, vhdr) = read_cbor_arg(&body[pos..], vf & 0x1f)?;
                if raw > u64::from(u8::MAX) {
                    return Ok(None);
                }
                v = Some(raw as u8);
                pos += vhdr;
            }
            "t" => {
                let Some((text, next_pos)) = read_definite_text(body, pos)? else {
                    return Ok(None);
                };
                let Some(kind) = crate::message::MessageType::from_wire_str(text) else {
                    return Ok(None);
                };
                t = Some(kind);
                pos = next_pos;
            }
            "p" => {
                if let Some((slice, next_pos)) = read_definite_slice(body, pos, 2)? {
                    p = Some(slice.to_vec());
                    pos = next_pos;
                } else if body.get(pos) == Some(&0x5f) {
                    let (vec, next_pos) = read_indefinite_chunks(body, pos, 2, 1)?;
                    p = Some(vec);
                    pos = next_pos;
                } else {
                    return Ok(None);
                }
            }
            _ => {
                pos = skip_cbor_item(body, pos, 1)?;
            }
        }
    }

    if pos != body.len() {
        return Ok(None);
    }

    match (v, t, p) {
        (Some(v), Some(t), Some(p)) => Ok(Some(crate::message::Message {
            v,
            t,
            id: 0,
            flags: 0,
            p,
        })),
        _ => Ok(None),
    }
}

/// Scans a CBOR-encoded control body to extract `MessageType` without copying its payload.
pub(crate) fn peek_message_type_fast(body: &[u8]) -> Option<crate::message::MessageType> {
    if let Some(parts) = parse_canonical_envelope_parts(body) {
        return crate::message::MessageType::from_wire_str(parts.t);
    }

    let &first = body.first()?;
    if (first >> 5) != 5 || (first & 0x1f) > 27 || (first & 0x1f) == 31 {
        return None;
    }
    let (count, hdr) = read_cbor_arg(body, first & 0x1f).ok()?;
    let mut pos = hdr;
    if count.saturating_mul(2) > (body.len() - pos) as u64 {
        return None;
    }

    let mut found: Option<crate::message::MessageType> = None;
    for _ in 0..count {
        let (key, next_pos) = read_definite_text(body, pos).ok()??;
        pos = next_pos;
        if key == "t" {
            let (text, next_pos) = read_definite_text(body, pos).ok()??;
            found = Some(crate::message::MessageType::from_wire_str(text)?);
            pos = next_pos;
        } else {
            pos = skip_cbor_item(body, pos, 1).ok()?;
        }
    }
    (pos == body.len()).then_some(found).flatten()
}

//--------------------------------------------------------------------------------------------------
// Direct Slice CBOR Deserializer (Fast Path with Automatic ciborium Fallback)
//--------------------------------------------------------------------------------------------------

#[derive(Debug)]
enum SliceCborError {
    Fallback,
    Message(String),
}

impl fmt::Display for SliceCborError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fallback => f.write_str("fallback"),
            Self::Message(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for SliceCborError {}

impl de::Error for SliceCborError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self::Message(msg.to_string())
    }
}

struct SliceCborDeserializer<'de> {
    data: &'de [u8],
    pos: usize,
    depth: usize,
}

impl<'de> SliceCborDeserializer<'de> {
    fn new(data: &'de [u8]) -> Self {
        Self {
            data,
            pos: 0,
            depth: 0,
        }
    }

    #[inline]
    fn peek(&self) -> Result<u8, SliceCborError> {
        self.data
            .get(self.pos)
            .copied()
            .ok_or(SliceCborError::Fallback)
    }

    #[inline]
    fn read_arg(&mut self, additional: u8) -> Result<u64, SliceCborError> {
        let (arg, hdr) = read_cbor_arg(&self.data[self.pos..], additional)
            .map_err(|_| SliceCborError::Fallback)?;
        self.pos += hdr;
        Ok(arg)
    }

    #[inline]
    fn read_slice(&mut self, expected_major: u8) -> Result<&'de [u8], SliceCborError> {
        let (slice, end) = read_definite_slice(self.data, self.pos, expected_major)
            .map_err(|_| SliceCborError::Fallback)?
            .ok_or(SliceCborError::Fallback)?;
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn read_str(&mut self) -> Result<&'de str, SliceCborError> {
        let slice = self.read_slice(3)?;
        std::str::from_utf8(slice).map_err(|_| SliceCborError::Fallback)
    }

    #[inline]
    fn read_int_i128(&mut self) -> Result<i128, SliceCborError> {
        let first = self.peek()?;
        let major = first >> 5;
        let additional = first & 0x1f;
        match major {
            0 => Ok(i128::from(self.read_arg(additional)?)),
            1 => Ok(-1i128 - i128::from(self.read_arg(additional)?)),
            _ => Err(SliceCborError::Message("expected integer".into())),
        }
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, SliceCborError> {
        let first = self.peek()?;
        if (first >> 5) != 0 || (first & 0x1f) > 27 {
            return Err(SliceCborError::Message("expected unsigned integer".into()));
        }
        self.read_arg(first & 0x1f)
    }
}

struct SliceSeqAccess<'a, 'de> {
    de: &'a mut SliceCborDeserializer<'de>,
    remaining: u64,
}

impl<'de> SeqAccess<'de> for SliceSeqAccess<'_, 'de> {
    type Error = SliceCborError;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, SliceCborError> {
        if self.remaining == 0 {
            return Ok(None);
        }
        self.remaining -= 1;
        seed.deserialize(&mut *self.de).map(Some)
    }

    fn size_hint(&self) -> Option<usize> {
        usize::try_from(self.remaining).ok()
    }
}

struct SliceMapAccess<'a, 'de> {
    de: &'a mut SliceCborDeserializer<'de>,
    remaining: u64,
}

impl<'de> MapAccess<'de> for SliceMapAccess<'_, 'de> {
    type Error = SliceCborError;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, SliceCborError> {
        if self.remaining == 0 {
            return Ok(None);
        }
        self.remaining -= 1;
        seed.deserialize(&mut *self.de).map(Some)
    }

    fn next_value_seed<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, SliceCborError> {
        seed.deserialize(&mut *self.de)
    }

    fn size_hint(&self) -> Option<usize> {
        usize::try_from(self.remaining).ok()
    }
}

struct SliceEnumAccess<'a, 'de> {
    de: &'a mut SliceCborDeserializer<'de>,
}

impl<'de> EnumAccess<'de> for SliceEnumAccess<'_, 'de> {
    type Error = SliceCborError;
    type Variant = Self;

    fn variant_seed<V: DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> Result<(V::Value, Self), SliceCborError> {
        let val = seed.deserialize(&mut *self.de)?;
        Ok((val, self))
    }
}

impl<'de> VariantAccess<'de> for SliceEnumAccess<'_, 'de> {
    type Error = SliceCborError;

    fn unit_variant(self) -> Result<(), SliceCborError> {
        Ok(())
    }

    fn newtype_variant_seed<T: DeserializeSeed<'de>>(
        self,
        seed: T,
    ) -> Result<T::Value, SliceCborError> {
        seed.deserialize(&mut *self.de)
    }

    fn tuple_variant<V: Visitor<'de>>(
        self,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, SliceCborError> {
        de::Deserializer::deserialize_tuple(self.de, len, visitor)
    }

    fn struct_variant<V: Visitor<'de>>(
        self,
        _fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, SliceCborError> {
        de::Deserializer::deserialize_map(self.de, visitor)
    }
}

impl<'de> de::Deserializer<'de> for &mut SliceCborDeserializer<'de> {
    type Error = SliceCborError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        let first = self.peek()?;
        let major = first >> 5;
        let additional = first & 0x1f;
        match major {
            0 => visitor.visit_u64(self.read_arg(additional)?),
            1 => {
                let n = self.read_arg(additional)?;
                if let Ok(signed) = (-1i128 - i128::from(n)).try_into() {
                    visitor.visit_i64(signed)
                } else {
                    Err(SliceCborError::Fallback)
                }
            }
            2 => visitor.visit_borrowed_bytes(self.read_slice(2)?),
            3 => visitor.visit_borrowed_str(self.read_str()?),
            4 => self.deserialize_seq(visitor),
            5 => self.deserialize_map(visitor),
            7 => match additional {
                20 => {
                    self.pos += 1;
                    visitor.visit_bool(false)
                }
                21 => {
                    self.pos += 1;
                    visitor.visit_bool(true)
                }
                22 | 23 => {
                    self.pos += 1;
                    visitor.visit_unit()
                }
                26 => {
                    let raw = self
                        .data
                        .get(self.pos + 1..self.pos + 5)
                        .ok_or(SliceCborError::Fallback)?;
                    self.pos += 5;
                    visitor.visit_f32(f32::from_bits(u32::from_be_bytes([
                        raw[0], raw[1], raw[2], raw[3],
                    ])))
                }
                27 => {
                    let raw = self
                        .data
                        .get(self.pos + 1..self.pos + 9)
                        .ok_or(SliceCborError::Fallback)?;
                    self.pos += 9;
                    visitor.visit_f64(f64::from_bits(u64::from_be_bytes([
                        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                    ])))
                }
                _ => Err(SliceCborError::Fallback),
            },
            _ => Err(SliceCborError::Fallback),
        }
    }

    fn deserialize_bool<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        match self.peek()? {
            0xf4 => {
                self.pos += 1;
                visitor.visit_bool(false)
            }
            0xf5 => {
                self.pos += 1;
                visitor.visit_bool(true)
            }
            _ => Err(SliceCborError::Message("expected bool".into())),
        }
    }

    fn deserialize_i8<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        self.deserialize_i64(visitor)
    }
    fn deserialize_i16<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        self.deserialize_i64(visitor)
    }
    fn deserialize_i32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        self.deserialize_i64(visitor)
    }
    fn deserialize_i64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        let val = i64::try_from(self.read_int_i128()?)
            .map_err(|_| SliceCborError::Message("integer out of range".into()))?;
        visitor.visit_i64(val)
    }
    fn deserialize_i128<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        visitor.visit_i128(self.read_int_i128()?)
    }

    fn deserialize_u8<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        self.deserialize_u64(visitor)
    }
    fn deserialize_u16<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        self.deserialize_u64(visitor)
    }
    fn deserialize_u32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        self.deserialize_u64(visitor)
    }
    fn deserialize_u64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        visitor.visit_u64(self.read_u64()?)
    }
    fn deserialize_u128<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        visitor.visit_u128(u128::from(self.read_u64()?))
    }

    fn deserialize_f32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        self.deserialize_f64(visitor)
    }
    fn deserialize_f64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        let first = self.peek()?;
        if (first >> 5) != 7 {
            return Err(SliceCborError::Fallback);
        }
        match first & 0x1f {
            26 => {
                let raw = self
                    .data
                    .get(self.pos + 1..self.pos + 5)
                    .ok_or(SliceCborError::Fallback)?;
                self.pos += 5;
                visitor.visit_f64(f64::from(f32::from_bits(u32::from_be_bytes([
                    raw[0], raw[1], raw[2], raw[3],
                ]))))
            }
            27 => {
                let raw = self
                    .data
                    .get(self.pos + 1..self.pos + 9)
                    .ok_or(SliceCborError::Fallback)?;
                self.pos += 9;
                visitor.visit_f64(f64::from_bits(u64::from_be_bytes([
                    raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                ])))
            }
            _ => Err(SliceCborError::Fallback),
        }
    }

    fn deserialize_char<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        let mut chars = self.read_str()?.chars();
        match (chars.next(), chars.next()) {
            (Some(c), None) => visitor.visit_char(c),
            _ => Err(SliceCborError::Message("expected single char".into())),
        }
    }

    fn deserialize_str<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        visitor.visit_borrowed_str(self.read_str()?)
    }
    fn deserialize_string<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        visitor.visit_borrowed_str(self.read_str()?)
    }
    fn deserialize_bytes<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        visitor.visit_borrowed_bytes(self.read_slice(2)?)
    }
    fn deserialize_byte_buf<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        visitor.visit_borrowed_bytes(self.read_slice(2)?)
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        match self.peek()? {
            0xf6 | 0xf7 => {
                self.pos += 1;
                visitor.visit_none()
            }
            _ => visitor.visit_some(self),
        }
    }

    fn deserialize_unit<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        match self.peek()? {
            0xf6 | 0xf7 => {
                self.pos += 1;
                visitor.visit_unit()
            }
            _ => Err(SliceCborError::Message("expected null".into())),
        }
    }

    fn deserialize_unit_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, SliceCborError> {
        if self.peek()? == 0xa0 {
            self.pos += 1;
            visitor.visit_unit()
        } else {
            self.deserialize_unit(visitor)
        }
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, SliceCborError> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        let first = self.peek()?;
        if (first >> 5) != 4 || (first & 0x1f) == 31 || (first & 0x1f) > 27 {
            return Err(SliceCborError::Fallback);
        }
        let count = self.read_arg(first & 0x1f)?;
        visitor.visit_seq(SliceSeqAccess {
            de: self,
            remaining: count,
        })
    }

    fn deserialize_tuple<V: Visitor<'de>>(
        self,
        _len: usize,
        visitor: V,
    ) -> Result<V::Value, SliceCborError> {
        self.deserialize_seq(visitor)
    }

    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _len: usize,
        visitor: V,
    ) -> Result<V::Value, SliceCborError> {
        self.deserialize_seq(visitor)
    }

    fn deserialize_map<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SliceCborError> {
        let first = self.peek()?;
        if (first >> 5) != 5 || (first & 0x1f) == 31 || (first & 0x1f) > 27 {
            return Err(SliceCborError::Fallback);
        }
        let count = self.read_arg(first & 0x1f)?;
        visitor.visit_map(SliceMapAccess {
            de: self,
            remaining: count,
        })
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, SliceCborError> {
        self.deserialize_map(visitor)
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, SliceCborError> {
        match self.peek()? >> 5 {
            3 => visitor.visit_enum(SliceEnumAccess { de: self }),
            5 => {
                if (self.peek()? & 0x1f) != 1 {
                    return Err(SliceCborError::Fallback);
                }
                self.pos += 1;
                visitor.visit_enum(SliceEnumAccess { de: self })
            }
            _ => Err(SliceCborError::Fallback),
        }
    }

    fn deserialize_identifier<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, SliceCborError> {
        visitor.visit_borrowed_str(self.read_str()?)
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, SliceCborError> {
        self.pos = skip_cbor_item(self.data, self.pos, self.depth)
            .map_err(|_| SliceCborError::Fallback)?;
        visitor.visit_unit()
    }

    fn is_human_readable(&self) -> bool {
        false
    }
}

/// Fast-path CBOR deserialization from a byte slice, falling back cleanly to `ciborium::from_reader`
/// for uncommon wire encodings or error formatting compatibility.
#[inline]
pub(crate) fn deserialize_cbor_slice<E, T>(bytes: &[u8]) -> Result<T, E>
where
    T: DeserializeOwned,
    E: From<ciborium::de::Error<std::io::Error>>,
{
    let mut de = SliceCborDeserializer::new(bytes);
    match T::deserialize(&mut de) {
        Ok(value) if de.pos == bytes.len() => Ok(value),
        _ => ciborium::from_reader(bytes).map_err(E::from),
    }
}

/// Checked fast-path CBOR deserialization returning [`WireError::InvalidRecord`] on failure.
#[inline]
fn deserialize_cbor_slice_wire<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, WireError> {
    let mut de = SliceCborDeserializer::new(bytes);
    match T::deserialize(&mut de) {
        Ok(value) if de.pos == bytes.len() => Ok(value),
        _ => ciborium::from_reader(bytes).map_err(|_| WireError::InvalidRecord),
    }
}

//--------------------------------------------------------------------------------------------------
// Tests
//--------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{Message, MessageType};

    fn cbor_bytes(value: &Value) -> Vec<u8> {
        encode(value).unwrap()
    }

    fn kv(name: &str, value: Value) -> (Value, Value) {
        (Value::Text(name.to_owned()), value)
    }

    #[test]
    fn direct_envelope_encoder_matches_ciborium_byte_for_byte() {
        for v in [0u8, 1, 15, 23, 24, 127, 255] {
            for name in ["", "a", "core.ping", "core.exec.stdin", &"x".repeat(300)] {
                for len in [0usize, 1, 23, 24, 255, 256, 1024] {
                    let env = Envelope {
                        v,
                        t: name.to_owned(),
                        p: vec![0xAB; len],
                    };
                    let fast = env.encode().unwrap();
                    let reference = encode(&env).unwrap();
                    assert_eq!(fast, reference, "v={v} name_len={} p_len={len}", name.len());
                }
            }
        }
    }

    #[test]
    fn direct_envelope_decoder_matches_reference_on_edge_cases() {
        // Indefinite-length map and indefinite-length byte/text strings.
        let mut indef = Vec::new();
        indef.push(0xbf);
        indef.extend_from_slice(&[0x61, b't', 0x7f, 0x64]);
        indef.extend_from_slice(b"core");
        indef.push(0x65);
        indef.extend_from_slice(b".ping");
        indef.push(0xff);
        indef.push(0x61);
        indef.push(b'p');
        indef.extend_from_slice(&[0x5f, 0x42, 0xde, 0xad, 0x41, 0xbe, 0xff]);
        indef.push(0x61);
        indef.push(b'v');
        indef.push(0x18);
        indef.push(0x2a);
        indef.push(0xff);

        let fast = Envelope::decode(&indef).unwrap();
        assert_eq!(fast.v, 42);
        assert_eq!(fast.t, "core.ping");
        assert_eq!(fast.p, vec![0xde, 0xad, 0xbe]);

        // Definite map with >16 fields (exercises HashSet spill path).
        let mut wide_fields = vec![
            kv("v", 7u64.into()),
            kv("t", "core.pong".into()),
            kv("p", Value::Bytes(vec![1, 2, 3])),
        ];
        for i in 0..20 {
            wide_fields.push(kv(&format!("ext_{i}"), Value::Integer((i as u64).into())));
        }
        let wide = cbor_bytes(&Value::Map(wide_fields));
        let decoded = Envelope::decode(&wide).unwrap();
        assert_eq!(
            (decoded.v, decoded.t.as_str(), decoded.p.as_slice()),
            (7, "core.pong", &[1, 2, 3][..])
        );

        // Duplicate key among >16 fields must return DuplicateKey.
        let mut dup_wide = vec![
            kv("v", 7u64.into()),
            kv("t", "core.pong".into()),
            kv("p", Value::Bytes(vec![])),
        ];
        for i in 0..18 {
            dup_wide.push(kv(&format!("ext_{i}"), Value::Null));
        }
        dup_wide.push(kv("ext_3", Value::Null));
        let dup_wide_bytes = cbor_bytes(&Value::Map(dup_wide));
        assert_eq!(
            Envelope::decode(&dup_wide_bytes).unwrap_err(),
            WireError::DuplicateKey
        );
        assert_eq!(
            wire_decode_record_err::<MemoryTargetStub>(&dup_wide_bytes),
            WireError::DuplicateKey
        );

        // Duplicate key followed by trailing garbage must prioritize InvalidCbor.
        let mut dup_trailing = cbor_bytes(&Value::Map(vec![
            kv("v", 1u64.into()),
            kv("v", 2u64.into()),
        ]));
        dup_trailing.push(0x00);
        assert_eq!(
            Envelope::decode(&dup_trailing).unwrap_err(),
            WireError::InvalidCbor
        );

        // Valid non-map CBOR -> InvalidRecord; non-map with trailing byte -> InvalidCbor.
        let non_map = cbor_bytes(&Value::Integer(42u64.into()));
        assert_eq!(
            Envelope::decode(&non_map).unwrap_err(),
            WireError::InvalidRecord
        );
        let mut non_map_trailing = non_map;
        non_map_trailing.push(0x01);
        assert_eq!(
            Envelope::decode(&non_map_trailing).unwrap_err(),
            WireError::InvalidCbor
        );

        // Invalid UTF-8 in text string -> InvalidCbor.
        let bad_utf8 = [0xa1, 0x62, 0xff, 0xfe, 0x01];
        assert_eq!(
            Envelope::decode(&bad_utf8).unwrap_err(),
            WireError::InvalidCbor
        );

        // Excessive nesting (>128) -> InvalidCbor (no stack overflow).
        let mut deep = Vec::new();
        deep.resize(135, 0x81);
        deep.push(0x00);
        assert_eq!(Envelope::decode(&deep).unwrap_err(), WireError::InvalidCbor);

        // Huge declared array/map count -> InvalidCbor immediately (no DoS loop).
        let huge_array = [0x9b, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff];
        assert_eq!(
            Envelope::decode(&huge_array).unwrap_err(),
            WireError::InvalidCbor
        );
        let huge_map = [0xbb, 0x7f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff];
        assert_eq!(
            Envelope::decode(&huge_map).unwrap_err(),
            WireError::InvalidCbor
        );

        // Reserved additional info (28..=30) and stray break byte -> InvalidCbor.
        for bad in [
            &[0x1cu8][..],
            &[0x1d],
            &[0x1e],
            &[0x1f],
            &[0xff],
            &[0xf8, 0x05],
        ] {
            assert_eq!(Envelope::decode(bad).unwrap_err(), WireError::InvalidCbor);
        }
    }

    #[test]
    fn message_fast_path_matches_ciborium_across_all_types() {
        use strum::IntoEnumIterator;
        for kind in MessageType::iter() {
            let msg = Message::new(kind, 123, vec![0x55; 300]);
            let mut encoded = Vec::new();
            crate::codec::encode_to_buf(&msg, &mut encoded).unwrap();

            let mut ref_body = Vec::new();
            ciborium::into_writer(&msg, &mut ref_body).unwrap();
            assert_eq!(&encoded[9..], &ref_body[..]);

            let decoded = crate::codec::decode_message_frame(&encoded).unwrap();
            assert_eq!(decoded.v, msg.v);
            assert_eq!(decoded.t, msg.t);
            assert_eq!(decoded.id, 123);
            assert_eq!(decoded.flags, msg.flags);
            assert_eq!(decoded.p, msg.p);

            assert_eq!(crate::codec::peek_message_type(&encoded[9..]), Some(kind));
        }

        // Truncated payload in peek_message_type must return None.
        let msg = Message::new(MessageType::ExecStdin, 1, vec![0xAA; 100]);
        let mut encoded = Vec::new();
        crate::codec::encode_to_buf(&msg, &mut encoded).unwrap();
        assert_eq!(
            crate::codec::peek_message_type(&encoded[9..encoded.len() - 1]),
            None
        );
    }

    #[derive(Debug, Deserialize)]
    struct MemoryTargetStub {
        #[allow(dead_code)]
        total_mib: u64,
    }

    fn wire_decode_record_err<T: DeserializeOwned + std::fmt::Debug>(bytes: &[u8]) -> WireError {
        decode_record::<T>(bytes).unwrap_err()
    }
}
