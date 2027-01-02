//! Bounded IPv4/IPv6 UDP fragment reassembly for the userspace UDP relay.
//!
//! smoltcp is not the endpoint for arbitrary outbound UDP, so fragmented UDP
//! needs to be reassembled before the payload proxy can enforce policy and
//! forward the datagram through a host socket.

use std::mem::MaybeUninit;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::{Duration, Instant};

use smoltcp::wire::{
    EthernetFrame, EthernetProtocol, EthernetRepr, IpProtocol, Ipv4Packet, Ipv6Packet, UdpPacket,
};

//--------------------------------------------------------------------------------------------------
// Constants
//--------------------------------------------------------------------------------------------------

/// Maximum time an incomplete fragment set may stay buffered.
const FRAGMENT_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum active IPv4/IPv6 UDP fragment sets per sandbox network loop.
const MAX_FRAGMENT_SETS: usize = 64;

/// Maximum fragments accepted for one datagram.
const MAX_FRAGMENTS_PER_SET: usize = 128;

/// Maximum IPv4 payload size after reassembly.
const MAX_IPV4_PAYLOAD_LEN: usize = 65_515;

/// Maximum IPv6 payload size after reassembly.
const MAX_IPV6_PAYLOAD_LEN: usize = 65_535;

/// Ethernet header length.
const ETH_HDR_LEN: usize = 14;

/// IPv4 header length emitted for reassembled datagrams.
const IPV4_HDR_LEN: usize = 20;

/// IPv6 header length emitted for reassembled datagrams.
const IPV6_HDR_LEN: usize = 40;

/// IPv6 Fragment extension header length.
const IPV6_FRAGMENT_HDR_LEN: usize = 8;

/// Maximum IPv6 extension headers to inspect before a Fragment header.
const MAX_IPV6_EXTENSION_HEADERS: usize = 4;

/// UDP header length.
const UDP_HDR_LEN: usize = 8;

/// Number of 8-byte block words tracked inline before spilling to a sized bitmap vector
/// (16 `u64` words = 1,024 blocks = 8 KiB inline coverage with zero heap allocation).
const SMALL_BITMAP_WORDS: usize = 16;

/// Maximum 8-byte blocks in a maximum-size IPv6 payload (65,536 / 8 = 8,192 bits = 128 `u64`s).
const MAX_BITMAP_WORDS: usize = MAX_IPV6_PAYLOAD_LEN.div_ceil(8).div_ceil(64);
const MAX_BITMAP_BLOCKS: usize = MAX_BITMAP_WORDS * 64;

/// Open-addressed slot index table size (power of two, load factor <= 0.5 at `MAX_FRAGMENT_SETS`).
const INDEX_TABLE_LEN: usize = MAX_FRAGMENT_SETS * 2;
const EMPTY_SLOT: u8 = u8::MAX;

/// Fast non-cryptographic mixer constant for small fixed-size keys.
const HASH_MIX: u64 = 0x517c_c1b7_2722_0a95;

/// Initial frame buffer floor covering standard Ethernet MTU (1500B) without reallocating.
const INITIAL_FRAME_CAP_FLOOR: usize = 1536;

//--------------------------------------------------------------------------------------------------
// Types
//--------------------------------------------------------------------------------------------------

/// A complete UDP datagram reconstructed from IPv4/IPv6 fragments.
pub(crate) struct ReassembledUdpDatagram {
    /// Synthetic Ethernet + IP + UDP frame with fragmentation cleared.
    pub(crate) frame: Vec<u8>,
    /// Guest UDP source address.
    pub(crate) src: SocketAddr,
    /// Guest UDP destination address.
    pub(crate) dst: SocketAddr,
}

/// Bounded reassembly state for outbound IPv4 UDP fragments.
pub(crate) struct Ipv4UdpFragmentReassembler {
    table: ReassemblerTable<Ipv4FragmentKey, Ipv4FirstFragment, MAX_IPV4_PAYLOAD_LEN>,
}

impl Default for Ipv4UdpFragmentReassembler {
    fn default() -> Self {
        Self::new()
    }
}

/// Bounded reassembly state for outbound IPv6 UDP fragments.
pub(crate) struct Ipv6UdpFragmentReassembler {
    table: ReassemblerTable<Ipv6FragmentKey, Ipv6FirstFragment, MAX_IPV6_PAYLOAD_LEN>,
}

impl Default for Ipv6UdpFragmentReassembler {
    fn default() -> Self {
        Self::new()
    }
}

trait FragmentKey: Copy + Eq {
    fn hash_u64(self) -> u64;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Ipv4FragmentKey {
    src: Ipv4Addr,
    dst: Ipv4Addr,
    ident: u16,
}

impl FragmentKey for Ipv4FragmentKey {
    #[inline]
    fn hash_u64(self) -> u64 {
        let src = u32::from(self.src) as u64;
        let dst = u32::from(self.dst) as u64;
        let ident = self.ident as u64;
        let combined = src ^ (dst.rotate_left(17)) ^ (ident << 32) ^ (ident << 48);
        combined.wrapping_mul(HASH_MIX)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Ipv6FragmentKey {
    src: Ipv6Addr,
    dst: Ipv6Addr,
    ident: u32,
}

impl FragmentKey for Ipv6FragmentKey {
    #[inline]
    fn hash_u64(self) -> u64 {
        let s = self.src.octets();
        let d = self.dst.octets();
        let a = u64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
        let b = u64::from_be_bytes([s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]]);
        let c = u64::from_be_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]);
        let e = u64::from_be_bytes([d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]]);
        let h = a
            .wrapping_mul(HASH_MIX)
            .wrapping_add(b.rotate_left(21))
            .wrapping_mul(HASH_MIX)
            .wrapping_add(c.rotate_left(42))
            .wrapping_mul(HASH_MIX)
            .wrapping_add(e)
            .wrapping_add(self.ident as u64);
        h ^ (h >> 32)
    }
}

struct FirstFragmentMeta {
    eth_src: smoltcp::wire::EthernetAddress,
    eth_dst: smoltcp::wire::EthernetAddress,
    hop_limit: u8,
}

struct Ipv4FirstFragment {
    meta: FirstFragmentMeta,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    ident: u16,
}

struct Ipv6FirstFragment {
    meta: FirstFragmentMeta,
    src_ip: Ipv6Addr,
    dst_ip: Ipv6Addr,
}

/// Compact bit-level coverage map over 8-byte payload blocks with lazy word initialization.
///
/// Datagrams up to 4 KiB stay entirely inline (64 bytes) with zero heap allocation and only
/// zero the words actually touched. Larger datagrams spill to a tightly sized vector capped at
/// 128 words (1 KiB).
enum CoverageBitmap {
    Small {
        words: [MaybeUninit<u64>; SMALL_BITMAP_WORDS],
        init_words: u8,
    },
    Large {
        words: Vec<MaybeUninit<u64>>,
    },
}

struct FragmentSlot<K: FragmentKey, F, const MAX_PAYLOAD: usize> {
    key: K,
    created_at: Instant,
    last_active: Instant,
    first_fragment: Option<F>,
    bitmap: CoverageBitmap,
    /// Direct output frame storage `[ETH + IP + payload]` without zero-filling unreceived gaps.
    /// Every byte in `[0..hdr_len + total_payload_len)` is written before conversion to `Vec<u8>`.
    frame: Vec<MaybeUninit<u8>>,
    fragment_count: u16,
    total_payload_len: Option<usize>,
    contiguous_blocks: usize,
    /// Intrusive doubly-linked LRU list indices into `ReassemblerTable::slots`.
    lru_prev: u8,
    lru_next: u8,
}

struct ReassemblerTable<K: FragmentKey, F, const MAX_PAYLOAD: usize>
where
    K: FrameFinalizer<F, Key = K>,
{
    /// Dense array of at most `MAX_FRAGMENT_SETS` active slots (compact ~160 B/slot).
    slots: Vec<FragmentSlot<K, F, MAX_PAYLOAD>>,
    /// Open-addressed table mapping `K` -> index into `slots` (`0..64`), with backward-shift deletion.
    index: [u8; INDEX_TABLE_LEN],
    lru_head: u8,
    lru_tail: u8,
    /// Cached minimum `created_at + FRAGMENT_TIMEOUT` across all active sets for O(1) hot-path
    /// expiry checks.
    earliest_expiry: Option<Instant>,
}

struct ParsedFragment<'a, K: FragmentKey, F> {
    key: K,
    first: F,
    offset: usize,
    end: usize,
    more_frags: bool,
    payload: &'a [u8],
    received_at: Instant,
}

struct Ipv6FragmentHeader {
    next_header: IpProtocol,
    offset: usize,
    more_frags: bool,
    ident: u32,
}

struct Ipv6FragmentInfo {
    header: Ipv6FragmentHeader,
    payload_offset: usize,
}

enum FragmentPush {
    Accepted,
    RejectSet,
}

trait FrameFinalizer<F> {
    fn header_len() -> usize;
    fn finalize_frame(
        frame: &mut [MaybeUninit<u8>],
        key: &Self::Key,
        first: &F,
        total_payload_len: usize,
    ) -> Option<(SocketAddr, SocketAddr)>
    where
        Self: FragmentKey;

    type Key: FragmentKey;
}

impl FrameFinalizer<Ipv4FirstFragment> for Ipv4FragmentKey {
    type Key = Self;

    #[inline]
    fn header_len() -> usize {
        ETH_HDR_LEN + IPV4_HDR_LEN
    }

    fn finalize_frame(
        frame: &mut [MaybeUninit<u8>],
        key: &Self,
        first: &Ipv4FirstFragment,
        total_payload_len: usize,
    ) -> Option<(SocketAddr, SocketAddr)> {
        let ip_total_len = IPV4_HDR_LEN + total_payload_len;
        let mut eth_buf = [0u8; ETH_HDR_LEN];
        {
            let mut eth = EthernetFrame::new_unchecked(&mut eth_buf);
            EthernetRepr {
                src_addr: first.meta.eth_src,
                dst_addr: first.meta.eth_dst,
                ethertype: EthernetProtocol::Ipv4,
            }
            .emit(&mut eth);
        }
        write_slice_uninit(&mut frame[..ETH_HDR_LEN], &eth_buf);

        let mut ip_buf = [0u8; IPV4_HDR_LEN];
        {
            let mut ip = Ipv4Packet::new_unchecked(&mut ip_buf);
            ip.set_version(4);
            ip.set_header_len(IPV4_HDR_LEN as u8);
            ip.set_total_len(ip_total_len as u16);
            ip.set_ident(first.ident);
            ip.clear_flags();
            ip.set_hop_limit(first.meta.hop_limit);
            ip.set_next_header(IpProtocol::Udp);
            ip.set_src_addr(first.src_ip);
            ip.set_dst_addr(first.dst_ip);
            ip.fill_checksum();
        }
        write_slice_uninit(&mut frame[ETH_HDR_LEN..ETH_HDR_LEN + IPV4_HDR_LEN], &ip_buf);

        let udp_bytes = read_init_slice(
            &frame[ETH_HDR_LEN + IPV4_HDR_LEN..ETH_HDR_LEN + IPV4_HDR_LEN + total_payload_len],
        );
        let udp = UdpPacket::new_checked(udp_bytes).ok()?;
        if usize::from(udp.len()) != total_payload_len {
            return None;
        }
        let _ = key;
        let src = SocketAddr::new(IpAddr::V4(first.src_ip), udp.src_port());
        let dst = SocketAddr::new(IpAddr::V4(first.dst_ip), udp.dst_port());
        Some((src, dst))
    }
}

impl FrameFinalizer<Ipv6FirstFragment> for Ipv6FragmentKey {
    type Key = Self;

    #[inline]
    fn header_len() -> usize {
        ETH_HDR_LEN + IPV6_HDR_LEN
    }

    fn finalize_frame(
        frame: &mut [MaybeUninit<u8>],
        key: &Self,
        first: &Ipv6FirstFragment,
        total_payload_len: usize,
    ) -> Option<(SocketAddr, SocketAddr)> {
        let mut eth_buf = [0u8; ETH_HDR_LEN];
        {
            let mut eth = EthernetFrame::new_unchecked(&mut eth_buf);
            EthernetRepr {
                src_addr: first.meta.eth_src,
                dst_addr: first.meta.eth_dst,
                ethertype: EthernetProtocol::Ipv6,
            }
            .emit(&mut eth);
        }
        write_slice_uninit(&mut frame[..ETH_HDR_LEN], &eth_buf);

        let mut ip_buf = [0u8; IPV6_HDR_LEN];
        {
            let mut ip = Ipv6Packet::new_unchecked(&mut ip_buf);
            ip.set_version(6);
            ip.set_payload_len(total_payload_len as u16);
            ip.set_next_header(IpProtocol::Udp);
            ip.set_hop_limit(first.meta.hop_limit);
            ip.set_src_addr(first.src_ip);
            ip.set_dst_addr(first.dst_ip);
        }
        write_slice_uninit(&mut frame[ETH_HDR_LEN..ETH_HDR_LEN + IPV6_HDR_LEN], &ip_buf);

        let udp_bytes = read_init_slice(
            &frame[ETH_HDR_LEN + IPV6_HDR_LEN..ETH_HDR_LEN + IPV6_HDR_LEN + total_payload_len],
        );
        let udp = UdpPacket::new_checked(udp_bytes).ok()?;
        if usize::from(udp.len()) != total_payload_len {
            return None;
        }
        let src = SocketAddr::new(IpAddr::V6(first.src_ip), udp.src_port());
        let dst = SocketAddr::new(IpAddr::V6(first.dst_ip), udp.dst_port());
        let _ = key;
        Some((src, dst))
    }
}

//--------------------------------------------------------------------------------------------------
// Methods
//--------------------------------------------------------------------------------------------------

impl Ipv4UdpFragmentReassembler {
    /// Build an empty IPv4 UDP fragment reassembler.
    pub(crate) fn new() -> Self {
        Self {
            table: ReassemblerTable::new(),
        }
    }

    /// Add an outbound IPv4 UDP fragment and return a complete datagram once ready.
    pub(crate) fn push(&mut self, frame: &[u8]) -> Option<ReassembledUdpDatagram> {
        let now = Instant::now();
        self.table.cleanup_expired_at(now);

        let fragment = parse_ipv4_udp_fragment(frame, now)?;
        self.table.push(fragment)
    }

    /// Drop stale incomplete fragment sets.
    pub(crate) fn cleanup_expired(&mut self) {
        self.table.cleanup_expired_at(Instant::now());
    }

    /// Number of incomplete fragment sets currently buffered.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.table.len()
    }
}

impl Ipv6UdpFragmentReassembler {
    /// Build an empty IPv6 UDP fragment reassembler.
    pub(crate) fn new() -> Self {
        Self {
            table: ReassemblerTable::new(),
        }
    }

    /// Add an outbound IPv6 UDP fragment and return a complete datagram once ready.
    pub(crate) fn push(&mut self, frame: &[u8]) -> Option<ReassembledUdpDatagram> {
        let now = Instant::now();
        self.table.cleanup_expired_at(now);

        let fragment = parse_ipv6_udp_fragment(frame, now)?;
        self.table.push(fragment)
    }

    /// Drop stale incomplete fragment sets.
    pub(crate) fn cleanup_expired(&mut self) {
        self.table.cleanup_expired_at(Instant::now());
    }

    /// Number of incomplete fragment sets currently buffered.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.table.len()
    }
}

impl<K, F, const MAX_PAYLOAD: usize> ReassemblerTable<K, F, MAX_PAYLOAD>
where
    K: FragmentKey + FrameFinalizer<F, Key = K>,
{
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            index: [EMPTY_SLOT; INDEX_TABLE_LEN],
            lru_head: EMPTY_SLOT,
            lru_tail: EMPTY_SLOT,
            earliest_expiry: None,
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    fn cleanup_expired_at(&mut self, now: Instant) {
        let Some(earliest) = self.earliest_expiry else {
            return;
        };
        if now <= earliest {
            return;
        }
        self.evict_expired_slow(now);
    }

    #[cold]
    fn evict_expired_slow(&mut self, now: Instant) {
        let mut idx = 0;
        while idx < self.slots.len() {
            if now.saturating_duration_since(self.slots[idx].created_at) > FRAGMENT_TIMEOUT {
                self.remove_slot(idx);
            } else {
                idx += 1;
            }
        }
        self.recompute_earliest_expiry();
    }

    #[cold]
    fn recompute_earliest_expiry(&mut self) {
        self.earliest_expiry = self
            .slots
            .iter()
            .filter_map(|slot| slot.created_at.checked_add(FRAGMENT_TIMEOUT))
            .min();
    }

    #[inline]
    fn note_created_at(&mut self, created_at: Instant) {
        if let Some(deadline) = created_at.checked_add(FRAGMENT_TIMEOUT) {
            self.earliest_expiry = Some(
                self.earliest_expiry
                    .map_or(deadline, |current| current.min(deadline)),
            );
        }
    }

    fn push(&mut self, fragment: ParsedFragment<'_, K, F>) -> Option<ReassembledUdpDatagram> {
        let key = fragment.key;
        let invalid_fragment = fragment.payload.is_empty()
            || fragment.end > MAX_PAYLOAD
            || (fragment.more_frags && !fragment.payload.len().is_multiple_of(8));

        if invalid_fragment {
            if let Some(idx) = self.find_slot(key) {
                self.remove_slot(idx);
                self.recompute_earliest_expiry();
            }
            return None;
        }

        let idx = if let Some(idx) = self.find_slot(key) {
            self.lru_move_to_back(idx as u8);
            idx
        } else {
            if self.slots.len() >= MAX_FRAGMENT_SETS {
                self.evict_oldest();
            }
            self.insert_slot(key, fragment.received_at)
        };

        match self.slots[idx].push(fragment) {
            FragmentPush::Accepted => {}
            FragmentPush::RejectSet => {
                self.remove_slot(idx);
                self.recompute_earliest_expiry();
                return None;
            }
        }

        if self.slots[idx].is_complete() {
            let result = self.slots[idx].try_take_reassembled();
            self.remove_slot(idx);
            if self.slots.is_empty() {
                self.earliest_expiry = None;
            }
            return result;
        }

        None
    }

    #[inline]
    fn hash_bucket(key: K) -> usize {
        (key.hash_u64() as usize) & (INDEX_TABLE_LEN - 1)
    }

    #[inline]
    fn find_slot(&self, key: K) -> Option<usize> {
        if self.slots.is_empty() {
            return None;
        }
        if self.slots.len() == 1 && self.slots[0].key == key {
            return Some(0);
        }
        let mut pos = Self::hash_bucket(key);
        loop {
            let slot_idx = self.index[pos];
            if slot_idx == EMPTY_SLOT {
                return None;
            }
            if self.slots[slot_idx as usize].key == key {
                return Some(slot_idx as usize);
            }
            pos = (pos + 1) & (INDEX_TABLE_LEN - 1);
        }
    }

    fn insert_slot(&mut self, key: K, now: Instant) -> usize {
        let idx = self.slots.len();
        debug_assert!(idx < MAX_FRAGMENT_SETS);
        let slot = FragmentSlot {
            key,
            created_at: now,
            last_active: now,
            first_fragment: None,
            bitmap: CoverageBitmap::new(),
            frame: Vec::new(),
            fragment_count: 0,
            total_payload_len: None,
            contiguous_blocks: 0,
            lru_prev: self.lru_tail,
            lru_next: EMPTY_SLOT,
        };
        self.slots.push(slot);

        let mut pos = Self::hash_bucket(key);
        while self.index[pos] != EMPTY_SLOT {
            pos = (pos + 1) & (INDEX_TABLE_LEN - 1);
        }
        self.index[pos] = idx as u8;

        self.lru_push_back(idx as u8);
        self.note_created_at(now);
        idx
    }

    fn evict_oldest(&mut self) {
        if self.lru_head == EMPTY_SLOT {
            return;
        }
        self.remove_slot(self.lru_head as usize);
    }

    fn remove_slot(&mut self, idx: usize) {
        let removed_key = self.slots[idx].key;
        let last_idx = self.slots.len() - 1;

        self.index_delete(removed_key);
        self.lru_unlink(idx as u8);

        if idx != last_idx {
            let moved_key = self.slots[last_idx].key;
            self.index_delete(moved_key);
            self.slots.swap_remove(idx);

            let mut pos = Self::hash_bucket(moved_key);
            while self.index[pos] != EMPTY_SLOT {
                pos = (pos + 1) & (INDEX_TABLE_LEN - 1);
            }
            self.index[pos] = idx as u8;

            let moved_prev = self.slots[idx].lru_prev;
            let moved_next = self.slots[idx].lru_next;
            if moved_prev != EMPTY_SLOT {
                self.slots[moved_prev as usize].lru_next = idx as u8;
            } else {
                self.lru_head = idx as u8;
            }
            if moved_next != EMPTY_SLOT {
                self.slots[moved_next as usize].lru_prev = idx as u8;
            } else {
                self.lru_tail = idx as u8;
            }
        } else {
            self.slots.pop();
        }
    }

    /// Delete `key` from the linear-probing index table using Knuth's backward-shift deletion
    /// so no tombstones ever accumulate.
    fn index_delete(&mut self, key: K) {
        let mut pos = Self::hash_bucket(key);
        loop {
            let slot_idx = self.index[pos];
            if slot_idx == EMPTY_SLOT {
                return;
            }
            if self.slots[slot_idx as usize].key == key {
                self.index[pos] = EMPTY_SLOT;
                let mut hole = pos;
                let mut cur = (hole + 1) & (INDEX_TABLE_LEN - 1);
                while self.index[cur] != EMPTY_SLOT {
                    let home = Self::hash_bucket(self.slots[self.index[cur] as usize].key);
                    let dist_hole = hole.wrapping_sub(home) & (INDEX_TABLE_LEN - 1);
                    let dist_cur = cur.wrapping_sub(home) & (INDEX_TABLE_LEN - 1);
                    if dist_hole < dist_cur {
                        self.index[hole] = self.index[cur];
                        self.index[cur] = EMPTY_SLOT;
                        hole = cur;
                    }
                    cur = (cur + 1) & (INDEX_TABLE_LEN - 1);
                }
                return;
            }
            pos = (pos + 1) & (INDEX_TABLE_LEN - 1);
        }
    }

    fn lru_push_back(&mut self, idx: u8) {
        if self.lru_tail == EMPTY_SLOT {
            self.lru_head = idx;
            self.lru_tail = idx;
        } else {
            let tail = self.lru_tail;
            self.slots[tail as usize].lru_next = idx;
            self.slots[idx as usize].lru_prev = tail;
            self.slots[idx as usize].lru_next = EMPTY_SLOT;
            self.lru_tail = idx;
        }
    }

    fn lru_move_to_back(&mut self, idx: u8) {
        if idx == self.lru_tail {
            return;
        }
        self.lru_unlink(idx);
        self.lru_push_back(idx);
    }

    fn lru_unlink(&mut self, idx: u8) {
        let prev = self.slots[idx as usize].lru_prev;
        let next = self.slots[idx as usize].lru_next;
        if prev != EMPTY_SLOT {
            self.slots[prev as usize].lru_next = next;
        } else {
            self.lru_head = next;
        }
        if next != EMPTY_SLOT {
            self.slots[next as usize].lru_prev = prev;
        } else {
            self.lru_tail = prev;
        }
    }
}

impl<K: FragmentKey, F, const MAX_PAYLOAD: usize> FragmentSlot<K, F, MAX_PAYLOAD>
where
    K: FrameFinalizer<F, Key = K>,
{
    fn push(&mut self, fragment: ParsedFragment<'_, K, F>) -> FragmentPush {
        self.last_active = fragment.received_at;

        if self.fragment_count as usize >= MAX_FRAGMENTS_PER_SET
            || fragment.payload.is_empty()
            || fragment.end > MAX_PAYLOAD
        {
            return FragmentPush::RejectSet;
        }

        if fragment.more_frags && !fragment.payload.len().is_multiple_of(8) {
            return FragmentPush::RejectSet;
        }

        // All RFC 791/8200 fragment offsets are 8-byte aligned.
        debug_assert!(fragment.offset.is_multiple_of(8));
        let start_block = fragment.offset / 8;
        let end_block = fragment.end.div_ceil(8);

        // Check overlap before mutating any state so a rejected set drops cleanly.
        if self.bitmap.overlaps_range(start_block, end_block) {
            return FragmentPush::RejectSet;
        }

        if self
            .total_payload_len
            .is_some_and(|total| fragment.end > total)
        {
            return FragmentPush::RejectSet;
        }

        if !fragment.more_frags
            && self
                .total_payload_len
                .replace(fragment.end)
                .is_some_and(|len| len != fragment.end)
        {
            return FragmentPush::RejectSet;
        }

        if fragment.offset == 0
            && (fragment.payload.len() < UDP_HDR_LEN || self.first_fragment.is_some())
        {
            return FragmentPush::RejectSet;
        }

        // Commit: mark coverage bitmap, write directly into the final frame buffer, update state.
        self.bitmap.set_range(start_block, end_block);
        self.fragment_count += 1;

        let hdr_len = K::header_len();
        let frame_end = hdr_len + fragment.end;
        if self.frame.len() < frame_end {
            if self.frame.capacity() < frame_end {
                let cap_target = self
                    .frame
                    .capacity()
                    .saturating_mul(2)
                    .max(if self.frame.capacity() == 0 {
                        INITIAL_FRAME_CAP_FLOOR
                    } else {
                        4224
                    })
                    .max(frame_end)
                    .min(hdr_len + MAX_PAYLOAD);
                self.frame
                    .reserve_exact(cap_target.max(frame_end) - self.frame.len());
            }
            self.frame.resize_with(frame_end, MaybeUninit::uninit);
        }
        write_slice_uninit(
            &mut self.frame[hdr_len + fragment.offset..hdr_len + fragment.end],
            fragment.payload,
        );

        if start_block <= self.contiguous_blocks && self.contiguous_blocks < end_block {
            let mut next = end_block;
            while next < (MAX_PAYLOAD.div_ceil(8)) && self.bitmap.has_block(next) {
                next += 1;
            }
            self.contiguous_blocks = next;
        }

        if fragment.offset == 0 {
            self.first_fragment = Some(fragment.first);
        }

        FragmentPush::Accepted
    }

    #[inline]
    fn is_complete(&self) -> bool {
        let Some(total) = self.total_payload_len else {
            return false;
        };
        self.first_fragment.is_some() && self.contiguous_blocks >= total.div_ceil(8)
    }

    fn try_take_reassembled(&mut self) -> Option<ReassembledUdpDatagram> {
        let total = self.total_payload_len?;
        let first = self.first_fragment.as_ref()?;
        let total_frame_len = K::header_len() + total;
        if self.frame.len() < total_frame_len {
            return None;
        }
        self.frame.truncate(total_frame_len);

        let (src, dst) = K::finalize_frame(&mut self.frame, &self.key, first, total)?;
        let frame = vec_maybe_uninit_into_u8(std::mem::take(&mut self.frame));
        Some(ReassembledUdpDatagram { frame, src, dst })
    }
}

impl CoverageBitmap {
    #[inline]
    fn new() -> Self {
        Self::Small {
            words: [const { MaybeUninit::uninit() }; SMALL_BITMAP_WORDS],
            init_words: 0,
        }
    }

    #[inline]
    fn words_slice(&self) -> &[MaybeUninit<u64>] {
        match self {
            Self::Small { words, .. } => words,
            Self::Large { words } => words.as_slice(),
        }
    }

    #[inline]
    fn init_words(&self) -> usize {
        match self {
            Self::Small { init_words, .. } => usize::from(*init_words),
            Self::Large { words } => words.len(),
        }
    }

    #[inline]
    fn word_is_set(&self, word_idx: usize) -> u64 {
        if word_idx >= self.init_words() {
            0
        } else {
            // SAFETY: Indices `< init_words` (or `< words.len()` for `Large`) are initialized.
            unsafe { self.words_slice()[word_idx].assume_init() }
        }
    }

    #[inline]
    fn overlaps_range(&self, start_block: usize, end_block: usize) -> bool {
        let start_word = start_block / 64;
        let init = self.init_words();
        if start_word >= init {
            return false;
        }
        let last_word = (end_block - 1) / 64;
        let start_bit = start_block & 63;
        let end_bit = end_block & 63;

        if start_word == last_word {
            let end_mask = if end_bit == 0 {
                u64::MAX
            } else {
                (1u64 << end_bit) - 1
            };
            let mask = end_mask & (u64::MAX << start_bit);
            return (self.word_is_set(start_word) & mask) != 0;
        }

        if (self.word_is_set(start_word) & (u64::MAX << start_bit)) != 0 {
            return true;
        }
        let middle_end = last_word.min(init);
        for word_idx in start_word + 1..middle_end {
            if self.word_is_set(word_idx) != 0 {
                return true;
            }
        }
        if last_word >= init {
            return false;
        }
        let end_mask = if end_bit == 0 {
            u64::MAX
        } else {
            (1u64 << end_bit) - 1
        };
        (self.word_is_set(last_word) & end_mask) != 0
    }

    #[inline]
    fn set_range(&mut self, start_block: usize, end_block: usize) {
        let start_word = start_block / 64;
        let last_word = (end_block - 1) / 64;
        let start_bit = start_block & 63;
        let end_bit = end_block & 63;

        // Fast path: single-word update inside already-initialized inline bitmap (no memset).
        if start_word == last_word && last_word < self.init_words() {
            let end_mask = if end_bit == 0 {
                u64::MAX
            } else {
                (1u64 << end_bit) - 1
            };
            let mask = end_mask & (u64::MAX << start_bit);
            // SAFETY: `last_word < self.init_words()` guarantees this word is initialized.
            unsafe {
                *self.words_mut_slice()[start_word].assume_init_mut() |= mask;
            }
            return;
        }

        self.ensure_initialized(needed_words_from_last(last_word));
        let words = self.words_mut_slice();

        if start_word == last_word {
            let end_mask = if end_bit == 0 {
                u64::MAX
            } else {
                (1u64 << end_bit) - 1
            };
            // SAFETY: `ensure_initialized` initialized every word through `last_word`.
            unsafe {
                *words[start_word].assume_init_mut() |= end_mask & (u64::MAX << start_bit);
            }
            return;
        }

        // SAFETY: `ensure_initialized` initialized every word through `last_word`.
        unsafe {
            *words[start_word].assume_init_mut() |= u64::MAX << start_bit;
            for word in &mut words[start_word + 1..last_word] {
                word.write(u64::MAX);
            }
            let end_mask = if end_bit == 0 {
                u64::MAX
            } else {
                (1u64 << end_bit) - 1
            };
            *words[last_word].assume_init_mut() |= end_mask;
        }
    }

    #[inline]
    fn has_block(&self, block: usize) -> bool {
        debug_assert!(block < MAX_BITMAP_BLOCKS);
        let word = block / 64;
        (self.word_is_set(word) & (1u64 << (block & 63))) != 0
    }

    #[inline]
    fn words_mut_slice(&mut self) -> &mut [MaybeUninit<u64>] {
        match self {
            Self::Small { words, .. } => words,
            Self::Large { words } => words.as_mut_slice(),
        }
    }

    #[cold]
    fn ensure_initialized(&mut self, needed_words: usize) {
        match self {
            Self::Small { words, init_words } => {
                let cur = usize::from(*init_words);
                if needed_words <= SMALL_BITMAP_WORDS {
                    if needed_words > cur {
                        for word in &mut words[cur..needed_words] {
                            word.write(0);
                        }
                        *init_words = needed_words as u8;
                    }
                } else {
                    let cap = needed_words.next_power_of_two().min(MAX_BITMAP_WORDS);
                    let mut large = Vec::with_capacity(cap);
                    large.extend_from_slice(&words[..cur]);
                    large.resize_with(needed_words, || MaybeUninit::new(0));
                    *self = Self::Large { words: large };
                }
            }
            Self::Large { words } => {
                if needed_words > words.len() {
                    let cap = needed_words.next_power_of_two().min(MAX_BITMAP_WORDS);
                    if cap > words.capacity() {
                        words.reserve_exact(cap - words.len());
                    }
                    words.resize_with(needed_words, || MaybeUninit::new(0));
                }
            }
        }
    }
}

#[inline]
fn needed_words_from_last(last_word: usize) -> usize {
    last_word + 1
}

//--------------------------------------------------------------------------------------------------
// Functions
//--------------------------------------------------------------------------------------------------

/// Copy initialized bytes into a `MaybeUninit<u8>` slice without creating references to
/// uninitialized bytes.
#[inline]
fn write_slice_uninit(dst: &mut [MaybeUninit<u8>], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    // SAFETY: `MaybeUninit<u8>` has the same layout as `u8` and `copy_nonoverlapping` writes
    // raw bytes without creating shared/mutable references to uninitialized `u8` values.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len());
    }
}

/// Read a slice whose every byte has already been initialized via `write_slice_uninit`.
#[inline]
fn read_init_slice(src: &[MaybeUninit<u8>]) -> &[u8] {
    // SAFETY: Caller guarantees every element in `src` has been initialized (all 8-byte blocks
    // covering `0..total_payload_len` are present in `CoverageBitmap`, and `total_payload_len >= 8`).
    unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), src.len()) }
}

/// Convert a fully initialized `Vec<MaybeUninit<u8>>` into `Vec<u8>` without copying or
/// reallocating.
#[inline]
fn vec_maybe_uninit_into_u8(mut buf: Vec<MaybeUninit<u8>>) -> Vec<u8> {
    let ptr = buf.as_mut_ptr().cast::<u8>();
    let len = buf.len();
    let cap = buf.capacity();
    std::mem::forget(buf);
    // SAFETY: Every element in `0..len` has been initialized (header bytes written in
    // `finalize_frame` and every payload byte in `0..total_payload_len` proven covered by
    // `CoverageBitmap`), and `MaybeUninit<u8>` has identical layout to `u8`.
    unsafe { Vec::from_raw_parts(ptr, len, cap) }
}

/// Return true when an IPv4 packet is a UDP fragment handled by this reassembler.
#[inline]
pub(crate) fn is_ipv4_udp_fragment(packet: &Ipv4Packet<&[u8]>) -> bool {
    packet.next_header() == IpProtocol::Udp && (packet.more_frags() || packet.frag_offset() != 0)
}

/// Return true when an IPv6 packet is a UDP fragment handled by this reassembler.
#[inline]
pub(crate) fn is_ipv6_udp_fragment(packet: &Ipv6Packet<&[u8]>) -> bool {
    let Some(fragment) = parse_ipv6_fragment_info(packet) else {
        return false;
    };

    fragment.header.next_header == IpProtocol::Udp
}

/// Return true when an IPv6 packet contains a Fragment header.
#[inline]
pub(crate) fn is_ipv6_fragment(packet: &Ipv6Packet<&[u8]>) -> bool {
    parse_ipv6_fragment_info(packet).is_some()
}

/// Parse a guest Ethernet frame as one IPv4 UDP fragment without allocating.
#[inline]
fn parse_ipv4_udp_fragment<'a>(
    frame: &'a [u8],
    received_at: Instant,
) -> Option<ParsedFragment<'a, Ipv4FragmentKey, Ipv4FirstFragment>> {
    let eth = EthernetFrame::new_checked(frame).ok()?;
    if eth.ethertype() != EthernetProtocol::Ipv4 {
        return None;
    }

    let ipv4 = Ipv4Packet::new_checked(eth.payload()).ok()?;
    if !is_ipv4_udp_fragment(&ipv4) {
        return None;
    }

    let offset = usize::from(ipv4.frag_offset());
    let payload = ipv4.payload();
    let end = offset.checked_add(payload.len())?;
    let src_ip = ipv4.src_addr();
    let dst_ip = ipv4.dst_addr();
    let ident = ipv4.ident();

    Some(ParsedFragment {
        key: Ipv4FragmentKey {
            src: src_ip,
            dst: dst_ip,
            ident,
        },
        first: Ipv4FirstFragment {
            meta: FirstFragmentMeta {
                eth_src: eth.src_addr(),
                eth_dst: eth.dst_addr(),
                hop_limit: ipv4.hop_limit(),
            },
            src_ip,
            dst_ip,
            ident,
        },
        offset,
        end,
        more_frags: ipv4.more_frags(),
        payload,
        received_at,
    })
}

/// Parse a guest Ethernet frame as one directly-fragmented IPv6 UDP datagram piece without
/// allocating.
#[inline]
fn parse_ipv6_udp_fragment<'a>(
    frame: &'a [u8],
    received_at: Instant,
) -> Option<ParsedFragment<'a, Ipv6FragmentKey, Ipv6FirstFragment>> {
    let eth = EthernetFrame::new_checked(frame).ok()?;
    if eth.ethertype() != EthernetProtocol::Ipv6 {
        return None;
    }

    let ipv6 = Ipv6Packet::new_checked(eth.payload()).ok()?;
    let fragment = parse_ipv6_fragment_info(&ipv6)?;
    if fragment.header.next_header != IpProtocol::Udp {
        return None;
    }

    let payload = ipv6.payload();
    let fragment_payload = payload.get(fragment.payload_offset..)?;
    let end = fragment.header.offset.checked_add(fragment_payload.len())?;
    let src_ip = ipv6.src_addr();
    let dst_ip = ipv6.dst_addr();

    Some(ParsedFragment {
        key: Ipv6FragmentKey {
            src: src_ip,
            dst: dst_ip,
            ident: fragment.header.ident,
        },
        first: Ipv6FirstFragment {
            meta: FirstFragmentMeta {
                eth_src: eth.src_addr(),
                eth_dst: eth.dst_addr(),
                hop_limit: ipv6.hop_limit(),
            },
            src_ip,
            dst_ip,
        },
        offset: fragment.header.offset,
        end,
        more_frags: fragment.header.more_frags,
        payload: fragment_payload,
        received_at,
    })
}

/// Parse the supported IPv6 path to a Fragment header.
#[inline]
fn parse_ipv6_fragment_info(packet: &Ipv6Packet<&[u8]>) -> Option<Ipv6FragmentInfo> {
    let mut next_header = packet.next_header();
    if next_header != IpProtocol::Ipv6Frag && !is_ipv6_pre_fragment_extension(next_header) {
        return None;
    }

    let payload = packet.payload();
    let mut offset = 0usize;

    for _ in 0..=MAX_IPV6_EXTENSION_HEADERS {
        if next_header == IpProtocol::Ipv6Frag {
            let header_end = offset.checked_add(IPV6_FRAGMENT_HDR_LEN)?;
            let header_bytes = payload.get(offset..header_end)?;
            let header = Ipv6FragmentHeader::parse(header_bytes)?;
            return Some(Ipv6FragmentInfo {
                header,
                payload_offset: header_end,
            });
        }

        if !is_ipv6_pre_fragment_extension(next_header) {
            return None;
        }

        let current_header = next_header;
        let extension = payload.get(offset..)?;
        if extension.len() < 2 {
            return None;
        }

        next_header = IpProtocol::from(extension[0]);
        let extension_len = ipv6_extension_header_len(current_header, extension)?;
        offset = offset.checked_add(extension_len)?;
    }

    None
}

/// Return true for extension headers this relay can safely skip before Fragment.
#[inline]
fn is_ipv6_pre_fragment_extension(protocol: IpProtocol) -> bool {
    matches!(
        protocol,
        IpProtocol::HopByHop | IpProtocol::Ipv6Route | IpProtocol::IpSecAh | IpProtocol::Ipv6Opts
    )
}

/// Return the byte length of a supported IPv6 extension header.
fn ipv6_extension_header_len(protocol: IpProtocol, bytes: &[u8]) -> Option<usize> {
    let payload_len = usize::from(*bytes.get(1)?);
    let len = match protocol {
        // AH's length unit is 32-bit words, not the 8-octet Hdr Ext Len used
        // by Hop-by-Hop, Routing, and Destination Options.
        IpProtocol::IpSecAh => payload_len.checked_add(2)?.checked_mul(4)?,
        _ => payload_len.checked_add(1)?.checked_mul(8)?,
    };
    (len <= bytes.len()).then_some(len)
}

impl Ipv6FragmentHeader {
    /// Parse the full 8-byte IPv6 Fragment extension header.
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < IPV6_FRAGMENT_HDR_LEN {
            return None;
        }

        let raw = u16::from_be_bytes([bytes[2], bytes[3]]);
        if bytes[1] != 0 || raw & 0x0006 != 0 {
            return None;
        }

        let offset_units = raw >> 3;
        Some(Self {
            next_header: IpProtocol::from(bytes[0]),
            offset: usize::from(offset_units) * 8,
            more_frags: raw & 0x0001 != 0,
            ident: u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        })
    }
}

//--------------------------------------------------------------------------------------------------
// Tests
//--------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use smoltcp::wire::{EthernetAddress, UdpPacket};

    fn build_fragment(ident: u16, offset: usize, more_frags: bool, payload: &[u8]) -> Vec<u8> {
        let mut frame = vec![0u8; ETH_HDR_LEN + IPV4_HDR_LEN + payload.len()];

        {
            let mut eth = EthernetFrame::new_unchecked(&mut frame);
            EthernetRepr {
                src_addr: EthernetAddress([0x02, 0, 0, 0, 0, 2]),
                dst_addr: EthernetAddress([0x02, 0, 0, 0, 0, 1]),
                ethertype: EthernetProtocol::Ipv4,
            }
            .emit(&mut eth);
        }

        {
            let mut ip = Ipv4Packet::new_unchecked(&mut frame[ETH_HDR_LEN..]);
            ip.set_version(4);
            ip.set_header_len(IPV4_HDR_LEN as u8);
            ip.set_total_len((IPV4_HDR_LEN + payload.len()) as u16);
            ip.set_ident(ident);
            ip.clear_flags();
            ip.set_more_frags(more_frags);
            ip.set_frag_offset(offset as u16);
            ip.set_hop_limit(64);
            ip.set_next_header(IpProtocol::Udp);
            ip.set_src_addr(Ipv4Addr::new(100, 96, 0, 2));
            ip.set_dst_addr(Ipv4Addr::new(203, 0, 113, 10));
            ip.payload_mut().copy_from_slice(payload);
            ip.fill_checksum();
        }

        frame
    }

    fn build_ipv6_fragment(ident: u32, offset: usize, more_frags: bool, payload: &[u8]) -> Vec<u8> {
        let mut frame =
            vec![0u8; ETH_HDR_LEN + IPV6_HDR_LEN + IPV6_FRAGMENT_HDR_LEN + payload.len()];

        {
            let mut eth = EthernetFrame::new_unchecked(&mut frame);
            EthernetRepr {
                src_addr: EthernetAddress([0x02, 0, 0, 0, 0, 2]),
                dst_addr: EthernetAddress([0x02, 0, 0, 0, 0, 1]),
                ethertype: EthernetProtocol::Ipv6,
            }
            .emit(&mut eth);
        }

        {
            let mut ip = Ipv6Packet::new_unchecked(&mut frame[ETH_HDR_LEN..]);
            ip.set_version(6);
            ip.set_payload_len((IPV6_FRAGMENT_HDR_LEN + payload.len()) as u16);
            ip.set_next_header(IpProtocol::Ipv6Frag);
            ip.set_hop_limit(64);
            ip.set_src_addr("fd42:6d73:62::2".parse::<Ipv6Addr>().unwrap());
            ip.set_dst_addr("2001:db8::10".parse::<Ipv6Addr>().unwrap());
        }

        let fragment = &mut frame[ETH_HDR_LEN + IPV6_HDR_LEN..][..IPV6_FRAGMENT_HDR_LEN];
        fragment[0] = IpProtocol::Udp.into();
        let offset_units = (offset / 8) as u16;
        let raw = (offset_units << 3) | u16::from(more_frags);
        fragment[2..4].copy_from_slice(&raw.to_be_bytes());
        fragment[4..8].copy_from_slice(&ident.to_be_bytes());
        frame[ETH_HDR_LEN + IPV6_HDR_LEN + IPV6_FRAGMENT_HDR_LEN..].copy_from_slice(payload);

        frame
    }

    fn build_ipv6_fragment_after_hop_by_hop(
        ident: u32,
        offset: usize,
        more_frags: bool,
        payload: &[u8],
    ) -> Vec<u8> {
        const HOP_BY_HOP_HDR_LEN: usize = 8;

        let mut frame = vec![
            0u8;
            ETH_HDR_LEN
                + IPV6_HDR_LEN
                + HOP_BY_HOP_HDR_LEN
                + IPV6_FRAGMENT_HDR_LEN
                + payload.len()
        ];

        {
            let mut eth = EthernetFrame::new_unchecked(&mut frame);
            EthernetRepr {
                src_addr: EthernetAddress([0x02, 0, 0, 0, 0, 2]),
                dst_addr: EthernetAddress([0x02, 0, 0, 0, 0, 1]),
                ethertype: EthernetProtocol::Ipv6,
            }
            .emit(&mut eth);
        }

        {
            let mut ip = Ipv6Packet::new_unchecked(&mut frame[ETH_HDR_LEN..]);
            ip.set_version(6);
            ip.set_payload_len((HOP_BY_HOP_HDR_LEN + IPV6_FRAGMENT_HDR_LEN + payload.len()) as u16);
            ip.set_next_header(IpProtocol::HopByHop);
            ip.set_hop_limit(64);
            ip.set_src_addr("fd42:6d73:62::2".parse::<Ipv6Addr>().unwrap());
            ip.set_dst_addr("2001:db8::10".parse::<Ipv6Addr>().unwrap());
        }

        let hop_by_hop = &mut frame[ETH_HDR_LEN + IPV6_HDR_LEN..][..HOP_BY_HOP_HDR_LEN];
        hop_by_hop[0] = IpProtocol::Ipv6Frag.into();
        hop_by_hop[1] = 0; // 8-byte extension header.

        let fragment_start = ETH_HDR_LEN + IPV6_HDR_LEN + HOP_BY_HOP_HDR_LEN;
        let fragment = &mut frame[fragment_start..][..IPV6_FRAGMENT_HDR_LEN];
        fragment[0] = IpProtocol::Udp.into();
        let offset_units = (offset / 8) as u16;
        let raw = (offset_units << 3) | u16::from(more_frags);
        fragment[2..4].copy_from_slice(&raw.to_be_bytes());
        fragment[4..8].copy_from_slice(&ident.to_be_bytes());
        frame[fragment_start + IPV6_FRAGMENT_HDR_LEN..].copy_from_slice(payload);

        frame
    }

    fn udp_payload(payload: &[u8]) -> Vec<u8> {
        let mut udp = vec![0u8; UDP_HDR_LEN + payload.len()];
        let mut packet = UdpPacket::new_unchecked(&mut udp);
        packet.set_src_port(12345);
        packet.set_dst_port(9999);
        packet.set_len((UDP_HDR_LEN + payload.len()) as u16);
        packet.set_checksum(0);
        packet.payload_mut().copy_from_slice(payload);
        udp
    }

    #[test]
    fn reassembles_two_ipv4_udp_fragments() {
        let full_payload = udp_payload(&[b'x'; 24]);
        let first = build_fragment(7, 0, true, &full_payload[..16]);
        let second = build_fragment(7, 16, false, &full_payload[16..]);

        let mut reassembler = Ipv4UdpFragmentReassembler::new();
        assert!(reassembler.push(&first).is_none());
        let datagram = reassembler.push(&second).expect("complete datagram");

        assert_eq!(
            datagram.src,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::new(100, 96, 0, 2)), 12345)
        );
        assert_eq!(
            datagram.dst,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::new(203, 0, 113, 10)), 9999)
        );

        let eth = EthernetFrame::new_checked(datagram.frame.as_slice()).unwrap();
        let ip = Ipv4Packet::new_checked(eth.payload()).unwrap();
        assert!(!ip.more_frags());
        assert_eq!(ip.frag_offset(), 0);
        assert_eq!(ip.dscp(), 0);
        assert_eq!(ip.ecn(), 0);
        assert!(ip.verify_checksum());

        let udp = UdpPacket::new_checked(ip.payload()).unwrap();
        assert_eq!(udp.payload(), &[b'x'; 24]);
        assert_eq!(reassembler.len(), 0);
    }

    #[test]
    fn rejects_overlapping_fragments() {
        let full_payload = udp_payload(&[b'x'; 24]);
        let first = build_fragment(7, 0, true, &full_payload[..16]);
        let overlap = build_fragment(7, 8, false, &full_payload[8..]);

        let mut reassembler = Ipv4UdpFragmentReassembler::new();
        assert!(reassembler.push(&first).is_none());
        assert!(reassembler.push(&overlap).is_none());
        assert_eq!(reassembler.len(), 0);
    }

    #[test]
    fn waits_for_missing_middle_fragment() {
        let full_payload = udp_payload(&[b'x'; 32]);
        let first = build_fragment(7, 0, true, &full_payload[..16]);
        let last = build_fragment(7, 24, false, &full_payload[24..]);

        let mut reassembler = Ipv4UdpFragmentReassembler::new();
        assert!(reassembler.push(&first).is_none());
        assert!(reassembler.push(&last).is_none());
        assert_eq!(reassembler.len(), 1);
    }

    #[test]
    fn reassembles_two_ipv6_udp_fragments() {
        let full_payload = udp_payload(&[b'x'; 24]);
        let first = build_ipv6_fragment(7, 0, true, &full_payload[..16]);
        let second = build_ipv6_fragment(7, 16, false, &full_payload[16..]);

        let mut reassembler = Ipv6UdpFragmentReassembler::new();
        assert!(reassembler.push(&first).is_none());
        let datagram = reassembler.push(&second).expect("complete datagram");

        assert_eq!(
            datagram.src,
            SocketAddr::new(IpAddr::V6("fd42:6d73:62::2".parse().unwrap()), 12345)
        );
        assert_eq!(
            datagram.dst,
            SocketAddr::new(IpAddr::V6("2001:db8::10".parse().unwrap()), 9999)
        );

        let eth = EthernetFrame::new_checked(datagram.frame.as_slice()).unwrap();
        assert_eq!(eth.ethertype(), EthernetProtocol::Ipv6);
        let ip = Ipv6Packet::new_checked(eth.payload()).unwrap();
        assert_eq!(ip.next_header(), IpProtocol::Udp);

        let udp = UdpPacket::new_checked(ip.payload()).unwrap();
        assert_eq!(udp.payload(), &[b'x'; 24]);
        assert_eq!(reassembler.len(), 0);
    }

    #[test]
    fn reassembles_ipv6_udp_fragment_after_hop_by_hop_header() {
        let full_payload = udp_payload(&[b'x'; 24]);
        let first = build_ipv6_fragment_after_hop_by_hop(7, 0, true, &full_payload[..16]);
        let second = build_ipv6_fragment_after_hop_by_hop(7, 16, false, &full_payload[16..]);

        let mut reassembler = Ipv6UdpFragmentReassembler::new();
        assert!(reassembler.push(&first).is_none());
        let datagram = reassembler.push(&second).expect("complete datagram");

        let eth = EthernetFrame::new_checked(datagram.frame.as_slice()).unwrap();
        assert_eq!(eth.ethertype(), EthernetProtocol::Ipv6);
        let ip = Ipv6Packet::new_checked(eth.payload()).unwrap();
        assert_eq!(ip.next_header(), IpProtocol::Udp);

        let udp = UdpPacket::new_checked(ip.payload()).unwrap();
        assert_eq!(udp.payload(), &[b'x'; 24]);
        assert_eq!(reassembler.len(), 0);
    }

    #[test]
    fn rejects_overlapping_ipv6_fragments() {
        let full_payload = udp_payload(&[b'x'; 24]);
        let first = build_ipv6_fragment(7, 0, true, &full_payload[..16]);
        let overlap = build_ipv6_fragment(7, 8, false, &full_payload[8..]);

        let mut reassembler = Ipv6UdpFragmentReassembler::new();
        assert!(reassembler.push(&first).is_none());
        assert!(reassembler.push(&overlap).is_none());
        assert_eq!(reassembler.len(), 0);
    }

    #[test]
    fn rejects_ipv6_fragment_reserved_bits() {
        let full_payload = udp_payload(&[b'x'; 8]);
        let mut fragment = build_ipv6_fragment(7, 0, false, &full_payload);
        fragment[ETH_HDR_LEN + IPV6_HDR_LEN + 1] = 1;

        let mut reassembler = Ipv6UdpFragmentReassembler::new();
        assert!(reassembler.push(&fragment).is_none());
        assert_eq!(reassembler.len(), 0);
    }

    #[test]
    fn cleanup_expires_sets_by_absolute_lifetime() {
        let full_payload = udp_payload(&[b'x'; 24]);
        let first = build_fragment(7, 0, true, &full_payload[..16]);

        let mut reassembler = Ipv4UdpFragmentReassembler::new();
        assert!(reassembler.push(&first).is_none());
        let idx = reassembler
            .table
            .find_slot(Ipv4FragmentKey {
                src: Ipv4Addr::new(100, 96, 0, 2),
                dst: Ipv4Addr::new(203, 0, 113, 10),
                ident: 7,
            })
            .unwrap();
        reassembler.table.slots[idx].created_at =
            Instant::now() - FRAGMENT_TIMEOUT - Duration::from_secs(1);
        reassembler.table.slots[idx].last_active = Instant::now();
        reassembler.table.recompute_earliest_expiry();

        reassembler.cleanup_expired();
        assert_eq!(reassembler.len(), 0);
    }

    #[test]
    fn reassembles_large_out_of_order_datagram_across_bitmap_words() {
        let body: Vec<u8> = (0..64_000u32)
            .map(|i| (i.wrapping_mul(31) & 0xff) as u8)
            .collect();
        let full_payload = udp_payload(&body);

        let mut pieces = Vec::new();
        let mut offset = 0usize;
        while offset < full_payload.len() {
            let end = (offset + 1480).min(full_payload.len());
            let more = end < full_payload.len();
            pieces.push(build_fragment(99, offset, more, &full_payload[offset..end]));
            offset = end;
        }

        // Reverse arrival order exercises contiguous_blocks catch-up and partial final 8-byte block.
        let mut reassembler = Ipv4UdpFragmentReassembler::new();
        let mut result = None;
        for piece in pieces.iter().rev() {
            result = reassembler.push(piece);
        }
        let datagram = result.expect("large reverse-order datagram should reassemble");
        let eth = EthernetFrame::new_checked(datagram.frame.as_slice()).unwrap();
        let ip = Ipv4Packet::new_checked(eth.payload()).unwrap();
        assert!(ip.verify_checksum());
        let udp = UdpPacket::new_checked(ip.payload()).unwrap();
        assert_eq!(udp.payload(), body.as_slice());
        assert_eq!(reassembler.len(), 0);
    }

    #[test]
    fn evicts_least_recently_active_set_when_at_capacity() {
        let payload = udp_payload(&[b'a'; 24]);
        let mut reassembler = Ipv4UdpFragmentReassembler::new();

        for ident in 0..MAX_FRAGMENT_SETS as u16 {
            let first = build_fragment(ident, 0, true, &payload[..16]);
            assert!(reassembler.push(&first).is_none());
        }
        assert_eq!(reassembler.len(), MAX_FRAGMENT_SETS);

        // Touch ident 0 so ident 1 becomes the least recently active set.
        let second_zero = build_fragment(0, 16, false, &payload[16..]);
        assert!(reassembler.push(&second_zero).is_some());
        let first_zero_again = build_fragment(0, 0, true, &payload[..16]);
        assert!(reassembler.push(&first_zero_again).is_none());
        assert_eq!(reassembler.len(), MAX_FRAGMENT_SETS);

        // Inserting a new set evicts ident 1, keeping ident 0 alive.
        let fresh = build_fragment(1000, 0, true, &payload[..16]);
        assert!(reassembler.push(&fresh).is_none());
        assert_eq!(reassembler.len(), MAX_FRAGMENT_SETS);
        assert!(
            reassembler
                .table
                .find_slot(Ipv4FragmentKey {
                    src: Ipv4Addr::new(100, 96, 0, 2),
                    dst: Ipv4Addr::new(203, 0, 113, 10),
                    ident: 1,
                })
                .is_none()
        );
        assert!(
            reassembler
                .table
                .find_slot(Ipv4FragmentKey {
                    src: Ipv4Addr::new(100, 96, 0, 2),
                    dst: Ipv4Addr::new(203, 0, 113, 10),
                    ident: 0,
                })
                .is_some()
        );
    }

    #[test]
    fn rejects_conflicting_final_lengths_and_excess_fragments() {
        let payload = udp_payload(&[b'z'; 64]);
        let mut reassembler = Ipv4UdpFragmentReassembler::new();

        let tail_a = build_fragment(5, 24, false, &payload[24..40]);
        let tail_b = build_fragment(5, 24, false, &payload[24..32]);
        assert!(reassembler.push(&tail_a).is_none());
        assert!(reassembler.push(&tail_b).is_none());
        assert_eq!(reassembler.len(), 0);

        // Exceeding MAX_FRAGMENTS_PER_SET rejects and removes the set.
        let small_payload = udp_payload(&[b'y'; MAX_FRAGMENTS_PER_SET * 8]);
        for i in 0..MAX_FRAGMENTS_PER_SET {
            let off = i * 8;
            let more = off + 8 < small_payload.len();
            assert!(
                reassembler
                    .push(&build_fragment(6, off, more, &small_payload[off..off + 8]))
                    .is_none()
            );
        }
        // Final fragment pushing count past MAX_FRAGMENTS_PER_SET rejects the entire set.
        let extra = build_fragment(6, MAX_FRAGMENTS_PER_SET * 8, false, &[0u8; 8]);
        assert!(reassembler.push(&extra).is_none());
        assert_eq!(reassembler.len(), 0);
    }

    #[test]
    fn interleaved_concurrent_sets_preserve_isolation_and_reclaim_all_slots() {
        let mut reassembler = Ipv4UdpFragmentReassembler::new();
        let mut expected = Vec::new();
        let mut batches = Vec::new();

        for ident in 0..MAX_FRAGMENT_SETS as u16 {
            let body = vec![(ident & 0x7f) as u8; 16 + (ident as usize % 5) * 3];
            let full = udp_payload(&body);
            let f0 = build_fragment(ident, 0, true, &full[..16]);
            let f1 = build_fragment(ident, 16, false, &full[16..]);
            expected.push(body);
            batches.push((f0, f1));
        }

        for (f0, _) in &batches {
            assert!(reassembler.push(f0).is_none());
        }
        assert_eq!(reassembler.len(), MAX_FRAGMENT_SETS);

        for (idx, (_, f1)) in batches.iter().enumerate() {
            let datagram = reassembler.push(f1).expect("second fragment completes set");
            let eth = EthernetFrame::new_checked(datagram.frame.as_slice()).unwrap();
            let ip = Ipv4Packet::new_checked(eth.payload()).unwrap();
            assert!(ip.verify_checksum());
            let udp = UdpPacket::new_checked(ip.payload()).unwrap();
            assert_eq!(udp.payload(), expected[idx].as_slice());
        }
        assert_eq!(reassembler.len(), 0);
    }
}
