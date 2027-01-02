//! CRC32C (Castagnoli) implementation shared by EROFS and ext4 formatters.
//!
//! Uses runtime CPU feature detection to dispatch to:
//! - x86_64: SSE4.2 (`_mm_crc32_u64`) single-stream for short buffers and
//!   3-stream parallel `_mm_crc32_u64` folded via `pclmulqdq` for buffers >= 256 bytes.
//! - aarch64: ARMv8 CRC32 (`__crc32cd`) with 3-stream folding for buffers >= 256 bytes.
//! - Portable fallback: 8-table slice-by-8 software implementation.

//--------------------------------------------------------------------------------------------------
// Constants
//--------------------------------------------------------------------------------------------------

/// Castagnoli polynomial in normal bit order: `x^32 + x^28 + ... + x^8 + x^7 + ... + 1`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
const P_NORM: u64 = 0x1_1EDC_6F41;

/// Barrett reduction constant `floor(x^64 / P_NORM)` in normal bit order.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
const M_NORM: u64 = 0x1_1F91_CAF6;

/// Precomputed GF(2) shift constants `K_NORM_POW2[i] = x^(8 * 2^i) mod P_NORM`
/// for zero-extension CRC32C shifts of `2^i` bytes (`i = 0..32`, up to 2 GiB).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
const K_NORM_POW2: [u32; 32] = [
    0x0000_0100,
    0x0001_0000,
    0x1EDC_6F41,
    0x3AAB_4576,
    0x1857_1D18,
    0x59A3_508A,
    0xAA97_D41D,
    0xE78D_BF1D,
    0x4EF6_A711,
    0x2506_C32E,
    0x68D4_E827,
    0x546E_A6B0,
    0x465C_EBAC,
    0x26A8_6214,
    0x964A_A2FD,
    0x3B4C_5747,
    0x6702_EE7F,
    0xD086_629F,
    0xF1F2_043C,
    0xC761_A1CA,
    0xA896_4E9A,
    0x90CA_B2CE,
    0xC6E3_583D,
    0x3344_E0BE,
    0x7D53_914B,
    0x3D95_3297,
    0xFCF2_EDA0,
    0x42F8_78A5,
    0x0000_0002,
    0x0000_0004,
    0x0000_0010,
    0x0000_0100,
];

/// Minimum input length (bytes) to engage 3-stream parallel CRC32C folding.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const THREE_STREAM_THRESHOLD: usize = 256;

//--------------------------------------------------------------------------------------------------
// Functions
//--------------------------------------------------------------------------------------------------

/// Raw CRC32C with configurable seed and no final XOR.
///
/// This is the primitive used by ext4 metadata checksums (which chain
/// multiple CRC calls with intermediate seeds). For standard CRC32C,
/// call with `seed = 0xFFFF_FFFF` and XOR the result with `0xFFFF_FFFF`.
pub(crate) fn crc32c_raw(seed: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected;
        use std::sync::OnceLock;

        static FEATURES: OnceLock<u8> = OnceLock::new();
        let level = *FEATURES.get_or_init(|| {
            if is_x86_feature_detected!("sse4.2") {
                if is_x86_feature_detected!("pclmulqdq") {
                    2
                } else {
                    1
                }
            } else {
                0
            }
        });

        // SAFETY: CPU feature bits were verified above via `is_x86_feature_detected!`.
        match level {
            2 => return unsafe { crc32c_sse42_pclmul(seed, data) },
            1 => return unsafe { crc32c_sse42(seed, data) },
            _ => {}
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::is_aarch64_feature_detected;
        use std::sync::OnceLock;

        static HAS_CRC: OnceLock<bool> = OnceLock::new();
        if *HAS_CRC.get_or_init(|| is_aarch64_feature_detected!("crc")) {
            // SAFETY: ARMv8 CRC feature was verified above.
            return unsafe { crc32c_aarch64(seed, data) };
        }
    }

    crc32c_slice_by_8(seed, data)
}

/// 8-table slice-by-8 portable CRC32C implementation.
fn crc32c_slice_by_8(seed: u32, data: &[u8]) -> u32 {
    static TABLES: std::sync::OnceLock<[[u32; 256]; 8]> = std::sync::OnceLock::new();
    let tables = TABLES.get_or_init(|| {
        let mut t = [[0u32; 256]; 8];
        for i in 0..256u32 {
            let mut crc = i;
            for _ in 0..8 {
                if crc & 1 != 0 {
                    crc = (crc >> 1) ^ 0x82F6_3B78;
                } else {
                    crc >>= 1;
                }
            }
            t[0][i as usize] = crc;
        }
        for tbl in 1..8 {
            for i in 0..256 {
                let prev = t[tbl - 1][i];
                t[tbl][i] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
            }
        }
        t
    });

    let mut crc = seed;
    let (chunks, rem) = data.as_chunks::<8>();
    for chunk in chunks {
        let lo = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ crc;
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = tables[7][(lo & 0xFF) as usize]
            ^ tables[6][((lo >> 8) & 0xFF) as usize]
            ^ tables[5][((lo >> 16) & 0xFF) as usize]
            ^ tables[4][(lo >> 24) as usize]
            ^ tables[3][(hi & 0xFF) as usize]
            ^ tables[2][((hi >> 8) & 0xFF) as usize]
            ^ tables[1][((hi >> 16) & 0xFF) as usize]
            ^ tables[0][(hi >> 24) as usize];
    }
    for &byte in rem {
        let index = ((crc ^ byte as u32) & 0xFF) as usize;
        crc = (crc >> 8) ^ tables[0][index];
    }
    crc
}

/// Software GF(2) zero-extension shift for 3-stream CRC32C folding.
#[cfg(any(target_arch = "aarch64", test))]
fn shift_crc_sw(crc: u32, nbytes: usize) -> u32 {
    let mut cur = crc.reverse_bits() as u64;
    let mut rem = nbytes;
    let mut bit = 0usize;
    while rem != 0 {
        if rem & 1 != 0 {
            cur = reduce_mod_norm(clmul64_sw(cur, K_NORM_POW2[bit] as u64));
        }
        rem >>= 1;
        bit += 1;
    }
    (cur as u32).reverse_bits()
}

#[cfg(any(target_arch = "aarch64", test))]
#[inline]
fn clmul64_sw(mut a: u64, mut b: u64) -> u64 {
    let mut res = 0u64;
    while b != 0 {
        if b & 1 != 0 {
            res ^= a;
        }
        a <<= 1;
        b >>= 1;
    }
    res
}

#[cfg(any(target_arch = "aarch64", test))]
#[inline]
fn reduce_mod_norm(u: u64) -> u64 {
    let q = (clmul64_sw(u >> 32, M_NORM) >> 32) & 0xFFFF_FFFF;
    u ^ clmul64_sw(q, P_NORM)
}

//--------------------------------------------------------------------------------------------------
// x86_64 Hardware Acceleration (SSE4.2 + PCLMULQDQ)
//--------------------------------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_sse42(seed: u32, data: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u8, _mm_crc32_u32, _mm_crc32_u64};

    let mut crc = u64::from(seed);
    let (chunks, rem) = data.as_chunks::<8>();
    for chunk in chunks {
        crc = _mm_crc32_u64(crc, u64::from_le_bytes(*chunk));
    }

    let mut crc32 = crc as u32;
    let (word, tail) = rem.as_chunks::<4>();
    if let Some(w) = word.first() {
        crc32 = _mm_crc32_u32(crc32, u32::from_le_bytes(*w));
    }
    for &byte in tail {
        crc32 = _mm_crc32_u8(crc32, byte);
    }
    crc32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2,pclmulqdq")]
unsafe fn crc32c_sse42_pclmul(seed: u32, data: &[u8]) -> u32 {
    use std::arch::x86_64::_mm_crc32_u64;

    if data.len() < THREE_STREAM_THRESHOLD {
        // SAFETY: SSE4.2 is enabled on this function.
        return unsafe { crc32c_sse42(seed, data) };
    }

    // Fast path for power-of-two buffers >= 4 KiB (e.g., 4 KiB block bitmaps,
    // directory blocks, 64 KiB chunks, 1 MiB blocks): 4 equal power-of-two
    // streams with zero tail bytes and 3 single-step GF(2) folds (9 clmuls total).
    if (4096..=(1usize << 30)).contains(&data.len()) && data.len().is_power_of_two() {
        let p2 = data.len() >> 2;
        let k = p2.trailing_zeros() as usize;
        let base = data.as_ptr();
        // SAFETY: `4 * p2 == data.len()` and `p2` is a power of two >= 1024.
        let mut p0 = base;
        let end = unsafe { base.add(p2) };

        let mut c0 = u64::from(seed);
        let mut c1 = 0u64;
        let mut c2 = 0u64;
        let mut c3 = 0u64;

        // SAFETY: All four streams stay strictly within `data` and advance by 16 bytes.
        unsafe {
            while p0.add(16) <= end {
                c0 = _mm_crc32_u64(
                    c0,
                    u64::from_le_bytes(p0.cast::<[u8; 8]>().read_unaligned()),
                );
                c1 = _mm_crc32_u64(
                    c1,
                    u64::from_le_bytes(p0.add(p2).cast::<[u8; 8]>().read_unaligned()),
                );
                c2 = _mm_crc32_u64(
                    c2,
                    u64::from_le_bytes(p0.add(p2 * 2).cast::<[u8; 8]>().read_unaligned()),
                );
                c3 = _mm_crc32_u64(
                    c3,
                    u64::from_le_bytes(p0.add(p2 * 3).cast::<[u8; 8]>().read_unaligned()),
                );
                c0 = _mm_crc32_u64(
                    c0,
                    u64::from_le_bytes(p0.add(8).cast::<[u8; 8]>().read_unaligned()),
                );
                c1 = _mm_crc32_u64(
                    c1,
                    u64::from_le_bytes(p0.add(p2 + 8).cast::<[u8; 8]>().read_unaligned()),
                );
                c2 = _mm_crc32_u64(
                    c2,
                    u64::from_le_bytes(p0.add(p2 * 2 + 8).cast::<[u8; 8]>().read_unaligned()),
                );
                c3 = _mm_crc32_u64(
                    c3,
                    u64::from_le_bytes(p0.add(p2 * 3 + 8).cast::<[u8; 8]>().read_unaligned()),
                );
                p0 = p0.add(16);
            }
        }

        // SAFETY: SSE4.2 + PCLMULQDQ are enabled on this function.
        return unsafe {
            let c01 = shift_crc_pow2_pclmul(c0 as u32, k) ^ c1 as u32;
            let c23 = shift_crc_pow2_pclmul(c2 as u32, k) ^ c3 as u32;
            shift_crc_pow2_pclmul(c01, k + 1) ^ c23
        };
    }

    // For medium buffers (< 4 KiB, e.g., 1020-byte superblocks), use the largest
    // power-of-two chunk <= len / 3 so stream folding takes exactly two single-step
    // `shift_crc_pow2_pclmul` calls (6 clmuls instead of 24+).
    if data.len() < 4096 {
        let chunk = 1usize << (63 - (data.len() / 3).leading_zeros() as usize);
        let k = chunk.trailing_zeros() as usize;
        let base = data.as_ptr();
        // SAFETY: `3 * chunk <= data.len()` and `chunk` is a multiple of 8.
        let mut p0 = base;
        let end = unsafe { base.add(chunk) };

        let mut c0 = u64::from(seed);
        let mut c1 = 0u64;
        let mut c2 = 0u64;

        // SAFETY: `p0` advances by 16 bytes while `p0 + 16 <= end`; all three
        // streams stay strictly within `data`.
        unsafe {
            while p0.add(16) <= end {
                c0 = _mm_crc32_u64(
                    c0,
                    u64::from_le_bytes(p0.cast::<[u8; 8]>().read_unaligned()),
                );
                c1 = _mm_crc32_u64(
                    c1,
                    u64::from_le_bytes(p0.add(chunk).cast::<[u8; 8]>().read_unaligned()),
                );
                c2 = _mm_crc32_u64(
                    c2,
                    u64::from_le_bytes(p0.add(chunk * 2).cast::<[u8; 8]>().read_unaligned()),
                );
                c0 = _mm_crc32_u64(
                    c0,
                    u64::from_le_bytes(p0.add(8).cast::<[u8; 8]>().read_unaligned()),
                );
                c1 = _mm_crc32_u64(
                    c1,
                    u64::from_le_bytes(p0.add(chunk + 8).cast::<[u8; 8]>().read_unaligned()),
                );
                c2 = _mm_crc32_u64(
                    c2,
                    u64::from_le_bytes(p0.add(chunk * 2 + 8).cast::<[u8; 8]>().read_unaligned()),
                );
                p0 = p0.add(16);
            }
            if p0 < end {
                c0 = _mm_crc32_u64(
                    c0,
                    u64::from_le_bytes(p0.cast::<[u8; 8]>().read_unaligned()),
                );
                c1 = _mm_crc32_u64(
                    c1,
                    u64::from_le_bytes(p0.add(chunk).cast::<[u8; 8]>().read_unaligned()),
                );
                c2 = _mm_crc32_u64(
                    c2,
                    u64::from_le_bytes(p0.add(chunk * 2).cast::<[u8; 8]>().read_unaligned()),
                );
            }
        }

        // SAFETY: SSE4.2 + PCLMULQDQ are enabled on this function.
        let combined = unsafe {
            shift_crc_pow2_pclmul(shift_crc_pow2_pclmul(c0 as u32, k) ^ c1 as u32, k) ^ c2 as u32
        };
        // SAFETY: SSE4.2 is enabled on this function.
        return unsafe { crc32c_sse42(combined, &data[chunk * 3..]) };
    }

    let third = (data.len() / 3) & !7;
    let base = data.as_ptr();
    // SAFETY: `3 * third <= data.len()` and `third` is a multiple of 8.
    let mut p0 = base;
    let end = unsafe { base.add(third) };

    let mut c0 = u64::from(seed);
    let mut c1 = 0u64;
    let mut c2 = 0u64;

    // Process 3 independent CRC32C streams (16 bytes per stream per iteration)
    // to saturate multiple execution ports on out-of-order x86_64 cores.
    // SAFETY: `p0` advances in 16-byte steps while `p0 + 16 <= end`, and
    // `p0 + third` / `p0 + 2 * third` remain strictly within `data`.
    unsafe {
        while p0.add(16) <= end {
            c0 = _mm_crc32_u64(
                c0,
                u64::from_le_bytes(p0.cast::<[u8; 8]>().read_unaligned()),
            );
            c1 = _mm_crc32_u64(
                c1,
                u64::from_le_bytes(p0.add(third).cast::<[u8; 8]>().read_unaligned()),
            );
            c2 = _mm_crc32_u64(
                c2,
                u64::from_le_bytes(p0.add(third * 2).cast::<[u8; 8]>().read_unaligned()),
            );
            c0 = _mm_crc32_u64(
                c0,
                u64::from_le_bytes(p0.add(8).cast::<[u8; 8]>().read_unaligned()),
            );
            c1 = _mm_crc32_u64(
                c1,
                u64::from_le_bytes(p0.add(third + 8).cast::<[u8; 8]>().read_unaligned()),
            );
            c2 = _mm_crc32_u64(
                c2,
                u64::from_le_bytes(p0.add(third * 2 + 8).cast::<[u8; 8]>().read_unaligned()),
            );
            p0 = p0.add(16);
        }
        if p0 < end {
            c0 = _mm_crc32_u64(
                c0,
                u64::from_le_bytes(p0.cast::<[u8; 8]>().read_unaligned()),
            );
            c1 = _mm_crc32_u64(
                c1,
                u64::from_le_bytes(p0.add(third).cast::<[u8; 8]>().read_unaligned()),
            );
            c2 = _mm_crc32_u64(
                c2,
                u64::from_le_bytes(p0.add(third * 2).cast::<[u8; 8]>().read_unaligned()),
            );
        }
    }

    // SAFETY: SSE4.2 + PCLMULQDQ are enabled on this function.
    let combined = unsafe {
        shift_crc_pclmul(shift_crc_pclmul(c0 as u32, third) ^ c1 as u32, third) ^ c2 as u32
    };
    // SAFETY: SSE4.2 is enabled on this function.
    unsafe { crc32c_sse42(combined, &data[third * 3..]) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2,pclmulqdq")]
#[inline]
unsafe fn shift_crc_pow2_pclmul(crc: u32, bit: usize) -> u32 {
    // SAFETY: `pclmulqdq` is enabled and `bit < 31`.
    unsafe {
        let u = clmul64_pclmul(u64::from(crc.reverse_bits()), u64::from(K_NORM_POW2[bit]));
        let q = (clmul64_pclmul(u >> 32, M_NORM) >> 32) & 0xFFFF_FFFF;
        ((u ^ clmul64_pclmul(q, P_NORM)) as u32).reverse_bits()
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2,pclmulqdq")]
unsafe fn shift_crc_pclmul(crc: u32, nbytes: usize) -> u32 {
    let mut cur = u64::from(crc.reverse_bits());
    let mut rem = nbytes;
    let mut bit = 0usize;
    while rem != 0 {
        if rem & 1 != 0 {
            // SAFETY: `pclmulqdq` is enabled on this function.
            unsafe {
                let u = clmul64_pclmul(cur, u64::from(K_NORM_POW2[bit]));
                let q = (clmul64_pclmul(u >> 32, M_NORM) >> 32) & 0xFFFF_FFFF;
                cur = u ^ clmul64_pclmul(q, P_NORM);
            }
        }
        rem >>= 1;
        bit += 1;
    }
    (cur as u32).reverse_bits()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq")]
unsafe fn clmul64_pclmul(a: u64, b: u64) -> u64 {
    use std::arch::x86_64::{_mm_clmulepi64_si128, _mm_cvtsi64_si128, _mm_cvtsi128_si64};

    let va = _mm_cvtsi64_si128(a as i64);
    let vb = _mm_cvtsi64_si128(b as i64);
    _mm_cvtsi128_si64(_mm_clmulepi64_si128::<0x00>(va, vb)) as u64
}

//--------------------------------------------------------------------------------------------------
// aarch64 Hardware Acceleration (ARMv8 CRC32)
//--------------------------------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_aarch64_short(seed: u32, data: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32cb, __crc32cd, __crc32cw};

    let mut crc = seed;
    let (chunks, rem) = data.as_chunks::<8>();
    for chunk in chunks {
        crc = __crc32cd(crc, u64::from_le_bytes(*chunk));
    }
    let (word, tail) = rem.as_chunks::<4>();
    if let Some(w) = word.first() {
        crc = __crc32cw(crc, u32::from_le_bytes(*w));
    }
    for &byte in tail {
        crc = __crc32cb(crc, byte);
    }
    crc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_aarch64(seed: u32, data: &[u8]) -> u32 {
    use std::arch::aarch64::__crc32cd;

    if data.len() < THREE_STREAM_THRESHOLD {
        // SAFETY: `crc` target feature is enabled.
        return unsafe { crc32c_aarch64_short(seed, data) };
    }

    let third = (data.len() / 3) & !7;
    let base = data.as_ptr();
    // SAFETY: `3 * third <= data.len()` and `third` is a multiple of 8.
    let mut p0 = base;
    let end = unsafe { base.add(third) };

    let mut c0 = seed;
    let mut c1 = 0u32;
    let mut c2 = 0u32;

    // SAFETY: `p0` advances by 16 bytes while `p0 + 16 <= end`; all three
    // stream pointers remain strictly within `data`.
    unsafe {
        while p0.add(16) <= end {
            c0 = __crc32cd(
                c0,
                u64::from_le_bytes(p0.cast::<[u8; 8]>().read_unaligned()),
            );
            c1 = __crc32cd(
                c1,
                u64::from_le_bytes(p0.add(third).cast::<[u8; 8]>().read_unaligned()),
            );
            c2 = __crc32cd(
                c2,
                u64::from_le_bytes(p0.add(third * 2).cast::<[u8; 8]>().read_unaligned()),
            );
            c0 = __crc32cd(
                c0,
                u64::from_le_bytes(p0.add(8).cast::<[u8; 8]>().read_unaligned()),
            );
            c1 = __crc32cd(
                c1,
                u64::from_le_bytes(p0.add(third + 8).cast::<[u8; 8]>().read_unaligned()),
            );
            c2 = __crc32cd(
                c2,
                u64::from_le_bytes(p0.add(third * 2 + 8).cast::<[u8; 8]>().read_unaligned()),
            );
            p0 = p0.add(16);
        }
        if p0 < end {
            c0 = __crc32cd(
                c0,
                u64::from_le_bytes(p0.cast::<[u8; 8]>().read_unaligned()),
            );
            c1 = __crc32cd(
                c1,
                u64::from_le_bytes(p0.add(third).cast::<[u8; 8]>().read_unaligned()),
            );
            c2 = __crc32cd(
                c2,
                u64::from_le_bytes(p0.add(third * 2).cast::<[u8; 8]>().read_unaligned()),
            );
        }
    }

    let combined = shift_crc_sw(shift_crc_sw(c0, third) ^ c1, third) ^ c2;
    // SAFETY: `crc` target feature is enabled.
    unsafe { crc32c_aarch64_short(combined, &data[third * 3..]) }
}

//--------------------------------------------------------------------------------------------------
// Tests
//--------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn crc32c_byte_by_byte(seed: u32, data: &[u8]) -> u32 {
        let mut table = [0u32; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            let mut crc = i as u32;
            for _ in 0..8 {
                if crc & 1 != 0 {
                    crc = (crc >> 1) ^ 0x82F6_3B78;
                } else {
                    crc >>= 1;
                }
            }
            *slot = crc;
        }

        let mut crc = seed;
        for &byte in data {
            let index = ((crc ^ byte as u32) & 0xFF) as usize;
            crc = (crc >> 8) ^ table[index];
        }
        crc
    }

    fn lcg_bytes(len: usize, mut state: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            out.push((state >> 33) as u8);
        }
        out
    }

    #[test]
    fn standard_crc32c_test_vector() {
        // Standard iSCSI / Castagnoli check value for b"123456789" is 0xE3069283.
        let crc = crc32c_raw(0xFFFF_FFFF, b"123456789") ^ 0xFFFF_FFFF;
        assert_eq!(crc, 0xE306_9283);
    }

    #[test]
    fn crc32c_matches_reference_across_all_boundary_lengths() {
        let mut len = 0usize;
        while len <= 520 {
            let data = lcg_bytes(len, 0x1234_5678_9ABC_DEF0 ^ len as u64);
            let seed = (len as u32).wrapping_mul(0x9E37_79B9);
            let expected = crc32c_byte_by_byte(seed, &data);
            assert_eq!(
                crc32c_slice_by_8(seed, &data),
                expected,
                "slice_by_8 len={len}"
            );
            assert_eq!(crc32c_raw(seed, &data), expected, "dispatch len={len}");

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("sse4.2") {
                // SAFETY: SSE4.2 checked above.
                assert_eq!(
                    unsafe { crc32c_sse42(seed, &data) },
                    expected,
                    "sse42 len={len}"
                );
                if std::arch::is_x86_feature_detected!("pclmulqdq") {
                    // SAFETY: SSE4.2 + PCLMULQDQ checked above.
                    assert_eq!(
                        unsafe { crc32c_sse42_pclmul(seed, &data) },
                        expected,
                        "sse42_pclmul len={len}"
                    );
                }
            }

            len += if len < 32 { 1 } else { 7 };
        }

        for &big_len in &[1020, 1024, 4096, 5000, 65_536, 1_048_576] {
            let data = lcg_bytes(big_len, 0xCAFE_BABE_0000_0000 ^ big_len as u64);
            let seed = 0xDEAD_BEEF ^ (big_len as u32);
            let expected = crc32c_slice_by_8(seed, &data);
            assert_eq!(
                crc32c_raw(seed, &data),
                expected,
                "big dispatch len={big_len}"
            );
            assert_eq!(shift_crc_sw(0xA55A_1234, big_len / 3), {
                let mut c = 0xA55A_1234u32;
                let mut rem = big_len / 3;
                let mut bit = 0;
                while rem != 0 {
                    if rem & 1 != 0 {
                        c = crc32c_byte_by_byte(0, &[]) ^ shift_crc_sw_step_test(c, 1 << bit);
                    }
                    rem >>= 1;
                    bit += 1;
                }
                c
            });
        }
    }

    fn shift_crc_sw_step_test(crc: u32, nbytes: usize) -> u32 {
        shift_crc_sw(crc, nbytes)
    }
}
