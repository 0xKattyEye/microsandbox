//! Stdout exporter — writes each batch as one summary line per snapshot.
//!
//! Useful for "is shm even populated?" during development, for a quick
//! demo without standing up an OTLP receiver, and for piping through
//! `jq` / `awk` in shell loops. Not for production: the format is
//! human-readable and not committed as stable.
//!
//! Output format is one line per snapshot:
//!
//! ```text
//! 2026-05-30T00:48:22.713Z sandbox=devbox id=33 cpu=0.000086 \
//!     mem=14.0 MiB / 512.0 MiB disk_r=88.7 MiB disk_w=614.2 MiB \
//!     net_rx=48.00MiB net_tx=274.85KiB uptime=2345m3s
//! ```
//!
//! Empty collections (zero active sandboxes) print a single line:
//! `<timestamp> (no active sandboxes)`.

use std::fmt::Write as _;
use std::io::{self, Write};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use microsandbox_metrics::guest_memory_clock;

use crate::core::{MetricsExportBatch, MetricsExporter, SandboxMetricSnapshot};
use crate::error::{MetricsCollectorError, MetricsCollectorResult};

//--------------------------------------------------------------------------------------------------
// Types
//--------------------------------------------------------------------------------------------------

/// Per-batch output sink. Stdout in the binary; the tests use an
/// in-memory buffer.
type Sink = Arc<Mutex<Box<dyn Write + Send + Sync>>>;

/// Reusable line-assembly scratch state kept on the exporter to avoid
/// per-batch and per-snapshot heap allocations.
#[derive(Default)]
struct FormatScratch {
    out: String,
    ts: String,
}

/// Stdout-pretty-prints each export batch. Intended for local debugging
/// of `msb-metrics`, not for production telemetry shipping.
pub struct StdoutExporter {
    sink: Sink,
    scratch: Mutex<FormatScratch>,
}

impl Default for StdoutExporter {
    fn default() -> Self {
        Self::new()
    }
}

impl StdoutExporter {
    /// New exporter writing to process stdout.
    pub fn new() -> Self {
        Self {
            sink: Arc::new(Mutex::new(Box::new(io::BufWriter::new(io::stdout())))),
            scratch: Mutex::new(FormatScratch::default()),
        }
    }

    /// New exporter writing to the supplied `Write`. Used by tests.
    #[doc(hidden)]
    pub fn with_writer<W: Write + Send + Sync + 'static>(writer: W) -> Self {
        Self {
            sink: Arc::new(Mutex::new(Box::new(writer))),
            scratch: Mutex::new(FormatScratch::default()),
        }
    }
}

//--------------------------------------------------------------------------------------------------
// Trait Implementations
//--------------------------------------------------------------------------------------------------

#[async_trait]
impl MetricsExporter for StdoutExporter {
    async fn export(&self, batch: Arc<MetricsExportBatch>) -> MetricsCollectorResult<()> {
        let now = guest_memory_clock();
        let mut scratch = self
            .scratch
            .lock()
            .map_err(|e| MetricsCollectorError::Custom(format!("stdout scratch poisoned: {e}")))?;
        let FormatScratch { out, ts } = &mut *scratch;
        out.clear();
        for collection in &batch.collections {
            ts.clear();
            write_rfc3339(ts, collection.collected_at);
            if collection.sandboxes.is_empty() {
                let _ = writeln!(out, "{ts} (no active sandboxes)");
                continue;
            }
            for snapshot in &collection.sandboxes {
                let labels = collection.labels.get(&snapshot.sandbox_id);
                format_snapshot_into(out, ts, snapshot, labels.map(|l| l.as_slice()), now);
                out.push('\n');
            }
        }
        if batch.dropped_collection_count > 0 {
            let _ = writeln!(
                out,
                "  (dropped {} stale collections from buffer)",
                batch.dropped_collection_count
            );
        }
        let mut guard = self
            .sink
            .lock()
            .map_err(|e| MetricsCollectorError::Custom(format!("stdout sink poisoned: {e}")))?;
        guard
            .write_all(out.as_bytes())
            .map_err(|e| MetricsCollectorError::Custom(format!("stdout write failed: {e}")))?;
        guard
            .flush()
            .map_err(|e| MetricsCollectorError::Custom(format!("stdout flush failed: {e}")))?;
        // Keep buffer memory bounded if an unusually large burst occurred.
        if out.capacity() > 256 * 1024 && out.len() < 64 * 1024 {
            out.shrink_to(64 * 1024);
        }
        Ok(())
    }

    async fn shutdown(&self) -> MetricsCollectorResult<()> {
        if let Ok(mut guard) = self.sink.lock() {
            let _ = guard.flush();
        }
        Ok(())
    }
}

//--------------------------------------------------------------------------------------------------
// Functions
//--------------------------------------------------------------------------------------------------

/// Zero-allocation RFC 3339 formatter matching `DateTime<Utc>::to_rfc3339()` (`SecondsFormat::AutoSi`).
fn write_rfc3339(out: &mut String, dt: chrono::DateTime<chrono::Utc>) {
    let _ = write!(out, "{}", dt.format("%Y-%m-%dT%H:%M:%S"));
    let nanos = dt.timestamp_subsec_nanos();
    if nanos != 0 {
        if nanos.is_multiple_of(1_000_000) {
            let _ = write!(out, ".{:03}", nanos / 1_000_000);
        } else if nanos.is_multiple_of(1_000) {
            let _ = write!(out, ".{:06}", nanos / 1_000);
        } else {
            let _ = write!(out, ".{nanos:09}");
        }
    }
    out.push_str("+00:00");
}

fn format_snapshot_into(
    out: &mut String,
    ts: &str,
    s: &SandboxMetricSnapshot,
    labels: Option<&[(String, String)]>,
    now: Option<Duration>,
) {
    let m = &s.metrics;
    out.reserve(160 + s.name.len() + ts.len());
    out.push_str(ts);
    out.push_str(" sandbox=");
    out.push_str(&s.name);
    out.push_str(" id=");
    push_u64(out, s.sandbox_id.max(0) as u64);
    if s.sandbox_id < 0 {
        // Negative IDs are not expected in SQLite autoincrement rows; fall back to Display.
        out.clear();
        let _ = write!(out, "{ts} sandbox={} id={}", s.name, s.sandbox_id);
    }
    out.push_str(" cpu=");
    let cpu = f64::from(m.cpu_percent) / 100.0;
    if cpu.is_finite() && (0.0..1e9).contains(&cpu) {
        push_fixed_6(out, cpu);
    } else {
        let _ = write!(out, "{cpu:.6}");
    }
    out.push_str(" mem=");
    if m.memory_bytes_reported && m.guest_memory_is_fresh_at(now) {
        write_bytes(out, m.memory_bytes);
    } else {
        out.push_str("N/A");
    }
    out.push_str(" / ");
    write_bytes(out, m.memory_limit_bytes);
    out.push_str(" disk_r=");
    write_bytes(out, m.disk_read_bytes);
    out.push_str(" disk_w=");
    write_bytes(out, m.disk_write_bytes);
    out.push_str(" net_rx=");
    write_bytes(out, m.net_rx_bytes);
    out.push_str(" net_tx=");
    write_bytes(out, m.net_tx_bytes);
    out.push_str(" uptime=");
    write_duration(out, m.uptime);

    if let Some(labels) = labels.filter(|l| !l.is_empty()) {
        out.push_str(" labels={");
        for (idx, (k, v)) in labels.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(k);
            out.push('=');
            out.push_str(v);
        }
        out.push('}');
    }
}

/// Fast stack-buffer decimal emitter for non-negative integers (avoids `core::fmt` overhead).
#[inline]
fn push_u64(out: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    if n == 0 {
        out.push('0');
        return;
    }
    while n > 0 {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    for &b in &buf[i..] {
        out.push(b as char);
    }
}

/// Emit a non-negative finite `f64` with 6 fractional digits (`{val:.6}`) via integer scaling.
#[inline]
fn push_fixed_6(out: &mut String, val: f64) {
    let scaled = (val * 1_000_000.0 + 0.5) as u64;
    let whole = scaled / 1_000_000;
    let frac = scaled % 1_000_000;
    push_u64(out, whole);
    let mut frac_buf = [b'0'; 6];
    let mut f = frac;
    for idx in (0..6).rev() {
        frac_buf[idx] = b'0' + (f % 10) as u8;
        f /= 10;
    }
    out.push('.');
    for &b in &frac_buf {
        out.push(b as char);
    }
}

/// Byte-for-byte equivalent to `microsandbox_utils::format::format_bytes`, writing directly into
/// `out` with zero intermediate `String` allocations and pure integer decimal formatting for all
/// values up to `8 PiB` (exact in IEEE-754 `f64`).
fn write_bytes(out: &mut String, bytes: u64) {
    const UNITS: [&str; 4] = ["KiB", "MiB", "GiB", "TiB"];
    const MAX_EXACT_SHIFT: u32 = 53;

    if bytes < 1024 {
        push_u64(out, bytes);
        out.push_str(" B");
        return;
    }

    // `lz` gives bit length; every 10 bits corresponds to one binary unit (KiB..TiB).
    let top_bit = 63 - bytes.leading_zeros();
    let mut unit = ((top_bit / 10) as usize).min(UNITS.len());
    if unit == 0 {
        unit = 1;
    }

    // For byte counts well within `f64`'s 53-bit exact integer range (up to 8 PiB), integer
    // rounding matches `format!("{:.1}", bytes as f64 / 1024^unit)` bit-for-bit without float fmt.
    if top_bit < MAX_EXACT_SHIFT {
        let shift = (unit * 10) as u32;
        let mut whole = bytes >> shift;
        let mask = (1u64 << shift) - 1;
        let rem = bytes & mask;
        let half = 1u64 << (shift - 1);
        let scaled_rem = rem * 10;
        let mut tenth = (scaled_rem + half) >> shift;
        if tenth > 0 && scaled_rem == (tenth * 2 - 1) * half && (tenth & 1) == 1 {
            tenth -= 1;
        }
        if tenth == 10 {
            whole += 1;
            tenth = 0;
        }
        push_u64(out, whole);
        out.push('.');
        out.push((b'0' + tenth as u8) as char);
        out.push(' ');
        out.push_str(UNITS[unit - 1]);
        return;
    }

    let mut value = bytes as f64;
    let mut u = 0usize;
    while value >= 1024.0 && u < UNITS.len() {
        value /= 1024.0;
        u += 1;
    }
    let _ = write!(out, "{value:.1} {}", UNITS[u - 1]);
}

/// Byte-for-byte equivalent to `microsandbox_utils::format::format_duration`, writing directly into
/// `out` with zero intermediate `String` allocations.
fn write_duration(out: &mut String, d: Duration) {
    let secs = d.as_secs_f64();
    if secs < 60.0 {
        let tenths = (secs * 10.0 + 0.5) as u64;
        if tenths >= 600 {
            out.push_str("60.0s");
        } else {
            push_u64(out, tenths / 10);
            out.push('.');
            out.push((b'0' + (tenths % 10) as u8) as char);
            out.push('s');
        }
    } else {
        let whole = secs as u64;
        push_u64(out, whole / 60);
        out.push('m');
        push_u64(out, whole % 60);
        out.push('s');
    }
}

//--------------------------------------------------------------------------------------------------
// Tests
//--------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    use chrono::TimeZone;

    use crate::SandboxMetrics;
    use crate::core::MetricsCollection;

    fn snapshot(name: &str, id: i32) -> SandboxMetricSnapshot {
        SandboxMetricSnapshot {
            name: name.into(),
            sandbox_id: id,
            run_id: 1,
            pid: 100,
            metrics: SandboxMetrics {
                cpu_percent: 12.5,
                vcpu_time_ns: 1,
                memory_bytes: 14 * 1024 * 1024,
                memory_bytes_reported: true,
                memory_total_bytes: None,
                guest_memory_observation: None,
                guest_memory_validity: None,
                memory_available_bytes: Some(13 * 1024 * 1024),
                memory_host_resident_bytes: Some(12 * 1024 * 1024),
                memory_limit_bytes: 512 * 1024 * 1024,
                disk_read_bytes: 1024,
                disk_write_bytes: 2048,
                net_rx_bytes: 0,
                net_tx_bytes: 4096,
                net_inbound_tcp_rejected: None,
                net_outbound_tcp_rejected: None,
                net_outbound_udp_evicted: None,
                upper_used_bytes: None,
                upper_free_bytes: None,
                upper_host_allocated_bytes: Some(8192),
                uptime: Duration::from_secs(60),
                timestamp: chrono::Utc.with_ymd_and_hms(2026, 5, 30, 0, 0, 0).unwrap(),
            },
        }
    }

    /// Captures stdout writes into an in-memory buffer for assertion.
    #[derive(Clone, Default)]
    struct CapturedSink(Arc<Mutex<Vec<u8>>>);
    impl Write for CapturedSink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn write_helpers_match_utils_format_exactly() {
        for value in [
            0,
            1,
            1023,
            1024,
            1536,
            14 * 1024 * 1024,
            14_628_864,
            1024 * 1024 * 1024,
            3 * 1024 * 1024 * 1024 * 1024 + 512 * 1024 * 1024 * 1024,
            u64::MAX,
        ] {
            let mut out = String::new();
            write_bytes(&mut out, value);
            assert_eq!(out, microsandbox_utils::format::format_bytes(value));
        }
        // Exhaustive boundary check around every binary unit rollover (B->KiB->MiB->GiB->TiB).
        for unit_shift in [10u32, 20, 30, 40] {
            let boundary = 1u64 << unit_shift;
            for delta in -1200i64..=1200 {
                let value = (boundary as i64 + delta) as u64;
                let mut out = String::new();
                write_bytes(&mut out, value);
                assert_eq!(
                    out,
                    microsandbox_utils::format::format_bytes(value),
                    "mismatch at bytes={value}"
                );
            }
        }
        for dt in [
            chrono::Utc
                .with_ymd_and_hms(2026, 5, 30, 0, 48, 22)
                .unwrap(),
            chrono::Utc
                .with_ymd_and_hms(2026, 5, 30, 0, 48, 22)
                .unwrap()
                + Duration::from_millis(713),
            chrono::Utc
                .with_ymd_and_hms(2026, 5, 30, 0, 48, 22)
                .unwrap()
                + Duration::from_micros(713_420),
            chrono::Utc
                .with_ymd_and_hms(2026, 5, 30, 0, 48, 22)
                .unwrap()
                + Duration::from_nanos(713_420_001),
        ] {
            let mut out = String::new();
            write_rfc3339(&mut out, dt);
            assert_eq!(out, dt.to_rfc3339());
        }
        for d in [
            Duration::ZERO,
            Duration::from_millis(50),
            Duration::from_secs_f64(12.34),
            Duration::from_secs_f64(59.94),
            Duration::from_secs(60),
            Duration::from_secs(125),
            Duration::from_secs(3661),
        ] {
            let mut out = String::new();
            write_duration(&mut out, d);
            assert_eq!(out, microsandbox_utils::format::format_duration(d));
        }
    }

    #[tokio::test]
    async fn formats_snapshots_labels_empty_collections_and_drops() {
        let sink = CapturedSink::default();
        let exporter = StdoutExporter::with_writer(sink.clone());

        let mut labels = crate::SandboxLabels::new();
        labels.insert(
            33,
            Arc::new(vec![
                ("env".to_string(), "dev".to_string()),
                ("team".to_string(), "core".to_string()),
            ]),
        );

        let ts = chrono::Utc
            .with_ymd_and_hms(2026, 5, 30, 0, 48, 22)
            .unwrap();
        let batch = Arc::new(MetricsExportBatch {
            collections: vec![
                MetricsCollection {
                    collected_at: ts,
                    sandboxes: vec![snapshot("devbox", 33), snapshot("worker", 44)],
                    labels: labels.clone(),
                },
                MetricsCollection {
                    collected_at: ts,
                    sandboxes: vec![],
                    labels,
                },
            ],
            dropped_collection_count: 2,
        });

        exporter.export(batch).await.unwrap();
        // Second export verifies reusable scratch buffer is cleared cleanly.
        let batch2 = Arc::new(MetricsExportBatch {
            collections: vec![MetricsCollection {
                collected_at: ts,
                sandboxes: vec![],
                labels: crate::SandboxLabels::new(),
            }],
            dropped_collection_count: 0,
        });
        exporter.export(batch2).await.unwrap();

        let output = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
        let lines: Vec<&str> = output.lines().collect();
        assert_eq!(lines.len(), 5);
        assert!(lines[0].starts_with("2026-05-30T00:48:22+00:00 sandbox=devbox id=33 cpu=0.125000 mem=14.0 MiB / 512.0 MiB disk_r=1.0 KiB disk_w=2.0 KiB net_rx=0 B net_tx=4.0 KiB uptime=1m0s labels={env=dev,team=core}"));
        assert!(lines[1].contains("sandbox=worker id=44"));
        assert!(!lines[1].contains("labels="));
        assert!(lines[2].ends_with(" (no active sandboxes)"));
        assert_eq!(lines[3], "  (dropped 2 stale collections from buffer)");
        assert!(lines[4].ends_with(" (no active sandboxes)"));
    }

    #[tokio::test]
    async fn renders_na_when_memory_unreported() {
        let sink = CapturedSink::default();
        let exporter = StdoutExporter::with_writer(sink.clone());
        let mut s = snapshot("devbox", 1);
        s.metrics.memory_bytes_reported = false;
        let batch = Arc::new(MetricsExportBatch {
            collections: vec![MetricsCollection {
                collected_at: chrono::Utc::now(),
                sandboxes: vec![s],
                labels: crate::SandboxLabels::new(),
            }],
            dropped_collection_count: 0,
        });
        exporter.export(batch).await.unwrap();
        let output = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
        assert!(output.contains("mem=N/A / 512.0 MiB"));
    }
}
