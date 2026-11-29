use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::time::Duration;

/// Exponentially weighted moving average.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ewma {
    alpha: f64,
    value: Option<f64>,
}

impl Ewma {
    pub fn new(alpha: f64) -> Self {
        let alpha = if alpha.is_finite() { alpha.clamp(0.0, 1.0) } else { 1.0 };
        Self { alpha, value: None }
    }

    /// Alpha derived from half-life over sample interval: alpha = 1 - 2^(-dt/half_life).
    pub fn from_half_life(half_life: Duration, sample_interval: Duration) -> Self {
        let hl = half_life.as_secs_f64();
        let dt = sample_interval.as_secs_f64();
        let alpha = if hl <= 0.0 || dt <= 0.0 {
            1.0
        } else {
            1.0 - 2f64.powf(-(dt / hl))
        };
        Self::new(alpha)
    }

    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    pub fn value(&self) -> Option<f64> {
        self.value
    }

    pub fn update(&mut self, sample: f64) -> f64 {
        if !sample.is_finite() {
            return self.value.unwrap_or(0.0);
        }
        self.value = Some(match self.value {
            Some(prev) => self.alpha * sample + (1.0 - self.alpha) * prev,
            None => sample,
        });
        self.value.unwrap()
    }

    pub fn reset(&mut self) {
        self.value = None;
    }
}

/// Tracks latency/RTT with EWMA, variance, and a bounded p95 estimator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatencyTracker {
    ewma: Ewma,
    /// Welford online variance.
    count: u64,
    mean: f64,
    m2: f64,
    min: f64,
    max: f64,
    last: f64,
    /// Bounded recent window for percentile estimation.
    #[serde(default)]
    recent: VecDeque<f64>,
    recent_cap: usize,
}

impl LatencyTracker {
    pub fn new(alpha: f64, recent_cap: usize) -> Self {
        Self {
            ewma: Ewma::new(alpha),
            count: 0,
            mean: 0.0,
            m2: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            last: 0.0,
            recent: VecDeque::with_capacity(recent_cap.min(1024)),
            recent_cap: recent_cap.max(1),
        }
    }

    pub fn record(&mut self, sample: f64) {
        if !sample.is_finite() || sample < 0.0 {
            return;
        }
        self.ewma.update(sample);
        self.count += 1;
        self.last = sample;
        self.min = self.min.min(sample);
        self.max = self.max.max(sample);
        // Welford
        let delta = sample - self.mean;
        self.mean += delta / self.count as f64;
        let delta2 = sample - self.mean;
        self.m2 += delta * delta2;

        if self.recent.len() == self.recent_cap {
            self.recent.pop_front();
        }
        self.recent.push_back(sample);
    }

    pub fn record_duration(&mut self, d: Duration) {
        self.record(d.as_secs_f64());
    }

    pub fn count(&self) -> u64 {
        self.count
    }

    pub fn last(&self) -> f64 {
        self.last
    }

    pub fn ewma(&self) -> Option<f64> {
        self.ewma.value()
    }

    pub fn mean(&self) -> Option<f64> {
        (self.count > 0).then_some(self.mean)
    }

    pub fn variance(&self) -> Option<f64> {
        (self.count > 1).then_some(self.m2 / (self.count - 1) as f64)
    }

    pub fn stddev(&self) -> Option<f64> {
        self.variance().map(|v| v.max(0.0).sqrt())
    }

    /// Jitter estimate as EWMA of absolute delta from previous sample is not
    /// tracked separately; stddev/variance are provided. This returns stddev.
    pub fn jitter(&self) -> Option<f64> {
        self.stddev()
    }

    pub fn min(&self) -> Option<f64> {
        (self.count > 0).then_some(self.min)
    }

    pub fn max(&self) -> Option<f64> {
        (self.count > 0).then_some(self.max)
    }

    /// Percentile over recent bounded window. `p` in [0, 1].
    pub fn percentile(&self, p: f64) -> Option<f64> {
        if self.recent.is_empty() {
            return None;
        }
        let mut v: Vec<f64> = self.recent.iter().copied().collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p = if p.is_finite() { p.clamp(0.0, 1.0) } else { 1.0 };
        let idx = ((v.len() - 1) as f64 * p).round() as usize;
        v.get(idx).copied()
    }

    pub fn p95(&self) -> Option<f64> {
        self.percentile(0.95)
    }

    pub fn snapshot(&self) -> LatencySnapshot {
        LatencySnapshot {
            count: self.count,
            last: self.last,
            ewma: self.ewma(),
            mean: self.mean(),
            stddev: self.stddev(),
            p95: self.p95(),
            min: self.min(),
            max: self.max(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct LatencySnapshot {
    pub count: u64,
    pub last: f64,
    pub ewma: Option<f64>,
    pub mean: Option<f64>,
    pub stddev: Option<f64>,
    pub p95: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

/// Bandwidth estimator using EWMA over bytes/duration samples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BandwidthEstimator {
    ewma_bps: Ewma,
    total_bytes: u64,
    window_bytes: u64,
    window_started: Option<InstantSerde>,
    last_bps: f64,
}

/// Serializable stand-in for Instant; not used for on-wire protocol, but keeps
/// struct serde-friendly. Instant itself is not serde; we skip it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
struct InstantSerde;

impl BandwidthEstimator {
    pub fn new(alpha: f64) -> Self {
        Self {
            ewma_bps: Ewma::new(alpha),
            total_bytes: 0,
            window_bytes: 0,
            window_started: None,
            last_bps: 0.0,
        }
    }

    pub fn record_transfer(&mut self, bytes: u64, elapsed: Duration) {
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        let secs = elapsed.as_secs_f64();
        if secs <= 0.0 || !secs.is_finite() {
            return;
        }
        let bps = (bytes as f64) / secs;
        if bps.is_finite() && bps >= 0.0 {
            self.last_bps = bps;
            self.ewma_bps.update(bps);
        }
    }

    pub fn record_bytes(&mut self, bytes: u64) {
        self.window_bytes = self.window_bytes.saturating_add(bytes);
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        if self.window_started.is_none() {
            self.window_started = Some(InstantSerde);
        }
    }

    /// Flush windowed bytes recorded via `record_bytes` using explicit elapsed time.
    pub fn flush_window(&mut self, elapsed: Duration) {
        let bytes = std::mem::take(&mut self.window_bytes);
        self.window_started = None;
        self.record_transfer(bytes, elapsed);
        // record_transfer added to total_bytes again; correct it.
        self.total_bytes = self.total_bytes.saturating_sub(bytes);
    }

    pub fn bps(&self) -> Option<f64> {
        self.ewma_bps.value()
    }

    pub fn last_bps(&self) -> f64 {
        self.last_bps
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }
}

/// RTT tracker with EWMA and jitter/percentiles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RttTracker {
    latency: LatencyTracker,
}

impl RttTracker {
    pub fn new(alpha: f64, recent_cap: usize) -> Self {
        Self { latency: LatencyTracker::new(alpha, recent_cap) }
    }

    pub fn record_rtt(&mut self, rtt: Duration) {
        self.latency.record_duration(rtt);
    }

    pub fn record_rtt_secs(&mut self, secs: f64) {
        self.latency.record(secs);
    }

    pub fn ewma_secs(&self) -> Option<f64> {
        self.latency.ewma()
    }

    pub fn jitter_secs(&self) -> Option<f64> {
        self.latency.jitter()
    }

    pub fn p95_secs(&self) -> Option<f64> {
        self.latency.p95()
    }

    pub fn snapshot(&self) -> LatencySnapshot {
        self.latency.snapshot()
    }
}

/// Per-link stats snapshot, suitable for scheduler/control-plane reporting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct LinkStats {
    pub peer_id: String,
    pub rtt: LatencySnapshot,
    pub bandwidth_bps: Option<f64>,
    pub loss_ppm: u32,
    pub inflight_frames: u32,
    pub queue_depth: u32,
    pub bytes_sent: u64,
    pub bytes_received: u64,
    pub last_error: Option<String>,
}

impl LinkStats {
    /// Minimal scheduler hook: returns true when jitter/loss/timeout proxies
    /// indicate degraded network quality.
    pub fn degraded_for_scheduler(&self, jitter_high_us: u64, loss_high_ppm: u32) -> bool {
        let jitter_bad = self
            .rtt
            .stddev
            .map(|j| j.is_finite() && j * 1_000_000.0 >= jitter_high_us as f64)
            .unwrap_or(false);
        let loss_bad = self.loss_ppm >= loss_high_ppm;
        let timeout_bad = self.last_error.is_some();
        jitter_bad || loss_bad || timeout_bad
    }
}

/// Per-node stats snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct NodeStats {
    pub node_id: String,
    pub tokens_per_sec: Option<f64>,
    pub avg_ms_per_layer: Option<f64>,
    pub queue_depth: u32,
    pub inflight_requests: u32,
    pub memory: MemoryPressureSample,
    pub links: Vec<LinkStats>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPressureSource {
    Procfs,
    Fallback,
}

/// Best-effort memory pressure sample. On Linux/procfs fields may be populated;
/// on unsupported/unavailable platforms, `source` is `Fallback` and fields are None.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryPressureSample {
    pub source: MemoryPressureSource,
    pub total_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub rss_bytes: Option<u64>,
    /// available / total when known.
    pub available_ratio: Option<f64>,
    /// 1 - available/total when known; higher means more pressure.
    pub pressure_ratio: Option<f64>,
    pub minor_faults: Option<u64>,
    pub major_faults: Option<u64>,
    pub io_stall_ratio: Option<f64>,
    pub mapped_bytes: Option<u64>,
}

impl Default for MemoryPressureSample {
    fn default() -> Self {
        Self::fallback()
    }
}

impl MemoryPressureSample {
    pub fn fallback() -> Self {
        Self {
            source: MemoryPressureSource::Fallback,
            total_bytes: None,
            available_bytes: None,
            rss_bytes: None,
            available_ratio: None,
            pressure_ratio: None,
            minor_faults: None,
            major_faults: None,
            io_stall_ratio: None,
            mapped_bytes: None,
        }
    }

    pub fn is_pressured(&self, high_watermark: f32) -> bool {
        match self.pressure_ratio {
            Some(p) => p >= high_watermark as f64,
            None => false,
        }
    }

    pub fn has_io_pressure(&self, threshold: f64) -> bool {
        self.io_stall_ratio
            .filter(|v| v.is_finite())
            .map(|v| v >= threshold)
            .unwrap_or(false)
    }
}

/// Samples process/system memory pressure. Pure Rust, best-effort.
#[derive(Debug, Default, Clone, Copy)]
pub struct MemoryPressureSampler;

impl MemoryPressureSampler {
    pub fn sample(&self) -> MemoryPressureSample {
        sample_memory_pressure()
    }
}

pub fn sample_memory_pressure() -> MemoryPressureSample {
    #[cfg(target_os = "linux")]
    {
        if let Some(sample) = sample_procfs() {
            return sample;
        }
    }
    MemoryPressureSample::fallback()
}

#[cfg(target_os = "linux")]
fn sample_procfs() -> Option<MemoryPressureSample> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let total_bytes = parse_meminfo_kb(&meminfo, "MemTotal:").map(|kb| kb.saturating_mul(1024));
    let available_bytes = parse_meminfo_kb(&meminfo, "MemAvailable:")
        .or_else(|| parse_meminfo_kb(&meminfo, "MemFree:"))
        .map(|kb| kb.saturating_mul(1024));

    let (rss_bytes, minor_faults, major_faults) = sample_self_stat().unwrap_or((None, None, None));

    let (available_ratio, pressure_ratio) = match (total_bytes, available_bytes) {
        (Some(total), Some(avail)) if total > 0 => {
            let ratio = (avail as f64 / total as f64).clamp(0.0, 1.0);
            (Some(ratio), Some((1.0 - ratio).clamp(0.0, 1.0)))
        }
        _ => (None, None),
    };
    let io_stall_ratio = sample_io_stall_ratio();
    let mapped_bytes = Some(crate::weights::mapped_bytes());

    Some(MemoryPressureSample {
        source: MemoryPressureSource::Procfs,
        total_bytes,
        available_bytes,
        rss_bytes,
        available_ratio,
        pressure_ratio,
        minor_faults,
        major_faults,
        io_stall_ratio,
        mapped_bytes,
    })
}

#[cfg(target_os = "linux")]
fn parse_meminfo_kb(meminfo: &str, key: &str) -> Option<u64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            let kb = rest.split_whitespace().next()?;
            if let Ok(v) = kb.parse::<u64>() {
                return Some(v);
            }
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn sample_self_stat() -> Option<(Option<u64>, Option<u64>, Option<u64>)> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let after_comm = stat.rsplit_once(") ")?;
    let fields: Vec<&str> = after_comm.1.split_whitespace().collect();
    // /proc/[pid]/stat fields after comm: (3) state ... (10) minflt (12) majflt (24) rss
    // indexes in `fields` (starting at state=field 3): state=0, ppid=1, pgrp=2, session=3, tty_nr=4,
    // tpgid=5, flags=6, minflt=7, cminflt=8, majflt=9, cmajflt=10, utime=11, stime=12, ..., rss=21
    let minflt = fields.get(7).and_then(|v| v.parse::<u64>().ok());
    let majflt = fields.get(9).and_then(|v| v.parse::<u64>().ok());
    let rss_pages = fields.get(21).and_then(|v| v.parse::<i64>().ok());
    let page_size = page_size_bytes();
    let rss_bytes = rss_pages.and_then(|p| u64::try_from(p).ok()).map(|p| p.saturating_mul(page_size));
    Some((rss_bytes, minflt, majflt))
}

#[cfg(target_os = "linux")]
fn sample_io_stall_ratio() -> Option<f64> {
    let pressure = std::fs::read_to_string("/proc/pressure/io").ok()?;
    for line in pressure.lines() {
        if let Some(rest) = line.strip_prefix("some ") {
            for part in rest.split_whitespace() {
                if let Some(v) = part.strip_prefix("avg10=") {
                    let pct = v.parse::<f64>().ok()?;
                    if pct.is_finite() {
                        return Some((pct / 100.0).clamp(0.0, 1.0));
                    }
                }
            }
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn page_size_bytes() -> u64 {
    // Safe default; avoids libc dependency. Linux page size is almost always 4096.
    // We could parse /proc/self/smaps or auxv, but 4096 is an acceptable fallback.
    4096
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ewma_updates() {
        let mut e = Ewma::new(0.5);
        assert_eq!(e.value(), None);
        let v1 = e.update(10.0);
        assert_eq!(v1, 10.0);
        let v2 = e.update(20.0);
        assert!((v2 - 15.0).abs() < 1e-9, "v2={v2}");
    }

    #[test]
    fn latency_tracker_reports_stats() {
        let mut t = LatencyTracker::new(0.3, 16);
        for v in [10.0, 20.0, 30.0, 40.0, 50.0] {
            t.record(v);
        }
        assert_eq!(t.count(), 5);
        assert_eq!(t.min(), Some(10.0));
        assert_eq!(t.max(), Some(50.0));
        assert_eq!(t.mean(), Some(30.0));
        assert!(t.stddev().unwrap() > 0.0);
        assert!(t.p95().unwrap() >= 40.0);
        let snap = t.snapshot();
        assert_eq!(snap.count, 5);
        assert!(snap.ewma.is_some());
    }

    #[test]
    fn bandwidth_estimator_records() {
        let mut b = BandwidthEstimator::new(0.5);
        b.record_transfer(1_000_000, Duration::from_secs(1));
        let bps = b.bps().unwrap();
        assert!((bps - 1_000_000.0).abs() < 1e-6, "bps={bps}");
        assert_eq!(b.total_bytes(), 1_000_000);
    }

    #[test]
    fn rtt_tracker_records() {
        let mut r = RttTracker::new(0.4, 8);
        r.record_rtt(Duration::from_millis(10));
        r.record_rtt(Duration::from_millis(20));
        assert!(r.ewma_secs().unwrap() > 0.0);
        assert!(r.p95_secs().unwrap() >= 0.01);
    }

    #[test]
    fn memory_sampler_is_safe() {
        let sample = MemoryPressureSampler.sample();
        // Should never panic; on linux usually procfs.
        if let Some(ratio) = sample.pressure_ratio {
            assert!((0.0..=1.0).contains(&ratio), "ratio={ratio}");
        }
        if let Some(ratio) = sample.available_ratio {
            assert!((0.0..=1.0).contains(&ratio), "ratio={ratio}");
        }
        let _ = sample.is_pressured(0.9);
    }

    #[test]
    fn memory_fallback_shape() {
        let s = MemoryPressureSample::fallback();
        assert_eq!(s.source, MemoryPressureSource::Fallback);
        assert!(s.total_bytes.is_none());
        assert!(!s.is_pressured(0.5));
    }
}
