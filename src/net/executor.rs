use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use crate::net::protocol::LayerRange;

/// Wire/in-memory boundary contract version. Bump when fields change incompatibly.
pub const BOUNDARY_VERSION: u32 = 1;

/// Flags carried with a boundary batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct BoundaryFlags {
    /// Batch contains logits (final stage output) rather than hidden activation.
    pub has_logits: bool,
    /// `emb` carries per-layer embedding (PLE) input for downstream layers.
    pub has_emb: bool,
    /// `mrope_pos` is populated and should be used instead of linear rope positions.
    pub has_mrope: bool,
}

/// Explicit activation/logits boundary passed between contiguous pipeline stages.
///
/// `x` holds raw `f32` activations in row-major order: `nt * n_embd * hc`
/// elements for hidden boundaries, or `nt * n_vocab` elements for logits.
/// `emb`, when present, holds `nt * n_embd_ple_or_n_embd` elements as required
/// by the model's PLE path. The layout is intentionally explicit and versioned
/// so transport and executor implementations can evolve without silent drift.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BoundaryBatch {
    pub version: u32,
    pub request_id: u64,
    /// Monotonic sequence number within a request.
    pub seq: u64,
    /// Number of tokens in this batch.
    pub nt: u32,
    /// KV position of the first token.
    pub pos: u32,
    /// RoPE position offset relative to KV position (image/multimodal prompts).
    pub rope_offset: i32,
    /// Optional M-RoPE positions: 8 i32s `[t,y,x,z, t,y,x,z]` as used by
    /// the GPU path when M-RoPE is active.
    pub mrope_pos: Vec<i32>,
    /// Hidden activation or logits payload as f32 values.
    pub x: Vec<f32>,
    /// Optional PLE/per-layer embedding payload as f32 values.
    pub emb: Option<Vec<f32>>,
    /// Layer range that produced this boundary `[start, end)`.
    pub layer_end: u32,
    pub layer_start: u32,
    pub n_embd: u32,
    pub flags: BoundaryFlags,
    /// Greedy draft tokens proposed by terminal stage (MTP/spec). Empty when none.
    #[serde(default)]
    pub draft_tokens: Vec<u32>,
    /// Input token IDs for this batch (used for MTP committed-state advance). Empty when unavailable.
    #[serde(default)]
    pub tokens: Vec<u32>,
}

impl Default for BoundaryBatch {
    fn default() -> Self {
        Self {
            version: BOUNDARY_VERSION,
            request_id: 0,
            seq: 0,
            nt: 0,
            pos: 0,
            rope_offset: 0,
            mrope_pos: Vec::new(),
            x: Vec::new(),
            emb: None,
            layer_end: 0,
            layer_start: 0,
            n_embd: 0,
            flags: BoundaryFlags::default(),
            draft_tokens: Vec::new(),
            tokens: Vec::new(),
        }
    }
}

impl BoundaryBatch {
    pub fn hidden(
        request_id: u64,
        seq: u64,
        nt: u32,
        pos: u32,
        n_embd: u32,
        layer_range: LayerRange,
        x: Vec<f32>,
    ) -> Self {
        Self {
            version: BOUNDARY_VERSION,
            request_id,
            seq,
            nt,
            pos,
            n_embd,
            layer_start: layer_range.start,
            layer_end: layer_range.end,
            x,
            ..Self::default()
        }
    }

    pub fn logits(
        request_id: u64,
        seq: u64,
        nt: u32,
        pos: u32,
        n_embd: u32,
        layer_range: LayerRange,
        x: Vec<f32>,
    ) -> Self {
        let mut b = Self::hidden(request_id, seq, nt, pos, n_embd, layer_range, x);
        b.flags.has_logits = true;
        b
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            self.version == BOUNDARY_VERSION,
            "unsupported boundary version {}",
            self.version
        );
        ensure!(
            self.layer_end >= self.layer_start,
            "invalid layer range {}..{}",
            self.layer_start,
            self.layer_end
        );
        ensure!(self.nt > 0, "boundary nt must be > 0");
        ensure!(self.n_embd > 0, "boundary n_embd must be > 0");
        if self.flags.has_mrope {
            ensure!(
                self.mrope_pos.len() == 8,
                "mrope_pos must contain 8 i32s, got {}",
                self.mrope_pos.len()
            );
        }
        if let Some(emb) = &self.emb {
            ensure!(
                self.flags.has_emb,
                "emb present but has_emb flag is not set"
            );
            ensure!(!emb.is_empty(), "emb must not be empty when present");
            ensure!(
                emb.len() % self.nt as usize == 0,
                "emb length {} not divisible by nt {}",
                emb.len(),
                self.nt
            );
        } else {
            ensure!(!self.flags.has_emb, "has_emb flag set but emb is missing");
        }
        let expected_min = self.nt as usize;
        ensure!(
            self.x.len() >= expected_min,
            "x payload too small: {} for nt {}",
            self.x.len(),
            self.nt
        );
        Ok(())
    }

    /// Raw payload bytes for transport framing. Uses native-endian f32 layout.
    pub fn x_bytes(&self) -> &[u8] {
        f32_slice_as_bytes(&self.x)
    }

    /// Raw PLE payload bytes for transport framing.
    pub fn emb_bytes(&self) -> Option<&[u8]> {
        self.emb.as_deref().map(f32_slice_as_bytes)
    }

    pub fn layer_range(&self) -> LayerRange {
        LayerRange {
            start: self.layer_start,
            end: self.layer_end,
        }
    }
}

fn f32_slice_as_bytes(v: &[f32]) -> &[u8] {
    // Safety: f32 has no padding and native-endian bytes are the intended wire
    // format for local/raw activation transport. Callers that need a specific
    // endianness must convert explicitly.
    unsafe {
        std::slice::from_raw_parts(
            v.as_ptr().cast::<u8>(),
            v.len() * std::mem::size_of::<f32>(),
        )
    }
}

/// Per-request execution state owned by an executor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct RequestState {
    pub request_id: u64,
    pub active: bool,
    pub next_seq: u64,
    pub pos: u32,
}

/// Lightweight executor stats snapshot for scheduler/telemetry hooks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ExecutorStats {
    pub requests_started: u64,
    pub requests_finished: u64,
    pub requests_cancelled: u64,
    pub steps_run: u64,
    pub tokens_processed: u64,
    pub last_step_ms: f64,
}

pub const SNAPSHOT_VERSION: u32 = 1;

/// Opaque state snapshot for safe-boundary migration/replay hooks.
/// Full KV transfer/replay is implemented in later phases; Phase 2A only defines
/// the contract shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StateSnapshot {
    pub version: u32,
    pub request_id: u64,
    pub layer_start: u32,
    pub layer_end: u32,
    pub pos: u32,
    /// Opaque serialized executor-owned state.
    pub bytes: Vec<u8>,
}

impl Default for StateSnapshot {
    fn default() -> Self {
        Self {
            version: SNAPSHOT_VERSION,
            request_id: 0,
            layer_start: 0,
            layer_end: 0,
            pos: 0,
            bytes: Vec::new(),
        }
    }
}

/// Stage execution contract for a contiguous model layer range.
///
/// Implementations own the runtime state needed for their range and expose a
/// boundary-based step interface. GPU and CPU implementations may have
/// different internal storage, but must honor the same boundary contract.
pub trait StageExecutor: Send {
    /// Contiguous layer range owned by this executor.
    fn range(&self) -> LayerRange;

    /// Prepare executor state for a new request.
    fn begin_request(&mut self, request_id: u64) -> anyhow::Result<()>;

    /// Import an upstream boundary batch into executor input buffers/state.
    fn import_boundary(&mut self, batch: &BoundaryBatch) -> anyhow::Result<()>;

    /// Run prefill for `nt` tokens currently imported.
    fn prefill_step(&mut self, nt: u32) -> anyhow::Result<()>;

    /// Run one decode step for the currently imported token.
    fn decode_step(&mut self) -> anyhow::Result<()>;

    /// Export boundary activations or logits for downstream consumption.
    fn export_boundary(&mut self, request_id: u64, seq: u64) -> anyhow::Result<BoundaryBatch>;

    /// Cancel request-local work. Implementations should drop queued work for the
    /// request and leave executor reusable for future requests.
    fn cancel(&mut self, request_id: u64) -> anyhow::Result<()>;

    /// Reset executor-local request/runtime state.
    fn reset(&mut self) -> anyhow::Result<()>;

    /// Snapshot request state at a safe boundary.
    fn snapshot_state(&self, request_id: u64) -> anyhow::Result<StateSnapshot> {
        let _ = request_id;
        bail!("state snapshot is not implemented for this executor yet")
    }

    /// Restore request state previously produced by `snapshot_state`.
    fn restore_state(&mut self, snapshot: &StateSnapshot) -> anyhow::Result<()> {
        let _ = snapshot;
        bail!("state restore is not implemented for this executor yet")
    }

    /// Return current lightweight stats.
    fn stats(&self) -> ExecutorStats;

    /// Greedy draft tokens proposed after last terminal decode (MTP/spec). Default: none.
    fn take_draft_tokens(&mut self) -> Vec<u32> {
        Vec::new()
    }

    /// Set number of draft tokens to propose on terminal decode. Default: ignore.
    fn set_mtp_draft_n(&mut self, _n: usize) {}

    /// Whether this executor supports speculative rollback. Default: false.
    fn supports_rollback(&self) -> bool {
        false
    }

    /// Save rollback point for speculative verification. Default: unsupported.
    fn save_rollback(&mut self) -> anyhow::Result<()> {
        bail!("rollback not supported for this executor")
    }

    /// Restore rollback point after speculative mismatch. Default: unsupported.
    fn restore_rollback(&mut self) -> anyhow::Result<()> {
        bail!("rollback not supported for this executor")
    }

    /// Discard rollback point after speculative accept. Default: no-op.
    fn clear_rollback(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_range() -> LayerRange {
        LayerRange { start: 2, end: 6 }
    }

    #[test]
    fn hidden_boundary_round_trip_fields() {
        let mut b = BoundaryBatch::hidden(7, 3, 2, 11, 4096, sample_range(), vec![1.0; 2 * 4096]);
        b.rope_offset = 5;
        b.mrope_pos = vec![11, 0, 1, 0, 12, 0, 2, 0];
        b.flags.has_mrope = true;
        b.emb = Some(vec![0.5; 2 * 4096]);
        b.flags.has_emb = true;
        b.validate().expect("valid boundary");
        let bytes = b.x_bytes();
        assert_eq!(bytes.len(), 2 * 4096 * std::mem::size_of::<f32>());
        assert_eq!(b.emb_bytes().unwrap().len(), bytes.len());
        assert_eq!(b.layer_range(), sample_range());
    }

    #[test]
    fn logits_boundary_sets_flag() {
        let b = BoundaryBatch::logits(1, 2, 1, 0, 128, sample_range(), vec![0.0; 32000]);
        assert!(b.flags.has_logits);
        b.validate().expect("valid logits boundary");
    }

    #[test]
    fn invalid_boundary_rejected() {
        let mut b = BoundaryBatch::hidden(1, 1, 2, 0, 16, sample_range(), vec![0.0; 32]);
        b.flags.has_mrope = true;
        let err = b.validate().unwrap_err().to_string();
        assert!(err.contains("mrope_pos"), "{err}");

        let mut b = BoundaryBatch::hidden(1, 1, 2, 0, 16, sample_range(), vec![0.0; 32]);
        b.emb = Some(vec![0.0; 32]);
        let err = b.validate().unwrap_err().to_string();
        assert!(err.contains("has_emb"), "{err}");
    }

    #[test]
    fn state_snapshot_default_is_extensible() {
        let s = StateSnapshot {
            request_id: 9,
            layer_start: 0,
            layer_end: 4,
            pos: 12,
            ..Default::default()
        };
        let json = serde_json::to_string(&s).expect("serialize");
        let back: StateSnapshot = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.request_id, 9);
        assert_eq!(back.layer_end, 4);
    }
}
