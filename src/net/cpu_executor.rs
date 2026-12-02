use anyhow::{anyhow, ensure};
use std::time::Instant;

use crate::model::{LayerState, Model, Mtp, State};
use crate::net::executor::{BoundaryBatch, ExecutorStats, RequestState, StageExecutor};
use crate::net::protocol::LayerRange;

/// CPU-backed contiguous range executor for main-engine models.
///
/// Supports normal, HC, and PLE models. The executor owns per-request runtime
/// state for its layer range and executes imported boundaries token-by-token.
#[derive(Clone)]
struct CpuRollback {
    layers: Vec<LayerState>,
    mtp: Option<Mtp>,
    ple_hist: Vec<f32>,
    request: RequestState,
    last_batch: Option<BoundaryBatch>,
    output_x: Option<Vec<f32>>,
    output_logits: Option<Vec<f32>>,
    draft_tokens: Vec<u32>,
}

pub struct CpuRangeExecutor<'a> {
    model: &'a Model<'a>,
    range: LayerRange,
    layers: Vec<LayerState>,
    request: RequestState,
    stats: ExecutorStats,
    last_batch: Option<BoundaryBatch>,
    output_x: Option<Vec<f32>>,
    output_logits: Option<Vec<f32>>,
    ple_hist: Vec<f32>,
    memory_budget_bytes: usize,
    mtp: Option<Mtp>,
    mtp_draft_n: usize,
    draft_tokens: Vec<u32>,
    rollback: Option<CpuRollback>,
    last_hid: Option<Vec<f32>>,
}

impl<'a> CpuRangeExecutor<'a> {
    pub fn new(
        model: &'a Model<'a>,
        range: LayerRange,
        memory_budget_bytes: usize,
    ) -> anyhow::Result<Self> {
        Self::validate_range(model, &range)?;
        let layers = State::layers_for_range(&model.cfg, range.start as usize, range.end as usize);
        let ple_hist = Self::new_ple_hist(model);
        let mtp = if range.end == model.cfg.n_layer as u32 && model.cfg.n_nextn > 0 {
            Some(Mtp::default())
        } else {
            None
        };
        let exec = Self {
            model,
            range,
            layers,
            request: RequestState::default(),
            stats: ExecutorStats::default(),
            last_batch: None,
            output_x: None,
            output_logits: None,
            ple_hist,
            memory_budget_bytes,
            mtp,
            mtp_draft_n: 0,
            draft_tokens: Vec::new(),
            rollback: None,
            last_hid: None,
        };
        exec.ensure_memory_budget()?;
        Ok(exec)
    }

    fn new_ple_hist(model: &Model<'_>) -> Vec<f32> {
        if model.cfg.n_embd_ple > 0 {
            vec![0f32; 9 * model.cfg.hc_n.max(1) * model.cfg.n_embd]
        } else {
            Vec::new()
        }
    }

    pub fn set_memory_budget_bytes(&mut self, bytes: usize) -> anyhow::Result<()> {
        self.memory_budget_bytes = bytes;
        self.ensure_memory_budget()
    }

    pub fn memory_budget_bytes(&self) -> usize {
        self.memory_budget_bytes
    }

    pub fn estimated_state_bytes(&self) -> usize {
        let layers: usize = self.layers.iter().map(layer_state_bytes).sum();
        let out_x = self
            .output_x
            .as_ref()
            .map(|v| v.capacity() * std::mem::size_of::<f32>())
            .unwrap_or(0);
        let out_logits = self
            .output_logits
            .as_ref()
            .map(|v| v.capacity() * std::mem::size_of::<f32>())
            .unwrap_or(0);
        let last = self
            .last_batch
            .as_ref()
            .map(boundary_batch_bytes)
            .unwrap_or(0);
        let ple = self.ple_hist.capacity() * std::mem::size_of::<f32>();
        layers + out_x + out_logits + last + ple
    }

    fn validate_range(model: &Model<'_>, range: &LayerRange) -> anyhow::Result<()> {
        ensure!(
            range.end > range.start,
            "empty layer range {}..{}",
            range.start,
            range.end
        );
        ensure!(
            range.end as usize <= model.cfg.n_layer,
            "layer range {}..{} out of bounds for {} layers",
            range.start,
            range.end,
            model.cfg.n_layer
        );
        ensure!(
            model.cfg.mhc_streams == 0,
            "CpuRangeExecutor unsupported for mHC models (mhc_streams={})",
            model.cfg.mhc_streams
        );
        ensure!(
            model.cfg.hc_n > 0 || model.cfg.n_embd_ple == 0,
            "CpuRangeExecutor unsupported for non-HC PLE models (n_embd_ple={})",
            model.cfg.n_embd_ple
        );
        Ok(())
    }

    fn ensure_memory_budget(&self) -> anyhow::Result<()> {
        if self.memory_budget_bytes == 0 {
            return Ok(());
        }
        let used = self.estimated_state_bytes();
        ensure!(
            used <= self.memory_budget_bytes,
            "CpuRangeExecutor state estimate {} bytes exceeds budget {} bytes (range {}..{})",
            used,
            self.memory_budget_bytes,
            self.range.start,
            self.range.end
        );
        Ok(())
    }

    fn ensure_request(&self, request_id: u64) -> anyhow::Result<()> {
        ensure!(self.request.active, "no active request");
        ensure!(
            self.request.request_id == request_id,
            "request mismatch: active {}, got {}",
            self.request.request_id,
            request_id
        );
        Ok(())
    }

    fn hidden_width(&self) -> usize {
        if self.model.cfg.hc_n > 0 {
            self.model.cfg.hc_n * self.model.cfg.n_embd
        } else {
            self.model.cfg.n_embd
        }
    }

    fn is_last_part(&self) -> bool {
        self.range.end as usize == self.model.cfg.n_layer
    }

    fn reset_layers(&mut self) {
        self.layers = State::layers_for_range(
            &self.model.cfg,
            self.range.start as usize,
            self.range.end as usize,
        );
        self.ple_hist = Self::new_ple_hist(self.model);
    }

    fn run_imported(&mut self, nt: u32) -> anyhow::Result<()> {
        let t0 = Instant::now();
        let nt_usize = nt as usize;
        let width = self.hidden_width();
        let emb_width = self.model.cfg.n_embd;
        let (batch_pos, batch_len, has_emb_flag, emb_present, emb_len) = {
            let batch = self
                .last_batch
                .as_ref()
                .ok_or_else(|| anyhow!("no boundary imported"))?;
            (
                batch.pos,
                batch.x.len(),
                batch.flags.has_emb,
                batch.emb.is_some(),
                batch.emb.as_ref().map(|e| e.len()).unwrap_or(0),
            )
        };
        ensure!(
            batch_len == nt_usize * width,
            "boundary x: got {}, expected {}",
            batch_len,
            nt_usize * width
        );
        if has_emb_flag || emb_present {
            ensure!(
                self.model.cfg.n_embd_ple > 0,
                "boundary emb supplied but model has no PLE/emb path"
            );
            ensure!(
                emb_len == nt_usize * emb_width,
                "boundary emb: got {}, expected {}",
                emb_len,
                nt_usize * emb_width
            );
        }

        self.output_logits = None;
        self.draft_tokens.clear();
        if self.is_last_part() {
            let batch_tokens = self.last_batch.as_ref().unwrap().tokens.clone();
            let can_commit_mtp = self.mtp.is_some() && batch_tokens.len() == nt_usize;
            if self.mtp.is_some() && batch_tokens.len() != nt_usize {
                // Without real tokens we cannot safely advance committed MTP state.
                self.mtp = Some(Mtp::default());
                self.draft_tokens.clear();
            }
            let mut logits_out = Vec::with_capacity(nt_usize * self.model.cfg.n_vocab);
            let mut last_hid = None;
            for t in 0..nt_usize {
                let (mut x, emb_slice, pos, rope_pos) = {
                    let batch = self.last_batch.as_ref().unwrap();
                    let x = batch.x[t * width..(t + 1) * width].to_vec();
                    let emb = batch
                        .emb
                        .as_ref()
                        .map(|e| &e[t * emb_width..(t + 1) * emb_width]);
                    let pos = batch.pos as usize + t;
                    let rope_pos = rope_pos_for(batch, pos);
                    (x, emb, pos, rope_pos)
                };
                self.model.forward_range_with_ple(
                    self.range.start as usize,
                    self.range.end as usize,
                    &mut x,
                    &mut self.layers,
                    pos,
                    rope_pos,
                    emb_slice,
                    Some(&mut self.ple_hist),
                )?;
                if can_commit_mtp {
                    let tok = batch_tokens[t];
                    if let Some(mtp) = self.mtp.as_mut() {
                        let _ = self.model.mtp_step(mtp, &x, tok);
                    }
                }
                if t + 1 == nt_usize {
                    last_hid = Some(x.clone());
                }
                let logits = self.model.output_logits(&x)?;
                logits_out.extend_from_slice(&logits);
            }
            self.output_x = None;
            self.last_hid = last_hid;
            self.output_logits = Some(logits_out);
            self.generate_mtp_drafts()?;
        } else {
            let mut out = vec![0.0f32; nt_usize * width];
            for t in 0..nt_usize {
                let (mut x, emb_slice, pos, rope_pos) = {
                    let batch = self.last_batch.as_ref().unwrap();
                    let x = batch.x[t * width..(t + 1) * width].to_vec();
                    let emb = batch
                        .emb
                        .as_ref()
                        .map(|e| &e[t * emb_width..(t + 1) * emb_width]);
                    let pos = batch.pos as usize + t;
                    let rope_pos = rope_pos_for(batch, pos);
                    (x, emb, pos, rope_pos)
                };
                self.model.forward_range_with_ple(
                    self.range.start as usize,
                    self.range.end as usize,
                    &mut x,
                    &mut self.layers,
                    pos,
                    rope_pos,
                    emb_slice,
                    Some(&mut self.ple_hist),
                )?;
                out[t * width..(t + 1) * width].copy_from_slice(&x);
            }
            self.output_x = Some(out);
        }

        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        self.stats.steps_run = self.stats.steps_run.saturating_add(1);
        self.stats.tokens_processed = self.stats.tokens_processed.saturating_add(nt as u64);
        self.stats.last_step_ms = dt;
        self.request.pos = batch_pos.saturating_add(nt);
        self.request.next_seq = self.request.next_seq.saturating_add(1);
        self.ensure_memory_budget()?;
        Ok(())
    }
}

impl<'a> StageExecutor for CpuRangeExecutor<'a> {
    fn range(&self) -> LayerRange {
        self.range.clone()
    }

    fn begin_request(&mut self, request_id: u64) -> anyhow::Result<()> {
        self.reset_layers();
        self.request = RequestState {
            request_id,
            active: true,
            next_seq: 0,
            pos: 0,
        };
        self.last_batch = None;
        self.output_x = None;
        self.output_logits = None;
        self.draft_tokens.clear();
        self.rollback = None;
        if self.is_last_part() && self.model.cfg.n_nextn > 0 {
            self.mtp = Some(Mtp::default());
        }
        self.stats.requests_started = self.stats.requests_started.saturating_add(1);
        self.ensure_memory_budget()?;
        Ok(())
    }

    fn import_boundary(&mut self, batch: &BoundaryBatch) -> anyhow::Result<()> {
        batch.validate()?;
        self.ensure_request(batch.request_id)?;
        ensure!(
            batch.layer_end == self.range.start,
            "boundary layer_end {} does not match executor start {}",
            batch.layer_end,
            self.range.start
        );
        ensure!(
            batch.n_embd == self.model.cfg.n_embd as u32,
            "boundary n_embd {} != model n_embd {}",
            batch.n_embd,
            self.model.cfg.n_embd
        );
        ensure!(
            !batch.flags.has_logits,
            "CpuRangeExecutor cannot import logits boundary"
        );
        let width = self.hidden_width();
        ensure!(
            batch.x.len() == batch.nt as usize * width,
            "boundary x: got {}, expected {}",
            batch.x.len(),
            batch.nt as usize * width
        );
        if batch.flags.has_emb || batch.emb.is_some() {
            ensure!(
                self.model.cfg.n_embd_ple > 0,
                "boundary emb supplied but model has no PLE/emb path"
            );
        }
        self.request.pos = batch.pos;
        self.last_batch = Some(batch.clone());
        self.output_x = None;
        self.output_logits = None;
        Ok(())
    }

    fn prefill_step(&mut self, nt: u32) -> anyhow::Result<()> {
        ensure!(self.request.active, "no active request");
        let batch = self
            .last_batch
            .as_ref()
            .ok_or_else(|| anyhow!("no boundary imported"))?;
        ensure!(
            batch.nt == nt,
            "prefill nt mismatch: imported {}, got {}",
            batch.nt,
            nt
        );
        self.run_imported(nt)
    }

    fn decode_step(&mut self) -> anyhow::Result<()> {
        ensure!(self.request.active, "no active request");
        let batch = self
            .last_batch
            .as_ref()
            .ok_or_else(|| anyhow!("no boundary imported"))?;
        ensure!(batch.nt == 1, "decode_step expects nt==1, got {}", batch.nt);
        self.run_imported(1)
    }

    fn export_boundary(&mut self, request_id: u64, seq: u64) -> anyhow::Result<BoundaryBatch> {
        self.ensure_request(request_id)?;
        let last = self
            .last_batch
            .as_ref()
            .ok_or_else(|| anyhow!("no boundary imported"))?;
        let nt = last.nt;
        let pos = last.pos;
        let n_embd = self.model.cfg.n_embd as u32;
        if self.is_last_part() {
            let logits = self
                .output_logits
                .clone()
                .ok_or_else(|| anyhow!("no logits produced"))?;
            let mut out =
                BoundaryBatch::logits(request_id, seq, nt, pos, n_embd, self.range.clone(), logits);
            out.rope_offset = last.rope_offset;
            out.mrope_pos = last.mrope_pos.clone();
            out.flags.has_mrope = last.flags.has_mrope;
            out.draft_tokens = std::mem::take(&mut self.draft_tokens);
            return Ok(out);
        }
        let x = self
            .output_x
            .clone()
            .ok_or_else(|| anyhow!("no hidden output produced"))?;
        let mut out =
            BoundaryBatch::hidden(request_id, seq, nt, pos, n_embd, self.range.clone(), x);
        out.rope_offset = last.rope_offset;
        out.mrope_pos = last.mrope_pos.clone();
        out.flags.has_mrope = last.flags.has_mrope;
        out.tokens = last.tokens.clone();
        Ok(out)
    }

    fn cancel(&mut self, request_id: u64) -> anyhow::Result<()> {
        if self.request.active && self.request.request_id == request_id {
            self.request.active = false;
            self.last_batch = None;
            self.output_x = None;
            self.output_logits = None;
            self.draft_tokens.clear();
            self.rollback = None;
            self.stats.requests_cancelled = self.stats.requests_cancelled.saturating_add(1);
        }
        Ok(())
    }

    fn reset(&mut self) -> anyhow::Result<()> {
        if self.request.active {
            self.stats.requests_finished = self.stats.requests_finished.saturating_add(1);
        }
        self.reset_layers();
        self.request = RequestState::default();
        self.last_batch = None;
        self.output_x = None;
        self.output_logits = None;
        self.draft_tokens.clear();
        self.rollback = None;
        self.last_hid = None;
        if self.is_last_part() && self.model.cfg.n_nextn > 0 {
            self.mtp = Some(Mtp::default());
        }
        Ok(())
    }

    fn stats(&self) -> ExecutorStats {
        self.stats.clone()
    }

    fn take_draft_tokens(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.draft_tokens)
    }

    fn set_mtp_draft_n(&mut self, n: usize) {
        self.mtp_draft_n = n;
    }

    fn supports_rollback(&self) -> bool {
        true
    }

    fn save_rollback(&mut self) -> anyhow::Result<()> {
        self.rollback = Some(CpuRollback {
            layers: self.layers.clone(),
            mtp: self.mtp.clone(),
            ple_hist: self.ple_hist.clone(),
            request: self.request.clone(),
            last_batch: self.last_batch.clone(),
            output_x: self.output_x.clone(),
            output_logits: self.output_logits.clone(),
            draft_tokens: self.draft_tokens.clone(),
        });
        Ok(())
    }

    fn restore_rollback(&mut self) -> anyhow::Result<()> {
        let rb = self
            .rollback
            .clone()
            .ok_or_else(|| anyhow!("no rollback snapshot"))?;
        self.layers = rb.layers;
        self.mtp = rb.mtp;
        self.ple_hist = rb.ple_hist;
        self.request = rb.request;
        self.last_batch = rb.last_batch;
        self.output_x = rb.output_x;
        self.output_logits = rb.output_logits;
        self.draft_tokens = rb.draft_tokens;
        self.last_hid = None;
        Ok(())
    }

    fn clear_rollback(&mut self) {
        self.rollback = None;
    }
}

impl<'a> CpuRangeExecutor<'a> {
    fn generate_mtp_drafts(&mut self) -> anyhow::Result<()> {
        if self.mtp_draft_n == 0 {
            self.draft_tokens.clear();
            return Ok(());
        }
        let Some(mtp_snapshot) = self.mtp.clone() else {
            self.draft_tokens.clear();
            return Ok(());
        };
        let Some(hid) = self.last_hid.as_ref() else {
            self.draft_tokens.clear();
            return Ok(());
        };
        let Some(logits) = self.output_logits.as_ref() else {
            self.draft_tokens.clear();
            return Ok(());
        };
        let n_vocab = self.model.cfg.n_vocab;
        if logits.len() < n_vocab {
            self.draft_tokens.clear();
            return Ok(());
        }
        let cur_pos = {
            let b = self
                .last_batch
                .as_ref()
                .ok_or_else(|| anyhow!("no batch"))?;
            (b.pos + b.nt) as usize
        };
        if mtp_snapshot.pos != cur_pos {
            // Committed MTP desynced; reset speculative state rather than drafting from corrupt KV.
            self.mtp = Some(Mtp::default());
            self.draft_tokens.clear();
            return Ok(());
        }
        let last_logits = &logits[logits.len() - n_vocab..];
        let mut token = argmax_f32(last_logits) as u32;
        let mut hid_cur = hid.clone();
        let mut drafts = Vec::with_capacity(self.mtp_draft_n);
        {
            let mtp = self.mtp.as_mut().expect("mtp checked present");
            for _ in 0..self.mtp_draft_n {
                let (dl, nh) = self.model.mtp_step(mtp, &hid_cur, token);
                let dt = argmax_f32(&dl) as u32;
                drafts.push(dt);
                token = dt;
                hid_cur = nh;
            }
        }
        self.mtp = Some(mtp_snapshot);
        self.draft_tokens = drafts;
        Ok(())
    }
}

fn argmax_f32(x: &[f32]) -> usize {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate() {
        if v > bv || (v == bv && i < bi) {
            bv = v;
            bi = i;
        }
    }
    bi
}

fn rope_pos_for(batch: &BoundaryBatch, pos: usize) -> [i32; 4] {
    if batch.flags.has_mrope && batch.mrope_pos.len() == 8 {
        let delta = pos.saturating_sub(batch.pos as usize) as i32;
        let m = &batch.mrope_pos;
        [m[0] + delta, m[1] + delta, m[2] + delta, m[3] + delta]
    } else {
        let p = pos as i32 + batch.rope_offset;
        [p, p, p, p]
    }
}

fn layer_state_bytes(ls: &LayerState) -> usize {
    match ls {
        LayerState::Recurrent { conv, s } => {
            (conv.capacity() + s.capacity()) * std::mem::size_of::<f32>()
        }
        LayerState::Attn { k, v, ik } => {
            (k.capacity() + v.capacity() + ik.capacity()) * std::mem::size_of::<f32>()
        }
    }
}

fn boundary_batch_bytes(b: &BoundaryBatch) -> usize {
    b.x.capacity() * std::mem::size_of::<f32>()
        + b.emb
            .as_ref()
            .map(|e| e.capacity() * std::mem::size_of::<f32>())
            .unwrap_or(0)
        + b.mrope_pos.capacity() * std::mem::size_of::<i32>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{LayerKind, ModelConfig};
    use crate::gguf::Gguf;
    use crate::model::Model;
    use std::path::Path;

    fn tiny_cfg(n_layer: usize) -> ModelConfig {
        ModelConfig {
            arch: "qwen3".to_string(),
            n_layer,
            n_nextn: 0,
            n_embd: 64,
            n_head: 1,
            n_head_kv: 1,
            head_dim: 64,
            n_rot: 64,
            mrope_sections: None,
            rope_base: 1_000_000.0,
            eps: 1e-6,
            n_vocab: 8,
            n_ff: 64,
            n_expert: 0,
            n_expert_used: 0,
            n_ff_exp: 0,
            n_ff_shexp: 0,
            n_dense: 0,
            expert_weights_scale: 0.0,
            router_sigmoid: false,
            hadamard: None,
            n_swa: 0,
            swa: Vec::new(),
            rope_layer: vec![true; n_layer],
            attn_sinks: false,
            ssm_d_inner: 0,
            ssm_d_state: 0,
            ssm_n_group: 0,
            ssm_dt_rank: 0,
            ssm_conv: 0,
            hc_n: 0,
            hc_rank: 0,
            mhc_streams: 0,
            mhc_layer_kinds: Vec::new(),
            phys_layer: (0..n_layer).collect(),
            n_embd_ple: 0,
            idx_n_head: 0,
            idx_head_dim: 0,
            idx_top_k: 0,
            layers: vec![LayerKind::Attn; n_layer],
            q_gate: false,
            k_interleave: false,
            aliases: &[],
            eagle3: None,
            dflash: None,
        }
    }

    fn write_f32(buf: &mut Vec<u8>, v: f32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_f32_tensor(body: &mut Vec<u8>, vals: &[f32]) -> (u64, u64) {
        let off = body.len() as u64;
        for &v in vals {
            write_f32(body, v);
        }
        let len = (vals.len() * 4) as u64;
        while body.len() % 32 != 0 {
            body.push(0);
        }
        (off, len)
    }

    fn make_tiny_qwen3_model(path: &Path, n_layer: usize) {
        use std::io::Write;
        let cfg = tiny_cfg(n_layer);
        let mut kvs = Vec::new();
        let w_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let w_kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            w_str(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            w_str(b, v);
        };
        let w_kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            w_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let w_kv_f32 = |b: &mut Vec<u8>, k: &str, v: f32| {
            w_str(b, k);
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        w_kv_str(&mut kvs, "general.architecture", "qwen3");
        w_kv_u32(&mut kvs, "qwen3.block_count", cfg.n_layer as u32);
        w_kv_u32(&mut kvs, "qwen3.embedding_length", cfg.n_embd as u32);
        w_kv_u32(&mut kvs, "qwen3.feed_forward_length", cfg.n_ff as u32);
        w_kv_u32(&mut kvs, "qwen3.attention.head_count", cfg.n_head as u32);
        w_kv_u32(
            &mut kvs,
            "qwen3.attention.head_count_kv",
            cfg.n_head_kv as u32,
        );
        w_kv_u32(&mut kvs, "qwen3.attention.key_length", cfg.head_dim as u32);
        w_kv_f32(&mut kvs, "qwen3.attention.layer_norm_rms_epsilon", cfg.eps);
        w_kv_f32(&mut kvs, "qwen3.rope.freq_base", cfg.rope_base);

        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut add = |name: &str, dims: &[u64], vals: Vec<f32>| {
            let (off, _len) = push_f32_tensor(&mut body, &vals);
            w_str(&mut hdr, name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&0u32.to_le_bytes()); // F32
            hdr.extend_from_slice(&off.to_le_bytes());
        };

        let n_embd = cfg.n_embd;
        let n_ff = cfg.n_ff;
        let n_vocab = cfg.n_vocab;
        let mut seed = 1u32;
        let mut rnd = |scale: f32, n: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let u = ((seed >> 8) as f32) / ((1u32 << 24) as f32);
                out.push((u * 2.0 - 1.0) * scale);
            }
            out
        };
        let ones = |n: usize| vec![1.0f32; n];
        add(
            "token_embd.weight",
            &[n_embd as u64, n_vocab as u64],
            rnd(0.02, n_embd * n_vocab),
        );
        add("output_norm.weight", &[n_embd as u64], ones(n_embd));
        add(
            "output.weight",
            &[n_embd as u64, n_vocab as u64],
            rnd(0.02, n_embd * n_vocab),
        );
        for il in 0..n_layer {
            add(
                &format!("blk.{il}.attn_norm.weight"),
                &[n_embd as u64],
                ones(n_embd),
            );
            add(
                &format!("blk.{il}.post_attention_norm.weight"),
                &[n_embd as u64],
                ones(n_embd),
            );
            add(
                &format!("blk.{il}.attn_q_norm.weight"),
                &[n_embd as u64],
                ones(n_embd),
            );
            add(
                &format!("blk.{il}.attn_k_norm.weight"),
                &[n_embd as u64],
                ones(n_embd),
            );
            add(
                &format!("blk.{il}.attn_q.weight"),
                &[n_embd as u64, n_embd as u64],
                rnd(0.02, n_embd * n_embd),
            );
            add(
                &format!("blk.{il}.attn_k.weight"),
                &[n_embd as u64, n_embd as u64],
                rnd(0.02, n_embd * n_embd),
            );
            add(
                &format!("blk.{il}.attn_v.weight"),
                &[n_embd as u64, n_embd as u64],
                rnd(0.02, n_embd * n_embd),
            );
            add(
                &format!("blk.{il}.attn_output.weight"),
                &[n_embd as u64, n_embd as u64],
                rnd(0.02, n_embd * n_embd),
            );
            add(
                &format!("blk.{il}.ffn_gate.weight"),
                &[n_embd as u64, n_ff as u64],
                rnd(0.02, n_embd * n_ff),
            );
            add(
                &format!("blk.{il}.ffn_up.weight"),
                &[n_embd as u64, n_ff as u64],
                rnd(0.02, n_embd * n_ff),
            );
            add(
                &format!("blk.{il}.ffn_down.weight"),
                &[n_ff as u64, n_embd as u64],
                rnd(0.02, n_ff * n_embd),
            );
        }

        let n_tensors = 3u64 + n_layer as u64 * 11;
        let n_kv = 9u64;
        let mut gg = Vec::new();
        gg.extend_from_slice(b"GGUF");
        gg.extend_from_slice(&3u32.to_le_bytes());
        gg.extend_from_slice(&n_tensors.to_le_bytes());
        gg.extend_from_slice(&n_kv.to_le_bytes());
        gg.extend_from_slice(&kvs);
        gg.extend_from_slice(&hdr);
        while gg.len() % 32 != 0 {
            gg.push(0);
        }
        gg.extend_from_slice(&body);
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&gg).unwrap();
    }

    #[test]
    fn cpu_range_executor_rejects_unsupported_and_invalid_ranges() {
        let dir = std::env::temp_dir().join(format!("strata_cpu_exec_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tiny.gguf");
        make_tiny_qwen3_model(&p, 2);
        let g = Gguf::open(&p).unwrap();
        let mut m = Model::load(&g).unwrap();

        assert!(CpuRangeExecutor::new(&m, LayerRange { start: 0, end: 1 }, 0).is_ok());
        assert!(CpuRangeExecutor::new(&m, LayerRange { start: 1, end: 1 }, 0).is_err());
        assert!(CpuRangeExecutor::new(&m, LayerRange { start: 0, end: 3 }, 0).is_err());

        m.cfg.hc_n = 1;
        assert!(CpuRangeExecutor::new(&m, LayerRange { start: 0, end: 1 }, 0).is_ok());

        m.cfg.hc_n = 0;
        m.cfg.mhc_streams = 2;
        let err = match CpuRangeExecutor::new(&m, LayerRange { start: 0, end: 1 }, 0) {
            Ok(_) => panic!("expected mhc_streams error"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("mhc_streams"), "{err}");

        m.cfg.mhc_streams = 0;
        m.cfg.n_embd_ple = 8;
        let err = match CpuRangeExecutor::new(&m, LayerRange { start: 0, end: 1 }, 0) {
            Ok(_) => panic!("expected PLE error"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("PLE"), "{err}");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn cpu_range_executor_boundary_wiring_and_budget() {
        let dir = std::env::temp_dir().join(format!("strata_cpu_wire_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tiny.gguf");
        make_tiny_qwen3_model(&p, 4);
        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();

        let mut e0 = CpuRangeExecutor::new(&m, LayerRange { start: 0, end: 2 }, 0).unwrap();
        e0.begin_request(7).unwrap();
        let emb = m.embed(1);
        let b0 = BoundaryBatch::hidden(
            7,
            0,
            1,
            0,
            m.cfg.n_embd as u32,
            LayerRange { start: 0, end: 0 },
            emb,
        );
        e0.import_boundary(&b0).unwrap();
        e0.decode_step().unwrap();
        let mid = e0.export_boundary(7, 1).unwrap();
        assert!(!mid.flags.has_logits);
        assert_eq!(mid.x.len(), m.cfg.n_embd);
        assert_eq!(mid.layer_start, 0);
        assert_eq!(mid.layer_end, 2);

        let mut e1 = CpuRangeExecutor::new(&m, LayerRange { start: 2, end: 4 }, 0).unwrap();
        e1.begin_request(7).unwrap();
        e1.import_boundary(&mid).unwrap();
        e1.decode_step().unwrap();
        let out = e1.export_boundary(7, 2).unwrap();
        assert!(out.flags.has_logits);
        assert_eq!(out.x.len(), m.cfg.n_vocab);

        let budget = e0.estimated_state_bytes();
        e0.set_memory_budget_bytes(budget).unwrap();
        let err = e0
            .set_memory_budget_bytes(budget.saturating_sub(1))
            .unwrap_err()
            .to_string();
        assert!(err.contains("exceeds budget"), "{err}");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn cpu_range_executor_split_matches_full_model() {
        let dir = std::env::temp_dir().join(format!("strata_cpu_split_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tiny.gguf");
        make_tiny_qwen3_model(&p, 4);
        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();

        let prompt = [1u32, 3, 5, 2, 7];
        let mut st = State::new(&m.cfg);
        let mut full_logits = Vec::new();
        for &t in &prompt {
            full_logits = m.step(&mut st, t);
        }
        for _ in 0..4 {
            let t = crate::ops::argmax(&full_logits) as u32;
            full_logits = m.step(&mut st, t);
        }

        let mut e0 = CpuRangeExecutor::new(&m, LayerRange { start: 0, end: 2 }, 0).unwrap();
        let mut e1 = CpuRangeExecutor::new(&m, LayerRange { start: 2, end: 4 }, 0).unwrap();
        e0.begin_request(42).unwrap();
        e1.begin_request(42).unwrap();
        let mut logits = Vec::new();
        let mut seq = 0u64;
        for (i, &tok) in prompt.iter().enumerate() {
            let emb = m.embed(tok);
            let b0 = BoundaryBatch::hidden(
                42,
                seq,
                1,
                i as u32,
                m.cfg.n_embd as u32,
                LayerRange { start: 0, end: 0 },
                emb,
            );
            e0.import_boundary(&b0).unwrap();
            if i == 0 {
                e0.prefill_step(1).unwrap();
            } else {
                e0.decode_step().unwrap();
            }
            let b1 = e0.export_boundary(42, seq + 1).unwrap();
            seq += 2;
            e1.import_boundary(&b1).unwrap();
            e1.decode_step().unwrap();
            let out = e1.export_boundary(42, seq).unwrap();
            seq += 1;
            assert!(out.flags.has_logits);
            logits = out.x;
        }
        let mut cur_pos = prompt.len() as u32;
        for _ in 0..4 {
            let tok = crate::ops::argmax(&logits) as u32;
            let emb = m.embed(tok);
            let b0 = BoundaryBatch::hidden(
                42,
                seq,
                1,
                cur_pos,
                m.cfg.n_embd as u32,
                LayerRange { start: 0, end: 0 },
                emb,
            );
            e0.import_boundary(&b0).unwrap();
            e0.decode_step().unwrap();
            let b1 = e0.export_boundary(42, seq + 1).unwrap();
            seq += 2;
            e1.import_boundary(&b1).unwrap();
            e1.decode_step().unwrap();
            let out = e1.export_boundary(42, seq).unwrap();
            seq += 1;
            logits = out.x;
            cur_pos += 1;
        }

        let diff = logits
            .iter()
            .zip(&full_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-4, "split logits differ by {diff}");
        assert_eq!(
            crate::ops::argmax(&logits),
            crate::ops::argmax(&full_logits)
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
