use anyhow::{anyhow, ensure};
use std::time::Instant;

use crate::backend::Backend;
use crate::gpu_model::GpuModel;
use crate::model::Model;
use crate::net::executor::{BoundaryBatch, ExecutorStats, RequestState, StageExecutor};
use crate::net::protocol::LayerRange;

/// GPU-backed contiguous range executor wrapping `GpuModel` split parts.
///
/// The wrapped `GpuModel` must be loaded as a standalone range part (no
/// in-process `next`). This preserves existing split behavior while allowing a
/// network transport to move boundaries between stages.
pub struct GpuRangeExecutor<'a> {
    model: GpuModel<'a>,
    request: RequestState,
    stats: ExecutorStats,
    last_batch: Option<BoundaryBatch>,
}

impl<'a> GpuRangeExecutor<'a> {
    /// Wrap an already loaded standalone range part.
    pub fn new(model: GpuModel<'a>) -> anyhow::Result<Self> {
        ensure!(
            model.is_last_part(),
            "GpuRangeExecutor requires a standalone range part (no in-process next)"
        );
        Ok(Self {
            model,
            request: RequestState::default(),
            stats: ExecutorStats::default(),
            last_batch: None,
        })
    }

    /// Load a contiguous GPU range as a standalone executor part.
    pub fn load_range(
        m: &'a Model<'a>,
        gpu: Box<dyn Backend>,
        ctx: usize,
        chunk: usize,
        vram_margin: usize,
        k: usize,
        range: std::ops::Range<usize>,
        ns: usize,
    ) -> anyhow::Result<Self> {
        let model = GpuModel::load_range_part(m, gpu, ctx, chunk, vram_margin, k, range, ns)?;
        Self::new(model)
    }

    pub fn inner(&self) -> &GpuModel<'a> {
        &self.model
    }

    pub fn inner_mut(&mut self) -> &mut GpuModel<'a> {
        &mut self.model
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

    fn run_imported(&mut self, nt: u32) -> anyhow::Result<()> {
        let t0 = Instant::now();
        self.model.run_range_step(nt as usize)?;
        self.model.advance_range_step(nt as usize)?;
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        self.stats.steps_run = self.stats.steps_run.saturating_add(1);
        self.stats.tokens_processed = self.stats.tokens_processed.saturating_add(nt as u64);
        self.stats.last_step_ms = dt;
        self.request.pos = self.request.pos.saturating_add(nt);
        self.request.next_seq = self.request.next_seq.saturating_add(1);
        Ok(())
    }
}

impl<'a> StageExecutor for GpuRangeExecutor<'a> {
    fn range(&self) -> LayerRange {
        let r = self.model.owned_layer_range();
        LayerRange {
            start: r.start as u32,
            end: r.end as u32,
        }
    }

    fn begin_request(&mut self, request_id: u64) -> anyhow::Result<()> {
        self.model.reset()?;
        self.request = RequestState {
            request_id,
            active: true,
            next_seq: 0,
            pos: 0,
        };
        self.last_batch = None;
        self.stats.requests_started = self.stats.requests_started.saturating_add(1);
        Ok(())
    }

    fn import_boundary(&mut self, batch: &BoundaryBatch) -> anyhow::Result<()> {
        batch.validate()?;
        self.ensure_request(batch.request_id)?;
        let mrope = if batch.flags.has_mrope {
            Some(batch.mrope_pos.as_slice())
        } else {
            None
        };
        self.model.import_boundary_hidden(
            &batch.x,
            batch.emb.as_deref(),
            batch.nt as usize,
            batch.pos as usize,
            batch.rope_offset,
            mrope,
        )?;
        self.request.pos = batch.pos;
        self.last_batch = Some(batch.clone());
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
        let range = self.range();
        let n_embd = self.model.model_n_embd() as u32;
        if self.model.produces_logits() {
            let logits = self.model.export_logits_boundary(nt as usize)?;
            let mut out = BoundaryBatch::logits(request_id, seq, nt, pos, n_embd, range, logits);
            out.rope_offset = last.rope_offset;
            out.mrope_pos = last.mrope_pos.clone();
            out.flags.has_mrope = last.flags.has_mrope;
            return Ok(out);
        }
        let (x, emb) = self.model.export_hidden_boundary(nt as usize)?;
        let mut out = BoundaryBatch::hidden(request_id, seq, nt, pos, n_embd, range, x);
        out.rope_offset = last.rope_offset;
        out.mrope_pos = last.mrope_pos.clone();
        out.flags.has_mrope = last.flags.has_mrope;
        out.tokens = last.tokens.clone();
        if let Some(emb) = emb {
            out.emb = Some(emb);
            out.flags.has_emb = true;
        }
        Ok(out)
    }

    fn cancel(&mut self, request_id: u64) -> anyhow::Result<()> {
        if self.request.active && self.request.request_id == request_id {
            self.request.active = false;
            self.stats.requests_cancelled = self.stats.requests_cancelled.saturating_add(1);
        }
        Ok(())
    }

    fn reset(&mut self) -> anyhow::Result<()> {
        self.model.reset()?;
        if self.request.active {
            self.stats.requests_finished = self.stats.requests_finished.saturating_add(1);
        }
        self.request = RequestState::default();
        self.last_batch = None;
        Ok(())
    }

    fn stats(&self) -> ExecutorStats {
        self.stats.clone()
    }
}
