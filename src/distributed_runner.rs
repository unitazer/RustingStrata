use anyhow::Context;
use rusting_strata::model::Model;
use rusting_strata::{say, term};
use std::time::{Duration, Instant};

pub(crate) type LocalReloadFactory<'a> = Box<
    dyn FnMut(
            rusting_strata::net::protocol::LayerRange,
        )
            -> anyhow::Result<Box<dyn rusting_strata::net::executor::StageExecutor + Send + 'a>>
        + Send
        + 'a,
>;

pub(crate) struct DistributedRunner<'a> {
    pub(crate) model: &'a Model<'a>,
    pub(crate) local: Box<dyn rusting_strata::net::executor::StageExecutor + Send + 'a>,
    pub(crate) remote: Option<std::sync::Arc<rusting_strata::net::head::HeadRuntime>>,
    pub(crate) total_layers: u32,
    pub(crate) n_embd: u32,
    pub(crate) request_id: u64,
    pub(crate) request_id_alloc: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pub(crate) pos: u32,
    pub(crate) seq: u64,
    pub(crate) next_seq: u64,
    pub(crate) cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub(crate) scheduler: Option<rusting_strata::net::scheduler::Scheduler>,
    pub(crate) scheduler_assignments: Vec<rusting_strata::net::partition::Assignment>,
    pub(crate) scheduler_model_id: String,
    pub(crate) scheduler_node_id: String,
    pub(crate) scheduler_local_range: std::ops::Range<u32>,
    pub(crate) network_stats: std::sync::Arc<std::sync::Mutex<Option<serde_json::Value>>>,
    pub(crate) local_reload: Option<LocalReloadFactory<'a>>,
    pub(crate) assignment_generation: u64,
    pub(crate) ple_layers: Vec<u32>,
    pub(crate) require_rank0_ple: bool,
    pub(crate) local_has_ple_table: bool,
    pub(crate) local_storage_backed: bool,
    pub(crate) local_storage_tier: rusting_strata::net::config::StorageTier,
    pub(crate) pending_events: Vec<rusting_strata::net::head::HeadEvent>,
    pub(crate) fatal_error: Option<String>,
    pub(crate) ple_prev: [i64; 2],
    pub(crate) last_draft_tokens: Vec<u32>,
    pub(crate) mtp_draft_n: usize,
    pub(crate) stage_timing: rusting_strata::net::telemetry::StageTimingTracker,
    pub(crate) last_stage_sample: Option<rusting_strata::net::telemetry::StageTimingSample>,
}

pub(crate) fn alloc_monotonic_request_id(
    counter: &std::sync::atomic::AtomicU64,
    active: &mut u64,
) -> u64 {
    loop {
        let cur = counter.load(std::sync::atomic::Ordering::Relaxed);
        let next = if cur == u64::MAX { 1 } else { cur + 1 };
        if counter
            .compare_exchange(
                cur,
                next,
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
            )
            .is_ok()
        {
            *active = next;
            return next;
        }
    }
}

impl<'a> DistributedRunner<'a> {
    pub(crate) fn next_request_id(&mut self) -> u64 {
        alloc_monotonic_request_id(&self.request_id_alloc, &mut self.request_id)
    }

    pub(crate) fn ensure_usable(&self) -> anyhow::Result<()> {
        Self::ensure_usable_state(&self.fatal_error)
    }

    pub(crate) fn ensure_usable_state(fatal_error: &Option<String>) -> anyhow::Result<()> {
        if let Some(reason) = fatal_error {
            anyhow::bail!(
                "distributed runner is unusable after fatal local executor failure: {reason}"
            );
        }
        Ok(())
    }

    pub(crate) fn poison(&mut self, reason: impl Into<String>) {
        if self.fatal_error.is_none() {
            self.fatal_error = Some(reason.into());
        }
        self.request_id = 0;
        self.pos = 0;
        self.seq = 0;
        self.next_seq = 1;
        self.pending_events.clear();
        self.last_draft_tokens.clear();
    }

    pub(crate) fn evaluate_scheduler_boundary(&mut self, request_id: u64) -> anyhow::Result<()> {
        if self.scheduler.is_none() {
            return Ok(());
        }
        if self.remote.is_none() {
            return Ok(());
        }
        let head_stats = self.remote.as_ref().unwrap().stats();
        let mut nodes = head_stats.scheduler_samples();
        let local_memory = rusting_strata::net::telemetry::MemoryPressureSampler.sample();
        let (stage_phase, stage_bucket, stage_ewma, last_stage) = {
            let last = self.last_stage_sample.clone();
            let (phase, bucket) = last
                .as_ref()
                .and_then(|s| s.phase_bucket())
                .map(|(p, b)| (Some(p), Some(b)))
                .unwrap_or((None, None));
            let ewma = match (phase, bucket) {
                (Some(p), Some(b)) => self.stage_timing.get(p, b),
                _ => None,
            };
            (phase, bucket, ewma, last)
        };
        let stage_ms_per_layer = stage_ewma
            .as_ref()
            .and_then(|e| e.ewma_ms_per_layer)
            .or_else(|| last_stage.as_ref().and_then(|s| s.ms_per_layer()))
            .filter(|v| v.is_finite() && *v > 0.0);
        let effective_stage_ms = stage_ewma
            .as_ref()
            .and_then(|e| e.ewma_effective_stage_ms)
            .or_else(|| last_stage.as_ref().map(|s| s.effective_stage_ms()))
            .filter(|v| v.is_finite() && *v > 0.0);
        let tokens_processed_window = last_stage.as_ref().map(|s| s.tokens_processed);
        let tokens_per_sec = last_stage.as_ref().and_then(per_sample_tokens_per_sec);
        nodes.push(rusting_strata::net::scheduler::SchedulerNodeSample {
            node_id: self.scheduler_node_id.clone(),
            current_range: Some(self.scheduler_local_range.clone()),
            tokens_per_sec,
            avg_ms_per_layer: stage_ms_per_layer,
            queue_depth: 0,
            inflight_requests: 0,
            executor_stall_ms: 0.0,
            mmap_faults: local_memory.major_faults,
            io_stall_ratio: local_memory.io_stall_ratio,
            storage_backed: self.local_storage_backed,
            storage_tier: self.local_storage_tier,
            memory: local_memory,
            has_ple_table: self.local_has_ple_table,
            phase: stage_phase,
            context_bucket: stage_bucket,
            input_wait_ms: last_stage.as_ref().map(|s| s.input_wait_ms.max(0.0)),
            compute_ms: last_stage.as_ref().map(|s| s.compute_ms.max(0.0)),
            memory_stall_ms: last_stage.as_ref().map(|s| s.memory_stall_ms.max(0.0)),
            output_send_ms: last_stage.as_ref().map(|s| s.output_send_ms.max(0.0)),
            queue_wait_ms: last_stage.as_ref().map(|s| s.queue_wait_ms.max(0.0)),
            effective_stage_ms,
            stage_ms_per_layer,
            kv_length: last_stage.as_ref().map(|s| s.kv_length),
            tokens_processed_window,
            ..Default::default()
        });
        let input = rusting_strata::net::scheduler::SchedulerInput {
            model_id: Some(self.scheduler_model_id.clone()),
            total_layers: self.total_layers,
            current_assignments: self.scheduler_assignments.clone(),
            nodes,
            ple_layers: self.ple_layers.clone(),
            require_rank0_ple: self.require_rank0_ple,
        };
        let eval_now = std::time::Instant::now();
        let decision_result = {
            let scheduler = self.scheduler.as_mut().expect("checked is_none above");
            scheduler.evaluate(&input, eval_now)
        };
        match decision_result {
            Ok(decision) => {
                let mut repartition = if decision.has_changes() {
                    "pending"
                } else {
                    "none"
                };
                say!(
                    "distributed scheduler: request_id={} model={} node={} range={}..{} triggers={} capacity_updates={} provisional={}",
                    request_id,
                    self.scheduler_model_id,
                    self.scheduler_node_id,
                    self.scheduler_local_range.start,
                    self.scheduler_local_range.end,
                    decision.triggers.len(),
                    decision.capacity_updates.len(),
                    decision.provisional_bootstrap
                );
                for t in &decision.triggers {
                    say!(
                        "distributed scheduler trigger: request_id={} model={} node={} kind={:?} detail={}",
                        request_id,
                        self.scheduler_model_id,
                        t.node_id.as_deref().unwrap_or(&self.scheduler_node_id),
                        t.kind,
                        t.detail
                    );
                }
                for u in &decision.capacity_updates {
                    say!(
                        "distributed scheduler capacity: request_id={} model={} node={} inflight_scale={:.3} max_layers={:?} reload_at_safe_boundary={} reason={}",
                        request_id,
                        self.scheduler_model_id,
                        u.node_id,
                        u.inflight_capacity_scale,
                        u.max_layers,
                        u.requires_reload_at_safe_boundary,
                        u.reason
                    );
                }
                if let Some(obs) = &decision.observation {
                    say!(
                        "distributed scheduler would_move: request_id={} model={} node={} would_move={} blocked={} applied={} reverted={} reason={} bottleneck={:?} target={:?} phase={:?} bucket={:?} improvement_pct={:?}",
                        request_id,
                        self.scheduler_model_id,
                        self.scheduler_node_id,
                        obs.would_move,
                        obs.blocked,
                        obs.applied,
                        obs.reverted,
                        obs.reason,
                        obs.bottleneck_node,
                        obs.target_node,
                        obs.phase,
                        obs.context_bucket,
                        obs.predicted_improvement_pct
                    );
                }
                if decision.has_changes() {
                    repartition = self.apply_scheduler_decision(request_id, &decision)?;
                    if let Some(scheduler) = self.scheduler.as_mut() {
                        scheduler.commit_decision(&decision, eval_now);
                    }
                } else {
                    // No plan changes to apply; still commit so transactional regression
                    // tracking samples/give-up state from evaluate() can persist.
                    if let Some(scheduler) = self.scheduler.as_mut() {
                        scheduler.commit_decision(&decision, eval_now);
                    }
                }
                let observation = decision.observation.as_ref().map(|obs| serde_json::json!({
                    "would_move": obs.would_move,
                    "blocked": obs.blocked,
                    "applied": obs.applied,
                    "reverted": obs.reverted,
                    "reason": obs.reason,
                    "bottleneck_node": obs.bottleneck_node,
                    "target_node": obs.target_node,
                    "phase": obs.phase.map(|p| p.as_str()),
                    "context_bucket": obs.context_bucket.map(|b| b.label()),
                    "bottleneck_ms_per_layer": obs.bottleneck_ms_per_layer,
                    "target_ms_per_layer": obs.target_ms_per_layer,
                    "bottleneck_effective_stage_ms": obs.bottleneck_effective_stage_ms,
                    "target_effective_stage_ms": obs.target_effective_stage_ms,
                    "predicted_improvement_pct": obs.predicted_improvement_pct,
                    "current_objective_effective_stage_ms": obs.current_objective_effective_stage_ms,
                    "predicted_objective_effective_stage_ms": obs.predicted_objective_effective_stage_ms,
                    "candidate_layers": obs.candidate_layers,
                    "candidate_from_range": obs.candidate_from_range.as_ref().map(|r| serde_json::json!({"start": r.start, "end": r.end})),
                    "candidate_to_range": obs.candidate_to_range.as_ref().map(|r| serde_json::json!({"start": r.start, "end": r.end})),
                }));
                let snap = serde_json::json!({
                    "model_id": self.scheduler_model_id,
                    "node_id": self.scheduler_node_id,
                    "local_range": {"start": self.scheduler_local_range.start, "end": self.scheduler_local_range.end},
                    "total_layers": self.total_layers,
                    "request_id": request_id,
                    "repartition_decision": repartition,
                    "provisional_bootstrap": decision.provisional_bootstrap,
                    "triggers": decision.triggers.len(),
                    "capacity_updates": decision.capacity_updates.len(),
                    "scheduler_observation": observation,
                    "assignments": self.scheduler_assignments.iter().map(|a| serde_json::json!({"node_id": a.node_id, "rank": a.rank, "start": a.layers.start, "end": a.layers.end})).collect::<Vec<_>>(),
                    "target_assignments": decision.target_assignments.iter().map(|a| serde_json::json!({"node_id": a.node_id, "rank": a.rank, "start": a.layers.start, "end": a.layers.end})).collect::<Vec<_>>(),
                    "peers": self.remote.as_ref().map(|r| r.stats()).unwrap_or_default().peers.iter().map(|p| serde_json::json!({
                        "node_id": p.node_id,
                        "address": p.address,
                        "connected": p.connected,
                        "range": p.range.as_ref().map(|r| serde_json::json!({"start": r.start, "end": r.end})),
                        "queue_depth": p.outbound_queue_depth,
                        "bytes_sent": p.link.bytes_sent,
                        "bytes_received": p.link.bytes_received,
                        "rtt_ewma_ms": p.link.rtt.ewma.map(|v| v * 1000.0),
                        "loss_ppm": p.link.loss_ppm,
                        "last_error": p.link.last_error,
                        "phase": p.phase.map(|v| v.as_str()),
                        "context_bucket": p.context_bucket.map(|v| v.label()),
                        "input_wait_ms": p.input_wait_ms,
                        "compute_ms": p.compute_ms,
                        "memory_stall_ms": p.memory_stall_ms,
                        "output_send_ms": p.output_send_ms,
                        "queue_wait_ms": p.queue_wait_ms,
                        "effective_stage_ms": p.effective_stage_ms,
                        "ms_per_layer": p.ms_per_layer,
                        "owned_layers": p.owned_layers,
                        "tokens_processed_window": p.tokens_processed_window,
                        "kv_length": p.kv_length
                    })).collect::<Vec<_>>(),
                });
                *self.network_stats.lock().unwrap_or_else(|e| e.into_inner()) = Some(snap);
            }
            Err(e) => {
                say!(
                    "distributed scheduler: request_id={} model={} evaluation failed: {e:#}",
                    request_id,
                    self.scheduler_model_id
                );
                anyhow::bail!("distributed scheduler evaluation failed: {e:#}");
            }
        }
        Ok(())
    }

    pub(crate) fn apply_scheduler_decision(
        &mut self,
        request_id: u64,
        decision: &rusting_strata::net::scheduler::SchedulerDecision,
    ) -> anyhow::Result<&'static str> {
        let target = &decision.target_assignments;
        if let Err(e) = rusting_strata::net::partition::validate_contiguous_assignments(
            target,
            self.total_layers,
        ) {
            say!(
                "distributed scheduler: request_id={} model={} invalid target assignments: {e:#}",
                request_id,
                self.scheduler_model_id
            );
            anyhow::bail!("invalid scheduler target assignments: {e:#}");
        }
        let mut ple_capable: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        if self.local_has_ple_table {
            ple_capable.insert(self.scheduler_node_id.clone());
        }
        if let Some(remote) = self.remote.as_ref() {
            for node_id in remote.trusted_ple_nodes() {
                ple_capable.insert(node_id.clone());
            }
        }
        if let Err(e) = rusting_strata::net::partition::validate_ple_assignment(
            target,
            &self.ple_layers,
            &ple_capable,
            self.require_rank0_ple,
        ) {
            say!(
                "distributed scheduler: request_id={} model={} invalid PLE target assignment: {e:#}",
                request_id,
                self.scheduler_model_id
            );
            anyhow::bail!("invalid PLE scheduler target assignment: {e:#}");
        }

        let expected_nodes: std::collections::BTreeSet<String> = self
            .scheduler_assignments
            .iter()
            .map(|a| a.node_id.clone())
            .collect();
        let mut target_nodes: std::collections::BTreeSet<String> =
            std::collections::BTreeSet::new();
        for a in target {
            target_nodes.insert(a.node_id.clone());
        }
        if expected_nodes != target_nodes {
            say!(
                "distributed scheduler: request_id={} model={} target membership mismatch: expected {:?}, got {:?}",
                request_id,
                self.scheduler_model_id,
                expected_nodes,
                target_nodes
            );
            anyhow::bail!("scheduler target membership mismatch");
        }

        let Some(local_a) = target
            .iter()
            .find(|a| a.node_id == self.scheduler_node_id)
            .cloned()
        else {
            say!(
                "distributed scheduler: request_id={} model={} target missing local node {}",
                request_id,
                self.scheduler_model_id,
                self.scheduler_node_id
            );
            anyhow::bail!(
                "scheduler target missing local node {}",
                self.scheduler_node_id
            );
        };
        if local_a.rank != 0 || local_a.layers.start != 0 {
            say!(
                "distributed scheduler: request_id={} model={} local node must be rank 0 at layer 0, got rank={} range={}..{}",
                request_id,
                self.scheduler_model_id,
                local_a.rank,
                local_a.layers.start,
                local_a.layers.end
            );
            anyhow::bail!(
                "scheduler target invalid local rank/range: rank={} range={}..{}",
                local_a.rank,
                local_a.layers.start,
                local_a.layers.end
            );
        }

        let mut remote_target: Vec<rusting_strata::net::partition::Assignment> = target
            .iter()
            .filter(|a| a.node_id != self.scheduler_node_id)
            .cloned()
            .collect();
        remote_target.sort_by_key(|a| a.rank);
        for (i, a) in remote_target.iter_mut().enumerate() {
            let expected_rank = (i as u32) + 1;
            if a.rank != expected_rank {
                say!(
                    "distributed scheduler: request_id={} model={} unexpected remote rank {} for node {} (expected {})",
                    request_id,
                    self.scheduler_model_id,
                    a.rank,
                    a.node_id,
                    expected_rank
                );
                anyhow::bail!(
                    "scheduler target invalid remote rank for {}: got {}, expected {}",
                    a.node_id,
                    a.rank,
                    expected_rank
                );
            }
        }
        if remote_target.is_empty() {
            if local_a.layers.end != self.total_layers {
                say!(
                    "distributed scheduler: request_id={} model={} single-node target does not cover total layers",
                    request_id,
                    self.scheduler_model_id
                );
                anyhow::bail!("scheduler target invalid: single-node does not cover total layers");
            }
        } else {
            if remote_target[0].layers.start != local_a.layers.end {
                say!(
                    "distributed scheduler: request_id={} model={} gap between local end {} and remote start {}",
                    request_id,
                    self.scheduler_model_id,
                    local_a.layers.end,
                    remote_target[0].layers.start
                );
                anyhow::bail!("scheduler target invalid: gap between local and remote ranges");
            }
            if remote_target.last().unwrap().layers.end != self.total_layers {
                say!(
                    "distributed scheduler: request_id={} model={} remote target does not end at total_layers",
                    request_id,
                    self.scheduler_model_id
                );
                anyhow::bail!(
                    "scheduler target invalid: remote range does not end at total_layers"
                );
            }
        }

        let local_changed = local_a.layers != self.scheduler_local_range;
        let current_remote: Vec<(String, std::ops::Range<u32>)> = self
            .scheduler_assignments
            .iter()
            .filter(|a| a.node_id != self.scheduler_node_id)
            .map(|a| (a.node_id.clone(), a.layers.clone()))
            .collect();
        let target_remote_cmp: Vec<(String, std::ops::Range<u32>)> = remote_target
            .iter()
            .map(|a| (a.node_id.clone(), a.layers.clone()))
            .collect();
        let remote_changed = current_remote != target_remote_cmp;

        if !local_changed && !remote_changed {
            return Ok("none");
        }

        let mut new_local: Option<
            Box<dyn rusting_strata::net::executor::StageExecutor + Send + 'a>,
        > = None;
        if local_changed {
            let mut reload = self.local_reload.take();
            let built = if let Some(factory) = reload.as_mut() {
                let lr = rusting_strata::net::protocol::LayerRange {
                    start: local_a.layers.start,
                    end: local_a.layers.end,
                };
                factory(lr)
            } else {
                Err(anyhow::anyhow!("no local reload factory configured"))
            };
            self.local_reload = reload;
            match built {
                Ok(mut exec) => {
                    if let Err(e) = exec.reset() {
                        say!(
                            "distributed scheduler: request_id={} model={} local reload reset failed for {}..{}: {e:#}",
                            request_id,
                            self.scheduler_model_id,
                            local_a.layers.start,
                            local_a.layers.end
                        );
                        anyhow::bail!("local executor reload reset failed: {e:#}");
                    }
                    new_local = Some(exec);
                }
                Err(e) => {
                    say!(
                        "distributed scheduler: request_id={} model={} local reload failed for {}..{}: {e:#}",
                        request_id,
                        self.scheduler_model_id,
                        local_a.layers.start,
                        local_a.layers.end
                    );
                    anyhow::bail!("local executor reload failed: {e:#}");
                }
            }
        }

        let mut remote_apply_ok = true;
        let mut remote_generation = self.assignment_generation;
        if remote_changed {
            let Some(remote) = self.remote.as_ref() else {
                say!(
                    "distributed scheduler: request_id={} model={} remote change requested but no remote runtime",
                    request_id,
                    self.scheduler_model_id
                );
                anyhow::bail!("remote runtime unavailable for scheduler assignment apply");
            };
            let mut hr_assignments = Vec::with_capacity(remote_target.len());
            for (i, a) in remote_target.iter().enumerate() {
                hr_assignments.push(rusting_strata::net::partition::Assignment {
                    node_id: a.node_id.clone(),
                    rank: i as u32,
                    layers: a.layers.clone(),
                });
            }
            remote_generation = self.assignment_generation.saturating_add(1).max(1);
            if let Err(e) = remote.apply_assignments(hr_assignments, remote_generation) {
                say!(
                    "distributed scheduler: request_id={} model={} remote apply_assignments failed (keeping old assignments): {e:#}",
                    request_id,
                    self.scheduler_model_id
                );
                remote_apply_ok = false;
            }
        }

        if !remote_apply_ok {
            anyhow::bail!("remote scheduler assignment apply failed");
        }

        if let Some(mut exec) = new_local {
            exec.set_mtp_draft_n(self.mtp_draft_n);
            self.local = exec;
            self.scheduler_local_range = local_a.layers.clone();
        }
        if remote_changed {
            self.assignment_generation = remote_generation;
        }

        let mut new_assignments = Vec::with_capacity(target.len());
        new_assignments.push(rusting_strata::net::partition::Assignment {
            node_id: local_a.node_id.clone(),
            rank: 0,
            layers: local_a.layers.clone(),
        });
        for (i, a) in remote_target.iter().enumerate() {
            new_assignments.push(rusting_strata::net::partition::Assignment {
                node_id: a.node_id.clone(),
                rank: (i as u32) + 1,
                layers: a.layers.clone(),
            });
        }
        if remote_changed || local_changed {
            // If remote apply was not requested but local changed, keep remote assignments as-is.
            if remote_changed {
                self.scheduler_assignments = new_assignments;
            } else {
                if let Some(first) = self.scheduler_assignments.first_mut() {
                    first.layers = local_a.layers.clone();
                }
                self.scheduler_local_range = local_a.layers.clone();
            }
        }

        if local_changed {
            say!(
                "distributed scheduler: request_id={} model={} local range reloaded to {}..{} at request boundary",
                request_id,
                self.scheduler_model_id,
                self.scheduler_local_range.start,
                self.scheduler_local_range.end
            );
        }
        if remote_changed {
            say!(
                "distributed scheduler: request_id={} model={} remote assignments applied generation={}",
                request_id,
                self.scheduler_model_id,
                self.assignment_generation
            );
        }
        Ok("applied")
    }

    pub(crate) fn recover_after_local_advance(&mut self, request_id: u64, reason: &str) {
        let mut kept = Vec::new();
        for ev in std::mem::take(&mut self.pending_events) {
            let ev_request_id = match &ev {
                rusting_strata::net::head::HeadEvent::Terminal { request_id, .. }
                | rusting_strata::net::head::HeadEvent::Cancelled { request_id, .. }
                | rusting_strata::net::head::HeadEvent::Error { request_id, .. } => *request_id,
            };
            if ev_request_id != request_id {
                kept.push(ev);
            }
        }
        if let Some(remote) = self.remote.as_ref() {
            let _ = remote.cancel(request_id, Some(reason.to_string()));
            while remote
                .try_recv_event_for(request_id)
                .ok()
                .flatten()
                .is_some()
            {}
        }
        if let Err(e) = self.local.reset() {
            self.pending_events = kept;
            self.poison(format!("{reason}; local executor reset failed: {e:#}"));
            return;
        }
        self.pending_events = kept;
        self.pos = 0;
        self.seq = 0;
        self.next_seq = 1;
        self.request_id = 0;
        self.ple_prev = [-1, -1];
        self.last_draft_tokens.clear();
    }

    pub(crate) fn fork_request_runner(&mut self) -> anyhow::Result<Self> {
        self.ensure_usable()?;
        let range = rusting_strata::net::protocol::LayerRange {
            start: self.scheduler_local_range.start,
            end: self.scheduler_local_range.end,
        };
        let mut local = if let Some(reload) = self.local_reload.as_mut() {
            reload(range.clone())?
        } else {
            anyhow::bail!("distributed runner cannot fork: no local reload factory");
        };
        local.set_mtp_draft_n(self.mtp_draft_n);
        Ok(Self {
            model: self.model,
            local,
            remote: self.remote.clone(),
            total_layers: self.total_layers,
            n_embd: self.n_embd,
            request_id: 0,
            request_id_alloc: self.request_id_alloc.clone(),
            pos: 0,
            seq: 0,
            next_seq: 1,
            cancelled: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            scheduler: None, // avoid concurrent repartition decisions; primary runner handles them
            scheduler_assignments: self.scheduler_assignments.clone(),
            scheduler_model_id: self.scheduler_model_id.clone(),
            scheduler_node_id: self.scheduler_node_id.clone(),
            scheduler_local_range: self.scheduler_local_range.clone(),
            network_stats: self.network_stats.clone(),
            local_reload: None, // forks are leaf runners
            assignment_generation: self.assignment_generation,
            ple_layers: self.ple_layers.clone(),
            require_rank0_ple: self.require_rank0_ple,
            local_has_ple_table: self.local_has_ple_table,
            local_storage_backed: self.local_storage_backed,
            local_storage_tier: self.local_storage_tier,
            pending_events: Vec::new(),
            fatal_error: None,
            ple_prev: [-1, -1],
            last_draft_tokens: Vec::new(),
            mtp_draft_n: self.mtp_draft_n,
            stage_timing: rusting_strata::net::telemetry::StageTimingTracker::new(0.2),
            last_stage_sample: None,
        })
    }

    pub(crate) fn begin(&mut self) -> anyhow::Result<u64> {
        self.ensure_usable()?;
        let old_rid = self.request_id;
        let rid = self.next_request_id();
        self.pos = 0;
        self.seq = 0;
        self.next_seq = 1;
        self.ple_prev = [-1, -1];
        self.cancelled
            .store(false, std::sync::atomic::Ordering::Relaxed);
        self.pending_events.clear();
        self.last_draft_tokens.clear();
        if let Some(remote) = self.remote.as_ref() {
            if old_rid != 0 {
                let _ = remote.cancel(old_rid, Some("superseded".into()));
                while remote.try_recv_event_for(old_rid).ok().flatten().is_some() {}
            }
        }
        if let Err(e) = self.evaluate_scheduler_boundary(rid) {
            if let Err(reset_err) = self.local.reset() {
                self.poison(format!(
                    "distributed scheduler boundary apply failed: {e:#}; local executor reset failed: {reset_err:#}"
                ));
                return Err(anyhow::anyhow!(
                    "distributed scheduler boundary apply failed: {e:#}; local executor reset failed: {reset_err:#}"
                ));
            }
            self.request_id = 0;
            return Err(e.context("distributed scheduler boundary apply failed"));
        }
        if let Err(e) = self.local.reset() {
            self.poison(format!("local reset at begin failed: {e:#}"));
            return Err(anyhow::anyhow!("local reset at begin failed: {e:#}"));
        }
        if let Err(e) = self.local.begin_request(rid) {
            if let Err(reset_err) = self.local.reset() {
                self.poison(format!(
                    "local begin_request failed: {e:#}; local executor reset failed: {reset_err:#}"
                ));
                return Err(anyhow::anyhow!(
                    "local begin_request failed: {e:#}; local executor reset failed: {reset_err:#}"
                ));
            }
            self.request_id = 0;
            return Err(e.context("local begin_request"));
        }
        self.local.set_mtp_draft_n(self.mtp_draft_n);
        Ok(rid)
    }

    pub(crate) fn boundary_for_tokens(
        &mut self,
        request_id: u64,
        seq: u64,
        pos: u32,
        tokens: &[u32],
    ) -> rusting_strata::net::executor::BoundaryBatch {
        let hc = self.model.cfg.hc_n.max(1);
        let width = self.n_embd as usize * hc;
        let mut x = Vec::with_capacity(tokens.len() * width);
        let mut emb_all = if self.model.cfg.n_embd_ple > 0 {
            Some(Vec::with_capacity(tokens.len() * self.n_embd as usize))
        } else {
            None
        };
        for &t in tokens {
            let e = self.model.embed(t);
            if hc > 1 {
                for _ in 0..hc {
                    x.extend_from_slice(&e);
                }
            } else {
                x.extend_from_slice(&e);
            }
            if let Some(emb_all) = emb_all.as_mut() {
                let emb = self.model.ple_embed(&mut self.ple_prev, t);
                emb_all.extend_from_slice(&emb);
            }
        }
        let mut batch = rusting_strata::net::executor::BoundaryBatch::hidden(
            request_id,
            seq,
            tokens.len() as u32,
            pos,
            self.n_embd,
            rusting_strata::net::protocol::LayerRange { start: 0, end: 0 },
            x,
        );
        if let Some(emb) = emb_all {
            batch.emb = Some(emb);
            batch.flags.has_emb = true;
        }
        batch.tokens = tokens.to_vec();
        batch
    }

    pub(crate) fn run_local_and_maybe_remote(
        &mut self,
        batch: rusting_strata::net::executor::BoundaryBatch,
    ) -> anyhow::Result<rusting_strata::net::executor::BoundaryBatch> {
        batch.validate().context("invalid local boundary batch")?;
        if let Err(e) = self.local.import_boundary(&batch) {
            self.recover_after_local_advance(batch.request_id, "local import_boundary failed");
            return Err(e.context("local import_boundary"));
        }
        let compute_start = Instant::now();
        let step_result = if batch.nt > 1 {
            self.local.prefill_step(batch.nt)
        } else {
            self.local.decode_step()
        };
        let compute_end = Instant::now();
        if let Err(e) = step_result {
            let op = if batch.nt > 1 {
                "local prefill_step failed"
            } else {
                "local decode_step failed"
            };
            self.recover_after_local_advance(batch.request_id, op);
            let ctx = if batch.nt > 1 {
                "local prefill_step"
            } else {
                "local decode_step"
            };
            return Err(e.context(ctx));
        }
        {
            let owned_layers = self
                .scheduler_local_range
                .end
                .saturating_sub(self.scheduler_local_range.start);
            let kv_length = batch.pos.saturating_add(batch.nt);
            let phase = if batch.nt > 1 {
                rusting_strata::net::telemetry::StagePhase::Prefill
            } else {
                rusting_strata::net::telemetry::StagePhase::Decode
            };
            let sample = rusting_strata::net::telemetry::StageTimingSample {
                phase: Some(phase),
                context_bucket: Some(rusting_strata::net::telemetry::ContextBucketId::from_kv(
                    kv_length,
                )),
                input_wait_ms: 0.0,
                compute_ms: compute_end
                    .saturating_duration_since(compute_start)
                    .as_secs_f64()
                    * 1000.0,
                memory_stall_ms: 0.0,
                output_send_ms: 0.0,
                queue_wait_ms: 0.0,
                tokens_processed: batch.nt.max(1),
                owned_layers,
                kv_length,
                activation_bytes_in: (batch.x.len() * std::mem::size_of::<f32>()) as u64,
                activation_bytes_out: 0,
            };
            self.stage_timing.record(&sample);
            self.last_stage_sample = Some(sample);
        }
        let out = match self.local.export_boundary(batch.request_id, batch.seq) {
            Ok(out) => out,
            Err(e) => {
                self.recover_after_local_advance(batch.request_id, "local export_boundary failed");
                return Err(e.context("local export_boundary"));
            }
        };
        if out.flags.has_logits || out.layer_end >= self.total_layers {
            return Ok(out);
        }
        if self.remote.is_none() {
            self.recover_after_local_advance(out.request_id, "missing remote stage");
            anyhow::bail!("distributed pipeline missing remote stages");
        }
        say!(
            "distributed forward: request_id={} model={} node={} range={}..{} seq={} next_layer_start={} repartition=deferred_request_boundary_only",
            out.request_id,
            self.scheduler_model_id,
            self.scheduler_node_id,
            self.scheduler_local_range.start,
            self.scheduler_local_range.end,
            out.seq,
            out.layer_end
        );
        if rusting_strata::net::debug::enabled() {
            say!(
                "net: head request submit remote request_id={} seq={} layer_start={} layer_end={}",
                out.request_id,
                out.seq,
                out.layer_start,
                out.layer_end
            );
        }
        if let Err(e) = self
            .remote
            .as_ref()
            .expect("checked above")
            .submit(out.clone())
            .context("submit to remote head runtime")
        {
            self.recover_after_local_advance(out.request_id, "remote submit failed");
            return Err(e);
        }
        let deadline = Instant::now() + Duration::from_secs(120);
        let mut pending = std::mem::take(&mut self.pending_events);
        pending.retain(|ev| match ev {
            rusting_strata::net::head::HeadEvent::Terminal { request_id, .. }
            | rusting_strata::net::head::HeadEvent::Cancelled { request_id, .. }
            | rusting_strata::net::head::HeadEvent::Error { request_id, .. } => {
                *request_id == out.request_id
            }
        });
        if pending.len() > 128 {
            let keep = pending.len() - 128;
            pending.drain(0..keep);
        }
        loop {
            if self.cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                if rusting_strata::net::debug::enabled() {
                    say!(
                        "net: head request cancel request_id={} reason=client_disconnected",
                        out.request_id
                    );
                }
                self.recover_after_local_advance(out.request_id, "client disconnected");
                anyhow::bail!("client closed the connection");
            }

            let mut matched: Option<rusting_strata::net::head::HeadEvent> = None;
            let mut i = 0;
            while i < pending.len() {
                let is_match = match &pending[i] {
                    rusting_strata::net::head::HeadEvent::Terminal {
                        request_id, seq, ..
                    } => *request_id == out.request_id && *seq == out.seq,
                    rusting_strata::net::head::HeadEvent::Cancelled { request_id, .. }
                    | rusting_strata::net::head::HeadEvent::Error { request_id, .. } => {
                        *request_id == out.request_id
                    }
                };
                if is_match {
                    matched = Some(pending.remove(i));
                    break;
                }
                i += 1;
            }

            let ev = if let Some(ev) = matched {
                ev
            } else {
                let recv = self
                    .remote
                    .as_ref()
                    .expect("checked above")
                    .recv_event_timeout_for(out.request_id, Duration::from_millis(100))
                    .context("recv remote head event");
                let ev = match recv {
                    Ok(ev) => ev,
                    Err(e) => {
                        self.pending_events = pending;
                        self.recover_after_local_advance(
                            out.request_id,
                            "remote event recv failed",
                        );
                        return Err(e);
                    }
                };
                let Some(ev) = ev else {
                    if Instant::now() >= deadline {
                        self.recover_after_local_advance(
                            out.request_id,
                            "timed out waiting for distributed response",
                        );
                        anyhow::bail!(
                            "timed out waiting for distributed response for request {}",
                            batch.request_id
                        );
                    }
                    continue;
                };
                let is_match = match &ev {
                    rusting_strata::net::head::HeadEvent::Terminal {
                        request_id, seq, ..
                    } => *request_id == out.request_id && *seq == out.seq,
                    rusting_strata::net::head::HeadEvent::Cancelled { request_id, .. }
                    | rusting_strata::net::head::HeadEvent::Error { request_id, .. } => {
                        *request_id == out.request_id
                    }
                };
                if !is_match {
                    if pending.len() < 128 {
                        pending.push(ev);
                    }
                    continue;
                }
                ev
            };

            match ev {
                rusting_strata::net::head::HeadEvent::Terminal {
                    request_id,
                    seq,
                    batch: out_batch,
                } => {
                    if rusting_strata::net::debug::enabled() {
                        say!(
                            "net: head request terminal request_id={} seq={}",
                            request_id,
                            seq
                        );
                    }
                    self.pending_events = pending;
                    return Ok(out_batch);
                }
                rusting_strata::net::head::HeadEvent::Cancelled { request_id, reason } => {
                    if rusting_strata::net::debug::enabled() {
                        say!(
                            "net: head request cancel request_id={} reason={:?}",
                            request_id,
                            reason
                        );
                    }
                    self.pending_events = pending;
                    self.recover_after_local_advance(request_id, "remote request cancelled");
                    anyhow::bail!(
                        "distributed request {request_id} cancelled: {}",
                        reason.unwrap_or_else(|| "cancelled".into())
                    );
                }
                rusting_strata::net::head::HeadEvent::Error {
                    request_id,
                    code,
                    message,
                } => {
                    if rusting_strata::net::debug::enabled() {
                        say!(
                            "net: head request error request_id={} code={} message={}",
                            request_id,
                            code,
                            message
                        );
                    }
                    self.pending_events = pending;
                    self.recover_after_local_advance(request_id, "remote request error");
                    anyhow::bail!("distributed request {request_id} error {code}: {message}");
                }
            }
        }
    }

    pub(crate) fn prefill_tokens(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        self.ensure_usable()?;
        anyhow::ensure!(!tokens.is_empty(), "empty prompt");
        let rid = self.begin()?;
        let batch = self.boundary_for_tokens(rid, 0, 0, tokens);
        let out = self.run_local_and_maybe_remote(batch)?;
        anyhow::ensure!(
            out.flags.has_logits || out.layer_end >= self.total_layers,
            "distributed prefill did not produce logits"
        );
        self.pos = tokens.len() as u32;
        self.seq = 1;
        self.last_draft_tokens = out.draft_tokens.clone();
        Ok(out.x)
    }

    pub(crate) fn step_token(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
        self.ensure_usable()?;
        let rid = self.request_id;
        anyhow::ensure!(rid != 0, "distributed step before prefill");
        let seq = self.seq;
        let pos = self.pos;
        let batch = self.boundary_for_tokens(rid, seq, pos, &[token]);
        let out = self.run_local_and_maybe_remote(batch)?;
        anyhow::ensure!(
            out.flags.has_logits || out.layer_end >= self.total_layers,
            "distributed step did not produce logits"
        );
        self.pos = self.pos.saturating_add(1);
        self.seq = self.seq.saturating_add(1);
        self.last_draft_tokens = out.draft_tokens.clone();
        Ok(out.x)
    }

    /// Greedy speculative step using terminal MTP drafts. Returns (accepted_tokens_including_first, logits_after_last_accepted).
    /// `first_token` is the token already selected from `first_logits`. Drafts were generated after the step that produced
    /// `first_logits` and predict tokens after `first_token`.
    pub(crate) fn spec_step_greedy(
        &mut self,
        first_token: u32,
        _first_logits: &[f32],
    ) -> anyhow::Result<(Vec<u32>, Vec<f32>)> {
        self.ensure_usable()?;
        let n_vocab = self.model.cfg.n_vocab;
        if self.last_draft_tokens.is_empty() || self.mtp_draft_n == 0 {
            let logits = self.step_token(first_token)?;
            return Ok((vec![first_token], logits));
        }
        if !self.local.supports_rollback() {
            let logits = self.step_token(first_token)?;
            return Ok((vec![first_token], logits));
        }
        if let Some(remote) = &self.remote {
            let st = remote.stats();
            if st
                .peers
                .iter()
                .any(|p| p.connected && !p.caps.supports_rollback)
            {
                let logits = self.step_token(first_token)?;
                return Ok((vec![first_token], logits));
            }
        }
        let draft = std::mem::take(&mut self.last_draft_tokens);
        let rid = self.request_id;
        anyhow::ensure!(rid != 0, "distributed spec step before prefill");

        if let Err(e) = self.local.save_rollback() {
            let msg = format!("{e:#}");
            if msg.to_ascii_lowercase().contains("rollback not supported") {
                let logits = self.step_token(first_token)?;
                return Ok((vec![first_token], logits));
            }
            return Err(e.context("local save_rollback failed"));
        }
        if let Some(remote) = &self.remote {
            if let Err(e) = remote.save_rollback(rid) {
                self.local.clear_rollback();
                let msg = format!("{e:#}");
                if msg.to_ascii_lowercase().contains("rollback not supported") {
                    let _ = remote.clear_rollback(rid);
                    let logits = self.step_token(first_token)?;
                    return Ok((vec![first_token], logits));
                }
                let _ = remote.clear_rollback(rid);
                return Err(e.context("remote save_rollback failed; cleared local/remote rollback"));
            }
        }

        let seq = self.seq;
        let pos = self.pos;
        let ple_prev_saved = self.ple_prev;
        // Feed [first_token, draft...] so logits[i] is after token i and verifies draft[i].
        let mut batch_tokens = Vec::with_capacity(1 + draft.len());
        batch_tokens.push(first_token);
        batch_tokens.extend_from_slice(&draft);
        let batch = self.boundary_for_tokens(rid, seq, pos, &batch_tokens);
        let out = match self.run_local_and_maybe_remote(batch) {
            Ok(o) => o,
            Err(e) => {
                // run_local_and_maybe_remote already performs recovery on its error paths;
                // restoring rollback would undo that recovery and diverge local/remote state.
                self.local.clear_rollback();
                if let Some(remote) = &self.remote {
                    let _ = remote.clear_rollback(rid);
                }
                return Err(e);
            }
        };
        anyhow::ensure!(
            out.flags.has_logits || out.layer_end >= self.total_layers,
            "distributed spec verify did not produce logits"
        );
        let logits_all = &out.x;
        anyhow::ensure!(
            logits_all.len() >= batch_tokens.len() * n_vocab,
            "spec logits too small"
        );

        let mut accepted = vec![first_token];
        let mut accept_n = 0usize;
        for i in 0..draft.len() {
            let lg = &logits_all[i * n_vocab..(i + 1) * n_vocab]; // after batch_tokens[i]
            let pred = argmax_f32_local(lg) as u32;
            if pred == draft[i] {
                accepted.push(draft[i]);
                accept_n += 1;
            } else {
                break;
            }
        }

        if accept_n == draft.len() {
            self.pos = self.pos.saturating_add(batch_tokens.len() as u32);
            self.seq = self.seq.saturating_add(1);
            self.last_draft_tokens = out.draft_tokens.clone();
            self.local.clear_rollback();
            if let Some(remote) = &self.remote {
                let _ = remote.clear_rollback(rid);
            }
            let final_logits = logits_all
                [(batch_tokens.len() - 1) * n_vocab..batch_tokens.len() * n_vocab]
                .to_vec();
            return Ok((accepted, final_logits));
        }

        // Mismatch: restore and replay accepted prefix (first_token + accepted drafts).
        if let Err(e) = self.local.restore_rollback() {
            self.local.clear_rollback();
            if let Some(remote) = &self.remote {
                let _ = remote.restore_rollback(rid);
                let _ = remote.clear_rollback(rid);
                remote.shutdown();
            }
            let msg = format!("spec mismatch local restore failed: {e:#}");
            self.poison(msg.clone());
            return Err(anyhow::anyhow!(msg));
        }
        if let Some(remote) = &self.remote {
            if let Err(e) = remote.restore_rollback(rid) {
                self.local.clear_rollback();
                let _ = remote.clear_rollback(rid);
                remote.shutdown();
                let msg = format!("spec mismatch remote restore failed after local restore: {e:#}");
                self.poison(msg.clone());
                return Err(anyhow::anyhow!(msg));
            }
        }
        self.local.clear_rollback();
        if let Some(remote) = &self.remote {
            let _ = remote.clear_rollback(rid);
        }

        self.ple_prev = ple_prev_saved;
        let replay: Vec<u32> = accepted.clone();
        let batch2 = self.boundary_for_tokens(rid, seq, pos, &replay);
        let out2 = self.run_local_and_maybe_remote(batch2)?;
        anyhow::ensure!(
            out2.flags.has_logits || out2.layer_end >= self.total_layers,
            "distributed replay did not produce logits"
        );
        self.pos = self.pos.saturating_add(replay.len() as u32);
        self.seq = self.seq.saturating_add(1);
        self.last_draft_tokens = out2.draft_tokens.clone();
        let n = replay.len();
        anyhow::ensure!(
            out2.x.len() >= n * n_vocab,
            "spec replay logits too small: got {}, need {}",
            out2.x.len(),
            n * n_vocab
        );
        let lg = &out2.x[(n - 1) * n_vocab..n * n_vocab];
        Ok((accepted, lg.to_vec()))
    }
}

impl Drop for DistributedRunner<'_> {
    fn drop(&mut self) {
        let rid = self.request_id;
        if rid == 0 {
            return;
        }
        if let Some(remote) = self.remote.as_ref() {
            let _ = remote.cancel(rid, Some("runner dropped".into()));
            while remote.try_recv_event_for(rid).ok().flatten().is_some() {}
        }
        self.request_id = 0;
        self.pending_events.clear();
    }
}

fn per_sample_tokens_per_sec(
    sample: &rusting_strata::net::telemetry::StageTimingSample,
) -> Option<f64> {
    let eff_ms = sample.effective_stage_ms();
    if sample.tokens_processed > 0 && eff_ms.is_finite() && eff_ms > 0.0 {
        Some(sample.tokens_processed as f64 / (eff_ms / 1000.0))
    } else {
        None
    }
}

fn argmax_f32_local(x: &[f32]) -> usize {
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

#[cfg(test)]
mod tests {
    use super::per_sample_tokens_per_sec;
    use rusting_strata::net::telemetry::{ContextBucketId, StagePhase, StageTimingSample};

    fn sample(tokens_processed: u32, effective_stage_ms: f64) -> StageTimingSample {
        // effective_stage_ms() sums input_wait+compute+memory_stall+output_send.
        StageTimingSample {
            phase: Some(StagePhase::Decode),
            context_bucket: Some(ContextBucketId::from_kv(128)),
            input_wait_ms: 0.0,
            compute_ms: effective_stage_ms,
            memory_stall_ms: 0.0,
            output_send_ms: 0.0,
            queue_wait_ms: 99.0, // excluded from effective_stage_ms; must not affect tok/s
            tokens_processed,
            owned_layers: 4,
            kv_length: 128,
            activation_bytes_in: 0,
            activation_bytes_out: 0,
        }
    }

    #[test]
    fn local_tokens_per_sec_uses_per_sample_window() {
        // Regression: do not mix per-sample tokens_processed with EWMA-preferred
        // effective_stage_ms. The helper takes only the sample, so tok/s is derived
        // from that sample's own window.
        let s = sample(10, 20.0);
        let tps = per_sample_tokens_per_sec(&s).expect("positive sample should produce tok/s");
        assert!((tps - 500.0).abs() < 1e-9, "expected 500 tok/s, got {tps}");
    }

    #[test]
    fn local_tokens_per_sec_rejects_non_positive_or_non_finite() {
        assert_eq!(per_sample_tokens_per_sec(&sample(0, 20.0)), None);
        assert_eq!(per_sample_tokens_per_sec(&sample(10, 0.0)), None);
        assert_eq!(per_sample_tokens_per_sec(&sample(10, -1.0)), None);
        assert_eq!(per_sample_tokens_per_sec(&sample(10, f64::NAN)), None);
        assert_eq!(per_sample_tokens_per_sec(&sample(10, f64::INFINITY)), None);
    }
}
