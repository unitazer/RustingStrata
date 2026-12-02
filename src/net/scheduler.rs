use crate::net::config::{BalancingMode, PhaseMode, SchedulerConfig};
use crate::net::debug::net_dbg;
use crate::net::partition::{
    Assignment, MoveCostEstimate, NodePartitionSpec, RebalanceBoundary, RebalanceMove,
    RebalancePlan, RebalanceStrategy, validate_contiguous_assignments,
};
use crate::net::telemetry::{LinkStats, MemoryPressureSample, NodeStats, StagePhase};
use anyhow::ensure;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::time::Instant;

/// Input sample for one fixed cluster node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SchedulerNodeSample {
    pub node_id: String,
    pub current_range: Option<std::ops::Range<u32>>,
    /// Compute throughput proxy (tokens/s). Higher is better.
    pub tokens_per_sec: Option<f64>,
    /// EMA/smoothed ms per layer for owned range. Lower is better.
    pub avg_ms_per_layer: Option<f64>,
    pub queue_depth: u32,
    pub inflight_requests: u32,
    /// Executor stall signal in milliseconds over the observation window.
    pub executor_stall_ms: f64,
    pub memory: MemoryPressureSample,
    /// Best-effort mmap/residency ratio [0,1], where 1 means fully resident.
    pub mmap_residency_ratio: Option<f64>,
    /// Best-effort mmap/page-fault proxy (major faults delta/rate as available).
    pub mmap_faults: Option<u64>,
    pub io_stall_ratio: Option<f64>,
    #[serde(default)]
    pub storage_backed: bool,
    #[serde(default)]
    pub storage_tier: crate::net::config::StorageTier,
    /// Aggregated link RTT EWMA seconds.
    pub rtt_secs: Option<f64>,
    /// Aggregated link jitter seconds (stddev/p95 proxy acceptable).
    pub jitter_secs: Option<f64>,
    /// Aggregated bandwidth estimate bytes/sec.
    pub bandwidth_bps: Option<f64>,
    /// Aggregated packet loss in parts-per-million.
    pub loss_ppm: u32,
    /// Timeout/error proxy count in observation window.
    pub timeout_count: u32,
    /// Optional static/observed memory budget bytes for capacity clamping.
    pub memory_budget_bytes: Option<u64>,
    /// Optional estimated bytes per owned layer (weights+KV+scratch) for cost model.
    pub bytes_per_layer: Option<u64>,
    /// Whether this node has the local PLE/engram table.
    #[serde(default)]
    pub has_ple_table: bool,
    // Stage-timing observability (v6+). Additive; no balancing actuation.
    #[serde(default)]
    pub phase: Option<crate::net::telemetry::StagePhase>,
    #[serde(default)]
    pub context_bucket: Option<crate::net::telemetry::ContextBucketId>,
    #[serde(default)]
    pub input_wait_ms: Option<f64>,
    #[serde(default)]
    pub compute_ms: Option<f64>,
    #[serde(default)]
    pub memory_stall_ms: Option<f64>,
    #[serde(default)]
    pub output_send_ms: Option<f64>,
    #[serde(default)]
    pub queue_wait_ms: Option<f64>,
    #[serde(default)]
    pub effective_stage_ms: Option<f64>,
    #[serde(default)]
    pub stage_ms_per_layer: Option<f64>,
    #[serde(default)]
    pub kv_length: Option<u32>,
    #[serde(default)]
    pub tokens_processed_window: Option<u32>,
}

impl Default for SchedulerNodeSample {
    fn default() -> Self {
        Self {
            node_id: String::new(),
            current_range: None,
            tokens_per_sec: None,
            avg_ms_per_layer: None,
            queue_depth: 0,
            inflight_requests: 0,
            executor_stall_ms: 0.0,
            memory: MemoryPressureSample::default(),
            mmap_residency_ratio: None,
            mmap_faults: None,
            io_stall_ratio: None,
            storage_backed: false,
            storage_tier: crate::net::config::StorageTier::Unknown,
            rtt_secs: None,
            jitter_secs: None,
            bandwidth_bps: None,
            loss_ppm: 0,
            timeout_count: 0,
            memory_budget_bytes: None,
            bytes_per_layer: None,
            has_ple_table: false,
            phase: None,
            context_bucket: None,
            input_wait_ms: None,
            compute_ms: None,
            memory_stall_ms: None,
            output_send_ms: None,
            queue_wait_ms: None,
            effective_stage_ms: None,
            stage_ms_per_layer: None,
            kv_length: None,
            tokens_processed_window: None,
        }
    }
}

impl SchedulerNodeSample {
    pub fn from_node_stats(stats: &NodeStats, current_range: Option<std::ops::Range<u32>>) -> Self {
        let (rtt_secs, jitter_secs, bandwidth_bps, loss_ppm, timeout_count) =
            aggregate_links(&stats.links);
        let mmap_faults = stats.memory.major_faults;
        let io_stall_ratio = stats.memory.io_stall_ratio;
        Self {
            node_id: stats.node_id.clone(),
            current_range,
            tokens_per_sec: stats.tokens_per_sec,
            avg_ms_per_layer: stats.avg_ms_per_layer,
            queue_depth: stats.queue_depth,
            inflight_requests: stats.inflight_requests,
            executor_stall_ms: 0.0,
            memory: stats.memory.clone(),
            mmap_residency_ratio: None,
            mmap_faults,
            io_stall_ratio,
            storage_backed: false,
            storage_tier: crate::net::config::StorageTier::Unknown,
            rtt_secs,
            jitter_secs,
            bandwidth_bps,
            loss_ppm,
            timeout_count,
            memory_budget_bytes: None,
            bytes_per_layer: None,
            ..Default::default()
        }
    }

    fn network_degraded(&self, cfg: &SchedulerConfig) -> bool {
        let jitter_bad = self
            .jitter_secs
            .map(|j| j.is_finite() && j * 1_000_000.0 >= cfg.rtt_jitter_high_us as f64)
            .unwrap_or(false);
        let loss_bad = self.loss_ppm >= cfg.loss_high_ppm;
        let timeout_bad = self.timeout_count > 0;
        jitter_bad || loss_bad || timeout_bad
    }
}

fn aggregate_links(links: &[LinkStats]) -> (Option<f64>, Option<f64>, Option<f64>, u32, u32) {
    if links.is_empty() {
        return (None, None, None, 0, 0);
    }
    let mut rtt_sum = 0.0;
    let mut rtt_n = 0u32;
    let mut jitter_max: f64 = 0.0;
    let mut jitter_seen = false;
    let mut bw_min: f64 = f64::INFINITY;
    let mut bw_seen = false;
    let mut loss_max = 0u32;
    let mut timeout_count = 0u32;
    for l in links {
        if let Some(rtt) = l
            .rtt
            .ewma
            .or(l.rtt.mean)
            .or(Some(l.rtt.last))
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            rtt_sum += rtt;
            rtt_n += 1;
        }
        if let Some(j) = l
            .rtt
            .stddev
            .or(l.rtt.p95.map(|p| (p - l.rtt.ewma.unwrap_or(p)).abs()))
        {
            if j.is_finite() && j >= 0.0 {
                jitter_max = if jitter_seen { jitter_max.max(j) } else { j };
                jitter_seen = true;
            }
        }
        if let Some(bw) = l.bandwidth_bps.filter(|v| v.is_finite() && *v > 0.0) {
            bw_min = if bw_seen { bw_min.min(bw) } else { bw };
            bw_seen = true;
        }
        loss_max = loss_max.max(l.loss_ppm);
        if l.last_error.is_some() {
            timeout_count = timeout_count.saturating_add(1);
        }
    }
    let rtt = (rtt_n > 0).then_some(rtt_sum / rtt_n as f64);
    let jitter = jitter_seen.then_some(jitter_max);
    let bw = bw_seen.then_some(bw_min);
    (rtt, jitter, bw, loss_max, timeout_count)
}

/// Scheduler evaluation input. Cluster membership is fixed for the run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SchedulerInput {
    pub model_id: Option<String>,
    pub total_layers: u32,
    /// Current contiguous assignments, ordered by rank.
    pub current_assignments: Vec<Assignment>,
    /// Fixed node samples in cluster membership order or any stable order.
    pub nodes: Vec<SchedulerNodeSample>,
    /// PLE-dependent layer indices for the model, if any.
    #[serde(default)]
    pub ple_layers: Vec<u32>,
    /// Whether rank 0 must have PLE table for embedding generation.
    #[serde(default)]
    pub require_rank0_ple: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchedulerTriggerKind {
    MemoryPressure,
    MmapSqueeze,
    IoPressure,
    NetworkJitter,
    NetworkLoss,
    TimeoutProxy,
    ExecutorStall,
    QueueImbalance,
    Bootstrap,
    PeriodicRebalance,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SchedulerTrigger {
    pub kind: SchedulerTriggerKind,
    pub node_id: Option<String>,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NodeCapacityUpdate {
    pub node_id: String,
    /// Suggested inflight/capacity multiplier [0,1+] for admission/control.
    pub inflight_capacity_scale: f64,
    /// Suggested layer-count cap after memory pressure/squeeze; None means unchanged.
    pub max_layers: Option<u32>,
    /// Whether node should reload at next safe boundary.
    pub requires_reload_at_safe_boundary: bool,
    /// Human-readable reason.
    pub reason: String,
}

impl Default for NodeCapacityUpdate {
    fn default() -> Self {
        Self {
            node_id: String::new(),
            inflight_capacity_scale: 1.0,
            max_layers: None,
            requires_reload_at_safe_boundary: false,
            reason: String::new(),
        }
    }
}

/// Observation-only decision details for balancing (Observe mode / diagnostics).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SchedulerObservation {
    pub would_move: bool,
    pub blocked: bool,
    pub reason: String,
    pub bottleneck_node: Option<String>,
    pub target_node: Option<String>,
    pub phase: Option<crate::net::telemetry::StagePhase>,
    pub context_bucket: Option<crate::net::telemetry::ContextBucketId>,
    pub bottleneck_ms_per_layer: Option<f64>,
    pub target_ms_per_layer: Option<f64>,
    pub bottleneck_effective_stage_ms: Option<f64>,
    pub target_effective_stage_ms: Option<f64>,
    pub predicted_improvement_pct: Option<f64>,
    /// Max effective stage time (ms_per_layer * owned_layers) across assigned
    /// stages in the comparable phase/bucket.
    #[serde(alias = "current_objective_ms_per_layer")]
    pub current_objective_effective_stage_ms: Option<f64>,
    /// Predicted max effective stage time after the candidate adjacent move.
    #[serde(alias = "predicted_objective_ms_per_layer")]
    pub predicted_objective_effective_stage_ms: Option<f64>,
    pub candidate_layers: Option<u32>,
    pub candidate_from_range: Option<std::ops::Range<u32>>,
    pub candidate_to_range: Option<std::ops::Range<u32>>,
    /// True when this observation resulted in an applied conservative move plan.
    #[serde(default)]
    pub applied: bool,
    /// True when this observation produced a regression-triggered revert move.
    #[serde(default)]
    pub reverted: bool,
    /// Candidate target assignments for an actionable adjacent move. Internal to
    /// scheduler decision application; not serialized.
    #[serde(default, skip_serializing, skip_deserializing)]
    pub candidate_target_assignments: Option<Vec<Assignment>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SchedulerDecision {
    pub target_assignments: Vec<Assignment>,
    pub plan: RebalancePlan,
    pub triggers: Vec<SchedulerTrigger>,
    /// Advisory capacity/load-shedding hints. Not applied as assignment moves by the runner.
    pub capacity_updates: Vec<NodeCapacityUpdate>,
    /// True if decision is bootstrap/provisional and should be treated as initial.
    pub provisional_bootstrap: bool,
    /// Observe-mode / diagnostic balancing observation. Present when balancing
    /// evaluation produced a would-move or blocked decision.
    #[serde(default)]
    pub observation: Option<SchedulerObservation>,
    /// Transactional regression-tracking snapshot. `evaluate()` computes it without
    /// mutating committed scheduler state; `commit_decision()` applies it when the
    /// runner accepts the decision (including no-change decisions).
    #[serde(skip)]
    pending_last_applied_move: Option<Option<AppliedMoveState>>,
}

impl SchedulerDecision {
    /// True when the decision contains assignment/plan changes to apply.
    /// Capacity updates are advisory diagnostics and do not count as plan changes.
    pub fn has_changes(&self) -> bool {
        !self.plan.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq)]
struct AppliedMoveState {
    phase: StagePhase,
    bucket: crate::net::telemetry::ContextBucketId,
    /// Node that gave up layers in the applied move.
    from_node: String,
    /// Node that received layers in the applied move.
    to_node: String,
    moved_layers: u32,
    /// Baseline max effective stage time (ms_per_layer * owned_layers) before move.
    baseline_objective_effective_stage_ms: f64,
    /// Rolling window of post-move effective-stage objective samples, capped at
    /// `regression_window`. Bounded to prevent unbounded growth and to let old
    /// bad samples age out after improvement, avoiding spurious reverts.
    post_objective_samples: VecDeque<f64>,
    revert_attempts: u32,
}

/// Continuous scheduler for fixed cluster membership.
#[derive(Debug, Clone)]
pub struct Scheduler {
    cfg: SchedulerConfig,
    last_rebalance_at: Option<Instant>,
    last_target: Vec<Assignment>,
    last_applied_move: Option<AppliedMoveState>,
}

impl Scheduler {
    pub fn new(cfg: SchedulerConfig) -> Self {
        Self {
            cfg,
            last_rebalance_at: None,
            last_target: Vec::new(),
            last_applied_move: None,
        }
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.cfg
    }

    pub fn last_target(&self) -> &[Assignment] {
        &self.last_target
    }

    /// Evaluate target assignments from live telemetry. This function does not
    /// mutate executors or committed scheduler state; callers must apply returned
    /// plans only at safe boundaries and commit via [`Self::commit_decision`].
    pub fn evaluate(
        &mut self,
        input: &SchedulerInput,
        now: Instant,
    ) -> anyhow::Result<SchedulerDecision> {
        ensure!(input.total_layers > 0, "total_layers must be > 0");
        ensure!(!input.nodes.is_empty(), "at least one node sample required");

        let mut nodes_by_id: BTreeMap<&str, &SchedulerNodeSample> = BTreeMap::new();
        for n in &input.nodes {
            ensure!(!n.node_id.trim().is_empty(), "node_id must not be empty");
            ensure!(
                nodes_by_id.insert(n.node_id.as_str(), n).is_none(),
                "duplicate node sample {}",
                n.node_id
            );
        }

        let current = if input.current_assignments.is_empty() {
            Vec::new()
        } else {
            validate_contiguous_assignments(&input.current_assignments, input.total_layers)?;
            input.current_assignments.clone()
        };
        for a in &current {
            ensure!(
                nodes_by_id.contains_key(a.node_id.as_str()),
                "current assignment node {} missing from fixed cluster sample",
                a.node_id
            );
        }

        let mut triggers = Vec::new();
        let mut capacity_updates = Vec::new();
        for n in &input.nodes {
            collect_triggers_and_capacity(
                n,
                &self.cfg,
                &mut triggers,
                &mut capacity_updates,
                current
                    .iter()
                    .find(|a| a.node_id == n.node_id)
                    .map(|a| a.len()),
            );
        }

        // Bootstrap is provisional if no current assignment exists.
        if current.is_empty() {
            let specs = build_specs(input, &self.cfg, &capacity_updates);
            let target = crate::net::partition::bootstrap_contiguous_with_ple(
                input.total_layers,
                &specs,
                &input.ple_layers,
                input.require_rank0_ple,
            )?;
            let mut plan = RebalancePlan::default();
            plan.requires_safe_boundary = true;
            plan.request_boundary_only = true;
            triggers.push(SchedulerTrigger {
                kind: SchedulerTriggerKind::Bootstrap,
                node_id: None,
                detail: "provisional bootstrap assignment from live/static capacity".to_string(),
            });
            net_dbg!(
                "scheduler evaluate decision provisional_bootstrap=true triggers={} capacity_updates={} assignments={}",
                triggers.len(),
                capacity_updates.len(),
                target.len()
            );
            for t in &triggers {
                net_dbg!(
                    "scheduler trigger kind={:?} node={:?} detail={}",
                    t.kind,
                    t.node_id,
                    t.detail
                );
            }
            return Ok(SchedulerDecision {
                target_assignments: target,
                plan,
                triggers,
                capacity_updates,
                provisional_bootstrap: true,
                observation: None,
                pending_last_applied_move: None,
            });
        }

        let cooldown = std::time::Duration::from_millis(self.cfg.rebalance_cooldown_ms);
        let in_cooldown = self
            .last_rebalance_at
            .map(|t| now.saturating_duration_since(t) < cooldown)
            .unwrap_or(false);

        let specs = build_specs(input, &self.cfg, &capacity_updates);
        let weight_target = crate::net::partition::bootstrap_contiguous_with_ple(
            input.total_layers,
            &specs,
            &input.ple_layers,
            input.require_rank0_ple,
        )?;
        let mut weight_plan = crate::net::partition::plan_incremental_rebalance_with_ple(
            input.total_layers,
            &current,
            &specs,
            &input.ple_layers,
            input.require_rank0_ple,
        )?;
        annotate_plan_costs(&mut weight_plan, input, &self.cfg);

        let mut observation = observe_balancing_decision(&self.cfg, input, &current);
        let mut target = weight_target.clone();
        let mut plan = weight_plan.clone();

        let has_hard_pressure = triggers.iter().any(|t| {
            matches!(
                t.kind,
                SchedulerTriggerKind::MemoryPressure
                    | SchedulerTriggerKind::MmapSqueeze
                    | SchedulerTriggerKind::IoPressure
            )
        });

        // Regression tracking for last applied conservative move. Gate on the
        // tracked move's phase/bucket directly; do not disengage just because the
        // current observation lost context_bucket metadata (B2). Evaluation is
        // fail-closed on incomplete per-node metrics for the tracked phase (B1).
        // Work on a transactional snapshot: evaluate() must not mutate committed
        // scheduler state; commit_decision() applies this snapshot.
        let mut pending_last_applied_move = self.last_applied_move.clone();
        let mut regression_revert: Option<(Vec<Assignment>, RebalancePlan, SchedulerObservation)> =
            None;
        if matches!(self.cfg.balancing_mode, BalancingMode::Conservative)
            && self.cfg.revert_on_regression
        {
            if let Some(last) = pending_last_applied_move.as_mut() {
                let obs_phase = observation.as_ref().and_then(|o| o.phase);
                let obs_bucket = observation.as_ref().and_then(|o| o.context_bucket);
                if regression_observation_matches(last.phase, last.bucket, obs_phase, obs_bucket) {
                    if let Some(cur_obj) = complete_phase_objective(input, last.phase) {
                        let window = self.cfg.regression_window.max(1) as usize;
                        last.post_objective_samples.push_back(cur_obj);
                        while last.post_objective_samples.len() > window {
                            last.post_objective_samples.pop_front();
                        }
                        if last.post_objective_samples.len() >= window {
                            let avg_post = last.post_objective_samples.iter().sum::<f64>()
                                / last.post_objective_samples.len() as f64;
                            let no_improvement =
                                avg_post >= last.baseline_objective_effective_stage_ms * 0.999;
                            if no_improvement && last.revert_attempts < 1 {
                                // Build single adjacent revert (swap from/to, reverse moved range).
                                let mut rev_target = current.clone();
                                let from_idx =
                                    rev_target.iter().position(|a| a.node_id == last.to_node);
                                let to_idx =
                                    rev_target.iter().position(|a| a.node_id == last.from_node);
                                if let (Some(fi), Some(ti)) = (from_idx, to_idx) {
                                    if fi.abs_diff(ti) == 1 {
                                        let moved = last.moved_layers;
                                        let can_revert = if fi < ti {
                                            // fi is left (currently has moved layers at its end)
                                            rev_target[fi]
                                                .layers
                                                .end
                                                .saturating_sub(rev_target[fi].layers.start)
                                                > moved
                                        } else {
                                            rev_target[fi]
                                                .layers
                                                .end
                                                .saturating_sub(rev_target[fi].layers.start)
                                                > moved
                                        };
                                        if can_revert {
                                            let moved_range = if fi < ti {
                                                let split = rev_target[fi]
                                                    .layers
                                                    .end
                                                    .saturating_sub(moved);
                                                let moved_range =
                                                    split..rev_target[fi].layers.end;
                                                rev_target[fi].layers.end = split;
                                                rev_target[ti].layers.start = split;
                                                moved_range
                                            } else {
                                                let split = rev_target[fi]
                                                    .layers
                                                    .start
                                                    .saturating_add(moved);
                                                let moved_range =
                                                    rev_target[fi].layers.start..split;
                                                rev_target[ti].layers.end = split;
                                                rev_target[fi].layers.start = split;
                                                moved_range
                                            };
                                            let mut ple_capable: std::collections::BTreeSet<
                                                String,
                                            > = std::collections::BTreeSet::new();
                                            for n in &input.nodes {
                                                if n.has_ple_table {
                                                    ple_capable.insert(n.node_id.clone());
                                                }
                                            }
                                            let valid = validate_contiguous_assignments(
                                                &rev_target,
                                                input.total_layers,
                                            )
                                            .is_ok()
                                                && crate::net::partition::validate_ple_assignment(
                                                    &rev_target,
                                                    &input.ple_layers,
                                                    &ple_capable,
                                                    input.require_rank0_ple,
                                                )
                                                .is_ok();
                                            if valid {
                                                let rev_plan = RebalancePlan {
                                                    moves: vec![RebalanceMove {
                                                        model_id: input.model_id.clone(),
                                                        layer_range: moved_range.clone(),
                                                        from_node: last.to_node.clone(),
                                                        to_node: last.from_node.clone(),
                                                        boundary: RebalanceBoundary::BetweenRequests,
                                                        strategy: RebalanceStrategy::Recompute,
                                                        cost: MoveCostEstimate {
                                                            preferred: Some(RebalanceStrategy::Recompute),
                                                            reason: Some(format!(
                                                                "regression revert: avg_post_eff_ms={:.3} baseline_eff_ms={:.3}",
                                                                avg_post, last.baseline_objective_effective_stage_ms
                                                            )),
                                                            ..MoveCostEstimate::default()
                                                        },
                                                    }],
                                                    requires_safe_boundary: true,
                                                    request_boundary_only: true,
                                                };
                                                let rev_obs = SchedulerObservation {
                                                    would_move: true,
                                                    blocked: false,
                                                    reason: format!(
                                                        "regression revert planned after {} samples (avg_eff_ms {:.3} >= baseline_eff_ms {:.3})",
                                                        last.post_objective_samples.len(),
                                                        avg_post,
                                                        last.baseline_objective_effective_stage_ms
                                                    ),
                                                    bottleneck_node: Some(last.to_node.clone()),
                                                    target_node: Some(last.from_node.clone()),
                                                    phase: Some(last.phase),
                                                    context_bucket: Some(last.bucket),
                                                    current_objective_effective_stage_ms: Some(cur_obj),
                                                    predicted_objective_effective_stage_ms: None,
                                                    candidate_layers: Some(moved),
                                                    candidate_from_range: Some(moved_range),
                                                    candidate_to_range: None,
                                                    applied: false,
                                                    reverted: true,
                                                    candidate_target_assignments: Some(
                                                        rev_target.clone(),
                                                    ),
                                                    ..Default::default()
                                                };
                                                regression_revert =
                                                    Some((rev_target, rev_plan, rev_obs));
                                            }
                                        }
                                    }
                                }
                                if regression_revert.is_none() {
                                    // Give up tracking this move to avoid oscillation loops.
                                    last.post_objective_samples.clear();
                                    last.revert_attempts = last.revert_attempts.saturating_add(1);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Apply mode behavior.
        if matches!(self.cfg.balancing_mode, BalancingMode::Disabled) {
            plan.moves.clear();
            plan.requires_safe_boundary = true;
            plan.request_boundary_only = true;
            observation = None;
        } else if matches!(self.cfg.balancing_mode, BalancingMode::Observe) {
            plan.moves.clear();
            plan.requires_safe_boundary = true;
            plan.request_boundary_only = true;
            // keep observation for would-move reporting
        } else {
            // Conservative
            if let Some((rev_target, rev_plan, mut rev_obs)) = regression_revert {
                if in_cooldown && !has_hard_pressure {
                    rev_obs.blocked = true;
                    rev_obs.would_move = false;
                    rev_obs.reverted = false;
                    rev_obs.reason = "regression revert deferred by cooldown".to_string();
                    observation = Some(rev_obs);
                    plan.moves.clear();
                    plan.requires_safe_boundary = true;
                    plan.request_boundary_only = true;
                    target = current.clone();
                } else {
                    target = rev_target;
                    plan = rev_plan;
                    rev_obs.applied = true;
                    observation = Some(rev_obs);
                    triggers.push(SchedulerTrigger {
                        kind: SchedulerTriggerKind::PeriodicRebalance,
                        node_id: None,
                        detail: "regression revert planned at request boundary".to_string(),
                    });
                }
            } else if in_cooldown
                && (!plan.is_empty() || observation.as_ref().map(|o| o.would_move).unwrap_or(false))
                && !has_hard_pressure
            {
                plan.moves.clear();
                plan.requires_safe_boundary = true;
                plan.request_boundary_only = true;
                target = current.clone();
                if let Some(obs) = observation.as_mut() {
                    if obs.would_move {
                        obs.blocked = true;
                        obs.would_move = false;
                        obs.reason = "cooldown active; deferring stage-timing move".to_string();
                        obs.candidate_target_assignments = None;
                    }
                }
                triggers.push(SchedulerTrigger {
                    kind: SchedulerTriggerKind::PeriodicRebalance,
                    node_id: None,
                    detail: "cooldown active; deferring rebalance/move".to_string(),
                });
            } else {
                // Prefer stage-timing adjacent move when observation is actionable.
                let mut applied_stage_timing = false;
                if let Some(obs) = observation.as_mut() {
                    if obs.would_move && !obs.blocked {
                        // Hysteresis: reversing recent move requires extra improvement unless hard pressure.
                        if let Some(last) = pending_last_applied_move.as_ref() {
                            if is_reverse_of_last_move(obs, last) && !has_hard_pressure {
                                let need = (self.cfg.min_improvement_pct as f64
                                    + self.cfg.hysteresis_pct as f64)
                                    .clamp(0.0, 1.0)
                                    * 100.0;
                                let got = obs.predicted_improvement_pct.unwrap_or(0.0);
                                if got <= need {
                                    obs.blocked = true;
                                    obs.would_move = false;
                                    obs.reason = format!(
                                        "hysteresis blocked reverse move: improvement {:.2}% <= required {:.2}%",
                                        got, need
                                    );
                                    obs.candidate_target_assignments = None;
                                }
                            }
                        }
                        if obs.would_move && !obs.blocked {
                            if let Some((cand_target, mut cand_plan)) =
                                build_adjacent_rebalance_plan(input.model_id.as_deref(), obs)
                            {
                                annotate_plan_costs(&mut cand_plan, input, &self.cfg);
                                // Fail closed on invalid targets.
                                let mut ple_capable: std::collections::BTreeSet<String> =
                                    std::collections::BTreeSet::new();
                                for n in &input.nodes {
                                    if n.has_ple_table {
                                        ple_capable.insert(n.node_id.clone());
                                    }
                                }
                                let valid = validate_contiguous_assignments(
                                    &cand_target,
                                    input.total_layers,
                                )
                                .is_ok()
                                    && crate::net::partition::validate_ple_assignment(
                                        &cand_target,
                                        &input.ple_layers,
                                        &ple_capable,
                                        input.require_rank0_ple,
                                    )
                                    .is_ok();
                                if valid && !cand_plan.moves.is_empty() {
                                    target = cand_target;
                                    plan = cand_plan;
                                    obs.applied = true;
                                    obs.reason = format!(
                                        "stage-timing adjacent move planned: {}",
                                        obs.reason
                                    );
                                    applied_stage_timing = true;
                                    triggers.push(SchedulerTrigger {
                                        kind: SchedulerTriggerKind::PeriodicRebalance,
                                        node_id: None,
                                        detail: "stage-timing conservative adjacent move planned"
                                            .to_string(),
                                    });
                                } else {
                                    obs.blocked = true;
                                    obs.would_move = false;
                                    obs.applied = false;
                                    obs.reason = "candidate failed safety validation (fail closed)"
                                        .to_string();
                                    obs.candidate_target_assignments = None;
                                }
                            }
                        }
                    }
                }

                if !applied_stage_timing {
                    let mut applied_hard_pressure_fallback = false;
                    if has_hard_pressure {
                        if let Some(mut hp_obs) = observe_hard_pressure_fallback(
                            &self.cfg,
                            input,
                            &current,
                            &triggers,
                        ) {
                            if hp_obs.would_move && !hp_obs.blocked {
                                if let Some(cand_target) =
                                    hp_obs.candidate_target_assignments.clone()
                                {
                                    let mut ple_capable: std::collections::BTreeSet<String> =
                                        std::collections::BTreeSet::new();
                                    for n in &input.nodes {
                                        if n.has_ple_table {
                                            ple_capable.insert(n.node_id.clone());
                                        }
                                    }
                                    let valid = validate_contiguous_assignments(
                                        &cand_target,
                                        input.total_layers,
                                    )
                                    .is_ok()
                                        && crate::net::partition::validate_ple_assignment(
                                            &cand_target,
                                            &input.ple_layers,
                                            &ple_capable,
                                            input.require_rank0_ple,
                                        )
                                        .is_ok();
                                    if valid {
                                        if let (Some(from_node), Some(to_node), Some(layer_range)) = (
                                            hp_obs.bottleneck_node.clone(),
                                            hp_obs.target_node.clone(),
                                            hp_obs.candidate_from_range.clone(),
                                        ) {
                                            let mut cand_plan = RebalancePlan {
                                                moves: vec![RebalanceMove {
                                                    model_id: input.model_id.clone(),
                                                    layer_range,
                                                    from_node,
                                                    to_node,
                                                    boundary: RebalanceBoundary::BetweenRequests,
                                                    strategy: RebalanceStrategy::Recompute,
                                                    cost: MoveCostEstimate {
                                                        preferred: Some(
                                                            RebalanceStrategy::Recompute,
                                                        ),
                                                        reason: Some(
                                                            "hard pressure conservative adjacent fallback"
                                                                .to_string(),
                                                        ),
                                                        ..MoveCostEstimate::default()
                                                    },
                                                }],
                                                requires_safe_boundary: true,
                                                request_boundary_only: true,
                                            };
                                            annotate_plan_costs(
                                                &mut cand_plan,
                                                input,
                                                &self.cfg,
                                            );
                                            target = cand_target;
                                            plan = cand_plan;
                                            hp_obs.applied = true;
                                            hp_obs.reason = format!(
                                                "hard pressure fallback applied: {}",
                                                hp_obs.reason
                                            );
                                            observation = Some(hp_obs);
                                            applied_hard_pressure_fallback = true;
                                            triggers.push(SchedulerTrigger {
                                                kind: SchedulerTriggerKind::PeriodicRebalance,
                                                node_id: None,
                                                detail:
                                                    "hard-pressure conservative adjacent fallback move planned"
                                                        .to_string(),
                                            });
                                        } else {
                                            hp_obs.blocked = true;
                                            hp_obs.would_move = false;
                                            hp_obs.applied = false;
                                            hp_obs.reason =
                                                "hard pressure fallback fail-closed: incomplete candidate"
                                                    .to_string();
                                            hp_obs.candidate_target_assignments = None;
                                            observation = Some(hp_obs);
                                        }
                                    } else {
                                        hp_obs.blocked = true;
                                        hp_obs.would_move = false;
                                        hp_obs.applied = false;
                                        hp_obs.reason =
                                            "hard pressure fallback fail-closed: candidate failed safety validation"
                                                .to_string();
                                        hp_obs.candidate_target_assignments = None;
                                        observation = Some(hp_obs);
                                    }
                                } else {
                                    hp_obs.blocked = true;
                                    hp_obs.would_move = false;
                                    hp_obs.applied = false;
                                    hp_obs.reason =
                                        "hard pressure fallback fail-closed: missing candidate assignments"
                                            .to_string();
                                    observation = Some(hp_obs);
                                }
                            } else {
                                observation = Some(hp_obs);
                            }
                        } else {
                            observation = Some(SchedulerObservation {
                                would_move: false,
                                blocked: true,
                                reason:
                                    "hard pressure fallback fail-closed: no pressured node candidate"
                                        .to_string(),
                                ..Default::default()
                            });
                        }
                    }

                    if !applied_hard_pressure_fallback {
                        if !plan.is_empty() {
                            // Conservative: stage-timing adjacent single-step moves are the only
                            // balancing actuation. Legacy weight-based multi-move diffs remain
                            // advisory (capacity/bootstrap heuristics) and are not applied.
                            plan.moves.clear();
                            plan.requires_safe_boundary = true;
                            plan.request_boundary_only = true;
                            target = current.clone();
                            if let Some(obs) = observation.as_mut() {
                                let is_hard_pressure_fallback =
                                    obs.reason.contains("hard pressure fallback");
                                if !obs.applied
                                    && !obs.reverted
                                    && !is_hard_pressure_fallback
                                    && !obs.reason.contains("candidate failed safety validation")
                                    && !obs.reason.contains("candidate rejected")
                                {
                                    obs.reason = format!(
                                        "{}; legacy weight-based rebalance suppressed in conservative mode",
                                        obs.reason
                                    );
                                }
                            } else {
                                observation = Some(SchedulerObservation {
                                    would_move: false,
                                    blocked: true,
                                    reason:
                                        "legacy weight-based rebalance suppressed in conservative mode"
                                            .to_string(),
                                    ..Default::default()
                                });
                            }
                        } else {
                            plan.moves.clear();
                            plan.requires_safe_boundary = true;
                            plan.request_boundary_only = true;
                            target = current.clone();
                            if has_hard_pressure {
                                if let Some(obs) = observation.as_mut() {
                                    if !obs.reason.contains("hard pressure fallback") {
                                        obs.reason = format!(
                                            "{}; hard pressure fallback fail-closed: no safe adjacent move exists",
                                            obs.reason
                                        );
                                        obs.blocked = true;
                                        obs.would_move = false;
                                    }
                                } else {
                                    observation = Some(SchedulerObservation {
                                        would_move: false,
                                        blocked: true,
                                        reason:
                                            "hard pressure fallback fail-closed: no safe adjacent move exists"
                                                .to_string(),
                                        ..Default::default()
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        if !matches!(self.cfg.balancing_mode, BalancingMode::Conservative) {
            // Safety: no actuation outside Conservative mode.
            plan.moves.clear();
            plan.requires_safe_boundary = true;
            plan.request_boundary_only = true;
            pending_last_applied_move = None;
        }

        net_dbg!(
            "scheduler evaluate decision provisional_bootstrap=false has_changes={} moves={} triggers={} capacity_updates={} balancing_mode={:?} would_move={}",
            !plan.moves.is_empty(),
            plan.moves.len(),
            triggers.len(),
            capacity_updates.len(),
            self.cfg.balancing_mode,
            observation.as_ref().map(|o| o.would_move).unwrap_or(false)
        );
        for t in &triggers {
            net_dbg!(
                "scheduler trigger kind={:?} node={:?} detail={}",
                t.kind,
                t.node_id,
                t.detail
            );
        }
        if let Some(obs) = &observation {
            net_dbg!(
                "scheduler observation would_move={} blocked={} reason={} bottleneck={:?} target={:?} phase={:?} bucket={:?} improvement_pct={:?} applied={} reverted={}",
                obs.would_move,
                obs.blocked,
                obs.reason,
                obs.bottleneck_node,
                obs.target_node,
                obs.phase,
                obs.context_bucket,
                obs.predicted_improvement_pct,
                obs.applied,
                obs.reverted
            );
        }
        let decision = SchedulerDecision {
            target_assignments: target,
            plan,
            triggers,
            capacity_updates,
            provisional_bootstrap: false,
            observation,
            pending_last_applied_move: Some(pending_last_applied_move),
        };
        Ok(decision)
    }

    /// Commit scheduler state for a decision that was successfully applied by the runner.
    ///
    /// `evaluate()` computes decisions without committing applied-move/cooldown/target state.
    /// Call this only after the runner has successfully applied a decision with changes
    /// (or after a bootstrap/no-change decision that requires no runner apply). On apply failure,
    /// do not call this, so the scheduler does not retain phantom applied state.
    pub fn commit_decision(&mut self, decision: &SchedulerDecision, now: Instant) {
        self.last_target = decision.target_assignments.clone();
        if decision.provisional_bootstrap || decision.has_changes() {
            self.last_rebalance_at = Some(now);
        }

        // Apply transactional regression-tracking snapshot from evaluate(). This keeps
        // regression sample/attempt mutations from leaking when runner skips commit.
        if let Some(pending) = &decision.pending_last_applied_move {
            self.last_applied_move = pending.clone();
        }

        if decision.provisional_bootstrap || !decision.has_changes() {
            return;
        }

        if let Some(obs) = decision.observation.as_ref() {
            if obs.applied && obs.reverted {
                debug_assert!(
                    obs.phase.is_some(),
                    "applied revert observation missing phase"
                );
                debug_assert!(
                    obs.context_bucket.is_some(),
                    "applied revert observation missing context_bucket"
                );
                debug_assert!(
                    obs.bottleneck_node.as_deref().is_some_and(|s| !s.is_empty()),
                    "applied revert observation missing bottleneck_node"
                );
                debug_assert!(
                    obs.target_node.as_deref().is_some_and(|s| !s.is_empty()),
                    "applied revert observation missing target_node"
                );
                debug_assert!(
                    obs.candidate_layers.is_some_and(|l| l > 0),
                    "applied revert observation missing candidate_layers"
                );
                // Regression revert applied: clear tracking for the reverted move.
                self.last_applied_move = None;
                return;
            }
            if obs.applied && !obs.reverted {
                let is_stage_timing_move = obs.phase.is_some()
                    && obs.current_objective_effective_stage_ms.is_some_and(|v| v.is_finite() && v > 0.0);
                if is_stage_timing_move {
                    // Stage-timing adjacent move applied.
                    debug_assert!(
                        obs.context_bucket.is_some(),
                        "applied stage-timing observation missing context_bucket"
                    );
                    debug_assert!(
                        obs.bottleneck_node.as_deref().is_some_and(|s| !s.is_empty()),
                        "applied stage-timing observation missing bottleneck_node"
                    );
                    debug_assert!(
                        obs.target_node.as_deref().is_some_and(|s| !s.is_empty()),
                        "applied stage-timing observation missing target_node"
                    );
                    debug_assert!(
                        obs.candidate_layers.is_some_and(|l| l > 0),
                        "applied stage-timing observation missing candidate_layers"
                    );
                    self.last_applied_move = Some(AppliedMoveState {
                        phase: obs.phase.unwrap_or(StagePhase::Decode),
                        bucket: obs
                            .context_bucket
                            .unwrap_or(crate::net::telemetry::ContextBucketId::C0_4k),
                        from_node: obs.bottleneck_node.clone().unwrap_or_default(),
                        to_node: obs.target_node.clone().unwrap_or_default(),
                        moved_layers: obs.candidate_layers.unwrap_or(1),
                        baseline_objective_effective_stage_ms: obs
                            .current_objective_effective_stage_ms
                            .unwrap_or(0.0),
                        post_objective_samples: VecDeque::new(),
                        revert_attempts: 0,
                    });
                    return;
                }
                // Non-stage-timing applied change (e.g. hard pressure fallback): topology changed.
                self.last_applied_move = None;
                return;
            }
        }

        // Legacy/weight-based plan applied (or any non-stage-timing change): topology changed.
        self.last_applied_move = None;
    }

}

fn collect_triggers_and_capacity(
    n: &SchedulerNodeSample,
    cfg: &SchedulerConfig,
    triggers: &mut Vec<SchedulerTrigger>,
    updates: &mut Vec<NodeCapacityUpdate>,
    current_layers: Option<u32>,
) {
    let mut update = NodeCapacityUpdate {
        node_id: n.node_id.clone(),
        inflight_capacity_scale: 1.0,
        max_layers: None,
        requires_reload_at_safe_boundary: false,
        reason: String::new(),
    };
    let mut reasons: Vec<String> = Vec::new();

    if n.memory.is_pressured(cfg.memory_pressure_high) {
        triggers.push(SchedulerTrigger {
            kind: SchedulerTriggerKind::MemoryPressure,
            node_id: Some(n.node_id.clone()),
            detail: format!(
                "memory pressure_ratio={:?} >= {}",
                n.memory.pressure_ratio, cfg.memory_pressure_high
            ),
        });
        let pressure_scale = if n.storage_backed { 0.75 } else { 0.5 };
        update.inflight_capacity_scale *= pressure_scale;
        update.requires_reload_at_safe_boundary = true;
        if !n.storage_backed {
            if let Some(cur) = current_layers {
                update.max_layers = Some(cur.saturating_sub(1).max(1));
            }
        }
        reasons.push("memory pressure".to_string());
    }
    let mmap_fault_high = cfg.mmap_fault_high.max(1);
    if n.mmap_residency_ratio
        .map(|r| r.is_finite() && r < 0.55)
        .unwrap_or(false)
        || n.mmap_faults.unwrap_or(0) > mmap_fault_high
    {
        triggers.push(SchedulerTrigger {
            kind: SchedulerTriggerKind::MmapSqueeze,
            node_id: Some(n.node_id.clone()),
            detail: format!(
                "mmap squeeze residency={:?} major_faults={:?}",
                n.mmap_residency_ratio, n.mmap_faults
            ),
        });
        update.inflight_capacity_scale *= 0.7;
        update.requires_reload_at_safe_boundary = true;
        if let Some(cur) = current_layers {
            let cap = cur.saturating_sub(1).max(1);
            update.max_layers = Some(update.max_layers.map(|m| m.min(cap)).unwrap_or(cap));
        }
        reasons.push("mmap squeeze".to_string());
    }
    if n.io_stall_ratio
        .map(|r| r.is_finite() && r >= cfg.io_stall_high as f64)
        .unwrap_or(false)
    {
        triggers.push(SchedulerTrigger {
            kind: SchedulerTriggerKind::IoPressure,
            node_id: Some(n.node_id.clone()),
            detail: format!(
                "io_stall_ratio={:?} >= {}",
                n.io_stall_ratio, cfg.io_stall_high
            ),
        });
        update.inflight_capacity_scale *= 0.6;
        update.requires_reload_at_safe_boundary = true;
        if let Some(cur) = current_layers {
            let cap = cur.saturating_sub(1).max(1);
            update.max_layers = Some(update.max_layers.map(|m| m.min(cap)).unwrap_or(cap));
        }
        reasons.push("io pressure".to_string());
    }

    let jitter_bad = n
        .jitter_secs
        .map(|j| j.is_finite() && j * 1_000_000.0 >= cfg.rtt_jitter_high_us as f64)
        .unwrap_or(false);
    if jitter_bad {
        triggers.push(SchedulerTrigger {
            kind: SchedulerTriggerKind::NetworkJitter,
            node_id: Some(n.node_id.clone()),
            detail: format!(
                "jitter_secs={:?} threshold_us={}",
                n.jitter_secs, cfg.rtt_jitter_high_us
            ),
        });
        update.inflight_capacity_scale *= 0.6;
        reasons.push("network jitter".to_string());
    }
    if n.loss_ppm >= cfg.loss_high_ppm {
        triggers.push(SchedulerTrigger {
            kind: SchedulerTriggerKind::NetworkLoss,
            node_id: Some(n.node_id.clone()),
            detail: format!(
                "loss_ppm={} threshold_ppm={}",
                n.loss_ppm, cfg.loss_high_ppm
            ),
        });
        update.inflight_capacity_scale *= 0.5;
        reasons.push("network loss".to_string());
    }
    if n.timeout_count > 0 {
        triggers.push(SchedulerTrigger {
            kind: SchedulerTriggerKind::TimeoutProxy,
            node_id: Some(n.node_id.clone()),
            detail: format!("timeout_count={}", n.timeout_count),
        });
        update.inflight_capacity_scale *= 0.7;
        reasons.push("timeouts".to_string());
    }
    if n.executor_stall_ms > 0.0 {
        triggers.push(SchedulerTrigger {
            kind: SchedulerTriggerKind::ExecutorStall,
            node_id: Some(n.node_id.clone()),
            detail: format!("executor_stall_ms={}", n.executor_stall_ms),
        });
        update.inflight_capacity_scale *= 0.8;
        reasons.push("executor stall".to_string());
    }
    if n.queue_depth > 4 {
        triggers.push(SchedulerTrigger {
            kind: SchedulerTriggerKind::QueueImbalance,
            node_id: Some(n.node_id.clone()),
            detail: format!("queue_depth={}", n.queue_depth),
        });
        update.inflight_capacity_scale *= 0.85;
        reasons.push("queue depth".to_string());
    }

    if !reasons.is_empty() {
        update.inflight_capacity_scale = update.inflight_capacity_scale.clamp(0.1, 1.0);
        update.reason = reasons.join(", ");
        updates.push(update);
    }
}

fn build_specs(
    input: &SchedulerInput,
    cfg: &SchedulerConfig,
    capacity_updates: &[NodeCapacityUpdate],
) -> Vec<NodePartitionSpec> {
    let cap_by_node: BTreeMap<&str, &NodeCapacityUpdate> = capacity_updates
        .iter()
        .map(|u| (u.node_id.as_str(), u))
        .collect();
    let mut specs = Vec::with_capacity(input.nodes.len());
    for n in &input.nodes {
        let mut weight = effective_weight(n, cfg);
        let mut max_layers = None;
        if let Some(u) = cap_by_node.get(n.node_id.as_str()) {
            weight *= u.inflight_capacity_scale.clamp(0.1, 1.0);
            max_layers = u.max_layers;
        }
        // Keep weights positive and finite for bootstrap_contiguous.
        if !weight.is_finite() || weight <= 0.0 {
            weight = 0.1;
        }
        specs.push(NodePartitionSpec {
            node_id: n.node_id.clone(),
            weight: weight as f32,
            max_layers,
            has_ple_table: n.has_ple_table,
        });
    }
    specs
}

fn effective_weight(n: &SchedulerNodeSample, cfg: &SchedulerConfig) -> f64 {
    let mut w = if let Some(tps) = n.tokens_per_sec.filter(|v| v.is_finite() && *v > 0.0) {
        tps
    } else if let Some(ms) = n.avg_ms_per_layer.filter(|v| v.is_finite() && *v > 0.0) {
        1000.0 / ms
    } else {
        1.0
    };

    // Queue/stall penalties.
    let q_penalty = 1.0 / (1.0 + n.queue_depth as f64 * 0.25 + n.inflight_requests as f64 * 0.15);
    w *= q_penalty;
    if n.executor_stall_ms > 0.0 {
        w *= 1.0 / (1.0 + (n.executor_stall_ms / 100.0));
    }

    // Memory pressure / mmap squeeze.
    if let Some(p) = n.memory.pressure_ratio.filter(|v| v.is_finite()) {
        if p >= cfg.memory_pressure_high as f64 {
            w *= if n.storage_backed { 0.55 } else { 0.25 };
        } else if p >= cfg.memory_pressure_low as f64 {
            w *= if n.storage_backed { 0.75 } else { 0.6 };
        }
    }
    if let Some(r) = n.mmap_residency_ratio.filter(|v| v.is_finite()) {
        let clamped = r.clamp(0.0, 1.0);
        w *= 0.4 + 0.6 * clamped;
    }
    if n.mmap_faults.unwrap_or(0) > cfg.mmap_fault_high.max(1) {
        w *= 0.7;
    }
    if let Some(io) = n.io_stall_ratio.filter(|v| v.is_finite()) {
        if io >= cfg.io_stall_high as f64 {
            w *= 0.5;
        } else if io >= (cfg.io_stall_high as f64 * 0.5) {
            w *= 0.75;
        }
    }

    // Network degradation reduces desirability of owning more layers when it implies more boundaries/traffic.
    if n.network_degraded(cfg) {
        w *= 0.85;
    }
    w.max(0.05)
}

fn annotate_plan_costs(plan: &mut RebalancePlan, input: &SchedulerInput, cfg: &SchedulerConfig) {
    let by_id: BTreeMap<&str, &SchedulerNodeSample> = input
        .nodes
        .iter()
        .map(|n| (n.node_id.as_str(), n))
        .collect();
    for mv in &mut plan.moves {
        let from = by_id.get(mv.from_node.as_str()).copied();
        let to = by_id.get(mv.to_node.as_str()).copied();
        let cost = estimate_move_cost(mv, from, to, input.total_layers, cfg);
        mv.strategy = cost.preferred.unwrap_or(mv.strategy);
        mv.cost = cost;
        // Phase 4: request-boundary only is applied. Decode-step is planning hook only.
        mv.boundary = RebalanceBoundary::BetweenRequests;
    }
    plan.request_boundary_only = true;
    plan.requires_safe_boundary = !plan.moves.is_empty();
}

/// Estimates KV transfer vs recompute cost for a contiguous layer move.
/// This is a planning hook; it does not perform any transfer or mutation.
pub fn estimate_move_cost(
    mv: &RebalanceMove,
    from: Option<&SchedulerNodeSample>,
    to: Option<&SchedulerNodeSample>,
    total_layers: u32,
    cfg: &SchedulerConfig,
) -> MoveCostEstimate {
    let layers = mv.layer_range.end.saturating_sub(mv.layer_range.start) as u64;
    let bytes_per_layer = from
        .and_then(|n| n.bytes_per_layer)
        .or_else(|| to.and_then(|n| n.bytes_per_layer))
        .unwrap_or(64 * 1024 * 1024); // conservative default: 64 MiB/layer
    let kv_bytes = layers.saturating_mul(bytes_per_layer);

    let bw = from
        .and_then(|n| n.bandwidth_bps)
        .or_else(|| to.and_then(|n| n.bandwidth_bps))
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(125_000_000.0); // 1GbE default bytes/s

    let jitter = from
        .and_then(|n| n.jitter_secs)
        .or_else(|| to.and_then(|n| n.jitter_secs))
        .unwrap_or(0.0);
    let loss = from
        .map(|n| n.loss_ppm)
        .unwrap_or(0)
        .max(to.map(|n| n.loss_ppm).unwrap_or(0));
    let timeout =
        from.map(|n| n.timeout_count).unwrap_or(0) + to.map(|n| n.timeout_count).unwrap_or(0);
    let net_bad = jitter * 1_000_000.0 >= cfg.rtt_jitter_high_us as f64
        || loss >= cfg.loss_high_ppm
        || timeout > 0;
    let network_penalty = if net_bad { 2.5 } else { 1.0 }
        + (loss as f64 / 1_000_000.0) * 10.0
        + (timeout as f64 * 0.5);

    let kv_transfer_ms = ((kv_bytes as f64 / bw) * 1000.0) * network_penalty;

    let ms_per_layer = to
        .and_then(|n| n.avg_ms_per_layer)
        .or_else(|| from.and_then(|n| n.avg_ms_per_layer))
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(10.0);
    let recompute_tokens = 256u64; // conservative prompt+decode replay budget; planner hook can override
    let recompute_ms = layers as f64 * ms_per_layer * (recompute_tokens as f64 / 128.0).max(1.0);

    let memory_penalty = from
        .and_then(|n| n.memory.pressure_ratio)
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);

    let prefer_ratio = cfg.recompute_prefer_ratio.unwrap_or(1.0) as f64;
    let preferred = if net_bad || kv_transfer_ms * prefer_ratio > recompute_ms {
        RebalanceStrategy::Recompute
    } else if memory_penalty >= cfg.memory_pressure_high as f64 {
        RebalanceStrategy::Recompute
    } else {
        RebalanceStrategy::KvTransfer
    };

    let reason = Some(format!(
        "layers={} kv_bytes={} kv_ms={:.2} recompute_ms={:.2} net_bad={} penalty={:.2}",
        layers, kv_bytes, kv_transfer_ms, recompute_ms, net_bad, network_penalty
    ));

    let _ = total_layers;
    MoveCostEstimate {
        kv_bytes,
        kv_transfer_ms,
        recompute_ms,
        recompute_tokens,
        network_penalty,
        memory_penalty,
        preferred: Some(preferred),
        reason,
    }
}

/// Planning-only helper for decode-step drained-barrier moves (phase 2 hook).
/// This does not execute moves and must not be used for mid-forward mutation.
pub fn plan_decode_step_barrier_move(
    model_id: Option<String>,
    layer_range: std::ops::Range<u32>,
    from_node: String,
    to_node: String,
    from: Option<&SchedulerNodeSample>,
    to: Option<&SchedulerNodeSample>,
    total_layers: u32,
    cfg: &SchedulerConfig,
) -> RebalanceMove {
    let mut mv = RebalanceMove {
        model_id,
        layer_range,
        from_node,
        to_node,
        boundary: RebalanceBoundary::DecodeStepBarrier,
        strategy: RebalanceStrategy::Recompute,
        cost: MoveCostEstimate::default(),
    };
    let cost = estimate_move_cost(&mv, from, to, total_layers, cfg);
    mv.strategy = cost.preferred.unwrap_or(RebalanceStrategy::Recompute);
    mv.cost = cost;
    mv
}

#[derive(Debug, Clone)]
struct NodeScore {
    node_id: String,
    range: std::ops::Range<u32>,
    ms_per_layer: f64,
    _phase: StagePhase,
    bucket: crate::net::telemetry::ContextBucketId,
    _source: &'static str,
}

fn actuation_phase(cfg: &SchedulerConfig, nodes: &[SchedulerNodeSample]) -> Option<StagePhase> {
    match cfg.phase_mode {
        PhaseMode::DecodeOnly => Some(StagePhase::Decode),
        PhaseMode::PrefillOnly => Some(StagePhase::Prefill),
        PhaseMode::Separate => {
            let has_decode = nodes.iter().any(|n| {
                n.phase == Some(StagePhase::Decode)
                    && (n.stage_ms_per_layer.is_some()
                        || n.avg_ms_per_layer.is_some()
                        || n.tokens_per_sec.is_some())
            });
            let has_prefill = nodes.iter().any(|n| {
                n.phase == Some(StagePhase::Prefill)
                    && (n.stage_ms_per_layer.is_some()
                        || n.avg_ms_per_layer.is_some()
                        || n.tokens_per_sec.is_some())
            });
            if has_decode {
                Some(StagePhase::Decode)
            } else if has_prefill {
                Some(StagePhase::Prefill)
            } else {
                None
            }
        }
    }
}

fn sample_ms_per_layer_for_phase(
    n: &SchedulerNodeSample,
    phase: StagePhase,
) -> Option<(f64, crate::net::telemetry::ContextBucketId, &'static str)> {
    // Balancing actuation/observation is fail-closed: require explicit stage-timing
    // phase match. Untagged/legacy metrics must not drive stage-timing decisions.
    if n.phase != Some(phase) {
        return None;
    }
    let bucket = match n.context_bucket {
        Some(bucket) => bucket,
        None => {
            let kv = n.kv_length.unwrap_or(0);
            if kv == 0 {
                return None;
            }
            crate::net::telemetry::ContextBucketId::from_kv(kv)
        }
    };
    if let Some(ms) = n.stage_ms_per_layer.filter(|v| v.is_finite() && *v > 0.0) {
        return Some((ms, bucket, "stage_ewma"));
    }
    if let Some(eff) = n.effective_stage_ms.filter(|v| v.is_finite() && *v > 0.0) {
        let owned = n
            .current_range
            .as_ref()
            .map(|r| r.end.saturating_sub(r.start))
            .unwrap_or(0);
        if owned > 0 {
            let ms = eff / owned as f64;
            if ms.is_finite() && ms > 0.0 {
                return Some((ms, bucket, "effective_stage_ms"));
            }
        }
    }
    None
}

fn uniform_comparable_bucket(
    scores: &[NodeScore],
) -> Option<crate::net::telemetry::ContextBucketId> {
    let first = scores.first()?.bucket;
    if scores.iter().all(|s| s.bucket == first) {
        Some(first)
    } else {
        None
    }
}

fn bucket_coverage_summary(scores: &[NodeScore]) -> String {
    scores
        .iter()
        .map(|s| format!("{}={}", s.node_id, s.bucket.label()))
        .collect::<Vec<_>>()
        .join(",")
}

fn build_node_scores(input: &SchedulerInput, phase: StagePhase) -> Vec<NodeScore> {
    let mut scores = Vec::new();
    for a in &input.current_assignments {
        let Some(n) = input.nodes.iter().find(|n| n.node_id == a.node_id) else {
            continue;
        };
        let Some((ms_per_layer, bucket, source)) = sample_ms_per_layer_for_phase(n, phase) else {
            continue;
        };
        scores.push(NodeScore {
            node_id: a.node_id.clone(),
            range: a.layers.clone(),
            ms_per_layer,
            _phase: phase,
            bucket,
            _source: source,
        });
    }
    scores.sort_by(|a, b| a.range.start.cmp(&b.range.start));
    scores
}

fn node_effective_stage_ms(score: &NodeScore) -> Option<f64> {
    let layers = score.range.end.saturating_sub(score.range.start);
    if layers == 0 {
        return None;
    }
    let eff = score.ms_per_layer * layers as f64;
    (eff.is_finite() && eff > 0.0).then_some(eff)
}

fn objective_max_effective_stage_ms(scores: &[NodeScore]) -> Option<f64> {
    scores
        .iter()
        .filter_map(node_effective_stage_ms)
        .fold(None, |acc: Option<f64>, v| Some(acc.map_or(v, |a| a.max(v))))
}

fn build_adjacent_rebalance_plan(
    model_id: Option<&str>,
    obs: &SchedulerObservation,
) -> Option<(Vec<Assignment>, RebalancePlan)> {
    let target_assignments = obs.candidate_target_assignments.clone()?;
    let from_node = obs.bottleneck_node.clone()?;
    let to_node = obs.target_node.clone()?;
    let layer_range = obs.candidate_from_range.clone()?;
    let mut mv = RebalanceMove {
        model_id: model_id.map(|s| s.to_string()),
        layer_range,
        from_node,
        to_node,
        boundary: RebalanceBoundary::BetweenRequests,
        strategy: RebalanceStrategy::Recompute,
        cost: MoveCostEstimate {
            preferred: Some(RebalanceStrategy::Recompute),
            reason: Some("stage-timing adjacent conservative move".to_string()),
            ..MoveCostEstimate::default()
        },
    };
    // Keep cost fields conservative/simple; caller may annotate with estimate_move_cost.
    mv.cost.reason = Some(format!(
        "stage_timing_adjacent predicted_improvement_pct={:.2}",
        obs.predicted_improvement_pct.unwrap_or(0.0)
    ));
    Some((
        target_assignments,
        RebalancePlan {
            moves: vec![mv],
            requires_safe_boundary: true,
            request_boundary_only: true,
        },
    ))
}

fn is_reverse_of_last_move(obs: &SchedulerObservation, last: &AppliedMoveState) -> bool {
    // Reversal means moving layers back across the same adjacent boundary in opposite direction.
    match (
        obs.bottleneck_node.as_deref(),
        obs.target_node.as_deref(),
        obs.candidate_layers,
    ) {
        (Some(b), Some(t), Some(layers)) => {
            b == last.to_node
                && t == last.from_node
                && layers == last.moved_layers
                && obs.phase == Some(last.phase)
        }
        _ => false,
    }
}

fn hard_pressure_node_score(n: &SchedulerNodeSample, cfg: &SchedulerConfig) -> f64 {
    let mut score = 0.0f64;
    if let Some(p) = n.memory.pressure_ratio.filter(|v| v.is_finite()) {
        if p >= cfg.memory_pressure_high as f64 {
            score += p.max(0.0) * 10.0;
        } else if p >= cfg.memory_pressure_low as f64 {
            score += p.max(0.0) * 5.0;
        }
    }
    if let Some(io) = n.io_stall_ratio.filter(|v| v.is_finite()) {
        if io >= cfg.io_stall_high as f64 {
            score += io.max(0.0) * 8.0;
        } else if io >= (cfg.io_stall_high as f64 * 0.5) {
            score += io.max(0.0) * 4.0;
        }
    }
    if n.mmap_residency_ratio
        .map(|r| r.is_finite() && r < 0.55)
        .unwrap_or(false)
    {
        score += 3.0;
    }
    let mmap_fault_high = cfg.mmap_fault_high.max(1);
    if n.mmap_faults.unwrap_or(0) > mmap_fault_high {
        score += 3.0;
    }
    score
}

fn has_hard_pressure_trigger(triggers: &[SchedulerTrigger], node_id: &str) -> bool {
    triggers.iter().any(|t| {
        t.node_id.as_deref() == Some(node_id)
            && matches!(
                t.kind,
                SchedulerTriggerKind::MemoryPressure
                    | SchedulerTriggerKind::MmapSqueeze
                    | SchedulerTriggerKind::IoPressure
            )
    })
}

fn observe_hard_pressure_fallback(
    cfg: &SchedulerConfig,
    input: &SchedulerInput,
    current: &[Assignment],
    triggers: &[SchedulerTrigger],
) -> Option<SchedulerObservation> {
    if current.len() < 2 {
        return Some(SchedulerObservation {
            would_move: false,
            blocked: true,
            reason: "hard pressure fallback fail-closed: insufficient nodes for adjacent move"
                .to_string(),
            ..Default::default()
        });
    }

    let mut pressured: Vec<(usize, f64)> = Vec::new();
    for (idx, a) in current.iter().enumerate() {
        if !has_hard_pressure_trigger(triggers, &a.node_id) {
            continue;
        }
        let Some(n) = input.nodes.iter().find(|n| n.node_id == a.node_id) else {
            continue;
        };
        pressured.push((idx, hard_pressure_node_score(n, cfg)));
    }
    if pressured.is_empty() {
        return None;
    }
    pressured.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut ple_capable: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for n in &input.nodes {
        if n.has_ple_table {
            ple_capable.insert(n.node_id.clone());
        }
    }

    let mut last_blocked: Option<SchedulerObservation> = None;
    for (pidx, _score) in pressured {
        let p = &current[pidx];
        let p_len = p.layers.end.saturating_sub(p.layers.start);
        let move_layers = cfg.max_move_layers_per_step.max(1);
        if p_len <= move_layers {
            last_blocked = Some(SchedulerObservation {
                would_move: false,
                blocked: true,
                reason: format!(
                    "hard pressure fallback fail-closed: pressured node {} has no movable layers",
                    p.node_id
                ),
                bottleneck_node: Some(p.node_id.clone()),
                candidate_layers: Some(move_layers),
                ..Default::default()
            });
            continue;
        }

        let mut neighbors: Vec<usize> = Vec::new();
        if pidx > 0 {
            neighbors.push(pidx - 1);
        }
        if pidx + 1 < current.len() {
            neighbors.push(pidx + 1);
        }
        neighbors.sort_by(|&l, &r| {
            let ls = input
                .nodes
                .iter()
                .find(|n| n.node_id == current[l].node_id)
                .map(|n| hard_pressure_node_score(n, cfg))
                .unwrap_or(f64::INFINITY);
            let rs = input
                .nodes
                .iter()
                .find(|n| n.node_id == current[r].node_id)
                .map(|n| hard_pressure_node_score(n, cfg))
                .unwrap_or(f64::INFINITY);
            ls.partial_cmp(&rs)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    let lw = input
                        .nodes
                        .iter()
                        .find(|n| n.node_id == current[l].node_id)
                        .map(|n| effective_weight(n, cfg))
                        .unwrap_or(0.0);
                    let rw = input
                        .nodes
                        .iter()
                        .find(|n| n.node_id == current[r].node_id)
                        .map(|n| effective_weight(n, cfg))
                        .unwrap_or(0.0);
                    rw.partial_cmp(&lw).unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| current[l].node_id.cmp(&current[r].node_id))
        });

        for nidx in neighbors {
            let target = &current[nidx];
            let mut cand = current.to_vec();
            let bi = cand.iter().position(|a| a.node_id == p.node_id);
            let ti = cand.iter().position(|a| a.node_id == target.node_id);
            let (Some(bi), Some(ti)) = (bi, ti) else { continue };
            if bi.abs_diff(ti) != 1 {
                continue;
            }

            let (from_range, to_range) = if bi < ti {
                let split = cand[bi].layers.end.saturating_sub(move_layers);
                let moved = split..cand[bi].layers.end;
                cand[bi].layers.end = split;
                let old_start = cand[ti].layers.start;
                cand[ti].layers.start = split;
                (moved, old_start..cand[ti].layers.end)
            } else {
                let split = cand[bi].layers.start.saturating_add(move_layers);
                let moved = cand[bi].layers.start..split;
                let old_end = cand[ti].layers.end;
                cand[ti].layers.end = split;
                cand[bi].layers.start = split;
                (moved, cand[ti].layers.start..old_end)
            };

            if cand[bi].layers.start >= cand[bi].layers.end
                || cand[ti].layers.start >= cand[ti].layers.end
            {
                last_blocked = Some(SchedulerObservation {
                    would_move: false,
                    blocked: true,
                    reason: format!(
                        "hard pressure fallback fail-closed: invalid empty range moving away from {}",
                        p.node_id
                    ),
                    bottleneck_node: Some(p.node_id.clone()),
                    target_node: Some(target.node_id.clone()),
                    candidate_layers: Some(move_layers),
                    candidate_from_range: Some(from_range.clone()),
                    candidate_to_range: Some(to_range.clone()),
                    ..Default::default()
                });
                continue;
            }

            if let Err(e) = validate_contiguous_assignments(&cand, input.total_layers) {
                last_blocked = Some(SchedulerObservation {
                    would_move: false,
                    blocked: true,
                    reason: format!(
                        "hard pressure fallback fail-closed: contiguous validation failed: {e}"
                    ),
                    bottleneck_node: Some(p.node_id.clone()),
                    target_node: Some(target.node_id.clone()),
                    candidate_layers: Some(move_layers),
                    candidate_from_range: Some(from_range.clone()),
                    candidate_to_range: Some(to_range.clone()),
                    ..Default::default()
                });
                continue;
            }
            if let Err(e) = crate::net::partition::validate_ple_assignment(
                &cand,
                &input.ple_layers,
                &ple_capable,
                input.require_rank0_ple,
            ) {
                last_blocked = Some(SchedulerObservation {
                    would_move: false,
                    blocked: true,
                    reason: format!(
                        "hard pressure fallback fail-closed: PLE validation failed: {e}"
                    ),
                    bottleneck_node: Some(p.node_id.clone()),
                    target_node: Some(target.node_id.clone()),
                    candidate_layers: Some(move_layers),
                    candidate_from_range: Some(from_range.clone()),
                    candidate_to_range: Some(to_range.clone()),
                    ..Default::default()
                });
                continue;
            }

            return Some(SchedulerObservation {
                would_move: true,
                blocked: false,
                reason: format!(
                    "hard pressure fallback: moving {} layer(s) away from pressured node {} to adjacent {}",
                    move_layers, p.node_id, target.node_id
                ),
                bottleneck_node: Some(p.node_id.clone()),
                target_node: Some(target.node_id.clone()),
                candidate_layers: Some(move_layers),
                candidate_from_range: Some(from_range),
                candidate_to_range: Some(to_range),
                applied: false,
                reverted: false,
                candidate_target_assignments: Some(cand),
                ..Default::default()
            });
        }
    }

    last_blocked.or_else(|| {
        Some(SchedulerObservation {
            would_move: false,
            blocked: true,
            reason: "hard pressure fallback fail-closed: no safe adjacent move exists".to_string(),
            ..Default::default()
        })
    })
}

fn regression_observation_matches(
    last_phase: crate::net::telemetry::StagePhase,
    last_bucket: crate::net::telemetry::ContextBucketId,
    obs_phase: Option<crate::net::telemetry::StagePhase>,
    obs_bucket: Option<crate::net::telemetry::ContextBucketId>,
) -> bool {
    let phase_matches = obs_phase.is_none_or(|p| p == last_phase);
    let bucket_matches = obs_bucket.is_none_or(|b| b == last_bucket);
    phase_matches && bucket_matches
}

/// Regression objective over the tracked phase: max effective stage time
/// (`ms_per_layer * owned_layers`) across assigned nodes. Returns None when any
/// assigned node lacks a valid stage score for `phase`, or when phase-matched
/// samples are not bucket-comparable (fail-closed/inconclusive).
fn complete_phase_objective(input: &SchedulerInput, phase: StagePhase) -> Option<f64> {
    let scores = build_node_scores(input, phase);
    if scores.len() != input.current_assignments.len() {
        return None;
    }
    uniform_comparable_bucket(&scores)?;
    objective_max_effective_stage_ms(&scores)
}

fn observe_balancing_decision(
    cfg: &SchedulerConfig,
    input: &SchedulerInput,
    current: &[Assignment],
) -> Option<SchedulerObservation> {
    if matches!(cfg.balancing_mode, BalancingMode::Disabled) {
        return None;
    }
    if current.len() < 2 {
        return Some(SchedulerObservation {
            would_move: false,
            blocked: true,
            reason: "insufficient nodes for adjacent move".to_string(),
            ..Default::default()
        });
    }
    let Some(phase) = actuation_phase(cfg, &input.nodes) else {
        return Some(SchedulerObservation {
            would_move: false,
            blocked: true,
            reason: "no phase/bucket telemetry available (fail closed)".to_string(),
            ..Default::default()
        });
    };

    let scores = build_node_scores(input, phase);
    if scores.len() != current.len() {
        return Some(SchedulerObservation {
            would_move: false,
            blocked: true,
            reason: "missing per-node stage metrics (fail closed)".to_string(),
            phase: Some(phase),
            ..Default::default()
        });
    }
    let Some(comparable_bucket) = uniform_comparable_bucket(&scores) else {
        return Some(SchedulerObservation {
            would_move: false,
            blocked: true,
            reason: format!(
                "mixed context buckets across assigned nodes (fail closed): {}",
                bucket_coverage_summary(&scores)
            ),
            phase: Some(phase),
            ..Default::default()
        });
    };
    let Some(current_obj) = objective_max_effective_stage_ms(&scores) else {
        return Some(SchedulerObservation {
            would_move: false,
            blocked: true,
            reason: "missing objective metric (fail closed)".to_string(),
            phase: Some(phase),
            context_bucket: Some(comparable_bucket),
            ..Default::default()
        });
    };

    // Bottleneck: highest effective stage time (ms_per_layer * owned_layers).
    // Tie: earlier rank (stable iteration order by range.start).
    let mut bottleneck_idx = 0usize;
    let mut bottleneck_eff = node_effective_stage_ms(&scores[0]).unwrap_or(0.0);
    for i in 1..scores.len() {
        let eff = node_effective_stage_ms(&scores[i]).unwrap_or(0.0);
        if eff > bottleneck_eff {
            bottleneck_idx = i;
            bottleneck_eff = eff;
        }
    }
    let b = &scores[bottleneck_idx];
    let b_eff = node_effective_stage_ms(b);
    let mut best: Option<SchedulerObservation> = None;

    let neighbor_indices: [Option<usize>; 2] = [
        bottleneck_idx.checked_sub(1),
        if bottleneck_idx + 1 < scores.len() {
            Some(bottleneck_idx + 1)
        } else {
            None
        },
    ];
    for nidx_opt in neighbor_indices.into_iter().flatten() {
        let target = &scores[nidx_opt];
        let target_eff = node_effective_stage_ms(target);
        let move_layers = cfg.max_move_layers_per_step.max(1);
        let b_len = b.range.end.saturating_sub(b.range.start);
        if b_len <= move_layers {
            continue;
        }
        // Build candidate target assignments (contiguous adjacent move only).
        let mut cand = current.to_vec();
        let bi = cand.iter().position(|a| a.node_id == b.node_id);
        let ti = cand.iter().position(|a| a.node_id == target.node_id);
        let (Some(bi), Some(ti)) = (bi, ti) else {
            continue;
        };
        if bi.abs_diff(ti) != 1 {
            continue;
        }
        // Move from bottleneck to neighbor by shrinking bottleneck on shared boundary.
        let (from_range, to_range) = if bi < ti {
            // bottleneck is left of target: move rightmost layers of bottleneck to target start
            let split = cand[bi].layers.end.saturating_sub(move_layers);
            let moved = split..cand[bi].layers.end;
            cand[bi].layers.end = split;
            let old_start = cand[ti].layers.start;
            cand[ti].layers.start = split;
            (moved, old_start..cand[ti].layers.end)
        } else {
            // bottleneck is right of target: move leftmost layers of bottleneck to target end
            let split = cand[bi].layers.start.saturating_add(move_layers);
            let moved = cand[bi].layers.start..split;
            let old_end = cand[ti].layers.end;
            cand[ti].layers.end = split;
            cand[bi].layers.start = split;
            (moved, cand[ti].layers.start..old_end)
        };
        if cand[bi].layers.start >= cand[bi].layers.end
            || cand[ti].layers.start >= cand[ti].layers.end
        {
            continue;
        }
        if let Err(e) = validate_contiguous_assignments(&cand, input.total_layers) {
            let obs = SchedulerObservation {
                would_move: false,
                blocked: true,
                reason: format!("candidate rejected: {e}"),
                bottleneck_node: Some(b.node_id.clone()),
                target_node: Some(target.node_id.clone()),
                phase: Some(phase),
                context_bucket: Some(b.bucket),
                bottleneck_ms_per_layer: Some(b.ms_per_layer),
                target_ms_per_layer: Some(target.ms_per_layer),
                bottleneck_effective_stage_ms: b_eff,
                target_effective_stage_ms: target_eff,
                current_objective_effective_stage_ms: Some(current_obj),
                candidate_layers: Some(move_layers),
                candidate_from_range: Some(from_range.clone()),
                candidate_to_range: Some(to_range.clone()),
                ..Default::default()
            };
            if best.as_ref().map(|o| !o.blocked).unwrap_or(false) {
                continue;
            }
            best = Some(obs);
            continue;
        }
        let mut ple_capable: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for n in &input.nodes {
            if n.has_ple_table {
                ple_capable.insert(n.node_id.clone());
            }
        }
        if let Err(e) = crate::net::partition::validate_ple_assignment(
            &cand,
            &input.ple_layers,
            &ple_capable,
            input.require_rank0_ple,
        ) {
            let obs = SchedulerObservation {
                would_move: false,
                blocked: true,
                reason: format!("candidate rejected by PLE: {e}"),
                bottleneck_node: Some(b.node_id.clone()),
                target_node: Some(target.node_id.clone()),
                phase: Some(phase),
                context_bucket: Some(b.bucket),
                bottleneck_ms_per_layer: Some(b.ms_per_layer),
                target_ms_per_layer: Some(target.ms_per_layer),
                bottleneck_effective_stage_ms: b_eff,
                target_effective_stage_ms: target_eff,
                current_objective_effective_stage_ms: Some(current_obj),
                candidate_layers: Some(move_layers),
                candidate_from_range: Some(from_range.clone()),
                candidate_to_range: Some(to_range.clone()),
                ..Default::default()
            };
            if best.as_ref().map(|o| !o.blocked).unwrap_or(false) {
                continue;
            }
            best = Some(obs);
            continue;
        }

        // Predict objective from effective stage times (ms_per_layer * owned_layers).
        let b_layers = b.range.end.saturating_sub(b.range.start);
        let t_layers = target.range.end.saturating_sub(target.range.start);
        let donor_layers_after = b_layers.saturating_sub(move_layers).max(1);
        let receiver_layers_after = t_layers.saturating_add(move_layers).max(1);
        let donor_eff_after = b.ms_per_layer * donor_layers_after as f64;
        let receiver_eff_after = target.ms_per_layer * receiver_layers_after as f64;
        let mut predicted_obj = 0f64;
        for (i, s) in scores.iter().enumerate() {
            let v = if i == bottleneck_idx {
                donor_eff_after
            } else if i == nidx_opt {
                receiver_eff_after
            } else {
                node_effective_stage_ms(s).unwrap_or(0.0)
            };
            if v.is_finite() && v > predicted_obj {
                predicted_obj = v;
            }
        }
        let improvement = if current_obj > 0.0 {
            (current_obj - predicted_obj) / current_obj
        } else {
            0.0
        };
        let min_imp = (cfg.min_improvement_pct as f64).clamp(0.0, 1.0);
        let would_move = improvement > min_imp;
        let reason = if would_move {
            format!(
                "adjacent move predicted effective-stage improvement {:.2}% (min {:.2}%, cur={:.3}ms pred={:.3}ms)",
                improvement * 100.0,
                min_imp * 100.0,
                current_obj,
                predicted_obj
            )
        } else {
            format!(
                "predicted effective-stage improvement {:.2}% below threshold {:.2}% (cur={:.3}ms pred={:.3}ms)",
                improvement * 100.0,
                min_imp * 100.0,
                current_obj,
                predicted_obj
            )
        };
        let obs = SchedulerObservation {
            would_move,
            blocked: !would_move,
            reason,
            bottleneck_node: Some(b.node_id.clone()),
            target_node: Some(target.node_id.clone()),
            phase: Some(phase),
            context_bucket: Some(b.bucket),
            bottleneck_ms_per_layer: Some(b.ms_per_layer),
            target_ms_per_layer: Some(target.ms_per_layer),
            bottleneck_effective_stage_ms: b_eff,
            target_effective_stage_ms: target_eff,
            predicted_improvement_pct: Some(improvement * 100.0),
            current_objective_effective_stage_ms: Some(current_obj),
            predicted_objective_effective_stage_ms: Some(predicted_obj),
            candidate_layers: Some(move_layers),
            candidate_from_range: Some(from_range),
            candidate_to_range: Some(to_range),
            applied: false,
            reverted: false,
            candidate_target_assignments: if would_move { Some(cand.clone()) } else { None },
        };
        let replace = match &best {
            None => true,
            Some(prev) => {
                if obs.would_move && !prev.would_move {
                    true
                } else if obs.would_move == prev.would_move {
                    obs.predicted_improvement_pct.unwrap_or(f64::NEG_INFINITY)
                        > prev.predicted_improvement_pct.unwrap_or(f64::NEG_INFINITY)
                } else {
                    false
                }
            }
        };
        if replace {
            best = Some(obs);
        }
    }

    Some(best.unwrap_or(SchedulerObservation {
        would_move: false,
        blocked: true,
        reason: "no adjacent candidate available".to_string(),
        bottleneck_node: Some(b.node_id.clone()),
        phase: Some(phase),
        context_bucket: Some(b.bucket),
        bottleneck_ms_per_layer: Some(b.ms_per_layer),
        bottleneck_effective_stage_ms: b_eff,
        current_objective_effective_stage_ms: Some(current_obj),
        ..Default::default()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::telemetry::{
        LatencySnapshot, LinkStats, MemoryPressureSample, MemoryPressureSource, NodeStats,
    };

    fn cfg() -> SchedulerConfig {
        SchedulerConfig::default()
    }

    fn sample_node(id: &str, tps: f64, ms_layer: f64, pressure: f64) -> SchedulerNodeSample {
        SchedulerNodeSample {
            node_id: id.to_string(),
            tokens_per_sec: Some(tps),
            avg_ms_per_layer: Some(ms_layer),
            memory: MemoryPressureSample {
                source: MemoryPressureSource::Fallback,
                total_bytes: Some(8 * 1024 * 1024 * 1024),
                available_bytes: Some(((1.0 - pressure) * 8.0 * 1024.0 * 1024.0 * 1024.0) as u64),
                rss_bytes: Some((pressure * 6.0 * 1024.0 * 1024.0 * 1024.0) as u64),
                available_ratio: Some(1.0 - pressure),
                pressure_ratio: Some(pressure),
                minor_faults: None,
                major_faults: None,
                io_stall_ratio: None,
                mapped_bytes: None,
            },
            ..SchedulerNodeSample::default()
        }
    }

    fn input(
        total_layers: u32,
        nodes: Vec<SchedulerNodeSample>,
        current: Vec<Assignment>,
    ) -> SchedulerInput {
        SchedulerInput {
            model_id: Some("m".to_string()),
            total_layers,
            current_assignments: current,
            nodes,
            ple_layers: Vec::new(),
            require_rank0_ple: false,
        }
    }

    #[test]
    fn cost_model_prefers_recompute_on_bad_wifi() {
        let mut from = sample_node("a", 10.0, 10.0, 0.2);
        let mut to = sample_node("b", 10.0, 10.0, 0.2);
        from.bandwidth_bps = Some(2_000_000.0); // 2 MB/s bad wifi
        from.jitter_secs = Some(0.080); // 80ms jitter
        from.loss_ppm = 50_000;
        to.bandwidth_bps = Some(2_000_000.0);
        to.jitter_secs = Some(0.080);
        to.loss_ppm = 50_000;
        let mv = RebalanceMove {
            model_id: Some("m".into()),
            layer_range: 0..4,
            from_node: "a".into(),
            to_node: "b".into(),
            boundary: RebalanceBoundary::BetweenRequests,
            strategy: RebalanceStrategy::KvTransfer,
            cost: MoveCostEstimate::default(),
        };
        let cost = estimate_move_cost(&mv, Some(&from), Some(&to), 8, &cfg());
        assert_eq!(cost.preferred, Some(RebalanceStrategy::Recompute));
        assert!(cost.kv_transfer_ms > 0.0);
        assert!(cost.recompute_ms > 0.0);
        assert!(cost.network_penalty >= 2.5);
    }

    #[test]
    fn cost_model_prefers_kv_transfer_on_fast_stable_link() {
        let mut from = sample_node("a", 10.0, 10.0, 0.2);
        let mut to = sample_node("b", 10.0, 10.0, 0.2);
        from.bandwidth_bps = Some(125_000_000.0);
        to.bandwidth_bps = Some(125_000_000.0);
        from.bytes_per_layer = Some(1 * 1024 * 1024);
        to.bytes_per_layer = Some(1 * 1024 * 1024);
        let mv = RebalanceMove {
            model_id: Some("m".into()),
            layer_range: 0..1,
            from_node: "a".into(),
            to_node: "b".into(),
            boundary: RebalanceBoundary::BetweenRequests,
            strategy: RebalanceStrategy::Recompute,
            cost: MoveCostEstimate::default(),
        };
        let mut cfg = cfg();
        cfg.recompute_prefer_ratio = Some(1.0);
        let cost = estimate_move_cost(&mv, Some(&from), Some(&to), 8, &cfg);
        assert_eq!(cost.preferred, Some(RebalanceStrategy::KvTransfer));
    }

    #[test]
    fn assignment_selection_reacts_to_memory_pressure() {
        let mut sched = Scheduler::new(cfg());
        let mut a = sample_node("a", 20.0, 5.0, 0.2);
        let mut b = sample_node("b", 20.0, 5.0, 0.95); // high pressure
        a.current_range = Some(0..4);
        b.current_range = Some(4..8);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let inp = input(8, vec![a, b], current);
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        assert!(
            decision
                .triggers
                .iter()
                .any(|t| matches!(t.kind, SchedulerTriggerKind::MemoryPressure))
        );
        assert!(
            decision
                .capacity_updates
                .iter()
                .any(|u| u.node_id == "b" && u.requires_reload_at_safe_boundary)
        );
        let a_len = decision
            .target_assignments
            .iter()
            .find(|x| x.node_id == "a")
            .unwrap()
            .len();
        let b_len = decision
            .target_assignments
            .iter()
            .find(|x| x.node_id == "b")
            .unwrap()
            .len();
        assert!(
            a_len > b_len,
            "pressured node should get fewer layers: a={a_len} b={b_len}"
        );
        assert!(decision.plan.request_boundary_only);
    }

    #[test]
    fn network_jitter_triggers_capacity_reduction_and_recompute_preference() {
        let mut sched = Scheduler::new(cfg());
        let mut a = sample_node("a", 10.0, 10.0, 0.2);
        let mut b = sample_node("b", 10.0, 10.0, 0.2);
        a.current_range = Some(0..4);
        b.current_range = Some(4..8);
        b.jitter_secs = Some(0.2);
        b.loss_ppm = 20_000;
        b.bandwidth_bps = Some(1_000_000.0);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let inp = input(8, vec![a, b.clone()], current);
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        assert!(decision.triggers.iter().any(|t| matches!(
            t.kind,
            SchedulerTriggerKind::NetworkJitter | SchedulerTriggerKind::NetworkLoss
        )));
        let b_cap = decision
            .capacity_updates
            .iter()
            .find(|u| u.node_id == "b")
            .unwrap();
        assert!(b_cap.inflight_capacity_scale < 1.0);

        let mv = RebalanceMove {
            model_id: Some("m".into()),
            layer_range: 4..5,
            from_node: "b".into(),
            to_node: "a".into(),
            boundary: RebalanceBoundary::BetweenRequests,
            strategy: RebalanceStrategy::KvTransfer,
            cost: MoveCostEstimate::default(),
        };
        let cost = estimate_move_cost(
            &mv,
            Some(&b),
            Some(&sample_node("a", 10.0, 10.0, 0.2)),
            8,
            &cfg(),
        );
        assert_eq!(cost.preferred, Some(RebalanceStrategy::Recompute));
    }

    #[test]
    fn request_boundary_rebalance_planning_is_safe() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Conservative;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        c.max_move_layers_per_step = 1;
        c.rebalance_cooldown_ms = 0;
        let mut sched = Scheduler::new(c);
        let a = stage_sample("a", 0..6, crate::net::telemetry::StagePhase::Decode, 20.0);
        let b = stage_sample("b", 6..8, crate::net::telemetry::StagePhase::Decode, 5.0);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..6,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 6..8,
            },
        ];
        let inp = input(8, vec![a, b], current);
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        assert!(!decision.plan.moves.is_empty());
        assert!(decision.plan.requires_safe_boundary);
        assert!(decision.plan.request_boundary_only);
        for mv in &decision.plan.moves {
            assert_eq!(mv.boundary, RebalanceBoundary::BetweenRequests);
            assert!(mv.cost.preferred.is_some());
        }
    }

    #[test]
    fn decode_step_barrier_move_is_planning_hook_only() {
        let from = sample_node("a", 10.0, 10.0, 0.2);
        let to = sample_node("b", 10.0, 10.0, 0.2);
        let mv = plan_decode_step_barrier_move(
            Some("m".into()),
            2..3,
            "a".into(),
            "b".into(),
            Some(&from),
            Some(&to),
            8,
            &cfg(),
        );
        assert_eq!(mv.boundary, RebalanceBoundary::DecodeStepBarrier);
        assert!(mv.cost.preferred.is_some());
        assert!(mv.cost.kv_bytes > 0);
    }

    #[test]
    fn scheduler_excludes_nodes_without_ple_table() {
        let mut sched = Scheduler::new(cfg());
        let mut a = sample_node("a", 10.0, 10.0, 0.2);
        let mut b = sample_node("b", 20.0, 5.0, 0.2);
        a.has_ple_table = true;
        b.has_ple_table = false;
        let inp = SchedulerInput {
            model_id: Some("m".to_string()),
            total_layers: 8,
            current_assignments: Vec::new(),
            nodes: vec![a, b],
            ple_layers: vec![0, 2, 4],
            require_rank0_ple: true,
        };
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        assert!(
            decision.target_assignments.iter().all(|x| x.node_id == "a"),
            "{:?}",
            decision.target_assignments
        );
    }

    #[test]
    fn from_node_stats_aggregates_links() {
        let stats = NodeStats {
            node_id: "n".into(),
            tokens_per_sec: Some(5.0),
            avg_ms_per_layer: Some(12.0),
            queue_depth: 2,
            inflight_requests: 1,
            memory: MemoryPressureSample::default(),
            links: vec![
                LinkStats {
                    peer_id: "p1".into(),
                    rtt: LatencySnapshot {
                        count: 1,
                        last: 0.01,
                        ewma: Some(0.01),
                        mean: Some(0.01),
                        stddev: Some(0.001),
                        p95: Some(0.02),
                        min: Some(0.01),
                        max: Some(0.02),
                    },
                    bandwidth_bps: Some(100_000_000.0),
                    loss_ppm: 10,
                    inflight_frames: 0,
                    queue_depth: 0,
                    bytes_sent: 0,
                    bytes_received: 0,
                    last_error: None,
                },
                LinkStats {
                    peer_id: "p2".into(),
                    rtt: LatencySnapshot {
                        count: 1,
                        last: 0.03,
                        ewma: Some(0.03),
                        mean: Some(0.03),
                        stddev: Some(0.050),
                        p95: Some(0.09),
                        min: Some(0.03),
                        max: Some(0.09),
                    },
                    bandwidth_bps: Some(10_000_000.0),
                    loss_ppm: 5000,
                    inflight_frames: 0,
                    queue_depth: 0,
                    bytes_sent: 0,
                    bytes_received: 0,
                    last_error: Some("timeout".into()),
                },
            ],
        };
        let sample = SchedulerNodeSample::from_node_stats(&stats, Some(0..4));
        assert_eq!(sample.node_id, "n");
        assert_eq!(sample.current_range, Some(0..4));
        assert!(sample.rtt_secs.unwrap() > 0.0);
        assert!(sample.jitter_secs.unwrap() >= 0.05);
        assert_eq!(sample.bandwidth_bps, Some(10_000_000.0));
        assert_eq!(sample.loss_ppm, 5000);
        assert_eq!(sample.timeout_count, 1);
    }

    #[test]
    fn io_pressure_triggers_repartition_and_downweights() {
        let mut sched = Scheduler::new(cfg());
        let mut a = sample_node("a", 10.0, 10.0, 0.2);
        let mut b = sample_node("b", 10.0, 10.0, 0.2);
        a.current_range = Some(0..4);
        b.current_range = Some(4..8);
        b.io_stall_ratio = Some(0.9);
        b.mmap_faults = Some(10_000);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let inp = input(8, vec![a, b], current);
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        assert!(
            decision
                .triggers
                .iter()
                .any(|t| matches!(t.kind, SchedulerTriggerKind::IoPressure))
        );
        let a_len = decision
            .target_assignments
            .iter()
            .find(|x| x.node_id == "a")
            .unwrap()
            .len();
        let b_len = decision
            .target_assignments
            .iter()
            .find(|x| x.node_id == "b")
            .unwrap()
            .len();
        assert!(
            a_len > b_len,
            "io-pressured node should get fewer layers: a={a_len} b={b_len}"
        );
    }

    #[test]
    fn storage_backed_small_ram_node_remains_eligible() {
        let mut sched = Scheduler::new(cfg());
        let mut a = sample_node("a", 10.0, 10.0, 0.2);
        let mut b = sample_node("b", 10.0, 10.0, 0.95);
        a.current_range = Some(0..6);
        b.current_range = Some(6..8);
        b.storage_backed = true;
        b.storage_tier = crate::net::config::StorageTier::Ssd;
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..6,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 6..8,
            },
        ];
        let inp = input(8, vec![a, b], current);
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        let b_asg = decision
            .target_assignments
            .iter()
            .find(|x| x.node_id == "b")
            .unwrap();
        assert!(
            b_asg.len() >= 1,
            "storage-backed node should not be marked dead"
        );
        let b_cap = decision
            .capacity_updates
            .iter()
            .find(|u| u.node_id == "b")
            .unwrap();
        assert_eq!(b_cap.max_layers, None);
    }

    fn stage_sample(
        id: &str,
        range: std::ops::Range<u32>,
        phase: crate::net::telemetry::StagePhase,
        ms_per_layer: f64,
    ) -> SchedulerNodeSample {
        SchedulerNodeSample {
            node_id: id.to_string(),
            current_range: Some(range),
            phase: Some(phase),
            context_bucket: Some(crate::net::telemetry::ContextBucketId::C0_4k),
            stage_ms_per_layer: Some(ms_per_layer),
            effective_stage_ms: Some(ms_per_layer * 4.0),
            avg_ms_per_layer: Some(ms_per_layer),
            tokens_per_sec: Some(1000.0 / ms_per_layer.max(0.001)),
            ..SchedulerNodeSample::default()
        }
    }

    #[test]
    fn observe_mode_returns_observation_without_moves() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Observe;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.05;
        c.max_move_layers_per_step = 1;
        let mut sched = Scheduler::new(c);
        let a = stage_sample("a", 0..4, crate::net::telemetry::StagePhase::Decode, 20.0);
        let b = stage_sample("b", 4..8, crate::net::telemetry::StagePhase::Decode, 5.0);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let inp = input(8, vec![a, b], current.clone());
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        assert!(
            !decision.has_changes(),
            "observe mode must not apply plan moves"
        );
        assert!(decision.plan.moves.is_empty());
        let obs = decision.observation.as_ref().expect("observation");
        assert!(obs.would_move, "expected would_move observation: {:?}", obs);
        assert_eq!(obs.bottleneck_node.as_deref(), Some("a"));
        assert_eq!(obs.phase, Some(crate::net::telemetry::StagePhase::Decode));
        assert!(obs.predicted_improvement_pct.unwrap_or(0.0) > 0.0);
    }

    #[test]
    fn cross_bucket_mismatch_fails_closed_no_move() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Observe;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        c.max_move_layers_per_step = 1;
        c.rebalance_cooldown_ms = 0;
        let mut sched = Scheduler::new(c);
        let a = stage_sample("a", 0..4, crate::net::telemetry::StagePhase::Decode, 20.0);
        let mut b = stage_sample("b", 4..8, crate::net::telemetry::StagePhase::Decode, 5.0);
        b.context_bucket = Some(crate::net::telemetry::ContextBucketId::C4k_16k);
        b.kv_length = Some(8192);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let inp = input(8, vec![a, b], current);
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        assert!(!decision.has_changes(), "cross-bucket mismatch must not move");
        let obs = decision.observation.as_ref().expect("observation");
        assert!(!obs.would_move, "obs={:?}", obs);
        assert!(obs.blocked, "obs={:?}", obs);
        assert!(
            obs.reason.contains("mixed context buckets"),
            "obs={:?}",
            obs
        );
        assert!(obs.reason.contains("fail closed"), "obs={:?}", obs);
        assert!(obs.reason.contains("a=0-4k"), "obs={:?}", obs);
        assert!(obs.reason.contains("b=4k-16k"), "obs={:?}", obs);
    }

    #[test]
    fn observe_mode_bottleneck_uses_effective_stage_time_not_ms_per_layer() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Observe;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        c.max_move_layers_per_step = 1;
        let mut sched = Scheduler::new(c);
        // A: 2 layers @ 10ms/layer => effective 20ms
        // B: 10 layers @ 3ms/layer => effective 30ms (bottleneck)
        let a = stage_sample("a", 0..2, crate::net::telemetry::StagePhase::Decode, 10.0);
        let b = stage_sample("b", 2..12, crate::net::telemetry::StagePhase::Decode, 3.0);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..2,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 2..12,
            },
        ];
        let inp = input(12, vec![a, b], current);
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        let obs = decision.observation.as_ref().expect("observation");
        assert_eq!(obs.bottleneck_node.as_deref(), Some("b"), "obs={:?}", obs);
        assert_eq!(
            obs.current_objective_effective_stage_ms,
            Some(30.0),
            "obs={:?}",
            obs
        );
        // Moving 1 layer from A to B would make B worse (33ms) and does not
        // improve current max effective stage time (30ms). Must not be chosen.
        assert!(
            !obs.would_move,
            "moving from A to B must not improve bottleneck: {:?}",
            obs
        );
        assert!(obs.blocked, "obs={:?}", obs);
    }

    #[test]
    fn observe_mode_bottleneck_selection_picks_slowest_stage() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Observe;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        let mut sched = Scheduler::new(c);
        let a = stage_sample("a", 0..4, crate::net::telemetry::StagePhase::Decode, 10.0);
        let b = stage_sample("b", 4..8, crate::net::telemetry::StagePhase::Decode, 30.0);
        let cnode = stage_sample("c", 8..12, crate::net::telemetry::StagePhase::Decode, 8.0);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
            Assignment {
                node_id: "c".into(),
                rank: 2,
                layers: 8..12,
            },
        ];
        let inp = input(12, vec![a, b, cnode], current);
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        let obs = decision.observation.as_ref().expect("observation");
        assert_eq!(obs.bottleneck_node.as_deref(), Some("b"));
        assert!(obs.would_move, "expected would_move: {:?}", obs);
        // Adjacent-only: from b can move to a or c only.
        let target = obs.target_node.as_deref().unwrap_or("");
        assert!(
            target == "a" || target == "c",
            "adjacent target only, got {target}"
        );
    }

    #[test]
    fn observe_mode_rejects_ple_unsafe_candidate() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Observe;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        let mut sched = Scheduler::new(c);
        let mut a = stage_sample("a", 0..4, crate::net::telemetry::StagePhase::Decode, 30.0);
        a.has_ple_table = true;
        let mut b = stage_sample("b", 4..8, crate::net::telemetry::StagePhase::Decode, 5.0);
        b.has_ple_table = false;
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        // Layer 3 is PLE-dependent and currently owned by a (PLE-capable). Moving boundary right
        // would transfer layer 3 to b (not PLE-capable), so candidate must be rejected.
        let inp = SchedulerInput {
            model_id: Some("m".to_string()),
            total_layers: 8,
            current_assignments: current,
            nodes: vec![a, b],
            ple_layers: vec![3],
            require_rank0_ple: true,
        };
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        assert!(decision.plan.moves.is_empty());
        let obs = decision.observation.as_ref().expect("observation");
        assert!(
            !obs.would_move,
            "PLE-unsafe move must not be would_move: {:?}",
            obs
        );
        assert!(obs.blocked);
        assert!(
            obs.reason.to_lowercase().contains("ple")
                || obs.reason.to_lowercase().contains("rejected"),
            "{:?}",
            obs
        );
    }

    #[test]
    fn decode_only_ignores_prefill_actuation() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Observe;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        let mut sched = Scheduler::new(c);
        // Prefill shows huge imbalance, but phase is Prefill so DecodeOnly must ignore it.
        let a = stage_sample("a", 0..4, crate::net::telemetry::StagePhase::Prefill, 100.0);
        let b = stage_sample("b", 4..8, crate::net::telemetry::StagePhase::Prefill, 1.0);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let inp = input(8, vec![a, b], current);
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        assert!(decision.plan.moves.is_empty());
        let obs = decision.observation.as_ref().expect("observation");
        assert!(
            !obs.would_move,
            "decode-only must ignore prefill: {:?}",
            obs
        );
        assert!(obs.blocked);
    }

    #[test]
    fn unphased_metrics_do_not_drive_stage_timing_actuation() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Conservative;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        c.rebalance_cooldown_ms = 0;
        let mut sched = Scheduler::new(c);
        let mut a = sample_node("a", 1.0, 100.0, 0.1);
        let mut b = sample_node("b", 100.0, 1.0, 0.1);
        a.current_range = Some(0..4);
        b.current_range = Some(4..8);
        // Explicitly unphased legacy metrics must not actuate balancing.
        a.phase = None;
        b.phase = None;
        a.stage_ms_per_layer = None;
        b.stage_ms_per_layer = None;
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let inp = input(8, vec![a, b], current);
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        let obs = decision.observation.as_ref().expect("observation");
        assert!(
            !obs.would_move && obs.blocked && !obs.applied && !obs.reverted,
            "unphased metrics must not drive stage-timing actuation: {:?}",
            obs
        );
        assert!(
            obs.reason.contains("fail closed") || obs.reason.contains("missing"),
            "{:?}",
            obs
        );
    }

    #[test]
    fn conservative_applies_adjacent_stage_timing_move() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Conservative;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        c.max_move_layers_per_step = 1;
        c.rebalance_cooldown_ms = 0;
        let mut sched = Scheduler::new(c);
        let a = stage_sample("a", 0..4, crate::net::telemetry::StagePhase::Decode, 20.0);
        let b = stage_sample("b", 4..8, crate::net::telemetry::StagePhase::Decode, 5.0);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let inp = input(8, vec![a, b], current.clone());
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        assert!(
            decision.has_changes(),
            "conservative should apply stage-timing move: {:?}",
            decision.observation
        );
        assert_eq!(decision.plan.moves.len(), 1);
        let mv = &decision.plan.moves[0];
        assert_eq!(mv.from_node, "a");
        assert_eq!(mv.to_node, "b");
        assert_eq!(mv.boundary, RebalanceBoundary::BetweenRequests);
        assert_eq!(mv.layer_range.end - mv.layer_range.start, 1);
        let obs = decision.observation.as_ref().expect("observation");
        assert!(obs.applied, "{:?}", obs);
        // Contiguity/coverage preserved.
        validate_contiguous_assignments(&decision.target_assignments, 8).expect("valid target");
        let a_len = decision
            .target_assignments
            .iter()
            .find(|x| x.node_id == "a")
            .unwrap()
            .len();
        let b_len = decision
            .target_assignments
            .iter()
            .find(|x| x.node_id == "b")
            .unwrap()
            .len();
        assert_eq!(a_len, 3);
        assert_eq!(b_len, 5);
    }

    #[test]
    fn conservative_cooldown_blocks_stage_timing_move() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Conservative;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        c.rebalance_cooldown_ms = 60_000;
        let mut sched = Scheduler::new(c);
        let now = Instant::now();
        let a = stage_sample("a", 0..4, crate::net::telemetry::StagePhase::Decode, 20.0);
        let b = stage_sample("b", 4..8, crate::net::telemetry::StagePhase::Decode, 5.0);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let inp = input(8, vec![a, b], current.clone());
        // First evaluation applies.
        let d1 = sched.evaluate(&inp, now).expect("evaluate");
        assert!(d1.has_changes(), "first move should apply");
        sched.commit_decision(&d1, now);
        // Second evaluation within cooldown should be blocked.
        let a2 = stage_sample("a", 0..3, crate::net::telemetry::StagePhase::Decode, 30.0);
        let b2 = stage_sample("b", 3..8, crate::net::telemetry::StagePhase::Decode, 1.0);
        let current2 = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..3,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 3..8,
            },
        ];
        let inp2 = input(8, vec![a2, b2], current2);
        let d2 = sched
            .evaluate(&inp2, now + std::time::Duration::from_millis(1_000))
            .expect("evaluate");
        assert!(
            !d2.has_changes(),
            "cooldown should block move: {:?}",
            d2.observation
        );
        if let Some(obs) = d2.observation.as_ref() {
            assert!(obs.blocked || !obs.applied, "{:?}", obs);
        }
    }

    #[test]
    fn conservative_hysteresis_blocks_flip_flop() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Conservative;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        c.hysteresis_pct = 0.20;
        c.rebalance_cooldown_ms = 0;
        c.revert_on_regression = false;
        let mut sched = Scheduler::new(c);
        let now = Instant::now();
        // Step 1: a slow, b fast -> move 1 layer from a to b.
        let a = stage_sample("a", 0..4, crate::net::telemetry::StagePhase::Decode, 20.0);
        let b = stage_sample("b", 4..8, crate::net::telemetry::StagePhase::Decode, 5.0);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let inp = input(8, vec![a, b], current);
        let d1 = sched.evaluate(&inp, now).expect("evaluate");
        assert!(d1.has_changes(), "initial move should apply");
        sched.commit_decision(&d1, now);

        // Step 2: after move, imbalance flips slightly but not enough to overcome hysteresis.
        let a2 = stage_sample("a", 0..3, crate::net::telemetry::StagePhase::Decode, 10.0);
        let b2 = stage_sample("b", 3..8, crate::net::telemetry::StagePhase::Decode, 12.0);
        let current2 = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..3,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 3..8,
            },
        ];
        let inp2 = input(8, vec![a2, b2], current2);
        let d2 = sched
            .evaluate(&inp2, now + std::time::Duration::from_millis(10))
            .expect("evaluate");
        // Either no move, or blocked by hysteresis.
        if let Some(obs) = d2.observation.as_ref() {
            if obs.would_move {
                panic!("hysteresis should block reverse flip-flop: {:?}", obs);
            }
            if obs.blocked && obs.reason.to_lowercase().contains("hysteresis") {
                // expected
            }
        }
        assert!(
            !d2.has_changes() || d2.observation.as_ref().map(|o| o.reverted).unwrap_or(false),
            "should not flip-flop without sufficient improvement: {:?}",
            d2.observation
        );
    }

    #[test]
    fn conservative_revert_on_regression() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Conservative;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        c.hysteresis_pct = 0.0;
        c.rebalance_cooldown_ms = 0;
        c.regression_window = 2;
        c.revert_on_regression = true;
        let mut sched = Scheduler::new(c);
        let now = Instant::now();

        // Apply initial stage-timing move.
        let a = stage_sample("a", 0..4, crate::net::telemetry::StagePhase::Decode, 20.0);
        let b = stage_sample("b", 4..8, crate::net::telemetry::StagePhase::Decode, 5.0);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let inp = input(8, vec![a.clone(), b.clone()], current);
        let d1 = sched.evaluate(&inp, now).expect("evaluate");
        assert!(d1.has_changes(), "initial move should apply");
        assert!(d1.observation.as_ref().map(|o| o.applied).unwrap_or(false));
        sched.commit_decision(&d1, now);

        // Post-move evaluations: objective worsens/no improvement vs baseline, and no
        // adjacent stage-timing move improves the effective-stage max (so regression revert is the path).
        let post_current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..3,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 3..8,
            },
        ];
        let a_post = stage_sample("a", 0..3, crate::net::telemetry::StagePhase::Decode, 30.0);
        let b_post = stage_sample("b", 3..8, crate::net::telemetry::StagePhase::Decode, 20.0);
        let inp_post = input(
            8,
            vec![a_post.clone(), b_post.clone()],
            post_current.clone(),
        );
        let d2 = sched
            .evaluate(&inp_post, now + std::time::Duration::from_millis(1))
            .expect("evaluate");
        sched.commit_decision(&d2, now + std::time::Duration::from_millis(1));
        let d3 = sched
            .evaluate(&inp_post, now + std::time::Duration::from_millis(2))
            .expect("evaluate");
        sched.commit_decision(&d3, now + std::time::Duration::from_millis(2));

        let obs = d3.observation.as_ref().expect("observation");
        assert!(
            obs.reverted || d3.has_changes(),
            "regression should trigger revert: {:?}",
            obs
        );
        if obs.reverted {
            assert!(obs.applied, "revert should be applied: {:?}", obs);
            assert_eq!(obs.bottleneck_node.as_deref(), Some("b"));
            assert_eq!(obs.target_node.as_deref(), Some("a"));
            validate_contiguous_assignments(&d3.target_assignments, 8)
                .expect("valid revert target");
        }
    }

    #[test]
    fn conservative_regression_tracking_not_mutated_without_commit() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Conservative;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        c.hysteresis_pct = 0.0;
        c.rebalance_cooldown_ms = 0;
        c.regression_window = 2;
        c.revert_on_regression = true;
        let mut sched = Scheduler::new(c);
        let now = Instant::now();

        // Apply initial stage-timing move and commit.
        let a = stage_sample("a", 0..4, crate::net::telemetry::StagePhase::Decode, 20.0);
        let b = stage_sample("b", 4..8, crate::net::telemetry::StagePhase::Decode, 5.0);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let inp = input(8, vec![a.clone(), b.clone()], current);
        let d1 = sched.evaluate(&inp, now).expect("evaluate");
        assert!(d1.has_changes(), "initial move should apply");
        assert!(d1.observation.as_ref().map(|o| o.applied).unwrap_or(false));
        sched.commit_decision(&d1, now);

        let post_current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..3,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 3..8,
            },
        ];
        let a_post = stage_sample("a", 0..3, crate::net::telemetry::StagePhase::Decode, 30.0);
        let b_post = stage_sample("b", 3..8, crate::net::telemetry::StagePhase::Decode, 20.0);
        let inp_post = input(8, vec![a_post, b_post], post_current);

        // Evaluate bad post-move samples but do NOT commit (simulates apply failure/no-commit).
        let _d2 = sched
            .evaluate(&inp_post, now + std::time::Duration::from_millis(1))
            .expect("evaluate");
        let _d3 = sched
            .evaluate(&inp_post, now + std::time::Duration::from_millis(2))
            .expect("evaluate");

        let last = sched
            .last_applied_move
            .as_ref()
            .expect("committed move should still be tracked");
        assert_eq!(
            last.post_objective_samples.len(),
            0,
            "uncommitted evaluations must not mutate regression samples"
        );
        assert_eq!(
            last.revert_attempts, 0,
            "uncommitted evaluations must not consume revert attempts"
        );

        // After no-commit evaluations, regression detection must still work when committed.
        let d4 = sched
            .evaluate(&inp_post, now + std::time::Duration::from_millis(3))
            .expect("evaluate");
        sched.commit_decision(&d4, now + std::time::Duration::from_millis(3));
        let d5 = sched
            .evaluate(&inp_post, now + std::time::Duration::from_millis(4))
            .expect("evaluate");
        let obs = d5.observation.as_ref().expect("observation");
        assert!(
            obs.reverted && d5.has_changes(),
            "regression revert should still be detectable after no-commit evals: {:?}",
            obs
        );
    }

    #[test]
    fn conservative_regression_improvement_prevents_spurious_revert() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Conservative;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        c.hysteresis_pct = 0.0;
        c.rebalance_cooldown_ms = 0;
        c.regression_window = 3;
        c.revert_on_regression = true;
        let mut sched = Scheduler::new(c);
        let now = Instant::now();

        // Apply initial stage-timing move.
        let a = stage_sample("a", 0..4, crate::net::telemetry::StagePhase::Decode, 20.0);
        let b = stage_sample("b", 4..8, crate::net::telemetry::StagePhase::Decode, 5.0);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let inp = input(8, vec![a, b], current);
        let d1 = sched.evaluate(&inp, now).expect("evaluate");
        assert!(d1.has_changes(), "initial move should apply");
        assert!(d1.observation.as_ref().map(|o| o.applied).unwrap_or(false));
        sched.commit_decision(&d1, now);

        let post_current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..3,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 3..8,
            },
        ];

        // One bad sample (no improvement vs baseline 20.0) enters the rolling window.
        let bad_a = stage_sample("a", 0..3, crate::net::telemetry::StagePhase::Decode, 25.0);
        let bad_b = stage_sample("b", 3..8, crate::net::telemetry::StagePhase::Decode, 25.0);
        let bad_inp = input(8, vec![bad_a, bad_b], post_current.clone());
        let d2 = sched
            .evaluate(&bad_inp, now + std::time::Duration::from_millis(1))
            .expect("evaluate");
        assert!(
            !d2.observation.as_ref().map(|o| o.reverted).unwrap_or(false),
            "should not revert before window fills: {:?}",
            d2.observation
        );

        // Improvement samples arrive; they should age out old bad samples in the
        // bounded rolling window, preventing a spurious revert.
        let good_a = stage_sample("a", 0..3, crate::net::telemetry::StagePhase::Decode, 10.0);
        let good_b = stage_sample("b", 3..8, crate::net::telemetry::StagePhase::Decode, 10.0);
        let good_inp = input(8, vec![good_a, good_b], post_current.clone());
        let mut saw_revert = false;
        for i in 0..8u64 {
            let d = sched
                .evaluate(&good_inp, now + std::time::Duration::from_millis(10 + i))
                .expect("evaluate");
            if d.observation.as_ref().map(|o| o.reverted).unwrap_or(false) {
                saw_revert = true;
                break;
            }
        }
        assert!(
            !saw_revert,
            "improvement after initial bad samples must not cause spurious revert"
        );
        // Applied move should still be tracked (no revert cleared it).
        assert!(
            sched.last_applied_move.is_some(),
            "move should remain tracked after sustained improvement"
        );
    }

    #[test]
    fn conservative_regression_incomplete_metrics_fail_closed() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Conservative;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        c.hysteresis_pct = 0.0;
        c.rebalance_cooldown_ms = 0;
        c.regression_window = 2;
        c.revert_on_regression = true;
        let mut sched = Scheduler::new(c);
        let now = Instant::now();

        // Apply initial stage-timing move (baseline objective 20.0).
        let a = stage_sample("a", 0..4, crate::net::telemetry::StagePhase::Decode, 20.0);
        let b = stage_sample("b", 4..8, crate::net::telemetry::StagePhase::Decode, 5.0);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let inp = input(8, vec![a, b], current);
        let d1 = sched.evaluate(&inp, now).expect("evaluate");
        assert!(d1.has_changes(), "initial move should apply");
        assert!(d1.observation.as_ref().map(|o| o.applied).unwrap_or(false));
        sched.commit_decision(&d1, now);

        let post_current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..3,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 3..8,
            },
        ];

        // Incomplete metrics: node b missing stage metrics. Complete phase objective
        // is fail-closed/inconclusive; regression tracking must not treat partial data
        // as improvement.
        let mut incomplete_b =
            stage_sample("b", 3..8, crate::net::telemetry::StagePhase::Decode, 25.0);
        incomplete_b.stage_ms_per_layer = None;
        incomplete_b.effective_stage_ms = None;
        let incomplete_a = stage_sample("a", 0..3, crate::net::telemetry::StagePhase::Decode, 10.0);
        let incomplete_inp = input(8, vec![incomplete_a, incomplete_b], post_current.clone());
        for i in 0..3u64 {
            let d = sched
                .evaluate(
                    &incomplete_inp,
                    now + std::time::Duration::from_millis(1 + i),
                )
                .expect("evaluate");
            assert!(
                !d.observation.as_ref().map(|o| o.reverted).unwrap_or(false),
                "incomplete metrics must be inconclusive, not revert: {:?}",
                d.observation
            );
            sched.commit_decision(&d, now + std::time::Duration::from_millis(1 + i));
        }
        assert!(
            sched.last_applied_move.is_some(),
            "incomplete metrics must not clear regression tracking"
        );

        // Complete metrics show real regression; revert must still trigger.
        // Values chosen so no adjacent stage-timing move improves max effective stage (100ms).
        let bad_a = stage_sample("a", 0..3, crate::net::telemetry::StagePhase::Decode, 30.0);
        let bad_b = stage_sample("b", 3..8, crate::net::telemetry::StagePhase::Decode, 20.0);
        let bad_inp = input(8, vec![bad_a, bad_b], post_current);
        let d_bad1 = sched
            .evaluate(&bad_inp, now + std::time::Duration::from_millis(10))
            .expect("evaluate");
        sched.commit_decision(&d_bad1, now + std::time::Duration::from_millis(10));
        let d_bad2 = sched
            .evaluate(&bad_inp, now + std::time::Duration::from_millis(11))
            .expect("evaluate");
        sched.commit_decision(&d_bad2, now + std::time::Duration::from_millis(11));
        let obs = d_bad2.observation.as_ref().expect("observation");
        assert!(
            obs.reverted && obs.applied,
            "complete regression metrics should trigger revert after inconclusive samples: {:?}",
            obs
        );
    }

    #[test]
    fn regression_gate_allows_missing_observation_bucket_when_metrics_complete() {
        use crate::net::telemetry::{ContextBucketId, StagePhase};

        let last_phase = StagePhase::Decode;
        let last_bucket = ContextBucketId::C0_4k;
        // B2 isolation: missing observation context_bucket must not disengage
        // regression tracking when phase/bucket match otherwise holds.
        assert!(regression_observation_matches(
            last_phase,
            last_bucket,
            Some(last_phase),
            None
        ));

        // B1 is not the blocker here: complete phase objective is available.
        let a = stage_sample("a", 0..4, StagePhase::Decode, 20.0);
        let b = stage_sample("b", 4..8, StagePhase::Decode, 10.0);
        let inp = input(
            8,
            vec![a, b],
            vec![
                Assignment {
                    node_id: "a".into(),
                    rank: 0,
                    layers: 0..4,
                },
                Assignment {
                    node_id: "b".into(),
                    rank: 1,
                    layers: 4..8,
                },
            ],
        );
        // Effective-stage objective: max(ms_per_layer * owned_layers) = max(80, 40).
        assert_eq!(complete_phase_objective(&inp, last_phase), Some(80.0));
    }

    #[test]
    fn missing_bucket_identity_fails_closed_for_observation_and_regression() {
        use crate::net::telemetry::StagePhase;

        let phase = StagePhase::Decode;
        let base_a = stage_sample("a", 0..4, phase, 20.0);
        let base_b = stage_sample("b", 4..8, phase, 10.0);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];

        for kv in [None, Some(0u32)] {
            let mut a = base_a.clone();
            let mut b = base_b.clone();
            a.context_bucket = None;
            a.kv_length = kv;
            b.context_bucket = None;
            b.kv_length = kv;
            let inp = input(8, vec![a, b], current.clone());

            assert_eq!(
                complete_phase_objective(&inp, phase),
                None,
                "regression objective must be inconclusive when bucket identity missing, kv={kv:?}"
            );

            let mut c = cfg();
            c.balancing_mode = crate::net::config::BalancingMode::Observe;
            c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
            let mut sched = Scheduler::new(c);
            let d = sched.evaluate(&inp, Instant::now()).expect("evaluate");
            let obs = d.observation.as_ref().expect("observation");
            assert!(
                obs.blocked && !obs.would_move,
                "observation must fail closed when bucket identity missing, kv={kv:?}: {obs:?}"
            );
        }
    }

    #[test]
    fn conservative_regression_runs_when_observation_missing_context_bucket() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Conservative;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        c.hysteresis_pct = 0.0;
        c.rebalance_cooldown_ms = 0;
        c.regression_window = 2;
        c.revert_on_regression = true;
        let mut sched = Scheduler::new(c);
        let now = Instant::now();

        // Apply initial stage-timing move.
        let a = stage_sample("a", 0..4, crate::net::telemetry::StagePhase::Decode, 20.0);
        let b = stage_sample("b", 4..8, crate::net::telemetry::StagePhase::Decode, 5.0);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let inp = input(8, vec![a, b], current);
        let d1 = sched.evaluate(&inp, now).expect("evaluate");
        assert!(d1.has_changes(), "initial move should apply");
        sched.commit_decision(&d1, now);

        let post_current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..3,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 3..8,
            },
        ];

        // Coupled B1+B2 guard: observation is blocked/missing context_bucket because
        // node b lacks stage metrics, but the tracked move phase/bucket still matches.
        // B2 gate must not disengage on missing observation context_bucket; evaluation
        // is inconclusive due to incomplete metrics (B1).
        let mut missing_bucket_b =
            stage_sample("b", 3..8, crate::net::telemetry::StagePhase::Decode, 25.0);
        missing_bucket_b.stage_ms_per_layer = None;
        missing_bucket_b.effective_stage_ms = None;
        missing_bucket_b.context_bucket = None;
        missing_bucket_b.kv_length = None;
        let missing_bucket_a =
            stage_sample("a", 0..3, crate::net::telemetry::StagePhase::Decode, 25.0);
        let blocked_inp = input(
            8,
            vec![missing_bucket_a, missing_bucket_b],
            post_current.clone(),
        );
        let d_blocked = sched
            .evaluate(&blocked_inp, now + std::time::Duration::from_millis(1))
            .expect("evaluate");
        let blocked_obs = d_blocked.observation.as_ref().expect("observation");
        assert!(blocked_obs.blocked, "expected blocked observation: {:?}", blocked_obs);
        assert!(
            blocked_obs.context_bucket.is_none(),
            "test setup should produce missing observation context_bucket: {:?}",
            blocked_obs
        );
        sched.commit_decision(&d_blocked, now + std::time::Duration::from_millis(1));
        assert!(
            sched.last_applied_move.is_some(),
            "blocked/missing context_bucket observation must not clear tracking"
        );

        // Complete metrics arrive; regression should still run and revert.
        // Values chosen so no adjacent stage-timing move improves max effective stage (100ms).
        let bad_a = stage_sample("a", 0..3, crate::net::telemetry::StagePhase::Decode, 30.0);
        let bad_b = stage_sample("b", 3..8, crate::net::telemetry::StagePhase::Decode, 20.0);
        let bad_inp = input(8, vec![bad_a, bad_b], post_current);
        let d2 = sched
            .evaluate(&bad_inp, now + std::time::Duration::from_millis(2))
            .expect("evaluate");
        sched.commit_decision(&d2, now + std::time::Duration::from_millis(2));
        let d3 = sched
            .evaluate(&bad_inp, now + std::time::Duration::from_millis(3))
            .expect("evaluate");
        sched.commit_decision(&d3, now + std::time::Duration::from_millis(3));
        let obs = d3.observation.as_ref().expect("observation");
        assert!(
            obs.reverted && obs.applied,
            "regression should still revert after blocked/missing context_bucket observation: {:?}",
            obs
        );
    }

    #[test]
    fn evaluate_has_changes_not_committed_does_not_bias_next_evaluate() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Conservative;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        c.max_move_layers_per_step = 1;
        c.rebalance_cooldown_ms = 60_000;
        c.revert_on_regression = true;
        let mut sched = Scheduler::new(c);
        let now = Instant::now();

        let a = stage_sample("a", 0..4, crate::net::telemetry::StagePhase::Decode, 20.0);
        let b = stage_sample("b", 4..8, crate::net::telemetry::StagePhase::Decode, 5.0);
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let inp = input(8, vec![a, b], current.clone());

        let d1 = sched.evaluate(&inp, now).expect("evaluate");
        assert!(d1.has_changes(), "expected actionable stage-timing move: {:?}", d1.observation);
        let obs1 = d1.observation.as_ref().expect("observation");
        assert!(obs1.applied && !obs1.reverted, "expected applied stage-timing move: {:?}", obs1);

        // Simulate runner apply failure: do NOT commit decision.
        let d2 = sched
            .evaluate(&inp, now + std::time::Duration::from_millis(1))
            .expect("evaluate");
        assert!(
            d2.has_changes(),
            "failed apply must not leave phantom cooldown/applied state: {:?}",
            d2.observation
        );
        let obs2 = d2.observation.as_ref().expect("observation");
        assert!(
            obs2.applied && !obs2.reverted,
            "next evaluate should still plan the same move: {:?}",
            obs2
        );
        assert_eq!(obs2.bottleneck_node.as_deref(), Some("a"));
        assert_eq!(obs2.target_node.as_deref(), Some("b"));

        // Once applied successfully, commit should take effect and cooldown should block.
        sched.commit_decision(&d2, now + std::time::Duration::from_millis(1));
        let post_current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..3,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 3..8,
            },
        ];
        let a2 = stage_sample("a", 0..3, crate::net::telemetry::StagePhase::Decode, 30.0);
        let b2 = stage_sample("b", 3..8, crate::net::telemetry::StagePhase::Decode, 1.0);
        let inp2 = input(8, vec![a2, b2], post_current);
        let d3 = sched
            .evaluate(&inp2, now + std::time::Duration::from_millis(2))
            .expect("evaluate");
        assert!(
            !d3.has_changes(),
            "committed move should enforce cooldown: {:?}",
            d3.observation
        );
    }

    #[test]
    fn conservative_does_not_apply_legacy_multi_move_weight_diff() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Conservative;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        c.rebalance_cooldown_ms = 0;
        let mut sched = Scheduler::new(c);

        // Weight signals strongly favor rebalancing, but stage-timing metrics are
        // unphased/unavailable so conservative mode must not actuate legacy weight diff.
        let mut a = sample_node("a", 1.0, 100.0, 0.1);
        let mut b = sample_node("b", 100.0, 1.0, 0.1);
        a.current_range = Some(0..6);
        b.current_range = Some(6..8);
        a.phase = None;
        b.phase = None;
        a.stage_ms_per_layer = None;
        b.stage_ms_per_layer = None;
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..6,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 6..8,
            },
        ];
        let inp = input(8, vec![a, b], current.clone());
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        assert!(
            !decision.has_changes(),
            "conservative must not apply legacy weight multi-move diff: plan={:?} obs={:?}",
            decision.plan, decision.observation
        );
        assert!(decision.plan.moves.is_empty(), "plan={:?}", decision.plan);
        assert_eq!(
            decision.target_assignments, current,
            "target assignments should remain unchanged when legacy diff is suppressed"
        );
        let obs = decision.observation.as_ref().expect("observation");
        assert!(!obs.applied, "obs={:?}", obs);
        assert!(!obs.reverted, "obs={:?}", obs);
    }

    #[test]
    fn conservative_hard_memory_pressure_missing_stage_telemetry_fallback_single_step() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Conservative;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        c.max_move_layers_per_step = 1;
        c.rebalance_cooldown_ms = 0;
        let mut sched = Scheduler::new(c);

        // Hard memory pressure on b, missing stage telemetry on both nodes.
        let mut a = sample_node("a", 10.0, 10.0, 0.1);
        let mut b = sample_node("b", 10.0, 10.0, 0.95);
        a.current_range = Some(0..4);
        b.current_range = Some(4..8);
        a.phase = None;
        b.phase = None;
        a.stage_ms_per_layer = None;
        b.stage_ms_per_layer = None;
        a.effective_stage_ms = None;
        b.effective_stage_ms = None;

        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let inp = input(8, vec![a, b], current.clone());
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");

        assert!(
            decision.has_changes(),
            "hard memory pressure fallback should actuate: plan={:?} obs={:?}",
            decision.plan, decision.observation
        );
        assert_eq!(decision.plan.moves.len(), 1, "no multi-move diff: {:?}", decision.plan);
        let mv = &decision.plan.moves[0];
        assert_eq!(mv.from_node, "b", "move should go away from pressured node: {:?}", mv);
        assert_eq!(mv.to_node, "a", "move should go to adjacent safer node: {:?}", mv);
        assert_eq!(mv.boundary, RebalanceBoundary::BetweenRequests);
        assert_eq!(mv.layer_range.end - mv.layer_range.start, 1);
        assert!(decision.plan.request_boundary_only);
        assert!(decision.plan.requires_safe_boundary);

        let obs = decision.observation.as_ref().expect("observation");
        assert!(obs.applied, "obs={:?}", obs);
        assert!(!obs.blocked, "obs={:?}", obs);
        assert!(
            obs.reason.contains("hard pressure fallback"),
            "clear fallback reason: {:?}",
            obs
        );

        validate_contiguous_assignments(&decision.target_assignments, 8).expect("valid target");
        let a_len = decision
            .target_assignments
            .iter()
            .find(|x| x.node_id == "a")
            .unwrap()
            .len();
        let b_len = decision
            .target_assignments
            .iter()
            .find(|x| x.node_id == "b")
            .unwrap()
            .len();
        assert_eq!(a_len, 5);
        assert_eq!(b_len, 3);
        assert_ne!(decision.target_assignments, current);
    }

    #[test]
    fn evaluate_does_not_commit_scheduler_state_without_commit_decision() {
        let mut sched = Scheduler::new(cfg());
        let now = Instant::now();

        // Bootstrap/provisional evaluate must not commit scheduler state.
        let a = sample_node("a", 10.0, 10.0, 0.2);
        let b = sample_node("b", 10.0, 10.0, 0.2);
        let bootstrap_inp = input(8, vec![a.clone(), b.clone()], vec![]);
        let boot = sched
            .evaluate(&bootstrap_inp, now)
            .expect("bootstrap evaluate");
        assert!(boot.provisional_bootstrap);
        assert!(
            sched.last_target.is_empty(),
            "bootstrap evaluate must not commit last_target"
        );
        assert!(
            sched.last_rebalance_at.is_none(),
            "bootstrap evaluate must not commit last_rebalance_at"
        );
        assert!(
            sched.last_applied_move.is_none(),
            "bootstrap evaluate must not commit last_applied_move"
        );

        // Commit bootstrap, then a regular no-change evaluate must not mutate committed state.
        sched.commit_decision(&boot, now);
        let committed_target = sched.last_target.clone();
        let committed_rebalance_at = sched.last_rebalance_at;
        let committed_applied = sched.last_applied_move.clone();

        let current = committed_target.clone();
        let no_change_inp = input(8, vec![a, b], current);
        let no_change = sched
            .evaluate(&no_change_inp, now + std::time::Duration::from_secs(1))
            .expect("no-change evaluate");
        assert!(
            !no_change.has_changes(),
            "expected no-change decision: {:?}",
            no_change.plan
        );
        assert_eq!(
            sched.last_target, committed_target,
            "no-change evaluate must not commit last_target"
        );
        assert_eq!(
            sched.last_rebalance_at, committed_rebalance_at,
            "no-change evaluate must not commit last_rebalance_at"
        );
        assert_eq!(
            sched.last_applied_move, committed_applied,
            "no-change evaluate must not commit last_applied_move"
        );
    }

    #[test]
    fn conservative_legacy_suppression_preserves_safety_rejection_reason() {
        let mut c = cfg();
        c.balancing_mode = crate::net::config::BalancingMode::Conservative;
        c.phase_mode = crate::net::config::PhaseMode::DecodeOnly;
        c.min_improvement_pct = 0.01;
        c.max_move_layers_per_step = 1;
        c.rebalance_cooldown_ms = 0;
        let mut sched = Scheduler::new(c);

        let mut a = stage_sample("a", 0..4, crate::net::telemetry::StagePhase::Decode, 40.0);
        let mut b = stage_sample("b", 4..8, crate::net::telemetry::StagePhase::Decode, 5.0);
        // Make legacy weight planner want to rebalance as well.
        a.tokens_per_sec = Some(1.0);
        a.avg_ms_per_layer = Some(100.0);
        b.tokens_per_sec = Some(100.0);
        b.avg_ms_per_layer = Some(1.0);
        // PLE: moving a's rightmost layer (3) to b would put PLE layer on non-PLE node b.
        a.has_ple_table = true;
        b.has_ple_table = false;
        let current = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..4,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 4..8,
            },
        ];
        let mut inp = input(8, vec![a, b], current.clone());
        inp.ple_layers = vec![3];

        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        assert!(
            !decision.has_changes(),
            "safety-rejected candidate must not be applied: {:?}",
            decision
        );
        assert_eq!(
            decision.target_assignments, current,
            "assignments must remain unchanged on safety rejection"
        );
        let obs = decision.observation.as_ref().expect("observation");
        assert!(obs.blocked, "obs={:?}", obs);
        assert!(
            obs.reason.contains("candidate rejected"),
            "safety rejection reason must be preserved: {:?}",
            obs
        );
        assert!(
            !obs.reason.contains("legacy weight-based rebalance suppressed"),
            "suppression must not obscure safety rejection reason: {:?}",
            obs
        );
    }
}
