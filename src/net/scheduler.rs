use crate::net::config::SchedulerConfig;
use crate::net::debug::net_dbg;
use crate::net::partition::{
    validate_contiguous_assignments, Assignment, MoveCostEstimate, NodePartitionSpec,
    RebalanceBoundary, RebalanceMove, RebalancePlan, RebalanceStrategy,
};
use crate::net::telemetry::{LinkStats, MemoryPressureSample, NodeStats};
use anyhow::ensure;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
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
        }
    }
}

impl SchedulerNodeSample {
    pub fn from_node_stats(stats: &NodeStats, current_range: Option<std::ops::Range<u32>>) -> Self {
        let (rtt_secs, jitter_secs, bandwidth_bps, loss_ppm, timeout_count) = aggregate_links(&stats.links);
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
            has_ple_table: false,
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
        if let Some(rtt) = l.rtt.ewma.or(l.rtt.mean).or(Some(l.rtt.last)).filter(|v| v.is_finite() && *v > 0.0) {
            rtt_sum += rtt;
            rtt_n += 1;
        }
        if let Some(j) = l.rtt.stddev.or(l.rtt.p95.map(|p| (p - l.rtt.ewma.unwrap_or(p)).abs())) {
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SchedulerDecision {
    pub target_assignments: Vec<Assignment>,
    pub plan: RebalancePlan,
    pub triggers: Vec<SchedulerTrigger>,
    pub capacity_updates: Vec<NodeCapacityUpdate>,
    /// True if decision is bootstrap/provisional and should be treated as initial.
    pub provisional_bootstrap: bool,
}

impl SchedulerDecision {
    pub fn has_changes(&self) -> bool {
        !self.plan.is_empty()
    }
}

/// Continuous scheduler for fixed cluster membership.
#[derive(Debug, Clone)]
pub struct Scheduler {
    cfg: SchedulerConfig,
    last_rebalance_at: Option<Instant>,
    last_target: Vec<Assignment>,
}

impl Scheduler {
    pub fn new(cfg: SchedulerConfig) -> Self {
        Self { cfg, last_rebalance_at: None, last_target: Vec::new() }
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.cfg
    }

    pub fn last_target(&self) -> &[Assignment] {
        &self.last_target
    }

    /// Evaluate target assignments from live telemetry. This function does not
    /// mutate executors or move state; callers must apply returned plans only at
    /// safe boundaries.
    pub fn evaluate(&mut self, input: &SchedulerInput, now: Instant) -> anyhow::Result<SchedulerDecision> {
        ensure!(input.total_layers > 0, "total_layers must be > 0");
        ensure!(!input.nodes.is_empty(), "at least one node sample required");

        let mut nodes_by_id: BTreeMap<&str, &SchedulerNodeSample> = BTreeMap::new();
        for n in &input.nodes {
            ensure!(!n.node_id.trim().is_empty(), "node_id must not be empty");
            ensure!(nodes_by_id.insert(n.node_id.as_str(), n).is_none(), "duplicate node sample {}", n.node_id);
        }

        let current = if input.current_assignments.is_empty() {
            Vec::new()
        } else {
            validate_contiguous_assignments(&input.current_assignments, input.total_layers)?;
            input.current_assignments.clone()
        };
        for a in &current {
            ensure!(nodes_by_id.contains_key(a.node_id.as_str()), "current assignment node {} missing from fixed cluster sample", a.node_id);
        }

        let mut triggers = Vec::new();
        let mut capacity_updates = Vec::new();
        for n in &input.nodes {
            collect_triggers_and_capacity(n, &self.cfg, &mut triggers, &mut capacity_updates, current.iter().find(|a| a.node_id == n.node_id).map(|a| a.len()));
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
            self.last_target = target.clone();
            self.last_rebalance_at = Some(now);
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
            });
        }

        let cooldown = std::time::Duration::from_millis(self.cfg.rebalance_cooldown_ms);
        let in_cooldown = self
            .last_rebalance_at
            .map(|t| now.saturating_duration_since(t) < cooldown)
            .unwrap_or(false);

        let specs = build_specs(input, &self.cfg, &capacity_updates);
        let target = crate::net::partition::bootstrap_contiguous_with_ple(
            input.total_layers,
            &specs,
            &input.ple_layers,
            input.require_rank0_ple,
        )?;
        let mut plan = crate::net::partition::plan_incremental_rebalance_with_ple(
            input.total_layers,
            &current,
            &specs,
            &input.ple_layers,
            input.require_rank0_ple,
        )?;
        annotate_plan_costs(&mut plan, input, &self.cfg);

        // If only cooldown blocks us, keep target visible but defer moves except hard memory pressure.
        let has_hard_pressure = triggers.iter().any(|t| {
            matches!(
                t.kind,
                SchedulerTriggerKind::MemoryPressure
                    | SchedulerTriggerKind::MmapSqueeze
                    | SchedulerTriggerKind::IoPressure
            )
        });
        if in_cooldown && !plan.is_empty() && !has_hard_pressure {
            plan.moves.clear();
            plan.requires_safe_boundary = true;
            plan.request_boundary_only = true;
            triggers.push(SchedulerTrigger {
                kind: SchedulerTriggerKind::PeriodicRebalance,
                node_id: None,
                detail: "target changed but rebalance cooldown active; deferring moves".to_string(),
            });
        } else if !plan.is_empty() {
            self.last_rebalance_at = Some(now);
            triggers.push(SchedulerTrigger {
                kind: SchedulerTriggerKind::PeriodicRebalance,
                node_id: None,
                detail: "target assignment changed; request-boundary rebalance planned".to_string(),
            });
        }

        net_dbg!(
            "scheduler evaluate decision provisional_bootstrap=false has_changes={} moves={} triggers={} capacity_updates={} deferred={}",
            !plan.moves.is_empty(),
            plan.moves.len(),
            triggers.len(),
            capacity_updates.len(),
            in_cooldown && !has_hard_pressure && plan.moves.is_empty() && !triggers.is_empty()
        );
        for t in &triggers {
            net_dbg!(
                "scheduler trigger kind={:?} node={:?} detail={}",
                t.kind,
                t.node_id,
                t.detail
            );
        }
        self.last_target = target.clone();
        Ok(SchedulerDecision {
            target_assignments: target,
            plan,
            triggers,
            capacity_updates,
            provisional_bootstrap: false,
        })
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
            detail: format!("memory pressure_ratio={:?} >= {}", n.memory.pressure_ratio, cfg.memory_pressure_high),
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
    if n.mmap_residency_ratio.map(|r| r.is_finite() && r < 0.55).unwrap_or(false)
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
    if n.io_stall_ratio.map(|r| r.is_finite() && r >= cfg.io_stall_high as f64).unwrap_or(false) {
        triggers.push(SchedulerTrigger {
            kind: SchedulerTriggerKind::IoPressure,
            node_id: Some(n.node_id.clone()),
            detail: format!("io_stall_ratio={:?} >= {}", n.io_stall_ratio, cfg.io_stall_high),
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
            detail: format!("jitter_secs={:?} threshold_us={}", n.jitter_secs, cfg.rtt_jitter_high_us),
        });
        update.inflight_capacity_scale *= 0.6;
        reasons.push("network jitter".to_string());
    }
    if n.loss_ppm >= cfg.loss_high_ppm {
        triggers.push(SchedulerTrigger {
            kind: SchedulerTriggerKind::NetworkLoss,
            node_id: Some(n.node_id.clone()),
            detail: format!("loss_ppm={} threshold_ppm={}", n.loss_ppm, cfg.loss_high_ppm),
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
    let cap_by_node: BTreeMap<&str, &NodeCapacityUpdate> =
        capacity_updates.iter().map(|u| (u.node_id.as_str(), u)).collect();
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
    let by_id: BTreeMap<&str, &SchedulerNodeSample> =
        input.nodes.iter().map(|n| (n.node_id.as_str(), n)).collect();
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

    let jitter = from.and_then(|n| n.jitter_secs).or_else(|| to.and_then(|n| n.jitter_secs)).unwrap_or(0.0);
    let loss = from.map(|n| n.loss_ppm).unwrap_or(0).max(to.map(|n| n.loss_ppm).unwrap_or(0));
    let timeout = from.map(|n| n.timeout_count).unwrap_or(0) + to.map(|n| n.timeout_count).unwrap_or(0);
    let net_bad = jitter * 1_000_000.0 >= cfg.rtt_jitter_high_us as f64 || loss >= cfg.loss_high_ppm || timeout > 0;
    let network_penalty = if net_bad { 2.5 } else { 1.0 } + (loss as f64 / 1_000_000.0) * 10.0 + (timeout as f64 * 0.5);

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::telemetry::{LatencySnapshot, LinkStats, MemoryPressureSample, MemoryPressureSource, NodeStats};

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

    fn input(total_layers: u32, nodes: Vec<SchedulerNodeSample>, current: Vec<Assignment>) -> SchedulerInput {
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
            Assignment { node_id: "a".into(), rank: 0, layers: 0..4 },
            Assignment { node_id: "b".into(), rank: 1, layers: 4..8 },
        ];
        let inp = input(8, vec![a, b], current);
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        assert!(decision.triggers.iter().any(|t| matches!(t.kind, SchedulerTriggerKind::MemoryPressure)));
        assert!(decision.capacity_updates.iter().any(|u| u.node_id == "b" && u.requires_reload_at_safe_boundary));
        let a_len = decision.target_assignments.iter().find(|x| x.node_id == "a").unwrap().len();
        let b_len = decision.target_assignments.iter().find(|x| x.node_id == "b").unwrap().len();
        assert!(a_len > b_len, "pressured node should get fewer layers: a={a_len} b={b_len}");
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
            Assignment { node_id: "a".into(), rank: 0, layers: 0..4 },
            Assignment { node_id: "b".into(), rank: 1, layers: 4..8 },
        ];
        let inp = input(8, vec![a, b.clone()], current);
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        assert!(decision.triggers.iter().any(|t| matches!(t.kind, SchedulerTriggerKind::NetworkJitter | SchedulerTriggerKind::NetworkLoss)));
        let b_cap = decision.capacity_updates.iter().find(|u| u.node_id == "b").unwrap();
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
        let cost = estimate_move_cost(&mv, Some(&b), Some(&sample_node("a", 10.0, 10.0, 0.2)), 8, &cfg());
        assert_eq!(cost.preferred, Some(RebalanceStrategy::Recompute));
    }

    #[test]
    fn request_boundary_rebalance_planning_is_safe() {
        let mut sched = Scheduler::new(cfg());
        let mut a = sample_node("a", 10.0, 10.0, 0.2);
        let mut b = sample_node("b", 30.0, 3.0, 0.2);
        a.current_range = Some(0..6);
        b.current_range = Some(6..8);
        let current = vec![
            Assignment { node_id: "a".into(), rank: 0, layers: 0..6 },
            Assignment { node_id: "b".into(), rank: 1, layers: 6..8 },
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
        assert!(decision.target_assignments.iter().all(|x| x.node_id == "a"), "{:?}", decision.target_assignments);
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
                    rtt: LatencySnapshot { count: 1, last: 0.01, ewma: Some(0.01), mean: Some(0.01), stddev: Some(0.001), p95: Some(0.02), min: Some(0.01), max: Some(0.02) },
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
                    rtt: LatencySnapshot { count: 1, last: 0.03, ewma: Some(0.03), mean: Some(0.03), stddev: Some(0.050), p95: Some(0.09), min: Some(0.03), max: Some(0.09) },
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
            Assignment { node_id: "a".into(), rank: 0, layers: 0..4 },
            Assignment { node_id: "b".into(), rank: 1, layers: 4..8 },
        ];
        let inp = input(8, vec![a, b], current);
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        assert!(decision.triggers.iter().any(|t| matches!(t.kind, SchedulerTriggerKind::IoPressure)));
        let a_len = decision.target_assignments.iter().find(|x| x.node_id == "a").unwrap().len();
        let b_len = decision.target_assignments.iter().find(|x| x.node_id == "b").unwrap().len();
        assert!(a_len > b_len, "io-pressured node should get fewer layers: a={a_len} b={b_len}");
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
            Assignment { node_id: "a".into(), rank: 0, layers: 0..6 },
            Assignment { node_id: "b".into(), rank: 1, layers: 6..8 },
        ];
        let inp = input(8, vec![a, b], current);
        let decision = sched.evaluate(&inp, Instant::now()).expect("evaluate");
        let b_asg = decision.target_assignments.iter().find(|x| x.node_id == "b").unwrap();
        assert!(b_asg.len() >= 1, "storage-backed node should not be marked dead");
        let b_cap = decision.capacity_updates.iter().find(|u| u.node_id == "b").unwrap();
        assert_eq!(b_cap.max_layers, None);
    }
}
