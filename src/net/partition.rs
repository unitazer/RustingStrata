use anyhow::ensure;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::ops::Range;

/// Contiguous layer assignment for one node. `layers` is `[start, end)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Assignment {
    pub node_id: String,
    pub rank: u32,
    pub layers: Range<u32>,
}

impl Assignment {
    pub fn len(&self) -> u32 {
        self.layers.end.saturating_sub(self.layers.start)
    }

    pub fn is_empty(&self) -> bool {
        self.layers.start >= self.layers.end
    }
}

/// Input describing a node available for bootstrap partitioning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodePartitionSpec {
    pub node_id: String,
    /// Relative capacity hint. Must be finite and > 0. Scheduler/telemetry may
    /// override later; bootstrap uses this as deterministic seed input.
    pub weight: f32,
    /// Optional hard cap on layers this node should own.
    pub max_layers: Option<u32>,
    /// Whether node has the PLE/engram table available locally.
    #[serde(default)]
    pub has_ple_table: bool,
}

impl NodePartitionSpec {
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(!self.node_id.trim().is_empty(), "node_id must not be empty");
        ensure!(
            self.weight.is_finite() && self.weight > 0.0,
            "weight must be finite and > 0 for {}",
            self.node_id
        );
        if let Some(max) = self.max_layers {
            ensure!(max > 0, "max_layers must be > 0 for {}", self.node_id);
        }
        Ok(())
    }
}

/// Partitioning strategy interface. Isolated so future incremental rebalance
/// planners can replace or extend bootstrap behavior.
pub trait PartitionPlanner {
    fn bootstrap(
        &self,
        total_layers: u32,
        nodes: &[NodePartitionSpec],
    ) -> anyhow::Result<Vec<Assignment>>;

    fn bootstrap_with_ple(
        &self,
        total_layers: u32,
        nodes: &[NodePartitionSpec],
        ple_layers: &[u32],
        require_rank0_ple: bool,
    ) -> anyhow::Result<Vec<Assignment>> {
        let _ = (ple_layers, require_rank0_ple);
        self.bootstrap(total_layers, nodes)
    }

    fn plan_rebalance(
        &self,
        _total_layers: u32,
        _current: &[Assignment],
        _nodes: &[NodePartitionSpec],
    ) -> anyhow::Result<RebalancePlan> {
        Ok(RebalancePlan::default())
    }

    fn plan_rebalance_with_ple(
        &self,
        total_layers: u32,
        current: &[Assignment],
        nodes: &[NodePartitionSpec],
        ple_layers: &[u32],
        require_rank0_ple: bool,
    ) -> anyhow::Result<RebalancePlan> {
        let _ = (ple_layers, require_rank0_ple);
        self.plan_rebalance(total_layers, current, nodes)
    }
}

/// Deterministic bootstrap partitioner. It distributes contiguous ranges in
/// node_id order, proportional to weights, while respecting optional max_layers.
#[derive(Debug, Default, Clone, Copy)]
pub struct ContiguousBootstrapPartitioner;

impl PartitionPlanner for ContiguousBootstrapPartitioner {
    fn bootstrap(
        &self,
        total_layers: u32,
        nodes: &[NodePartitionSpec],
    ) -> anyhow::Result<Vec<Assignment>> {
        bootstrap_contiguous(total_layers, nodes)
    }

    fn bootstrap_with_ple(
        &self,
        total_layers: u32,
        nodes: &[NodePartitionSpec],
        ple_layers: &[u32],
        require_rank0_ple: bool,
    ) -> anyhow::Result<Vec<Assignment>> {
        bootstrap_contiguous_with_ple(total_layers, nodes, ple_layers, require_rank0_ple)
    }

    fn plan_rebalance(
        &self,
        total_layers: u32,
        current: &[Assignment],
        nodes: &[NodePartitionSpec],
    ) -> anyhow::Result<RebalancePlan> {
        plan_incremental_rebalance(total_layers, current, nodes)
    }

    fn plan_rebalance_with_ple(
        &self,
        total_layers: u32,
        current: &[Assignment],
        nodes: &[NodePartitionSpec],
        ple_layers: &[u32],
        require_rank0_ple: bool,
    ) -> anyhow::Result<RebalancePlan> {
        plan_incremental_rebalance_with_ple(
            total_layers,
            current,
            nodes,
            ple_layers,
            require_rank0_ple,
        )
    }
}

/// Rebalance boundary where a move may be applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RebalanceBoundary {
    /// Always safe: apply between requests.
    BetweenRequests,
    /// Only at a drained decode-step barrier with explicit state strategy.
    DecodeStepBarrier,
}

/// How moved state should be materialized at the new owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RebalanceStrategy {
    KvTransfer,
    Recompute,
    Hybrid,
}

/// Explicit cost-model estimate for a planned move. All fields are best-effort;
/// schedulers may leave unknown values at 0 and rely on `preferred`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct MoveCostEstimate {
    /// Estimated bytes to transfer if KV/state transfer is chosen.
    pub kv_bytes: u64,
    /// Estimated KV/state transfer time in milliseconds.
    pub kv_transfer_ms: f64,
    /// Estimated recompute time in milliseconds if replay/recompute is chosen.
    pub recompute_ms: f64,
    /// Estimated tokens/steps that would be replayed for recompute.
    pub recompute_tokens: u64,
    /// Network penalty multiplier derived from RTT/jitter/loss/timeout signals.
    pub network_penalty: f64,
    /// Memory pressure penalty multiplier (higher means move-away/shrink preferred).
    pub memory_penalty: f64,
    /// Chosen/preferred strategy after cost evaluation.
    pub preferred: Option<RebalanceStrategy>,
    /// Short reason for auditability.
    pub reason: Option<String>,
}

/// Single contiguous range move. Execution must honor safe boundaries; this type
/// is planning-only and does not perform mid-forward mutation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RebalanceMove {
    pub model_id: Option<String>,
    pub layer_range: Range<u32>,
    pub from_node: String,
    pub to_node: String,
    pub boundary: RebalanceBoundary,
    pub strategy: RebalanceStrategy,
    #[serde(default)]
    pub cost: MoveCostEstimate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct RebalancePlan {
    pub moves: Vec<RebalanceMove>,
    /// If true, plan is advisory and should not be applied without a safe boundary.
    pub requires_safe_boundary: bool,
    /// True when plan only targets request boundaries (Phase 4 default).
    pub request_boundary_only: bool,
}

impl RebalancePlan {
    pub fn is_empty(&self) -> bool {
        self.moves.is_empty()
    }
}

pub fn model_requires_ple(model: &crate::model::Model<'_>) -> bool {
    model.cfg.n_embd_ple > 0
}

pub fn model_has_ple_table(model: &crate::model::Model<'_>) -> bool {
    model
        .w
        .g
        .tensors
        .contains_key("per_layer_token_embd.weight")
}

pub fn model_ple_layer_indices(model: &crate::model::Model<'_>) -> Vec<u32> {
    let mut out = Vec::new();
    for il in 0..model.cfg.n_layer {
        if model
            .w
            .g
            .tensors
            .contains_key(&format!("blk.{il}.ple_key.weight"))
        {
            out.push(il as u32);
        }
    }
    out
}

pub fn model_effective_ple_layers(model: &crate::model::Model<'_>) -> Vec<u32> {
    let mut layers = model_ple_layer_indices(model);
    if layers.is_empty() && model_requires_ple(model) {
        layers = (0..model.cfg.n_layer as u32).collect();
    }
    layers
}

pub fn range_contains_ple_layers(range: &Range<u32>, ple_layers: &[u32]) -> bool {
    ple_layers
        .iter()
        .any(|&il| il >= range.start && il < range.end)
}

/// Validates contiguous assignments cover `[0, total_layers)` with no gaps or
/// overlaps, ordered ranks, and unique nodes.
pub fn validate_ple_assignment(
    assignments: &[Assignment],
    ple_layers: &[u32],
    ple_capable_nodes: &BTreeSet<String>,
    require_rank0_ple: bool,
) -> anyhow::Result<()> {
    if require_rank0_ple {
        if let Some(a) = assignments.first() {
            ensure!(
                ple_capable_nodes.contains(&a.node_id),
                "rank 0 node {} lacks PLE table required for PLE embedding generation",
                a.node_id
            );
        }
    }
    for a in assignments {
        if range_contains_ple_layers(&a.layers, ple_layers) {
            ensure!(
                ple_capable_nodes.contains(&a.node_id),
                "node {} assigned PLE-dependent range {}..{} but lacks PLE table",
                a.node_id,
                a.layers.start,
                a.layers.end
            );
        }
    }
    Ok(())
}

pub fn validate_contiguous_assignments(
    assignments: &[Assignment],
    total_layers: u32,
) -> anyhow::Result<()> {
    ensure!(total_layers > 0, "total_layers must be > 0");
    ensure!(!assignments.is_empty(), "assignments must not be empty");

    let mut seen_nodes = BTreeSet::new();
    let mut expected_start = 0u32;
    for (idx, a) in assignments.iter().enumerate() {
        let expected_rank = u32::try_from(idx).expect("assignment count fits u32");
        ensure!(
            a.rank == expected_rank,
            "assignment rank must be ordered: expected {expected_rank}, got {} at index {idx}",
            a.rank
        );
        ensure!(
            !a.node_id.trim().is_empty(),
            "node_id must not be empty at rank {}",
            a.rank
        );
        ensure!(
            seen_nodes.insert(a.node_id.as_str()),
            "duplicate node_id {} in assignments",
            a.node_id
        );
        ensure!(!a.is_empty(), "empty layer range for node {}", a.node_id);
        ensure!(
            a.layers.start == expected_start,
            "gap/overlap at rank {}: expected start {}, got {}",
            a.rank,
            expected_start,
            a.layers.start
        );
        ensure!(
            a.layers.end > a.layers.start,
            "invalid range for node {}",
            a.node_id
        );
        ensure!(
            a.layers.end <= total_layers,
            "range end {} exceeds total_layers {} for node {}",
            a.layers.end,
            total_layers,
            a.node_id
        );
        expected_start = a.layers.end;
    }
    ensure!(
        expected_start == total_layers,
        "assignments do not cover [0, {total_layers}): ended at {expected_start}"
    );
    Ok(())
}

pub fn bootstrap_contiguous(
    total_layers: u32,
    nodes: &[NodePartitionSpec],
) -> anyhow::Result<Vec<Assignment>> {
    bootstrap_contiguous_with_ple(total_layers, nodes, &[], false)
}

pub fn bootstrap_contiguous_with_ple(
    total_layers: u32,
    nodes: &[NodePartitionSpec],
    ple_layers: &[u32],
    require_rank0_ple: bool,
) -> anyhow::Result<Vec<Assignment>> {
    ensure!(total_layers > 0, "total_layers must be > 0");
    ensure!(!nodes.is_empty(), "at least one node is required");

    let mut specs: Vec<NodePartitionSpec> = nodes.to_vec();
    for s in &specs {
        s.validate()?;
    }
    specs.sort_by(|a, b| a.node_id.cmp(&b.node_id));
    let mut uniq = BTreeSet::new();
    for s in &specs {
        ensure!(
            uniq.insert(s.node_id.as_str()),
            "duplicate node_id {} in bootstrap nodes",
            s.node_id
        );
    }

    let ple_required = !ple_layers.is_empty() || require_rank0_ple;
    let mut eligible_specs = if ple_required {
        let eligible: Vec<NodePartitionSpec> =
            specs.iter().filter(|s| s.has_ple_table).cloned().collect();
        ensure!(
            !eligible.is_empty(),
            "model requires PLE but no node advertises has_ple_table"
        );
        eligible
    } else {
        specs
    };

    ensure!(
        eligible_specs.len() as u32 <= total_layers,
        "more nodes ({}) than total_layers ({total_layers})",
        eligible_specs.len()
    );

    let n = eligible_specs.len();
    let mut counts = vec![1u32; n];
    let remaining = total_layers - n as u32;

    let max_extra: Vec<u32> = eligible_specs
        .iter()
        .map(|s| s.max_layers.unwrap_or(total_layers).saturating_sub(1))
        .collect();
    let total_extra_cap: u32 = max_extra.iter().copied().sum();
    ensure!(
        total_extra_cap >= remaining,
        "node max_layers constraints cannot satisfy total_layers {total_layers}"
    );

    let weight_sum: f64 = eligible_specs.iter().map(|s| s.weight as f64).sum();
    ensure!(
        weight_sum.is_finite() && weight_sum > 0.0,
        "invalid weight sum"
    );
    let mut fracs: Vec<(usize, f64)> = Vec::with_capacity(n);
    let mut assigned_extra = 0u32;
    for (i, s) in eligible_specs.iter().enumerate() {
        let ideal = (remaining as f64) * (s.weight as f64) / weight_sum;
        let mut extra = ideal.floor() as u32;
        extra = extra.min(max_extra[i]);
        counts[i] += extra;
        assigned_extra += extra;
        fracs.push((i, ideal - (extra as f64)));
    }

    let mut left = remaining.saturating_sub(assigned_extra);
    fracs.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                eligible_specs[a.0]
                    .node_id
                    .cmp(&eligible_specs[b.0].node_id)
            })
    });
    while left > 0 {
        let mut progressed = false;
        for (i, _) in &fracs {
            let cap = max_extra[*i];
            let extra_now = counts[*i] - 1;
            if extra_now < cap {
                counts[*i] += 1;
                left -= 1;
                progressed = true;
                if left == 0 {
                    break;
                }
            }
        }
        ensure!(
            progressed,
            "unable to distribute remaining layers under constraints"
        );
    }

    let mut start = 0u32;
    let mut assignments = Vec::with_capacity(n);
    for (rank, (spec, count)) in eligible_specs.drain(..).zip(counts.into_iter()).enumerate() {
        let end = start.checked_add(count).expect("layer range overflow");
        assignments.push(Assignment {
            node_id: spec.node_id,
            rank: rank as u32,
            layers: start..end,
        });
        start = end;
    }

    validate_contiguous_assignments(&assignments, total_layers)?;
    let ple_capable: BTreeSet<String> = assignments
        .iter()
        .filter(|a| {
            nodes
                .iter()
                .find(|n| n.node_id == a.node_id)
                .map(|n| n.has_ple_table)
                .unwrap_or(false)
        })
        .map(|a| a.node_id.clone())
        .collect();
    validate_ple_assignment(&assignments, ple_layers, &ple_capable, require_rank0_ple)?;
    Ok(assignments)
}

/// Simple initial rebalance planner: computes a new bootstrap target from
/// current node specs and emits boundary moves for changed ranges. This is a
/// planning hook only; execution must occur at safe boundaries and never
/// mid-forward.
pub fn plan_incremental_rebalance(
    total_layers: u32,
    current: &[Assignment],
    nodes: &[NodePartitionSpec],
) -> anyhow::Result<RebalancePlan> {
    plan_incremental_rebalance_with_ple(total_layers, current, nodes, &[], false)
}

pub fn plan_incremental_rebalance_with_ple(
    total_layers: u32,
    current: &[Assignment],
    nodes: &[NodePartitionSpec],
    ple_layers: &[u32],
    require_rank0_ple: bool,
) -> anyhow::Result<RebalancePlan> {
    validate_contiguous_assignments(current, total_layers)?;
    let ple_capable: BTreeSet<String> = nodes
        .iter()
        .filter(|n| n.has_ple_table)
        .map(|n| n.node_id.clone())
        .collect();
    validate_ple_assignment(current, ple_layers, &ple_capable, require_rank0_ple)?;
    let target = bootstrap_contiguous_with_ple(total_layers, nodes, ple_layers, require_rank0_ple)?;
    if target == current {
        return Ok(RebalancePlan::default());
    }

    // Simple diff: move layer ownership when target owner differs. Adjacent
    // same-direction moves are coalesced.
    let mut moves: Vec<RebalanceMove> = Vec::new();
    let mut cur_idx = 0usize;
    let mut tgt_idx = 0usize;
    let mut l = 0u32;
    while l < total_layers {
        while cur_idx < current.len() && l >= current[cur_idx].layers.end {
            cur_idx += 1;
        }
        while tgt_idx < target.len() && l >= target[tgt_idx].layers.end {
            tgt_idx += 1;
        }
        ensure!(
            cur_idx < current.len() && tgt_idx < target.len(),
            "partition diff out of bounds at layer {l}"
        );
        let cur = &current[cur_idx];
        let tgt = &target[tgt_idx];
        let next = cur.layers.end.min(tgt.layers.end);
        ensure!(next > l, "non-progressing partition diff at layer {l}");
        if cur.node_id != tgt.node_id {
            let mv = RebalanceMove {
                model_id: None,
                layer_range: l..next,
                from_node: cur.node_id.clone(),
                to_node: tgt.node_id.clone(),
                boundary: RebalanceBoundary::BetweenRequests,
                strategy: RebalanceStrategy::Recompute,
                cost: MoveCostEstimate {
                    preferred: Some(RebalanceStrategy::Recompute),
                    reason: Some(
                        "bootstrap diff default; scheduler may override with cost model".into(),
                    ),
                    ..MoveCostEstimate::default()
                },
            };
            if let Some(last) = moves.last_mut() {
                let contiguous = last.layer_range.end == mv.layer_range.start;
                let same = last.from_node == mv.from_node
                    && last.to_node == mv.to_node
                    && last.boundary == mv.boundary
                    && last.strategy == mv.strategy;
                if contiguous && same {
                    last.layer_range.end = mv.layer_range.end;
                } else {
                    moves.push(mv);
                }
            } else {
                moves.push(mv);
            }
        }
        l = next;
    }

    Ok(RebalancePlan {
        moves,
        requires_safe_boundary: true,
        request_boundary_only: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn specs() -> Vec<NodePartitionSpec> {
        vec![
            NodePartitionSpec {
                node_id: "a".into(),
                weight: 2.0,
                max_layers: None,
                has_ple_table: false,
            },
            NodePartitionSpec {
                node_id: "b".into(),
                weight: 1.0,
                max_layers: None,
                has_ple_table: false,
            },
            NodePartitionSpec {
                node_id: "c".into(),
                weight: 1.0,
                max_layers: None,
                has_ple_table: false,
            },
        ]
    }

    #[test]
    fn bootstrap_covers_all_layers_contiguously() {
        let a = bootstrap_contiguous(8, &specs()).expect("bootstrap");
        validate_contiguous_assignments(&a, 8).expect("valid");
        assert_eq!(a.first().unwrap().layers.start, 0);
        assert_eq!(a.last().unwrap().layers.end, 8);
        let total: u32 = a.iter().map(|x| x.len()).sum();
        assert_eq!(total, 8);
    }

    #[test]
    fn bootstrap_is_deterministic() {
        let mut s = specs();
        let a1 = bootstrap_contiguous(36, &s).expect("bootstrap");
        s.reverse();
        let a2 = bootstrap_contiguous(36, &s).expect("bootstrap");
        assert_eq!(a1, a2);
    }

    #[test]
    fn validate_rejects_gap_overlap_and_duplicate_nodes() {
        let bad_gap = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..2,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 3..4,
            },
        ];
        assert!(
            validate_contiguous_assignments(&bad_gap, 4)
                .unwrap_err()
                .to_string()
                .contains("gap/overlap")
        );

        let bad_overlap = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..3,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 2..4,
            },
        ];
        assert!(
            validate_contiguous_assignments(&bad_overlap, 4)
                .unwrap_err()
                .to_string()
                .contains("gap/overlap")
        );

        let bad_dup = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..2,
            },
            Assignment {
                node_id: "a".into(),
                rank: 1,
                layers: 2..4,
            },
        ];
        assert!(
            validate_contiguous_assignments(&bad_dup, 4)
                .unwrap_err()
                .to_string()
                .contains("duplicate node_id")
        );
    }

    #[test]
    fn validate_rejects_rank_order() {
        let bad = vec![
            Assignment {
                node_id: "a".into(),
                rank: 1,
                layers: 0..2,
            },
            Assignment {
                node_id: "b".into(),
                rank: 2,
                layers: 2..4,
            },
        ];
        let err = validate_contiguous_assignments(&bad, 4)
            .unwrap_err()
            .to_string();
        assert!(err.contains("ordered"), "{err}");
    }

    #[test]
    fn rebalance_plan_is_empty_when_unchanged() {
        let cur = bootstrap_contiguous(8, &specs()).expect("bootstrap");
        let plan = plan_incremental_rebalance(8, &cur, &specs()).expect("plan");
        assert!(plan.is_empty());
    }

    #[test]
    fn rebalance_plan_emits_moves() {
        let cur = bootstrap_contiguous(12, &specs()).expect("bootstrap");
        let mut changed = specs();
        changed[0].weight = 1.0;
        changed[1].weight = 3.0;
        let plan = plan_incremental_rebalance(12, &cur, &changed).expect("plan");
        assert!(!plan.moves.is_empty());
        assert!(plan.requires_safe_boundary);
        for mv in &plan.moves {
            assert_eq!(mv.boundary, RebalanceBoundary::BetweenRequests);
            assert!(mv.layer_range.end > mv.layer_range.start);
        }
    }

    #[test]
    fn bootstrap_respects_max_layers() {
        let nodes = vec![
            NodePartitionSpec {
                node_id: "a".into(),
                weight: 10.0,
                max_layers: Some(2),
                has_ple_table: false,
            },
            NodePartitionSpec {
                node_id: "b".into(),
                weight: 1.0,
                max_layers: None,
                has_ple_table: false,
            },
            NodePartitionSpec {
                node_id: "c".into(),
                weight: 1.0,
                max_layers: None,
                has_ple_table: false,
            },
        ];
        let a = bootstrap_contiguous(6, &nodes).expect("bootstrap");
        let a_assign = a.iter().find(|x| x.node_id == "a").unwrap();
        assert!(
            a_assign.len() <= 2,
            "max_layers violated: {}",
            a_assign.len()
        );
        validate_contiguous_assignments(&a, 6).expect("valid");
    }

    #[test]
    fn bootstrap_with_ple_excludes_incapable_nodes() {
        let nodes = vec![
            NodePartitionSpec {
                node_id: "a".into(),
                weight: 1.0,
                max_layers: None,
                has_ple_table: true,
            },
            NodePartitionSpec {
                node_id: "b".into(),
                weight: 10.0,
                max_layers: None,
                has_ple_table: false,
            },
            NodePartitionSpec {
                node_id: "c".into(),
                weight: 1.0,
                max_layers: None,
                has_ple_table: true,
            },
        ];
        let a = bootstrap_contiguous_with_ple(8, &nodes, &[1, 3, 5], true).expect("bootstrap");
        validate_contiguous_assignments(&a, 8).expect("valid");
        assert!(
            a.iter().all(|x| x.node_id != "b"),
            "incapable node assigned: {a:?}"
        );
        let capable = std::collections::BTreeSet::from(["a".to_string(), "c".to_string()]);
        validate_ple_assignment(&a, &[1, 3, 5], &capable, true).expect("ple valid");
    }

    #[test]
    fn bootstrap_with_ple_requires_capable_node() {
        let nodes = vec![NodePartitionSpec {
            node_id: "a".into(),
            weight: 1.0,
            max_layers: None,
            has_ple_table: false,
        }];
        let err = bootstrap_contiguous_with_ple(4, &nodes, &[0], true)
            .unwrap_err()
            .to_string();
        assert!(err.contains("has_ple_table"), "{err}");
    }

    #[test]
    fn validate_ple_assignment_rejects_rank0_without_table() {
        let assignments = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..2,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 2..4,
            },
        ];
        let capable = std::collections::BTreeSet::from(["b".to_string()]);
        let err = validate_ple_assignment(&assignments, &[], &capable, true)
            .unwrap_err()
            .to_string();
        assert!(err.contains("rank 0"), "{err}");
    }

    #[test]
    fn validate_ple_assignment_rejects_ple_range_on_incapable_node() {
        let assignments = vec![
            Assignment {
                node_id: "a".into(),
                rank: 0,
                layers: 0..2,
            },
            Assignment {
                node_id: "b".into(),
                rank: 1,
                layers: 2..4,
            },
        ];
        let capable = std::collections::BTreeSet::from(["a".to_string()]);
        let err = validate_ple_assignment(&assignments, &[3], &capable, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("PLE-dependent range"), "{err}");
    }

    #[test]
    fn bootstrap_ple_does_not_assign_ple_layers_to_incapable_remote_worker() {
        let nodes = vec![
            NodePartitionSpec {
                node_id: "head".into(),
                weight: 1.0,
                max_layers: None,
                has_ple_table: true,
            },
            NodePartitionSpec {
                node_id: "worker".into(),
                weight: 1.0,
                max_layers: None,
                has_ple_table: false,
            },
        ];
        let a = bootstrap_contiguous_with_ple(8, &nodes, &[1, 3, 5, 7], true).expect("bootstrap");
        validate_contiguous_assignments(&a, 8).expect("valid");
        let capable = std::collections::BTreeSet::from(["head".to_string()]);
        validate_ple_assignment(&a, &[1, 3, 5, 7], &capable, true).expect("ple valid");
        assert!(
            a.iter().all(|x| x.node_id == "head"),
            "worker without PLE table got PLE layers: {a:?}"
        );
    }
}
