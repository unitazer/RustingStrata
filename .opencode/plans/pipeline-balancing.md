# Pipeline Balancing Implementation Plan (Phases 1–2, Phase 3 scoped)

## Context & Goals

- **Objective**: Implement `docs/PIPELINE_BALANCING_PLAN.md` for `rusting_strata` 1.4.2 in `/home/bobrik/Projects/strata-stuff/RustingStrata`, with high code quality and minimal review churn.
- **Primary metric**: `effective_stage_time = input_wait + compute + memory_stall + output_send`, measured per token, normalized as `ms_per_layer = effective_stage_time / owned_layers`, bucketed by phase (`prefill`/`decode`) and context/KV bucket.
- **Optimization target**: minimize bottleneck `max(effective_stage_time_stage_i)` (throughput proxy), secondarily minimize rebalance churn/move cost.
- **Must-have**: Phase 1 Observability + Phase 2 Conservative auto-balancing.
- **Phase 3**: only clearly scoped, low-risk follow-ups; mark optional/deferred where risky.
- **Hard constraints**: contiguous layer ranges only; request-boundary repartition only; no mid-forward KV mutation; PLE locality/capability constraints hold; fail-closed semantics; CPU-only and mmap/SSD-backed nodes supported; distributed MTP rollback/spec correctness preserved.

### Verified baseline (repo facts)

- `src/net/scheduler.rs`: heuristic `Scheduler`/`SchedulerNodeSample`/`SchedulerDecision`; weights from tokens_per_sec/avg_ms_per_layer proxies, queue/memory/mmap/io/net penalties, cooldown; plans via `partition::plan_incremental_rebalance_with_ple`; `estimate_move_cost` exists; `plan_decode_step_barrier_move` planning hook exists; runtime not wired to decode-step execution.
- `src/net/partition.rs`: contiguous bootstrap/rebalance, PLE validation, `RebalanceBoundary::{BetweenRequests,DecodeStepBarrier}`, `MoveCostEstimate`, deterministic tests.
- `src/net/head.rs`: `HeadRuntime` tracks peers, applies assignments only when no active requests/pending adds; fail-closed on partial apply/rollback broadcast failures; ingests `ControlMsg::Metrics` but ignores `tokens_per_sec`/`avg_ms_per_layer`; `HeadStatsSnapshot::scheduler_samples()` sets compute fields to `None`. Reservation/add-peer/ready flow exists.
- `src/net/worker.rs`: 3-thread rx/compute/tx; sends Metrics every ~1s but hardcodes `tokens_per_sec=0.0, avg_ms_per_layer=0.0`; handles Assignment/Reset/rollback at boundaries; executor reload on range change via factory.
- `src/net/transport.rs`: framing/handshake/fingerprint/caps incl `supports_rollback`; protocol framing unchanged.
- `src/net/protocol.rs`: wire v5; `NodeMetrics` has `tokens_per_sec, queue_depth, avg_ms_per_layer, rss_bytes, available_bytes, rtt_us, jitter_us, bandwidth_bps, loss_ppm, major_faults, minor_faults, mmap_residency_ratio, io_stall_ratio`; `NodeWireCaps.supports_rollback`; `ActivationMeta` has `draft_tokens/tokens`.
- `src/net/cpu_executor.rs`: `StageExecutor` impl; supports rollback and MTP draft generation.
- `src/net/executor.rs`: `BoundaryBatch`/`StageExecutor` contract; rollback/MTP hooks.
- `src/distributed_runner.rs`: evaluates scheduler at `begin()` (request boundary) before local reset; applies local reload via factory and remote via `HeadRuntime::apply_assignments`; speculative MTP decode has save/restore/clear rollback; local sample has queue/inflight 0, no stage-time decomposition.
- `src/serve_cmd.rs`: wires scheduler (disabled when `engine.parallel > 1`); auto-discovery register/ready HTTP endpoints; exposes distributed network stats via `serve::Stats.network`.
- `docs/DISTRIBUTED_INFERENCE.md`: documents static membership/request-boundary repartition/auto-discovery/parallel caveats; needs update.
- Tests: inline `#[cfg(test)]` in net modules; no dedicated distributed net integration tests in `tests/`. **Baseline**: `cargo test --locked --lib net::` has 6 pre-existing failures (head/router cancel/backpressure related) — do not regress; avoid touching unrelated behavior.

## Design Principles / Non-Negotiables

- **Observability before actuation**: Phase 1 lands metrics and "would move" logging with scheduler actuation gated/disabled by config or explicit mode.
- **Conservative moves**: Phase 2 only small adjacent boundary shifts, request boundary, decode-first or phase-separated accounting, improvement threshold + cooldown + hysteresis + revert-on-regression.
- **Fail closed**: bad/missing metrics must not cause unsafe moves; on uncertainty keep current assignment. Existing partial-apply/reset-stop behavior remains.
- **No wire surprise**: protocol changes must be versioned and backward-compat strategy explicit.
- **No mid-forward mutation**: no KV transfer execution in Phase 2; `RebalanceBoundary::BetweenRequests` only for applied moves.
- **PLE safety**: all target assignments validated via `partition::validate_ple_assignment`; never assign PLE-dependent ranges to nodes lacking PLE table.

## Data Model & Protocol Changes

### 1) New telemetry types (`src/net/telemetry.rs`)

Add explicit stage-timing structures, additive and serde-defaulted where possible:

- `#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)] #[serde(rename_all = "snake_case")] pub enum StagePhase { Prefill, Decode }`
- `#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, PartialOrd, Ord, Hash)] pub struct ContextBucket { pub label: &'static str-like owned String or enum; pub min_kv: u32; pub max_kv_exclusive: Option<u32> }` — prefer a small enum `ContextBucketId { C0_4K, C4K_16K, C16K_32K, C32KPlus }` with helpers `fn from_kv(kv: u32) -> Self`, `fn label(&self) -> &'static str`; serde rename snake_case.
- `#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)] pub struct StageTimingSample { pub phase: Option<StagePhase>, pub context_bucket: Option<ContextBucketId>, pub input_wait_ms: f64, pub compute_ms: f64, pub memory_stall_ms: f64, pub output_send_ms: f64, pub queue_wait_ms: f64, pub tokens_processed: u32, pub owned_layers: u32, pub kv_length: u32, pub activation_bytes_in: u64, pub activation_bytes_out: u64 }`
  - `impl StageTimingSample { pub fn effective_stage_ms(&self) -> f64 { (self.input_wait_ms + self.compute_ms + self.memory_stall_ms + self.output_send_ms).max(0.0) } pub fn ms_per_layer(&self) -> Option<f64> { ... } }`
- `#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)] pub struct StageTimingEwma { pub phase: StagePhase, pub bucket: ContextBucketId, pub ewma_ms_per_layer: Option<f64>, pub ewma_effective_stage_ms: Option<f64>, pub sample_count: u64 }` or a compact bucket map keyed by `(phase,bucket)`.
- Add `pub struct StageTimingTracker` (or extend existing telemetry) holding EWMA per `(phase, bucket)` using `Ewma` already present; methods `record(&mut self, sample: &StageTimingSample)`, `snapshot(&self) -> StageTimingSnapshot`, `get(phase,bucket)->Option<...>`.

**Context buckets (MVP, tunable constants):** `0-4096`, `4096-16384`, `16384-32768`, `32768+`. Document as tunable; no config required in Phase 1 unless trivial.

**Normalization rules:** ignore non-finite/negative components by clamping to 0; if `owned_layers==0` or `tokens_processed==0`, skip ms_per_layer update but may retain raw diagnostics; EWMA alpha configurable later, default e.g. `0.2` or half-life based constant in code.

### 2) Protocol propagation (`src/net/protocol.rs`)

**Compatibility decision (explicit):** bump `PROTOCOL_VERSION` from `5` to `6`. Rationale: `NodeMetrics` is bincode-serde encoded inside `ControlMsg::Metrics`; adding struct fields is not safely backward-compatible in bincode field-order encoding without versioned handling. Bumping version gives clear fail-fast handshake rejection (`unsupported frame version`/handshake validation). Same-build cluster requirement is already implied; document in plan/docs.

Changes:
- `pub const PROTOCOL_VERSION: u8 = 6;`
- Extend `NodeMetrics` with additive stage-timing summary fields, all `#[serde(default)]`:
  - `pub phase: Option<StagePhaseWire>` or compact `u8`/enum; prefer explicit enum `StagePhase` reused via serde-friendly representation.
  - `pub context_bucket: Option<ContextBucketId>`
  - `pub input_wait_ms: f32`
  - `pub compute_ms: f32`
  - `pub memory_stall_ms: f32`
  - `pub output_send_ms: f32`
  - `pub queue_wait_ms: f32`
  - `pub effective_stage_ms: f32`
  - `pub ms_per_layer: f32`
  - `pub owned_layers: u32`
  - `pub tokens_processed_window: u32`
  - `pub kv_length: u32`
  - optional `pub stage_samples: u32` / `pub would_move: bool` / `pub would_move_reason: Option<String>`? Keep Metrics compact; detailed "would move" goes to stats/logs, not wire unless small.
- Keep existing fields for backward conceptual mapping; `tokens_per_sec`/`avg_ms_per_layer` should be populated from stage timing when available (compute or effective) to avoid regressions in scheduler/telemetry consumers.
- Update protocol tests for v6 round-trip and NodeMetrics default compatibility.

**Alternative considered:** custom versioned decode or separate `MetricsV2` control message. Rejected for MVP complexity; v6 bump is simpler and consistent with fail-closed cluster compatibility.

### 3) Scheduler sample/input extensions (`src/net/scheduler.rs`)

Extend `SchedulerNodeSample` with `#[serde(default)]`:
- `pub phase: Option<StagePhase>`
- `pub context_bucket: Option<ContextBucketId>`
- `pub input_wait_ms: Option<f64>`
- `pub compute_ms: Option<f64>`
- `pub memory_stall_ms: Option<f64>`
- `pub output_send_ms: Option<f64>`
- `pub queue_wait_ms: Option<f64>`
- `pub effective_stage_ms: Option<f64>`
- `pub stage_ms_per_layer: Option<f64>`
- `pub kv_length: Option<u32>`
- `pub tokens_processed_window: Option<u32>`

Extend `SchedulerConfig` (`src/net/config.rs`, serde defaulted, validate):
- `pub balancing_mode: BalancingMode` enum `Disabled|Observe|Conservative` (default `Observe` in Phase 1 rollout? Or `Disabled` for safety; plan should pick). Recommend default `Disabled` for code default, cluster config can opt into `Observe`/`Conservative`; serve/distributed wiring may enable `Observe` when scheduler enabled unless explicitly configured. Be explicit in implementation.
- `pub phase_mode: PhaseMode` enum `DecodeOnly|PrefillOnly|Separate` default `DecodeOnly` for Phase 2.
- `pub min_improvement_pct: f32` default `0.10` (10%).
- `pub max_move_layers_per_step: u32` default `1`.
- `pub hysteresis_pct: f32` default `0.05`.
- `pub regression_window: u32` default `3` (evaluation windows).
- `pub revert_on_regression: bool` default `true`.
- `pub context_buckets: Option<...>` not necessary; hardcode MVP buckets.

Add decision observability fields:
- `SchedulerDecision` gets `#[serde(default)] pub observation: Option<SchedulerObservation>` or flat fields: `would_move`, `predicted_improvement_pct`, `bottleneck_node`, `bottleneck_ms_per_layer`, `phase`, `bucket`, `reason`.
- `SchedulerTriggerKind` may add `WouldMove`, `RebalanceApplied`, `RebalanceReverted` or keep reason strings; prefer typed kinds.

## Phase 1 — Observability (must-have)

### Slice 1A: Stage timing capture primitives

**Files**: `src/net/telemetry.rs`, `src/net/worker.rs`, `src/net/executor.rs` (minimal/no contract break if possible), `src/net/cpu_executor.rs`, `src/distributed_runner.rs`.

1. **Worker stage instrumentation** (`src/net/worker.rs`):
   - In rx path, record activation arrival timestamp / queue wait. `InboundMsg::Frame` can carry receive instant metadata internally (not wire) or worker records when dequeued.
   - In compute loop `handle_activation`: measure `input_wait_ms` as dequeue/start - arrival (or queue residence), `compute_ms` around executor `prefill_step`/`decode_step`, `memory_stall_ms` from executor stats/memory sampler delta if available.
   - In tx path, measure `output_send_ms` around `conn.write_frame` or queue-to-send completion; capture activation bytes out.
   - Track phase from `BoundaryBatch.nt > 1 ? Prefill : Decode` (and/or meta/seq context). Track `kv_length` as `batch.pos + batch.nt` or head-provided context; `ContextBucketId::from_kv`.
   - Maintain per-worker rolling EWMA tracker keyed by `(phase,bucket)` in `ComputeState` or shared stats.
   - Update `WorkerStats` snapshot to include latest stage timing snapshot and EWMA.

2. **Executor timing hooks** (`src/net/executor.rs`, `src/net/cpu_executor.rs`, optionally gpu executor):
   - Extend `ExecutorStats` additively with `#[serde(default)]` fields: `last_input_wait_ms`, `last_compute_ms`, `last_memory_stall_ms`, `last_output_send_ms`? Careful: executor does not own net send; better worker-owned. Executor can report compute and memory stall best-effort.
   - Minimal: add `last_compute_ms` already exists as `last_step_ms`; map to compute. Add `last_memory_stall_ms` best-effort from allocator/mmap sampling deltas around step if cheap; otherwise 0 and document.
   - Do not break trait signatures. If needed, add optional method `fn stage_timing_hint(&self) -> Option<...> { None }`.

3. **Distributed runner/local head stage timing** (`src/distributed_runner.rs`):
   - Local rank 0 currently bypasses worker net stage; still capture compute/input/output equivalent where possible (input_wait minimal/local queue, output_send as remote submit/response wait?). Be careful not to distort metric; record as local stage sample with clear phase/bucket and owned_layers = local range len.
   - Capture request phase: prefill for `prefill_tokens` path / nt>1, decode for `step_token`/spec verify batches as appropriate.

**Acceptance**: unit tests for context bucket mapping, effective_stage/ms_per_layer calculation, EWMA update, and phase separation.

### Slice 1B: Metrics propagation and stats exposure

**Files**: `src/net/protocol.rs`, `src/net/worker.rs`, `src/net/head.rs`, `src/net/telemetry.rs`, `src/serve_cmd.rs`, `src/net/config.rs`.

1. **Worker Metrics emission** (`src/net/worker.rs::send_metrics_frame`):
   - Populate new NodeMetrics fields from stage timing tracker snapshot (latest EWMA for active/recent phase-bucket, or best available). 
   - Keep `tokens_per_sec`/`avg_ms_per_layer` populated for compatibility: derive from EWMA effective ms_per_layer/tokens.
   - Include queue_depth/inflight as today.

2. **Head ingestion** (`src/net/head.rs`):
   - On `ControlMsg::Metrics`, store stage timing fields into `PeerStatsInner` (add fields) and `PeerSnapshot`.
   - Update `HeadStatsSnapshot::scheduler_samples()` to populate `tokens_per_sec`/`avg_ms_per_layer` from stage metrics when present; fill new stage fields.
   - Add `HeadStatsSnapshot` exposure for stage timing summary per peer.

3. **Serve/stats API exposure** (`src/serve_cmd.rs`, `src/serve.rs` or stats structs as needed):
   - Extend distributed `s.network` JSON with per-peer stage timing: `input_wait_ms, compute_ms, memory_stall_ms, output_send_ms, queue_wait_ms, effective_stage_ms, ms_per_layer, phase, context_bucket, kv_length`.
   - Include `would_move`/`scheduler_observation` when Phase 1 observe mode active.
   - Ensure `/api/stats` and any `/metrics` endpoint include these fields; if `/metrics` is Prometheus-style, add gauges/counters carefully (optional, low-risk).

4. **Protocol bump**: update `PROTOCOL_VERSION` to 6; update handshake/tests.

**Acceptance**: protocol round-trip tests; worker metrics test verifies non-zero compute/stage fields after activation; head stats snapshot includes stage fields.

### Slice 1C: "Would move" log-only mode

**Files**: `src/net/scheduler.rs`, `src/distributed_runner.rs`, `src/net/config.rs`.

1. Add balancing mode `Observe`:
   - Scheduler evaluates bottleneck using effective stage ms_per_layer EWMA by selected phase/bucket.
   - Computes candidate adjacent move(s) as in Phase 2 logic but does **not** apply.
   - Records decision observation: bottleneck node, victim/target, predicted improvement, reason, blocked-by constraints.
   - `SchedulerDecision.has_changes()` remains false in Observe mode unless explicitly representing "would change"; better add `would_move: bool` and keep `plan.moves` empty for safety.

2. `distributed_runner.rs`:
   - On observe decision, log `distributed scheduler would_move: ...` with structured fields; write into `network_stats.scheduler_observation`.
   - No `apply_assignments`/local reload.

3. Logs exposed in head stats/network snapshot.

**Acceptance**: scheduler unit test produces would-move observation without mutating assignments; distributed runner test/integration harness (if present) or module test confirms no apply.

## Phase 2 — Conservative Auto-Balancing (must-have)

### Slice 2A: Bottleneck scoring and adjacent move candidate generation

**Files**: `src/net/scheduler.rs`, `src/net/partition.rs` (only if needed).

1. **Scoring input**: use EWMA `stage_ms_per_layer`/`effective_stage_ms` for selected phase/bucket. Fallback order: same phase+bucket -> same phase any bucket -> legacy `avg_ms_per_layer`/tokens_per_sec heuristic. Missing data => no move (fail closed).

2. **Bottleneck selection**:
   - Identify stage with highest EWMA effective_stage_ms (or ms_per_layer normalized; be consistent - use effective_stage_ms for objective, ms_per_layer for per-layer move estimation).
   - Ignore nodes with insufficient samples/configured min samples.

3. **Candidate generation**:
   - Only adjacent boundary neighbors in contiguous pipeline.
   - Move `max_move_layers_per_step` (default 1) from bottleneck to faster adjacent neighbor.
   - Generate at most two candidates (left/right neighbor) per evaluation; pick best predicted improvement.
   - Preserve contiguity and PLE constraints via `partition::validate_ple_assignment` / dry-run target construction.

4. **Prediction**:
   - Use current EWMA ms_per_layer for donor/receiver and layer counts to estimate new max stage time.
   - Include simple move cost penalty from `estimate_move_cost`/activation transfer assumptions; since request-boundary reload/recompute is used, cost is mostly reload/churn penalty, not KV transfer.
   - Require predicted improvement > `min_improvement_pct`.

**Acceptance**: unit tests for bottleneck selection, adjacent-only candidates, PLE-blocked candidate rejection, improvement threshold.

### Slice 2B: Cooldown, hysteresis, revert-on-regression

**Files**: `src/net/scheduler.rs`, `src/distributed_runner.rs`, `src/net/config.rs`.

1. **Cooldown/hysteresis**:
   - Reuse existing `rebalance_cooldown_ms` as minimum interval between applied moves.
   - Add hysteresis: do not reverse a recent move unless predicted improvement exceeds `min_improvement_pct + hysteresis_pct` or safety pressure requires.
   - Track last move metadata in `Scheduler` state: timestamp, moved boundary, direction, before/after scores, phase/bucket.

2. **Revert-on-regression**:
   - After an applied move, record baseline objective window. Over next `regression_window` evaluations in same phase/bucket, if objective worsens beyond threshold or fails to improve, plan a revert move (single adjacent step back) at next request boundary.
   - Revert uses same safety checks and fail-closed behavior. Limit revert attempts to avoid oscillation.

3. **Mode/config gating**:
   - `Disabled`: no observe, no apply.
   - `Observe`: log would-move only.
   - `Conservative`: apply only when all gates pass.

**Acceptance**: unit tests for cooldown blocks move, hysteresis prevents flip-flop, regression triggers revert plan.

### Slice 2C: Safe apply path and correctness preservation

**Files**: `src/distributed_runner.rs`, `src/net/head.rs`, `src/net/worker.rs`, `src/net/partition.rs`.

1. **Request-boundary apply** (existing path): keep `DistributedRunner::evaluate_scheduler_boundary()` at `begin()` before local reset; `apply_scheduler_decision()` uses local reload factory and `HeadRuntime::apply_assignments()`.
2. **Phase 2 guardrails**:
   - Only apply when no active requests/pending adds (head already enforces). 
   - Reject moves if target violates PLE, contiguity, membership, rank invariants (already mostly enforced; extend for phase-aware observation).
   - Do not apply during in-flight speculative MTP verification beyond request boundary; boundary evaluation is at begin, which is safe. Add assertion/comment/tests around MTP rollback state being clear at boundary.
3. **Decode-first / phase separation**:
   - Default `phase_mode=DecodeOnly`: collect/score decode samples; ignore prefill for move decisions in Phase 2. Still observe prefill metrics.
   - Optional `Separate` mode allowed if simple: maintain separate EWMA and only move on phase currently active with enough samples; never mix prefill/decode in same objective comparison.
4. **MTP/rollback correctness**:
   - No change to rollback protocol semantics. Ensure rebalance does not happen while rollback snapshot active; request boundary begin path clears/resets appropriately.
   - Add tests for rebalance decision blocked/not applied when active request exists (already covered) and MTP speculative state unaffected across boundary.

**Acceptance**: existing MTP/spec tests pass; new unit/module tests confirm no apply when active requests; decode-only mode ignores prefill samples for actuation.

## Phase 3 — Scoped Follow-ups (optional/deferred, low-risk only)

Clearly mark as **optional/deferred** unless trivial and safe. Do not destabilize MVP.

| Item | Scope | Risk | Recommendation |
|---|---:|---:|---|
| Preflight microbench for auto-discovery initial weights | Add small startup benchmark command/path; feed into `NodePartitionSpec.weight`/bootstrap hints | Medium (startup latency, platform variance) | **Deferred**. Design hook only: allow `NodeCapabilities.cpu_throughput_hint/gpu_throughput_hint` to be populated by preflight later; document manual hint config. |
| Memory-aware admission/capacity control | Use stage memory_stall/mmap/io signals to reduce inflight/capacity and influence admission | Medium (throughput regression, interaction with existing queue) | **Optional, low-risk subset only**: expose admission hints/capacity scale in scheduler decision and stats; no hard admission rejection change in MVP unless already supported. Defer enforcement. |
| MTP-aware cost | Include draft acceptance/rollback overhead in move cost/objective | Medium/High (needs reliable counters) | **Deferred**. Add telemetry fields/placeholders for acceptance rate and rollback overhead; do not use in decision until validated. |

If Phase 3 work is attempted, gate behind config flags default off.

## File / Symbol Change Map

| File | Planned changes |
|---|---|
| `src/net/telemetry.rs` | Add `StagePhase`, `ContextBucketId`, `StageTimingSample`, `StageTimingEwma/Tracker/Snapshot`, EWMA helpers, normalization/bucketing tests. |
| `src/net/protocol.rs` | Bump `PROTOCOL_VERSION` to 6; extend `NodeMetrics` with stage timing fields (serde default); keep existing fields populated; update round-trip/version tests. |
| `src/net/worker.rs` | Instrument rx queue wait, compute, memory stall best-effort, output send; maintain stage timing tracker; enrich `WorkerStatsSnapshot`; populate Metrics in `send_metrics_frame`; add unit tests for timing capture/bucketing. |
| `src/net/head.rs` | Extend `PeerStatsInner/PeerSnapshot/HeadStatsSnapshot` with stage timing fields; ingest new Metrics fields in `handle_peer_control`; update `scheduler_samples()` to map new fields; expose observation/would-move in stats. |
| `src/net/scheduler.rs` | Extend `SchedulerNodeSample`, `SchedulerDecision`, triggers/observation; add observe/conservative balancing mode, bottleneck scoring by effective_stage_time, adjacent candidate generation, improvement threshold, cooldown/hysteresis, revert-on-regression, decode-first/phase separation; unit tests. |
| `src/net/config.rs` | Extend `SchedulerConfig` with balancing knobs and validation/defaults; serde defaults/backcompat; config tests. |
| `src/net/partition.rs` | Reuse existing contiguous/PLE validation and rebalance planning; add helper(s) only if needed for adjacent single-step move generation / dry-run target validation. Keep `BetweenRequests` for applied moves. |
| `src/distributed_runner.rs` | Feed local stage timing sample into scheduler input; log would-move/applied/reverted decisions; include observation in `network_stats`; preserve request-boundary apply and MTP rollback safety. |
| `src/net/executor.rs` | Optional additive stats/hint fields only if needed; avoid trait signature break. |
| `src/net/cpu_executor.rs` | Optional compute/memory-stall hint plumbing; keep behavior unchanged. |
| `src/serve_cmd.rs` | Expose stage timing and scheduler observation in distributed network stats payload. |
| `docs/DISTRIBUTED_INFERENCE.md` | Document Phase 1 metrics, would-move logs, Phase 2 conservative auto-balancing config/limits, request-boundary only, decode-first default, protocol v6 compatibility note. |
| `docs/PIPELINE_BALANCING_PLAN.md` | No code changes required; optionally add implementation status note only if repo convention expects it (avoid churn). |

## Migration / Backcompat / Safety Notes

- **Protocol v5 -> v6**: intentional breaking wire change. All head/worker nodes in a cluster must run same build/protocol. Handshake/frame decode will fail fast on mismatch. Document upgrade procedure: stop all nodes, deploy, restart.
- **NodeMetrics new fields**: `#[serde(default)]` for Rust serde friendliness; still wire-breaking under bincode due version bump - acceptable with v6.
- **SchedulerConfig new fields**: all serde-defaulted; existing configs load without changes. Validation must accept defaults.
- **Stats/API JSON**: additive fields only; existing consumers should ignore unknown fields.
- **Scheduler behavior**: default mode should be safe (`Disabled` or `Observe`, decided in implementation; recommend `Observe` when scheduler enabled in distributed serve, `Disabled` otherwise) with explicit config override. Document default.
- **No KV migration**: `RebalanceStrategy::KvTransfer` remains planning-only metadata; applied moves use request-boundary reload/recompute path.
- **Rollback safety**: no mid-forward mutation; assignments applied only when idle. MTP speculative rollback remains supported through existing save/restore/clear.

## Risks & Rollback Considerations

- **Risk: metrics noise causes bad moves.** Mitigation: Observe mode first, EWMA smoothing, min samples, improvement threshold, cooldown/hysteresis, revert-on-regression, decode-first, fail closed on missing data.
- **Risk: protocol bump breaks mixed-version clusters.** Mitigation: explicit v6 bump, clear logs/docs, deploy-all-nodes requirement.
- **Risk: stage timing overhead/regression.** Mitigation: cheap monotonic timestamps/counters only; no allocation in hot path; sampling/EWMA update O(1).
- **Risk: incorrect attribution (local head vs remote worker).** Mitigation: define metric ownership clearly; local stage sample labeled local node/range; remote from worker metrics.
- **Risk: PLE/range safety regression.** Mitigation: reuse `validate_contiguous_assignments` and `validate_ple_assignment` on every target; add targeted tests.
- **Risk: MTP/spec rollback regression.** Mitigation: no changes to rollback protocol; boundary-only moves; run existing MTP/distributed tests.
- **Risk: oscillation/churn.** Mitigation: cooldown, hysteresis, small step size, adjacent-only, revert window, cap moves per evaluation.
- **Rollback strategy**: config gate `balancing_mode=disabled|observe`; revert commit(s) by feature slice; protocol v6 requires coordinated rollback of all nodes. Keep Phase 1 telemetry additive and low-risk to retain even if Phase 2 disabled.

## Testing & Verification Playbook

### Baseline acknowledgement

- `cargo test --locked --lib net::` currently has **6 pre-existing failures** (head/router cancel/backpressure related). Do not regress these areas; record same failures before/after.

### Unit tests (add/update)

- `src/net/telemetry.rs`: context bucket mapping, phase bucketing, effective_stage/ms_per_layer normalization, EWMA updates, missing/non-finite handling.
- `src/net/scheduler.rs`: bottleneck selection by effective stage, adjacent-only move generation, improvement threshold, cooldown, hysteresis, revert-on-regression, decode-only/phase separation, PLE-constrained candidate rejection, observe mode no-apply.
- `src/net/protocol.rs`: v6 header/version behavior, NodeMetrics stage fields round-trip/defaults.
- `src/net/worker.rs`: metrics include stage fields after simulated activation processing; queue wait/compute/send accounting sanity.
- `src/net/head.rs`: Metrics ingestion updates peer snapshot/scheduler sample; observation/would-move surfaced in stats.

### Targeted integration/module tests

- `src/net/head.rs` or `src/net/worker.rs` tests: two-node/three-node contiguous pipeline emits stage metrics and would-move observation without assignment change in Observe mode.
- Phase 2 apply test: with Conservative mode and controlled samples, adjacent move applied at request boundary only; no active requests; PLE constraints respected.
- Regression/revert test: injected worsening post-move metrics triggers revert candidate.

### Commands

Run in repo root:

```bash
cargo check --locked
cargo test --locked --lib net::telemetry
cargo test --locked --lib net::protocol
cargo test --locked --lib net::scheduler
cargo test --locked --lib net::worker
cargo test --locked --lib net::head
cargo test --locked --lib net::partition
# Full net suite (expect known 6 pre-existing failures; compare delta)
cargo test --locked --lib net::
```

If distributed runner tests exist/add module tests:

```bash
cargo test --locked distributed_runner
```

For docs-only follow-up, no runtime tests required beyond check if code untouched.

### Manual verification (operator/dev)

- Start 2-node cluster with `STRATA_NET_DEBUG=1`, `scheduler.balancing_mode=observe` (or equivalent). Confirm `/api/stats` shows `network.peers[].stage_timing`/effective metrics and `scheduler_observation.would_move`.
- Enable `conservative`, generate uneven load/slow link simulation if available; confirm single adjacent boundary move, request boundary only, no oscillation.
- Confirm MTP-enabled decode still passes rollback/spec path on rebalance boundary.

## Execution Slices (for code-executor)

### Slice A — Telemetry & protocol schema (low risk, no behavior change)
- **Scope**: `telemetry.rs` stage types/EWMA; `protocol.rs` v6 + NodeMetrics fields/defaults; config serde defaults for new scheduler fields.
- **Acceptance**: new unit tests pass; existing protocol tests updated; `cargo check --locked`.

### Slice B — Worker/head observability pipeline
- **Scope**: worker stage capture + metrics emission; head ingestion + stats/scheduler sample mapping; serve stats JSON exposure.
- **Acceptance**: metrics visible in snapshots/stats; no scheduler actuation; net tests delta unchanged except updated expectations.

### Slice C — Scheduler observe mode ("would move")
- **Scope**: scheduler observation decision, bottleneck scoring, decode-first phase bucketing, no-apply mode; runner logs/stats observation.
- **Acceptance**: observe decisions logged/exposed; assignments unchanged; unit tests for no-move invariants.

### Slice D — Conservative auto-balancing apply
- **Scope**: adjacent move selection, thresholds/cooldown/hysteresis/revert; request-boundary apply integration; PLE/contiguity/fail-closed guards.
- **Acceptance**: controlled unit tests show safe moves/reverts; no regressions in MTP/rollback tests; net baseline failure delta unchanged.

### Slice E — Docs and optional Phase 3 hooks (deferred by default)
- **Scope**: update `docs/DISTRIBUTED_INFERENCE.md`; add clearly marked Phase 3 hooks/flags without enabling risky behavior.
- **Acceptance**: docs accurate; no behavior change unless flags explicitly enabled.

## Docs Updates Needed

- `docs/DISTRIBUTED_INFERENCE.md`: add "Pipeline Balancing / Observability" section covering effective stage metric, phase/context buckets, new stats fields, `would_move` logs, balancing modes, request-boundary-only/conservative limits, PLE/contiguity constraints, protocol v6 same-build requirement, and Phase 3 deferred items.
- `README.md` or operator config docs only if they mention protocol v5 or scheduler behavior (check during implementation; avoid unnecessary churn).
- `docs/PIPELINE_BALANCING_PLAN.md`: leave as design source; optionally append implementation status in a separate doc/changelog if desired.

## Acceptance Criteria

- [ ] **AC1**: Effective stage metric is computed as `input_wait + compute + memory_stall + output_send`, with `ms_per_layer` normalization, phase (`prefill`/`decode`) and context-bucket EWMA tracking.
- [ ] **AC2**: Worker emits stage-timing metrics through protocol; head ingests and exposes them in peer stats/scheduler samples and `/api/stats` network payload.
- [ ] **AC3**: Observe mode logs/exposes "would move" decisions without mutating assignments.
- [ ] **AC4**: Conservative mode applies only small adjacent boundary moves at request boundary, with improvement threshold, cooldown, hysteresis, revert-on-regression, and PLE/contiguity/membership validation.
- [ ] **AC5**: Decode-first or phase-separated decision logic prevents comparing unlike prefill/decode samples for actuation.
- [ ] **AC6**: Rebalance remains request-boundary only; no mid-forward KV mutation; fail-closed on partial apply or unsafe target.
- [ ] **AC7**: MTP/spec rollback correctness preserved; no regression in existing rollback behavior.
- [ ] **AC8**: Protocol/config/stats migration is documented; SchedulerConfig additions are serde-defaulted; protocol v6 bump is explicit.
- [ ] **AC9**: Unit/module tests cover normalization, bottleneck selection, adjacent move generation, cooldown/hysteresis/revert, and observe-no-apply. Targeted net test commands run; 6 pre-existing net failures are unchanged or documented as baseline.
- [ ] **AC10**: `docs/DISTRIBUTED_INFERENCE.md` updated for operators; Phase 3 items clearly marked optional/deferred.
