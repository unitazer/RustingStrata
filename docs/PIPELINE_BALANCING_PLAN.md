# Pipeline Balancing Plan

## Goal

Balance distributed contiguous-pipeline inference by minimizing end-to-end bottleneck latency, not by maximizing raw compute utilization on every node.

Target behavior:

- No machine should sit idle because upstream/downstream networking is slow.
- Layer boundaries should shift away from slow stages toward faster neighbors.
- Rebalancing should be continuous, conservative, and safe at request boundaries.
- Metrics should account for KV-cache/context-induced slowdown instead of comparing unlike requests.

## Core Metric

Use **effective stage time** per token, measured separately for `prefill` and `decode`, bucketed by context length.

```text
effective_stage_time =
  input_wait        # waiting for upstream activation/boundary
+ compute_time      # executor/model compute
+ memory_stall_time # mmap/page faults, allocator pressure, KV pressure
+ output_send_time  # serialization + network send / downstream backpressure
```

Normalized form:

```text
ms_per_layer = effective_stage_time / owned_layers
```

Pipeline objective:

```text
minimize max(effective_stage_time_stage_i)
approx maximize tokens/sec
```

Secondary objective: minimize rebalance churn and move cost.

## Why This Metric

- Includes hardware and networking in one decision metric.
- Makes "idle due to networking" visible as `input_wait`/`output_send_time`.
- Avoids moving work to a node that has fast compute but poor link/memory behavior.
- Fits contiguous pipeline balancing: throughput is limited by the slowest stage.

## Measurement Plan

### Telemetry to collect

Per node/stage, per request phase (`prefill`/`decode`), per context bucket:

- `input_wait_ms`
- `compute_ms`
- `memory_stall_ms` / mmap major faults / residency ratio / IO stall ratio
- `output_send_ms`
- `queue_wait_ms`
- `activation_bytes_in/out`
- `tokens_processed`
- `owned_layers`
- `kv_length` / context bucket
- `request_id`, `seq`, `boundary_id` where useful

Per link:

- RTT EWMA, jitter
- bandwidth estimate
- loss/timeout/error counts
- activation payload transfer time

### Normalization

Do not compare raw timings across different context sizes directly.

- Bucket by phase: `prefill`, `decode`.
- Bucket by KV/context length, e.g. `0-4k`, `4k-16k`, `16k-32k`, `32k+` (tunable).
- Use EWMA over recent like-for-like samples.
- Optionally fit:

```text
stage_time ~= base_ms_per_layer * layers
            + kv_ms_per_token * context_tokens
            + transfer_ms_per_byte * activation_bytes
            + stall_ms
```

The simple EWMA of normalized effective stage time is the MVP; fitted model can come later.

## Balancing Algorithm

### MVP: bottleneck hill-climb

1. **Sample** effective stage metrics at request boundaries.
2. **Identify bottleneck** stage with highest EWMA `effective_stage_time` in the active phase/bucket.
3. **Candidate move**: shift a small contiguous layer chunk from bottleneck stage to an adjacent faster stage.
   - Move size: 1 layer or small configured step.
   - Only adjacent boundaries, preserving contiguous pipeline.
4. **Estimate improvement** using recent `ms_per_layer` and boundary transfer cost.
5. **Apply at safe boundary** (request boundary only). No mid-forward KV mutation.
6. **Evaluate** over a window. Keep if objective improves by threshold; otherwise revert.
7. **Cooldown/hysteresis** to prevent oscillation.

### Decision rules

- Move only if predicted improvement > `min_improvement_pct`.
- Do not move if cooldown active, unless hard memory pressure/safety requires it.
- Do not move PLE-required layers to non-PLE-capable nodes.
- Respect memory budgets and max layer caps.
- Prefer recompute/reload strategy at request boundary; KV transfer only when explicitly supported and safe.

## Constraints

- Contiguous layer ranges only.
- Static cluster membership during run, unless auto-discovery add flow is explicitly safe.
- Request-boundary repartition only; no mid-forward KV mutation.
- PLE locality/capability constraints must hold.
- CPU-only nodes and mmap/SSD-backed nodes are supported; memory stall must be first-class.
- Distributed MTP rollback/spec correctness must not be compromised by rebalance.

## Code Touchpoints

- `src/net/scheduler.rs`: metric evaluation, bottleneck detection, move selection, cooldown/hysteresis.
- `src/net/partition.rs`: contiguous rebalance planning, cost model, PLE-safe moves.
- `src/net/head.rs`: link telemetry, per-peer stats, scheduler samples, assignment apply.
- `src/net/worker.rs`: stage timing, queue wait, memory/IO stall reporting.
- `src/net/transport.rs`: transfer timing, bytes, RTT/bandwidth/loss stats.
- `src/distributed_runner.rs`: request-boundary evaluation/apply, prefill/decode phase tagging, rollback-safe behavior.
- `src/serve_cmd.rs`: auto-discovery initial placement, stats/API exposure.
- `docs/DISTRIBUTED_INFERENCE.md`: operator-facing behavior and limitations.

## Rollout

### Phase 1: Observability

- Add stage timing breakdown and context/phase buckets.
- Expose metrics in head stats/API/logs.
- No automatic moves yet; log "would move" decisions.

### Phase 2: Conservative auto-balancing

- Enable small adjacent boundary moves at request boundary.
- Require improvement threshold + cooldown + revert-on-regression.
- Limit to decode phase first, or treat prefill/decode separately.

### Phase 3: Smarter placement

- Use preflight microbench for auto-discovery initial weights.
- Add memory-aware admission/capacity control.
- Add MTP-aware cost (draft acceptance/rollback overhead).

## Validation

- Unit tests: metric normalization, bottleneck selection, contiguous/PLE-safe move generation, cooldown/hysteresis.
- Integration tests: two-node heterogeneous CPU, slow-link simulation, mmap pressure, PLE range constraints.
- Benchmarks: tokens/s, p50/p99 latency, stage idle/wait time, rebalance churn, rollback rate.
- Acceptance: balancing improves or does not regress throughput/latency versus static assignment on heterogeneous setups; no correctness regressions in MTP/auto-discovery.

## Non-goals (for this plan)

- Perfect global optimal placement.
- Mid-forward KV migration.
- Arbitrary non-contiguous layer sharding.
- Solving all network topology/path optimization problems in MVP.
