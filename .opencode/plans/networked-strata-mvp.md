# Networked Strata — Dynamic Distributed Pipeline Inference Plan

## Context & Goals

### Goal
Implement distributed contiguous pipeline-parallel inference for RustingStrata across heterogeneous nodes (GPU, CPU-only, Termux/Android ARM64, low-power SBC), with **dynamic runtime load balancing/repartitioning** driven by live measurements. The system must run fast on a mixed 1GbE + WiFi cluster, support CPU-only nodes as first-class participants, remain portable enough to compile on Termux, and be extensible to multiple models. Cluster membership is **static during a run/startup session** (no dynamic node join/leave/add after start); adaptive balancing/repartitioning happens across that fixed node set.

### User/cluster constraints (explicit)
- Nodes (current target): high-end phone (Termux/Android, ~8GB RAM allocatable), weak SBC (~8GB RAM), decent server PC (Ryzen 7, 32GB DDR5), main PC (32GB DDR4 + RTX 3060 12GB), laptop (16GB + integrated GPU). Together enough for Qwen3-8B-Flash-Next-class models, potentially higher quant than Q2.
- Network: 1GbE mostly, laptop on WiFi. **Do not assume networking is fine**; optimize and adapt to RTT/bandwidth/jitter/loss.
- Main PC may be used interactively while serving; mmap'd weights can be squeezed out. Load balancing must react to memory pressure/residency, not assume static capacity.
- "Never precomputed" final partition: initial bootstrap partition is allowed only as bootstrap; scheduler must continuously adapt at safe boundaries.
- Termux compilation required eventually (low priority now, but dependency/build choices must not block it).
- Qwen38FN is not the only model; multi-model support must be designed in. Cluster expansion means adding machines via config changes before a new run, not dynamically during an active run.

### Scope
**In scope (required):**
- Distributed contiguous pipeline-parallel inference over 2+ heterogeneous nodes.
- **CPU-only distributed node support required**, including Termux/Android ARM64 and low-power SBC classes; 8GB RAM budget awareness.
- `CpuRangeExecutor` (or equivalent) for contiguous layer-range execution on CPU nodes.
- Dynamic runtime scheduler: continuous measurement of compute throughput, queue depth, network RTT/bandwidth/jitter/loss, memory pressure/mmap residency/page faults where observable; no fixed final precomputed partition.
- Safe-boundary repartition/reload: between requests always; decode-step boundary adaptation only with explicit KV/state strategy (transfer or recompute). No handwaved KV migration.
- Networking optimization as high priority: framing overhead, raw bytes/zero-copy where possible, buffer pooling, pipelining, backpressure, TCP tuning, WiFi-aware jitter handling, bandwidth estimation.
- Local model files/shards required on every node (MVP data-plane constraint); startup validation.
- Minimal HTTP streaming endpoint on head (`POST /v1/chat/completions`, SSE), compatible with existing serve semantics where practical.
- Multi-model config/protocol/design; static cluster membership per run (nodes declared in config/startup; no runtime join/leave/discovery required).

**Out of scope / deferred (explicit):**
- Remote weight paging/fetching over network (weights remain local files).
- Arbitrary non-contiguous placement/replicated stages (future optimization; contiguous ranges only initially).
- Full TLS/mTLS/auth hardening (document; LAN/trusted network assumption for now).
- Transparent live KV migration without boundary (unsafe/impractical).

## Codebase Facts (grounded)

- Single crate `rusting_strata` (bin `rustingstrata`), Rust 2024, no workspace (`Cargo.toml`).
- Current deps: `anyhow, memmap2, rayon, half, tokenizers, serde/serde_json, clap, cudarc, libloading, ash, ureq, image, base64`. No tokio/bytes/bincode/tracing/thiserror.
- Concurrency: `std::thread`, `std::sync::{mpsc, Mutex, RwLock, Arc, Condvar, atomic}`, `rayon`. Custom minimal HTTP/1.1 on `std::net` (`src/serve.rs`, `src/main.rs`).
- CLI dispatch in `src/main.rs` (`Cli/Cmd/Engine/Hosting`, clap derive). `Runner` enum (`src/main.rs:283`) abstracts `Cpu(&Model, State) | Gpu(Box<GpuModel>) | Slot(Client) | Own(...)` with `step/prefill/chat/chat_image/reset`.
- GPU contiguous split exists in-process: `GpuModel::load_split_margins` (`src/gpu_model.rs:639`) chains contiguous parts via `next`; `load_part(..., range, ...)` loads range; `pass()`/`rows_pass()` transfer boundary `x` (`hc_n*n_embd` f32), PLE `emb`, step/rope/mrope metadata through host buffers (`src/gpu_model.rs:1478,1512,3111`).
- CPU scalar reference exists: `Model`/`State` in `src/model.rs` run full-model `step()` token-by-token; `Engine::runner` returns `Runner::Cpu` when no GPU/cpu fallback (`src/main.rs:508,572`). **No contiguous range-partitioned CPU executor exists today.**
- KV cache: per-layer per-slot device buffers in `GpuModel`; slot/reset/save/stash/park/prompt-cache logic exists. CPU `State` holds recurrent/attn KV in memory.
- GGUF/weights mmapped via `memmap2` (`src/gguf.rs`, `src/weights.rs`); split shards supported.
- `ModelConfig` has ordered `layers: Vec<LayerKind>` and `n_layer` (`src/config.rs`); `OWN_ARCHS` have custom forward paths.
- Tests: `tests/*.rs`, many env-gated (`STRATA_MODEL`); CI builds release only.

## Key Decisions

### 1) CPU-only distributed support is required
- Implement `CpuRangeExecutor` as a required component. It executes a contiguous `[start,end)` layer range for main-engine architectures, owns per-request CPU KV/recurrent state for owned layers, and exposes the same boundary contract as GPU stages.
- **Design:** factor `Model` execution into range-capable forward over `&mut State` (or per-request partitioned state) rather than full-model `step()` only. Reuse existing tensor/ops/weights/mmapped GGUF path; avoid GPU backend dependency.
- **8GB node constraints:** enforce memory budgeting at startup and runtime. Support smaller `ctx`, quantized KV where already supported for CPU path if present, aggressive mmap advice (`madvise`/`MADV_RANDOM`/`MADV_SEQUENTIAL` where appropriate), and layer-count limits from scheduler. On Termux/Android, account for lower available RAM/headroom and no swap assumptions.
- **Termux/ARM64:** CPU executor must compile/run without CUDA/Vulkan/HIP. Gate GPU deps behind features/target checks where feasible; keep core net+cpu path pure Rust.

### 2) Dynamic runtime load balancing (never precomputed final partition)
- **Bootstrap partition:** computed at startup from static capabilities/model metadata to get first request running. It is explicitly provisional.
- **Continuous scheduler:** runs on head (and/or distributed control loop) using live telemetry windows (EWMA + percentile/jitter-aware). Inputs per node/link:
  - Compute: tokens/s or ms/layer for owned range, queue depth, executor stall time.
  - Memory: RSS/available RAM, mmap residency/page-fault/major-fault signals where observable (`/proc/self/statm`, `getrusage`, `mincore` sampling on Linux; best-effort fallback on Android/Termux), allocator pressure, weight reload time.
  - Network: RTT, RTT jitter, bandwidth estimate, loss/retransmit proxies (app-level pings/acks/timeouts), send/recv queue depth, frame latency.
- **No fixed final partition:** scheduler may change target assignment any time. Changes are applied only at safe boundaries.
- **Safe boundaries (explicit):**
  - **Between requests:** always safe. Preferred for major repartition, memory-pressure eviction, model reload, or recovery from degraded node performance. Cluster membership is fixed during the run; node failure is handled as degraded/unavailable within that fixed set, not dynamic replacement.
  - **Decode-step boundary (in-flight):** possible only at a drained pipeline barrier for a request (all ranks completed token `t`, no in-flight activations for that request). Applying repartition here requires per-owned-layer KV/state relocation strategy. Feasible strategies:
    - **KV transfer:** serialize and send KV/recurrent state for moved layers to new owner. High bandwidth/memory cost; feasible on 1GbE for small moves, risky on WiFi/8GB nodes. Must include checksums, versioning, and bounded size limits.
    - **Recompute/replay:** new owner rebuilds KV by replaying prompt + generated tokens up to boundary. CPU/GPU expensive but bandwidth-light; often better on WiFi or memory-squeezed nodes.
    - **Hybrid:** scheduler chooses transfer vs recompute by cost model (`bytes_to_move / bandwidth_est` vs `recompute_ms_est`).
  - **Mid-token/mid-forward:** not allowed. No mid-request mutation while activations/KV writes are in flight.
- **Mmap squeeze response:** when memory pressure/residency degrades, scheduler can shrink node's assigned layers, move layers away at safe boundary, trigger reload with smaller range, or reduce batch/ctx. On main PC, this is first-class.

### 3) Networking optimization (high priority)
- **Transport:** TCP with `TCP_NODELAY`, keepalive, tuned send/recv buffer sizes (configurable), non-blocking or blocking with dedicated IO threads. Avoid extra copies; use fixed header + raw payload slices.
- **Framing:** compact binary header, little-endian fixed fields; length-prefixed; one frame per activation/control message. Hard max frame. No serde for large tensor payloads.
- **Control encoding:** `bincode` v2 serde mode (maintained, pure Rust) for small control messages only.
- **Zero-copy/buffer pooling:** reuse frame buffers (`Vec<u8>` pool / slab) per connection; avoid allocating per token. Use `writev`-style batching where available via OS calls or coalesce into pooled buffer.
- **Pipelining:** allow multiple in-flight request/activation credits with explicit window/capacity; bounded queues (cap 1-2 default, configurable). Separate control priority from bulk activation where possible.
- **Backpressure:** credit/window-based flow control; sender blocks/drops scheduling when receiver queue saturated; head applies 503/admission control.
- **WiFi-aware behavior:** track RTT EWMA, jitter (variance/p95), packet-loss/timeout rate. Increase buffering conservatively, reduce pipeline depth/inflight credits on jitter spikes, prefer recompute over KV transfer on bad links, avoid aggressive retransmit storms at app layer.
- **Bandwidth/latency estimation:** periodic ping/pong frames with timestamps and payload sizes; passive throughput measurement from activation frames; maintain per-link cost model.
- **Compression:** off by default. Only enable if measured beneficial for payload and CPU budget; if used, choose pure-Rust implementation and gate behind feature/config. For f32 activations on 1GbE LAN, compression likely not worth CPU on SBC/phone.

### 4) Protocol/config designed for multi-model and static-run cluster membership
- Node/model identity includes model fingerprint (GGUF metadata hash/file hash + arch/layer count/n_embd/vocab/dtype), not just path.
- Cluster membership is static for the lifetime of a run: all nodes are declared in config/startup and validated at handshake. No runtime join/leave/add/discovery protocol required. Protocol schema should still be versioned/extensible for future evolution, but dynamic membership is out of scope.
- Config format (TOML/JSON/serde) describes fixed nodes, capabilities, addresses, models, scheduler policy, and limits. No hardcoded qwen4exp assumptions.

### 5) Termux/portability (low priority, real constraint)
- Keep net/control/scheduler/core CPU path pure Rust. Avoid new C-heavy deps.
- Gate CUDA/Vulkan/HIP/platform-specific code with existing backend patterns/features/target cfg.
- Avoid `tokio` runtime requirement; std networking works on Termux. Be careful with mmap/madvise/procfs availability on Android - provide fallbacks.
- Document Termux build command/deps and known limitations (no GPU backend, limited RAM, process limits).

### 6) PLE/engram table is node-local optional (required)
- **Constraint:** PLE/engram table data may be absent on low-storage nodes (e.g., phone). Nodes lacking the table must never be assigned PLE-dependent math/layers/ranges.
- **Capability advertisement:** config and handshake include explicit PLE capability (`has_ple_table`, table fingerprint/size/hash as applicable). Scheduler/partitioner treats PLE-dependent layers as constrained to capable nodes only.
- **Boundary/state implications:** PLE embedding/input (`emb`) is generated on a PLE-capable node and transported in `BoundaryBatch` as already planned; downstream non-PLE layers can consume it without owning the table. PLE-stateful continuity (PLE ring/prev/history) must remain on nodes that own PLE-dependent ranges; repartition must not split PLE-stateful sequences across incapable nodes. If no capable node can host required PLE layers within memory/budget, startup/request fails with a clear error.
- **Scheduler impact:** partition feasibility includes PLE capability; dynamic rebalancing may move only eligible layers to eligible nodes, preserving contiguous-range invariants where possible or using constrained contiguous segmentation rules (explicitly validated).

## Phased Steps / File-Level Work Items

### Phase 0 — Baseline inventory and design spikes
**Files:** this plan; read-only code inspection.
1. Inventory CPU full-model path (`src/model.rs`, `src/main.rs` Runner::Cpu), GpuModel split boundary (`src/gpu_model.rs` pass/rows_pass), serve flow, GGUF/weights mmap.
2. Spike boundary state schema and KV/recurrent state serialization cost model.
3. Spike Termux build constraints: identify C deps/features and cfg gates needed.

### Phase 1 — Protocol, config, telemetry primitives
**New files:**
- `src/net/mod.rs`
- `src/net/protocol.rs` — versioned frame header, control messages, activation frame, ping/pong/metrics, cancel/error, model/session IDs.
- `src/net/config.rs` — cluster/node/model/scheduler config; serde TOML/JSON.
- `src/net/telemetry.rs` — EWMA, jitter/p95, bandwidth estimator, memory pressure sampler, per-link/per-node stats.

**Modified files:** `src/lib.rs`, `Cargo.toml`.
**Deps:** add `bincode = { version = "2", features = ["serde"] }` only; avoid `bytes` unless proven needed; no tokio/axum/compression C deps by default.

**Work items:**
- Fixed compact frame header: magic/version/kind/flags/request_id/seq/len/checksum optional.
- Activation payload raw bytes (f16/f32), no serde.
- Control payload bincode v2 serde.
- Config supports multiple models, node classes, memory budgets, network hints, scheduler thresholds, and node capabilities (including PLE/engram table presence).

### Phase 2 — Range executor abstraction (GPU + required CPU)
**New files:**
- `src/net/executor.rs` — `StageExecutor` trait/enum: load range, begin request, import boundary, run prefill/decode step, export boundary/logits, snapshot/move/replay state, cancel/reset, stats.
- `src/net/cpu_executor.rs` — required CPU contiguous range executor.
- `src/net/gpu_executor.rs` — wrapper over GpuModel range part.

**Modified files:**
- `src/model.rs` — factor range execution: run layers `[start,end)` over request state, expose hidden boundary (`x`, emb, pos/rope metadata) at range end; support per-request owned-layer KV/recurrent state.
- `src/gpu_model.rs` — extract boundary import/export from `pass/rows_pass` without requiring in-process `next`; add APIs for range-only execution and state snapshot/restore for safe-boundary moves.
- `src/main.rs` — Runner/engine wiring hooks as needed.

**Work items:**
- Define `BoundaryBatch` explicitly: `request_id, seq, nt, pos, rope_offset, mrope, x(f32 bytes), emb(optional), layer_end, flags`.
- CPU executor must support 8GB-class nodes: memory cap checks, configurable ctx, mmap-friendly access, no GPU deps.
- State snapshot format for owned layers: versioned, checksummed, includes KV/recurrent/conv/scratch needed; size estimator used by scheduler.

### Phase 3 — Transport, worker runtime, and networking optimization
**New files:**
- `src/net/transport.rs` — TCP accept/connect, frame IO, buffer pool, ping/pong, TCP tuning options.
- `src/net/worker.rs` — Rx/Compute/Tx bounded 3-task pipeline, request state table, cancellation, telemetry.
- `src/net/head.rs` — peer management, request routing, response assembly, admission control.

**Modified files:** `src/main.rs`, `src/serve.rs` (as needed).

**Work items:**
- Bounded sync channels/queues per stage; credit-based flow control.
- Dedicated IO threads; compute thread owns executor (non-Send GPU/backend constraints respected).
- Buffer pool for frame bodies; coalesce small writes; avoid per-token heap churn.
- TCP_NODELAY, keepalive, configurable SO_RCVBUF/SO_SNDBUF.
- Ping/pong for RTT/jitter/bandwidth; passive throughput sampling.
- WiFi-aware inflight window reduction and timeout/backoff policy.

### Phase 4 — Dynamic scheduler and safe repartition
**New files:**
- `src/net/scheduler.rs` — cost model, assignment optimizer, boundary planner, repartition executor.
- `src/net/partition.rs` — contiguous range validation, bootstrap partition, incremental rebalance.

**Work items:**
- Bootstrap contiguous assignment from measured capabilities, including PLE/engram capability constraints.
- Continuous telemetry ingest; compute target assignments on interval; never assign PLE-dependent math/layers/ranges to nodes lacking the required table.
- Apply between requests by default.
- In-flight decode-step repartition: drain request to barrier, evaluate KV transfer vs recompute, execute move, resume. If cost/risk too high, defer to next request.
- Memory-pressure trigger: if node residency/faults/RSS indicate squeeze, reduce owned range or evict/reload.
- Network trigger: if WiFi jitter/loss spikes, reduce inflight, shift load away, avoid large KV transfers.

### Phase 5 — Head/serve integration and generation path
**Modified files:** `src/main.rs`, `src/serve.rs`, `src/net/head.rs`.
**Work items:**
- Add distributed runner/adapter compatible with serve chat flow. Preserve SSE keepalives, streaming chunks, cancel, finish reasons.
- Head tokenizes/templates/samples; distributed pipeline executes prefill/decode across stages.
- Initial MVP implementation may limit parallel slots in distributed mode; document clearly. Design for future multi-request scheduling.
- Multi-model selection by request/model name; cluster can host/load configured models (one active per node-range set initially, extensible).

### Phase 6 — Observability, resilience, Termux packaging checks
**New/modified:** `src/net/metrics.rs` or telemetry integration, docs/readme notes.
**Work items:**
- Expose per-node/link stats: EMA latency, jitter, bandwidth, queue depth, bytes, errors, memory pressure, current range, repartition events.
- Structured logs include request_id, model_id, generation/epoch.
- Fault handling: node timeout/disconnect -> mark degraded, reroute at safe boundary; no silent corruption.
- Termux build check target/doc: `cargo build --release --no-default-features` or target-specific feature set; document Android/procfs/mmap fallbacks.

## Networking Optimization Checklist (implementation-level)
- [ ] TCP_NODELAY enabled on all data/control sockets.
- [ ] Configurable SO_SNDBUF/SO_RCVBUF; sane defaults for 1GbE and WiFi.
- [ ] Fixed-size binary frame header; no serde on activation payload.
- [ ] Buffer pool/slab for frame encode/decode; no per-token alloc in hot path.
- [ ] Bounded inflight credit window per link; adaptive on RTT/jitter/loss.
- [ ] Pipelined decode steps where safe; preserve request/seq ordering.
- [ ] Separate control priority (cancel/heartbeat/error) from bulk activation queue.
- [ ] Passive bandwidth sampling + active ping/pong RTT/jitter measurement.
- [ ] Optional compression disabled by default; only pure-Rust and measured-beneficial.
- [ ] Large activation frames coalesced/min-copy; checksum optional/configurable on LAN.

### Performance implementation constraint
- Prefer code patterns that auto-vectorize in hot CPU, networking, and buffer paths where practical (simple loops, contiguous slices, clear aliasing/bounds, minimal branches in inner loops). During performance work, verify generated code with `cargo asm` when available (fallback: `cargo-asm` or `rustc --emit asm`) on representative targets/paths.

## Risks / Rollback Considerations

1. **CPU range executor complexity (High):** `Model::step` is full-model today; factoring range execution and per-request owned-layer state is invasive. *Mitigation:* build narrow range API with golden tests against full-model CPU output.
2. **Dynamic repartition with KV (High):** mid-request moves are expensive/risky. *Mitigation:* only drained decode-step barriers; cost-model choose KV transfer vs recompute; default to between-request moves; never mid-forward.
3. **WiFi jitter/loss (High):** laptop on WiFi can stall pipeline. *Mitigation:* adaptive inflight window, jitter-aware scheduling, recompute-over-transfer preference, admission control.
4. **Mmap squeeze on main PC (High):** interactive use evicts weights, causing latency spikes/page faults. *Mitigation:* memory-pressure telemetry, dynamic range shrink/move, reload throttling, explicit node capacity downgrade.
5. **8GB Termux/SBC memory pressure (High):** limited RAM for weights+KV+buffers. *Mitigation:* strict memory budget, small ctx/defaults, buffer pool caps, scheduler avoids over-assigning.
6. **Termux portability (Medium):** GPU deps/procfs/madvise differences. *Mitigation:* feature-gate GPU backends, pure-Rust net/core, best-effort telemetry fallbacks, CI/job note for termux target build.
7. **Correctness drift across heterogeneous executors (Medium):** CPU/GPU numeric differences. *Mitigation:* tolerance-aware golden tests, same model/quant/dtype constraints, explicit unsupported combinations.
8. **Protocol/version churn (Medium):** multi-model evolution and future extensibility. *Mitigation:* versioned extensible schema, capability negotiation; keep runtime membership static to reduce complexity.
9. **PLE/engram capability routing (Medium/High):** PLE-dependent layers/state cannot be placed on nodes lacking the table; this constrains contiguous partitioning and rebalancing. *Mitigation:* explicit capability advertisement, feasibility checks, clear startup errors, and PLE-state continuity rules in scheduler/partitioner.
10. **Rollback:** additive `src/net/*`, feature-gated CLI/network mode; default single-node behavior unchanged when network mode disabled.

## Testing & Verification Playbook

### Unit tests
- Protocol framing encode/decode, max frame, checksum, version mismatch, unknown flags.
- Partition validation/rebalance: contiguous coverage, no gaps/overlaps, incremental move planning.
- Scheduler cost model: prefers recompute on constrained WiFi link; prefers transfer on fast 1GbE when KV small; reacts to memory pressure.
- Telemetry: EWMA/jitter/bandwidth estimator stability.

### CPU range executor correctness (required)
- Golden test: full-model CPU `Model` output/logits vs `CpuRangeExecutor` split across 2+ ranges in-process for deterministic greedy decode (small/env-gated model).
- State snapshot/replay test: checkpoint at token boundary, move range, resume, same tokens.

### Network/integration tests
- Two-process loopback TCP worker+head smoke: streaming and non-streaming `/v1/chat/completions`.
- Induced jitter/loss/delay test (Linux netem where available): scheduler reduces inflight and keeps correctness.
- Memory-pressure simulation: cap node budget / mock pressure signal -> repartition at safe boundary.
- Cancel/disconnect propagation: no leaked request state.

### Portability/build checks
- `cargo build --release --locked` (host).
- `cargo test --locked`.
- CPU-only build path with GPU features minimized/gated (document exact command/feature set).
- Termux/Android target compile check (low-priority CI/manual): `cargo check --target aarch64-linux-android` or Termux-native build instructions; no cudarc/ash/vulkan required in CPU-only mode.

### Performance verification
- Measure tokens/s, p50/p95 token latency, prefill time, per-link bandwidth/RTT/jitter.
- Compare static bootstrap vs dynamic scheduler under synthetic memory pressure and WiFi jitter.
- Verify no per-token allocation regression in hot path (profiling/alloc counters where possible).
- Inspect hot-path vectorization with `cargo asm` when available (fallback: `cargo-asm` or `rustc --emit asm`) for CPU/network/buffer kernels.

## Acceptance Criteria

- [ ] Distributed contiguous pipeline inference runs across 2+ nodes with local model files on every node; supports heterogeneous GPU and CPU-only nodes.
- [ ] **CPU-only distributed node support is implemented**: `CpuRangeExecutor` (or equivalent) executes contiguous layer ranges correctly and participates in pipeline; 8GB-class node limits are enforced.
- [ ] Termux/Android ARM64 portability constraints are addressed: CPU-only/network path builds without GPU/C-heavy deps; Termux build limitations/fallbacks documented.
- [ ] Dynamic runtime scheduler continuously ingests compute/network/memory telemetry and adapts assignments; no fixed precomputed final partition is assumed.
- [ ] Repartition occurs only at safe boundaries: between requests always; in-flight decode-step moves only at drained barriers with explicit KV transfer or recompute strategy (no mid-forward mutation).
- [ ] Memory pressure/mmap squeeze signals influence scheduling/repartition/reload decisions; main-PC interactive-use degradation is handled safely.
- [ ] Networking stack is optimized for mixed 1GbE/WiFi: TCP tuning, raw-byte activation payloads, buffer pooling, bounded pipelining/backpressure, RTT/jitter/bandwidth estimation, WiFi-aware adaptation.
- [ ] Protocol/config supports multiple models and static-run cluster membership (model IDs/fingerprints, fixed node set declared at startup/config; no runtime join/leave required).
- [ ] PLE/engram table is node-local optional: nodes advertise PLE capability, and scheduler/partitioner never assign PLE-dependent math/layers/ranges to nodes without the required table; PLE `emb`/state continuity is preserved safely.
- [ ] Head provides SSE `/v1/chat/completions` compatible with existing serve behavior for supported options; cancellation propagates cleanly.
- [ ] Existing single-node CPU/GPU behavior remains functional when network mode is disabled.
- [ ] Tests cover protocol/partition/scheduler correctness, CPU range executor golden parity, and env-gated distributed smoke/perf sanity checks.

## Open Questions for Orchestrator

1. **KV move strategy default:** allow in-flight decode-step repartition in first implementation, or ship request-boundary-only dynamic balancing first with decode-step moves as phase 2? (Both satisfy "never precomputed" if scheduler continuously reassigns before next request/checkpoint; need product/complexity tradeoff.)
2. **Memory telemetry on Android/Termux:** which signals are reliably available without root? (`/proc`, `getrusage`, `mincore` may vary). Accept best-effort + static budget fallback?
3. **Model scope:** main-engine architectures only first, or include any `OWN_ARCHS`? CPU range executor and boundary semantics are easier for main-engine/GpuModel-compatible models.
4. **Cluster membership (resolved by user):** static during a run/startup session - no dynamic node add/join/leave after start. Use static config/bootstrap validation; dynamic adaptation applies only to balancing/partitioning across the fixed node set.
5. **Quantization/KV format on CPU nodes:** which existing CPU KV/weight formats are acceptable on 8GB nodes for Qwen3-8B-Flash-Next? Need model-specific memory budget validation.
