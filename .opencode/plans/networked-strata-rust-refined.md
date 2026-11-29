# Refined Architecture: Networked Strata (Rust)

## Design Principles

- **Pure Rust, minimal deps**: prefer std/tokio/small crates over heavy frameworks or C bindings.
- **Contiguous pipeline parallelism**: split layers into contiguous ranges across nodes. Simple, predictable, LAN-friendly.
- **Static-first, dynamic-later**: get a correct static partition running before adding repartition/straggler migration.
- **No mid-generation state migration in MVP**: KV cache stays local to the layer owner; repartition only between requests.

## Key Changes from the Draft

| Draft | Problem | Refined |
|---|---|---|
| `axum`/`actix-web` for one endpoint | Framework overhead for a single API | Minimal HTTP/1.1 on `tokio` (or thin `hyper` server); implement only needed routes/SSE |
| `good_lp` + HiGHS | Heavy dependency, C backend, overkill for 1D contiguous partition | Deterministic partitioner: binary search on max stage cost + contiguous feasibility check; optional `microlp` only if constraints become truly linear/complex |
| `rkyv` for control messages | Extra complexity/unsafe surface for small metadata | `postcard` or `bincode` for control frames; activations as raw bytes |
| `crossbeam` + tokio mix | Unnecessary channel/runtime split | Tokio-only: `tokio::sync::mpsc`, `tokio::sync::watch`, `Bytes` |
| `Vec<(NodeId, LayerRange)>` / arbitrary assignments | Harder invariants | One contiguous `LayerRange` per node, ordered by pipeline rank |
| `WeightRequest` over network | Adds data plane complexity, cache invalidation, latency | Require model files/shards available locally on all nodes; optional remote fetch is a later feature |
| Mid-generation repartition on straggler | Flush KV/reload mmap breaks in-flight generation | Detect stragglers, record metrics, repartition only at safe boundaries (between requests) |
| No request IDs/backpressure/errors | Fragile in real network | Explicit request/session IDs, bounded queues, error/cancel messages, heartbeat/versioning |

## 1. Wire Protocol

- **Transport**: `tokio::net::TcpStream`, `TCP_NODELAY`, keepalive.
- **Framing**: length-prefixed frames: `[u32_le len][u8; len]`. Hard max frame size.
- **Encoding**: small control envelope via `postcard`/`bincode`; tensor payload as raw bytes. Avoid deserializing large tensors through serde.

```rust
pub struct Frame {
    pub header: MessageHeader,
    pub payload: Bytes, // empty or raw tensor bytes
}

pub enum MessageHeader {
    // Control
    Hello { proto: u16, node_id: NodeId, caps: NodeCaps },
    HelloAck { proto: u16, node_id: NodeId },
    Partition { generation: u64, assignments: Vec<Assignment> }, // contiguous, ordered
    Heartbeat { unix_ms: u64 },
    Metrics { node_id: NodeId, ema_ms: u32, queue_depth: u32, vram_free_mb: u32 },
    Cancel { request_id: RequestId },
    Error { request_id: Option<RequestId>, code: ErrorCode, msg: String },

    // Data
    Activation {
        request_id: RequestId,
        seq: u32,              // token/step sequence
        layer_end: u32,        // last layer produced by sender
        shape: [u32; 3],       // [batch, seq, hidden]
        dtype: Dtype,          // F16/BF16 initially
        is_terminal: bool,     // reached final stage
    },
}

pub struct Assignment {
    pub node_id: NodeId,
    pub rank: u32,
    pub layers: std::ops::Range<u32>, // contiguous [start, end)
}
```

**Rules**:

- Protocol version in handshake; reject mismatches.
- `request_id` on all data-plane messages.
- Bounded read/write buffers; drop/close on oversized frame or decode error.
- No weight transfer in MVP.

## 2. Node Roles

### Head (Rank 0)

- Owns client-facing API and orchestration.
- Tokenizes prompt, runs local prefill for its assigned layers.
- Collects node capabilities/benchmarks, computes partition, broadcasts `Partition`.
- Streams final tokens back to client (SSE/chunked response).
- Tracks per-node EMA latency and queue depth; marks stragglers for *next* request.

### Workers (Rank 1..N)

- Headless pipeline stages.
- Load only assigned contiguous layer range from local model files (`mmap`).
- Keep KV cache only for assigned layers/request scope.
- Forward activations to next rank; final rank returns logits/activation to head.

**Invariant**: pipeline is a linear ordered chain by contiguous layer ranges covering `[0, total_layers)` with no gaps/overlaps.

## 3. Partitioning

Do not use a general LP solver for the common case. Contiguous pipeline partitioning is a 1D constrained partition problem.

**Input**: per-node `mem_mb`, `compute_tps_est` or `ms_per_layer`, network RTT/bandwidth estimate, `total_layers`, layer memory cost.

**Algorithm**:

1. Profile each node with a short local microbench (few layers, warmup excluded).
2. Normalize to `cost_per_layer` per node (or per layer block if nonuniform).
3. Binary search on target max stage latency `T`.
4. Feasibility check: greedily assign contiguous layers in pipeline order so each node's `compute + transfer_in + transfer_out <= T` and memory fits.
5. Pick minimal feasible `T`; return assignments.

```rust
fn partition(nodes: &[NodeSpec], layers: u32) -> Result<Vec<Assignment>, PartitionError>
```

**When to use `microlp`**: only if you later add non-contiguous placement, replicated stages, heterogeneous layer costs that break greedy feasibility, or multi-objective constraints. If used, isolate it behind the same `partition()` interface. Keep it pure Rust.

## 4. Async Pipeline (Per Worker)

Three async tasks, bounded channels, explicit backpressure. No unbounded queues.

```text
TCP Rx -> decode -> [mpsc(bound=N)] -> Compute -> [mpsc(bound=N)] -> encode/TCP Tx
```

- **Rx task**: reads frames, validates `request_id`/partition generation, pushes activation payloads.
- **Compute task**: owns model state for assigned range; runs `forward()`; emits output activation.
- **Tx task**: serializes header + raw bytes, writes to next node.
- **Buffering**: bounded channel capacity 1-2 gives natural double-buffering/backpressure. Use `Bytes`/buffer pool to avoid allocation churn.
- **Cancellation**: on `Cancel` or client disconnect, propagate downstream and clear per-request KV/buffers.

Avoid a separate "prefetch weight over network" path in MVP. Local `mmap` + OS page cache is enough; optionally call `madvise`/prefetch hints locally.

## 5. Memory & Data Flow

- **Network payload**: activation tensors only between adjacent pipeline stages.
- **Local only**: KV cache, weights, tokenizer state, sampling state.
- **Activation size**: `batch * seq * hidden * dtype_bytes`; for decode `seq=1`, so payload is small (KB-scale for typical hidden sizes). This makes TCP+LAN viable.
- **Weight policy**: every node has access to required model data locally before serving. Validate at startup.
- **KV policy**: request-affine KV stays on the node owning those layers for request lifetime. Repartition clears/rebuilds only at safe boundary.

## 6. Straggler Handling

Keep it simple and non-destructive:

- Track per-node EWMA of stage latency: `ema = a*sample + (1-a)*ema`.
- Track queue depth and timeout/error counts.
- If node exceeds threshold for `k` samples, mark **degraded**.
- **MVP response**: log/metrics; do not mutate in-flight requests.
- **Next-request response**: recompute partition excluding or down-weighting degraded node, only if remaining nodes have memory capacity.
- **Never** flush KV and reload mid-generation unless you explicitly implement checkpointed migration.

## 7. Minimal API / Integration

- **Head API**: `POST /v1/chat/completions` only as needed; SSE for streaming. No full web framework unless already justified.
- **Internal**: same wire protocol for all nodes; head is also rank 0 in pipeline.
- **Startup flow**: load config -> local model/range check -> Hello/HelloAck -> bench -> partition -> Partition broadcast -> ready.
- **Observability**: `tracing` + simple metrics (stage latency, queue depth, bytes sent, errors). No heavy metrics stack required initially.

## Suggested Crate Set

| Purpose | Crate | Why |
|---|---|---|
| Runtime | `tokio` | async TCP, tasks, timers, mpsc |
| Bytes/framing | `bytes` | efficient buffer handling |
| Control serialization | `postcard` or `bincode` | small, pure Rust |
| Partition solver (optional) | `microlp` | pure Rust, small; only if simple partitioner insufficient |
| CLI/config | `clap` + `serde`/toml | boring, adequate |
| Logging | `tracing` + `tracing-subscriber` | standard diagnostics |
| Error handling | `thiserror`/`anyhow` boundary | clean internal errors |

**Avoid by default**: web framework, HiGHS/good_lp, rkyv, crossbeam, gRPC, distributed KV/weight fetching.

## MVP Cut

1. **Static 2+ node contiguous pipeline** over TCP with framed control+activation messages.
2. **Local model files required** on every node.
3. **Bounded 3-task pipeline** with backpressure.
4. **Minimal HTTP streaming endpoint** on head.
5. **Metrics/heartbeats only** - no mid-request repartition, no remote weight paging.

This gets the core behavior right; straggler-aware repartition, dynamic membership, and advanced scheduling can be added after the pipeline is measured.
