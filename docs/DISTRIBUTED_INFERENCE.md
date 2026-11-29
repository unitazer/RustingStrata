# Distributed Inference (Contiguous Pipeline)

This guide describes how to run RustingStrata distributed inference across two or more nodes using the contiguous-pipeline network runtime.

## Status / Scope

Distributed mode is an MVP with these constraints:

- **Static cluster membership** during a run (no dynamic join/leave after startup).
- **Contiguous layer ranges** per node (pipeline stages).
- **Request-boundary repartition only**; no mid-forward KV mutation.
- **`--parallel 1`** for distributed `serve` (current MVP limit).
- **Same model GGUF shards must be present on every node**. Startup validates model fingerprint/manifest compatibility during handshake/bootstrap.
- **CPU distributed execution** is supported; nodes can be CPU-only. SSD/mmap-backed model loading is valid.
- PLE/engram is node-local optional data: PLE-dependent ranges should only be assigned to nodes that have the required PLE table/capability.

## Prerequisites

On **every node**:

1. RustingStrata source/binary available.
2. Same GGUF model file(s) present locally (same shards/content). For split GGUFs, keep the full shard set available as required by the model.
3. Network connectivity between nodes on configured worker/head ports.
4. Build release binary:

```bash
cargo build --release --locked
```

Optional but recommended while debugging:

```bash
export STRATA_NET_DEBUG=1
```

## Cluster Config

Create the same cluster TOML on all nodes (path may differ per node). The config defines static membership, model metadata, node roles, addresses, capabilities, and contiguous layer ranges.

Example: `cluster.toml`

```toml
version = 1
cluster_id = "smoke2"

[[models]]
model_id = "qwen38fn"
arch = "qwen4exp"
n_layer = 48
n_embd = 2560
n_embd_ple = 160

[[nodes]]
node_id = "laptop"
address = "192.168.1.58:9100"
role = "head"
class = "cpu_server"

[nodes.capabilities]
cpu_executor = true
gpu_executor = false
has_gpu = false
has_ple_table = true

[nodes.extra]
layer_start = 0
layer_end = 24

[[nodes]]
node_id = "marvin"
address = "192.168.1.39:9101"
role = "worker"
class = "cpu_server"

[nodes.capabilities]
cpu_executor = true
gpu_executor = false
has_gpu = false
has_ple_table = true

[nodes.extra]
layer_start = 24
layer_end = 48
```

### Config notes

- `n_layer` must match the model.
- Layer ranges must be contiguous and cover the full model as intended by your assignment.
- `address` for workers must be reachable from the head.
- `node_id` must match the `--node-id` passed on the command line.
- `has_ple_table` should reflect whether the node has local PLE/engram data needed for PLE-dependent execution.

## Start the Cluster

Start **workers first**, then the **head**.

### 1) Worker (marvin)

```bash
ssh -p 356 marvin@192.168.1.39
cd /home/marvin/strata-stuff/RustingStrata

STRATA_NET_DEBUG=1 ./target/release/rustingstrata worker \
  --model /home/marvin/strata-stuff/qwen38fn/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf \
  --addr 192.168.1.39:9101 \
  --node-id marvin \
  --network-config /home/marvin/strata-stuff/cluster.toml
```

Expected log signs:

- `worker runtime: listening on ... waiting for head connection`
- after head connects: handshake/assignment/activation/compute logs

### 2) Head (laptop)

```bash
cd /home/bobrik/Projects/strata-stuff/RustingStrata

STRATA_NET_DEBUG=1 ./target/release/rustingstrata serve \
  --model /home/bobrik/Projects/strata-stuff/models/qwen38fn/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf \
  --addr 127.0.0.1:8080 \
  --node-id laptop \
  --network-config /tmp/strata-smoke-cluster.toml \
  --parallel 1
```

Expected log signs:

- `network config: cluster ...`
- peer connect/handshake success
- `net: ping tx` / `net: pong rx`
- distributed scheduler/forward logs on requests

## Query the API

The head exposes the normal HTTP API.

### Chat completion

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002",
    "messages":[{"role":"user","content":"Say hello in one short sentence."}],
    "max_tokens":16,
    "temperature":0
  }'
```

### Cluster/runtime stats

```bash
curl -sS http://127.0.0.1:8080/api/stats
```

Look for:

- `"backend": "distributed"`
- `network.node_id`, `network.local_range`
- `network.assignments`
- `network.peers[].connected == true`

## What to Check in Logs

With `STRATA_NET_DEBUG=1`, useful evidence includes:

### Head

- `distributed scheduler: request_id=... node=... range=...`
- `distributed forward: request_id=... seq=... next_layer_start=...`
- `net: head request submit remote request_id=... seq=... layer_start=... layer_end=...`
- `net: frame tx ... kind=Activation ... payload_len=...`
- `net: frame rx ... kind=Activation ... payload_len=...`
- `net: head request terminal request_id=... seq=... layer_end=<n_layer>`

### Worker

- `net: frame rx ... kind=Activation request_id=... seq=...`
- `net: compute step start node=... request_id=... seq=... nt=... pos=...`
- `net: compute step end node=... request_id=... seq=...`
- `net: frame tx ... kind=Activation request_id=... seq=... payload_len=...`

## Troubleshooting

### Head fails with connection refused

- Start worker before head.
- Verify worker is listening: `ss -ltnp | grep 9101` on worker.
- Verify address/firewall/SSH tunnel/network reachability.

### Handshake/model fingerprint mismatch

- Ensure identical GGUF shards/files on all nodes.
- Confirm `--model` points to the same model/shard set.
- Rebuild/re-copy model files if they differ.

### Backpressure / queue full errors

- Check `STRATA_NET_DEBUG` logs for slow peer tx, large activation frames, or disconnects.
- Current runtime uses bounded queues with retry; persistent backpressure usually indicates a stalled/slow peer or network problem.
- Keep `--parallel 1` for distributed serve.

### Seq mismatch / request errors

- Check head/worker logs around `request_id`, `seq`, and terminal handling.
- Restart both nodes after config/code changes to avoid stale state.

### Response content empty but reasoning_content present

- Some models/templates emit reasoning tokens separately. Inspect both `message.content` and `message.reasoning_content`.
- Confirm `usage.completion_tokens > 0` and distributed logs show decode steps.

### `/api/stats` peer bytes are zero

- Treat logs as source of truth for frame tx/rx evidence if byte counters look inconsistent.

## Operational Notes

- Use release builds for realistic performance/testing.
- Keep node clocks reasonably sane; RTT/log timing is easier to interpret.
- For clean restarts, kill old `rustingstrata` processes on all nodes before relaunching.
- Distributed mode currently has known caveats and active development; validate with logs and `/api/stats` after startup.

## Quick Smoke Checklist

- [ ] Worker listening on configured address.
- [ ] Head connected; pings/pongs visible.
- [ ] `/api/stats` reports `backend=distributed` and connected peer.
- [ ] Chat completion returns without distributed error.
- [ ] Head logs show activation tx/rx and terminal for request seq steps.
- [ ] Worker logs show compute start/end and activation tx for same request.

## Remote Shutdown / Pull-Run Loop

Start head/worker with `--allow-remote-shutdown` to allow clean remote stop:

```bash
# worker
STRATA_NET_DEBUG=1 ./target/release/rustingstrata worker \
  --model /path/to/model.gguf \
  --addr 192.168.1.39:9101 --node-id marvin \
  --network-config /path/to/cluster.toml \
  --allow-remote-shutdown

# head
STRATA_NET_DEBUG=1 ./target/release/rustingstrata serve \
  --model /path/to/model.gguf \
  --addr 127.0.0.1:8080 --node-id laptop \
  --network-config /path/to/cluster.toml \
  --parallel 2 \
  --allow-remote-shutdown
```

Shutdown endpoints:

- Head: `POST /api/shutdown` (returns 200, head exits; worker session closes)
- Worker: `POST /shutdown` or `POST /api/shutdown` on the worker listen port (before handshake)

Example pull-run loop on a worker machine:

```bash
while true; do
  git pull --ff-only unitazer main || sleep 5
  cargo run --release --locked -- worker \
    --model /home/marvin/strata-stuff/qwen38fn/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf \
    --addr 192.168.1.39:9101 --node-id marvin \
    --network-config /home/marvin/strata-stuff/cluster.toml \
    --allow-remote-shutdown || true
  sleep 1
done
```

Stop remotely:

```bash
curl -X POST http://127.0.0.1:8080/api/shutdown   # head
curl -X POST http://192.168.1.39:9101/shutdown    # worker
```

## Logging

Logging uses `tracing`/`tracing-subscriber`. Control with `RUST_LOG` (default `info`). `STRATA_NET_DEBUG=1` enables `strata::net=debug` for detailed network logs.
