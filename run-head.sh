#!/usr/bin/env bash
set -uo pipefail
cd /home/bobrik/Projects/strata-stuff/RustingStrata
DIR=/home/bobrik/Projects/strata-stuff/models/qwen38fn
MODEL=$DIR/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf
PLE=$DIR/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00002-of-00002.gguf
MTP=$DIR/mtp-Qwen3.8-Flash-Next-Q8_0.gguf
while true; do
  cargo build --release --locked && \
  STRATA_NET_DEBUG=1 ./target/release/rustingstrata serve \
    --model "$MODEL" --ple "$PLE" --mtp 3 --mtp-model "$MTP" \
    --addr 0.0.0.0:18090 --node-id head --network-config ./cluster.toml \
    --parallel 1 --allow-remote-shutdown \
    --allowed-hosts 192.168.1.58,192.168.1.39,127.0.0.1,localhost
  sleep 3
done
