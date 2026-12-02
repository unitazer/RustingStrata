use anyhow::Context;
use clap::{Args, Parser, Subcommand};
use rusting_strata::calibrate::{
    self, KnobSpec, Knobs, Measurement, Objective, SearchConfig, Workload,
};
use rusting_strata::chat::{Hold, Msg, Template, Think};
use rusting_strata::memory;
use rusting_strata::model::{Model, State};
use rusting_strata::vision::{self, VisionProjector};
use rusting_strata::{backend, gpu_model::GpuModel};
use rusting_strata::{
    config::ModelConfig, gguf::Gguf, hf, ops, ops::Sampler, quant::GgmlType, serve,
    tokenizer::Tokenizer,
};
use rusting_strata::{say, term};
use serde_json::json;
use std::cell::RefCell;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicUsize;
use std::{
    collections::BTreeMap,
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::atomic::Ordering::Relaxed,
    time::{Duration, Instant, SystemTime},
};

mod bench_calib;
mod distributed_runner;
mod serve_cmd;
mod worker_cmd;

pub(crate) use bench_calib::*;
pub(crate) use serve_cmd::*;

#[derive(Parser)]
#[command(
    name = "rustingstrata",
    version,
    about = "Rust inference engine for Qwen3.5/3.6-family GGUF models"
)]
pub(crate) struct Cli {
    /// Without a command, strata serves the chat page on 127.0.0.1:8080 on the GPU (else the CPU) and opens it in
    /// the browser.
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Args, Clone)]
pub(crate) struct Engine {
    /// Run on the GPU (experts that do not fit in VRAM run on the CPU) instead of the CPU reference.
    #[arg(long)]
    pub(crate) gpu: bool,
    /// Accelerate CPU generation using Q8_K activations. This can change logits and generated tokens.
    #[arg(long)]
    pub(crate) fast_cpu: bool,
    /// GPU context length (KV cache size) in tokens. Inkling 2, Hy4, GLM, DeepSeek and Gemma 4: the prompt plus reply
    /// limit, the model's trained context when not given (their caches grow with the text).
    #[arg(long, default_value_t = 4096)]
    pub(crate) ctx: usize,
    /// Prefill chunk in tokens (GPU; 0 = token by token) [default: calibrated, else 4096].
    #[arg(long)]
    pub(crate) chunk: Option<usize>,
    /// VRAM left free after placing expert layers, in MB. One value applies to every device; `512,256` gives one
    /// per device in `--device` order, and `0:512,1:256` gives one per GPU index.
    #[arg(long, default_value = "512", value_delimiter = ',')]
    pub(crate) vram_margin: Vec<String>,
    /// Speculative decoding with the model's MTP draft head, N drafts per step (GPU; greedy output unchanged, sampling keeps its distribution)
    /// [default: calibrated, else 0].
    #[arg(long, value_name = "N", default_missing_value = "1", num_args = 0..=1)]
    pub(crate) mtp: Option<usize>,
    /// Standalone MTP draft head GGUF (e.g. ~/models-local/mtp-Q8_0.gguf).
    #[arg(long)]
    pub(crate) mtp_model: Option<PathBuf>,
    /// External speculative draft model GGUF socket (e.g. future DFlash/EAGLE draft).
    #[arg(long)]
    pub(crate) draft_model: Option<PathBuf>,
    /// Speculative context-lookup drafter type(s), comma-separated: none, suffix, ngram-simple, ngram-map-k,
    /// ngram-map-k4v, ngram-mod, ngram-cache (combines with --mtp/--mtp-model/--draft-model in hybrid cascade).
    #[arg(long, default_value = "none")]
    pub(crate) spec_type: String,
    /// Maximum number of speculative draft tokens verified per step (1..=16).
    #[arg(long, default_value_t = 16)]
    pub(crate) spec_draft_n_max: usize,
    /// N-gram lookup key length in tokens (for ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod).
    #[arg(long, default_value_t = 12)]
    pub(crate) spec_ngram_size_n: usize,
    /// N-gram draft window length in tokens (for ngram-simple, ngram-map-k, ngram-map-k4v).
    #[arg(long, default_value_t = 48)]
    pub(crate) spec_ngram_size_m: usize,
    /// Minimum hit count before drafting (for ngram-map-k, ngram-map-k4v).
    #[arg(long, default_value_t = 1)]
    pub(crate) spec_ngram_min_hits: u16,
    /// Static lookup cache file (llama.cpp binary ngram cache or UTF-8 text scaffold corpus).
    #[arg(long)]
    pub(crate) lookup_cache_static: Option<PathBuf>,
    /// Dynamic lookup cache file loaded at startup and updated/saved across requests.
    #[arg(long)]
    pub(crate) lookup_cache_dynamic: Option<PathBuf>,
    /// Persistent disk cache file for KV and recurrent prefix states (Warm Start across requests and restarts).
    #[arg(long)]
    pub(crate) prompt_cache: Option<PathBuf>,
    /// Sampling temperature; 0 is greedy.
    #[arg(long, default_value_t = 0.0)]
    pub(crate) temp: f32,
    /// Sample only from the K most likely tokens (0 = all).
    #[arg(long, default_value_t = 0)]
    pub(crate) top_k: usize,
    #[arg(long, default_value_t = 1.0)]
    pub(crate) top_p: f32,
    /// Drop the tokens whose probability is below this times the best one's (llama.cpp min-p; 0 = off).
    #[arg(long, default_value_t = 0.0)]
    pub(crate) min_p: f32,
    /// Default presence penalty (OpenAI `presence_penalty`); needs --temp > 0. Qwen recommends 1.5 against loops.
    #[arg(long, default_value_t = 0.0)]
    pub(crate) presence_penalty: f32,
    /// Default frequency penalty (OpenAI `frequency_penalty`); needs --temp > 0.
    #[arg(long, default_value_t = 0.0)]
    pub(crate) frequency_penalty: f32,
    /// Repeat penalty (llama.cpp `repeat_penalty`; 1 = off, 1.1 is a usual value) on the tokens among the last
    /// --penalty-last-n of the reply. Needs --temp > 0.
    #[arg(long, default_value_t = 1.0)]
    pub(crate) repeat_penalty: f32,
    /// How many of the reply's last tokens --repeat-penalty looks at (0 = off, -1 = the whole reply).
    #[arg(long, default_value_t = 64, allow_negative_numbers = true)]
    pub(crate) penalty_last_n: i32,
    /// DRY multiplier (0 = off; 0.8 is the usual value): penalizes a token that would repeat a sequence the reply
    /// already wrote, more the longer the repeat. Stops paragraph loops that a presence penalty does not. Needs --temp > 0.
    #[arg(long, default_value_t = 0.0)]
    pub(crate) dry_multiplier: f32,
    #[arg(long, default_value_t = 1.75)]
    pub(crate) dry_base: f32,
    /// Repeats up to this many tokens long are free.
    #[arg(long, default_value_t = 2)]
    pub(crate) dry_allowed_length: usize,
    /// Random seed for sampling [default: from the clock].
    #[arg(long)]
    pub(crate) seed: Option<u64>,
    /// CPU threads for expert work [default: calibrated, else physical cores on the GPU, else all logical cores].
    #[arg(long)]
    pub(crate) threads: Option<usize>,
    /// Match llama.cpp's CPU numerics on the GPU (q8_K activations, f32 prefill attention, f16 decode attention
    /// accumulator) for parity runs; attention gets much slower.
    #[arg(long)]
    pub(crate) llama_numerics: bool,
    /// Place experts in layer order and never move them, ignoring and keeping the routing profile, so parity runs
    /// repeat exactly.
    #[arg(long)]
    pub(crate) fixed_experts: bool,
    /// Qwen3.8 Flash-Next: the GGUF that holds the n-gram table (`per_layer_token_embd`), for a model file without it
    /// (`-noPLE`) or to use another quant of the table. Without it, a model with no table takes the one file next to
    /// it whose name has "PLE" in it (`STRATA_PLE`).
    #[arg(long)]
    pub(crate) ple: Option<PathBuf>,
    /// Host RAM left free for the OS, in MB. The cap is `total RAM - margin` and bounds memory the process owns
    /// (baked tensors, LoRA factors, `--cache-ram`); the mmapped model is evictable page cache and is not counted.
    #[arg(long, default_value_t = 512)]
    pub(crate) ram_margin: usize,
    /// Absolute host RAM cap in MB; overrides `--ram-margin`. 0 uses the margin.
    #[arg(long, default_value_t = 0)]
    pub(crate) max_ram: usize,
    /// Host memory in MB for conversation states that a request with another history replaced (GPU): a later request
    /// that continues one of them takes it back instead of prefilling it again. 0 keeps none.
    #[arg(long, default_value_t = 4096)]
    pub(crate) cache_ram: usize,
    /// GGUF LoRA adapter(s) to apply at runtime as "path:scale" (repeatable; CPU and GPU).
    #[arg(long, value_name = "PATH:SCALE", action = clap::ArgAction::Append)]
    pub(crate) lora: Vec<String>,
    /// Keep the think block of earlier replies in the prompt (Qwen3.5/3.6 templates' `preserve_thinking`; a request
    /// can set it in `chat_template_kwargs`). The template drops it from replies before the last user message, so
    /// each new user message changes the earlier text and the whole conversation is prefilled again; with this, a
    /// coding agent's long history stays cached across user messages. `--preserve-thinking false` follows the
    /// template's default.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub(crate) preserve_thinking: bool,
    /// Let the model think before answering (chat and `serve`); `--think false` turns it off. A request's `chat_template_kwargs.enable_thinking` overrides it in `serve`.
    #[arg(long = "think", default_value_t = true, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub(crate) think_default: bool,
    /// Cap tokens inside `<think>` in `chat` and `serve`, then inject `</think>\n\n` so the model answers immediately (0 = unlimited). A request's `thinking_budget` overrides it.
    #[arg(long, default_value_t = 0)]
    pub(crate) thinking_budget: usize,
    /// KV cache format (GPU): f16, q8 (q8_0, half KV memory), q4 (q4_0, quarter KV memory), or q2 (2-bit affine,
    /// 5.3x smaller KV memory for 512k-1M ctx; numerics differ from f16).
    #[arg(long, default_value = "f16", value_parser = ["f16", "q8", "q4", "q2", "turbo4", "turbo4-3", "turbo4-2", "turbo3", "turbo2", "turbo3-2"])]
    pub(crate) kv: String,
    /// K cache type; overrides the K half of `--kv`. Supported: f16, q8, q4, q2, turbo4, turbo3, turbo2.
    #[arg(long, value_parser = ["f16", "q8", "q4", "q2", "turbo4", "turbo3", "turbo2"])]
    pub(crate) k: Option<String>,
    /// V cache type; overrides the V half of `--kv`. Supported: f16, q8, q4, q2, turbo4, turbo3, turbo2.
    #[arg(long, value_parser = ["f16", "q8", "q4", "q2", "turbo4", "turbo3", "turbo2"])]
    pub(crate) v: Option<String>,
    /// GPU backend: cuda, vulkan or hip [default: cuda if it loads, else vulkan].
    #[arg(long)]
    pub(crate) backend: Option<String>,
    /// GPU index, or several separated by commas (such as 0,1) to split the layers over those GPUs in proportion to
    /// their free VRAM.
    #[arg(long, default_value = "0", value_delimiter = ',')]
    pub(crate) device: Vec<usize>,
    /// Share of the layers per device of a `--device 0,1` split, in `--device` order (such as 30,70 to give a card
    /// on a slow PCIe link fewer layers) [default: in proportion to free VRAM].
    #[arg(long)]
    pub(crate) split: Option<String>,
    /// Prompts shorter than this skip the batched prefill [default: from `strata calibrate`, else 32].
    #[arg(long)]
    pub(crate) short: Option<usize>,
    /// Run on the CPU when no GPU backend opens (the bare `strata` launch).
    #[arg(skip)]
    pub(crate) cpu_fallback: bool,
    /// Sequences in GPU memory at once (`serve --parallel`).
    #[arg(skip)]
    pub(crate) parallel: usize,
    /// Multimodal projector (mmproj) GGUF used by `--image` (default: an `mmproj*.gguf` next to the model; `none`
    /// loads no projector).
    #[arg(long)]
    pub(crate) mmproj: Option<PathBuf>,
}

/// Resolve the independent K and V cache types. `--kv` supplies both unless `--k`/`--v` override a half.
pub(crate) fn effective_kv(
    kv: &str,
    k: Option<&str>,
    v: Option<&str>,
) -> anyhow::Result<(String, String)> {
    let valid = |s: &str| {
        matches!(
            s,
            "f16" | "q8" | "q4" | "q2" | "turbo4" | "turbo3" | "turbo2"
        )
    };
    let base = match kv {
        "turbo4-3" => ("turbo4", "turbo3"),
        "turbo4-2" => ("turbo4", "turbo2"),
        "turbo3-2" => ("turbo3", "turbo2"),
        other => (other, other),
    };
    let (k, v) = match (k, v) {
        (None, None) => base,
        (Some(k), None) => (k, base.1),
        (None, Some(v)) => (base.0, v),
        (Some(k), Some(v)) => (k, v),
    };
    anyhow::ensure!(
        valid(k) && valid(v),
        "unsupported KV combination K={k}, V={v}"
    );
    Ok((k.to_string(), v.to_string()))
}

/// Publish the resolved types to both backends. `STRATA_KV_K`/`STRATA_KV_V` are independent; `STRATA_KV` is
/// kept as a symmetric-only alias for code paths that have not been split yet (serve/Vulkan).
fn set_kv_env(k: &str, v: &str) {
    unsafe {
        std::env::set_var("STRATA_KV_K", k);
        std::env::set_var("STRATA_KV_V", v);
        if k == v {
            std::env::set_var("STRATA_KV", k);
        } else {
            std::env::remove_var("STRATA_KV");
        }
        if k == "q8" || v == "q8" {
            std::env::set_var("STRATA_KV_Q8", "1");
        } else {
            std::env::remove_var("STRATA_KV_Q8");
        }
    }
}

pub(crate) fn set_kv_env_for(kv: &str, k: Option<&str>, v: Option<&str>) -> anyhow::Result<()> {
    let (k, v) = effective_kv(kv, k, v)?;
    set_kv_env(&k, &v);
    Ok(())
}

pub(crate) fn load_network_cfg(
    path: Option<&Path>,
    node_id: Option<&str>,
) -> anyhow::Result<Option<(rusting_strata::net::config::ClusterConfig, String)>> {
    let Some(path) = path else {
        anyhow::ensure!(node_id.is_none(), "--node-id requires --network-config");
        return Ok(None);
    };
    let cfg = rusting_strata::net::config::ClusterConfig::from_path(path)?;
    if let Some(node_id) = node_id {
        cfg.node(node_id)
            .with_context(|| format!("node {node_id:?} not found in {}", path.display()))?;
        return Ok(Some((cfg, node_id.to_owned())));
    }
    let head_id = cfg
        .nodes
        .iter()
        .find(|n| matches!(n.role, rusting_strata::net::config::NodeRole::Head))
        .map(|n| n.node_id.clone())
        .or_else(|| cfg.nodes.first().map(|n| n.node_id.clone()))
        .context("network config has no nodes")?;
    Ok(Some((cfg, head_id)))
}

/// `serve` options for a server that other people use (docs/HOSTING.md).
#[derive(clap::Args, Clone, Debug)]
pub(crate) struct Hosting {
    /// File of customer keys, one `name key` pair a line (`#` comments). These keys reach only the chat APIs and
    /// the model list, and each key's cached conversations are kept apart from the others'. `--api-key` stays
    /// the admin key for every route. A changed file is read again before the next request.
    #[arg(long)]
    pub(crate) api_keys: Option<PathBuf>,
    /// Append one JSON line per chat request (time, key name, token counts, timings, how it finished) to this file.
    #[arg(long)]
    pub(crate) usage_log: Option<PathBuf>,
    /// Open connections (being read, generated or queued, health checks included); more get `503` with `Retry-After`
    /// [default: no limit, requests wait in the queue].
    #[arg(long)]
    pub(crate) max_waiting: Option<usize>,
    /// Requests one customer key may have read, generated or queued at once; more get `429` with `Retry-After`
    /// [default: no limit besides `--max-waiting`].
    #[arg(long)]
    pub(crate) max_per_key: Option<usize>,
    /// Extra `Host` header names accepted by the chat page, model list and stats, comma-separated. Needed when the
    /// server is reached through a LAN name while bound to `0.0.0.0`. [default: $STRATA_ALLOWED_HOSTS]
    #[arg(long, value_delimiter = ',')]
    pub(crate) allowed_hosts: Vec<String>,
    /// Most reply tokens a request may ask for (and the default when it asks for none) [default: what the context
    /// leaves].
    #[arg(long)]
    pub(crate) max_tokens: Option<usize>,
    /// Requests answered at once (GPU): each gets its own slot of `--ctx` tokens of KV cache, and the
    /// slots that decode share each forward, up to 4 at a time. Between the chunks of a prompt's prefill the others
    /// decode for as long as the chunk took (a smaller `--chunk` gives shorter pauses). MTP drafting is off.
    #[arg(long, default_value_t = 1)]
    pub(crate) parallel: usize,
    /// Free the model (its VRAM and its memory in this process) after this many seconds without a chat request. The
    /// next chat request loads it again, with the same options, and is answered after the load.
    #[arg(long, value_name = "SECONDS")]
    pub(crate) auto_unload: Option<u64>,
    /// The model name in `/v1/models` and in the replies, whatever file is loaded [default: the file name]. Clients
    /// configured for this name keep working when another model is loaded.
    #[arg(long)]
    pub(crate) alias: Option<String>,
    /// Folder for `POST /slots/{id}?action=save|restore` (llama-server's endpoints, admin key): a slot's cached
    /// prompt is written to a file there and read back later, also by another server run of the same model and
    /// `--kv`. Without it the endpoints answer 501.
    #[arg(long, value_name = "DIR")]
    pub(crate) slot_save_path: Option<PathBuf>,
    /// Allow remote shutdown via HTTP POST /api/shutdown (and propagate to workers). Disabled by default.
    #[arg(long, default_value_t = false)]
    pub(crate) allow_remote_shutdown: bool,
    /// Shared key for worker auto-discovery register/ready endpoints when --api-key is enabled.
    #[arg(long)]
    pub(crate) worker_key: Option<String>,
}

use distributed_runner::{DistributedRunner, LocalReloadFactory};

/// `Own`: a model outside the main engine (`config::OWN_ARCHS`). Its chat answers a request whole, so the token
/// methods below do not apply to it.
pub(crate) enum Runner<'a> {
    Cpu(&'a Model<'a>, State),
    Gpu(Box<GpuModel<'a>>),
    Slot(Client),
    Own(serve::Own<'a>),
    Distributed(Box<DistributedRunner<'a>>),
}

impl Runner<'_> {
    fn step(&mut self, t: u32) -> anyhow::Result<Vec<f32>> {
        match self {
            Runner::Cpu(m, st) => Ok(m.step(st, t)),
            Runner::Gpu(g) => g.step(t),
            Runner::Slot(c) => Ok(c.step(t, true)?.1),
            Runner::Distributed(d) => d.step_token(t),
            Runner::Own(_) => anyhow::bail!("step on a model outside the main engine"),
        }
    }
    /// Feed a prompt; returns the logits after its last token.
    fn prefill(&mut self, ts: &[u32]) -> anyhow::Result<Vec<f32>> {
        match self {
            Runner::Cpu(m, st) => Ok(ts
                .iter()
                .map(|&t| {
                    let l = m.step(st, t);
                    term::prefilled(1);
                    l
                })
                .last()
                .unwrap_or_default()),
            Runner::Gpu(g) => g.prefill(ts),
            Runner::Distributed(d) => d.prefill_tokens(ts),
            Runner::Slot(_) | Runner::Own(_) => {
                anyhow::bail!("prefill on a slot or a model outside the main engine")
            }
        }
    }
    /// Feed a chat prompt as a fresh sequence, reusing the earlier request's state for the shared message history
    /// (GPU; `history` is the prompt without the assistant header, `system` its system and tools block, kept for
    /// later requests that rewrite the history). Returns the logits and the number of tokens reused.
    fn chat(
        &mut self,
        tok: &Tokenizer,
        prompt: &str,
        history: &str,
        system: &str,
    ) -> anyhow::Result<(Vec<u32>, Vec<f32>, usize)> {
        let ids = tok.encode(prompt)?;
        let h = tok.encode(history)?;
        let keep = if ids.starts_with(&h) { h.len() } else { 0 };
        let s = if system.is_empty() {
            vec![]
        } else {
            tok.encode(system)?
        };
        let sys = if ids.starts_with(&s) && s.len() <= keep {
            s.len()
        } else {
            0
        };
        let (logits, reused) = match self {
            Runner::Gpu(g) => g.prefill_cached(&ids, sys, keep)?,
            Runner::Slot(c) => c.chat(&ids, sys, keep)?,
            Runner::Distributed(d) => {
                d.begin()?;
                (d.prefill_tokens(&ids)?, 0)
            }
            _ => {
                self.reset()?;
                (self.prefill(&ids)?, 0)
            }
        };
        Ok((ids, logits, reused))
    }
    /// Feed a prompt that contains image embeddings as a fresh sequence.
    fn chat_image(
        &mut self,
        p: &vision::Prompt,
        embs: &[Vec<Vec<f32>>],
    ) -> anyhow::Result<Vec<f32>> {
        match self {
            Runner::Cpu(m, st) => {
                *st = State::new(&m.cfg);
                vision::feed_prompt(m, st, p, embs)
            }
            Runner::Gpu(g) => g.prefill_image(p, embs),
            Runner::Slot(c) => c.chat_image(p, embs),
            Runner::Distributed(_) => {
                anyhow::bail!("image input is not supported in distributed mode yet")
            }
            Runner::Own(_) => anyhow::bail!("image input on a model outside the main engine"),
        }
    }
    /// Forget the sequence so far.
    fn reset(&mut self) -> anyhow::Result<()> {
        match self {
            Runner::Cpu(m, st) => {
                *st = State::new(&m.cfg);
                Ok(())
            }
            Runner::Gpu(g) => g.reset(),
            Runner::Distributed(d) => {
                d.ensure_usable()?;
                d.pending_events.clear();
                d.last_draft_tokens.clear();
                if let Some(remote) = &d.remote {
                    let rid = d.request_id;
                    let _ = remote.cancel(rid, Some("reset".into()));
                    while remote.try_recv_event_for(rid).ok().flatten().is_some() {}
                }
                d.pos = 0;
                d.seq = 0;
                d.next_seq = 1;
                d.request_id = 0;
                if let Err(e) = d.local.reset() {
                    d.poison(format!("local executor reset failed: {e:#}"));
                    return Err(anyhow::anyhow!("local executor reset failed: {e:#}"));
                }
                Ok(())
            }
            Runner::Slot(_) | Runner::Own(_) => Ok(()),
        }
    }
    /// Seconds spent waiting on CPU experts so far (GPU only).
    fn cpu_secs(&self) -> f64 {
        if let Runner::Gpu(g) = self {
            g.parts().map(|p| p.cpu_time.as_secs_f64()).sum()
        } else {
            0.0
        }
    }
    /// Bytes of routed-expert weights one decode token reads from the cache (0 without an expert cache).
    fn expert_bytes_per_token(&self) -> usize {
        if let Runner::Gpu(g) = self {
            g.parts().map(|p| p.expert_bytes_per_token()).sum()
        } else {
            0
        }
    }
    /// Split model: seconds per part but the last (forward until its GPU is done, copy to the next part).
    fn split_secs(&self) -> Vec<(f64, f64)> {
        let Runner::Gpu(g) = self else { return vec![] };
        let mut v: Vec<_> = g
            .parts()
            .map(|p| (p.split_time.0.as_secs_f64(), p.split_time.1.as_secs_f64()))
            .collect();
        v.pop();
        v
    }
    /// Backend name of the first part (`"cpu"` on the CPU, `"slot"` for a serve slot).
    fn backend_name(&self) -> &'static str {
        match self {
            Runner::Cpu(..) => "cpu",
            Runner::Gpu(g) => g.parts().next().map_or("cpu", |p| p.gpu.name()),
            Runner::Slot(_) => "slot",
            Runner::Distributed(_) => "distributed",
            Runner::Own(_) => "own",
        }
    }
    /// Expert-cache counters summed over the parts, for `finish()` and the benchmark JSON (`None` off the GPU).
    fn expert_stats(&self) -> Option<ExpertStats> {
        let Runner::Gpu(g) = self else { return None };
        let sum = |f: &dyn Fn(&GpuModel) -> usize| g.parts().map(f).sum::<usize>();
        let parts: Vec<_> = g.parts().collect();
        let cached: Vec<_> = parts.iter().filter(|p| p.cache.is_some()).collect();
        Some(ExpertStats {
            hits: sum(&|p| p.hits),
            misses: sum(&|p| p.misses),
            swaps: sum(&|p| p.cache.as_ref().map_or(0, |c| c.swaps)),
            resident: sum(&|p| p.cache.as_ref().map_or(0, |c| c.resident_count())),
            total: sum(&|p| p.cache.as_ref().map_or(0, |c| c.total_experts())),
            bytes_per_token: sum(&|p| p.expert_bytes_per_token()),
            cached: !cached.is_empty(),
            all_fast: cached.iter().all(|p| p.expert_fast_path()),
        })
    }
    /// The same counters, but only when an expert cache exists (the benchmark record's top-level `expert`).
    fn expert_summary(&self) -> Option<ExpertStats> {
        self.expert_stats().filter(|s| s.cached)
    }
    fn finish(&self) -> anyhow::Result<()> {
        if let Runner::Distributed(d) = self {
            if let Some(r) = &d.remote {
                r.shutdown();
            }
            return Ok(());
        }
        if let Runner::Gpu(g) = self {
            let sum = |f: &dyn Fn(&GpuModel) -> usize| g.parts().map(f).sum::<usize>();
            let st = self.expert_stats().expect("Runner::Gpu has expert stats");
            if g.drafts.0 > 0 {
                let kind = if g.has_dflash() && g.ngram.is_some() {
                    "FlashCascade (DFlash + suffix/ngram)"
                } else if g.has_dflash() {
                    "DFlash"
                } else if g.has_ext_draft() && g.ngram.is_some() {
                    "FlashCascade (external draft + suffix/ngram)"
                } else if g.has_ext_draft() {
                    "external draft"
                } else if g.ngram.is_some() {
                    "speculative ngram"
                } else {
                    "MTP"
                };
                say!(
                    "{kind} drafts accepted {}/{} ({:.1}%)",
                    g.drafts.1,
                    g.drafts.0,
                    100.0 * g.drafts.1 as f64 / g.drafts.0 as f64
                );
            }
            say!(
                "expert hit rate {:.1}% ({} misses), cache swaps {}",
                100.0 * st.hits as f64 / (st.hits + st.misses).max(1) as f64,
                st.misses,
                st.swaps
            );
            // Issue #34 R1: printed on every run, so a fully resident run reads as a measured 0 in the log instead of
            // an absent line. `tokens` counts the token forwards the worker could have been asked about.
            let tokens = sum(&|p| p.tokens);
            let busy: f64 = g.parts().map(|p| p.cpu_time.as_secs_f64()).sum();
            let stalls = sum(&|p| p.resumed.get());
            say!(
                "worker busy {:.1} µs/token, worker stalls {stalls}",
                if tokens > 0 {
                    1e6 * busy / tokens as f64
                } else {
                    0.0
                }
            );
            let mode = if !st.cached {
                "no expert cache".to_string()
            } else if st.all_fast {
                format!(
                    "fast path on, {}/{} experts resident",
                    st.resident, st.total
                )
            } else {
                format!(
                    "fast path off, {}/{} experts resident",
                    st.resident, st.total
                )
            };
            say!(
                "mailbox traffic: {} GPU writes, {} host routing reads ({mode})",
                sum(&|p| p.mailbox_writes.get()),
                sum(&|p| p.mailbox_reads.get())
            );
            for p in g.parts() {
                if let Some(c) = &p.cache {
                    c.save_profile()?;
                }
            }
        }
        Ok(())
    }
}

/// Chunk variables an `own_calib` call set, with the value each had before it. `serve` loads several models in one
/// process; without restoring them, a model with no calibration runs with the previous model's chunk.
pub(crate) static CALIB_ENV: std::sync::Mutex<Vec<(&'static str, Option<std::ffi::OsString>)>> =
    std::sync::Mutex::new(Vec::new());

/// Undo the chunk variables set by the previous `own_calib` call, before a new model applies its own calibration.
pub(crate) fn restore_calib_env() {
    let saved = std::mem::take(&mut *CALIB_ENV.lock().unwrap_or_else(|e| e.into_inner()));
    for (key, old) in saved {
        // SAFETY: called before a model is loaded, before any thread of that model reads these variables.
        unsafe {
            match old {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
        }
    }
}

impl Engine {
    /// The projector for `model`: `--mmproj`, else an `mmproj*.gguf` next to it; `--mmproj none` gives none.
    fn mmproj_for(&self, model: &Path) -> Option<PathBuf> {
        match &self.mmproj {
            Some(p) if p.as_os_str() == "none" => None,
            Some(p) => Some(p.clone()),
            None => vision::find_sibling(model),
        }
    }

    /// Hand `--backend`, `--device`, and `--kv` to the DeepSeek, GLM, Gemma 4 and Inkling 2 paths.
    fn ds_env(&self) -> anyhow::Result<()> {
        if self.gpu {
            vision::use_gpu(
                self.backend.clone(),
                self.device.first().copied().unwrap_or(0),
            );
        }
        // SAFETY: called at the start of a command, before any thread reads these variables.
        if let Some(b) = &self.backend {
            unsafe { std::env::set_var("STRATA_DS_BACKEND", b) }
        }
        if self.device != [0] {
            unsafe {
                std::env::set_var(
                    "STRATA_DS_DEVICES",
                    self.device
                        .iter()
                        .map(|d| d.to_string())
                        .collect::<Vec<_>>()
                        .join(","),
                )
            }
        }
        if self.fixed_experts {
            unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") }
        } // Hy4: every expert on the GPU
        // `--k`/`--v` must take effect even when `--kv` is left at its f16 default; otherwise an Inkling 2
        // mixed layout silently degrades to plain f16.
        if (self.kv != "f16" || self.k.is_some() || self.v.is_some())
            && std::env::var_os("STRATA_KV_K").is_none()
        {
            set_kv_env_for(&self.kv, self.k.as_deref(), self.v.as_deref())?;
        }
        Ok(())
    }

    /// Models on their own code path never call `Engine::runner`, the only place that reads a calibration file.
    /// Apply the measured chunk through the environment those engines actually read. Context and threads are not
    /// searched (they are memory choices), so this never touches the global CTX: doing that once made an explicit
    /// --ctx look implicit to the main engine's runner.
    fn own_calib(&self, model: &Path) {
        restore_calib_env();
        let Ok(g) = Gguf::open(model) else { return };
        let arch = g
            .get("general.architecture")
            .ok()
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if !rusting_strata::config::OWN_ARCHS.contains(&arch) {
            return;
        }
        // Like `runner`, look up the file under the backend that really opened: with no --backend, CUDA may fall
        // back to Vulkan, and `calibrate` writes the file under that name.
        let Some(&d) = self.device.first() else {
            return;
        };
        let Ok(b) = backend::open(self.backend.as_deref(), d) else {
            return;
        };
        let path = calibration_path(model, b.name(), &self.device);
        let Ok(bytes) = std::fs::read(&path) else {
            return;
        };
        let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
            return;
        };
        let gpu = b.device();
        if !calibration_fits(&v, &gpu) {
            return;
        }
        if v["bytes"]
            .as_u64()
            .is_some_and(|n| std::fs::metadata(model).is_ok_and(|m| m.len() != n))
        {
            return;
        }
        // GLM reads its own variable, Gemma 4 its own, the others read STRATA_DS_CHUNK. Explicit values win.
        if let Some(n) = v["chunk"].as_u64() {
            let mut saved = CALIB_ENV.lock().unwrap_or_else(|e| e.into_inner());
            for (k, value) in chunk_env_updates(n as usize, |k| std::env::var_os(k).is_some()) {
                saved.push((k, std::env::var_os(k)));
                unsafe {
                    std::env::set_var(k, value);
                }
            }
        }
    }

    /// Fills settings not given on the command line from the model's calibration file, else built-in defaults.
    fn ram_cap(&self) -> Option<u64> {
        memory::ram_cap((self.ram_margin as u64) << 20, (self.max_ram as u64) << 20)
    }
    /// A copy with the load options of an `/api/load` body applied (`ctx`, `kv`, `cache_ram`, `vram_margin`, `mtp`,
    /// `chunk`); a field that is absent or null keeps its value.
    fn with(&self, v: &serde_json::Value) -> anyhow::Result<Engine> {
        let num = |k: &str, lo: u64, hi: u64| -> anyhow::Result<Option<usize>> {
            if v[k].is_null() {
                return Ok(None);
            }
            let n = v[k]
                .as_u64()
                .filter(|n| (lo..=hi).contains(n))
                .with_context(|| format!("{k} must be a whole number from {lo} to {hi}"))?;
            Ok(Some(n as usize))
        };
        let mut e = self.clone();
        if let Some(n) = num("ctx", 256, 1 << 20)? {
            e.ctx = n;
        }
        if let Some(n) = num("cache_ram", 0, 1 << 20)? {
            e.cache_ram = n;
        }
        if let Some(n) = num("vram_margin", 0, 1 << 20)? {
            e.vram_margin = vec![n.to_string()];
        }
        if let Some(n) = num("mtp", 0, 8)? {
            e.mtp = Some(n);
        }
        if let Some(n) = num("chunk", 0, 1 << 20)? {
            e.chunk = Some(n);
        }
        if !v["kv"].is_null() {
            e.kv = v["kv"]
                .as_str()
                .filter(|k| ["f16", "q8", "q4", "q2"].contains(k))
                .context("kv must be f16, q8, q4 or q2")?
                .into();
        }
        Ok(e)
    }

    fn runner<'a>(&mut self, m: &'a Model<'a>, model: &Path) -> anyhow::Result<Runner<'a>> {
        if let Some(cap) = self.ram_cap() {
            let used = m.ram_estimate() as u64;
            anyhow::ensure!(
                used <= cap,
                "model needs ~{} MB of host RAM (baked tensors, LoRA), over the {} MB cap; lower --ram-margin or raise --max-ram",
                used >> 20,
                cap >> 20
            );
            let want = (self.cache_ram as u64) << 20;
            let room = cap - used;
            if want > room {
                say!(
                    "RAM cap: clamping --cache-ram from {} MB to {} MB",
                    self.cache_ram,
                    room >> 20
                );
                self.cache_ram = (room >> 20) as usize;
            }
        }
        if self.llama_numerics {
            unsafe { std::env::set_var("STRATA_LLAMA_NUMERICS", "1") }
        } // read by Gpu::new
        set_kv_env_for(&self.kv, self.k.as_deref(), self.v.as_deref())?; // read by Gpu::new and Vk::new
        let open = || backend::open_all(self.backend.as_deref(), &self.device);
        let bk = match self.gpu.then(open).transpose() {
            Err(e) if self.cpu_fallback => {
                say!("no GPU backend ({e:#}), running on the CPU");
                None
            }
            r => r?,
        };
        let path = calibration_path(
            model,
            bk.as_ref().map_or("cuda", |b| b[0].name()),
            &self.device,
        );
        let mut v: serde_json::Value = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        if let Some(gpu) = bk
            .as_ref()
            .map(|b| b[0].device())
            .filter(|gpu| !calibration_fits(&v, gpu))
        {
            say!(
                "warning: {} was measured on {}, not on {gpu}: ignored",
                path.display(),
                v["gpu"]
            );
            v = serde_json::Value::Null;
        }
        if let Some(n) = v["bytes"]
            .as_u64()
            .filter(|&n| std::fs::metadata(model).is_ok_and(|m| m.len() != n))
        {
            say!(
                "warning: {} was measured on another file with this name ({n} bytes): ignored",
                path.display()
            );
            v = serde_json::Value::Null;
        }
        if !v.is_null() {
            say!("calibration: {}", path.display());
        } else if bk.is_some() {
            say!(
                "warning: not calibrated on this machine, so the prefill chunk, MTP drafts and the short-prompt threshold are defaults: run `rustingstrata calibrate --model {}` (once per model; `--samples` bounds the run)",
                model.display()
            );
        }
        let get = |k: &str| v[k].as_u64().map(|x| x as usize);
        if let Some(dp) = &self.draft_model {
            anyhow::ensure!(
                dp.exists(),
                "draft model path does not exist: {}",
                dp.display()
            );
            say!("draft model socket: registered candidate {}", dp.display());
        }
        let mut ngram_cfg = self.ngram_config()?;
        ngram_cfg.n_vocab = m.cfg.n_vocab;
        let auto_chunk = self.chunk.is_none();
        let (mtp_given, short_given, threads_given) = (
            self.mtp.is_some(),
            self.short.is_some(),
            self.threads.is_some(),
        );
        let mut mtp_cal = false;
        self.chunk.get_or_insert(get("chunk").unwrap_or(4096));
        // The draft count was measured with this draft file (`calibrate --mtp-model/--draft-model`), or with none.
        let aux = self
            .aux_model_path()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned());
        let cal_mtp = get("mtp").filter(|_| v["aux"].as_str() == aux.as_deref());
        if aux.is_some() && self.mtp.is_none() {
            self.mtp = cal_mtp;
            mtp_cal = cal_mtp.is_some();
        }
        if let Some(df) = &m.cfg.dflash {
            if self.mtp.is_none() {
                self.mtp = Some(df.block_size.saturating_sub(1).max(1));
            }
        } else if m.draft_model.is_some() && self.mtp.is_none() {
            self.mtp = Some(4);
        } else if (self.mtp_model.is_some() || self.draft_model.is_some()) && self.mtp.is_none() {
            self.mtp = Some(1);
        } else if ngram_cfg.is_enabled() && self.mtp.is_none() {
            self.mtp = Some(0);
        } else if self.mtp.is_none() {
            self.mtp = Some(cal_mtp.unwrap_or(0));
            mtp_cal = cal_mtp.is_some();
        }
        let short = self.short.unwrap_or_else(|| get("short").unwrap_or(32));
        // The global pool can be built once; a model loaded later by `serve` keeps the first one's threads.
        // GPU expert work is memory-bound, so SMT siblings only add contention (6 threads beat 12 on the reference
        // 6-core/12-thread Ryzen). CPU-only inference keeps every logical core.
        let gpu_threads = bk.is_some().then(physical_cores).flatten();
        let threads = self.threads.or(get("threads")).or(gpu_threads);
        // Every tuning value and where it came from, so a run says what it uses.
        let settings = |e: &Self, chunk: usize, mtp: usize| {
            say!(
                "settings: ctx {}, kv {}, chunk {chunk} ({}), mtp {mtp} ({}), short {short} ({}), threads {} ({}), cache-ram {} MB",
                e.ctx,
                e.kv,
                setting_source("chunk", !auto_chunk, get("chunk").is_some()),
                setting_source("mtp", mtp_given, mtp_cal),
                setting_source("short", short_given, get("short").is_some()),
                threads.map_or("all".into(), |n| n.to_string()),
                setting_source("threads", threads_given, get("threads").is_some()),
                e.cache_ram
            )
        };
        if let Some(n) = threads {
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build_global();
        }
        let aux_heads = m.cfg.n_nextn.max(usize::from(
            m.cfg.dflash.is_some() || m.draft_model.is_some(),
        ));
        let Some(bk) = bk else {
            let (notes, _, mtp) = resolve_flags(false, self.parallel, self.mtp(), aux_heads)?;
            for n in notes {
                say!("{n}");
            }
            self.mtp = Some(mtp);
            settings(self, 0, mtp);
            return Ok(Runner::Cpu(m, State::new(&m.cfg)));
        };
        let (notes, parallel, mtp) = resolve_flags(true, self.parallel, self.mtp(), aux_heads)?;
        for n in notes {
            say!("{n}");
        }
        (self.parallel, self.mtp) = (parallel, Some(mtp));
        if self.fixed_experts {
            unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") }
        } // read by ExpertCache::new
        // Before the first weight is uploaded: fail if a pipeline these weight types need does not fit the device's
        // shared memory (Vulkan; a no-op elsewhere). No pipeline or model buffer exists yet.
        let mut types = rusting_strata::gpu_model::gpu_weight_types(&m.w.g);
        if let Some(dm) = &m.draft_model {
            for t in rusting_strata::gpu_model::gpu_weight_types(&dm.w.g) {
                if !types.contains(&t) {
                    types.push(t);
                }
            }
        }
        for b in &bk {
            b.preflight(&types, false)?;
        }
        let margins = vram_margins(&self.vram_margin, &self.device)?
            .into_iter()
            .map(|mb| mb << 20)
            .collect::<Vec<_>>();
        if (ngram_cfg.is_enabled() || m.cfg.dflash.is_some() || m.draft_model.is_some())
            && self.parallel <= 1
        {
            unsafe { std::env::set_var("STRATA_SPEC_SNAP", "1") };
        } else {
            unsafe { std::env::remove_var("STRATA_SPEC_SNAP") };
        }
        // The layer split: `--split`, else the one `calibrate` measured as fastest for these devices, else by free VRAM.
        let split = match split_arg(self.split.as_deref(), self.device.len())? {
            Some(s) => Some(s),
            None => calibrated_split(
                &v,
                &self.device,
                &bk.iter().map(|b| b.device()).collect::<Vec<_>>(),
            ),
        };
        let (ns, k) = if self.parallel > 1 {
            (self.parallel, 0)
        } else {
            (1, mtp)
        };
        let mut bk = Some(bk);
        let mut g = loop {
            match GpuModel::load_split_margins(
                m,
                bk.take().unwrap(),
                self.ctx,
                self.chunk(),
                &margins,
                split.as_deref(),
                k,
                ns,
            ) {
                // The prefill scratch grows with the chunk: when the default or calibrated chunk runs VRAM out or
                // leaves it under the margin, halve it (down to 512) and load again on freshly opened devices.
                Err(e) if auto_chunk && self.chunk() > 512 && vram_short(&e) => {
                    let half = self.chunk() / 2;
                    say!(
                        "prefill chunk {} leaves too little VRAM, loading again with {half} (--chunk sets it)",
                        self.chunk()
                    );
                    self.chunk = Some(half);
                    bk = Some(backend::open_all(self.backend.as_deref(), &self.device)?);
                }
                r => break r.context(LOAD_HINT)?,
            }
        };
        if ngram_cfg.is_enabled() && self.parallel <= 1 {
            let tok = Tokenizer::from_gguf(&m.w.g).ok();
            g.ngram = Some(rusting_strata::ngram::NgramDrafter::new(
                ngram_cfg,
                tok.as_ref(),
            )?);
        }
        settings(self, self.chunk(), mtp);
        g.short = short;
        g.cache_ram = self.cache_ram << 20;
        if let Some(p) = &self.prompt_cache {
            if g.cache_ram == 0 {
                g.cache_ram = 2048 << 20;
            }
            if let Err(e) = g.load_prompt_cache(p) {
                say!(
                    "warning: could not load prompt cache {}: {e:#}",
                    p.display()
                );
            }
        }
        Ok(Runner::Gpu(Box::new(g)))
    }
    fn ngram_config(&self) -> anyhow::Result<rusting_strata::ngram::NgramConfig> {
        let types = rusting_strata::ngram::SpecType::parse_list(&self.spec_type)?;
        anyhow::ensure!(
            (1..=rusting_strata::cpu_worker::TMAX - 1).contains(&self.spec_draft_n_max),
            "--spec-draft-n-max {}: must be between 1 and {}",
            self.spec_draft_n_max,
            rusting_strata::cpu_worker::TMAX - 1
        );
        Ok(rusting_strata::ngram::NgramConfig {
            types,
            draft_max: self.spec_draft_n_max,
            size_n: self.spec_ngram_size_n.max(1),
            size_m: self.spec_ngram_size_m.max(1),
            min_hits: self.spec_ngram_min_hits.max(1),
            mod_n_match: self.spec_ngram_size_n.max(1),
            mod_n_min: 2,
            lookup_cache_static: self.lookup_cache_static.clone(),
            lookup_cache_dynamic: self.lookup_cache_dynamic.clone(),
            n_vocab: 0,
        })
    }
    fn sampler(&self) -> Sampler {
        Sampler {
            temp: self.temp,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            rng: seed(self.seed),
            presence: self.presence_penalty,
            frequency: self.frequency_penalty,
            repeat: self.repeat_penalty,
            last_n: self.penalty_last_n,
            dry_mult: self.dry_multiplier,
            dry_base: self.dry_base,
            dry_allowed: self.dry_allowed_length,
            ..Sampler::greedy()
        }
    }
    fn chunk(&self) -> usize {
        self.chunk.unwrap_or(4096)
    }
    fn mtp(&self) -> usize {
        self.mtp.unwrap_or(0)
    }
    fn aux_model_path(&self) -> Option<&Path> {
        self.draft_model.as_deref().or(self.mtp_model.as_deref())
    }

    /// Says which draft options do nothing for a model outside the main engine (`config::OWN_ARCHS`).
    fn own_warn(&self, g: &Gguf) {
        let Some(arch) = g.get("general.architecture").ok().and_then(|v| v.as_str()) else {
            return;
        };
        if !rusting_strata::config::OWN_ARCHS.contains(&arch) {
            return;
        }
        let mtp = self.mtp.is_some_and(|n| n > 0) || self.mtp_model.is_some();
        // Inkling 2 drafts with a DSpark file (`--draft-model`) and with n-grams (`--spec-type`); it has no MTP head.
        if rusting_strata::inkling2::is_arch(arch) {
            if mtp {
                say!(
                    "warning: '{arch}' models have no MTP drafts: --mtp and --mtp-model are ignored"
                );
            }
        } else if mtp || self.draft_model.is_some() || self.spec_type != "none" {
            say!(
                "warning: '{arch}' models decode without drafts: --mtp, --mtp-model, --draft-model and --spec-type are ignored"
            );
        }
    }
}

/// Per-device VRAM margins in MB from `--vram-margin`: one value for every device, one per device like `512,256`,
/// or one per GPU index like `0:512,1:256`. The result is in the order of `devices`.
pub(crate) fn vram_margins(spec: &[String], devices: &[usize]) -> anyhow::Result<Vec<usize>> {
    let parse = |s: &str| -> anyhow::Result<(Option<usize>, usize)> {
        let (idx, mb) = match s.split_once(':') {
            Some((i, m)) => (
                Some(i.trim().parse().with_context(|| {
                    format!("--vram-margin {s}: `{}` is not a GPU index", i.trim())
                })?),
                m,
            ),
            None => (None, s),
        };
        let mb = mb
            .trim()
            .parse()
            .with_context(|| format!("--vram-margin {s}: `{}` is not a value in MB", mb.trim()))?;
        Ok((idx, mb))
    };
    let vals = spec
        .iter()
        .map(|s| parse(s))
        .collect::<anyhow::Result<Vec<_>>>()?;
    anyhow::ensure!(!vals.is_empty(), "--vram-margin needs at least one value");
    if vals.len() == 1 && vals[0].0.is_none() {
        return Ok(vec![vals[0].1; devices.len()]);
    }
    if vals.iter().all(|v| v.0.is_none()) {
        anyhow::ensure!(
            vals.len() == devices.len(),
            "--vram-margin {}: {} value(s) for {} device(s) (give one value, \
            or one per device in --device order)",
            spec.join(","),
            vals.len(),
            devices.len()
        );
        return Ok(vals.into_iter().map(|v| v.1).collect());
    }
    anyhow::ensure!(
        vals.iter().all(|v| v.0.is_some()),
        "--vram-margin {}: mixing `IDX:MB` and plain MB values",
        spec.join(",")
    );
    let mut out = vec![0; devices.len()];
    let mut seen = vec![false; devices.len()];
    for (idx, mb) in vals {
        let idx = idx.unwrap();
        let pos = devices
            .iter()
            .position(|&d| d == idx)
            .with_context(|| format!("--vram-margin: GPU {idx} is not in --device"))?;
        anyhow::ensure!(!seen[pos], "--vram-margin: GPU {idx} is given twice");
        seen[pos] = true;
        out[pos] = mb;
    }
    if let Some(pos) = seen.iter().position(|&s| !s) {
        anyhow::bail!(
            "--vram-margin: no value for GPU {} (give every device one)",
            devices[pos]
        );
    }
    Ok(out)
}

/// A projector opened once and the images encoded with it.
pub(crate) struct ImageInput {
    pub(crate) grids: Vec<(usize, usize)>,
    pub(crate) embeddings: Vec<Vec<Vec<f32>>>,
}

/// Physical cores, not SMT siblings: the CPU expert workers are memory-bound, and oversubscribing them with the
/// hyperthreads slows the CPU/GPU token loop. Linux reads the CPU topology; other platforms keep every logical CPU.
pub(crate) fn physical_cores() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let groups = cpu_topology_groups(std::path::Path::new("/sys/devices/system/cpu"));
        let avail = std::thread::available_parallelism().map_or(0, |n| n.get());
        if groups > 0 {
            return Some(if avail > 0 { groups.min(avail) } else { groups });
        }
    }
    None
}

/// Distinct `thread_siblings_list` values under `dir` (one per physical core).
#[cfg(target_os = "linux")]
pub(crate) fn cpu_topology_groups(dir: &std::path::Path) -> usize {
    let groups: std::collections::BTreeSet<String> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name();
            let n = name.to_str()?.strip_prefix("cpu")?;
            if n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            std::fs::read_to_string(e.path().join("topology/thread_siblings_list"))
                .ok()
                .map(|s| s.trim().to_string())
        })
        .collect();
    groups.len()
}

/// Decode and encode every `--image` with the projector at `mmproj`.
pub(crate) fn load_images(mmproj: &Path, images: &[String]) -> anyhow::Result<ImageInput> {
    let projector = VisionProjector::open(mmproj)?;
    let mut grids = Vec::with_capacity(images.len());
    let mut embeddings = Vec::with_capacity(images.len());
    for src in images {
        let img = vision::load_image(src)?;
        let t0 = Instant::now();
        let (feats, nx, ny) = vision::encode_image(&projector, &img)?;
        say!(
            "image: {nx}x{ny} tokens encoded in {:.1} s",
            t0.elapsed().as_secs_f64()
        );
        grids.push((nx, ny));
        embeddings.push(feats);
    }
    Ok(ImageInput { grids, embeddings })
}

/// Expand `<image>` placeholders into the projector's vision tokens and assign M-RoPE positions.
pub(crate) fn build_image_prompt(
    tok: &Tokenizer,
    input: &ImageInput,
    images: &[String],
    prompt: &str,
) -> anyhow::Result<vision::Prompt> {
    let (start, end, pad) = (
        tok.token_id("<|vision_start|>")
            .context("tokenizer has no <vision_start|>")?,
        tok.token_id("<|vision_end|>")
            .context("tokenizer has no <vision_end|>")?,
        tok.token_id("<|image_pad|>")
            .context("tokenizer has no <image_pad|>")?,
    );
    let tokens = "<|vision_start|><|image_pad|><|vision_end|>";
    let n_mark = prompt.matches("<image>").count();
    let text = if n_mark == 0 {
        format!("{}{}", tokens.repeat(images.len()), prompt)
    } else {
        anyhow::ensure!(
            n_mark == images.len(),
            "prompt has {n_mark} <image> placeholder(s) for {} --image(s)",
            images.len()
        );
        prompt.replace("<image>", tokens)
    };
    let ids = tok.encode(&text)?;
    vision::expand_images(&ids, start, end, pad, &input.grids)
}

/// The negative log-likelihood of `tok` under `logits`, and in `row` the log-probabilities as llama-perplexity stores
/// them: scale and minimum as two f32, then each logit as a u16 step over the 16 nats below the largest (0 below
/// that), padded to an even count. Same arithmetic as its `log_softmax`.
pub(crate) fn log_probs(logits: &[f32], tok: u32, row: &mut Vec<u16>) -> f64 {
    let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let min = logits
        .iter()
        .fold(f32::INFINITY, |a, &b| a.min(b))
        .max(max - 16.0);
    let lse = logits
        .iter()
        .map(|&x| (x - max).exp() as f64)
        .sum::<f64>()
        .ln() as f32;
    let scale = (max - min) / 65535.0;
    row.clear();
    for f in [scale, min - max - lse] {
        let b = f.to_bits();
        row.extend([b as u16, (b >> 16) as u16]);
    }
    row.extend(logits.iter().map(|&x| {
        if scale != 0.0 && x > min {
            ((x - min) * (1.0 / scale)).round_ties_even() as u16
        } else {
            0
        }
    }));
    if logits.len() % 2 == 1 {
        row.push(0);
    }
    (max + lse - logits[tok as usize]) as f64
}

/// A nonzero xorshift state from `s`, or from the clock.
pub(crate) fn seed(s: Option<u64>) -> u64 {
    s.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(1, |d| d.as_nanos() as u64)
    })
    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        | 1
}

/// Whether a load failed for VRAM: the driver's out-of-memory error (CUDA, HIP, Vulkan) or `GpuModel::load`'s check
/// that the loaded model leaves the margin free.
pub(crate) fn vram_short(e: &anyhow::Error) -> bool {
    let s = format!("{e:#}").to_lowercase();
    [
        "out_of_memory",
        "out of memory",
        "outofmemory",
        "out_of_device_memory",
        "of vram free, under the",
    ]
    .iter()
    .any(|k| s.contains(k))
}
const LOAD_HINT: &str = "loading the model onto the GPU failed (if VRAM ran out: lower --ctx, add --kv q8, or close programs using VRAM)";

/// Settle the flag combinations that cannot all take effect: an invalid request (`--parallel` outside 1..=255) is an
/// error; a feature that cannot run is turned off with one message naming the flag and the reason. `parallel` 0 means
/// "not set" (commands other than `serve`), treated as one slot. Returns the notices, the slots in effect and the MTP
/// drafts in effect.
pub(crate) fn resolve_flags(
    gpu: bool,
    parallel: usize,
    mtp: usize,
    n_nextn: usize,
) -> anyhow::Result<(Vec<String>, usize, usize)> {
    let p = parallel.max(1);
    anyhow::ensure!(
        (1..=255).contains(&p),
        "--parallel {parallel}: 1 to 255 slots"
    );
    let mut notes = vec![];
    if !gpu {
        if p > 1 {
            notes.push(format!(
                "--parallel {p}: requires --gpu (the CPU answers one request at a time)"
            ));
        }
        if mtp > 0 {
            notes.push(format!(
                "--mtp {mtp}: requires --gpu: decoding without drafts"
            ));
        }
        return Ok((notes, p, 0));
    }
    if p > 1 && mtp > 0 {
        notes.push(format!(
            "--parallel {p} and --mtp {mtp}: not supported together, decoding without MTP drafts"
        ));
        return Ok((notes, p, 0));
    }
    let why = if mtp == 0 {
        None
    } else if n_nextn == 0 {
        Some("this model has no MTP head")
    } else {
        None
    };
    let mut k = mtp;
    if let Some(why) = why {
        notes.push(format!("--mtp {mtp}: {why}: decoding without drafts"));
        k = 0;
    }
    Ok((notes, p, k))
}

/// Calibration file for `model` on `backend` and `devices`; CUDA keeps the original name, and a run on several
/// devices has its own file (`-dev0-1`), so it does not replace the one-GPU calibration.
pub(crate) fn calibration_path(model: &Path, backend: &str, devices: &[usize]) -> PathBuf {
    let stem = model
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let mut sfx = if backend == "cuda" {
        String::new()
    } else {
        format!("-{backend}")
    };
    if devices.len() > 1 {
        sfx += &format!(
            "-dev{}",
            devices
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("-")
        );
    }
    rusting_strata::expert_cache::cache_dir().join(format!("strata-{stem}{sfx}.json"))
}

/// The layer shares of `--split` or, without the flag, of `STRATA_SPLIT`, for `n` devices (`None`: not given, or one
/// device).
fn split_arg(flag: Option<&str>, n: usize) -> anyhow::Result<Option<Vec<f64>>> {
    let Some(s) = flag
        .map(String::from)
        .or_else(|| std::env::var("STRATA_SPLIT").ok())
        .filter(|s| !s.is_empty() && n > 1)
    else {
        return Ok(None);
    };
    rusting_strata::gpu_model::split_shares(&s, n).map(Some)
}

/// The layers per device that `calibrate` chose, if file `v` has them for these devices: the same GPU indices and
/// names (`Backend::device`) in the same `--device` order.
pub(crate) fn calibrated_split(v: &serde_json::Value, devices: &[usize], gpus: &[String]) -> Option<Vec<f64>> {
    let s = &v["split"];
    if s["devices"] != json!(devices) || s["gpus"] != json!(gpus) {
        return None;
    }
    let l: Vec<f64> = s["layers"]
        .as_array()?
        .iter()
        .filter_map(|x| x.as_f64())
        .filter(|&x| x > 0.0)
        .collect();
    (l.len() == devices.len()).then_some(l)
}

/// Whether calibration file `v` may be used on `gpu` (`Backend::device`). A file names the GPU it was measured on;
/// one without a name (written before that was recorded, or the driver gave none) is accepted.
pub(crate) fn calibration_fits(v: &serde_json::Value, gpu: &str) -> bool {
    v["gpu"]
        .as_str()
        .is_none_or(|g| g.is_empty() || gpu.is_empty() || g == gpu)
}

/// Values a calibrated chunk may write to the environment. An explicit value set by the user must win, so the
/// caller skips names that are already present.
/// OpenAI stream deltas for tool calls (issue 122): a call not sent yet goes out with its id and name, then the part
/// of its arguments past what `sent` holds. Arguments that do not start with what was sent add nothing.
pub(crate) fn call_deltas(
    calls: &[(String, String)],
    sent: &mut Vec<String>,
    i: impl std::fmt::Display,
) -> Vec<serde_json::Value> {
    let mut v = Vec::new();
    for (k, (f, a)) in calls.iter().enumerate() {
        if k == sent.len() {
            v.push(json!({"index": k, "id": format!("call_{i}_{k}"), "type": "function", "function": {"name": f, "arguments": ""}}));
            sent.push(String::new());
        }
        if a.len() > sent[k].len() && a.starts_with(sent[k].as_str()) {
            v.push(json!({"index": k, "function": {"arguments": &a[sent[k].len()..]}}));
            sent[k] = a.clone();
        }
    }
    v
}

pub(crate) fn chunk_env_updates(
    n: usize,
    present: impl Fn(&str) -> bool,
) -> Vec<(&'static str, String)> {
    if !(1..=(1 << 20)).contains(&n) {
        return vec![];
    }
    ["STRATA_DS_CHUNK", "STRATA_GLM_CHUNK", "STRATA_G4_CHUNK"]
        .into_iter()
        .filter(|k| !present(k))
        .map(|k| (k, n.to_string()))
        .collect()
}

impl Engine {
    fn load_inference_model<'a>(
        &self,
        g: &'a Gguf,
        aux: Option<&'a Gguf>,
    ) -> anyhow::Result<Model<'a>> {
        Model::load_with_matvec(g, aux, &self.lora_specs(), self.fast_cpu && !self.gpu)
    }

    pub fn lora_specs(&self) -> Vec<(String, f32)> {
        self.lora
            .iter()
            .map(|s| {
                if let Some(idx) = s.rfind(':') {
                    if let Ok(scale) = s[idx + 1..].parse::<f32>() {
                        return (s[..idx].to_string(), scale);
                    }
                }
                (s.clone(), 1.0)
            })
            .collect()
    }
}

/// Expert-cache counters summed over the GPU parts (`Runner::finish` and the benchmark JSON share them).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ExpertStats {
    pub(crate) hits: usize,
    pub(crate) misses: usize,
    pub(crate) swaps: usize,
    pub(crate) resident: usize,
    pub(crate) total: usize,
    pub(crate) bytes_per_token: usize,
    /// At least one part has an expert cache.
    pub(crate) cached: bool,
    /// Every part with a cache takes the fully-resident fast path.
    pub(crate) all_fast: bool,
}

/// Round to the one decimal the text block prints, so the JSON carries exactly those digits (no second, different
/// rounding of the raw float).
pub(crate) fn round1(x: f64) -> f64 {
    format!("{x:.1}").parse().unwrap_or(x)
}

/// Mean/min/max of a benchmark series. The text block and the JSON record both read these fields, so the numbers
/// cannot drift apart.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Stat {
    pub(crate) mean: f64,
    pub(crate) min: f64,
    pub(crate) max: f64,
}

impl Stat {
    fn of(v: &[f64]) -> Self {
        if v.is_empty() {
            return Self {
                mean: 0.0,
                min: 0.0,
                max: 0.0,
            };
        }
        // The same fold as the text block always used, so formatting cannot change any printed digit.
        let (lo, hi) = v
            .iter()
            .fold((f64::INFINITY, 0f64), |(a, b), &x| (a.min(x), b.max(x)));
        Self {
            mean: round1(v.iter().sum::<f64>() / v.len() as f64),
            min: round1(lo),
            max: round1(hi),
        }
    }
    /// The `MEAN (MIN-MAX)` field of the `pp …` line.
    fn text(&self) -> String {
        format!("{:.1} ({:.1}-{:.1})", self.mean, self.min, self.max)
    }
}

/// The run-wide values of a `strata bench` invocation (`strata.bench.v1`).
pub(crate) struct BenchMeta<'a> {
    pub(crate) backend: &'a str,
    pub(crate) backend_arg: Option<&'a str>,
    pub(crate) device: &'a [usize],
    pub(crate) model: &'a Path,
    pub(crate) ctx: usize,
    pub(crate) chunk: usize,
    pub(crate) kv: &'a str,
    pub(crate) mtp: usize,
    pub(crate) tg: usize,
    pub(crate) reps: usize,
}

/// One `--pp` length: the two `Stat`s the text prints and what the expert record needs.
pub(crate) struct BenchResult {
    pub(crate) pp: usize,
    pub(crate) prefill: Stat,
    pub(crate) decode: Stat,
    /// Bytes of expert weights one decode token reads (0 without an expert cache: no `expert` object).
    pub(crate) bytes_per_token: usize,
    /// The same median decode rate the `expert traffic:` line prints.
    pub(crate) decode_median: f64,
}

/// The `strata.bench.v1` record. Pure so it can be tested without a model or a GPU.
pub(crate) fn bench_record(
    meta: &BenchMeta,
    results: &[BenchResult],
    expert: Option<&ExpertStats>,
    unix_time: u64,
) -> serde_json::Value {
    let mut v = json!({
        "schema": "strata.bench.v1",
        "unix_time": unix_time,
        "backend": meta.backend,
        "device": meta.device,
        "model": {
            "path": meta.model.display().to_string(),
            "name": meta.model.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        },
        "ctx": meta.ctx,
        "chunk": meta.chunk,
        "kv": meta.kv,
        "mtp": meta.mtp,
        "tg": meta.tg,
        "reps": meta.reps,
    });
    if let Some(b) = meta.backend_arg {
        v["backend_arg"] = json!(b);
    }
    let results: Vec<_> = results.iter().map(|r| {
        let mut o = json!({
            "pp": r.pp,
            "prefill_tok_s": {"mean": r.prefill.mean, "min": r.prefill.min, "max": r.prefill.max},
            "decode_tok_s": {"mean": r.decode.mean, "min": r.decode.min, "max": r.decode.max},
        });
        if r.bytes_per_token > 0 {
            o["expert"] = json!({
                "bytes_per_token": r.bytes_per_token,
                "mb_per_token": round1(r.bytes_per_token as f64 / 1048576.0),
                "gb_per_s": round1(r.bytes_per_token as f64 * r.decode_median / 1e9),
                "at_decode_tok_s": round1(r.decode_median),
            });
        }
        o
    }).collect();
    v["results"] = json!(results);
    if let Some(e) = expert {
        v["expert"] = json!({
            "hit_rate_pct": round1(100.0 * e.hits as f64 / (e.hits + e.misses).max(1) as f64),
            "misses": e.misses,
            "swaps": e.swaps,
            "resident": e.resident,
            "total": e.total,
            "bytes_per_token": e.bytes_per_token,
            "mb_per_token": round1(e.bytes_per_token as f64 / 1048576.0),
        });
    }
    v
}

/// `--json-out` values: a file path, never `-` (stdout keeps the text block).
pub(crate) fn json_out_path(s: &str) -> Result<PathBuf, String> {
    if s == "-" {
        Err("`-` is not a file: stdout carries the text block, give a path".into())
    } else {
        Ok(PathBuf::from(s))
    }
}

#[derive(Subcommand)]
pub(crate) enum Cmd {
    /// Print model config and tensor type histogram.
    Info {
        #[arg(long)]
        model: PathBuf,
    },
    /// Teacher-force token ids; print argmax and top-5 logprobs for each continuation position.
    /// Input JSON: {"prompt": [ids], "continuation": [ids]} ("-" reads stdin).
    Score {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        input: String,
        #[command(flatten)]
        engine: Engine,
    },
    /// Interactive chat on stdin (greedy unless --temp; on the GPU each turn prefills only what follows the previous turn's messages).
    Chat {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        system: Option<String>,
        /// Max tokens per reply.
        #[arg(short, default_value_t = 2048)]
        n: usize,
        /// Image path, data URL or http(s) URL (repeatable), attached to the conversation. Needs --mmproj (or a
        /// sibling mmproj next to the model).
        #[arg(long, action = clap::ArgAction::Append)]
        image: Vec<String>,
        #[command(flatten)]
        engine: Engine,
    },
    /// Print the tokens `serve` answered, by model and by API key name, over all runs. The totals are kept in
    /// usage.json next to the default models folder; delete that file to start again.
    #[command(alias = "statistics")]
    Stats,
    /// Replace this binary with the newest GitHub release (Linux and Windows x86_64). The old one is kept as
    /// `<name>.old`.
    Update {
        /// Only say whether a newer release is out.
        #[arg(long)]
        check: bool,
    },
    /// OpenAI-compatible HTTP server: POST /v1/chat/completions (streaming or not), GET /v1/models.
    /// One request at a time; temperature, top_k, top_p and seed are honored, greedy when left out. A request that
    /// extends the previous one's messages prefills only the new part (usage.prompt_tokens_details.cached_tokens);
    /// one that keeps only the system prompt and tools (a compacted conversation) starts after them.
    /// GET / is a chat page that can also switch between the models in `--models-dir` (POST /api/load), so the
    /// server can start without `--model`.
    Serve {
        #[arg(long)]
        model: Option<PathBuf>,
        /// Folder of .gguf models the chat page offers [default: $XDG_DATA_HOME/rusting_strata/models,
        /// %LOCALAPPDATA%\rusting_strata\models on Windows, else ~/.local/share/rusting_strata/models].
        #[arg(long)]
        models_dir: Option<PathBuf>,
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
        /// Open the chat page in the browser (if the address is taken, open it and exit: strata already runs there).
        #[arg(long)]
        open: bool,
        /// Require `Authorization: Bearer <key>` on every request [default: $STRATA_API_KEY, which keeps the key out
        /// of the process list].
        #[arg(long)]
        api_key: Option<String>,
        /// MCP servers whose tools the chat page may call: a JSON file `{"mcpServers": {"name": {"command": ..,
        /// "args": [..], "env": {..}} | {"url": .., "headers": {..}}}}` [default: $STRATA_MCP, else mcp.json beside the
        /// default models folder]. The servers start when the page first asks for them.
        #[arg(long)]
        mcp: Option<PathBuf>,
        /// Networked cluster config (TOML or JSON). Minimal TOML with node addresses is supported; capabilities can be auto-discovered at handshake.
        #[arg(long)]
        network_config: Option<PathBuf>,
        /// This node's id in --network-config. Optional when the head node can be inferred.
        #[arg(long)]
        node_id: Option<String>,
        #[command(flatten)]
        host: Hosting,
        #[command(flatten)]
        engine: Engine,
    },
    /// Run a worker node for distributed pipeline inference (Phase 5A CLI/config surface; runtime wiring in 5B).
    Worker {
        /// Model GGUF path (local on this worker).
        #[arg(long)]
        model: PathBuf,
        /// Head/API endpoint to register with for auto-discovery (e.g. 192.168.1.10:8080 or 192.168.1.10:9100).
        /// When set, --network-config is optional.
        #[arg(long)]
        head: Option<String>,
        /// Address to listen on for worker/control connections (legacy/config mode).
        #[arg(long, default_value = "0.0.0.0:9100")]
        addr: String,
        /// This node's id. Defaults to hostname.
        #[arg(long)]
        node_id: Option<String>,
        /// Networked cluster config (TOML or JSON). Optional when --head is used.
        #[arg(long)]
        network_config: Option<PathBuf>,
        /// Allow remote shutdown via HTTP POST /shutdown on the worker listen port. Disabled by default.
        #[arg(long, default_value_t = false)]
        allow_remote_shutdown: bool,
        /// Shared key for auto-discovery register/ready when head has --api-key enabled.
        #[arg(long)]
        worker_key: Option<String>,
        #[command(flatten)]
        engine: Engine,
    },
    /// Benchmark a budgeted search over prefill chunk, MTP drafts and the short-prompt threshold on this machine,
    /// and write the best point to the model's calibration file, which later runs read unless flags override.
    Calibrate {
        /// The GGUF to calibrate, or a folder: every model in it (and its subfolders, as the chat page lists them)
        /// is calibrated in turn. With the `spec` subcommand this may be omitted in favour of its own --model.
        #[arg(long)]
        model: Option<PathBuf>,
        /// GPU context length used while measuring and assumed for the results.
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        /// VRAM left free per device, as `--vram-margin`.
        #[arg(long, default_value = "512", value_delimiter = ',')]
        vram_margin: Vec<String>,
        #[arg(long)]
        backend: Option<String>,
        /// GPU index, or several separated by commas (such as 0,1) to calibrate the layer split over those GPUs.
        #[arg(long, default_value = "0", value_delimiter = ',')]
        device: Vec<usize>,
        /// Share of the layers per device, as `--split` of the other commands: calibrate with this split and do not
        /// measure others.
        #[arg(long)]
        split: Option<String>,
        /// Accepted for consistency with the other commands; calibration always uses the base model.
        #[arg(long, value_name = "PATH:SCALE", action = clap::ArgAction::Append)]
        lora: Vec<String>,
        /// KV cache format to calibrate with (q8/q4/q2 leave more VRAM for experts), as `--kv` of the runs that use it.
        #[arg(long, default_value = "f16", value_parser = ["f16", "q8", "q4", "q2"])]
        kv: String,
        /// Accepted for symmetry with the other commands: calibration always runs on the GPU.
        #[arg(long, hide = true)]
        gpu: bool,
        /// Standalone MTP head GGUF, as `--mtp-model` of the runs: calibrate the drafts with it.
        #[arg(long)]
        mtp_model: Option<PathBuf>,
        /// Draft model (DFlash, EAGLE3 or a small model of the same vocabulary), as `--draft-model` of the runs:
        /// calibrate the drafts with it.
        #[arg(long)]
        draft_model: Option<PathBuf>,

        /// Hard cap on benchmark samples: the search stops when this many have been taken, or earlier when it has
        /// converged. One sample benchmarks the whole workload matrix (all --pp lengths of one task).
        #[arg(long, default_value_t = 24)]
        samples: usize,
        /// Benchmark repetitions inside each sample; their mean is used and run-to-run spread is reported.
        #[arg(long, default_value_t = 2)]
        reps: usize,
        /// Extra discarded run before each sample (off by default: it loads the model a second time).
        #[arg(long, default_value_t = 0)]
        warmup: usize,
        /// Prompt depths of the workload matrix, comma-separated.
        #[arg(long, value_delimiter = ',', default_value = "128,512,2048")]
        pp: Vec<usize>,
        /// Tokens greedily decoded per workload.
        #[arg(long, default_value_t = 64)]
        tg: usize,
        /// Prefill chunk sizes to search, comma-separated. [default: 256,512,1024,2048,4096]
        #[arg(long, value_delimiter = ',')]
        chunk_values: Option<Vec<usize>>,
        /// Extra task corpus: `user:PATH` (a prompt file), `coding` or `prose`. Repeatable.
        #[arg(long)]
        task: Vec<String>,
        /// Deterministic seed for the low-discrepancy coarse sweep and the search.
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Print the derived knob space, workload matrix and sample plan, then exit without benchmarking.
        #[arg(long)]
        dry_run: bool,
        /// Per-sample time limit in seconds (0 = no limit). A timeout is recorded as a failed sample.
        #[arg(long, default_value_t = 0)]
        timeout: u64,
        /// Time limit of the search in minutes (0 = none): no sample starts after it, and the best point so far is
        /// written. The baseline comes before it.
        #[arg(long, default_value_t = 30)]
        minutes: u64,
        /// Keep the full benchmark report and sample trace in this directory.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Sweep spec-type and draft settings for different tasks instead of tuning the engine knobs.
        #[command(subcommand)]
        sub: Option<CalibrateSub>,
    },
    /// Check that every Vulkan pipeline this model needs fits the device's `maxComputeSharedMemorySize`, naming the
    /// kernel, specialization, bytes needed and limit when one does not; exits non-zero on overflow. No model is
    /// loaded, no weight uploaded and no pipeline created: it is SPIR-V plus spec-constant arithmetic only.
    Check {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        backend: Option<String>,
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
    /// Speed test: for each prompt length, prefill that many tokens of prose, then greedily decode `tg` more at that
    /// depth. Prints prefill and decode tok/s as mean (min-max) over `reps` runs. `--ctx` grows to fit.
    /// `--json-out PATH` also writes the same numbers as one `strata.bench.v1` JSON object plus a newline (`-` is
    /// rejected: stdout keeps the text block).
    Bench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, value_delimiter = ',', default_value = "512,4096")]
        pp: Vec<usize>,
        #[arg(long, default_value_t = 128)]
        tg: usize,
        #[arg(long, default_value_t = 3)]
        reps: usize,
        #[arg(long, value_parser = json_out_path)]
        json_out: Option<PathBuf>,
        /// Prefill this text file instead of the built-in paragraph (repeated when shorter than `--pp`). The built-in
        /// prose routes few experts; a real prompt shows what a first request costs.
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        #[command(flatten)]
        engine: Engine,
    },
    /// Perplexity over a text file as llama-perplexity computes it: chunks of `ctx-len` tokens, each from an empty
    /// context, scored over their second half (the first half prefilled, the rest decoded token by token).
    /// `--kld-base` writes the log-probabilities in llama-perplexity's format, so
    /// `llama-perplexity -m MODEL --kl-divergence --kl-divergence-base FILE` compares llama.cpp's logits with these
    /// (KLD, top-token agreement and both perplexities) on the same tokens.
    Perplexity {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        file: PathBuf,
        #[arg(long, default_value_t = 512)]
        ctx_len: usize,
        /// Score only the first N chunks.
        #[arg(long)]
        chunks: Option<usize>,
        #[arg(long)]
        kld_base: Option<PathBuf>,
        #[command(flatten)]
        engine: Engine,
    },
    /// Ask for the model, the mode and the main settings in the terminal, then run the command they make.
    Interface {
        /// Folder of .gguf models to list, as `--models-dir` of `serve`.
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },
    /// Text generation (greedy unless --temp).
    Generate {
        #[arg(long)]
        model: PathBuf,
        /// Prompt text ("-" reads stdin; long prompts exceed the 128 KiB argument limit).
        #[arg(long)]
        prompt: String,
        #[arg(short, default_value_t = 32)]
        n: usize,
        /// Image path, data URL or http(s) URL (repeatable). Each is inserted where the prompt has `<image>`;
        /// without placeholders all images are prepended. Needs --mmproj (or a sibling mmproj next to the model).
        #[arg(long, action = clap::ArgAction::Append)]
        image: Vec<String>,
        #[command(flatten)]
        engine: Engine,
    },
}

/// `rustingstrata calibrate spec …`: sweep speculative-decoding settings per task.
#[derive(Subcommand, Clone, Debug)]
pub(crate) enum CalibrateSub {
    /// Measure every combination of spec type, draft count and n-gram size on each task corpus, and store the best
    /// per task in the calibration file. Inkling 2 uses these with (or instead of) a DSpark draft; the main engine
    /// combines them with its MTP head.
    Spec {
        /// The model to sweep (a folder is not accepted: the sweep writes one calibration file).
        #[arg(long)]
        model: PathBuf,
        /// Tasks: `prose`, `coding`, `user:PATH` (a prompt file). Repeatable.
        #[arg(long, value_delimiter = ',', default_value = "prose,coding")]
        tasks: Vec<String>,
        /// Spec types: none, suffix, ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache.
        #[arg(
            long,
            value_delimiter = ',',
            default_value = "none,ngram-simple,ngram-mod,ngram-cache"
        )]
        spec_types: Vec<String>,
        /// Maximum drafts verified per step.
        #[arg(long, value_delimiter = ',', default_value = "4,8,16")]
        draft_max: Vec<usize>,
        /// N-gram lookup key lengths.
        #[arg(long, value_delimiter = ',', default_value = "3,6,12")]
        ngram_n: Vec<usize>,
        /// MTP draft counts to combine with the lookup (main engine only).
        #[arg(long, value_delimiter = ',', default_value = "0,2")]
        mtp: Vec<usize>,
        #[arg(long)]
        draft_model: Option<PathBuf>,
        #[arg(long)]
        backend: Option<String>,
        #[arg(long, value_delimiter = ',', default_value = "0")]
        device: Vec<usize>,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        #[arg(long, default_value = "512")]
        vram_margin: Vec<String>,
        #[arg(long, value_parser = ["f16", "q8", "q4", "q2"], default_value = "f16")]
        kv: String,
        #[arg(long, default_value_t = 512)]
        pp: usize,
        #[arg(long, default_value_t = 128)]
        tg: usize,
        #[arg(long, default_value_t = 3)]
        reps: usize,
        #[arg(long, default_value_t = 24)]
        samples: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
    },
}

fn init_tracing() {
    use tracing_subscriber::EnvFilter;
    let mut filter = std::env::var("RUST_LOG").unwrap_or_else(|_| "info".to_string());
    if std::env::var("STRATA_NET_DEBUG").ok().as_deref() == Some("1")
        && !filter.contains("strata::net")
    {
        filter = format!("{filter},strata::net=debug");
    }
    let _ = tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::new(filter))
        .with_target(false)
        .try_init();
}

fn main() {
    init_tracing();
    if let Err(e) = start() {
        say!("error: {e:#}");
        std::process::exit(1);
    }
}

/// `--preset FILE` of any command, and the flags it set that the command line did not (`settings_line`).
static PRESET: std::sync::OnceLock<(PathBuf, Vec<String>)> = std::sync::OnceLock::new();

/// `--preset FILE`: the preset's flags, put before the command line's own, which win over them. A preset has
/// `name = value` lines with the names of the flags (`ctx = 32768`, `kv = "q8"`, `fixed_experts = true`,
/// `device = [0, 1]`) and `#` comments. A key that is a flag of another command is skipped, so one preset serves
/// `serve`, `chat` and `calibrate`; a key that is no flag at all is an error.
pub(crate) fn expand_preset(args: Vec<std::ffi::OsString>) -> anyhow::Result<Vec<std::ffi::OsString>> {
    let s: Vec<String> = args
        .iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    let Some(i) = s
        .iter()
        .position(|a| a == "--preset" || a.starts_with("--preset="))
    else {
        return Ok(args);
    };
    let path = PathBuf::from(match s[i].strip_prefix("--preset=") {
        Some(p) => p,
        None => s.get(i + 1).context("--preset needs a file")?,
    });
    let root = <Cli as clap::CommandFactory>::command();
    let sub = s
        .get(1)
        .and_then(|n| root.find_subcommand(n))
        .with_context(|| {
            format!(
                "--preset goes after a command, as in `rustingstrata serve --preset {}`",
                path.display()
            )
        })?;
    let find = |c: &clap::Command, k: &str| {
        c.get_arguments()
            .find(|a| {
                a.get_long() == Some(k) || a.get_all_aliases().is_some_and(|v| v.contains(&k))
            })
            .cloned()
    };
    let given: Vec<clap::Id> = s[2..]
        .iter()
        .filter_map(|a| a.strip_prefix("--"))
        .filter_map(|a| find(sub, a.split('=').next().unwrap_or(a)))
        .map(|a| a.get_id().clone())
        .collect();
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("--preset {}", path.display()))?;
    let (mut out, mut set) = (args[..2].to_vec(), vec![]);
    for (n, k, vals) in parse_preset(&text).with_context(|| path.display().to_string())? {
        let key = k.replace('_', "-");
        let Some(a) = find(sub, &key) else {
            anyhow::ensure!(
                root.get_subcommands().any(|c| find(c, &key).is_some()),
                "{}:{n}: `{k}` is not a flag of any command",
                path.display()
            );
            continue;
        };
        if given.contains(a.get_id()) {
            continue;
        }
        if a.get_action().takes_values() {
            out.extend(vals.iter().map(|v| format!("--{key}={v}").into()));
        } else if vals == ["true"] {
            out.push(format!("--{key}").into());
        } else {
            anyhow::ensure!(
                vals == ["false"],
                "{}:{n}: `{k}` is true or false",
                path.display()
            );
        }
        set.push(key);
    }
    out.extend_from_slice(&args[2..]);
    let _ = PRESET.set((path, set));
    Ok(out)
}

/// The lines of a preset: (line number, name, values). A value is a number, `true`/`false`, a word, a string in `"`
/// (with `\\` and `\"`) or `'`, or a list of them in `[...]`.
pub(crate) fn parse_preset(text: &str) -> anyhow::Result<Vec<(usize, String, Vec<String>)>> {
    let mut out = vec![];
    for (n, l) in text.lines().enumerate().map(|(n, l)| (n + 1, l.trim())) {
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let (k, v) = l
            .split_once('=')
            .with_context(|| format!("line {n}: `name = value`, not {l:?}"))?;
        let k = k.trim();
        anyhow::ensure!(
            !k.is_empty()
                && k.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b)),
            "line {n}: bad name {k:?}"
        );
        let vals = preset_values(v.trim())
            .with_context(|| format!("line {n}: bad value {:?}", v.trim()))?;
        out.push((n, k.to_string(), vals));
    }
    Ok(out)
}

pub(crate) fn preset_values(v: &str) -> Option<Vec<String>> {
    let mut c = v.chars().peekable();
    let array = c.next_if_eq(&'[').is_some();
    let mut out = vec![];
    loop {
        while c
            .next_if(|ch| ch.is_whitespace() || array && *ch == ',')
            .is_some()
        {}
        match c.peek().copied() {
            Some(']') if array => {
                c.next();
                break;
            }
            None | Some('#') if !array => break,
            None | Some('#') => return None,
            Some(q @ ('"' | '\'')) => {
                c.next();
                let mut s = String::new();
                loop {
                    match c.next()? {
                        ch if ch == q => break,
                        '\\' if q == '"' => s.push(c.next()?),
                        ch => s.push(ch),
                    }
                }
                out.push(s);
            }
            Some(_) => out.push(
                std::iter::from_fn(|| c.next_if(|ch| !ch.is_whitespace() && !"],#".contains(*ch)))
                    .collect(),
            ),
        }
        if !array {
            break;
        }
    }
    while c.next_if(|ch| ch.is_whitespace()).is_some() {}
    (c.peek().is_none_or(|&ch| ch == '#') && (array || out.len() == 1 && !out[0].is_empty()))
        .then_some(out)
}

/// `text` with each `key = value` line of `set` replaced, or added at the end (`calibrate --preset`).
pub(crate) fn set_preset_keys(text: &str, set: &[(&str, String)]) -> String {
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    for (k, v) in set {
        let line = format!("{k} = {v}");
        let same = |l: &String| {
            l.split_once('=').is_some_and(|(a, _)| {
                a.trim().replace('-', "_") == k.replace('-', "_")
                    && !a.trim_start().starts_with('#')
            })
        };
        match lines.iter().position(same) {
            Some(i) => lines[i] = line,
            None => lines.push(line),
        }
    }
    lines.join("\n") + "\n"
}

/// Where a tuning value came from, for `settings_line`.
fn setting_source(key: &str, given: bool, calibrated: bool) -> &'static str {
    if given {
        if PRESET
            .get()
            .is_some_and(|(_, k)| k.iter().any(|k| k == key))
        {
            "preset"
        } else {
            "flag"
        }
    } else if calibrated {
        "calibration"
    } else {
        "default"
    }
}

/// The command line, with `--preset` on every command (`expand_preset` has read it).
pub(crate) fn cli_command() -> clap::Command {
    <Cli as clap::CommandFactory>::command().mut_subcommands(|c| c.arg(clap::Arg::new("preset").long("preset").value_name("FILE")
        .help("Read flags from FILE (`name = value` lines, see docs/USAGE.md); flags given here win")))
}

fn start() -> anyhow::Result<()> {
    let m = cli_command().get_matches_from(expand_preset(std::env::args_os().collect())?);
    if let Some((_, sm)) = m.subcommand()
        && let Ok(Some(&n)) = sm.try_get_one::<usize>("ctx")
        && sm.value_source("ctx") == Some(clap::parser::ValueSource::CommandLine)
    {
        rusting_strata::CTX.store(n, std::sync::atomic::Ordering::Relaxed);
    }
    // Read by `Gguf::open`, which every command calls before it looks at its engine flags.
    if let Some((_, sm)) = m.subcommand()
        && let Ok(Some(p)) = sm.try_get_one::<PathBuf>("ple")
    {
        // SAFETY: no other thread runs yet.
        unsafe { std::env::set_var("STRATA_PLE", p) };
    }
    let Some(cmd) = <Cli as clap::FromArgMatches>::from_arg_matches(&m)
        .unwrap_or_else(|e| e.exit())
        .cmd
    else {
        // Started without arguments, as by a double click: keep the window open on an error so it can be read.
        let Some(Cmd::Serve {
            model,
            models_dir,
            addr,
            api_key,
            mcp,
            network_config,
            node_id,
            open,
            host,
            mut engine,
        }) = Cli::parse_from(["rustingstrata", "serve", "--gpu", "--open"]).cmd
        else {
            unreachable!()
        };
        engine.cpu_fallback = true;
        let r = run(Cmd::Serve {
            model,
            models_dir,
            addr,
            api_key,
            mcp,
            network_config,
            node_id,
            open,
            host,
            engine,
        });
        if let Err(e) = &r {
            say!("error: {e:#}\npress Enter to close");
            let _ = std::io::stdin().read_line(&mut String::new());
            std::process::exit(1);
        }
        return r;
    };
    run(cmd)
}

use worker_cmd::{
    run_worker, worker_node_weight, worker_select_model_spec, worker_validate_model_compat,
};

fn run(cmd: Cmd) -> anyhow::Result<()> {
    // The CPU kernels are chosen at compile time. A build without AVX2 (RUSTFLAGS in the environment replaces
    // .cargo/config.toml's target-cpu=native) runs MoE experts that miss the VRAM cache about 10x slower (#44).
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if std::arch::is_x86_feature_detected!("avx2") {
        say!(
            "warning: this binary was built without AVX2 but this CPU has it: CPU work is about 10x slower. Rebuild with \
                   RUSTFLAGS=\"-C target-cpu=native\" (or x86-64-v3), or use a release binary."
        );
    }
    match cmd {
        Cmd::Stats => {
            let f = usage_file();
            let u = serve::Usage::load(&f)?;
            if u.models.is_empty() {
                println!("no requests recorded yet in {}", f.display());
            } else {
                print!("{}", u.table());
                println!("({})", f.display());
            }
        }
        Cmd::Update { check } => rusting_strata::update::run(check)?,
        Cmd::Info { model } => {
            let g = Gguf::open(&model)?;
            println!("{:#?}", ModelConfig::from_gguf(&g)?);
            let mut hist = BTreeMap::<String, usize>::new();
            for t in g.tensors.values() {
                let name = GgmlType::from_u32(t.ty)
                    .map(|ty| ty.name().to_string())
                    .unwrap_or(format!("type{}", t.ty));
                *hist.entry(name).or_default() += 1;
            }
            for (ty, n) in hist {
                println!("{n:5} {ty}");
            }
        }
        Cmd::Score {
            model,
            input,
            mut engine,
        } => {
            let text = if input == "-" {
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s)?;
                s
            } else {
                std::fs::read_to_string(&input)?
            };
            let v: serde_json::Value = serde_json::from_str(&text)?;
            let ids = |k: &str| -> anyhow::Result<Vec<u32>> {
                v[k].as_array()
                    .with_context(|| format!("missing {k}"))?
                    .iter()
                    .map(|x| {
                        x.as_u64()
                            .and_then(|x| u32::try_from(x).ok())
                            .context("bad id")
                    })
                    .collect()
            };
            let (prompt, cont) = (ids("prompt")?, ids("continuation")?);
            anyhow::ensure!(
                !prompt.is_empty() && !cont.is_empty(),
                "empty prompt or continuation"
            );
            let g = Gguf::open(&model)?;
            // Kolibri and Inkling 2 have their own forwards: the continuation goes in a token at a time.
            macro_rules! score_tokenwise { ($chat:path, $model:path) => {{
                use $chat as chat; use $model as Fwd;
                engine.ds_env()?;
                chat::gpu_defaults();
                let mut m = Fwd::new(&g)?;
                let (mut argmax, mut top5) = (Vec::new(), Vec::new());
                let mut logits = m.prefill(&prompt);
                for i in 0..cont.len() {
                    if i > 0 { logits = m.step(cont[i - 1]); }
                    let lse = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    let lse = lse + logits.iter().map(|x| (x - lse).exp()).sum::<f32>().ln();
                    argmax.push(ops::argmax(&logits));
                    top5.push(ops::top_k(&logits, 5).into_iter().map(|j| (j, logits[j] - lse)).collect::<Vec<_>>());
                }
                println!("{}", serde_json::json!({"argmax": argmax, "top5": top5}));
                return Ok(());
            }} }
            let arch = g
                .get("general.architecture")
                .ok()
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if arch == rusting_strata::kolibri::ARCH {
                score_tokenwise!(
                    rusting_strata::kolibri::chat,
                    rusting_strata::kolibri::forward::KolibriModel
                )
            }
            if arch == rusting_strata::gigachat4::ARCH {
                score_tokenwise!(
                    rusting_strata::gigachat4::chat,
                    rusting_strata::gigachat4::forward::GigaChat4Model
                )
            }
            if rusting_strata::inkling2::is_arch(arch) {
                score_tokenwise!(
                    rusting_strata::inkling2::chat,
                    rusting_strata::inkling2::forward::Inkling2Model
                )
            }
            let aux_g = open_mtp_gguf(engine.aux_model_path())?;
            let m = Model::load_with_aux(&g, aux_g.as_ref(), &engine.lora_specs())?;
            if let Some(&t) = prompt
                .iter()
                .chain(&cont)
                .find(|&&t| t as usize >= m.cfg.n_vocab)
            {
                anyhow::bail!(
                    "token id {t} out of range (vocabulary has {} tokens)",
                    m.cfg.n_vocab
                );
            }
            let mut r = engine.runner(&m, &model)?;
            let feed: Vec<u32> = prompt
                .iter()
                .chain(&cont[..cont.len() - 1])
                .copied()
                .collect();
            let (mut argmax, mut top5) = (Vec::new(), Vec::new());
            let mut logits = r.prefill(&prompt)?;
            for i in prompt.len() - 1..feed.len() {
                if i >= prompt.len() {
                    logits = r.step(feed[i])?;
                }
                let lse = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let lse = lse + logits.iter().map(|x| (x - lse).exp()).sum::<f32>().ln();
                argmax.push(ops::argmax(&logits));
                top5.push(
                    ops::top_k(&logits, 5)
                        .into_iter()
                        .map(|j| (j, logits[j] - lse))
                        .collect::<Vec<_>>(),
                );
            }
            r.finish()?;
            println!("{}", serde_json::json!({"argmax": argmax, "top5": top5}));
        }
        Cmd::Generate {
            model,
            prompt,
            n,
            image,
            mut engine,
        } => {
            engine.own_calib(&model);
            let _ = effective_kv(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
            engine.ds_env()?;
            let g = Gguf::open(&model)?;
            engine.own_warn(&g);
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("gemma4") {
                let prompt = if prompt == "-" {
                    let mut s = String::new();
                    std::io::stdin().read_to_string(&mut s)?;
                    s
                } else {
                    prompt
                };
                if image.is_empty() {
                    return rusting_strata::gemma4::generate(&g, &prompt, n);
                }
                let mmproj = engine.mmproj_for(&model);
                let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                let input = load_images(mmproj, &image)?;
                return rusting_strata::gemma4::generate_image(
                    &g,
                    &prompt,
                    &input.grids,
                    &input.embeddings,
                    n,
                );
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("glm5-next") {
                anyhow::ensure!(image.is_empty(), "--image is not supported for glm5-next");
                let prompt = if prompt == "-" {
                    let mut s = String::new();
                    std::io::stdin().read_to_string(&mut s)?;
                    s
                } else {
                    prompt
                };
                return rusting_strata::glm::generate(&g, &prompt, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("deepseek41") {
                anyhow::ensure!(image.is_empty(), "--image is not supported for deepseek41");
                let prompt = if prompt == "-" {
                    let mut s = String::new();
                    std::io::stdin().read_to_string(&mut s)?;
                    s
                } else {
                    prompt
                };
                return rusting_strata::deepseek::chat::generate(&g, &prompt, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str())
                == Some(rusting_strata::hy4::ARCH)
            {
                anyhow::ensure!(image.is_empty(), "--image is not supported for hy_v4_flash");
                let prompt = if prompt == "-" {
                    let mut s = String::new();
                    std::io::stdin().read_to_string(&mut s)?;
                    s
                } else {
                    prompt
                };
                return rusting_strata::hy4::chat::generate(&g, &prompt, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str())
                == Some(rusting_strata::gigachat4::ARCH)
            {
                anyhow::ensure!(image.is_empty(), "--image is not supported for gigachat4");
                let prompt = if prompt == "-" {
                    let mut s = String::new();
                    std::io::stdin().read_to_string(&mut s)?;
                    s
                } else {
                    prompt
                };
                return rusting_strata::gigachat4::chat::generate(&g, &prompt, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str())
                == Some(rusting_strata::kolibri::ARCH)
            {
                anyhow::ensure!(image.is_empty(), "--image is not supported for kolibri1");
                let prompt = if prompt == "-" {
                    let mut s = String::new();
                    std::io::stdin().read_to_string(&mut s)?;
                    s
                } else {
                    prompt
                };
                return rusting_strata::kolibri::chat::generate(&g, &prompt, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str())
                == Some(rusting_strata::raon::ARCH)
            {
                anyhow::ensure!(image.is_empty(), "--image is not supported for raon1");
                let prompt = if prompt == "-" {
                    let mut s = String::new();
                    std::io::stdin().read_to_string(&mut s)?;
                    s
                } else {
                    prompt
                };
                return rusting_strata::raon::chat::generate(
                    &g,
                    &prompt,
                    n,
                    engine.draft_model.as_deref(),
                );
            }
            if g.get("general.architecture")
                .ok()
                .and_then(|v| v.as_str())
                .is_some_and(rusting_strata::inkling2::is_arch)
            {
                let prompt = if prompt == "-" {
                    let mut s = String::new();
                    std::io::stdin().read_to_string(&mut s)?;
                    s
                } else {
                    prompt
                };
                let max_ctx = 0;
                let mmproj = engine.mmproj_for(&model);
                let opts = rusting_strata::inkling2::chat::Inkling2Opts {
                    max_ctx,
                    sampler: engine.sampler(),
                    thinking_budget: engine.thinking_budget,
                    think_default: engine.think_default,
                    mmproj: mmproj.clone(),
                    draft_model: engine.draft_model.clone(),
                    ngram_cfg: engine.ngram_config()?,
                };
                if image.is_empty() {
                    return rusting_strata::inkling2::chat::generate_opts(&g, &prompt, n, opts);
                }
                let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                let input = load_images(mmproj, &image)?;
                return rusting_strata::inkling2::chat::generate_image_opts(
                    &g,
                    &prompt,
                    Some((&input.grids, &input.embeddings)),
                    n,
                    opts,
                );
            }
            let aux_g = open_mtp_gguf(engine.aux_model_path())?;
            let m = engine.load_inference_model(&g, aux_g.as_ref())?;
            let tok = Tokenizer::from_gguf(&g)?;
            let prompt = if prompt == "-" {
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s)?;
                s
            } else {
                prompt
            };
            let vision_prompt = if image.is_empty() {
                None
            } else {
                let mmproj = engine.mmproj_for(&model);
                let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                let input = load_images(mmproj, &image)?;
                Some((build_image_prompt(&tok, &input, &image, &prompt)?, input))
            };
            let ids = tok.encode(&prompt)?;
            anyhow::ensure!(!ids.is_empty() || vision_prompt.is_some(), "empty prompt");
            let mut r = engine.runner(&m, &model)?;
            let t0 = Instant::now();
            let (logits, n_prompt) = match vision_prompt {
                None => (r.prefill(&ids)?, ids.len()),
                Some((p, input)) => (r.chat_image(&p, &input.embeddings)?, p.ids.len()),
            };
            let t1 = Instant::now();
            let (cpu0, split0) = (r.cpu_secs(), r.split_secs());
            let cap = room(&engine, n_prompt, n);
            let think_cap = Some((
                prompt.trim_end().ends_with("<think>"),
                engine.thinking_budget,
            ));
            let (out, _) = decode(
                &mut r,
                &tok,
                engine.mtp() > 0,
                &mut engine.sampler(),
                logits,
                cap,
                think_cap,
                &mut |t| {
                    print!("{t}");
                    std::io::stdout().flush()?;
                    Ok(false)
                },
            )?;
            let (pp, tg) = ((t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64());
            if out.len() == cap && cap < n {
                eprint!(
                    "\n(stopped: the context is full at {} tokens; raise --ctx)",
                    engine.ctx
                );
            }
            say!(
                "\nprompt {} tok {:.2} tok/s | gen {} tok {:.2} tok/s",
                n_prompt,
                n_prompt as f64 / pp,
                out.len(),
                out.len() as f64 / tg
            );
            if engine.gpu {
                say!(
                    "CPU expert compute, share of gen time: {:.1}%",
                    100.0 * (r.cpu_secs() - cpu0) / tg
                );
            }
            let ms = |s: f64| 1e3 * s / out.len().max(1) as f64;
            for (i, ((a, b), (a0, b0))) in r.split_secs().into_iter().zip(split0).enumerate() {
                say!(
                    "device {i}: {:.2} ms/token forward, {:.2} ms/token copy to the next device",
                    ms(a - a0),
                    ms(b - b0)
                );
            }
            if !r.split_secs().is_empty() {
                say!("gen total {:.2} ms/token", ms(tg));
            }
            r.finish()?;
        }
        Cmd::Perplexity {
            model,
            file,
            ctx_len: n,
            chunks,
            kld_base,
            mut engine,
        } => {
            let g = Gguf::open(&model)?;
            let tok = Tokenizer::from_gguf(&g)?;
            // ponytail: no BOS at chunk starts (llama-perplexity adds one where the vocabulary asks for it; Qwen does not)
            let ids = tok.encode(&std::fs::read_to_string(&file)?)?;
            let n_chunk = (ids.len() / n).min(chunks.unwrap_or(usize::MAX));
            anyhow::ensure!(
                n >= 4 && n_chunk > 0,
                "{} tokens: need at least one chunk of --ctx-len {n} (>= 4)",
                ids.len()
            );
            engine.ctx = engine.ctx.max(n);
            // Inkling 2 runs its own forward (`Model` does not load that architecture); it scores the same way, so
            // `--kld-base` compares it with another build the same as it compares llama.cpp with the others.
            let mut ink = if g
                .get("general.architecture")
                .ok()
                .and_then(|v| v.as_str())
                .is_some_and(rusting_strata::inkling2::is_arch)
            {
                rusting_strata::inkling2::chat::gpu_defaults();
                engine.ds_env()?;
                Some(rusting_strata::inkling2::forward::Inkling2Model::new_with_ctx(&g, n)?)
            } else {
                None
            };
            let aux_g = if ink.is_none() {
                open_mtp_gguf(engine.aux_model_path())?
            } else {
                None
            };
            let m = if ink.is_none() {
                Some(Model::load_with_aux(
                    &g,
                    aux_g.as_ref(),
                    &engine.lora_specs(),
                )?)
            } else {
                None
            };
            let mut r = match &m {
                Some(m) => Some(engine.runner(m, &model)?),
                None => None,
            };
            let nv = match (&ink, &m) {
                (Some(im), _) => im.cfg.n_vocab,
                (_, Some(m)) => m.cfg.n_vocab,
                _ => unreachable!(),
            };
            let mut out = kld_base
                .map(|p| std::fs::File::create(p).map(std::io::BufWriter::new))
                .transpose()?;
            if let Some(o) = &mut out {
                o.write_all(b"_logits_")?;
                for v in [n, nv, n_chunk] {
                    o.write_all(&(v as u32).to_le_bytes())?;
                }
                for &t in &ids[..n_chunk * n] {
                    o.write_all(&t.to_le_bytes())?;
                }
            }
            let (mut nll, mut count, mut row) = (0f64, 0usize, Vec::new());
            let first = n / 2;
            for c in ids.chunks_exact(n).take(n_chunk) {
                let mut logits = match (&mut ink, &mut r) {
                    (Some(im), _) => {
                        im.reset();
                        im.prefill(&c[..=first])
                    }
                    (_, Some(run)) => {
                        run.reset()?;
                        run.prefill(&c[..=first])?
                    }
                    _ => unreachable!(),
                };
                for i in first..n - 1 {
                    if i > first {
                        logits = match (&mut ink, &mut r) {
                            (Some(im), _) => im.step(c[i]),
                            (_, Some(run)) => run.step(c[i])?,
                            _ => unreachable!(),
                        };
                    }
                    anyhow::ensure!(
                        logits.len() == nv,
                        "{} logits, vocabulary {nv}",
                        logits.len()
                    );
                    nll += log_probs(&logits, c[i + 1], &mut row);
                    if let Some(o) = &mut out {
                        for v in &row {
                            o.write_all(&v.to_le_bytes())?;
                        }
                    }
                    count += 1;
                }
                eprint!(
                    "[{}]{:.4},",
                    count / (n - 1 - first),
                    (nll / count as f64).exp()
                );
            }
            if let Some(o) = &mut out {
                o.flush()?;
            }
            println!(
                "\nPPL = {:.4} over {n_chunk} chunks of {n} tokens ({count} scored)",
                (nll / count as f64).exp()
            );
            if let Some(run) = &mut r {
                run.finish()?;
            }
        }
        Cmd::Bench {
            model,
            pp,
            tg,
            reps,
            json_out,
            prompt_file,
            mut engine,
        } => {
            let _ = effective_kv(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
            if let Some(f) = &prompt_file {
                let text = std::fs::read_to_string(f)
                    .with_context(|| format!("--prompt-file {}", f.display()))?;
                anyhow::ensure!(
                    !text.trim().is_empty(),
                    "--prompt-file {} is empty",
                    f.display()
                );
                let _ = BENCH_TEXT.set(text);
            }
            let g = Gguf::open(&model)?;
            engine.own_warn(&g);
            engine.ctx = engine.ctx.max(pp.iter().max().unwrap_or(&0) + tg);
            if let Some(arch) = g.get("general.architecture").ok().and_then(|v| v.as_str()) {
                if arch == "deepseek41"
                    || arch == "glm5-next"
                    || arch == "gemma4"
                    || arch == rusting_strata::hy4::ARCH
                    || arch == rusting_strata::kolibri::ARCH
                    || arch == rusting_strata::gigachat4::ARCH
                    || arch == rusting_strata::raon::ARCH
                    || rusting_strata::inkling2::is_arch(arch)
                {
                    engine.ds_env()?;
                    // A --ctx below the test grows to fit it, as on the main engine.
                    if rusting_strata::CTX.load(std::sync::atomic::Ordering::Relaxed) != 0 {
                        rusting_strata::CTX.store(engine.ctx, std::sync::atomic::Ordering::Relaxed);
                    }
                    return if arch == "deepseek41" {
                        bench_deepseek(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == "gemma4" {
                        bench_gemma4(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == rusting_strata::hy4::ARCH
                        || arch == rusting_strata::kolibri::ARCH
                        || arch == rusting_strata::gigachat4::ARCH
                        || arch == rusting_strata::raon::ARCH
                    {
                        anyhow::bail!("bench for arch {arch} is not implemented in this build")
                    } else if rusting_strata::inkling2::is_arch(arch) {
                        bench_inkling2(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else {
                        bench_glm(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    };
                }
            }
            let aux_g = open_mtp_gguf(engine.aux_model_path())?;
            let m = engine.load_inference_model(&g, aux_g.as_ref())?;
            let tok = Tokenizer::from_gguf(&g)?;
            let mut r = engine.runner(&m, &model)?;
            let mut results = Vec::with_capacity(pp.len());
            for n in pp {
                let ids = prose(&tok, n)?;
                let (mut p, mut d) = (Vec::new(), Vec::new());
                for _ in 0..reps {
                    r.reset()?;
                    let t = Instant::now();
                    let l = r.prefill(&ids)?;
                    p.push(n as f64 / t.elapsed().as_secs_f64());
                    let t = Instant::now();
                    let k = decode(
                        &mut r,
                        &tok,
                        engine.mtp() > 0,
                        &mut Sampler::greedy(),
                        l,
                        tg,
                        None,
                        &mut |_| Ok(false),
                    )?
                    .0
                    .len();
                    d.push(k as f64 / t.elapsed().as_secs_f64());
                }
                let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
                println!(
                    "pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s",
                    prefill.text(),
                    decode_stat.text()
                );
                // R3: the attained expert-read bandwidth (bytes per token x tokens per second), against the ~900 GB/s
                // of the V100, for the prefetch decision the window records.
                let eb = r.expert_bytes_per_token();
                let mid = if eb > 0 {
                    let mid = {
                        let mut v = d.clone();
                        v.sort_by(f64::total_cmp);
                        v[v.len() / 2]
                    };
                    say!(
                        "expert traffic: {:.1} MB/token -> {:.1} GB/s at {mid:.1} tok/s",
                        eb as f64 / 1048576.0,
                        eb as f64 * mid / 1e9
                    );
                    mid
                } else {
                    0.0
                };
                results.push(BenchResult {
                    pp: n,
                    prefill,
                    decode: decode_stat,
                    bytes_per_token: eb,
                    decode_median: mid,
                });
            }
            r.finish()?;
            // After `finish()`: the expert counters are final, and the record cannot reorder `save_profile()`.
            if let Some(path) = json_out {
                let device: &[usize] = if r.backend_name() == "cpu" {
                    &[]
                } else {
                    &engine.device
                };
                let meta = BenchMeta {
                    backend: r.backend_name(),
                    backend_arg: engine.backend.as_deref(),
                    device,
                    model: &model,
                    ctx: engine.ctx,
                    chunk: engine.chunk(),
                    kv: &engine.kv,
                    mtp: engine.mtp(),
                    tg,
                    reps,
                };
                let unix_time = SystemTime::now()
                    .duration_since(SystemTime::UNIX_EPOCH)
                    .map_or(0, |d| d.as_secs());
                let mut record =
                    bench_record(&meta, &results, r.expert_summary().as_ref(), unix_time);
                // The arch-specific benchners print this; putting it in the JSON too gives tools one reliable source.
                let drafts = if let Runner::Gpu(g) = &r {
                    g.drafts
                } else {
                    (0, 0)
                };
                record["drafts"] = json!({"made": drafts.0, "accepted": drafts.1});
                let mut line = serde_json::to_string(&record)?;
                line.push('\n');
                std::fs::write(&path, line)
                    .with_context(|| format!("writing the JSON record to {}", path.display()))?;
            }
        }
        Cmd::Calibrate {
            model,
            ctx,
            vram_margin,
            backend,
            device,
            split,
            kv,
            lora,
            gpu: _,
            mtp_model,
            draft_model,
            samples,
            reps,
            warmup,
            pp,
            tg,
            chunk_values,
            task,
            seed,
            dry_run,
            timeout,
            minutes,
            out,
            sub,
        } => {
            set_kv_env_for(&kv, None, None)?; // read by Gpu::new and Vk::new; expands turbo pair aliases
            anyhow::ensure!(
                PRESET.get().is_none() || !model.as_ref().is_some_and(|m| m.is_dir()),
                "--preset holds the tuning of one model: give --model a file, not a folder"
            );
            if !lora.is_empty() {
                say!("note: --lora is ignored by calibrate; calibration uses the base model");
            }
            if split.is_some() {
                say!("note: --split is ignored by calibrate; measurements use the free-VRAM split");
            }

            if let Some(CalibrateSub::Spec {
                model,
                tasks,
                spec_types,
                draft_max,
                ngram_n,
                mtp,
                draft_model,
                backend,
                device,
                ctx,
                vram_margin,
                kv,
                pp,
                tg,
                reps,
                samples,
                seed,
                out,
                dry_run,
            }) = sub
            {
                let mut s = CalibSettings::new(model);
                s.backend = backend;
                s.device = device;
                s.vram_margin = vram_margin;
                s.kv = kv;
                s.ctx = ctx;
                s.tasks = tasks;
                s.spec_types = spec_types;
                s.draft_max = draft_max;
                s.ngram_n = ngram_n;
                s.mtp_values = mtp;
                s.pp = vec![pp];
                s.tg = tg;
                s.reps = reps;
                s.samples = samples;
                s.seed = seed;
                s.out = out;
                s.dry_run = dry_run;
                s.aux = draft_model.map(|p| ("--draft-model", p));
                ensure_spec_defaults(&mut s);
                return calibrate_spec(&s);
            }

            let Some(model) = model else {
                anyhow::bail!("--model PATH is required (or use `calibrate spec --model PATH`)")
            };
            let mut settings = CalibSettings::new(model.clone());
            settings.backend = backend;
            settings.device = device;
            settings.vram_margin = vram_margin;
            settings.kv = kv;
            settings.chunk_values =
                chunk_values.unwrap_or_else(|| vec![256, 512, 1024, 2048, 4096]);
            settings.ctx = ctx;
            settings.aux = draft_model
                .map(|p| ("--draft-model", p))
                .or_else(|| mtp_model.map(|p| ("--mtp-model", p)));
            settings.samples = samples;
            settings.reps = reps;
            settings.warmup = warmup;
            settings.pp = pp;
            settings.tg = tg;
            settings.tasks = task;
            settings.seed = seed;
            settings.dry_run = dry_run;
            settings.timeout = timeout;
            settings.minutes = minutes;
            settings.out = out;
            if settings.pp.is_empty() || settings.pp.iter().any(|&n| n == 0) {
                anyhow::bail!("--pp needs at least one positive prompt depth");
            }
            if settings.samples == 0 {
                anyhow::bail!("--samples must be positive");
            }
            if !model.is_dir() {
                return calibrate_v2(&settings);
            }
            let list = rusting_strata::serve::list_models(&model);
            anyhow::ensure!(!list.is_empty(), "no .gguf models in {}", model.display());
            anyhow::ensure!(
                settings.aux.is_none(),
                "--mtp-model and --draft-model belong to one model: give --model a file"
            );
            let mut failed = vec![];
            for (k, (id, path, _)) in list.iter().enumerate() {
                say!("calibrate {}/{}: {id}", k + 1, list.len());
                settings.model = path.clone();
                if let Err(e) = calibrate_v2(&settings) {
                    say!("calibrate {id}: failed: {e:#}");
                    failed.push(id.as_str());
                }
            }
            anyhow::ensure!(
                failed.is_empty(),
                "calibration failed for {}",
                failed.join(", ")
            );
        }
        Cmd::Check {
            model,
            backend,
            device,
        } => {
            let g = Gguf::open(&model)?;
            if g.get("general.architecture")
                .ok()
                .and_then(|v| v.as_str())
                .is_some_and(rusting_strata::inkling2::is_arch)
            {
                let m = rusting_strata::inkling2::forward::Inkling2Model::new(&g)?;
                println!(
                    "check: inkling2 ok: {} layers ({} layer runs a token), {} experts ({} used), {} tensors, every tensor of the forward is present",
                    m.cfg.n_layer,
                    m.cfg.n_slot(),
                    m.cfg.n_expert,
                    m.cfg.n_used,
                    g.tensors.len()
                );
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str())
                == Some(rusting_strata::hy4::ARCH)
            {
                let m = rusting_strata::hy4::forward::Hy4Model::new(&g)?;
                println!(
                    "check: hy_v4_flash ok: {} layers, {} experts ({} used), {} tensors, every tensor of the forward is present",
                    m.cfg.n_layer,
                    m.cfg.n_expert,
                    m.cfg.n_used,
                    g.tensors.len()
                );
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str())
                == Some(rusting_strata::gigachat4::ARCH)
            {
                let m = rusting_strata::gigachat4::forward::GigaChat4Model::new(&g)?;
                println!(
                    "check: gigachat4 ok: {} layers, {} experts ({} used), {} tensors, every tensor of the forward is present",
                    m.cfg.n_layer,
                    m.cfg.n_expert,
                    m.cfg.n_used,
                    g.tensors.len()
                );
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str())
                == Some(rusting_strata::kolibri::ARCH)
            {
                let m = rusting_strata::kolibri::forward::KolibriModel::new(&g)?;
                println!(
                    "check: kolibri1 ok: {} layers, {} experts ({} used), {} tensors, every tensor of the forward is present",
                    m.cfg.n_layer,
                    m.cfg.n_expert,
                    m.cfg.n_used,
                    g.tensors.len()
                );
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str())
                == Some(rusting_strata::raon::ARCH)
            {
                let m = rusting_strata::raon::forward::RaonModel::new(&g)?;
                println!(
                    "check: raon1 ok: {} layers, {} experts ({} used), {} tensors, every tensor of the forward is present",
                    m.cfg.n_layer,
                    m.cfg.n_expert,
                    m.cfg.n_used,
                    g.tensors.len()
                );
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("deepseek41") {
                let c = rusting_strata::deepseek::DsConfig::from_gguf(&g)?;
                c.validate(&g)?;
                println!(
                    "check: deepseek41 ok: {} layers, {} experts ({} used), {} tensors, tensor table valid (CPU reference only; no GPU path yet)",
                    c.n_layer,
                    c.n_expert,
                    c.n_used,
                    g.tensors.len()
                );
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("glm5-next") {
                let c = rusting_strata::glm::GlmConfig::from_gguf(&g)?;
                c.validate(&g)?;
                println!(
                    "check: glm5-next ok: {} layers ({} KDA, {} DSA) + {} NextN, {} experts ({} used), {} tensors, tensor table valid",
                    c.n_layer,
                    c.n_kda(),
                    c.n_dsa(),
                    c.n_nextn,
                    c.n_expert,
                    c.n_used,
                    g.tensors.len()
                );
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("flint") {
                let c = ModelConfig::from_gguf(&g)?;
                let n_moe = c
                    .layers
                    .iter()
                    .enumerate()
                    .filter(|&(il, _)| c.is_moe_layer(il))
                    .count();
                println!(
                    "check: flint ok: {} layers ({} dense, {} MoE), {} experts ({} used), {}/{} sliding-window / no-RoPE layers, {} tensors",
                    c.n_layer,
                    c.n_dense,
                    n_moe,
                    c.n_expert,
                    c.n_expert_used,
                    c.swa.iter().filter(|&&s| s).count(),
                    c.rope_layer.iter().filter(|&&r| !r).count(),
                    g.tensors.len()
                );
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("sensenova_loop")
            {
                let c = ModelConfig::from_gguf(&g)?;
                let phys_layers = c
                    .phys_layer
                    .iter()
                    .copied()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len();
                let n_delta = c
                    .layers
                    .iter()
                    .filter(|&&k| k == rusting_strata::config::LayerKind::Delta)
                    .count();
                let n_attn = c.layers.len() - n_delta;
                println!(
                    "check: sensenova_loop ok: {} virtual layers ({phys_layers} physical, mhc_streams={}, {} DeltaNet, {} Attn), {} tensors",
                    c.n_layer,
                    c.mhc_streams,
                    n_delta,
                    n_attn,
                    g.tensors.len()
                );
            }
            let types = rusting_strata::gpu_model::gpu_weight_types(&g);
            let b = backend::open(backend.as_deref(), device)?;
            if b.name() != "vulkan" {
                say!(
                    "check: the shared-memory preflight is Vulkan-only; nothing to check on {}",
                    b.name()
                );
                return Ok(());
            }
            b.preflight(&types, true)?;
        }
        Cmd::Interface { models_dir } => {
            println!(
                "{}",
                term::paint(
                    term::out(),
                    "1",
                    concat!("RustingStrata ", env!("CARGO_PKG_VERSION"))
                )
            );
            // The models picked in earlier runs come first, the last one at the top (issue #82).
            let hist = rusting_strata::expert_cache::cache_dir().join("interface-models.txt");
            let old: Vec<PathBuf> = std::fs::read_to_string(&hist)
                .unwrap_or_default()
                .lines()
                .map(PathBuf::from)
                .filter(|p| p.is_file())
                .collect();
            let mut models: Vec<_> = old
                .iter()
                .map(|p| {
                    let name = p
                        .file_name()
                        .map_or_else(|| p.to_string_lossy(), |n| n.to_string_lossy())
                        .into_owned();
                    (name, p.clone(), std::fs::metadata(p).map_or(0, |m| m.len()))
                })
                .collect();
            let found = serve::list_models(&models_dir.clone().unwrap_or_else(models_dir_default))
                .into_iter()
                .chain(serve::cached_models());
            for m in found {
                let p = m.1.canonicalize().unwrap_or_else(|_| m.1.clone());
                if !models.iter().any(|x| x.1 == p) {
                    models.push(m);
                }
            }
            let mut args = interface_args(&mut std::io::stdin().lock(), models)?;
            if let Ok(p) = std::path::Path::new(&args[2]).canonicalize() {
                let keep: Vec<_> = std::iter::once(&p)
                    .chain(old.iter().filter(|&o| *o != p))
                    .take(10)
                    .map(|p| p.to_string_lossy())
                    .collect();
                let _ = std::fs::create_dir_all(hist.parent().unwrap())
                    .and_then(|_| std::fs::write(&hist, keep.join("\n") + "\n"));
            }
            if let Some(d) = models_dir.filter(|_| args[0] == "serve") {
                args.extend(["--models-dir".into(), d.to_string_lossy().into()]);
            }
            let shown: Vec<_> = args
                .iter()
                .map(|a| {
                    if a.contains(' ') {
                        format!("\"{a}\"")
                    } else {
                        a.clone()
                    }
                })
                .collect();
            println!(
                "\n{} rustingstrata {}\n",
                term::paint(term::out(), "2", "running:"),
                shown.join(" ")
            );
            // The same process image runs the command, so it behaves as if it were typed.
            let mut cmd = std::process::Command::new(std::env::current_exe()?);
            cmd.args(&args);
            #[cfg(unix)]
            return Err(std::os::unix::process::CommandExt::exec(&mut cmd).into());
            #[cfg(not(unix))]
            std::process::exit(cmd.status()?.code().unwrap_or(1));
        }
        Cmd::Chat {
            model,
            system,
            n,
            image,
            mut engine,
        } => {
            let _ = effective_kv(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
            let think = engine.think_default;
            term::live(false);
            engine.own_calib(&model);
            engine.ds_env()?;
            let g = Gguf::open(&model)?;
            engine.own_warn(&g);
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("gemma4") {
                let input = if image.is_empty() {
                    None
                } else {
                    let mmproj = engine.mmproj_for(&model);
                    let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                    Some(load_images(mmproj, &image)?)
                };
                return match &input {
                    Some(i) => rusting_strata::gemma4::chat(
                        &g,
                        system,
                        n,
                        think,
                        Some((&i.grids, &i.embeddings)),
                    ),
                    None => rusting_strata::gemma4::chat(&g, system, n, think, None),
                };
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("glm5-next") {
                anyhow::ensure!(image.is_empty(), "--image is not supported for glm5-next");
                return rusting_strata::glm::chat(&g, system, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("deepseek41") {
                anyhow::ensure!(image.is_empty(), "--image is not supported for deepseek41");
                return rusting_strata::deepseek::chat::chat(&g, system, n, think);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str())
                == Some(rusting_strata::hy4::ARCH)
            {
                anyhow::ensure!(image.is_empty(), "--image is not supported for hy_v4_flash");
                return rusting_strata::hy4::chat::chat(&g, system, n, think);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str())
                == Some(rusting_strata::gigachat4::ARCH)
            {
                anyhow::ensure!(image.is_empty(), "--image is not supported for gigachat4");
                return rusting_strata::gigachat4::chat::chat(&g, system, n, think);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str())
                == Some(rusting_strata::kolibri::ARCH)
            {
                anyhow::ensure!(image.is_empty(), "--image is not supported for kolibri1");
                return rusting_strata::kolibri::chat::chat(&g, system, n, think);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str())
                == Some(rusting_strata::raon::ARCH)
            {
                anyhow::ensure!(image.is_empty(), "--image is not supported for raon1");
                return rusting_strata::raon::chat::chat(
                    &g,
                    system,
                    n,
                    think,
                    engine.draft_model.as_deref(),
                );
            }
            if g.get("general.architecture")
                .ok()
                .and_then(|v| v.as_str())
                .is_some_and(rusting_strata::inkling2::is_arch)
            {
                let max_ctx = 0;
                let mmproj = engine.mmproj_for(&model);
                let opts = rusting_strata::inkling2::chat::Inkling2Opts {
                    max_ctx,
                    sampler: engine.sampler(),
                    thinking_budget: engine.thinking_budget,
                    think_default: think,
                    mmproj: mmproj.clone(),
                    draft_model: engine.draft_model.clone(),
                    ngram_cfg: engine.ngram_config()?,
                };
                let input = if image.is_empty() {
                    None
                } else {
                    let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                    Some(load_images(mmproj, &image)?)
                };
                return match &input {
                    Some(i) => rusting_strata::inkling2::chat::chat_image_opts(
                        &g,
                        system,
                        n,
                        Some((&i.grids, &i.embeddings)),
                        opts,
                    ),
                    None => rusting_strata::inkling2::chat::chat_opts(&g, system, n, opts),
                };
            }
            let aux_g = open_mtp_gguf(engine.aux_model_path())?;
            let m = engine.load_inference_model(&g, aux_g.as_ref())?;
            let tok = Tokenizer::from_gguf(&g)?;
            let image_input = if image.is_empty() {
                None
            } else {
                let mmproj = engine.mmproj_for(&model);
                let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                Some(load_images(mmproj, &image)?)
            };
            let mut r = engine.runner(&m, &model)?;
            let mut smp = engine.sampler();
            let tpl = template(&g);
            let mut msgs: Vec<Msg> = system.iter().map(|s| Msg::new("system", s)).collect();
            let stdin = std::io::stdin();
            loop {
                print!("{}", rusting_strata::term::prompt());
                std::io::stdout().flush()?;
                let mut line = String::new();
                if stdin.lock().read_line(&mut line)? == 0 {
                    break;
                }
                if line.trim().is_empty() {
                    continue;
                }
                msgs.push(Msg::new("user", line.trim_end()));
                let _live = term::Live::start();
                let prompt = tpl.render(&msgs, &[], think, engine.preserve_thinking, true);
                let (ids, logits) = match &image_input {
                    Some(input) => {
                        let p = build_image_prompt(&tok, input, &image, &prompt)?;
                        let ids = p.ids.clone();
                        let logits = r.chat_image(&p, &input.embeddings)?;
                        (ids, logits)
                    }
                    None => {
                        let (ids, logits, _) = r.chat(
                            &tok,
                            &prompt,
                            &tpl.render(&msgs, &[], think, engine.preserve_thinking, false),
                            "",
                        )?;
                        (ids, logits)
                    }
                };
                let think_cap = Some((
                    prompt.trim_end().ends_with("<think>"),
                    engine.thinking_budget,
                ));
                (smp.seen.clear(), smp.hist.clear()); // the penalties count this reply only, not the earlier turns
                // The reasoning is dim on a terminal; it starts in the prompt when the template opens the block itself.
                let dim = term::out();
                if dim && think_cap.is_some_and(|c| c.0) {
                    print!("\x1b[2m");
                }
                let (h0, t0) = (r.expert_summary(), Instant::now());
                let (out, _) = decode(
                    &mut r,
                    &tok,
                    engine.mtp() > 0,
                    &mut smp,
                    logits,
                    room(&engine, ids.len(), n),
                    think_cap,
                    &mut |t| {
                        if dim {
                            print!(
                                "{}",
                                t.replace("<think>", "\x1b[2m<think>")
                                    .replace("</think>", "</think>\x1b[0m")
                            );
                        } else {
                            print!("{t}");
                        }
                        std::io::stdout().flush()?;
                        Ok(false)
                    },
                )?;
                println!("{}", if dim { "\x1b[0m" } else { "" });
                // One status line a reply: its decode speed and, with an expert cache, its own expert hit rate.
                let hit = match (h0, r.expert_summary()) {
                    (Some(a), Some(b)) if b.hits + b.misses > a.hits + a.misses => format!(
                        ", expert hit rate {:.1}%",
                        100.0 * (b.hits - a.hits) as f64
                            / (b.hits + b.misses - a.hits - a.misses) as f64
                    ),
                    _ => String::new(),
                };
                say!(
                    "decode: {:.1} tok/s, {} tok{hit}",
                    out.len() as f64 / t0.elapsed().as_secs_f64().max(1e-9),
                    out.len()
                );
                msgs.push(Msg::new("assistant", &answer(&tok.decode(&out)?)));
            }
            r.finish()?;
        }
        Cmd::Serve {
            model,
            models_dir,
            addr,
            api_key,
            mcp,
            network_config,
            node_id,
            open,
            host,
            mut engine,
        } => {
            rusting_strata::update::notice();
            term::live(true);
            let _ = effective_kv(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
            engine.ds_env()?;
            let net = load_network_cfg(network_config.as_deref(), node_id.as_deref())?;
            if let Some((cfg, nid)) = &net {
                let node = cfg.node(nid).expect("validated above");
                anyhow::ensure!(
                    matches!(node.role, rusting_strata::net::config::NodeRole::Head),
                    "--network-config node {nid:?} must have role head for serve"
                );
                anyhow::ensure!(
                    (1..=255).contains(&host.parallel),
                    "distributed serve supports --parallel 1..=255 (got {})",
                    host.parallel
                );
                say!(
                    "network config: cluster {} node {} ({:?}, {:?}), {} model(s), {} node(s)",
                    cfg.cluster_id,
                    nid,
                    node.role,
                    node.class,
                    cfg.models.len(),
                    cfg.nodes.len()
                );
            }
            anyhow::ensure!(
                host.auto_unload != Some(0),
                "--auto-unload must be at least 1 second"
            );
            engine.parallel = host.parallel;
            // Before the model is loaded: a slot count outside 1..=255 is an invalid request, not a downgrade.
            anyhow::ensure!(
                (1..=255).contains(&engine.parallel),
                "--parallel {}: 1 to 255 slots",
                engine.parallel
            );
            let api_key = api_key.or_else(|| std::env::var("STRATA_API_KEY").ok());
            anyhow::ensure!(
                api_key.as_ref().is_none_or(|k| !k.is_empty()),
                "empty API key"
            );
            let mut allowed_hosts = host.allowed_hosts.clone();
            if allowed_hosts.is_empty()
                && let Ok(v) = std::env::var("STRATA_ALLOWED_HOSTS")
            {
                allowed_hosts.extend(
                    v.split(',')
                        .map(str::trim)
                        .filter(|h| !h.is_empty())
                        .map(str::to_owned),
                );
            }
            let mut keys_time = host
                .api_keys
                .as_ref()
                .and_then(|f| std::fs::metadata(f).and_then(|m| m.modified()).ok());
            let users = match &host.api_keys {
                Some(f) => serve::Keys::parse(
                    &std::fs::read_to_string(f)
                        .with_context(|| format!("reading {}", f.display()))?,
                )
                .with_context(|| format!("in {}", f.display()))?,
                None => vec![],
            };
            anyhow::ensure!(
                !users.iter().any(|u| api_key.as_ref() == Some(&u.1)),
                "the admin key is also a customer key"
            );
            // An empty key file would leave the server open to anyone.
            anyhow::ensure!(
                host.api_keys.is_none() || !users.is_empty() || api_key.is_some(),
                "the key file has no keys"
            );
            let keys = std::sync::Arc::new(std::sync::RwLock::new(serve::Keys {
                admin: api_key,
                users,
            }));
            // Beside the default models folder (its parent), whatever --models-dir says.
            let hub = std::sync::Arc::new(rusting_strata::mcp::Hub::new(
                mcp.or_else(|| std::env::var_os("STRATA_MCP").map(PathBuf::from))
                    .unwrap_or_else(|| models_dir_default().with_file_name("mcp.json")),
            ));
            let keys_file = host.api_keys.clone();
            let usage = match &host.usage_log {
                Some(f) => Some(std::sync::Mutex::new(
                    std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(f)
                        .with_context(|| format!("opening {}", f.display()))?,
                )),
                None => None,
            };
            let max_waiting = host.max_waiting.map_or(usize::MAX, |n| n.max(1));
            anyhow::ensure!(
                host.max_per_key != Some(0),
                "--max-per-key must be at least 1"
            );
            let url = format!("http://{addr}/");
            let listener = match TcpListener::bind(&addr) {
                Err(e) if open && e.kind() == std::io::ErrorKind::AddrInUse => {
                    open_browser(&url);
                    return Ok(());
                }
                l => l?,
            };
            // Connections are read on their own threads, so a client that is slow to send its request does not hold
            // up the others; complete requests run one at a time, in arrival order.
            let (tx, rx) = std::sync::mpsc::channel();
            let open_conns = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let waiting = open_conns.clone();
            let stats = std::sync::Arc::new(std::sync::Mutex::new(serve::Stats::default()));
            let (st, a, k, allowed, t0) = (
                stats.clone(),
                addr.clone(),
                keys.clone(),
                allowed_hosts.clone(),
                Instant::now(),
            );
            let (dir, extra) = (
                models_dir.unwrap_or_else(models_dir_default),
                std::sync::Arc::<std::sync::Mutex<Vec<PathBuf>>>::default(),
            );
            let offer = std::sync::Arc::new((dir.clone(), model.clone(), extra.clone()));
            let (per_key, held) = (host.max_per_key, serve::Open::default());
            let stop = on_sigterm();
            // SIGTERM (systemctl stop or restart): new requests get 503, the requests accepted before it finish, then
            // the server exits. The model thread does that itself, after saving the expert profile (`Serving::stopped`);
            // this thread covers a server with no model or one loading. Two looks 0.2 s apart cover a connection counted
            // just before the signal, and the model thread gets 3 s to save first.
            let oc = open_conns.clone();
            std::thread::spawn(move || {
                loop {
                    std::thread::sleep(Duration::from_millis(200));
                    if !stop.load(Relaxed) {
                        continue;
                    }
                    let n = oc.load(Relaxed);
                    if n == 0 {
                        std::thread::sleep(Duration::from_millis(200));
                        if oc.load(Relaxed) == 0 {
                            std::thread::sleep(Duration::from_secs(3));
                            say!("stopped");
                            std::process::exit(0);
                        }
                    } else {
                        say!("stopping: {n} requests to finish");
                        std::thread::sleep(Duration::from_secs(5));
                    }
                }
            });
            std::thread::spawn(move || {
                for (i, conn) in listener.incoming().enumerate() {
                    let mut c = match conn {
                        Ok(c) => c,
                        Err(e) => {
                            say!("request {i}: {e:#}");
                            continue;
                        }
                    };
                    if stop.load(Relaxed) {
                        let b = json!({"error": {"message": "server is stopping, retry later", "type": "overloaded_error"}}).to_string();
                        let _ = c.set_write_timeout(Some(Duration::from_secs(5)));
                        let _ = write!(
                            c,
                            "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 5\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
                            b.len()
                        );
                        let _ = c.shutdown(std::net::Shutdown::Write);
                        continue;
                    }
                    // ponytail: one cap on connections read or queued (each may hold an 8 MB body), not one per key.
                    if open_conns.fetch_add(1, Relaxed) >= max_waiting {
                        open_conns.fetch_sub(1, Relaxed);
                        say!("request {i}: {max_waiting} requests already waiting, answered 503");
                        let b = json!({"error": {"message": "server busy, retry later", "type": "overloaded_error"}}).to_string();
                        let _ = c.set_write_timeout(Some(Duration::from_secs(5)));
                        let _ = write!(
                            c,
                            "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 2\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
                            b.len()
                        );
                        let _ = c.shutdown(std::net::Shutdown::Write);
                        continue;
                    }
                    // A changed key file takes effect from the next request; one that does not parse keeps the old keys.
                    if let Some(f) = &keys_file
                        && let Ok(t) = std::fs::metadata(f).and_then(|m| m.modified())
                        && Some(t) != keys_time
                    {
                        keys_time = Some(t);
                        let mut kw = k.write().unwrap();
                        match std::fs::read_to_string(f)
                            .map_err(Into::into)
                            .and_then(|t| serve::Keys::parse(&t))
                        {
                            Ok(u) if u.iter().any(|u| kw.admin.as_ref() == Some(&u.1)) => say!(
                                "{}: the admin key is also a customer key, keeping the old keys",
                                f.display()
                            ),
                            // An empty file (or one caught mid-write) would leave the server open.
                            Ok(u) if u.is_empty() && kw.admin.is_none() => {
                                say!("{}: no keys, keeping the old keys", f.display())
                            }
                            Ok(u) => {
                                say!("{}: {} keys", f.display(), u.len());
                                kw.users = u;
                            }
                            Err(e) => say!("{}: {e:#}, keeping the old keys", f.display()),
                        }
                    }
                    let (tx, oc, st, a, k, allowed, held, hub, offer) = (
                        tx.clone(),
                        open_conns.clone(),
                        st.clone(),
                        a.clone(),
                        k.clone(),
                        allowed.clone(),
                        held.clone(),
                        hub.clone(),
                        offer.clone(),
                    );
                    std::thread::spawn(move || {
                        let q = c
                            .set_read_timeout(Some(Duration::from_secs(30)))
                            .and_then(|_| c.set_write_timeout(Some(Duration::from_secs(30))))
                            .map_err(Into::into)
                            .and_then(|_| serve::read_request(&mut BufReader::new(&c)));
                        let reply = |v: serde_json::Value, status: &str| {
                            let b = v.to_string();
                            let _ = write!(
                                &c,
                                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
                                b.len()
                            );
                            oc.fetch_sub(1, Relaxed);
                        };
                        // For load balancers: no key, no Host check, and an answer while a reply is generated.
                        if let Ok(r) = &q
                            && r.method == "GET"
                            && r.path == "/health"
                        {
                            let (model, loading, slots, unloaded) = {
                                let g = st.lock().unwrap();
                                (
                                    g.model.is_some() && !g.loading,
                                    g.loading,
                                    g.slots,
                                    g.unloaded,
                                )
                            };
                            let waiting = oc.load(Relaxed) - 1;
                            // A model that `--auto-unload` freed still answers chats (after its load), so it is "ok".
                            return if unloaded {
                                reply(
                                    json!({"status": "ok", "unloaded": true, "waiting": waiting}),
                                    "200 OK",
                                )
                            } else if model {
                                reply(
                                    json!({"status": "ok", "waiting": waiting, "slots": slots}),
                                    "200 OK",
                                )
                            } else {
                                reply(
                                    json!({"status": if loading { "loading" } else { "no model" }}),
                                    "503 Service Unavailable",
                                )
                            };
                        }
                        // The page's side panel is answered here, so it stays current while a reply is generated or a
                        // model loads. A bad Host or key falls through to `handle`, which refuses it.
                        if let Ok(r) = &q
                            && r.method == "GET"
                            && matches!(r.path.as_str(), "/api/stats" | "/metrics")
                            && let k = k.read().unwrap().clone()
                            && (k.any() || serve::host_ok(&r.host, &a, &allowed))
                            && k.who(&r.auth).is_some_and(|w| w.admin)
                        {
                            if r.path == "/metrics" {
                                let b = st
                                    .lock()
                                    .unwrap()
                                    .prometheus(oc.load(Relaxed) - 1, t0.elapsed().as_secs());
                                let _ = write!(
                                    &c,
                                    "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
                                    b.len()
                                );
                                oc.fetch_sub(1, Relaxed);
                                return;
                            }
                            let mut v = json!(*st.lock().unwrap());
                            (v["system"], v["uptime_s"]) =
                                (serve::system(), t0.elapsed().as_secs().into());
                            return reply(v, "200 OK");
                        }
                        // MCP tools for the page. Answered here: a tool can run for minutes and must not hold the model's
                        // queue. The checks are those of `handle`: Host (or a key), admin, and JSON for a POST (a form post
                        // from another site needs no CORS preflight, a JSON one does and gets no answer). A request that
                        // fails one falls through to `handle`, which refuses it.
                        // Without keys only this computer may use them: on `--addr 0.0.0.0` a tool call from the network
                        // would otherwise need nothing but a matching Host header. Behind a reverse proxy or a tunnel on
                        // this computer every peer is loopback, so a proxy's header or a Host that is not a loopback
                        // name is refused too. A proxy that sends neither cannot be told apart from a local browser:
                        // docs/USAGE.md says to set a key there.
                        if let Ok(r) = &q
                            && let route = r.path.split('?').next().unwrap_or_default()
                            && matches!(
                                (r.method.as_str(), route),
                                ("GET", "/api/mcp") | ("POST", "/api/mcp/reload" | "/api/mcp/call")
                            )
                            && !k.read().unwrap().any()
                            && !(c
                                .peer_addr()
                                .is_ok_and(|p| p.ip().to_canonical().is_loopback())
                                && !r.proxied
                                && serve::host_ok(&r.host, "", &[]))
                        {
                            return reply(
                                json!({"error": {"message": "MCP tools need an API key (--api-key) for requests from another computer or through a proxy", "type": "forbidden"}}),
                                "403 Forbidden",
                            );
                        }
                        if let Ok(r) = &q
                            && let route = r.path.split('?').next().unwrap_or_default()
                            && matches!(
                                (r.method.as_str(), route),
                                ("GET", "/api/mcp") | ("POST", "/api/mcp/reload" | "/api/mcp/call")
                            )
                            && let k = k.read().unwrap().clone()
                            && (k.any() || serve::host_ok(&r.host, &a, &allowed))
                            && k.who(&r.auth).is_some_and(|w| w.admin)
                            && (r.method == "GET" || r.json)
                        {
                            if route != "/api/mcp/call" {
                                return reply(hub.list(r.method == "POST"), "200 OK");
                            }
                            let v: serde_json::Value =
                                serde_json::from_slice(&r.body).unwrap_or_default();
                            let (server, tool) = (
                                v["server"].as_str().unwrap_or_default(),
                                v["tool"].as_str().unwrap_or_default(),
                            );
                            say!("request {i}: mcp {server} {tool}");
                            return match hub.call(
                                server,
                                tool,
                                if v["arguments"].is_object() {
                                    v["arguments"].clone()
                                } else {
                                    json!({})
                                },
                            ) {
                                Ok(v) => reply(v, "200 OK"),
                                Err(e) => {
                                    say!("request {i}: mcp {server} {tool}: {e:#}");
                                    reply(
                                        json!({"error": {"message": format!("{e:#}"), "type": "server_error"}}),
                                        "502 Bad Gateway",
                                    )
                                }
                            };
                        }
                        // A malformed request, a wrong key, the page and the model list are answered here, not in the queue,
                        // where without `--parallel` they would wait for the reply being generated (`handle` checks the key
                        // again: the keys may change meanwhile). The page holds no secret, so it loads without the key (it
                        // asks for it); without keys the Host check stops DNS rebinding.
                        let who = q.as_ref().ok().and_then(|r| k.read().unwrap().who(&r.auth));
                        match &q {
                            Err(e) => {
                                say!("request {i}: {e:#}");
                                return reply(
                                    json!({"error": {"message": format!("{e:#}"), "type": "invalid_request_error"}}),
                                    "400 Bad Request",
                                );
                            }
                            Ok(r)
                                if r.method == "GET"
                                    && r.path == "/"
                                    && (k.read().unwrap().any()
                                        || serve::host_ok(&r.host, &a, &allowed)) =>
                            {
                                let _ = write!(
                                    &c,
                                    "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nX-Frame-Options: DENY\r\nContent-Security-Policy: frame-ancestors 'none'\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                    serve::PAGE.len(),
                                    serve::PAGE
                                );
                                oc.fetch_sub(1, Relaxed);
                                return;
                            }
                            Ok(_) if who.is_none() => {
                                return reply(
                                    json!({"error": {"message": "missing or wrong API key", "type": "invalid_api_key"}}),
                                    "401 Unauthorized",
                                );
                            }
                            // Clients list the models often; a model still loading is listed, as its chats wait for the load.
                            Ok(r)
                                if r.method == "GET"
                                    && r.path.split('?').next() == Some("/v1/models")
                                    && (k.read().unwrap().any()
                                        || serve::host_ok(&r.host, &a, &allowed)) =>
                            {
                                let created = SystemTime::now()
                                    .duration_since(SystemTime::UNIX_EPOCH)
                                    .map_or(0, |d| d.as_secs());
                                let (m, file, n_ctx, n_ctx_train) = {
                                    let state = st.lock().unwrap();
                                    (
                                        state.model.clone(),
                                        state.file.clone(),
                                        state.ctx,
                                        state.ctx_train,
                                    )
                                };
                                let mut data: Vec<_> = m.iter().map(|id| json!({
                                "id": id, "object": "model", "created": created, "owned_by": "strata",
                                "meta": {"n_ctx": n_ctx, "n_ctx_train": n_ctx_train}
                            })).collect();
                                // An admin key also sees the other models the server offers, by file name: a chat request
                                // that names one loads it (`Serving::other`). Customer keys may not load models.
                                // ponytail: the folders are read for every list; cache the names if a client polls hard.
                                if who.as_ref().is_some_and(|w| w.admin) {
                                    let mut seen: Vec<String> =
                                        m.into_iter().chain([file]).collect();
                                    for (_, p, _) in offered(
                                        &offer.0,
                                        offer.1.as_ref(),
                                        &offer.2.lock().unwrap(),
                                    ) {
                                        let id = stem(&p);
                                        if !seen.contains(&id) {
                                            data.push(json!({"id": id, "object": "model", "created": created, "owned_by": "strata"}));
                                            seen.push(id);
                                        }
                                    }
                                }
                                return reply(json!({"object": "list", "data": data}), "200 OK");
                            }
                            // llama-server's server properties: clients with a llama.cpp provider (maki, issue #131) read
                            // the context length here.
                            Ok(r)
                                if r.method == "GET"
                                    && r.path.split('?').next() == Some("/props")
                                    && (k.read().unwrap().any()
                                        || serve::host_ok(&r.host, &a, &allowed)) =>
                            {
                                let state = st.lock().unwrap();
                                let alias =
                                    state.model.clone().unwrap_or_else(|| state.file.clone());
                                let b = json!({"role": "model", "model_alias": alias, "model_path": state.file, "total_slots": state.slots.max(1),
                                "default_generation_settings": {"n_ctx": state.ctx, "params": {}}, "n_ctx_train": state.ctx_train,
                                "build_info": concat!("rustingstrata ", env!("CARGO_PKG_VERSION"))});
                                drop(state);
                                return reply(b, "200 OK");
                            }
                            _ => {}
                        }
                        // A customer key over `--max-per-key` is refused here, before it takes a place in the queue.
                        let hold = match (who.as_ref(), per_key) {
                            (Some(w), Some(cap)) if !w.admin => {
                                match serve::Hold::take(&held, w.id, cap) {
                                    Some(h) => Some(h),
                                    None => {
                                        say!(
                                            "request {i}: {} already has {cap} requests open, answered 429",
                                            w.name
                                        );
                                        let b = json!({"error": {"message": format!("this key already has {cap} requests open, retry later"), "type": "rate_limit_error"}}).to_string();
                                        let _ = write!(
                                            &c,
                                            "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
                                            b.len()
                                        );
                                        oc.fetch_sub(1, Relaxed);
                                        return;
                                    }
                                }
                            }
                            _ => None,
                        };
                        // A streamed chat for a model that answers one request at a time gets its head while it waits.
                        let mut q = q;
                        if let Ok(r) = &mut q
                            && st.lock().unwrap().own
                            && r.method == "POST"
                            && r.path == "/v1/chat/completions"
                            && who.is_some()
                            && (k.read().unwrap().any() || serve::host_ok(&r.host, &a, &allowed))
                            && serde_json::from_slice::<serde_json::Value>(&r.body)
                                .is_ok_and(|v| v["stream"] == true)
                        {
                            r.queued = serve::Queued::start(&c).ok();
                        }
                        let _ = tx.send((c, q, i, hold));
                    });
                }
            });
            let s = Serving {
                rx: rx.into(),
                waiting,
                stop,
                addr,
                allowed_hosts,
                keys,
                usage,
                max_tokens: host.max_tokens.unwrap_or(usize::MAX),
                dir,
                model: model.clone(),
                extra,
                dl: Default::default(),
                stats,
                opts: Default::default(),
                idle: host.auto_unload.map(Duration::from_secs),
                asleep: Default::default(),
                parked: Default::default(),
                alias: host.alias,
                slot_dir: host.slot_save_path,
                network: net.clone(),
                allow_remote_shutdown: host.allow_remote_shutdown,
                worker_key: host.worker_key.clone(),
                distributed_head: std::sync::Mutex::new(None),
            };
            // The model to load next and the /api/load request waiting for the outcome (none for --model).
            let mut next = model.map(|p| (p, None));
            say!(
                "listening on {} (models folder: {})",
                term::hl(&url),
                s.dir.display()
            );
            // Chats wait while a model loads; the page shows at once.
            if open {
                open_browser(&url);
            }
            loop {
                let (p, mut w) = match next.take() {
                    Some(x) => x,
                    None => match s.serve(None, &engine) {
                        // Another model replaces the one `--auto-unload` freed.
                        Next::Load(p, w) => {
                            *s.asleep.lock().unwrap() = None;
                            (p, Some(w))
                        }
                        Next::Wake(p) => (p, None),
                        _ => return Ok(()),
                    },
                };
                // The page's load options stay for later loads; a load that fails takes the old ones back.
                let (old, old_ctx) = (engine.clone(), rusting_strata::CTX.load(Relaxed));
                let o = s.opts.lock().unwrap().take();
                if !o.is_null() {
                    engine = engine.with(&o)?;
                    // The models outside the main engine read their limit here (`ctx_limit`).
                    if !o["ctx"].is_null() {
                        rusting_strata::CTX.store(engine.ctx, Relaxed);
                    }
                    // `runner` also sets it, and calibrate runs before `runner`.
                    set_kv_env_for(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
                }
                // The page's calibrate button: measure with no model loaded, then load with the measured chunk and MTP
                // (they replace `--chunk`/`--mtp` and the page's earlier values).
                let cal = if o["calibrate"] == true && engine.gpu {
                    (engine.chunk, engine.mtp) = (None, None);
                    set_kv_env_for(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
                    s.stats.lock().unwrap().unload(Some(s.name(&p)));
                    vram_margins(&engine.vram_margin, &engine.device).and_then(|mb| {
                        calibrate(
                            &p,
                            engine.aux_model_path(),
                            engine.ctx,
                            &mb.into_iter().map(|mb| mb << 20).collect::<Vec<_>>(),
                            engine.backend.as_deref(),
                            &engine.device,
                            split_arg(engine.split.as_deref(), engine.device.len())?,
                        )
                    })
                } else {
                    Ok(())
                };
                match cal.and_then(|()| serve_model(&p, engine.clone(), &s, &mut w)) {
                    Ok(Next::Load(p, w)) => next = Some((p, Some(w))),
                    // A chat request named another model. This one comes back with the next chat if that load fails.
                    Ok(Next::Wake(q)) => {
                        *s.asleep.lock().unwrap() = Some(p);
                        next = Some((q, None));
                    }
                    // `--auto-unload`: `serve_model` has freed the model. Its name stays in the model list, as a chat
                    // loads it again.
                    Ok(Next::Idle) => {
                        say!(
                            "unloaded {} after {} s without a chat request",
                            p.display(),
                            s.idle.map_or(0, |d| d.as_secs())
                        );
                        s.sleep(p, engine.ctx);
                    }
                    Ok(_) => return Ok(()),
                    // The load for a chat request failed (after `--auto-unload` another program may hold the VRAM now):
                    // the chat that asked for it gets the error. The next chat loads the model that was there before
                    // (the one `--auto-unload` freed, or the one the request replaced); with none, no model is loaded.
                    Err(e) if w.is_none() && s.parked.lock().unwrap().is_some() => {
                        say!("loading {}: {e:#}", p.display());
                        let (mut c, ..) = s.parked.lock().unwrap().take().unwrap();
                        s.waiting.fetch_sub(1, Relaxed);
                        let b = json!({"error": {"message": format!("loading {}: {e:#}", stem(&p)), "type": "server_error"}}).to_string();
                        let _ = write!(
                            c,
                            "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 10\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
                            b.len()
                        );
                        let back = s.asleep.lock().unwrap().take();
                        match back {
                            Some(a) => s.sleep(a, engine.ctx),
                            None => s.stats.lock().unwrap().unload(None),
                        }
                    }
                    Err(e) if w.is_none() => return Err(e),
                    Err(e) => {
                        engine = old;
                        rusting_strata::CTX.store(old_ctx, Relaxed);
                        set_kv_env_for(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
                        s.stats.lock().unwrap().unload(None);
                        say!("loading {}: {e:#}", p.display());
                        let b =
                            json!({"error": {"message": format!("{e:#}"), "type": "server_error"}})
                                .to_string();
                        let _ = write!(
                            w.unwrap(),
                            "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
                            b.len()
                        );
                    }
                }
            }
        }
        Cmd::Worker {
            model,
            head,
            addr,
            node_id,
            network_config,
            allow_remote_shutdown,
            worker_key,
            engine,
        } => {
            term::live(true);
            let node_id = node_id.unwrap_or_else(|| {
                std::env::var("HOSTNAME")
                    .ok()
                    .or_else(|| {
                        std::process::Command::new("hostname")
                            .output()
                            .ok()
                            .and_then(|o| String::from_utf8(o.stdout).ok())
                            .map(|s| s.trim().to_string())
                    })
                    .unwrap_or_else(|| "worker".to_string())
            });
            run_worker(
                model,
                head,
                addr,
                node_id,
                network_config,
                allow_remote_shutdown,
                worker_key,
                engine,
            )?;
        }
    }
    Ok(())
}

// serve runtime moved to src/serve_cmd.rs
