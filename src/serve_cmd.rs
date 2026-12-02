use anyhow::Context;
use rusting_strata::chat::{Hold, Msg, Template, Think};
use rusting_strata::config::ModelConfig;
use rusting_strata::gguf::Gguf;
use rusting_strata::memory;
use rusting_strata::model::{Model, State};
use rusting_strata::vision::{self, VisionProjector};
use rusting_strata::{backend, gpu_model::GpuModel};
use rusting_strata::{config, hf, ops, ops::Sampler, quant::GgmlType, serve, tokenizer::Tokenizer};
use rusting_strata::{say, term};
use serde_json::json;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use std::time::{Duration, Instant, SystemTime};

use crate::distributed_runner::alloc_monotonic_request_id;
use crate::distributed_runner::{DistributedRunner, LocalReloadFactory};
use crate::worker_cmd::{
    worker_node_weight, worker_select_model_spec, worker_validate_model_compat,
};
use crate::{
    Engine, Hosting, Runner, bench_deepseek, bench_gemma4, bench_glm, bench_inkling2,
    big_expert_stats, build_image_prompt, calib_work_dir, calibration_path, call_deltas,
    chunk_env_updates, decode, decode_greedy_big, dry_breakers, effective_kv, json_out_path,
    load_images, load_network_cfg, log_probs, model_has_mtp, physical_cores, prose, resolve_flags,
    seed, set_kv_env_for, vram_margins, vram_short, write_bench_json,
};

#[cfg(test)]
pub(crate) use std::cell::RefCell;
#[cfg(test)]
pub(crate) use rusting_strata::calibrate::{self, KnobSpec, Knobs, Measurement, Objective, SearchConfig, Workload};
#[cfg(test)]
pub(crate) use crate::{
    arch_default_chunk, baseline_knobs, baseline_samples, bench_record, build_space,
    calib_backend_name, calibrated_split, calibration_fits, check_workload_ctx, cli_command,
    drop_split, ensure_spec_defaults, expand_preset, gemma_bench_chunk, interface_args,
    merge_spec_calibration, parse_drafts, parse_preset, preset_values, restore_calib_env, round1,
    set_preset_keys, spec_baseline, spec_space, workload_groups, BenchMeta, BenchResult,
    CalibSettings, CalibrateSub, Cli, Cmd, ExpertStats, Stat, CALIB_ENV,
};
#[cfg(all(test, target_os = "linux"))]
pub(crate) use crate::cpu_topology_groups;

pub(crate) fn room(e: &Engine, used: usize, n: usize) -> usize {
    n.min(e.ctx.saturating_sub(used))
}

/// The chat format from the GGUF's `tokenizer.chat_template`.
pub(crate) fn template(g: &Gguf) -> Template {
    let t = Template::detect(
        g.meta
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str()),
    );
    say!("chat template: {t:?}");
    t
}

/// Reply text without the thinking part (the template drops it from history too).
/// Streams one (reasoning, answer) pair as `reasoning_content` and `content` deltas.
pub(crate) fn send_split(
    w: &mut impl Write,
    chunk: &impl Fn(serde_json::Value, Option<&str>) -> serde_json::Value,
    (r, a): (String, String),
) -> anyhow::Result<()> {
    if !r.is_empty() {
        write!(
            w,
            "data: {}\n\n",
            chunk(json!({"reasoning_content": r}), None)
        )?;
    }
    if !a.is_empty() {
        write!(w, "data: {}\n\n", chunk(json!({"content": a}), None))?;
    }
    Ok(())
}

pub(crate) fn answer(s: &str) -> String {
    s.rsplit_once("</think>")
        .map_or(s, |x| x.1)
        .trim()
        .to_string()
}

/// A model `serve` has loaded.
pub(crate) struct Loaded<'a> {
    pub(crate) r: Runner<'a>,
    pub(crate) tok: &'a Tokenizer,
    pub(crate) tpl: Template,
    pub(crate) name: String,
    pub(crate) path: PathBuf,
}

/// What `serve` keeps across model loads.
pub(crate) struct Serving {
    /// Complete requests, with their key's place when `--max-per-key` counts it (freed once answered).
    pub(crate) rx: std::sync::Mutex<
        std::sync::mpsc::Receiver<(
            TcpStream,
            anyhow::Result<serve::Request>,
            usize,
            Option<serve::Hold>,
        )>,
    >,
    pub(crate) waiting: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// Set by SIGTERM.
    pub(crate) stop: &'static std::sync::atomic::AtomicBool,
    pub(crate) addr: String,
    pub(crate) allowed_hosts: Vec<String>,
    pub(crate) keys: std::sync::Arc<std::sync::RwLock<serve::Keys>>,
    pub(crate) usage: Option<std::sync::Mutex<std::fs::File>>,
    pub(crate) max_tokens: usize,
    pub(crate) dir: PathBuf,
    /// The --model, offered beside the models folder.
    /// `--alias`.
    pub(crate) alias: Option<String>,
    pub(crate) model: Option<PathBuf>,
    /// GGUF files outside the models folder that `/api/load` was given as `path`, offered until the server stops.
    pub(crate) extra: std::sync::Arc<std::sync::Mutex<Vec<PathBuf>>>,
    /// The Hugging Face download running on its own thread, or the last one.
    pub(crate) dl: std::sync::Arc<std::sync::Mutex<hf::Progress>>,
    pub(crate) stats: std::sync::Arc<std::sync::Mutex<serve::Stats>>,
    /// Load options of the last /api/load (`Engine::with`), applied before the next model loads.
    pub(crate) opts: std::sync::Mutex<serde_json::Value>,
    /// `--auto-unload`: the model is freed after this long without a chat request.
    pub(crate) idle: Option<Duration>,
    /// The model `--auto-unload` freed (while another loads for a chat request: the model to go back to if that load
    /// fails), and the chat request that waits for a load (answered once the model has loaded).
    pub(crate) asleep: std::sync::Mutex<Option<PathBuf>>,
    pub(crate) parked: std::sync::Mutex<Option<Queued>>,
    /// `--slot-save-path`.
    pub(crate) slot_dir: Option<PathBuf>,
    pub(crate) network: Option<(rusting_strata::net::config::ClusterConfig, String)>,
    pub(crate) allow_remote_shutdown: bool,
    pub(crate) worker_key: Option<String>,
    pub(crate) distributed_head:
        std::sync::Mutex<Option<std::sync::Arc<rusting_strata::net::head::HeadRuntime>>>,
}

/// A complete request from the queue, with its key's place when `--max-per-key` counts it (freed once answered).
pub(crate) type Queued = (
    TcpStream,
    anyhow::Result<serve::Request>,
    usize,
    Option<serve::Hold>,
);

/// Why `Serving::serve` returned.
pub(crate) enum Next {
    /// POST /api/load asked for this model; its connection waits for the outcome.
    Load(PathBuf, TcpStream),
    /// `--auto-unload`: no chat request for that long. The caller frees the model.
    Idle,
    /// A chat request came for the model that `--auto-unload` freed, or named another model the server offers; it
    /// waits in `Serving::parked`.
    Wake(PathBuf),
    /// The listener is gone, or SIGTERM came and the accepted requests are answered.
    Stop,
}

/// A flag that SIGTERM sets (instead of ending the process). Never set on Windows.
pub(crate) fn on_sigterm() -> &'static std::sync::atomic::AtomicBool {
    static STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    #[cfg(unix)]
    {
        extern "C" fn h(_: i32) {
            STOP.store(true, Relaxed);
        }
        unsafe extern "C" {
            pub(crate) fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
        }
        // SAFETY: the handler only stores to an atomic, which is async-signal-safe. 15 is SIGTERM on Linux and macOS.
        unsafe {
            signal(15, h);
        }
    }
    &STOP
}

impl Serving {
    /// Answers requests until one asks for a model to be loaded, or until the model is to be freed or loaded again
    /// for `--auto-unload`.
    pub(crate) fn serve(&self, mut l: Option<&mut Loaded>, e: &Engine) -> Next {
        if l.is_some() {
            *self.asleep.lock().unwrap() = None;
        }
        if let Some(l) = l.as_deref_mut()
            && matches!(&l.r, Runner::Gpu(g) if g.slots() > 1)
        {
            return self.serve_slots(l, e);
        }
        if let Some(l) = l.as_deref_mut()
            && matches!(&l.r, Runner::Distributed(_))
            && e.parallel > 1
        {
            return self.serve_distributed_slots(l, e);
        }
        if let Some(l) = l.as_deref()
            && let Runner::Distributed(r) = &l.r
        {
            *self.distributed_head.lock().unwrap() = r.remote.clone();
        }
        let rx = self.rx.lock().unwrap();
        let mut last = Instant::now();
        loop {
            // The chat that asked for the freed model comes first.
            let parked = self.parked.lock().unwrap().take();
            let (c, q, i, hold) =
                match parked.map_or_else(|| rx.recv_timeout(Duration::from_millis(200)), Ok) {
                    Ok(x) => x,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) if self.stopped() => {
                        say!("stopped");
                        return Next::Stop;
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                        if l.is_some() && self.idle.is_some_and(|d| last.elapsed() >= d) =>
                    {
                        return Next::Idle;
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return Next::Stop,
                };
            let chat = self.wants_model(&q);
            // The model the request names, else the one `--auto-unload` freed.
            if chat
                && let Some(p) = self
                    .other(&q, l.as_deref().map(|l| l.path.as_path()))
                    .or_else(|| self.asleep.lock().unwrap().clone().filter(|_| l.is_none()))
            {
                *self.parked.lock().unwrap() = Some((c, q, i, hold));
                return Next::Wake(p);
            }
            let mut next = None;
            let res = handle(c, q, l.as_deref_mut(), e, self, i, &mut next);
            self.waiting.fetch_sub(1, Relaxed);
            if chat {
                last = Instant::now();
            }
            if let Err(e) = res {
                say!("request {i}: {e:#}");
                serve::exit_if_gpu_dead(&e);
            }
            if let Some((p, w)) = next {
                return Next::Load(p, w);
            }
        }
    }
    /// `--auto-unload` freed `model` (or its load failed after that). It stays in the stats and so in the model list,
    /// as a chat request loads it again.
    pub(crate) fn sleep(&self, model: PathBuf, ctx: usize) {
        let mut st = self.stats.lock().unwrap();
        st.unload(None);
        (st.model, st.file, st.unloaded, st.ctx) =
            (Some(self.name(&model)), stem(&model), true, ctx);
        *self.asleep.lock().unwrap() = Some(model);
    }
    /// A request for the model that `handle` does not refuse for its Host, key or content type. Only these count as
    /// use for `--auto-unload` and load the freed model again: the page, the stats and the model list do not.
    pub(crate) fn wants_model(&self, q: &anyhow::Result<serve::Request>) -> bool {
        let Ok(r) = q else { return false };
        let keys = self.keys.read().unwrap();
        r.method == "POST"
            && r.json
            && matches!(
                r.path.split('?').next(),
                Some("/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens")
            )
            && (keys.any() || serve::host_ok(&r.host, &self.addr, &self.allowed_hosts))
            && keys.who(&r.auth).is_some()
    }
    /// SIGTERM came and the requests accepted before it are answered: `serve` returns None, so the expert profile
    /// is saved and the server exits.
    pub(crate) fn stopped(&self) -> bool {
        self.stop.load(Relaxed) && self.waiting.load(Relaxed) == 0
    }
    /// The model's name in `/v1/models` and the replies: `--alias`, else the file name without `.gguf`.
    pub(crate) fn name(&self, p: &Path) -> String {
        self.alias.clone().unwrap_or_else(|| stem(p))
    }
    pub(crate) fn models(&self) -> Vec<(String, PathBuf, u64)> {
        offered(&self.dir, self.model.as_ref(), &self.extra.lock().unwrap())
    }
    /// The model a chat request names when it is not `loaded` and the server offers it (by file name, as
    /// `/v1/models` lists it, or by its name in the page's list): the server loads it for the request, as the page's
    /// model switch does. Only an admin key may (customer keys may not load models), and a name that no offered
    /// model has is answered by the loaded model.
    pub(crate) fn other(
        &self,
        q: &anyhow::Result<serve::Request>,
        loaded: Option<&Path>,
    ) -> Option<PathBuf> {
        #[derive(serde::Deserialize)]
        struct Named {
            model: Option<String>,
        }
        let Ok(r) = q else { return None };
        if !self.wants_model(q)
            || !self
                .keys
                .read()
                .unwrap()
                .who(&r.auth)
                .is_some_and(|w| w.admin)
        {
            return None;
        }
        let want = serde_json::from_slice::<Named>(&r.body).ok()?.model?;
        // Before the folders are read: most requests name the loaded model.
        if loaded.is_some_and(|p| want == self.name(p) || want == stem(p)) {
            return None;
        }
        // ponytail: two files with one name in different folders: the first of the list is meant.
        self.models()
            .into_iter()
            .find(|(id, p, _)| want == stem(p) || want == *id)
            .map(|m| m.1)
            .filter(|p| Some(p.as_path()) != loaded)
    }

    /// Adds a GGUF file from anywhere on this computer to the list (`/api/load` with `path`). Only the file's
    /// first four bytes are read, so the route tells a caller no more than whether a path is a GGUF file.
    pub(crate) fn add(&self, p: &Path) -> anyhow::Result<()> {
        anyhow::ensure!(
            p.is_absolute(),
            "{}: give the full path of the file",
            p.display()
        );
        let mut magic = [0; 4];
        std::fs::File::open(p)
            .and_then(|mut f| f.read_exact(&mut magic))
            .with_context(|| p.display().to_string())?;
        anyhow::ensure!(&magic == b"GGUF", "{}: not a GGUF file", p.display());
        let mut x = self.extra.lock().unwrap();
        if !x.iter().any(|q| q == p) {
            x.push(p.to_path_buf());
        }
        Ok(())
    }
}

/// What a request thread asks of the model's thread under `--parallel` (`Serving::serve_slots`).
pub(crate) enum Job {
    /// `prefill_cached` in a free slot; answers the logits, the tokens reused, the slot and when the prefill began.
    /// `gone` is set when the client leaves while the chat waits for a slot; the chat is then dropped.
    Chat {
        ids: Vec<u32>,
        sys: usize,
        keep: usize,
        owner: u64,
        gone: std::sync::Arc<std::sync::atomic::AtomicBool>,
        back: std::sync::mpsc::Sender<anyhow::Result<(Vec<f32>, usize, usize, Instant)>>,
    },
    /// `prefill_image` in a free slot, answered as `Chat` (no tokens reused).
    Image {
        p: vision::Prompt,
        embs: Vec<Vec<Vec<f32>>>,
        owner: u64,
        gone: std::sync::Arc<std::sync::atomic::AtomicBool>,
        back: std::sync::mpsc::Sender<anyhow::Result<(Vec<f32>, usize, usize, Instant)>>,
    },
    /// One decode step in a slot the request holds; answers the greedy next token and the logits if `logits`.
    Step {
        slot: usize,
        token: u32,
        logits: bool,
        back: std::sync::mpsc::Sender<anyhow::Result<(u32, Vec<f32>)>>,
    },
    /// The request is done with its slot.
    Done(usize),
    /// `POST /slots/{id}` (`slot_action`), refused while a request holds the slot.
    Slot {
        slot: usize,
        action: String,
        file: Option<(String, PathBuf)>,
        owner: u64,
        back: std::sync::mpsc::Sender<anyhow::Result<serde_json::Value>>,
    },
}

/// Save, restore or erase slot `id`'s cached prompt; answers as llama-server does.
pub(crate) fn slot_action(
    g: &mut GpuModel,
    id: usize,
    action: &str,
    file: Option<(String, PathBuf)>,
    owner: u64,
) -> anyhow::Result<serde_json::Value> {
    let t = Instant::now();
    let ms = || t.elapsed().as_secs_f64() * 1e3;
    Ok(match (action, file) {
        ("save", Some((f, p))) => {
            let (n, bytes) = g.save_slot(id, &p)?;
            say!("slot {id}: saved {n} tokens to {}", p.display());
            json!({"id_slot": id, "filename": f, "n_saved": n, "n_written": bytes, "timings": {"save_ms": ms()}})
        }
        ("restore", Some((f, p))) => {
            let n = g.restore_slot(id, &p, owner)?;
            say!("slot {id}: restored {n} tokens from {}", p.display());
            json!({"id_slot": id, "filename": f, "n_restored": n, "n_read": std::fs::metadata(&p).map_or(0, |m| m.len()), "timings": {"restore_ms": ms()}})
        }
        _ => json!({"id_slot": id, "n_erased": g.erase_slot(id)?}),
    })
}

/// A request's handle on the model under `--parallel`; dropping it frees the slot.
/// `conn` is the request's connection, watched while the chat waits for a slot; `started` is when the model took
/// the chat, after that wait.
pub(crate) struct Client {
    pub(crate) tx: std::sync::mpsc::Sender<Job>,
    pub(crate) slot: Option<usize>,
    pub(crate) owner: u64,
    pub(crate) conn: Option<TcpStream>,
    pub(crate) started: Option<Instant>,
}

impl Client {
    pub(crate) fn chat(
        &mut self,
        ids: &[u32],
        sys: usize,
        keep: usize,
    ) -> anyhow::Result<(Vec<f32>, usize)> {
        let ids = ids.to_vec();
        self.submit(|owner, gone, back| Job::Chat {
            ids,
            sys,
            keep,
            owner,
            gone,
            back,
        })
    }
    pub(crate) fn chat_image(
        &mut self,
        p: &vision::Prompt,
        embs: &[Vec<Vec<f32>>],
    ) -> anyhow::Result<Vec<f32>> {
        let (p, embs) = (p.clone(), embs.to_vec());
        Ok(self
            .submit(|owner, gone, back| Job::Image {
                p,
                embs,
                owner,
                gone,
                back,
            })?
            .0)
    }
    /// Send a prompt job and wait for its slot.
    pub(crate) fn submit(
        &mut self,
        job: impl FnOnce(
            u64,
            std::sync::Arc<std::sync::atomic::AtomicBool>,
            std::sync::mpsc::Sender<anyhow::Result<(Vec<f32>, usize, usize, Instant)>>,
        ) -> Job,
    ) -> anyhow::Result<(Vec<f32>, usize)> {
        if let Some(s) = self.slot.take() {
            let _ = self.tx.send(Job::Done(s));
        }
        let (back, r) = std::sync::mpsc::channel();
        let gone = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.tx
            .send(job(self.owner, gone.clone(), back))
            .map_err(|_| anyhow::anyhow!("model gone"))?;
        let (logits, reused, s, started) = loop {
            match r.recv_timeout(Duration::from_millis(250)) {
                Ok(x) => break x?,
                // A client that left is flagged, and the wait goes on: the model drops the chat if it is still queued
                // (the channel closes), or sends its slot if the prefill already started, which `handle` then frees.
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if !gone.load(Relaxed) && self.conn.as_ref().is_some_and(serve::gone) {
                        gone.store(true, Relaxed);
                    }
                }
                Err(_) if gone.load(Relaxed) => anyhow::bail!("client closed the connection"),
                Err(_) => anyhow::bail!("model gone"),
            }
        };
        (self.slot, self.started) = (Some(s), Some(started));
        Ok((logits, reused))
    }
    pub(crate) fn step(&mut self, token: u32, logits: bool) -> anyhow::Result<(u32, Vec<f32>)> {
        let slot = self.slot.context("step before chat")?;
        let (back, r) = std::sync::mpsc::channel();
        self.tx
            .send(Job::Step {
                slot,
                token,
                logits,
                back,
            })
            .map_err(|_| anyhow::anyhow!("model gone"))?;
        r.recv()?
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        if let Some(s) = self.slot {
            let _ = self.tx.send(Job::Done(s));
        }
    }
}

/// The model thread's view of the slots under `--parallel` (`Serving::serve_slots`).
#[derive(Default)]
pub(crate) struct Sched {
    /// Slots held by a request, and when each was last freed (the least recently used goes first).
    pub(crate) held: Vec<bool>,
    pub(crate) freed: Vec<u64>,
    pub(crate) tick: u64,
    /// The key that holds each slot (`Client::owner`).
    pub(crate) who: Vec<u64>,
    /// Chat jobs waiting for a free slot, and decode steps waiting for a forward (since the first came).
    pub(crate) chats: std::collections::VecDeque<Job>,
    pub(crate) steps: Vec<(
        usize,
        u32,
        bool,
        std::sync::mpsc::Sender<anyhow::Result<(u32, Vec<f32>)>>,
    )>,
    pub(crate) since: Option<Instant>,
    /// `Job::Slot`s, run before the next prefill.
    pub(crate) slot_jobs: Vec<Job>,
}

impl Sched {
    /// How long a decode step waits for the other decoding slots' steps to share its forward.
    const GATHER: Duration = Duration::from_millis(2);

    pub(crate) fn decoding(&self) -> usize {
        self.held.iter().filter(|&&h| h).count()
    }

    /// The queued chat to start next: the one whose key holds the fewest slots, the oldest among those, so that one
    /// customer's burst of requests does not hold back the others'. With one key (or none) it is the oldest.
    pub(crate) fn next_chat(&self) -> Option<usize> {
        let holds = |o: u64| {
            self.held
                .iter()
                .zip(&self.who)
                .filter(|&(&h, &w)| h && w == o)
                .count()
        };
        (0..self.chats.len()).min_by_key(|&j| {
            (
                if let Job::Chat { owner, .. } | Job::Image { owner, .. } = &self.chats[j] {
                    holds(*owner)
                } else {
                    usize::MAX
                },
                j,
            )
        })
    }

    /// How long to wait for jobs: until the steps of all decoding slots are in, at most `GATHER` after the first.
    pub(crate) fn wait(&self) -> Duration {
        match self.since {
            Some(t) if self.steps.len() < self.decoding() => {
                Self::GATHER.saturating_sub(t.elapsed())
            }
            Some(_) => Duration::ZERO,
            None => Duration::from_millis(5),
        }
    }

    /// Take the jobs that come within `wait`.
    pub(crate) fn take(&mut self, jobs: &std::sync::mpsc::Receiver<Job>, wait: Duration) {
        let mut got: Vec<Job> = jobs.recv_timeout(wait).into_iter().collect();
        got.extend(jobs.try_iter());
        for j in got {
            match j {
                Job::Done(s) => {
                    self.held[s] = false;
                    self.tick += 1;
                    self.freed[s] = self.tick;
                }
                Job::Step {
                    slot,
                    token,
                    logits,
                    back,
                } => {
                    self.since.get_or_insert_with(Instant::now);
                    self.steps.push((slot, token, logits, back));
                }
                j @ Job::Slot { .. } => self.slot_jobs.push(j),
                c => self.chats.push_back(c),
            }
        }
    }

    pub(crate) fn ready(&self) -> bool {
        self.since
            .is_some_and(|t| self.steps.len() >= self.decoding() || t.elapsed() >= Self::GATHER)
    }

    /// One forward over the oldest steps (with more than `STEP_ROWS` slots decoding, each waits its turn), in slot order
    /// (fewer graphs to capture).
    pub(crate) fn run(&mut self, g: &mut GpuModel) {
        // ponytail: fixed row count from which the GEMM forward (`step_batch`) replaces the matvec one; `calibrate`
        // should measure it per model and machine. STRATA_BATCH_MIN overrides. With experts 16: below it the step of
        // `STEP_ROWS` rows, whose missed experts the CPU worker runs beside the GPU, was faster (Qwen3.6-35B-A3B, RTX 3060).
        // Dense 4: at 4 rows step_batch took 15.9 ms against step_rows' 17.0 (Qwen3-4B Q4_K_M) and 29.4 against 36.9
        // (BF16), and from 5 rows step_rows needs two forwards.
        let min = std::env::var("STRATA_BATCH_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if g.is_moe() { 16 } else { 4 });
        let big = g.batch_cap() > 0 && self.steps.len() >= min;
        let cap = if big {
            g.batch_cap()
        } else {
            rusting_strata::gpu_model::STEP_ROWS
        };
        let batch: Vec<_> = self.steps.drain(..self.steps.len().min(cap)).collect();
        self.since = if self.steps.is_empty() {
            None
        } else {
            Some(Instant::now() - Self::GATHER)
        };
        // ponytail: a slot that holds an image prompt (RoPE offset from its KV rows) steps alone; give the batched
        // forwards per-row offsets if image chats under --parallel get common.
        let (lone, mut batch): (Vec<_>, Vec<_>) =
            batch.into_iter().partition(|b| g.slot_shifted(b.0));
        for (sl, token, want, back) in lone {
            g.use_slot(sl);
            let _ = back.send(g.step(token).map(|l| {
                (
                    rusting_strata::ops::argmax(&l) as u32,
                    if want { l } else { vec![] },
                )
            }));
        }
        // A slot whose KV cannot grow for its token (no VRAM left) fails alone, not the whole forward.
        batch.retain(|b| match g.kv_step(b.0) {
            Ok(()) => true,
            Err(err) => {
                let _ = b.3.send(Err(err));
                false
            }
        });
        if batch.is_empty() {
            return;
        }
        batch.sort_by_key(|s| s.0);
        // The batched forwards read the current slot's RoPE offset: make an unshifted slot current.
        g.use_slot(batch[0].0);
        let big = big && batch.len() >= min;
        if !big && batch.len() > rusting_strata::gpu_model::STEP_ROWS {
            self.steps
                .extend(batch.drain(rusting_strata::gpu_model::STEP_ROWS..));
            self.since = Some(Instant::now() - Self::GATHER);
        }
        let rows: Vec<_> = batch.iter().map(|b| (b.0, b.1, b.2)).collect();
        match if big {
            g.step_batch(&rows)
        } else {
            g.step_rows(&rows)
        } {
            Ok(rows) => {
                for (b, l) in batch.into_iter().zip(rows) {
                    let _ = b.3.send(Ok(l));
                }
            }
            Err(err) => {
                for b in batch {
                    let _ = b.3.send(Err(serve::copy_err(&err)));
                }
            }
        }
    }
}

impl Serving {
    /// Concurrent distributed requests (`--parallel > 1` with `Runner::Distributed`).
    /// Each request gets its own DistributedRunner (own local executor/KV, shared HeadRuntime).
    pub(crate) fn serve_distributed_slots(&self, l: &mut Loaded, e: &Engine) -> Next {
        use std::sync::{Arc, Mutex};
        let tok = &*l.tok;
        let tpl = l.tpl;
        let name = l.name.clone();
        let path = l.path.clone();
        let slots_n = e.parallel.max(1);

        let mut forked: Vec<Box<DistributedRunner<'_>>> = Vec::with_capacity(slots_n);
        {
            let Runner::Distributed(primary) = &mut l.r else {
                unreachable!("serve_distributed_slots requires DistributedRunner")
            };
            for _ in 0..slots_n {
                match primary.fork_request_runner() {
                    Ok(rn) => forked.push(Box::new(rn)),
                    Err(err) => {
                        say!("distributed parallel slot fork failed: {err:#}");
                        break;
                    }
                }
            }
        }
        // Keep l.r valid by swapping in one fork; put old primary + rest in pool.
        let (primary_box, mut pool_runners) = if let Some(temp) = forked.pop() {
            let old = std::mem::replace(&mut l.r, Runner::Distributed(temp));
            let Runner::Distributed(pb) = old else {
                unreachable!()
            };
            (pb, forked)
        } else {
            // Only 1 slot requested - shouldn't happen since we check parallel>1, but be safe.
            let mut extra = {
                let Runner::Distributed(primary) = &mut l.r else {
                    unreachable!()
                };
                Box::new(
                    primary
                        .fork_request_runner()
                        .expect("fork distributed runner"),
                )
            };
            let old = std::mem::replace(&mut l.r, Runner::Distributed(extra));
            let Runner::Distributed(pb) = old else {
                unreachable!()
            };
            (pb, Vec::new())
        };
        pool_runners.push(primary_box);
        for r in &mut pool_runners {
            r.scheduler = None;
        }
        if let Runner::Distributed(r) = &mut l.r {
            r.scheduler = None;
            *self.distributed_head.lock().unwrap() = r.remote.clone();
        }
        let pool: Arc<Mutex<Vec<Box<DistributedRunner<'_>>>>> = Arc::new(Mutex::new(pool_runners));
        let rx = self.rx.lock().unwrap();
        let mut last = Instant::now();
        let active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let next_res: Arc<Mutex<Option<Next>>> = Arc::new(Mutex::new(None));
        let ret = std::thread::scope(|sc| {
            loop {
                if let Some(n) = next_res.lock().unwrap().take() {
                    break n;
                }
                let parked = self.parked.lock().unwrap().take();
                let (c, q, i, hold) =
                    match parked.map_or_else(|| rx.recv_timeout(Duration::from_millis(200)), Ok) {
                        Ok(x) => x,
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) if self.stopped() => {
                            say!("stopped");
                            break Next::Stop;
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                            if self.idle.is_some_and(|d| last.elapsed() >= d)
                                && active.load(std::sync::atomic::Ordering::Relaxed) == 0 =>
                        {
                            break Next::Idle;
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break Next::Stop,
                    };
                let chat = self.wants_model(&q);
                if chat
                    && let Some(p) = self
                        .other(&q, Some(path.as_path()))
                        .or_else(|| self.asleep.lock().unwrap().clone())
                {
                    *self.parked.lock().unwrap() = Some((c, q, i, hold));
                    while active.load(std::sync::atomic::Ordering::Relaxed) > 0 {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    break Next::Wake(p);
                }
                loop {
                    if next_res.lock().unwrap().is_some() {
                        break;
                    }
                    if pool.lock().unwrap().is_empty() {
                        if active.load(std::sync::atomic::Ordering::Relaxed) == 0 {
                            say!("distributed slot pool exhausted with no active requests");
                            *next_res.lock().unwrap() = Some(Next::Stop);
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(10));
                        continue;
                    }
                    break;
                }
                if let Some(n) = next_res.lock().unwrap().take() {
                    *self.parked.lock().unwrap() = Some((c, q, i, hold));
                    break n;
                }
                let runner = { pool.lock().unwrap().pop() };
                let Some(runner) = runner else {
                    *self.parked.lock().unwrap() = Some((c, q, i, hold));
                    continue;
                };
                active.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let (pool_c, active_c, next_c) = (pool.clone(), active.clone(), next_res.clone());
                let serving = self;
                let name_c = name.clone();
                let path_c = path.clone();
                let t = sc.spawn(move || {
                    let mut local_next = None;
                    let mut l2 = Loaded {
                        r: Runner::Distributed(runner),
                        tok,
                        tpl,
                        name: name_c,
                        path: path_c,
                    };
                    let res = handle(c, q, Some(&mut l2), e, serving, i, &mut local_next);
                    if let Err(err) = res {
                        say!("request {i}: {err:#}");
                        serve::exit_if_gpu_dead(&err);
                    }
                    if let Some((p, w)) = local_next {
                        *next_c.lock().unwrap() = Some(Next::Load(p, w));
                    }
                    if let Runner::Distributed(mut d) = l2.r {
                        if let Some(reason) = d.fatal_error.clone() {
                            say!("distributed slot {i}: dropping poisoned runner: {reason}");
                            let replacement = {
                                let mut p = pool_c.lock().unwrap();
                                if let Some(src) = p.iter_mut().find(|r| r.fatal_error.is_none() && r.local_reload.is_some()) {
                                    match src.fork_request_runner() {
                                        Ok(r) => Some(r),
                                        Err(e) => { say!("distributed slot {i}: replacement fork failed: {e:#}"); None }
                                    }
                                } else { None }
                            };
                            if let Some(r) = replacement {
                                pool_c.lock().unwrap().push(Box::new(r));
                            } else {
                                say!("distributed slot {i}: no healthy replacement runner available; capacity reduced");
                            }
                        } else {
                            pool_c.lock().unwrap().push(d);
                        }
                    }
                    active_c.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    serving.waiting.fetch_sub(1, Relaxed);
                });
                if chat {
                    last = Instant::now();
                }
            }
        });
        // scope joins threads
        let mut p = pool.lock().unwrap();
        if let Some(runner) = p.pop() {
            l.r = Runner::Distributed(runner);
        }
        ret
    }

    /// `serve` with several slots (`--parallel`): each request runs `handle` on its own thread and sends its model
    /// work here, where prefills run one at a time (the decoding slots run between its chunks) and the decode steps of
    /// up to `TMAX` slots share a forward.
    pub(crate) fn serve_slots(&self, l: &mut Loaded, e: &Engine) -> Next {
        use std::sync::mpsc::{TryRecvError, channel};
        let Loaded {
            r,
            tok,
            tpl,
            name,
            path,
        } = l;
        let Runner::Gpu(g) = r else { unreachable!() };
        let (tx, jobs) = channel::<Job>();
        let (next, live) = (
            std::sync::Mutex::new(None),
            std::sync::atomic::AtomicUsize::new(0),
        );
        // `--auto-unload`: when the last chat request ended, and whether the loop ended for it.
        let (last, mut idle, mut wake) = (std::sync::Mutex::new(Instant::now()), false, None);
        let rx = self.rx.lock().unwrap();
        let n = g.slots();
        std::thread::scope(|sc| {
            // Owned here, so that a panic drops the queued jobs' reply channels and the request threads end (the
            // scope then joins them and the panic goes on).
            let (jobs, mut s) = (
                jobs,
                Sched {
                    held: vec![false; n],
                    freed: vec![0; n],
                    who: vec![0; n],
                    ..Default::default()
                },
            );
            let mut open = true;
            loop {
                while open && wake.is_none() && next.lock().unwrap().is_none() {
                    let parked = self.parked.lock().unwrap().take();
                    match parked.map_or_else(|| rx.try_recv(), Ok) {
                        // A chat request names another model: it waits while the replies in progress end.
                        Ok(x) if let Some(p) = self.other(&x.1, Some(path)) => {
                            *self.parked.lock().unwrap() = Some(x);
                            wake = Some(p);
                        }
                        Ok((c, q, i, hold)) => {
                            live.fetch_add(1, Relaxed);
                            let (tx, tok, tpl, name, path, next, live, last) = (
                                tx.clone(),
                                &**tok,
                                *tpl,
                                name.clone(),
                                path.clone(),
                                &next,
                                &live,
                                &last,
                            );
                            sc.spawn(move || {
                                let chat = self.wants_model(&q);
                                let mut l = Loaded {
                                    r: Runner::Slot(Client {
                                        tx,
                                        slot: None,
                                        owner: 0,
                                        conn: None,
                                        started: None,
                                    }),
                                    tok,
                                    tpl,
                                    name,
                                    path,
                                };
                                let mut nx = None;
                                // A panic still gives back the counts below, so the model thread can switch models.
                                let res =
                                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                        handle(c, q, Some(&mut l), e, self, i, &mut nx)
                                    }))
                                    .unwrap_or_else(|_| Err(anyhow::anyhow!("panicked")));
                                drop((l, hold));
                                self.waiting.fetch_sub(1, Relaxed);
                                if let Err(e) = res {
                                    say!("request {i}: {e:#}");
                                    serve::exit_if_gpu_dead(&e);
                                }
                                if nx.is_some() {
                                    *next.lock().unwrap() = nx;
                                }
                                if chat {
                                    *last.lock().unwrap() = Instant::now();
                                }
                                live.fetch_sub(1, Relaxed);
                            });
                        }
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => open = false,
                    }
                }
                if open && self.stopped() {
                    say!("stopped");
                    open = false;
                }
                if (!open || wake.is_some() || next.lock().unwrap().is_some())
                    && live.load(Relaxed) == 0
                {
                    break;
                }
                // A request that comes now stays in the queue and loads the model again.
                if live.load(Relaxed) == 0
                    && self
                        .idle
                        .is_some_and(|d| last.lock().unwrap().elapsed() >= d)
                {
                    idle = true;
                    break;
                }
                s.take(&jobs, s.wait());
                for j in std::mem::take(&mut s.slot_jobs) {
                    let Job::Slot {
                        slot,
                        action,
                        file,
                        owner,
                        back,
                    } = j
                    else {
                        unreachable!()
                    };
                    let busy = s.held.get(slot).copied().unwrap_or(false);
                    let _ = back.send(if busy {
                        Err(anyhow::anyhow!("slot {slot} is busy with a request"))
                    } else {
                        slot_action(g, slot, &action, file, owner)
                    });
                }
                // Prefill between decode steps, in the free slot whose saved state the prompt extends the furthest, else
                // the least recently used one.
                s.chats.retain(|j| !matches!(j, Job::Chat { gone, .. } | Job::Image { gone, .. } if gone.load(Relaxed)));
                // Models with a batched forward prefill the queued prompts together, one free slot each.
                let lim = g.batch_cap().max(1);
                let fits = |c: &Job| matches!(c, Job::Chat { ids, .. } if ids.len() <= g.ctx());
                let mut adm: Vec<(usize, Job)> = vec![];
                // An image prompt runs alone, in the least recently used free slot.
                if let Some(j) = s
                    .next_chat()
                    .filter(|&j| matches!(s.chats[j], Job::Image { .. }))
                    && let Some(sl) = (0..n).filter(|&i| !s.held[i]).min_by_key(|&i| s.freed[i])
                {
                    adm.push((sl, s.chats.remove(j).unwrap()));
                }
                while adm.len() < lim && !matches!(adm.first(), Some((_, Job::Image { .. }))) {
                    let Some(j) = s.next_chat() else { break };
                    if !adm.is_empty() && !(fits(&s.chats[j]) && fits(&adm[0].1)) {
                        break;
                    }
                    let Job::Chat {
                        ids, keep, owner, ..
                    } = &s.chats[j]
                    else {
                        break;
                    };
                    let Some(sl) = (0..n).filter(|&i| !s.held[i]).max_by_key(|&i| {
                        let (sv, o) = g.slot_saved(i);
                        (
                            if o == *owner && ids[..*keep].starts_with(sv) {
                                sv.len()
                            } else {
                                0
                            },
                            std::cmp::Reverse(s.freed[i]),
                        )
                    }) else {
                        break;
                    };
                    // Held while the rest are chosen, so that `next_chat` counts it against its key.
                    (s.held[sl], s.who[sl]) = (true, *owner);
                    adm.push((sl, s.chats.remove(j).unwrap()));
                }
                for (sl, _) in &adm {
                    s.held[*sl] = false;
                }
                if !adm.is_empty() {
                    // Between two prefill forwards the decoding slots run for as long as the forward before took, so
                    // long prompts share the GPU with them evenly instead of stalling them.
                    // ponytail: an even share; weigh it (or cap the prompt's chunk) if first-token time matters more.
                    let (started, mut t0) = (Instant::now(), Instant::now());
                    let res: Vec<anyhow::Result<(Vec<f32>, usize)>> = {
                        let mut between = |g: &mut GpuModel| {
                            let end = Instant::now() + t0.elapsed();
                            while s.decoding() > 0 && Instant::now() < end {
                                s.take(
                                    &jobs,
                                    s.wait().min(end.saturating_duration_since(Instant::now())),
                                );
                                if s.ready() {
                                    s.run(g);
                                }
                            }
                            t0 = Instant::now();
                            Ok(())
                        };
                        if adm.len() > 1 {
                            let list: Vec<_> = adm
                                .iter()
                                .map(|(sl, c)| {
                                    let Job::Chat {
                                        ids,
                                        sys,
                                        keep,
                                        owner,
                                        ..
                                    } = c
                                    else {
                                        unreachable!()
                                    };
                                    (*sl, *owner, &ids[..], *sys, *keep)
                                })
                                .collect();
                            match g.prefill_slots(&list, &mut between) {
                                Ok(v) => v.into_iter().map(Ok).collect(),
                                Err(e) => adm.iter().map(|_| Err(serve::copy_err(&e))).collect(),
                            }
                        } else {
                            match &adm[0] {
                                (
                                    sl,
                                    Job::Chat {
                                        ids,
                                        sys,
                                        keep,
                                        owner,
                                        ..
                                    },
                                ) => {
                                    g.use_slot(*sl);
                                    g.owner = *owner;
                                    vec![g.prefill_cached_with(ids, *sys, *keep, &mut between)]
                                }
                                (sl, Job::Image { p, embs, owner, .. }) => {
                                    g.use_slot(*sl);
                                    g.owner = *owner;
                                    vec![
                                        g.prefill_image_with(p, embs, &mut between).map(|l| (l, 0)),
                                    ]
                                }
                                _ => unreachable!(),
                            }
                        }
                    };
                    for ((sl, c), r) in adm.into_iter().zip(res) {
                        let (Job::Chat { owner, back, .. } | Job::Image { owner, back, .. }) = c
                        else {
                            unreachable!()
                        };
                        (s.held[sl], s.who[sl]) = (r.is_ok(), owner);
                        // A client that left during the prefill takes no slot.
                        if back.send(r.map(|(l, u)| (l, u, sl, started))).is_err() && s.held[sl] {
                            s.held[sl] = false;
                            s.tick += 1;
                            s.freed[sl] = s.tick;
                        }
                    }
                    gpu_model_stats(g, &mut self.stats.lock().unwrap());
                }
                if s.ready() {
                    s.run(g);
                }
            }
        });
        match (next.into_inner().unwrap(), wake) {
            (Some((p, w)), _) => Next::Load(p, w),
            (None, Some(p)) => Next::Wake(p),
            (None, None) if idle => Next::Idle,
            _ => Next::Stop,
        }
    }
}

/// Resolve `--mtp-model` / `--draft-model` (`.gguf` file, HF `.safetensors` file, or directory containing either
/// `model.gguf`/`model-dflash-q8_0.gguf` or `model.safetensors` + `config.json`) and open it as a companion GGUF.
/// If `.gguf` is missing (or `STRATA_EAGLE3_RECONVERT` / `STRATA_DFLASH_RECONVERT` is set) and `.safetensors` +
/// `config.json` are present, converts natively in Rust.
pub(crate) fn open_mtp_gguf(path: Option<&Path>) -> anyhow::Result<Option<Gguf>> {
    let Some(p) = path else { return Ok(None) };
    let reconvert = std::env::var_os("STRATA_DFLASH_RECONVERT").is_some()
        || std::env::var_os("STRATA_EAGLE3_RECONVERT").is_some();
    let cfg_probe = if p.is_dir() {
        p.join("config.json")
    } else if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
        p.with_file_name("config.json")
    } else {
        PathBuf::new()
    };
    let is_dflash = cfg_probe.exists() && rusting_strata::gguf::is_dflash_config(&cfg_probe);
    let use_q8 = std::env::var_os("STRATA_DFLASH_Q8").is_some_and(|v| v != "0");
    let gguf_name = if is_dflash {
        if use_q8 {
            "model-dflash-q8_0.gguf"
        } else {
            "model-dflash-q4_0.gguf"
        }
    } else {
        "model.gguf"
    };
    let (mut gguf, st_cfg) = if p.is_dir() {
        (
            p.join(gguf_name),
            Some((p.join("model.safetensors"), p.join("config.json"))),
        )
    } else if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
        let out = if is_dflash {
            p.with_file_name(gguf_name)
        } else {
            p.with_extension("gguf")
        };
        (
            out,
            Some((p.to_path_buf(), p.with_file_name("config.json"))),
        )
    } else if p.extension().and_then(|e| e.to_str()) == Some("bin") {
        (p.with_file_name("model.gguf"), None)
    } else {
        (p.to_path_buf(), None)
    };
    if p.is_dir() && !gguf.exists() && !p.join("model.safetensors").exists() {
        if let Ok(rd) = std::fs::read_dir(p) {
            let mut found: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|f| f.extension().and_then(|e| e.to_str()) == Some("gguf"))
                .collect();
            found.sort();
            if let Some(first) = found.into_iter().next() {
                gguf = first;
            }
        }
    }
    if let Some((st, cfg)) = st_cfg
        && (!gguf.exists() || reconvert)
        && st.exists()
        && cfg.exists()
    {
        if is_dflash {
            say!(
                "note: native Rust DFlash conversion {} -> {}",
                st.display(),
                gguf.display()
            );
            rusting_strata::gguf::convert_safetensors_dflash_to_gguf(&st, &cfg, &gguf, 40)?;
        } else {
            say!(
                "note: native Rust EAGLE3 conversion {} -> {}",
                st.display(),
                gguf.display()
            );
            rusting_strata::gguf::convert_safetensors_eagle3_to_gguf(&st, &cfg, &gguf, 48)?;
        }
    }
    anyhow::ensure!(
        gguf.exists(),
        "{}: not found (for PyTorch .bin EAGLE3 checkpoints, convert first via tools/convert_eagle3_to_gguf.py)",
        gguf.display()
    );
    Ok(Some(Gguf::open(&gguf)?))
}

/// Loads `model`, answers `w` (the /api/load request that asked for it) and serves until another model is asked
/// for or `--auto-unload` ends it. The model and its GPU memory are freed on return.
/// A model file's name without `.gguf`: its name in `/v1/models` and in the replies unless `--alias` gives one.
pub(crate) fn stem(p: &Path) -> String {
    p.file_stem()
        .and_then(|n| n.to_str())
        .unwrap_or("strata")
        .to_string()
}

/// The models the server offers: the models folder, the Hugging Face and llama.cpp caches, then `--model` and the
/// files `/api/load` was given by path, if they are elsewhere.
pub(crate) fn offered(
    dir: &Path,
    model: Option<&PathBuf>,
    extra: &[PathBuf],
) -> Vec<(String, PathBuf, u64)> {
    let mut v = serve::list_models(dir);
    for m in serve::cached_models() {
        if !v.iter().any(|x| x.1 == m.1) {
            v.push(m);
        }
    }
    for p in model.into_iter().chain(extra) {
        if !v.iter().any(|x| &x.1 == p) {
            v.push((
                p.display().to_string(),
                p.clone(),
                std::fs::metadata(p).map_or(0, |m| m.len()),
            ));
        }
    }
    v
}

pub(crate) fn build_distributed_runner<'a>(
    m: &'a Model<'a>,
    model_path: &Path,
    engine: &Engine,
    cluster: &rusting_strata::net::config::ClusterConfig,
    node_id: &str,
) -> anyhow::Result<DistributedRunner<'a>> {
    use rusting_strata::net::config::NodeRole;
    use rusting_strata::net::executor::StageExecutor;
    use rusting_strata::net::head::{HeadRuntime, HeadRuntimeConfig};
    use rusting_strata::net::partition::{Assignment, NodePartitionSpec};
    use rusting_strata::net::protocol::LayerRange;

    let node = cluster
        .node(node_id)
        .with_context(|| format!("node {node_id:?} not found in cluster config"))?;
    anyhow::ensure!(
        node.role == NodeRole::Head,
        "node {node_id:?} must have role head for distributed serve"
    );
    let model_spec_cfg = worker_select_model_spec(cluster, node, model_path)?;
    let model_spec_cfg_id = model_spec_cfg.model_id.clone();
    let model_fingerprint = m.w.g.weight_fingerprint();
    worker_validate_model_compat(model_spec_cfg, &m.w.g, &m.cfg, &model_fingerprint)?;
    if let Some(lm) = node
        .local_models
        .iter()
        .find(|lm| lm.model_id == model_spec_cfg_id)
    {
        if let Some(expected) = &lm.fingerprint {
            anyhow::ensure!(
                expected == &model_fingerprint,
                "model fingerprint mismatch for model {} on node {}: local_models config {}, local {}",
                model_spec_cfg_id,
                node.node_id,
                expected,
                model_fingerprint
            );
        }
    }
    let mut cluster = cluster.clone();
    let model_id = if model_spec_cfg_id == "auto" {
        model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string()
    } else {
        model_spec_cfg_id.clone()
    };
    let actual_model_spec = rusting_strata::net::config::ModelSpec {
        model_id: model_id.clone(),
        fingerprint: Some(model_fingerprint.clone()),
        arch: m.cfg.arch.clone(),
        n_layer: m.cfg.n_layer as u32,
        n_embd: m.cfg.n_embd as u32,
        vocab_size: Some(m.cfg.n_vocab as u32),
        context_len: None,
        dtype: None,
        path_hint: Some(model_path.to_path_buf()),
        n_embd_ple: m.cfg.n_embd_ple as u32,
        extra: serde_json::Map::new(),
    };
    if let Some(slot) = cluster
        .models
        .iter_mut()
        .find(|mm| mm.model_id == model_spec_cfg_id)
    {
        *slot = actual_model_spec.clone();
    } else if cluster.models.is_empty() {
        cluster.models.push(actual_model_spec.clone());
    } else {
        cluster.models[0] = actual_model_spec.clone();
    }
    let model_spec = &actual_model_spec;
    set_kv_env_for(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
    if engine.llama_numerics {
        unsafe { std::env::set_var("STRATA_LLAMA_NUMERICS", "1") }
    }
    if engine.fixed_experts {
        unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") }
    }
    engine.ds_env()?;

    let total_layers = m.cfg.n_layer as u32;
    let ple_layers = rusting_strata::net::partition::model_effective_ple_layers(m);
    let require_rank0_ple = rusting_strata::net::partition::model_requires_ple(m);
    let local_has_ple_table =
        node.capabilities.has_ple_table || rusting_strata::net::partition::model_has_ple_table(m);
    if require_rank0_ple {
        anyhow::ensure!(
            local_has_ple_table,
            "head node {} lacks PLE table required for PLE embedding generation",
            node_id
        );
    }
    let local_model_has_ple = rusting_strata::net::partition::model_has_ple_table(m);
    let mut specs: Vec<NodePartitionSpec> = Vec::new();
    for n in &cluster.nodes {
        match n.role {
            NodeRole::Head if n.node_id == *node_id => {
                specs.push(NodePartitionSpec {
                    node_id: n.node_id.clone(),
                    weight: worker_node_weight(n),
                    max_layers: None,
                    has_ple_table: n.capabilities.has_ple_table || local_model_has_ple,
                });
            }
            NodeRole::Worker => {
                specs.push(NodePartitionSpec {
                    node_id: n.node_id.clone(),
                    weight: worker_node_weight(n),
                    max_layers: None,
                    has_ple_table: n.capabilities.has_ple_table || local_model_has_ple,
                });
            }
            _ => {}
        }
    }
    anyhow::ensure!(
        !specs.is_empty(),
        "no nodes available for distributed execution"
    );
    let all_assignments = rusting_strata::net::partition::bootstrap_contiguous_with_ple(
        total_layers,
        &specs,
        &ple_layers,
        require_rank0_ple,
    )?;
    let head_count = all_assignments
        .iter()
        .find(|a| a.node_id == *node_id)
        .map(|a| a.len())
        .unwrap_or(1)
        .max(1)
        .min(total_layers.saturating_sub(specs.len().saturating_sub(1) as u32));
    let local_a = Assignment {
        node_id: node_id.to_string(),
        rank: 0,
        layers: 0..head_count,
    };
    let worker_specs: Vec<NodePartitionSpec> = specs
        .iter()
        .filter(|s| s.node_id != *node_id)
        .cloned()
        .collect();
    let remote_assignments: Vec<Assignment> = if worker_specs.is_empty() {
        Vec::new()
    } else {
        let rem = total_layers.saturating_sub(head_count);
        anyhow::ensure!(rem > 0, "no layers left for remote workers");
        let rem_ple: Vec<u32> = ple_layers
            .iter()
            .filter(|&&l| l >= head_count && l < total_layers)
            .map(|l| l - head_count)
            .collect();
        let mut ra = rusting_strata::net::partition::bootstrap_contiguous_with_ple(
            rem,
            &worker_specs,
            &rem_ple,
            false,
        )?;
        ra.sort_by_key(|a| a.layers.start);
        for (i, a) in ra.iter_mut().enumerate() {
            a.rank = i as u32;
            a.layers = (a.layers.start + head_count)..(a.layers.end + head_count);
        }
        ra
    };
    if !remote_assignments.is_empty() {
        anyhow::ensure!(
            remote_assignments[0].layers.start == local_a.layers.end,
            "remote pipeline must start at local range end"
        );
        anyhow::ensure!(
            remote_assignments.last().unwrap().layers.end == total_layers,
            "remote pipeline must end at total_layers"
        );
    } else {
        anyhow::ensure!(
            local_a.layers.end == total_layers,
            "single-node distributed config must cover all layers"
        );
    }

    let mem_budget = node
        .memory
        .effective_budget_bytes()
        .map(|b| b.saturating_sub(node.memory.reserve_bytes) as usize)
        .unwrap_or(0);
    let range = LayerRange {
        start: local_a.layers.start,
        end: local_a.layers.end,
    };
    let unsupported_reason = if m.cfg.mhc_streams != 0 {
        Some(format!("mHC models (mhc_streams={})", m.cfg.mhc_streams))
    } else {
        None
    };

    let want_gpu = engine.gpu;
    let local: Box<dyn StageExecutor + 'a> = if want_gpu {
        if let Some(reason) = &unsupported_reason {
            say!("warning: distributed GPU executor may not support {reason}; attempting load");
        }
        match backend::open_all(engine.backend.as_deref(), &engine.device) {
            Ok(bk) => {
                anyhow::ensure!(
                    bk.len() == 1,
                    "distributed GPU executor currently supports a single device; got {} devices",
                    bk.len()
                );
                let margins = vram_margins(&engine.vram_margin, &engine.device)?;
                let vram_margin = margins.get(0).copied().unwrap_or(512) << 20;
                let gpu = bk.into_iter().next().unwrap();
                let exec = rusting_strata::net::gpu_executor::GpuRangeExecutor::load_range(
                    m,
                    gpu,
                    engine.ctx,
                    engine.chunk(),
                    vram_margin,
                    engine.mtp(),
                    range.start as usize..range.end as usize,
                    1,
                )
                .with_context(|| {
                    format!(
                        "failed to load distributed GPU range executor for layers {}..{}",
                        range.start, range.end
                    )
                })?;
                Box::new(exec)
            }
            Err(e) => {
                say!(
                    "no GPU backend available ({e:#}); falling back to CPU executor for distributed rank 0"
                );
                if let Some(reason) = &unsupported_reason {
                    anyhow::bail!(
                        "CPU range executor unsupported for {reason}; cannot start distributed serve for this model"
                    );
                }
                let cpu_threads = engine.threads.or(physical_cores());
                if let Some(n) = cpu_threads {
                    let _ = rayon::ThreadPoolBuilder::new()
                        .num_threads(n)
                        .build_global();
                }
                Box::new(rusting_strata::net::cpu_executor::CpuRangeExecutor::new(
                    m,
                    range.clone(),
                    mem_budget,
                )?)
            }
        }
    } else {
        if let Some(reason) = &unsupported_reason {
            anyhow::bail!(
                "CPU range executor unsupported for {reason}; cannot start distributed serve for this model"
            );
        }
        let cpu_threads = engine.threads.or(physical_cores());
        if let Some(n) = cpu_threads {
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build_global();
        }
        Box::new(rusting_strata::net::cpu_executor::CpuRangeExecutor::new(
            m,
            range.clone(),
            mem_budget,
        )?)
    };

    let mut scheduler_assignments = vec![rusting_strata::net::partition::Assignment {
        node_id: node_id.to_string(),
        rank: 0,
        layers: local_a.layers.clone(),
    }];
    for (i, a) in remote_assignments.iter().enumerate() {
        scheduler_assignments.push(rusting_strata::net::partition::Assignment {
            node_id: a.node_id.clone(),
            rank: (i as u32) + 1,
            layers: a.layers.clone(),
        });
    }
    rusting_strata::net::partition::validate_contiguous_assignments(
        &scheduler_assignments,
        total_layers,
    )?;
    let mut ple_capable: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for n in &cluster.nodes {
        let has_ple = if n.node_id == *node_id {
            n.capabilities.has_ple_table || local_model_has_ple
        } else {
            n.capabilities.has_ple_table
        };
        if has_ple {
            ple_capable.insert(n.node_id.clone());
        }
    }
    rusting_strata::net::partition::validate_ple_assignment(
        &scheduler_assignments,
        &ple_layers,
        &ple_capable,
        require_rank0_ple,
    )?;
    let assignment_generation = 1u64;
    let mut hr_cfg = HeadRuntimeConfig::from_cluster(&cluster, node_id.to_string());
    hr_cfg.max_active_requests = 64;
    hr_cfg.event_cap = 256;
    hr_cfg.inbound_cap = 256;
    hr_cfg.assignment_generation = assignment_generation;
    hr_cfg.model_fingerprints = vec![rusting_strata::net::protocol::ModelFingerprint {
        model_id: model_spec.model_id.clone(),
        fingerprint: model_fingerprint.clone(),
    }];
    hr_cfg.head_local_has_ple_table = cluster
        .node(node_id)
        .is_some_and(|n| n.capabilities.has_ple_table)
        || local_model_has_ple;
    hr_cfg.ple_layers = if local_model_has_ple {
        (0..total_layers).collect()
    } else {
        Vec::new()
    };
    hr_cfg.require_rank0_ple = local_model_has_ple;
    let remote = Some(std::sync::Arc::new(HeadRuntime::connect_with_assignments(
        &cluster,
        hr_cfg,
        &model_spec.model_id,
        total_layers,
        remote_assignments,
    )?));
    let scheduler = if engine.parallel > 1 {
        None
    } else {
        remote
            .as_ref()
            .map(|_| rusting_strata::net::scheduler::Scheduler::new(cluster.scheduler.clone()))
    };

    let reload_engine = engine.clone();
    let reload_unsupported = unsupported_reason.clone();
    let reload_mem_budget = mem_budget;
    let reload_want_gpu = want_gpu;
    let local_reload: Option<LocalReloadFactory<'a>> = Some(Box::new(move |range: LayerRange| {
        anyhow::ensure!(
            range.end > range.start && range.end <= total_layers,
            "invalid local reload range {}..{} for {} layers",
            range.start,
            range.end,
            total_layers
        );
        if reload_want_gpu {
            if let Some(reason) = &reload_unsupported {
                say!(
                    "warning: distributed GPU executor reload may not support {reason}; attempting load"
                );
            }
            match backend::open_all(reload_engine.backend.as_deref(), &reload_engine.device) {
                Ok(bk) => {
                    anyhow::ensure!(
                        bk.len() == 1,
                        "distributed GPU executor reload currently supports a single device; got {} devices",
                        bk.len()
                    );
                    let margins = vram_margins(&reload_engine.vram_margin, &reload_engine.device)?;
                    let vram_margin = margins.get(0).copied().unwrap_or(512) << 20;
                    let gpu = bk.into_iter().next().unwrap();
                    let exec = rusting_strata::net::gpu_executor::GpuRangeExecutor::load_range(
                        m,
                        gpu,
                        reload_engine.ctx,
                        reload_engine.chunk(),
                        vram_margin,
                        reload_engine.mtp(),
                        range.start as usize..range.end as usize,
                        1,
                    )
                    .with_context(|| {
                        format!(
                            "failed to reload distributed GPU range executor for layers {}..{}",
                            range.start, range.end
                        )
                    })?;
                    Ok(Box::new(exec)
                        as Box<
                            dyn rusting_strata::net::executor::StageExecutor + Send,
                        >)
                }
                Err(e) => {
                    say!(
                        "no GPU backend available ({e:#}); falling back to CPU executor for distributed local reload"
                    );
                    if let Some(reason) = &reload_unsupported {
                        anyhow::bail!(
                            "CPU range executor reload unsupported for {reason}; cannot reload distributed local range"
                        );
                    }
                    let cpu_threads = reload_engine.threads.or(physical_cores());
                    if let Some(n) = cpu_threads {
                        let _ = rayon::ThreadPoolBuilder::new()
                            .num_threads(n)
                            .build_global();
                    }
                    Ok(
                        Box::new(rusting_strata::net::cpu_executor::CpuRangeExecutor::new(
                            m,
                            range.clone(),
                            reload_mem_budget,
                        )?)
                            as Box<dyn rusting_strata::net::executor::StageExecutor + Send>,
                    )
                }
            }
        } else {
            if let Some(reason) = &reload_unsupported {
                anyhow::bail!(
                    "CPU range executor reload unsupported for {reason}; cannot reload distributed local range"
                );
            }
            let cpu_threads = reload_engine.threads.or(physical_cores());
            if let Some(n) = cpu_threads {
                let _ = rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build_global();
            }
            Ok(
                Box::new(rusting_strata::net::cpu_executor::CpuRangeExecutor::new(
                    m,
                    range.clone(),
                    reload_mem_budget,
                )?) as Box<dyn rusting_strata::net::executor::StageExecutor + Send>,
            )
        }
    }));

    say!(
        "distributed serve: model {} local {}..{} / {} remote_nodes {}",
        model_spec.model_id,
        range.start,
        range.end,
        total_layers,
        remote.as_ref().map(|r| r.stats().peers.len()).unwrap_or(0)
    );

    let _ = local.range();
    Ok(DistributedRunner {
        model: m,
        local,
        remote,
        total_layers,
        n_embd: m.cfg.n_embd as u32,
        request_id: 0,
        request_id_alloc: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
        pos: 0,
        seq: 0,
        next_seq: 1,
        cancelled: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        scheduler,
        scheduler_assignments,
        scheduler_model_id: model_spec.model_id.clone(),
        scheduler_node_id: node_id.to_string(),
        scheduler_local_range: local_a.layers.clone(),
        network_stats: std::sync::Arc::new(std::sync::Mutex::new(None)),
        local_reload,
        assignment_generation,
        ple_layers,
        require_rank0_ple,
        local_has_ple_table,
        local_storage_backed: node.capabilities.mmap_weights
            || node.capabilities.storage_tier.is_storage_backed(),
        local_storage_tier: node.capabilities.storage_tier,
        pending_events: Vec::new(),
        fatal_error: None,
        ple_prev: [-1, -1],
        last_draft_tokens: Vec::new(),
        mtp_draft_n: engine.mtp().min(4),
        stage_timing: rusting_strata::net::telemetry::StageTimingTracker::new(0.2),
        last_stage_sample: None,
    })
}

pub(crate) fn serve_model(
    model: &Path,
    mut engine: Engine,
    s: &Serving,
    w: &mut Option<TcpStream>,
) -> anyhow::Result<Next> {
    say!("loading {}", model.display());
    let name = s.name(model);
    {
        let mut st = s.stats.lock().unwrap();
        st.unload(Some(name.clone()));
        st.file = stem(model);
        st.ctx = engine.ctx;
        st.ram_cap = engine.ram_cap();
    }
    engine.own_calib(model);
    let g = Gguf::open(model)?;
    engine.own_warn(&g);
    let arch = g
        .get("general.architecture")?
        .as_str()
        .context("general.architecture")?;
    s.stats.lock().unwrap().ctx_train = g
        .meta
        .get(&format!("{arch}.context_length"))
        .and_then(|v| v.as_u64());
    let tok = Tokenizer::from_gguf(&g)?;
    let distributed = s.network.clone();
    let _own = (!distributed.is_some() && rusting_strata::config::OWN_ARCHS.contains(&arch))
        .then(OwnState::new);
    let (aux_g, m);
    let mut r = if let Some((cluster, node_id)) = distributed.as_ref() {
        anyhow::ensure!(
            !rusting_strata::config::OWN_ARCHS.contains(&arch),
            "distributed serve does not support model architecture {arch:?} in this MVP"
        );
        anyhow::ensure!(
            (1..=255).contains(&engine.parallel),
            "distributed serve supports --parallel 1..=255 only"
        );
        aux_g = open_mtp_gguf(engine.aux_model_path())?;
        m = engine.load_inference_model(&g, aux_g.as_ref())?;
        Runner::Distributed(Box::new(build_distributed_runner(
            &m, model, &engine, cluster, node_id,
        )?))
    } else if _own.is_some() {
        let mmproj = engine.mmproj_for(model);
        Runner::Own(match arch {
            "gemma4" => rusting_strata::gemma4::serve(&g, &tok, &name, mmproj.as_deref())?,
            "glm5-next" => rusting_strata::glm::serve(&g, &tok, &name)?,
            "deepseek41" => rusting_strata::deepseek::chat::serve(&g, &tok, &name)?,
            rusting_strata::hy4::ARCH => rusting_strata::hy4::chat::serve(&g, &tok, &name)?,
            rusting_strata::kolibri::ARCH => rusting_strata::kolibri::chat::serve(&g, &tok, &name)?,
            rusting_strata::gigachat4::ARCH => {
                rusting_strata::gigachat4::chat::serve(&g, &tok, &name)?
            }
            rusting_strata::raon::ARCH => rusting_strata::raon::chat::serve(&g, &tok, &name)?,
            _ => rusting_strata::inkling2::chat::serve(
                &g,
                &tok,
                &name,
                rusting_strata::inkling2::chat::Inkling2Opts {
                    max_ctx: 0,
                    sampler: engine.sampler(),
                    thinking_budget: engine.thinking_budget,
                    think_default: engine.think_default,
                    mmproj,
                    draft_model: engine.draft_model.clone(),
                    ngram_cfg: engine.ngram_config()?,
                },
            )?,
        })
    } else {
        aux_g = open_mtp_gguf(engine.aux_model_path())?;
        m = engine.load_inference_model(&g, aux_g.as_ref())?;
        engine.runner(&m, model)?
    };
    // Serving decodes one reply after a (usually cached) prompt: follow the reply's routing, not the prompt's.
    if let Runner::Gpu(g) = &mut r {
        g.set_decode_only(true);
    }
    {
        let mut st = s.stats.lock().unwrap();
        st.loading = false;
        (st.backend, st.device, st.ctx, st.slots) = match &r {
            Runner::Gpu(g) => (g.gpu.name().into(), g.gpu.device(), engine.ctx, g.slots()),
            Runner::Distributed(_) => ("distributed".into(), "cluster".into(), engine.ctx, 1),
            Runner::Own(_) => {
                let d = rusting_strata::deepseek::mat::dev_stats();
                (
                    d.as_ref().map_or("cpu", |d| d.0).into(),
                    d.map(|d| d.1).unwrap_or_default(),
                    rusting_strata::ctx_limit(st.ctx_train.unwrap_or(0) as usize),
                    1,
                )
            }
            _ => ("cpu".into(), String::new(), engine.ctx, 1),
        };
        st.own = matches!(r, Runner::Own(_));
        gpu_stats(&r, &mut st);
    }
    let mut l = Loaded {
        r,
        tok: &tok,
        tpl: if _own.is_some() {
            Template::Xml
        } else {
            template(&g)
        },
        name: name.clone(),
        path: model.to_path_buf(),
    };
    say!("loaded {}", l.name);
    if let Some(mut w) = w.take() {
        let b = json!({"loaded": l.name}).to_string();
        let _ = write!(
            w,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        );
    }
    let next = s.serve(Some(&mut l), &engine);
    s.stats.lock().unwrap().unload(None);
    // A failed profile save must not stop the server between two models.
    if let Err(e) = l.r.finish() {
        say!("{e:#}");
    }
    Ok(next)
}

/// The side panel's device memory, expert cache and MTP counts.
pub(crate) fn gpu_stats(r: &Runner, s: &mut serve::Stats) {
    match r {
        Runner::Gpu(g) => gpu_model_stats(g, s),
        Runner::Own(_) => s.vram = rusting_strata::deepseek::mat::dev_stats().and_then(|d| d.2),
        Runner::Distributed(d) => {
            let mut net = d
                .network_stats
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if net.is_none() {
                if let Some(rh) = &d.remote {
                    let hs = rh.stats();
                    net = Some(serde_json::json!({
                        "model_id": d.scheduler_model_id,
                        "node_id": d.scheduler_node_id,
                        "local_range": {"start": d.scheduler_local_range.start, "end": d.scheduler_local_range.end},
                        "total_layers": d.total_layers,
                        "peers": hs.peers.iter().map(|p| serde_json::json!({
                            "node_id": p.node_id,
                            "connected": p.connected,
                            "range": p.range.as_ref().map(|rr| serde_json::json!({"start": rr.start, "end": rr.end})),
                            "queue_depth": p.outbound_queue_depth,
                            "bytes_sent": p.link.bytes_sent,
                            "bytes_received": p.link.bytes_received,
                            "rtt_ewma_ms": p.link.rtt.ewma.map(|v| v * 1000.0),
                            "loss_ppm": p.link.loss_ppm,
                            "last_error": p.link.last_error,
                            "phase": p.phase.map(|v| v.as_str()),
                            "context_bucket": p.context_bucket.map(|v| v.label()),
                            "input_wait_ms": p.input_wait_ms,
                            "compute_ms": p.compute_ms,
                            "memory_stall_ms": p.memory_stall_ms,
                            "output_send_ms": p.output_send_ms,
                            "queue_wait_ms": p.queue_wait_ms,
                            "effective_stage_ms": p.effective_stage_ms,
                            "ms_per_layer": p.ms_per_layer,
                            "owned_layers": p.owned_layers,
                            "tokens_processed_window": p.tokens_processed_window,
                            "kv_length": p.kv_length
                        })).collect::<Vec<_>>(),
                    }));
                }
            }
            s.network = net;
        }
        _ => {}
    }
}

/// What a model outside the main engine leaves in the process: the GPUs of `deepseek::mat` and the `STRATA_*`
/// defaults its architecture set. Dropping it frees the GPUs and puts the variables back, so the next model (of any
/// architecture) starts clean.
pub(crate) struct OwnState(Vec<(&'static str, Option<std::ffi::OsString>)>);

impl OwnState {
    pub(crate) fn new() -> OwnState {
        OwnState(
            [
                "STRATA_DS_GPU",
                "STRATA_DS_GPU_FRACTION",
                "STRATA_DS_GPU_EXPERTS",
                "STRATA_DS_NOEVICT",
                "STRATA_GLM_PREFETCH",
            ]
            .map(|k| (k, std::env::var_os(k)))
            .into(),
        )
    }
}

impl Drop for OwnState {
    fn drop(&mut self) {
        rusting_strata::deepseek::mat::dev_free();
        for (k, v) in &self.0 {
            unsafe {
                match v {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
        }
    }
}

pub(crate) fn gpu_model_stats(g: &GpuModel, s: &mut serve::Stats) {
    s.vram = g
        .gpu
        .mem_info()
        .ok()
        .map(|(f, t)| ((t - f) as u64, t as u64));
    s.experts = g.cache.as_ref().map(|_| (g.hits as u64, g.misses as u64));
    s.drafts = (g.drafts.0 > 0).then_some((g.drafts.0 as u64, g.drafts.1 as u64));
}

/// Default models folder: `$XDG_DATA_HOME`, `%LOCALAPPDATA%` on Windows, else `~/.local/share`.
/// The totals behind `rustingstrata stats`, next to the default models folder.
pub(crate) fn usage_file() -> PathBuf {
    models_dir_default().with_file_name("usage.json")
}

pub(crate) fn models_dir_default() -> PathBuf {
    std::env::var_os("XDG_DATA_HOME")
        .or_else(|| std::env::var_os("LOCALAPPDATA"))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".local/share")
        })
        .join("rusting_strata")
        .join("models")
}

pub(crate) fn open_browser(url: &str) {
    #[cfg(windows)]
    let r = std::process::Command::new("cmd")
        .args(["/c", "start", "", url])
        .spawn();
    #[cfg(target_os = "macos")]
    let r = std::process::Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let r = std::process::Command::new("xdg-open").arg(url).spawn();
    if let Err(e) = r {
        say!("could not open a browser ({e}); open {url}");
    }
}

/// One Messages API stream event.
pub(crate) fn sse(w: &mut impl Write, v: serde_json::Value) -> anyhow::Result<()> {
    Ok(write!(
        w,
        "event: {}\ndata: {v}\n\n",
        v["type"].as_str().unwrap_or_default()
    )?)
}

/// Streamed reply text as a Messages API text block (index 0), started by the first piece.
pub(crate) fn text_delta(w: &mut impl Write, opened: &mut bool, t: &str) -> anyhow::Result<()> {
    if !std::mem::replace(opened, true) {
        sse(
            w,
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        )?;
    }
    sse(
        w,
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": t}}),
    )
}

pub(crate) fn llama_timings(l: &serve::Last) -> serde_json::Value {
    serve::timings(
        l.prompt_tokens,
        l.cached_tokens,
        l.completion_tokens,
        l.prefill_ms,
        l.decode_ms,
    )
}

/// The chat page, served by the connection threads of `strata serve`.
use rusting_strata::serve::PAGE;

/// The Messages API needs the main engine: for another model the request gets a 400, and true is returned.
pub(crate) fn anthropic_refused(w: &mut TcpStream, r: &Runner) -> bool {
    let own = matches!(r, Runner::Own(_));
    if own {
        serve::send(
            w,
            "400 Bad Request",
            "application/json",
            r#"{"error":{"message":"the Messages API is not available for this model; use /v1/chat/completions","type":"invalid_request_error"}}"#,
        );
    }
    own
}

pub(crate) fn handle(
    mut w: TcpStream,
    q: anyhow::Result<serve::Request>,
    l: Option<&mut Loaded>,
    e: &Engine,
    s: &Serving,
    i: usize,
    next: &mut Option<(PathBuf, TcpStream)>,
) -> anyhow::Result<()> {
    // The response head of a streamed chat that waited in the queue may be out already: then a refusal is one
    // error line of the stream.
    let head_sent = q
        .as_ref()
        .ok()
        .and_then(|r| r.queued.as_ref())
        .is_some_and(|x| x.take());
    let dist_watch_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    struct DistWatchGuard(std::sync::Arc<std::sync::atomic::AtomicBool>);
    impl Drop for DistWatchGuard {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let _dist_watch_guard = DistWatchGuard(dist_watch_done.clone());
    let send = |w: &mut TcpStream, status: &str, v: serde_json::Value| -> anyhow::Result<()> {
        let b = v.to_string();
        if head_sent {
            return Ok(write!(w, "data: {b}\n\n")?);
        }
        Ok(write!(
            w,
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        )?)
    };
    // A malformed request gets a 400 (best effort: the client may be gone) and is still logged.
    let serve::Request {
        method,
        path,
        host,
        auth,
        worker_key,
        json,
        body,
        ..
    } = match q {
        Ok(q) => q,
        Err(err) => {
            let _ = send(
                &mut w,
                "400 Bad Request",
                json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}),
            );
            return Err(err);
        }
    };
    let created = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)?
        .as_secs();
    let route = path.split('?').next().unwrap_or_default();
    let worker_ok = matches!(route, "/api/worker/register" | "/api/worker/ready")
        && s.worker_key
            .as_deref()
            .is_some_and(|k| !k.is_empty() && k == worker_key);
    // Browsers can reach a loopback server: the Host check stops DNS rebinding, and requiring a JSON content type
    // makes a cross-site POST need a CORS preflight, which is never answered.
    // With a key the check is not needed (a rebinding page has no key) and would refuse a reverse proxy's Host.
    let keys = s.keys.read().unwrap().clone();
    if !keys.any() && !serve::host_ok(&host, &s.addr, &s.allowed_hosts) {
        return send(
            &mut w,
            "403 Forbidden",
            json!({"error": {"message": "bad Host header: name this host with --allowed-hosts, or set --api-key", "type": "forbidden"}}),
        );
    }
    let who = if let Some(who) = keys.who(&auth) {
        who
    } else if worker_ok {
        serve::Who {
            name: "worker".to_string(),
            id: 0,
            admin: false,
        }
    } else {
        return send(
            &mut w,
            "401 Unauthorized",
            json!({"error": {"message": "missing or wrong API key", "type": "invalid_api_key"}}),
        );
    };
    if method == "POST" && !json {
        return send(
            &mut w,
            "415 Unsupported Media Type",
            json!({"error": {"message": "Content-Type must be application/json", "type": "invalid_request_error"}}),
        );
    }
    // Claude Code adds `?beta=true`.
    // Customer keys may not load models, download files or read the server's stats.
    if !who.admin
        && !worker_ok
        && !matches!(
            route,
            "/v1/chat/completions"
                | "/v1/messages"
                | "/v1/messages/count_tokens"
                | "/v1/models"
                | "/tokenize"
                | "/detokenize"
        )
    {
        return send(
            &mut w,
            "403 Forbidden",
            json!({"error": {"message": "this key may use only /v1/chat/completions, /v1/messages (and count_tokens), /v1/models, /tokenize and /detokenize", "type": "permission_error"}}),
        );
    }
    match (method.as_str(), route) {
        ("GET", "/api/models") => {
            // The model `--auto-unload` freed counts as loaded: a chat loads it again.
            let asleep = s.asleep.lock().unwrap().clone();
            let models: Vec<_> = s.models().into_iter().map(|(id, p, n)| json!({"id": id, "bytes": n, "image": e.mmproj_for(&p).is_some(), "loaded": l.as_ref().is_some_and(|l| l.path == p) || asleep.as_ref() == Some(&p)})).collect();
            // The values in effect: with a model loaded, `chunk` and `mtp` include its calibration.
            let options = json!({"ctx": e.ctx, "kv": e.kv, "cache_ram": e.cache_ram, "vram_margin": e.vram_margin.join(","), "mtp": e.mtp, "chunk": e.chunk,
                "gpu": e.gpu, "ctx_train": s.stats.lock().unwrap().ctx_train,
                // false: a GPU model with no calibration file (the page offers to calibrate it).
                "calibrated": l.as_ref().filter(|l| e.gpu && !matches!(l.r, Runner::Own(_))).map(|l| calibration_path(&l.path, &s.stats.lock().unwrap().backend, &e.device).exists())});
            send(
                &mut w,
                "200 OK",
                json!({"dir": s.dir, "models": models, "options": options}),
            )
        }
        ("POST", "/api/shutdown") => {
            if !s.allow_remote_shutdown {
                return send(
                    &mut w,
                    "403 Forbidden",
                    json!({"error": {"message": "remote shutdown is disabled (start with --allow-remote-shutdown)", "type": "permission_error"}}),
                );
            }
            say!("remote shutdown requested via /api/shutdown");
            s.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            send(
                &mut w,
                "200 OK",
                json!({"ok": true, "message": "shutting down"}),
            )
        }
        ("POST", "/api/worker/register") => {
            let v: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let node_id = v["node_id"].as_str().unwrap_or("worker").to_string();
            let addr = v["addr"].as_str().unwrap_or("").to_string();
            if addr.is_empty() {
                return send(
                    &mut w,
                    "400 Bad Request",
                    json!({"error":{"message":"addr required"}}),
                );
            }
            let Some((cluster, _head_node_id)) = s.network.clone() else {
                return send(
                    &mut w,
                    "503 Service Unavailable",
                    json!({"error":{"message":"head not running in networked mode"}}),
                );
            };
            let hr = s.distributed_head.lock().unwrap().clone();
            let Some(hr) = hr else {
                return send(
                    &mut w,
                    "503 Service Unavailable",
                    json!({"error":{"message":"distributed head runtime not ready"}}),
                );
            };
            let model_id = cluster
                .models
                .first()
                .map(|m| m.model_id.clone())
                .unwrap_or_default();
            let total_layers = cluster.models.first().map(|m| m.n_layer).unwrap_or(0);
            // MVP guard: dynamic registration is safe only when no other remote workers are connected.
            let snap = hr.stats();
            if snap.pending_adds.iter().any(|(nid, _)| nid == &node_id) {
                return send(
                    &mut w,
                    "409 Conflict",
                    json!({"error":{"message":"worker add already in progress; retry"}}),
                );
            }
            let known_in_config = cluster.nodes.iter().any(|n| {
                n.node_id == node_id && n.role == rusting_strata::net::config::NodeRole::Worker
            });
            let other_pending = snap.pending_adds.iter().any(|(nid, _)| nid != &node_id);
            let other_assigned_peer = snap
                .peers
                .iter()
                .any(|p| p.node_id != node_id && (p.connected || p.range.is_some()));
            if !known_in_config && (other_assigned_peer || other_pending) {
                return send(
                    &mut w,
                    "409 Conflict",
                    json!({"error":{"message":"dynamic worker registration refused: unknown worker and other assigned remote workers already present; include worker in --network-config for multi-worker setup"}}),
                );
            }
            let req_fp = v["model_fingerprint"].as_str().map(|s| s.to_string());
            if !hr.model_fingerprints().is_empty() {
                let Some(fp) = req_fp.as_deref() else {
                    return send(
                        &mut w,
                        "400 Bad Request",
                        json!({"error":{"message":"model_fingerprint required"}}),
                    );
                };
                if !hr.model_fingerprints().iter().any(|m| m.fingerprint == fp) {
                    return send(
                        &mut w,
                        "400 Bad Request",
                        json!({"error":{"message":"model_fingerprint mismatch"}}),
                    );
                }
            }
            let mut node_cfg = cluster.node(&node_id).cloned().unwrap_or_else(|| {
                let mut n = cluster
                    .nodes
                    .iter()
                    .find(|n| n.role == rusting_strata::net::config::NodeRole::Worker)
                    .cloned()
                    .unwrap_or_default();
                n.node_id = node_id.clone();
                n.role = rusting_strata::net::config::NodeRole::Worker;
                n
            });
            node_cfg.address = addr.clone();
            node_cfg.node_id = node_id.clone();
            node_cfg.role = rusting_strata::net::config::NodeRole::Worker;
            if let Some(caps) = v.get("caps") {
                if let Some(b) = caps.get("has_ple_table").and_then(|x| x.as_bool()) {
                    node_cfg.capabilities.has_ple_table = b;
                }
                if let Some(b) = caps.get("cpu_executor").and_then(|x| x.as_bool()) {
                    node_cfg.capabilities.cpu_executor = b;
                }
                if let Some(b) = caps.get("gpu_executor").and_then(|x| x.as_bool()) {
                    node_cfg.capabilities.gpu_executor = b;
                }
                if let Some(b) = caps.get("has_gpu").and_then(|x| x.as_bool()) {
                    node_cfg.capabilities.has_gpu = b;
                }
            }
            let mut head_local_end = hr.head_local_end();
            let snap = hr.stats();
            if head_local_end >= total_layers {
                let has_remote = snap.peers.iter().any(|p| p.node_id != node_id && p.range.is_some())
                    || snap.pending_adds.iter().any(|(nid, _)| nid != &node_id)
                    || hr
                        .assignment_reservations_snapshot()
                        .iter()
                        .any(|(nid, _)| nid != &node_id);
                if !has_remote && total_layers > 1 {
                    let split = (total_layers / 2).max(1).min(total_layers - 1);
                    hr.set_head_local_end(split);
                    head_local_end = split;
                } else {
                    return send(
                        &mut w,
                        "409 Conflict",
                        json!({"error":{"message":"head has no remote layer range available for auto-discovered worker; restart with --network-config including worker ranges"}}),
                    );
                }
            }
            let mut occupied: Vec<(String, std::ops::Range<u32>)> = Vec::new();
            for p in &snap.peers {
                if p.node_id == node_id {
                    continue;
                }
                if let Some(r) = p.range.as_ref() {
                    occupied.push((p.node_id.clone(), r.start..r.end));
                }
            }
            for (nid, r) in &snap.pending_adds {
                if nid == &node_id {
                    continue;
                }
                if !occupied.iter().any(|(n, _)| n == nid) {
                    occupied.push((nid.clone(), r.start..r.end));
                }
            }
            for (nid, a) in hr.assignment_reservations_snapshot() {
                if nid == node_id {
                    continue;
                }
                if !occupied.iter().any(|(n, _)| n == &nid) {
                    occupied.push((nid, a.layers.start..a.layers.end));
                }
            }
            let mut connected_prefix_end = head_local_end;
            loop {
                let next = snap.peers.iter().find(|p| {
                    p.connected
                        && p.range
                            .as_ref()
                            .is_some_and(|r| r.start == connected_prefix_end)
                });
                let Some(p) = next else {
                    break;
                };
                connected_prefix_end = p.range.as_ref().unwrap().end;
            }
            let connected_noncontig = {
                let mut end = head_local_end;
                let mut ok = true;
                let mut seen = std::collections::BTreeSet::new();
                loop {
                    let next = snap
                        .peers
                        .iter()
                        .find(|p| p.connected && p.range.as_ref().is_some_and(|r| r.start == end));
                    let Some(p) = next else {
                        break;
                    };
                    if !seen.insert(p.node_id.clone()) {
                        ok = false;
                        break;
                    }
                    end = p.range.as_ref().unwrap().end;
                }
                // any connected peer range outside contiguous connected prefix is bad
                ok && !snap.peers.iter().any(|p| {
                    p.connected
                        && p.range
                            .as_ref()
                            .is_some_and(|r| !(r.start >= head_local_end && r.end <= end))
                })
            };
            if !connected_noncontig {
                return send(
                    &mut w,
                    "409 Conflict",
                    json!({"error":{"message":"connected remote peers are not a contiguous prefix; cannot auto-assign safely"}}),
                );
            }
            let slot_blocked = occupied
                .iter()
                .any(|(nid, r)| nid != &node_id && r.start == connected_prefix_end);
            if slot_blocked
                && !snap.peers.iter().any(|p| {
                    p.node_id == node_id
                        && !p.connected
                        && p.range
                            .as_ref()
                            .is_some_and(|r| r.start == connected_prefix_end)
                })
            {
                return send(
                    &mut w,
                    "409 Conflict",
                    json!({"error":{"message": format!("next contiguous remote slot at {connected_prefix_end} is occupied by pending/reserved/disconnected assignment; retry later")}}),
                );
            }
            let rejoin = snap
                .peers
                .iter()
                .find(|p| {
                    p.node_id == node_id
                        && !p.connected
                        && !snap.pending_adds.iter().any(|(nid, _)| nid == &node_id)
                        && p.range.as_ref().is_some_and(|r| {
                            r.start == connected_prefix_end
                                && r.end > r.start
                                && r.end <= total_layers
                        })
                })
                .and_then(|p| p.range.clone());
            let mut nodes = cluster.nodes.clone();
            if !nodes.iter().any(|n| n.node_id == node_id) {
                nodes.push(node_cfg.clone());
            } else if let Some(n) = nodes.iter_mut().find(|n| n.node_id == node_id) {
                *n = node_cfg.clone();
            }
            let occupied_ids: std::collections::BTreeSet<String> =
                occupied.iter().map(|(n, _)| n.clone()).collect();
            let specs: Vec<rusting_strata::net::partition::NodePartitionSpec> = nodes
                .iter()
                .filter(|n| {
                    n.role == rusting_strata::net::config::NodeRole::Worker
                        && !occupied_ids.contains(&n.node_id)
                })
                .map(|n| rusting_strata::net::partition::NodePartitionSpec {
                    node_id: n.node_id.clone(),
                    weight: worker_node_weight(n),
                    max_layers: None,
                    has_ple_table: n.capabilities.has_ple_table,
                })
                .collect();
            let assignment = if let Some(r) = rejoin {
                rusting_strata::net::partition::Assignment {
                    node_id: node_id.clone(),
                    rank: 0,
                    layers: r.start..r.end,
                }
            } else {
                let rem_ple: Vec<u32> = hr
                    .ple_layers()
                    .iter()
                    .copied()
                    .filter(|&l| l >= connected_prefix_end && l < total_layers)
                    .map(|l| l - connected_prefix_end)
                    .collect();
                let require_rank0_ple_remote =
                    rem_ple.iter().any(|&l| l == 0) && hr.require_rank0_ple();
                let remote_layers = total_layers.saturating_sub(connected_prefix_end);
                let chosen = if specs.len() == 1 {
                    Some(rusting_strata::net::partition::Assignment {
                        node_id: node_id.clone(),
                        rank: 0,
                        layers: 0..remote_layers,
                    })
                } else if !rem_ple.is_empty() || require_rank0_ple_remote {
                    rusting_strata::net::partition::bootstrap_contiguous_with_ple(
                        remote_layers,
                        &specs,
                        &rem_ple,
                        require_rank0_ple_remote,
                    )
                    .ok()
                    .and_then(|asg| asg.into_iter().find(|a| a.node_id == node_id))
                } else {
                    rusting_strata::net::partition::bootstrap_contiguous(remote_layers, &specs)
                        .ok()
                        .and_then(|asg| asg.into_iter().find(|a| a.node_id == node_id))
                };
                chosen
                    .map(|mut a| {
                        a.layers = (a.layers.start + connected_prefix_end)
                            ..(a.layers.end + connected_prefix_end);
                        a
                    })
                    .unwrap_or(rusting_strata::net::partition::Assignment {
                        node_id: node_id.clone(),
                        rank: 0,
                        layers: connected_prefix_end..total_layers,
                    })
            };
            if assignment.layers.start != connected_prefix_end {
                return send(
                    &mut w,
                    "409 Conflict",
                    json!({"error":{"message": format!("worker assignment {}..{} is not contiguous with connected remote prefix end {}; connect workers in contiguous order or use static --network-config", assignment.layers.start, assignment.layers.end, connected_prefix_end)}}),
                );
            }
            let ple_layers = hr.ple_layers();
            let require_rank0_ple = hr.require_rank0_ple();
            let assignment_needs_ple = ple_layers
                .iter()
                .any(|&pl| assignment.layers.start <= pl && pl < assignment.layers.end)
                || (require_rank0_ple && assignment.layers.start == 0 && !ple_layers.is_empty());
            if assignment_needs_ple && !node_cfg.capabilities.has_ple_table {
                return send(
                    &mut w,
                    "400 Bad Request",
                    json!({"error":{"message":"worker lacks required PLE table for assigned range"}}),
                );
            }
            if !hr.reserve_assignment(
                &node_id,
                assignment.clone(),
                req_fp.as_deref().unwrap_or(""),
                &addr,
            ) {
                return send(
                    &mut w,
                    "409 Conflict",
                    json!({"error":{"message":"auto-discovery assignment conflicts with another active reservation; retry"}}),
                );
            }
            // Recheck contiguity after reserve to avoid stale-snapshot TOCTOU.
            let fresh = hr.stats();
            let mut fresh_prefix = hr.head_local_end();
            loop {
                let next = fresh.peers.iter().find(|p| {
                    p.connected && p.range.as_ref().is_some_and(|r| r.start == fresh_prefix)
                });
                let Some(p) = next else {
                    break;
                };
                fresh_prefix = p.range.as_ref().unwrap().end;
            }
            if assignment.layers.start != fresh_prefix {
                hr.clear_assignment_reservation(&node_id);
                return send(
                    &mut w,
                    "409 Conflict",
                    json!({"error":{"message":"auto-discovery assignment became stale; re-register worker"}}),
                );
            }
            // Return assignment only; worker must call /api/worker/ready after executor is ready.
            send(
                &mut w,
                "200 OK",
                json!({"ok": true, "model_id": model_id, "total_layers": total_layers, "node_id": node_id, "assignment": {"start": assignment.layers.start, "end": assignment.layers.end, "rank": assignment.rank}}),
            )
        }
        ("POST", "/api/worker/ready") => {
            let v: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let node_id = v["node_id"].as_str().unwrap_or("worker").to_string();
            let addr = v["addr"].as_str().unwrap_or("").to_string();
            if addr.is_empty() {
                return send(
                    &mut w,
                    "400 Bad Request",
                    json!({"error":{"message":"addr required"}}),
                );
            }
            let Some((cluster, _head_node_id)) = s.network.clone() else {
                return send(
                    &mut w,
                    "503 Service Unavailable",
                    json!({"error":{"message":"head not running in networked mode"}}),
                );
            };
            let hr = s.distributed_head.lock().unwrap().clone();
            let Some(hr) = hr else {
                return send(
                    &mut w,
                    "503 Service Unavailable",
                    json!({"error":{"message":"distributed head runtime not ready"}}),
                );
            };
            let model_id = cluster
                .models
                .first()
                .map(|m| m.model_id.clone())
                .unwrap_or_default();
            let total_layers = cluster.models.first().map(|m| m.n_layer).unwrap_or(0);
            let snap = hr.stats();
            let known_in_config = cluster.nodes.iter().any(|n| {
                n.node_id == node_id && n.role == rusting_strata::net::config::NodeRole::Worker
            });
            let other_pending = snap.pending_adds.iter().any(|(nid, _)| nid != &node_id);
            let other_assigned_peer = snap
                .peers
                .iter()
                .any(|p| p.node_id != node_id && (p.connected || p.range.is_some()));
            if !known_in_config && (other_assigned_peer || other_pending) {
                return send(
                    &mut w,
                    "409 Conflict",
                    json!({"error":{"message":"dynamic worker registration refused: unknown worker and other assigned remote workers already present; include worker in --network-config for multi-worker setup"}}),
                );
            }
            let req_fp = v["model_fingerprint"].as_str().map(|s| s.to_string());
            if !hr.model_fingerprints().is_empty() {
                let Some(fp) = req_fp.as_deref() else {
                    return send(
                        &mut w,
                        "400 Bad Request",
                        json!({"error":{"message":"model_fingerprint required"}}),
                    );
                };
                if !hr.model_fingerprints().iter().any(|m| m.fingerprint == fp) {
                    return send(
                        &mut w,
                        "400 Bad Request",
                        json!({"error":{"message":"model_fingerprint mismatch"}}),
                    );
                }
            }
            let mut node_cfg = cluster.node(&node_id).cloned().unwrap_or_else(|| {
                let mut n = cluster
                    .nodes
                    .iter()
                    .find(|n| n.role == rusting_strata::net::config::NodeRole::Worker)
                    .cloned()
                    .unwrap_or_default();
                n.node_id = node_id.clone();
                n.role = rusting_strata::net::config::NodeRole::Worker;
                n
            });
            node_cfg.address = addr.clone();
            node_cfg.node_id = node_id.clone();
            node_cfg.role = rusting_strata::net::config::NodeRole::Worker;
            if let Some(caps) = v.get("caps") {
                if let Some(b) = caps.get("has_ple_table").and_then(|x| x.as_bool()) {
                    node_cfg.capabilities.has_ple_table = b;
                }
                if let Some(b) = caps.get("cpu_executor").and_then(|x| x.as_bool()) {
                    node_cfg.capabilities.cpu_executor = b;
                }
                if let Some(b) = caps.get("gpu_executor").and_then(|x| x.as_bool()) {
                    node_cfg.capabilities.gpu_executor = b;
                }
                if let Some(b) = caps.get("has_gpu").and_then(|x| x.as_bool()) {
                    node_cfg.capabilities.has_gpu = b;
                }
            }
            let mut head_local_end = hr.head_local_end();
            let snap = hr.stats();
            if head_local_end >= total_layers {
                let has_remote = snap.peers.iter().any(|p| p.node_id != node_id && p.range.is_some())
                    || snap.pending_adds.iter().any(|(nid, _)| nid != &node_id)
                    || hr
                        .assignment_reservations_snapshot()
                        .iter()
                        .any(|(nid, _)| nid != &node_id);
                if !has_remote && total_layers > 1 {
                    let split = (total_layers / 2).max(1).min(total_layers - 1);
                    hr.set_head_local_end(split);
                    head_local_end = split;
                } else {
                    return send(
                        &mut w,
                        "409 Conflict",
                        json!({"error":{"message":"head has no remote layer range available for auto-discovered worker; restart with --network-config including worker ranges"}}),
                    );
                }
            }
            let mut occupied: Vec<(String, std::ops::Range<u32>)> = Vec::new();
            for p in &snap.peers {
                if p.node_id == node_id {
                    continue;
                }
                if let Some(r) = p.range.as_ref() {
                    occupied.push((p.node_id.clone(), r.start..r.end));
                }
            }
            for (nid, r) in &snap.pending_adds {
                if nid == &node_id {
                    continue;
                }
                if !occupied.iter().any(|(n, _)| n == nid) {
                    occupied.push((nid.clone(), r.start..r.end));
                }
            }
            for (nid, a) in hr.assignment_reservations_snapshot() {
                if nid == node_id {
                    continue;
                }
                if !occupied.iter().any(|(n, _)| n == &nid) {
                    occupied.push((nid, a.layers.start..a.layers.end));
                }
            }
            let mut connected_prefix_end = head_local_end;
            loop {
                let next = snap.peers.iter().find(|p| {
                    p.connected
                        && p.range
                            .as_ref()
                            .is_some_and(|r| r.start == connected_prefix_end)
                });
                let Some(p) = next else {
                    break;
                };
                connected_prefix_end = p.range.as_ref().unwrap().end;
            }
            let connected_noncontig = {
                let mut end = head_local_end;
                let mut ok = true;
                let mut seen = std::collections::BTreeSet::new();
                loop {
                    let next = snap
                        .peers
                        .iter()
                        .find(|p| p.connected && p.range.as_ref().is_some_and(|r| r.start == end));
                    let Some(p) = next else {
                        break;
                    };
                    if !seen.insert(p.node_id.clone()) {
                        ok = false;
                        break;
                    }
                    end = p.range.as_ref().unwrap().end;
                }
                // any connected peer range outside contiguous connected prefix is bad
                ok && !snap.peers.iter().any(|p| {
                    p.connected
                        && p.range
                            .as_ref()
                            .is_some_and(|r| !(r.start >= head_local_end && r.end <= end))
                })
            };
            if !connected_noncontig {
                return send(
                    &mut w,
                    "409 Conflict",
                    json!({"error":{"message":"connected remote peers are not a contiguous prefix; cannot auto-assign safely"}}),
                );
            }
            let slot_blocked = occupied
                .iter()
                .any(|(nid, r)| nid != &node_id && r.start == connected_prefix_end);
            if slot_blocked
                && !snap.peers.iter().any(|p| {
                    p.node_id == node_id
                        && !p.connected
                        && p.range
                            .as_ref()
                            .is_some_and(|r| r.start == connected_prefix_end)
                })
            {
                return send(
                    &mut w,
                    "409 Conflict",
                    json!({"error":{"message": format!("next contiguous remote slot at {connected_prefix_end} is occupied by pending/reserved/disconnected assignment; retry later")}}),
                );
            }
            let rejoin = snap
                .peers
                .iter()
                .find(|p| {
                    p.node_id == node_id
                        && !p.connected
                        && !snap.pending_adds.iter().any(|(nid, _)| nid == &node_id)
                        && p.range.as_ref().is_some_and(|r| {
                            r.start == connected_prefix_end
                                && r.end > r.start
                                && r.end <= total_layers
                        })
                })
                .and_then(|p| p.range.clone());
            let mut nodes = cluster.nodes.clone();
            if !nodes.iter().any(|n| n.node_id == node_id) {
                nodes.push(node_cfg.clone());
            } else if let Some(n) = nodes.iter_mut().find(|n| n.node_id == node_id) {
                *n = node_cfg.clone();
            }
            let occupied_ids: std::collections::BTreeSet<String> =
                occupied.iter().map(|(n, _)| n.clone()).collect();
            let specs: Vec<rusting_strata::net::partition::NodePartitionSpec> = nodes
                .iter()
                .filter(|n| {
                    n.role == rusting_strata::net::config::NodeRole::Worker
                        && !occupied_ids.contains(&n.node_id)
                })
                .map(|n| rusting_strata::net::partition::NodePartitionSpec {
                    node_id: n.node_id.clone(),
                    weight: worker_node_weight(n),
                    max_layers: None,
                    has_ple_table: n.capabilities.has_ple_table,
                })
                .collect();
            let assignment = if let Some(r) = rejoin {
                rusting_strata::net::partition::Assignment {
                    node_id: node_id.clone(),
                    rank: 0,
                    layers: r.start..r.end,
                }
            } else {
                let rem_ple: Vec<u32> = hr
                    .ple_layers()
                    .iter()
                    .copied()
                    .filter(|&l| l >= connected_prefix_end && l < total_layers)
                    .map(|l| l - connected_prefix_end)
                    .collect();
                let require_rank0_ple_remote =
                    rem_ple.iter().any(|&l| l == 0) && hr.require_rank0_ple();
                let remote_layers = total_layers.saturating_sub(connected_prefix_end);
                let chosen = if specs.len() == 1 {
                    Some(rusting_strata::net::partition::Assignment {
                        node_id: node_id.clone(),
                        rank: 0,
                        layers: 0..remote_layers,
                    })
                } else if !rem_ple.is_empty() || require_rank0_ple_remote {
                    rusting_strata::net::partition::bootstrap_contiguous_with_ple(
                        remote_layers,
                        &specs,
                        &rem_ple,
                        require_rank0_ple_remote,
                    )
                    .ok()
                    .and_then(|asg| asg.into_iter().find(|a| a.node_id == node_id))
                } else {
                    rusting_strata::net::partition::bootstrap_contiguous(remote_layers, &specs)
                        .ok()
                        .and_then(|asg| asg.into_iter().find(|a| a.node_id == node_id))
                };
                chosen
                    .map(|mut a| {
                        a.layers = (a.layers.start + connected_prefix_end)
                            ..(a.layers.end + connected_prefix_end);
                        a
                    })
                    .unwrap_or(rusting_strata::net::partition::Assignment {
                        node_id: node_id.clone(),
                        rank: 0,
                        layers: connected_prefix_end..total_layers,
                    })
            };
            let Some(reserved) =
                hr.peek_assignment_reservation(&node_id, req_fp.as_deref().unwrap_or(""), &addr)
            else {
                return send(
                    &mut w,
                    "409 Conflict",
                    json!({"error":{"message":"reservation missing or expired; re-register"}}),
                );
            };
            let assignment = reserved.clone();
            let ple_layers = hr.ple_layers();
            let require_rank0_ple = hr.require_rank0_ple();
            let assignment_needs_ple = ple_layers
                .iter()
                .any(|&pl| assignment.layers.start <= pl && pl < assignment.layers.end)
                || (require_rank0_ple && assignment.layers.start == 0 && !ple_layers.is_empty());
            if assignment_needs_ple && !node_cfg.capabilities.has_ple_table {
                hr.clear_assignment_reservation(&node_id);
                return send(
                    &mut w,
                    "400 Bad Request",
                    json!({"error":{"message":"worker lacks required PLE table for assigned range"}}),
                );
            }
            if let (Some(ls), Some(le)) = (v["loaded_start"].as_u64(), v["loaded_end"].as_u64()) {
                let ls = ls as u32;
                let le = le as u32;
                if ls != assignment.layers.start || le != assignment.layers.end {
                    hr.clear_assignment_reservation(&node_id);
                    return send(
                        &mut w,
                        "409 Conflict",
                        json!({"error":{"message": format!("worker loaded range {}..{} does not match assigned range {}..{}; re-register", ls, le, assignment.layers.start, assignment.layers.end)}}),
                    );
                }
            }
            if assignment.layers.start != connected_prefix_end {
                hr.clear_assignment_reservation(&node_id);
                return send(
                    &mut w,
                    "409 Conflict",
                    json!({"error":{"message":"reserved assignment is stale; re-register worker"}}),
                );
            }
            if hr
                .stats()
                .pending_adds
                .iter()
                .any(|(nid, _)| nid == &node_id)
            {
                return send(
                    &mut w,
                    "409 Conflict",
                    json!({"error":{"message":"worker add already in progress; retry"}}),
                );
            }
            if let Err(e) = hr.add_peer(node_cfg, assignment.clone()) {
                let msg = format!("{e:#}");
                say!("worker ready: add_peer {}: {msg}", node_id);
                if !msg.contains("already has a pending add") {
                    hr.clear_assignment_reservation(&node_id);
                }
                return send(
                    &mut w,
                    "503 Service Unavailable",
                    json!({"error":{"message": format!("worker ready/add_peer failed: {msg}")}}),
                );
            }
            let _ =
                hr.consume_assignment_reservation(&node_id, req_fp.as_deref().unwrap_or(""), &addr);
            send(
                &mut w,
                "200 OK",
                json!({"ok": true, "model_id": model_id, "total_layers": total_layers, "node_id": node_id, "assignment": {"start": assignment.layers.start, "end": assignment.layers.end, "rank": assignment.rank}}),
            )
        }
        // Answered once the model has loaded (or failed to).
        ("POST", "/api/load") => {
            let v = serde_json::from_slice::<serde_json::Value>(&body).unwrap_or_default();
            let id = v["model"].as_str().unwrap_or_default();
            if let Err(err) = e.with(&v["options"]) {
                return send(
                    &mut w,
                    "400 Bad Request",
                    json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}),
                );
            }
            // `path` names a file outside the models folder; it joins the list.
            let path = v["path"].as_str().map(PathBuf::from);
            if let Some(p) = &path
                && let Err(err) = s.add(p)
            {
                return send(
                    &mut w,
                    "400 Bad Request",
                    json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}),
                );
            }
            match s
                .models()
                .into_iter()
                .find(|m| path.as_ref().map_or(m.0 == id, |p| &m.1 == p))
            {
                Some((_, p, _)) => {
                    // `calibrate: true` measures the model first; it travels with the options to the load loop.
                    let mut o = v["options"].clone();
                    if v["calibrate"] == true {
                        if !o.is_object() {
                            o = json!({});
                        }
                        o["calibrate"] = true.into();
                    }
                    *s.opts.lock().unwrap() = o;
                    *next = Some((p, w));
                    Ok(())
                }
                None => send(
                    &mut w,
                    "404 Not Found",
                    json!({"error": {"message": format!("no model {id:?} in {}", s.dir.display()), "type": "not_found"}}),
                ),
            }
        }
        ("POST", "/api/hf/files") => {
            let repo = serde_json::from_slice::<serde_json::Value>(&body)
                .ok()
                .and_then(|v| v["repo"].as_str().map(String::from))
                .unwrap_or_default();
            match hf::list(&repo) {
                Ok(f) => send(
                    &mut w,
                    "200 OK",
                    json!({"files": f.into_iter().map(|(f, n)| json!({"file": f, "bytes": n})).collect::<Vec<_>>()}),
                ),
                Err(err) => send(
                    &mut w,
                    "502 Bad Gateway",
                    json!({"error": {"message": format!("{err:#}"), "type": "server_error"}}),
                ),
            }
        }
        // llama-server's slot files (`--slot-save-path`).
        ("POST", r) if r.starts_with("/slots/") => {
            let bad = |w: &mut TcpStream, m: String| {
                send(
                    w,
                    "400 Bad Request",
                    json!({"error": {"message": m, "type": "invalid_request_error"}}),
                )
            };
            let Some(dir) = &s.slot_dir else {
                return send(
                    &mut w,
                    "501 Not Implemented",
                    json!({"error": {"message": "slot save and restore need --slot-save-path", "type": "not_supported_error"}}),
                );
            };
            let Some(l) = l else {
                return send(
                    &mut w,
                    "503 Service Unavailable",
                    json!({"error": {"message": "no model loaded", "type": "server_error"}}),
                );
            };
            let Ok(id) = r["/slots/".len()..].parse::<usize>() else {
                return bad(&mut w, format!("bad slot id in {r}"));
            };
            let action = path
                .split_once('?')
                .and_then(|(_, q)| q.split('&').find_map(|kv| kv.strip_prefix("action=")))
                .unwrap_or_default()
                .to_string();
            let file = match action.as_str() {
                "erase" => None,
                "save" | "restore" => {
                    let v = serde_json::from_slice::<serde_json::Value>(&body).unwrap_or_default();
                    let f = v["filename"].as_str().unwrap_or_default();
                    if !serve::plain_file_name(f) {
                        return bad(
                            &mut w,
                            format!("bad filename {f:?}: a plain file name, no folders"),
                        );
                    }
                    Some((f.to_string(), dir.join(f)))
                }
                a => {
                    return bad(
                        &mut w,
                        format!("action must be save, restore or erase, not {a:?}"),
                    );
                }
            };
            let res = match &mut l.r {
                Runner::Gpu(g) => slot_action(g, id, &action, file, who.id),
                Runner::Slot(c) => {
                    let (back, rx) = std::sync::mpsc::channel();
                    c.tx.send(Job::Slot {
                        slot: id,
                        action,
                        file,
                        owner: who.id,
                        back,
                    })
                    .map_err(|_| anyhow::anyhow!("model gone"))
                    .and_then(|_| rx.recv().map_err(|_| anyhow::anyhow!("model gone"))?)
                }
                _ => {
                    return send(
                        &mut w,
                        "501 Not Implemented",
                        json!({"error": {"message": "slot save and restore are not available for this model", "type": "not_supported_error"}}),
                    );
                }
            };
            match res {
                Ok(v) => send(&mut w, "200 OK", v),
                Err(err) => bad(&mut w, format!("{err:#}")),
            }
        }
        ("GET", "/api/download") => send(&mut w, "200 OK", json!(*s.dl.lock().unwrap())),
        ("POST", "/api/download/cancel") => {
            s.dl.lock().unwrap().cancel = true;
            send(&mut w, "200 OK", json!(*s.dl.lock().unwrap()))
        }
        // Runs on its own thread so chats go on meanwhile; the page polls GET /api/download.
        ("POST", "/api/download") => {
            let v: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let (repo, file) = (
                v["repo"].as_str().unwrap_or_default().to_string(),
                v["file"].as_str().unwrap_or_default().to_string(),
            );
            let mut g = s.dl.lock().unwrap();
            if g.running {
                drop(g);
                return send(
                    &mut w,
                    "409 Conflict",
                    json!({"error": {"message": "a download is already running", "type": "conflict"}}),
                );
            }
            *g = hf::Progress {
                repo: repo.clone(),
                file: file.clone(),
                running: true,
                ..Default::default()
            };
            drop(g);
            let (dl, dir) = (s.dl.clone(), s.dir.clone());
            std::thread::spawn(move || {
                let r = hf::download(&repo, &file, &dir, &dl);
                if let Err(e) = &r {
                    say!("download {repo} {file}: {e:#}");
                } else {
                    say!("downloaded {repo} {file}");
                }
                let mut g = dl.lock().unwrap();
                (g.running, g.error) = (false, r.err().map(|e| format!("{e:#}")));
            });
            send(&mut w, "202 Accepted", json!(*s.dl.lock().unwrap()))
        }
        // llama.cpp's tokenizer endpoints.
        ("POST", p @ ("/tokenize" | "/detokenize")) => {
            let Some(l) = l else {
                return send(
                    &mut w,
                    "503 Service Unavailable",
                    json!({"error": {"message": "no model loaded", "type": "server_error"}}),
                );
            };
            match if p == "/tokenize" {
                serve::tokenize(l.tok, &body)
            } else {
                serve::detokenize(l.tok, &body)
            } {
                Ok(v) => send(&mut w, "200 OK", v),
                Err(err) => send(
                    &mut w,
                    "400 Bad Request",
                    json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}),
                ),
            }
        }
        // The prompt's tokens as the model would see them, template and tools included.
        ("POST", "/v1/messages/count_tokens") => {
            let Some(l) = l else {
                return send(
                    &mut w,
                    "503 Service Unavailable",
                    json!({"error": {"message": "no model loaded", "type": "server_error"}}),
                );
            };
            if anthropic_refused(&mut w, &l.r) {
                return Ok(());
            }
            match serve::messages_body(&body).and_then(|b| serve::chat_request(&b)) {
                Ok(req) => {
                    let prompt = l.tpl.render(
                        &req.messages,
                        &req.tools,
                        req.think.unwrap_or(e.think_default),
                        req.preserve_thinking.unwrap_or(e.preserve_thinking),
                        true,
                    );
                    let images: Vec<String> = req
                        .messages
                        .iter()
                        .flat_map(|m| m.images.iter().cloned())
                        .collect();
                    let n = if images.is_empty() {
                        l.tok.encode(&prompt)?.len()
                    } else {
                        let mmproj = e.mmproj_for(&l.path);
                        let mmproj = mmproj.as_deref().context("image input needs --mmproj")?;
                        let input = load_images(mmproj, &images)?;
                        build_image_prompt(l.tok, &input, &images, &prompt)?
                            .ids
                            .len()
                    };
                    send(&mut w, "200 OK", json!({"input_tokens": n}))
                }
                Err(err) => send(
                    &mut w,
                    "400 Bad Request",
                    json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}),
                ),
            }
        }
        // The Anthropic Messages API (Claude Code) is translated to a chat request, and the reply back.
        ("POST", p @ ("/v1/chat/completions" | "/v1/messages")) => {
            let anth = p == "/v1/messages";
            let Some(l) = l else {
                return send(
                    &mut w,
                    "503 Service Unavailable",
                    json!({"error": {"message": "no model loaded", "type": "server_error"}}),
                );
            };
            if anth && anthropic_refused(&mut w, &l.r) {
                return Ok(());
            }
            let _live = term::Live::start();
            let (r, tok, tpl, name) = (&mut l.r, &l.tok, l.tpl, l.name.as_str());
            match r {
                Runner::Gpu(g) => g.owner = who.id,
                Runner::Slot(c) => (c.owner, c.conn) = (who.id, w.try_clone().ok()),
                Runner::Distributed(d) => {
                    d.cancelled
                        .store(false, std::sync::atomic::Ordering::Relaxed);
                    if let Ok(c2) = w.try_clone() {
                        let flag = d.cancelled.clone();
                        let done = dist_watch_done.clone();
                        std::thread::spawn(move || {
                            loop {
                                std::thread::sleep(Duration::from_millis(200));
                                if done.load(std::sync::atomic::Ordering::Relaxed)
                                    || flag.load(std::sync::atomic::Ordering::Relaxed)
                                {
                                    break;
                                }
                                if serve::gone(&c2) {
                                    flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                    break;
                                }
                            }
                        });
                    }
                }
                _ => {}
            }
            let mut req = match if anth {
                serve::messages_body(&body)
            } else {
                Ok(body.clone())
            }
            .and_then(|b| serve::chat_request(&b))
            {
                Ok(q) => q,
                Err(err) => {
                    return send(
                        &mut w,
                        "400 Bad Request",
                        json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}),
                    );
                }
            };
            let key_name = if who.name.is_empty() {
                "open"
            } else {
                who.name.as_str()
            };
            // The `done:` line of a chat request, and its line in the usage log.
            let log = |last: &serve::Last, experts: &str| {
                let decode_s = last.decode_ms / 1e3;
                let prefill_s = last.prefill_ms / 1e3;
                // Cached prompt tokens were not prefilled again, so they do not count toward the prefill speed.
                let new_prompt = last.prompt_tokens.saturating_sub(last.cached_tokens);
                let decode_tps = if decode_s > 0.0 {
                    last.completion_tokens as f64 / decode_s
                } else {
                    0.0
                };
                let prefill_tps = if prefill_s > 0.0 {
                    new_prompt as f64 / prefill_s
                } else {
                    0.0
                };
                say!(
                    "done: key={key_name} model={} prompt={} tok ({} cached) -> {} tok in {decode_s:.2} s, \
                    decode {decode_tps:.1} tok/s, prefill {prefill_tps:.1} tok/s{experts}, finish={}",
                    last.model,
                    last.prompt_tokens,
                    last.cached_tokens,
                    last.completion_tokens,
                    last.finish
                );
                if let Some(f) = &s.usage {
                    let mut v = json!(last);
                    v["key"] = who.name.clone().into();
                    // A failed write must not fail the reply; it is reported.
                    if let Err(err) = writeln!(f.lock().unwrap(), "{v}") {
                        say!("usage log: {err}");
                    }
                }
                if let Err(err) = serve::Usage::add(&usage_file(), key_name, last) {
                    say!("stats: {err:#}");
                }
            };
            // A model outside the main engine answers the request itself (greedy; it fails before it writes).
            if let Runner::Own(chat) = r {
                req.head_sent = head_sent;
                if s.max_tokens < usize::MAX {
                    req.max_tokens = Some(req.max_tokens.unwrap_or(s.max_tokens).min(s.max_tokens));
                }
                say!(
                    "request: {method} {p} key={key_name} model={name} messages={} stream={} tools={}",
                    req.messages.len(),
                    req.stream,
                    req.tools.len()
                );
                s.stats.lock().unwrap().busy += 1;
                let t = Instant::now();
                let res = chat(&mut w, &req);
                let total_ms = t.elapsed().as_secs_f64() * 1e3;
                let mut st = s.stats.lock().unwrap();
                st.busy -= 1;
                gpu_stats(r, &mut st);
                return match res {
                    Ok(d) => {
                        let last = serve::Last {
                            at: created,
                            model: name.into(),
                            system_tokens: 0,
                            cached_tokens: d.cached,
                            prompt_tokens: d.prompt,
                            completion_tokens: d.completion,
                            prefill_ms: d.prefill_s * 1e3,
                            decode_ms: (total_ms - d.prefill_s * 1e3).max(0.0),
                            finish: d.finish.into(),
                        };
                        log(&last, "");
                        st.record(last);
                        Ok(())
                    }
                    Err(err) => {
                        say!("request: {err:#}");
                        send(
                            &mut w,
                            "400 Bad Request",
                            json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}),
                        )
                    }
                };
            }
            if head_sent {
                return send(
                    &mut w,
                    "",
                    json!({"error": {"message": "the model changed while this request waited; send it again", "type": "server_error"}}),
                );
            }
            // Room is checked on the full prompt before any state changes.
            let preserve = req.preserve_thinking.unwrap_or(e.preserve_thinking);
            // An assistant message at the end is continued, not answered: the prompt stops inside it.
            let open = tpl.render_open(
                &req.messages,
                &req.tools,
                req.think.unwrap_or(e.think_default),
                preserve,
            );
            let n_hist = req.messages.len() - open.is_some() as usize;
            let prompt = open.unwrap_or_else(|| {
                tpl.render(
                    &req.messages,
                    &req.tools,
                    req.think.unwrap_or(e.think_default),
                    preserve,
                    true,
                )
            });
            // The system and tools block, which compacted or rewritten conversations keep.
            let n_sys = req
                .messages
                .iter()
                .take_while(|m| m.role == "system")
                .count();
            let system = tpl.render(
                &req.messages[..n_sys],
                &req.tools,
                req.think.unwrap_or(e.think_default),
                preserve,
                false,
            );
            let images: Vec<String> = req
                .messages
                .iter()
                .flat_map(|m| m.images.iter().cloned())
                .collect();
            let image_input = if images.is_empty() {
                None
            } else {
                let mmproj = e.mmproj_for(&l.path);
                let mmproj = mmproj.as_deref().context("image input needs --mmproj")?;
                Some(load_images(mmproj, &images)?)
            };
            let vision_prompt = match &image_input {
                Some(input) => Some(build_image_prompt(tok, input, &images, &prompt)?),
                None => None,
            };
            let ids = match &vision_prompt {
                Some(p) => p.ids.clone(),
                None => tok.encode(&prompt)?,
            };
            // One line per chat request, and one when it finishes (see `log` above).
            say!(
                "request: {method} {p} key={key_name} model={name} prompt={} tok stream={} tools={}",
                ids.len(),
                req.stream,
                req.tools.len()
            );
            // The request's own expert hit rate, from the cache counters before and after it.
            let hits = |r: &Runner| r.expert_summary().map(|s| (s.hits, s.misses));
            let h0 = hits(r);
            let mut smp = e.sampler();
            smp.temp = req.temperature.unwrap_or(smp.temp);
            smp.top_k = req.top_k.unwrap_or(smp.top_k);
            smp.top_p = req.top_p.unwrap_or(smp.top_p);
            smp.min_p = req.min_p.unwrap_or(smp.min_p);
            smp.presence = req.presence_penalty.unwrap_or(smp.presence);
            smp.frequency = req.frequency_penalty.unwrap_or(smp.frequency);
            smp.repeat = req.repeat_penalty.unwrap_or(smp.repeat);
            smp.last_n = req.penalty_last_n.unwrap_or(smp.last_n);
            smp.dry_mult = req.dry_multiplier.unwrap_or(smp.dry_mult);
            smp.dry_base = req.dry_base.unwrap_or(smp.dry_base);
            smp.dry_allowed = req.dry_allowed_length.unwrap_or(smp.dry_allowed);
            if smp.dry_mult > 0.0 {
                smp.dry_breakers = dry_breakers(tok, name);
            }
            smp.tool_tags = tok
                .token_id("<tool_call>")
                .zip(tok.token_id("</tool_call>"))
                .map(|(a, b)| (a as usize, b as usize));
            say!(
                "sampling: temp={} top_k={} top_p={} min_p={} presence={} frequency={} repeat={}/{} dry={}/{}/{}",
                smp.temp,
                smp.top_k,
                smp.top_p,
                smp.min_p,
                smp.presence,
                smp.frequency,
                smp.repeat,
                smp.last_n,
                smp.dry_mult,
                smp.dry_base,
                smp.dry_allowed
            );
            if req.seed.is_some() {
                smp.rng = seed(req.seed);
            }
            smp.limit = match rusting_strata::grammar::Constraint::new(&req, tok) {
                Ok(c) => c,
                Err(err) => {
                    return send(
                        &mut w,
                        "400 Bad Request",
                        json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}),
                    );
                }
            };
            let n = room(
                e,
                ids.len(),
                req.max_tokens.unwrap_or(usize::MAX).min(s.max_tokens),
            );
            if n == 0 {
                return send(
                    &mut w,
                    "400 Bad Request",
                    json!({"error": {"message": serve::too_long(ids.len(), e.ctx), "type": "invalid_request_error"}}),
                );
            }
            let id = format!("chatcmpl-{i}");
            let chunk = |delta: serde_json::Value, finish: Option<&str>| {
                json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": name,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
            };
            // With tools, a stream holds back the text from a `<tool_call>` tag on until the reply is parsed.
            let tools = req.tool_calls && !req.tools.is_empty();
            let mut cached = 0;
            let mut k = 0; // tokens decoded
            let mut opened = false; // Messages API stream: the text block has started
            let mut hold = Hold::new(tools, req.stop);
            let mut streamed = Vec::new(); // the tool-call arguments a stream has sent
            // A prompt that ends in an open think block makes the reply start with reasoning, up to `</think>`.
            let think_open = prompt.trim_end().ends_with("<think>");
            let mut think = Think::new(think_open);
            let n_system = tok.encode(&system)?.len();
            let (mut t0, mut t1) = (Instant::now(), Instant::now());
            // Under `--parallel` a request is busy (and its prefill timed) from when the model takes it, not while it
            // waits for a slot.
            let mut busy = false;
            let start = |busy: &mut bool| {
                let mut st = s.stats.lock().unwrap();
                if st.busy == 0 {
                    st.live_tokens = 0;
                }
                st.busy += 1;
                *busy = true;
            };
            if !matches!(r, Runner::Slot(_)) {
                start(&mut busy);
            }
            // Whether the prompt reached the model: a client that left while it waited in the queue is not logged.
            let mut prefilled = false;
            let res = (|| -> anyhow::Result<(Vec<u32>, bool)> {
                let logits;
                if serve::gone(&w) {
                    anyhow::bail!("client closed the connection");
                }
                // The head goes out before the prompt runs, and comments follow it while the prompt runs (`serve::alive`).
                if req.stream {
                    write!(
                        w,
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
                    )?;
                }
                let (chat_ids, chat_logits, chat_cached) = serve::alive(&w, req.stream, || {
                    anyhow::Ok(match &vision_prompt {
                        Some(p) => (
                            p.ids.clone(),
                            r.chat_image(p, &image_input.as_ref().unwrap().embeddings)?,
                            0,
                        ),
                        None => r.chat(
                            tok,
                            &prompt,
                            &tpl.render(
                                &req.messages[..n_hist],
                                &req.tools,
                                req.think.unwrap_or(e.think_default),
                                preserve,
                                false,
                            ),
                            &system,
                        )?,
                    })
                })?;
                (_, logits, cached) = (chat_ids, chat_logits, chat_cached);
                if let Runner::Slot(c) = &*r
                    && let Some(t) = c.started
                {
                    t0 = t;
                    start(&mut busy);
                }
                prefilled = true;
                t1 = Instant::now();
                if serve::gone(&w) {
                    anyhow::bail!("client closed the connection");
                }
                if req.stream {
                    if anth {
                        sse(
                            &mut w,
                            json!({"type": "message_start", "message": {"id": format!("msg_{i}"), "type": "message", "role": "assistant", "model": name,
                            "content": [], "stop_reason": null, "stop_sequence": null,
                            "usage": {"input_tokens": ids.len() - cached, "cache_read_input_tokens": cached, "output_tokens": 0}}}),
                        )?;
                    } else {
                        write!(
                            w,
                            "data: {}\n\n",
                            chunk(json!({"role": "assistant", "content": ""}), None)
                        )?;
                    }
                }
                let mut last_stream_activity = Instant::now();
                let think_cap =
                    Some((think_open, req.thinking_budget.unwrap_or(e.thinking_budget)));
                decode(
                    r,
                    tok,
                    e.mtp() > 0,
                    &mut smp,
                    logits,
                    n,
                    think_cap,
                    &mut |t| {
                        s.stats.lock().unwrap().live_tokens += 1;
                        // A client that left stops the reply (a stream notices on the next write; held text writes nothing).
                        k += 1;
                        if k % 16 == 0 && serve::gone(&w) {
                            anyhow::bail!("client closed the connection");
                        }
                        let t = hold.push(t);
                        if req.stream {
                            if !t.is_empty() {
                                if !anth {
                                    send_split(&mut w, &chunk, think.feed(&t))?;
                                } else {
                                    text_delta(&mut w, &mut opened, &t)?;
                                }
                                last_stream_activity = Instant::now();
                            } else if last_stream_activity.elapsed() >= Duration::from_secs(15) {
                                w.write_all(b": keep-alive\n\n")?;
                                last_stream_activity = Instant::now();
                            }
                            if tools && !anth {
                                for d in call_deltas(
                                    &tpl.partial_calls(&hold.text, &req.tools),
                                    &mut streamed,
                                    i,
                                ) {
                                    write!(
                                        w,
                                        "data: {}\n\n",
                                        chunk(json!({"tool_calls": [d]}), None)
                                    )?;
                                    last_stream_activity = Instant::now();
                                }
                            }
                        }
                        Ok(hold.stopped)
                    },
                )
            })();
            {
                let mut st = s.stats.lock().unwrap();
                if busy {
                    st.busy -= 1;
                }
                gpu_stats(r, &mut st);
            }
            let experts = match (h0, hits(r)) {
                (Some((h0, m0)), Some((h1, m1))) if h1 + m1 > h0 + m0 => format!(
                    ", expert hit rate {:.1}%",
                    100.0 * (h1 - h0) as f64 / (h1 + m1 - h0 - m0) as f64
                ),
                _ => String::new(),
            };
            let decoded = t1.elapsed();
            let ms = |d: Duration| d.as_secs_f64() * 1e3;
            let mut last = serve::Last {
                at: created,
                model: name.into(),
                system_tokens: n_system,
                cached_tokens: cached,
                prompt_tokens: ids.len(),
                completion_tokens: k,
                prefill_ms: ms(t1 - t0),
                decode_ms: ms(decoded),
                finish: String::new(),
            };
            // The next request starts from the saved history state or from scratch. A stream that already started is just cut off.
            let (out, stop) = match res {
                Ok(x) => x,
                Err(err) => {
                    let _ = r.reset();
                    // Logged with the tokens decoded so far, which a client that left may have received.
                    let gone = serve::gone(&w);
                    last.finish = if gone { "cut" } else { "error" }.into();
                    // A request that failed before its prefill ended measured no prefill speed (t1 is still t0).
                    if !prefilled {
                        last.prefill_ms = 0.0;
                    }
                    if prefilled || !gone {
                        log(&last, &experts);
                    }
                    if !req.stream && !gone {
                        let sent = send(
                            &mut w,
                            "500 Internal Server Error",
                            json!({"error": {"message": format!("{err:#}"), "type": "server_error"}}),
                        );
                        serve::exit_if_gpu_dead(&err);
                        return sent;
                    }
                    return Err(err);
                }
            };
            // A malformed call goes out as plain text.
            let calls = if tools {
                tpl.parse_calls(&hold.text, &req.tools)
            } else {
                None
            };
            last.completion_tokens = out.len();
            last.finish = if calls.is_some() {
                "tool_calls"
            } else if stop {
                "stop"
            } else {
                "length"
            }
            .into();
            let timings = llama_timings(&last);
            log(&last, &experts);
            s.stats.lock().unwrap().record(last);
            let calls_json = |(content, calls): &(String, Vec<(String, String)>), stream: bool| {
                let c: Vec<_> = calls.iter().enumerate().map(|(k, (f, a))| {
                    let mut c = json!({"id": format!("call_{i}_{k}"), "type": "function", "function": {"name": f, "arguments": a}});
                    if stream { c["index"] = k.into(); }
                    c
                }).collect();
                if stream {
                    json!({"tool_calls": c})
                } else {
                    json!({"role": "assistant", "content": if content.is_empty() { None } else { Some(content) }, "tool_calls": c})
                }
            };
            if anth {
                let reason = if calls.is_some() {
                    "tool_use"
                } else if stop {
                    "end_turn"
                } else {
                    "max_tokens"
                };
                let usage = json!({"input_tokens": ids.len() - cached, "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0, "output_tokens": out.len()});
                let uses: Vec<_> = calls.iter().flat_map(|c| &c.1).enumerate().map(|(k, (f, a))| json!({"type": "tool_use", "id": format!("toolu_{i}_{k}"),
                    "name": f, "input": serde_json::from_str::<serde_json::Value>(a).unwrap_or(json!({}))})).collect();
                if !req.stream {
                    let text = calls.as_ref().map_or(&hold.text, |c| &c.0);
                    let content: Vec<_> = (!text.is_empty())
                        .then(|| json!({"type": "text", "text": text}))
                        .into_iter()
                        .chain(uses)
                        .collect();
                    return send(
                        &mut w,
                        "200 OK",
                        json!({"id": format!("msg_{i}"), "type": "message", "role": "assistant", "model": name, "content": content,
                        "stop_reason": reason, "stop_sequence": null, "usage": usage, "timings": timings}),
                    );
                }
                if calls.is_none() && !hold.rest().is_empty() {
                    text_delta(&mut w, &mut opened, hold.rest())?;
                }
                if opened {
                    sse(&mut w, json!({"type": "content_block_stop", "index": 0}))?;
                }
                for (k, u) in uses.iter().enumerate() {
                    let (index, input) = (k + opened as usize, u["input"].to_string());
                    let mut start = u.clone();
                    start["input"] = json!({});
                    sse(
                        &mut w,
                        json!({"type": "content_block_start", "index": index, "content_block": start}),
                    )?;
                    sse(
                        &mut w,
                        json!({"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": input}}),
                    )?;
                    sse(
                        &mut w,
                        json!({"type": "content_block_stop", "index": index}),
                    )?;
                }
                sse(
                    &mut w,
                    json!({"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": null}, "usage": {"output_tokens": out.len()}, "timings": timings}),
                )?;
                return sse(&mut w, json!({"type": "message_stop"}));
            }
            let finish = if calls.is_some() {
                "tool_calls"
            } else if stop {
                "stop"
            } else {
                "length"
            };
            let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(),
                "prompt_tokens_details": {"cached_tokens": cached}});
            if req.stream {
                match &calls {
                    Some(c) => {
                        for d in call_deltas(&c.1, &mut streamed, i) {
                            write!(w, "data: {}\n\n", chunk(json!({"tool_calls": [d]}), None))?;
                        }
                    }
                    // ponytail: a call that streamed and then fails to parse also goes out as text; the client saw part of a call.
                    None => {
                        let (r, a) = think.feed(hold.rest());
                        send_split(&mut w, &chunk, (r, a))?;
                        send_split(&mut w, &chunk, think.finish())?;
                    }
                }
                let mut last = chunk(json!({}), Some(finish));
                last["usage"] = usage;
                last["timings"] = timings;
                Ok(write!(w, "data: {last}\n\ndata: [DONE]\n\n")?)
            } else {
                let message = match &calls {
                    Some(c) => calls_json(c, false),
                    None => {
                        let mut th = Think::new(think_open);
                        let (mut r, mut a) = th.feed(&hold.text);
                        let (r2, a2) = th.finish();
                        r += &r2;
                        a += &a2;
                        if r.is_empty() {
                            json!({"role": "assistant", "content": a})
                        } else {
                            json!({"role": "assistant", "content": a, "reasoning_content": r})
                        }
                    }
                };
                send(
                    &mut w,
                    "200 OK",
                    json!({"id": id, "object": "chat.completion", "created": created, "model": name,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage, "timings": timings}),
                )
            }
        }
        _ => send(
            &mut w,
            "404 Not Found",
            json!({"error": {"message": format!("no route {method} {path}"), "type": "not_found"}}),
        ),
    }
}

#[cfg(test)]
mod interface_tests {
    #[test]
    pub(crate) fn answers_become_the_arguments_of_the_command() {
        let models = vec![
            ("a.gguf".to_string(), "/m/a.gguf".into(), 1),
            ("b.gguf".to_string(), "/m/b.gguf".into(), 2),
        ];
        // Model 9 does not exist, row 3 asks for a path and /no/such is not one, and mode 7 does not exist: each is
        // asked again. Then model 2, API server, GPU, 8192, default address.
        let args = super::interface_args(
            &mut &b"9\n3\n/no/such\n2\n7\n3\n\nmany\n8192\n\n"[..],
            models.clone(),
        )
        .unwrap();
        assert_eq!(
            args,
            [
                "serve",
                "--model",
                "/m/b.gguf",
                "--gpu",
                "--ctx",
                "8192",
                "--addr",
                "127.0.0.1:8080"
            ]
        );
        // Every default, on the CPU: chat with the first model.
        let args = super::interface_args(&mut &b"\n\nn\n\n"[..], models.clone()).unwrap();
        assert_eq!(args, ["chat", "--model", "/m/a.gguf"]);
        assert!(
            super::interface_args(&mut &b"1\n"[..], models).is_err(),
            "the input ended before the last answer"
        );
    }
}

#[cfg(test)]
mod preset_tests {
    #[test]
    pub(crate) fn parses_values() {
        let v = super::parse_preset("# x\nctx = 4096\nkv = \"q8\" # note\nmodel = 'C:\\m.gguf'\ndevice = [0, 1]\nx_y = true\n").unwrap();
        let v: Vec<_> = v.into_iter().map(|(_, k, v)| (k, v)).collect();
        assert_eq!(
            v,
            [
                ("ctx", vec!["4096"]),
                ("kv", vec!["q8"]),
                ("model", vec!["C:\\m.gguf"]),
                ("device", vec!["0", "1"]),
                ("x_y", vec!["true"])
            ]
            .map(|(k, v)| (
                k.to_string(),
                v.into_iter().map(String::from).collect::<Vec<_>>()
            ))
        );
        assert_eq!(super::preset_values(r#""a\"b""#).unwrap(), ["a\"b"]);
        for bad in [
            "ctx",
            "= 1",
            "ctx = ",
            "ctx = 1 2",
            "ctx = \"x",
            "d = [1, 2",
            "a b = 1",
        ] {
            assert!(super::parse_preset(bad).is_err(), "{bad}");
        }
    }
    #[test]
    pub(crate) fn command_line_wins_and_other_commands_keys_are_skipped() {
        let p = std::env::temp_dir().join(format!("strata-preset-{}.toml", std::process::id()));
        std::fs::write(&p, "ctx = 4096\nkv = \"q8\"\nfixed_experts = true\nllama_numerics = false\napi_key = \"x\"\n").unwrap();
        let args = [
            "rustingstrata",
            "chat",
            "--model",
            "m.gguf",
            "--preset",
            p.to_str().unwrap(),
            "--ctx",
            "8192",
        ]
        .map(std::ffi::OsString::from)
        .to_vec();
        let out = super::expand_preset(args).unwrap();
        let out: Vec<_> = out.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(
            out,
            [
                "rustingstrata",
                "chat",
                "--kv=q8",
                "--fixed-experts",
                "--model",
                "m.gguf",
                "--preset",
                p.to_str().unwrap(),
                "--ctx",
                "8192"
            ]
        );
        let m = super::cli_command().try_get_matches_from(&out).unwrap();
        let Some(super::Cmd::Chat { engine, .. }) =
            <super::Cli as clap::FromArgMatches>::from_arg_matches(&m)
                .unwrap()
                .cmd
        else {
            panic!()
        };
        assert_eq!(
            (engine.ctx, engine.kv.as_str(), engine.fixed_experts),
            (8192, "q8", true)
        );
        std::fs::write(&p, "ctxx = 1\n").unwrap();
        let err = super::expand_preset(
            ["rustingstrata", "chat", "--preset", p.to_str().unwrap()]
                .map(std::ffi::OsString::from)
                .to_vec(),
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("`ctxx` is not a flag"),
            "{err:#}"
        );
        let _ = std::fs::remove_file(&p);
    }
    #[test]
    pub(crate) fn calibration_replaces_keys_in_place() {
        let t = "# mine\nmodel = \"m.gguf\"\nchunk = 512 # old\n#mtp = 9\n";
        assert_eq!(
            super::set_preset_keys(t, &[("chunk", "2048".into()), ("mtp", "2".into())]),
            "# mine\nmodel = \"m.gguf\"\nchunk = 2048\n#mtp = 9\nmtp = 2\n"
        );
    }
}

#[cfg(test)]
mod flag_tests {
    use super::{calibrated_split, resolve_flags, vram_margins};

    #[test]
    pub(crate) fn calibrated_split_needs_the_same_devices_in_the_same_order() {
        let v = serde_json::json!({"split": {"devices": [0, 1], "gpus": ["A", "B"], "layers": [12, 28]}});
        let names = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            calibrated_split(&v, &[0, 1], &names(&["A", "B"])),
            Some(vec![12.0, 28.0])
        );
        assert_eq!(calibrated_split(&v, &[1, 0], &names(&["A", "B"])), None);
        assert_eq!(calibrated_split(&v, &[0, 1], &names(&["A", "C"])), None);
        assert_eq!(calibrated_split(&v, &[0], &names(&["A"])), None);
        assert_eq!(
            calibrated_split(
                &serde_json::json!({"chunk": 4096}),
                &[0, 1],
                &names(&["A", "B"])
            ),
            None
        );
    }

    #[test]
    pub(crate) fn calibration_from_another_gpu_is_refused() {
        let v = serde_json::json!({"chunk": 4096, "gpu": "NVIDIA GeForce RTX 5080"});
        assert!(super::calibration_fits(&v, "NVIDIA GeForce RTX 5080"));
        assert!(!super::calibration_fits(&v, "NVIDIA GeForce RTX 3060"));
        assert!(super::calibration_fits(
            &serde_json::json!({"chunk": 4096}),
            "NVIDIA GeForce RTX 3060"
        )); // older file
        assert!(super::calibration_fits(&v, "")); // the driver gave no name
    }

    #[test]
    pub(crate) fn calibration_file_per_backend_and_device_set() {
        let name = |b, d: &[usize]| {
            super::calibration_path(std::path::Path::new("/m/Q-8B.gguf"), b, d)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned()
        };
        assert_eq!(name("cuda", &[0]), "strata-Q-8B.json");
        assert_eq!(name("cuda", &[1]), "strata-Q-8B.json");
        assert_eq!(name("vulkan", &[0]), "strata-Q-8B-vulkan.json");
        assert_eq!(name("vulkan", &[0, 1]), "strata-Q-8B-vulkan-dev0-1.json");
        assert_eq!(name("cuda", &[1, 0]), "strata-Q-8B-dev1-0.json");
    }
    #[cfg(target_os = "linux")]
    use super::cpu_topology_groups;

    #[test]
    pub(crate) fn serve_takes_an_mcp_file() {
        use clap::Parser;
        let Some(super::Cmd::Serve { mcp, .. }) =
            super::Cli::try_parse_from(["rustingstrata", "serve", "--mcp", "/tmp/m.json"])
                .unwrap()
                .cmd
        else {
            panic!()
        };
        assert_eq!(mcp, Some(std::path::PathBuf::from("/tmp/m.json")));
    }

    #[test]
    pub(crate) fn load_options_apply_and_validate() {
        #[derive(clap::Parser)]
        struct T {
            #[command(flatten)]
            e: super::Engine,
        }
        let e = <T as clap::Parser>::parse_from(["t"]).e;
        let n = e
            .with(&serde_json::json!({"ctx": 8192, "kv": "q8", "mtp": 2, "vram_margin": 256}))
            .unwrap();
        assert_eq!(
            (n.ctx, n.kv.as_str(), n.mtp, n.vram_margin, n.cache_ram),
            (8192, "q8", Some(2), vec!["256".to_string()], e.cache_ram)
        );
        assert_eq!(e.with(&serde_json::json!({"kv": "q4"})).unwrap().kv, "q4");
        assert_eq!(e.with(&serde_json::json!({"kv": "q2"})).unwrap().kv, "q2");
        assert_eq!(e.with(&serde_json::Value::Null).unwrap().ctx, e.ctx);
        for bad in [
            serde_json::json!({"ctx": 8}),
            serde_json::json!({"ctx": "big"}),
            serde_json::json!({"kv": "q1"}),
            serde_json::json!({"mtp": -1}),
        ] {
            assert!(e.with(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    pub(crate) fn vram_margins_are_per_device() {
        let spec = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(vram_margins(&spec(&["512"]), &[0, 1]).unwrap(), [512, 512]);
        assert_eq!(
            vram_margins(&spec(&["512", "256"]), &[1, 0]).unwrap(),
            [512, 256]
        );
        assert_eq!(
            vram_margins(&spec(&["0:512", "1:256"]), &[1, 0]).unwrap(),
            [256, 512]
        );
        assert_eq!(
            vram_margins(&spec(&["0:512", "1:256"]), &[0, 1]).unwrap(),
            [512, 256]
        );
    }

    #[test]
    pub(crate) fn vram_margins_reject_bad_specs() {
        let spec = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for bad in [
            &["512", "256"][..],
            &["0:512", "0:256"][..],
            &["0:512", "256"][..],
        ] {
            let e = vram_margins(&spec(bad), &[0]).unwrap_err().to_string();
            assert!(e.starts_with("--vram-margin"), "{bad:?}: {e}");
        }
        assert!(
            vram_margins(&spec(&["2:512"]), &[0, 1])
                .unwrap_err()
                .to_string()
                .contains("not in --device")
        );
        assert!(
            vram_margins(&spec(&["x:512"]), &[0])
                .unwrap_err()
                .to_string()
                .contains("not a GPU index")
        );
    }

    /// SMT siblings share one `thread_siblings_list`: 4 logical CPUs, 2 physical cores.
    #[cfg(target_os = "linux")]
    #[test]
    pub(crate) fn physical_cores_count_distinct_sibling_groups() {
        let d = std::env::temp_dir().join(format!("strata_cpu_topology_{}", std::process::id()));
        for (cpu, siblings) in [(0, "0,2"), (2, "0,2"), (1, "1,3"), (3, "1,3")] {
            let p = d.join(format!("cpu{cpu}/topology"));
            std::fs::create_dir_all(&p).unwrap();
            std::fs::write(p.join("thread_siblings_list"), siblings).unwrap();
        }
        std::fs::create_dir_all(d.join("cpufreq")).unwrap();
        assert_eq!(cpu_topology_groups(&d), 2);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    pub(crate) fn parallel_mtp_are_explained() {
        // `--parallel` with MTP: MTP off, one message naming both flags.
        let (n, p, k) = resolve_flags(true, 4, 1, 1).unwrap();
        assert_eq!((p, k), (4, 0));
        assert_eq!(
            n,
            ["--parallel 4 and --mtp 1: not supported together, decoding without MTP drafts"]
        );
    }

    #[test]
    pub(crate) fn mtp_without_a_head_runs_without_drafts() {
        let (n, _, k) = resolve_flags(true, 1, 3, 0).unwrap();
        assert_eq!(k, 0);
        assert_eq!(
            n,
            ["--mtp 3: this model has no MTP head: decoding without drafts"]
        );
        // A model with a head keeps its drafts.
        let (n, _, k) = resolve_flags(true, 1, 3, 1).unwrap();
        assert!(n.is_empty() && k == 3);
    }

    #[test]
    pub(crate) fn cpu_requires_the_gpu_for_both() {
        let (n, _, k) = resolve_flags(false, 2, 1, 1).unwrap();
        assert_eq!(k, 0);
        assert_eq!(
            n,
            [
                "--parallel 2: requires --gpu (the CPU answers one request at a time)",
                "--mtp 1: requires --gpu: decoding without drafts"
            ]
        );
        // No flags set (0 means unset) prints nothing.
        assert_eq!(resolve_flags(false, 0, 0, 0).unwrap(), (vec![], 1, 0));
    }

    #[test]
    pub(crate) fn parallel_range_is_rejected() {
        for n in [256, 1000] {
            let e = resolve_flags(true, n, 0, 0).unwrap_err().to_string();
            assert_eq!(e, format!("--parallel {n}: 1 to 255 slots"));
        }
        assert!(resolve_flags(true, 255, 0, 0).is_ok());
        assert_eq!(resolve_flags(true, 1, 0, 0).unwrap(), (vec![], 1, 0));
    }
}

#[cfg(test)]
mod timing_tests {
    use super::{llama_timings, serve::Last};

    #[test]
    pub(crate) fn timings_match_llama_server() {
        let last = Last {
            prompt_tokens: 100,
            cached_tokens: 40,
            completion_tokens: 20,
            prefill_ms: 60.0,
            decode_ms: 400.0,
            ..Default::default()
        };
        let t = llama_timings(&last);
        // llama-server counts the uncached prompt in prompt_n and the reused part in cache_n.
        assert_eq!(t["prompt_n"], 60);
        assert_eq!(t["cache_n"], 40);
        assert_eq!(t["prompt_ms"], 60.0);
        assert_eq!(t["prompt_per_second"], 1000.0);
        assert_eq!(t["prompt_per_token_ms"], 1.0);
        assert_eq!(t["predicted_n"], 20);
        assert_eq!(t["predicted_ms"], 400.0);
        assert_eq!(t["predicted_per_second"], 50.0);
        assert_eq!(t["predicted_per_token_ms"], 20.0);
    }
}

#[cfg(test)]
mod bench_tests {
    use super::{BenchMeta, BenchResult, Cli, ExpertStats, Stat, bench_record, round1};
    use clap::Parser;
    use serde_json::Value;
    use std::path::Path;

    #[test]
    pub(crate) fn cpu_inference_loader_selects_requested_numerics() {
        use super::{Cmd, Gguf, Model, State, ops};
        let Some(path) = std::env::var_os("STRATA_CPU_PARITY_MODEL") else {
            return;
        };
        let g = Gguf::open(Path::new(&path)).unwrap();
        let reference = Model::load(&g).unwrap();
        let Some(Cmd::Bench { mut engine, .. }) =
            Cli::parse_from(["rustingstrata", "bench", "--model", "fixture"]).cmd
        else {
            unreachable!()
        };
        let model = engine.load_inference_model(&g, None).unwrap();
        let mut a = State::new(&reference.cfg);
        let mut b = State::new(&model.cfg);
        let mut token = 42;
        for _ in 0..4 {
            let want = reference.step(&mut a, token);
            let got = model.step(&mut b, token);
            assert_eq!(got, want, "CPU generation logits changed at step {}", b.pos);
            token = ops::argmax(&want) as u32;
        }
        engine.fast_cpu = true;
        let fast = engine.load_inference_model(&g, None).unwrap();
        let expected = Model::load_with_matvec(&g, None, &[], true).unwrap();
        assert_eq!(
            fast.step(&mut State::new(&fast.cfg), token),
            expected.step(&mut State::new(&expected.cfg), token)
        );
    }

    pub(crate) fn meta() -> BenchMeta<'static> {
        BenchMeta {
            backend: "cpu",
            backend_arg: None,
            device: &[],
            model: Path::new("/mnt/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"),
            ctx: 32896,
            chunk: 4096,
            kv: "f16",
            mtp: 0,
            tg: 128,
            reps: 3,
        }
    }

    pub(crate) fn result(pp: usize, prefill: Stat, decode: Stat) -> BenchResult {
        BenchResult {
            pp,
            prefill,
            decode,
            bytes_per_token: 0,
            decode_median: decode.mean,
        }
    }

    pub(crate) fn parsed(record: &Value) -> Value {
        // One compact object plus a newline is what reaches the file: it must parse back unchanged.
        let mut line = serde_json::to_string(record).unwrap();
        line.push('\n');
        assert!(line.ends_with("}\n") && line.matches('\n').count() == 1);
        serde_json::from_slice::<Value>(line.as_bytes()).unwrap()
    }

    #[test]
    pub(crate) fn bench_record_schema_and_one_result_per_pp_in_order() {
        let st = |x: f64| Stat {
            mean: round1(x),
            min: round1(x),
            max: round1(x),
        };
        let results = [
            result(512, st(2135.7), st(129.5)),
            result(4096, st(1900.0), st(120.0)),
            result(32768, st(1500.0), st(80.0)),
        ];
        let v = parsed(&bench_record(&meta(), &results, None, 1_762_617_600));
        assert_eq!(v["schema"], "strata.bench.v1");
        assert_eq!(v["unix_time"], 1_762_617_600u64);
        assert_eq!(v["backend"], "cpu");
        assert!(v.get("backend_arg").is_none());
        assert_eq!(v["device"], serde_json::json!([]));
        assert_eq!(v["model"]["name"], "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf");
        assert_eq!(
            v["model"]["path"],
            "/mnt/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"
        );
        assert_eq!(
            (v["ctx"].as_u64(), v["chunk"].as_u64(), v["mtp"].as_u64()),
            (Some(32896), Some(4096), Some(0))
        );
        assert_eq!((v["tg"].as_u64(), v["reps"].as_u64()), (Some(128), Some(3)));
        let rs = v["results"].as_array().unwrap();
        assert_eq!(
            rs.iter()
                .map(|r| r["pp"].as_u64().unwrap())
                .collect::<Vec<_>>(),
            [512, 4096, 32768]
        );
        assert_eq!(rs[0]["prefill_tok_s"]["mean"], 2135.7);
    }

    #[test]
    pub(crate) fn bench_record_rates_match_the_text_rendering() {
        let raw_p = [2144.9, 2129.6, 2132.6];
        let raw_d = [128.9, 129.8, 129.8];
        let (p, d) = (Stat::of(&raw_p), Stat::of(&raw_d));
        let text = format!(
            "pp {:6}: prefill {} tok/s | tg {}: decode {} tok/s",
            512,
            p.text(),
            32,
            d.text()
        );
        let v = parsed(&bench_record(&meta(), &[result(512, p, d)], None, 0));
        for (key, stat) in [("prefill_tok_s", p), ("decode_tok_s", d)] {
            let o = &v["results"][0][key];
            assert_eq!(o["mean"], stat.mean);
            assert_eq!(o["min"], stat.min);
            assert_eq!(o["max"], stat.max);
            // The same decimal strings the text line carries.
            assert!(text.contains(&format!("{:.1}", o["mean"].as_f64().unwrap())));
        }
        assert_eq!(format!("{:.1}", p.mean), "2135.7");
        assert_eq!(format!("{:.1}", p.min), "2129.6");
        assert_eq!(format!("{:.1}", p.max), "2144.9");
        assert!(text.starts_with("pp    512: prefill 2135.7 (2129.6-2144.9) tok/s | tg 32: decode 129.5 (128.9-129.8) tok/s"));
    }

    #[test]
    pub(crate) fn bench_record_omits_expert_without_a_cache() {
        let v = parsed(&bench_record(
            &meta(),
            &[result(
                512,
                Stat {
                    mean: 1.0,
                    min: 1.0,
                    max: 1.0,
                },
                Stat {
                    mean: 2.0,
                    min: 2.0,
                    max: 2.0,
                },
            )],
            None,
            0,
        ));
        assert!(v.get("expert").is_none());
        assert!(v["results"][0].get("expert").is_none());
    }

    #[test]
    pub(crate) fn bench_record_expert_object_uses_the_printed_numbers() {
        let stats = ExpertStats {
            hits: 1024,
            misses: 0,
            swaps: 3,
            resident: 10240,
            total: 10240,
            bytes_per_token: 329_006_694,
            cached: true,
            all_fast: true,
        };
        let mut r = result(
            512,
            Stat {
                mean: 2135.7,
                min: 2129.6,
                max: 2144.9,
            },
            Stat {
                mean: 129.5,
                min: 128.9,
                max: 129.8,
            },
        );
        r.bytes_per_token = 329_006_694;
        r.decode_median = 129.7;
        let mut m = meta();
        m.backend = "vulkan";
        m.backend_arg = Some("vulkan");
        m.device = &[0];
        let v = parsed(&bench_record(&m, &[r], Some(&stats), 0));
        assert_eq!(v["backend"], "vulkan");
        assert_eq!(v["backend_arg"], "vulkan");
        assert_eq!(v["device"], serde_json::json!([0]));
        let e = &v["expert"];
        assert_eq!(e["hit_rate_pct"], 100.0);
        assert_eq!(
            (e["misses"].as_u64(), e["swaps"].as_u64()),
            (Some(0), Some(3))
        );
        assert_eq!(
            (e["resident"].as_u64(), e["total"].as_u64()),
            (Some(10240), Some(10240))
        );
        assert_eq!(e["bytes_per_token"], 329_006_694u64);
        assert_eq!(e["mb_per_token"], 313.8);
        let pe = &v["results"][0]["expert"];
        assert_eq!(pe["bytes_per_token"], 329_006_694u64);
        assert_eq!(pe["mb_per_token"], 313.8);
        assert_eq!(pe["gb_per_s"], round1(329_006_694.0 * 129.7 / 1e9));
        assert_eq!(pe["at_decode_tok_s"], 129.7);
    }

    /// A model outside the main engine leaves no `STRATA_*` default behind for the next model.
    #[test]
    pub(crate) fn own_state_restores_the_environment() {
        // Safety: no other test reads this variable.
        unsafe { std::env::remove_var("STRATA_GLM_PREFETCH") };
        let st = super::OwnState::new();
        unsafe { std::env::set_var("STRATA_GLM_PREFETCH", "2") };
        drop(st);
        assert!(std::env::var_os("STRATA_GLM_PREFETCH").is_none());
    }

    #[test]
    pub(crate) fn bench_record_rejects_json_out_dash() {
        let e = Cli::try_parse_from([
            "rustingstrata",
            "bench",
            "--model",
            "m.gguf",
            "--json-out",
            "-",
        ])
        .err()
        .unwrap();
        assert!(
            e.to_string().contains("stdout carries the text block"),
            "{e}"
        );
        assert!(
            Cli::try_parse_from([
                "rustingstrata",
                "bench",
                "--model",
                "m.gguf",
                "--json-out",
                "/tmp/x.json"
            ])
            .is_ok()
        );
    }
}

#[cfg(test)]
mod calibrate_cli_tests {
    use super::*;
    use clap::Parser;

    #[test]
    pub(crate) fn a_failing_baseline_does_not_abort_the_search_setup() {
        let (ms, ok) = baseline_samples(Ok(vec![Measurement {
            prefill_tok_s: 10.0,
            decode_tok_s: 5.0,
            ..Default::default()
        }]));
        assert!(ok);
        assert_eq!(ms.len(), 1);
        let (ms, ok) =
            baseline_samples(Err::<Vec<Measurement>, _>(anyhow::anyhow!("out of memory")));
        assert!(!ok);
        assert!(ms.is_empty());
    }

    #[test]
    pub(crate) fn spec_defaults_are_added_when_the_lists_omit_them() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.spec_types = vec!["ngram-simple".into()];
        s.draft_max = vec![4, 8];
        s.ngram_n = vec![3, 6];
        s.mtp_values = vec![2, 0];
        ensure_spec_defaults(&mut s);
        assert!(s.spec_types.contains(&"none".to_string()));
        assert!(s.draft_max.contains(&16));
        assert!(s.ngram_n.contains(&12));
        let b = spec_baseline(&s);
        // The mtp knob is an index: index 1 is the value 0, not the value 1.
        assert_eq!(b.i("mtp"), Some(1));
        assert_eq!(s.mtp_values[b.i("mtp").unwrap()], 0);
    }

    #[test]
    pub(crate) fn the_calibration_file_is_named_like_the_reader_looks_for_it() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        let measured = RefCell::new(String::new());
        assert_eq!(calib_backend_name(&s, &measured), "cuda");
        // CUDA requested but Vulkan really opened: runs look for the Vulkan file, so that is where we write.
        *measured.borrow_mut() = "vulkan".into();
        assert_eq!(calib_backend_name(&s, &measured), "vulkan");
        s.backend = Some("cuda".into());
        assert_eq!(calib_backend_name(&s, &measured), "vulkan");
    }

    #[test]
    pub(crate) fn gemma_bench_reports_the_chunk_it_actually_used() {
        assert_eq!(gemma_bench_chunk(Some("512")), 512);
        assert_eq!(gemma_bench_chunk(Some("nonsense")), 256);
        assert_eq!(gemma_bench_chunk(None), 256);
    }

    #[test]
    pub(crate) fn a_new_calibration_clears_the_stale_v1_split() {
        let mut v = serde_json::json!({"chunk": 4096, "split": {"devices": [0, 1], "layers": [12, 28]}, "gpu": "RTX"});
        drop_split(&mut v);
        assert!(v.get("split").is_none());
        assert_eq!(v["chunk"], 4096);
        assert_eq!(v["gpu"], "RTX");
    }

    #[test]
    pub(crate) fn explicit_chunk_environment_variables_are_not_overwritten() {
        let all = chunk_env_updates(512, |_| false);
        assert_eq!(
            all.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
            vec!["STRATA_DS_CHUNK", "STRATA_GLM_CHUNK", "STRATA_G4_CHUNK"]
        );
        assert!(all.iter().all(|(_, v)| v == "512"));
        let kept = chunk_env_updates(512, |k| k == "STRATA_DS_CHUNK");
        assert_eq!(
            kept.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
            vec!["STRATA_GLM_CHUNK", "STRATA_G4_CHUNK"]
        );
        assert!(chunk_env_updates(512, |_| true).is_empty());
    }

    #[test]
    pub(crate) fn calibration_chunk_environment_is_restored_for_the_next_model() {
        const KEY: &str = "STRATA_TEST_CALIB_RESTORE";
        let original = std::env::var_os(KEY);
        unsafe { std::env::remove_var(KEY) }
        CALIB_ENV.lock().unwrap().push((KEY, original.clone()));
        unsafe { std::env::set_var(KEY, "256") }
        assert_eq!(
            std::env::var_os(KEY).as_deref(),
            Some(std::ffi::OsStr::new("256"))
        );
        restore_calib_env();
        assert_eq!(
            std::env::var_os(KEY),
            original,
            "the next model must not inherit this chunk"
        );
    }

    #[test]
    pub(crate) fn workloads_must_fit_the_context_being_measured() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.ctx = 2048;
        s.pp = vec![128, 4096];
        s.tg = 16;
        let e = check_workload_ctx(&s).unwrap_err();
        assert!(e.to_string().contains("exceeds --ctx 2048"), "{e}");
        s.pp = vec![128, 512];
        assert!(check_workload_ctx(&s).is_ok());
    }

    #[test]
    pub(crate) fn cli_parses_the_v2_calibration_flags() {
        let cli = Cli::try_parse_from([
            "rustingstrata",
            "calibrate",
            "--model",
            "m.gguf",
            "--samples",
            "7",
            "--reps",
            "2",
            "--pp",
            "128,512",
            "--tg",
            "16",
            "--chunk-values",
            "1024,2048",
            "--task",
            "user:prompts.txt",
            "--seed",
            "9",
            "--dry-run",
        ])
        .unwrap();
        match cli.cmd.unwrap() {
            Cmd::Calibrate {
                samples,
                reps,
                pp,
                tg,
                chunk_values,
                task,
                seed,
                dry_run,
                sub,
                ..
            } => {
                assert_eq!((samples, reps, tg, seed), (7, 2, 16, 9));
                assert_eq!(pp, vec![128, 512]);
                assert_eq!(chunk_values, Some(vec![1024, 2048]));
                assert_eq!(task, vec!["user:prompts.txt"]);
                assert!(dry_run);
                assert!(sub.is_none());
            }
            _other => panic!("wrong command"),
        }
    }

    #[test]
    pub(crate) fn cli_parses_serve_network_flags() {
        let cli = Cli::try_parse_from([
            "rustingstrata",
            "serve",
            "--model",
            "m.gguf",
            "--network-config",
            "cluster.json",
            "--node-id",
            "head",
            "--gpu",
        ])
        .unwrap();
        match cli.cmd.unwrap() {
            Cmd::Serve {
                model,
                network_config,
                node_id,
                engine,
                ..
            } => {
                assert_eq!(model, Some(PathBuf::from("m.gguf")));
                assert_eq!(network_config, Some(PathBuf::from("cluster.json")));
                assert_eq!(node_id.as_deref(), Some("head"));
                assert!(engine.gpu);
            }
            _other => panic!("wrong command"),
        }
    }

    #[test]
    pub(crate) fn cli_parses_worker() {
        let cli = Cli::try_parse_from([
            "rustingstrata",
            "worker",
            "--model",
            "m.gguf",
            "--addr",
            "10.0.0.2:9100",
            "--node-id",
            "worker1",
            "--network-config",
            "cluster.json",
            "--gpu",
            "--ctx",
            "2048",
        ])
        .unwrap();
        match cli.cmd.unwrap() {
            Cmd::Worker {
                model,
                addr,
                node_id,
                network_config,
                engine,
                ..
            } => {
                assert_eq!(model, PathBuf::from("m.gguf"));
                assert_eq!(addr, "10.0.0.2:9100");
                assert_eq!(node_id.as_deref(), Some("worker1"));
                assert_eq!(network_config, Some(PathBuf::from("cluster.json")));
                assert!(engine.gpu);
                assert_eq!(engine.ctx, 2048);
            }
            _other => panic!("wrong command"),
        }
    }

    #[test]
    pub(crate) fn cli_parses_the_spec_subcommand() {
        let cli = Cli::try_parse_from([
            "rustingstrata",
            "calibrate",
            "spec",
            "--model",
            "m.gguf",
            "--tasks",
            "prose,coding",
            "--spec-types",
            "none,ngram-simple,ngram-mod",
            "--draft-max",
            "4,8",
            "--ngram-n",
            "3,6",
            "--samples",
            "5",
            "--dry-run",
        ])
        .unwrap();
        match cli.cmd.unwrap() {
            Cmd::Calibrate {
                sub:
                    Some(CalibrateSub::Spec {
                        model,
                        tasks,
                        spec_types,
                        draft_max,
                        ngram_n,
                        samples,
                        dry_run,
                        ..
                    }),
                ..
            } => {
                assert_eq!(model, PathBuf::from("m.gguf"));
                assert_eq!(tasks, vec!["prose", "coding"]);
                assert_eq!(spec_types, vec!["none", "ngram-simple", "ngram-mod"]);
                assert_eq!((draft_max, ngram_n, samples), (vec![4, 8], vec![3, 6], 5));
                assert!(dry_run);
            }
            _other => panic!("wrong command"),
        }
    }

    #[test]
    pub(crate) fn draft_counts_are_read_from_both_json_and_stdout() {
        let v = serde_json::json!({"drafts": {"made": 300, "accepted": 285}});
        assert_eq!(parse_drafts(&v, ""), (300, 285));
        // The arch-specific benchners print "accepted <accepted>/<made>".
        assert_eq!(
            parse_drafts(
                &serde_json::Value::Null,
                "speculative drafts accepted 285/300 (95.0%)"
            ),
            (300, 285)
        );
        assert_eq!(
            parse_drafts(&serde_json::Value::Null, "no drafts here"),
            (0, 0)
        );
    }

    #[test]
    pub(crate) fn workload_groups_keep_task_and_depth_order() {
        let ws = vec![
            Workload::new(128, 16, "prose"),
            Workload::new(512, 16, "coding"),
            Workload::new(2048, 16, "prose"),
            Workload::new(96, 16, "coding"),
        ];
        let g = workload_groups(&ws);
        assert_eq!(
            g.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(),
            vec!["prose", "coding"]
        );
        assert_eq!(
            g[0].1.iter().map(|(_, w)| w.pp).collect::<Vec<_>>(),
            vec![128, 2048]
        );
        assert_eq!(
            g[1].1.iter().map(|(_, w)| w.pp).collect::<Vec<_>>(),
            vec![512, 96]
        );
        assert_eq!(g[0].1[0].0, 0);
        assert_eq!(g[0].1[1].0, 2);
    }

    #[test]
    pub(crate) fn spec_space_stores_indices_not_actual_values() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.spec_types = vec![
            "none".into(),
            "ngram-simple".into(),
            "ngram-mod".into(),
            "ngram-cache".into(),
        ];
        s.draft_max = vec![4, 8, 16];
        s.ngram_n = vec![3, 6, 12];
        s.mtp_values = vec![0, 2];
        let space = spec_space(&s);
        assert_eq!(space[0].values, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(space[1].values, vec![0.0, 1.0, 2.0]);
        assert_eq!(space[2].values, vec![0.0, 1.0, 2.0]);
        assert_eq!(space[3].values, vec![0.0, 1.0]);
    }

    #[test]
    pub(crate) fn a_spec_sweep_preserves_the_engine_calibration() {
        let old = serde_json::json!({"chunk": 2048, "mtp": 2, "ctx": 8192, "short": 32, "threads": 6,
                                     "measured": {"prefill_tok_s": 100}, "best": {"chunk": 2048}});
        let spec = serde_json::json!({"prose": {"spec_type": "ngram-mod"}});
        let v = merge_spec_calibration(old, &spec, "inkling2_loop", "RTX", 1234);
        assert_eq!(v["chunk"], 2048);
        assert_eq!(v["mtp"], 2);
        assert_eq!(v["ctx"], 8192);
        assert_eq!(v["measured"]["prefill_tok_s"], 100);
        assert_eq!(v["spec"]["prose"]["spec_type"], "ngram-mod");
        assert_eq!(v["gpu"], "RTX");
        assert_eq!(v["bytes"], 1234);
    }

    #[test]
    pub(crate) fn knob_space_is_only_chunk_mtp_and_short() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let main = build_space("qwen35moe", &s, true);
        let names: Vec<_> = main.iter().map(|k| k.name.as_str()).collect();
        assert_eq!(names, vec!["chunk", "mtp", "short"]);
        let base = baseline_knobs(&main, "qwen35moe");
        assert_eq!(
            (base.i("chunk"), base.i("mtp"), base.i("short")),
            (Some(4096), Some(0), Some(32))
        );

        // No MTP head: don't spend samples on drafts that the engine cannot use.
        let no_head = build_space("qwen35moe", &s, false);
        assert_eq!(no_head[1].values, vec![0.0]);

        // Own-arch models have only the chunk knob.
        let own = build_space("inkling2_loop", &s, false);
        assert_eq!(
            own.iter().map(|k| k.name.as_str()).collect::<Vec<_>>(),
            vec!["chunk"]
        );
    }

    #[test]
    pub(crate) fn chunks_larger_than_the_context_are_dropped() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.ctx = 2048;
        let space = build_space("qwen35moe", &s, true);
        let chunks = &space[0].values;
        assert!(chunks.iter().all(|&c| c <= 2048.0), "{chunks:?}");
        assert!(!chunks.contains(&4096.0));
        assert!(!chunks.is_empty());
        s.ctx = 4096;
        assert!(
            build_space("qwen35moe", &s, true)[0]
                .values
                .contains(&4096.0)
        );
    }

    #[test]
    pub(crate) fn the_baseline_chunk_is_each_engines_own_default() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        for (arch, want) in [
            ("gemma4", 256),
            ("glm5-next", 512),
            ("hy_v4_flash", 1024),
            ("kolibri1", 1024),
            ("gigachat4", 1024),
            ("inkling2_loop", 256),
            ("inkling2", 256),
            ("qwen35moe", 4096),
        ] {
            let space = build_space(arch, &s, true);
            let base = baseline_knobs(&space, arch);
            assert_eq!(base.i("chunk"), Some(want), "{arch}");
            assert!(
                space[0].values.contains(&(want as f64)),
                "{arch} baseline must be searchable"
            );
        }
        // DeepSeek prefills one token at a time: there is no chunk to search or write.
        assert!(build_space("deepseek41", &s, true).is_empty());
        assert_eq!(arch_default_chunk("deepseek41"), None);
    }

    #[test]
    pub(crate) fn inkling_chunks_larger_than_its_gpu_cap_are_not_searched() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let space = build_space("inkling2_loop", &s, false);
        assert!(
            space[0].values.iter().all(|&c| c <= 256.0),
            "{:?}",
            space[0].values
        );
    }

    #[test]
    pub(crate) fn short_candidates_cross_the_workload_depths() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let space = build_space("qwen35moe", &s, true);
        let short = &space.last().unwrap().values;
        assert_eq!(short, &vec![32.0, 129.0, 513.0, 2049.0]);
        // Every threshold above its depth makes that workload take the short path; none is inert.
        for &pp in &s.pp {
            assert!(short.iter().any(|&t| t > pp as f64 && t <= (pp + 1) as f64));
        }
    }

    #[test]
    pub(crate) fn spec_baseline_uses_current_defaults_not_first_list_values() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.spec_types = vec!["ngram-simple".into(), "none".into()];
        s.draft_max = vec![4, 8, 16];
        s.ngram_n = vec![3, 6, 12];
        let b = spec_baseline(&s);
        assert_eq!(
            (
                b.i("spec_type"),
                b.i("draft_max"),
                b.i("ngram_n"),
                b.i("mtp")
            ),
            (Some(1), Some(2), Some(2), Some(0))
        );
    }
}

#[cfg(test)]
mod kv_type_tests {
    use super::effective_kv;

    pub(crate) fn pair(kv: &str, k: Option<&str>, v: Option<&str>) -> (String, String) {
        effective_kv(kv, k, v).unwrap()
    }

    #[test]
    pub(crate) fn symmetric_flag_and_overrides() {
        assert_eq!(pair("f16", None, None), ("f16".into(), "f16".into()));
        assert_eq!(
            pair("turbo4", None, None),
            ("turbo4".into(), "turbo4".into())
        );
        assert_eq!(
            pair("f16", Some("turbo4"), None),
            ("turbo4".into(), "f16".into())
        );
        assert_eq!(pair("f16", None, Some("q8")), ("f16".into(), "q8".into()));
    }

    #[test]
    pub(crate) fn turbo_aliases_expand_to_independent_types() {
        assert_eq!(
            pair("turbo4-3", None, None),
            ("turbo4".into(), "turbo3".into())
        );
        assert_eq!(
            pair("turbo4-2", None, None),
            ("turbo4".into(), "turbo2".into())
        );
        assert_eq!(
            pair("turbo3-2", None, None),
            ("turbo3".into(), "turbo2".into())
        );
    }

    #[test]
    pub(crate) fn arbitrary_kv_pairs_are_allowed() {
        assert_eq!(
            pair("f16", Some("f16"), Some("q4")),
            ("f16".into(), "q4".into())
        );
        assert_eq!(
            pair("f16", Some("q8"), Some("turbo4")),
            ("q8".into(), "turbo4".into())
        );
        assert_eq!(
            pair("f16", Some("turbo3"), Some("turbo2")),
            ("turbo3".into(), "turbo2".into())
        );
        assert_eq!(
            pair("f16", Some("turbo4"), Some("turbo3")),
            ("turbo4".into(), "turbo3".into())
        );
    }

    #[test]
    pub(crate) fn invalid_types_are_rejected() {
        assert!(effective_kv("f16", Some("bogus"), None).is_err());
        assert!(effective_kv("f16", None, Some("turbo9")).is_err());
    }
}

#[cfg(test)]
mod distributed_runner_tests {
    use super::*;
    use anyhow::bail;

    #[derive(Debug)]
    struct DummyExec {
        range: rusting_strata::net::protocol::LayerRange,
        reset_calls: usize,
    }

    impl DummyExec {
        pub(crate) fn new(start: u32, end: u32) -> Self {
            Self {
                range: rusting_strata::net::protocol::LayerRange { start, end },
                reset_calls: 0,
            }
        }
    }

    impl rusting_strata::net::executor::StageExecutor for DummyExec {
        fn range(&self) -> rusting_strata::net::protocol::LayerRange {
            self.range.clone()
        }
        fn begin_request(&mut self, _request_id: u64) -> anyhow::Result<()> {
            Ok(())
        }
        fn import_boundary(
            &mut self,
            _batch: &rusting_strata::net::executor::BoundaryBatch,
        ) -> anyhow::Result<()> {
            Ok(())
        }
        fn prefill_step(&mut self, _nt: u32) -> anyhow::Result<()> {
            Ok(())
        }
        fn decode_step(&mut self) -> anyhow::Result<()> {
            Ok(())
        }
        fn export_boundary(
            &mut self,
            request_id: u64,
            seq: u64,
        ) -> anyhow::Result<rusting_strata::net::executor::BoundaryBatch> {
            Ok(rusting_strata::net::executor::BoundaryBatch::hidden(
                request_id,
                seq,
                1,
                0,
                4,
                self.range.clone(),
                vec![0.0; 4],
            ))
        }
        fn cancel(&mut self, _request_id: u64) -> anyhow::Result<()> {
            Ok(())
        }
        fn reset(&mut self) -> anyhow::Result<()> {
            self.reset_calls += 1;
            Ok(())
        }
        fn stats(&self) -> rusting_strata::net::executor::ExecutorStats {
            rusting_strata::net::executor::ExecutorStats::default()
        }
    }

    #[test]
    pub(crate) fn distributed_request_ids_monotonic_across_recovery_and_reset() {
        let counter = std::sync::atomic::AtomicU64::new(10);
        let mut active = 0u64;
        let r1 = alloc_monotonic_request_id(&counter, &mut active);
        let r2 = alloc_monotonic_request_id(&counter, &mut active);
        assert!(r2 > r1);
        active = 0; // recovery/reset clears active request only
        let r3 = alloc_monotonic_request_id(&counter, &mut active);
        assert!(r3 > r2, "request id reused after recovery: {r3} <= {r2}");
        active = 0;
        let r4 = alloc_monotonic_request_id(&counter, &mut active);
        assert!(r4 > r3, "request id reused after reset: {r4} <= {r3}");
    }

    #[test]
    pub(crate) fn distributed_runner_poisoned_state_is_unusable() {
        DistributedRunner::ensure_usable_state(&None).expect("clean runner should be usable");
        let err = DistributedRunner::ensure_usable_state(&Some(
            "local executor reset failed: boom".into(),
        ))
        .expect_err("poisoned runner should be unusable");
        let msg = format!("{err:#}");
        assert!(msg.contains("unusable"), "{msg}");
        assert!(msg.contains("local executor reset failed: boom"), "{msg}");
    }
}
