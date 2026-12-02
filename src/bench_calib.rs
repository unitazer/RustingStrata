use anyhow::Context;
use rusting_strata::calibrate::{
    self, KnobSpec, Knobs, Measurement, Objective, SearchConfig, Workload,
};
use rusting_strata::chat::{Hold, Msg, Template, Think};
use rusting_strata::gguf::Gguf;
use rusting_strata::model::{Model, State};
use rusting_strata::tokenizer::Tokenizer;
use rusting_strata::{backend, gpu_model::GpuModel, ops, ops::Sampler, say, serve, term};
use serde_json::json;
use std::cell::RefCell;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant, SystemTime};

use crate::{
    BenchMeta, BenchResult, Engine, ExpertStats, PRESET, Runner, Stat, bench_record,
    calibration_path, chunk_env_updates, effective_kv, json_out_path, load_network_cfg,
    open_mtp_gguf, physical_cores, resolve_flags, round1, seed, set_kv_env_for, set_preset_keys,
    vram_margins, vram_short,
};

/// `n` tokens of varied prose, repeated: the prefill prompt for `bench` and `calibrate`.
/// `bench --prompt-file`: the text `prose` repeats instead of its paragraph.
pub(crate) static BENCH_TEXT: std::sync::OnceLock<String> = std::sync::OnceLock::new();

pub(crate) fn prose(tok: &Tokenizer, n: usize) -> anyhow::Result<Vec<u32>> {
    if let Some(text) = BENCH_TEXT.get() {
        let mut ids = tok.encode(text)?;
        anyhow::ensure!(!ids.is_empty(), "--prompt-file gives no tokens");
        while ids.len() < n {
            ids.extend_from_within(..);
        }
        ids.truncate(n);
        return Ok(ids);
    }
    let text = "The river town woke before dawn. Fishermen checked their nets, bakers lit ovens, and a clockmaker \
        argued with his apprentice about gears, tides and the price of brass. In 1874 the bridge washed away; \
        the council voted 7 to 5 to rebuild it in stone. ";
    let ids: Vec<u32> = tok
        .encode(&text.repeat(n / 20 + 1))?
        .into_iter()
        .take(n)
        .collect();
    anyhow::ensure!(ids.len() == n, "prose prompt too short");
    Ok(ids)
}

/// Expert-cache counters for a DeepSeek/GLM bench run. `tensors_per_expert` is 3 (gate, up, down).
pub(crate) fn big_expert_stats(layers: usize, n_expert: usize) -> Option<ExpertStats> {
    let (_backend, resident, _bytes) = rusting_strata::deepseek::mat::dev_info()?;
    let l = &rusting_strata::deepseek::mat::EX_LOOKUPS;
    Some(ExpertStats {
        hits: l[0].swap(0, Relaxed) as usize,
        misses: l[1].swap(0, Relaxed) as usize,
        swaps: 0,
        resident,
        total: 3 * layers * n_expert,
        bytes_per_token: 0,
        cached: true,
        all_fast: false,
    })
}

pub(crate) fn write_bench_json(
    path: Option<PathBuf>,
    meta: &BenchMeta,
    results: &[BenchResult],
    expert: Option<&ExpertStats>,
) -> anyhow::Result<()> {
    let Some(path) = path else { return Ok(()) };
    let unix_time = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let record = bench_record(meta, results, expert, unix_time);
    let mut line = serde_json::to_string(&record)?;
    line.push('\n');
    std::fs::write(&path, line)
        .with_context(|| format!("writing the JSON record to {}", path.display()))?;
    Ok(())
}

pub(crate) fn decode_greedy_big(
    m: &mut dyn FnMut(u32) -> Vec<f32>,
    logits: Vec<f32>,
    eos: &[u32],
    tg: usize,
) -> usize {
    let mut logits = logits;
    let mut n = 0;
    for i in 0..tg {
        let next = ops::argmax(&logits) as u32;
        if eos.contains(&next) {
            break;
        }
        n += 1;
        if i + 1 < tg {
            logits = m(next);
        }
    }
    n
}

/// `strata bench` for DeepSeek-V4.1 (token-at-a-time reference forward, GPU matvecs when enabled).
pub(crate) fn bench_deepseek(
    g: &Gguf,
    model: &Path,
    pp: &[usize],
    tg: usize,
    reps: usize,
    json_out: Option<PathBuf>,
    engine: &mut Engine,
) -> anyhow::Result<()> {
    rusting_strata::deepseek::chat::gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = rusting_strata::deepseek::forward::DsModel::new(g)?;
    let eos = tok.eos_ids();
    let mut results = Vec::with_capacity(pp.len());
    for &n in pp {
        let ids = prose(&tok, n)?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            let logits = m.prefill(&ids);
            p.push(n as f64 / t.elapsed().as_secs_f64());
            let t = Instant::now();
            let k = decode_greedy_big(&mut |t| m.step(t), logits, &eos, tg);
            d.push(k as f64 / t.elapsed().as_secs_f64());
        }
        let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
        println!(
            "pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s",
            prefill.text(),
            decode_stat.text()
        );
        results.push(BenchResult {
            pp: n,
            prefill,
            decode: decode_stat,
            bytes_per_token: 0,
            decode_median: 0.0,
        });
    }
    let expert = big_expert_stats(m.cfg.n_layer, m.cfg.n_expert);
    let backend = rusting_strata::deepseek::mat::dev_info().map_or("cpu", |i| i.0);
    let meta = BenchMeta {
        backend,
        backend_arg: engine.backend.as_deref(),
        device: if backend == "cpu" {
            &[]
        } else {
            &engine.device
        },
        model,
        ctx: engine.ctx,
        chunk: 1,
        kv: &engine.kv,
        mtp: 0,
        tg,
        reps,
    };
    write_bench_json(json_out, &meta, &results, expert.as_ref())
}

/// `strata bench` for a token-by-token forward (GPU matvecs when enabled).
macro_rules! bench_tokenwise {
    ($name:ident, $model:ty) => {
        fn $name(
            g: &Gguf,
            model: &Path,
            pp: &[usize],
            tg: usize,
            reps: usize,
            json_out: Option<PathBuf>,
            engine: &mut Engine,
        ) -> anyhow::Result<()> {
            rusting_strata::deepseek::chat::gpu_defaults();
            let tok = Tokenizer::from_gguf(g)?;
            let mut m = <$model>::new(g)?;
            let eos = tok.eos_ids();
            let mut results = Vec::with_capacity(pp.len());
            for &n in pp {
                let ids = prose(&tok, n)?;
                let (mut p, mut d) = (Vec::new(), Vec::new());
                for _ in 0..reps {
                    m.reset();
                    let t = Instant::now();
                    let logits = m.prefill(&ids);
                    p.push(n as f64 / t.elapsed().as_secs_f64());
                    let t = Instant::now();
                    let k = decode_greedy_big(&mut |t| m.step(t), logits, &eos, tg);
                    d.push(k as f64 / t.elapsed().as_secs_f64());
                }
                let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
                println!(
                    "pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s",
                    prefill.text(),
                    decode_stat.text()
                );
                results.push(BenchResult {
                    pp: n,
                    prefill,
                    decode: decode_stat,
                    bytes_per_token: 0,
                    decode_median: 0.0,
                });
            }
            let expert = big_expert_stats(m.cfg.n_layer, m.cfg.n_expert);
            let backend = rusting_strata::deepseek::mat::dev_info().map_or("cpu", |i| i.0);
            let meta = BenchMeta {
                backend,
                backend_arg: engine.backend.as_deref(),
                device: if backend == "cpu" {
                    &[]
                } else {
                    &engine.device
                },
                model,
                ctx: engine.ctx,
                chunk: 1,
                kv: &engine.kv,
                mtp: 0,
                tg,
                reps,
            };
            write_bench_json(json_out, &meta, &results, expert.as_ref())
        }
    };
}
bench_tokenwise!(bench_hy4, rusting_strata::hy4::forward::Hy4Model);
bench_tokenwise!(
    bench_kolibri,
    rusting_strata::kolibri::forward::KolibriModel
);
bench_tokenwise!(
    bench_gigachat4,
    rusting_strata::gigachat4::forward::GigaChat4Model
);
bench_tokenwise!(bench_raon, rusting_strata::raon::forward::RaonModel);

/// `strata bench` for Gemma 4, with the `gpu_defaults` of its generate and chat paths.
pub(crate) fn bench_gemma4(
    g: &Gguf,
    model: &Path,
    pp: &[usize],
    tg: usize,
    reps: usize,
    json_out: Option<PathBuf>,
    engine: &mut Engine,
) -> anyhow::Result<()> {
    // Use the engine's own defaults so the bench measures the same configuration as chat and generate.
    rusting_strata::gemma4::gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = rusting_strata::gemma4::forward::Gemma4Model::new(g)?;
    let eos = tok.eos_ids();
    let mut results = Vec::with_capacity(pp.len());
    for &n in pp {
        let ids = prose(&tok, n)?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            let logits = m.prefill(&ids);
            p.push(n as f64 / t.elapsed().as_secs_f64());
            let t = Instant::now();
            let k = decode_greedy_big(&mut |t| m.step(t), logits, &eos, tg);
            d.push(k as f64 / t.elapsed().as_secs_f64());
        }
        let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
        println!(
            "pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s",
            prefill.text(),
            decode_stat.text()
        );
        results.push(BenchResult {
            pp: n,
            prefill,
            decode: decode_stat,
            bytes_per_token: 0,
            decode_median: 0.0,
        });
    }
    let expert = big_expert_stats(m.cfg.n_layer, m.cfg.n_expert);
    let backend = rusting_strata::deepseek::mat::dev_info().map_or("cpu", |i| i.0);
    let meta = BenchMeta {
        backend,
        backend_arg: engine.backend.as_deref(),
        device: if backend == "cpu" {
            &[]
        } else {
            &engine.device
        },
        model,
        ctx: engine.ctx,
        // The chunk bench_sample applied through STRATA_G4_CHUNK, not the old token-at-a-time placeholder.
        chunk: gemma_bench_chunk(std::env::var("STRATA_G4_CHUNK").ok().as_deref()),
        kv: &engine.kv,
        mtp: 0,
        tg,
        reps,
    };
    write_bench_json(json_out, &meta, &results, expert.as_ref())
}

/// The Gemma 4 prefill chunk used by this process; 256 is the engine's default.
pub(crate) fn gemma_bench_chunk(v: Option<&str>) -> usize {
    v.and_then(|s| s.parse().ok()).unwrap_or(256)
}

/// `strata bench` for Inkling 2 (uses GPU argmax decode, plus `--draft-model` DSpark / `--spec-type` context lookup).
pub(crate) fn bench_inkling2(
    g: &Gguf,
    model: &Path,
    pp: &[usize],
    tg: usize,
    reps: usize,
    json_out: Option<PathBuf>,
    engine: &mut Engine,
) -> anyhow::Result<()> {
    // The same defaults `chat`, `generate` and `serve` set: without them the plain weights spread over both cards,
    // `Device::new` refuses the second one and the whole benchmark runs the host path (about a fifth of the speed).
    rusting_strata::inkling2::chat::gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let max_ctx = engine
        .ctx
        .max(pp.iter().copied().max().unwrap_or(0) + tg + 64);
    let opts = rusting_strata::inkling2::chat::Inkling2Opts {
        max_ctx,
        draft_model: engine.draft_model.clone(),
        ngram_cfg: engine.ngram_config()?,
        ..Default::default()
    };
    let mut m = opts.build_model(g, &tok)?;
    let eos = tok.eos_ids();
    let mut results = Vec::with_capacity(pp.len());
    for &n in pp {
        let ids = prose(&tok, n)?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            let logits = m.prefill(&ids);
            p.push(n as f64 / t.elapsed().as_secs_f64());
            let t = Instant::now();
            let mut next = ops::argmax(&logits) as u32;
            let mut pending = std::collections::VecDeque::<u32>::new();
            let mut k = 0;
            for i in 0..tg {
                if eos.contains(&next) {
                    break;
                }
                k += 1;
                if i + 1 < tg {
                    if let Some(t) = pending.pop_front() {
                        next = t;
                    } else if m.has_spec() {
                        let rem = tg - (i + 1);
                        pending.extend(m.spec_step_argmax(next, rem, &eos));
                        next = pending.pop_front().unwrap();
                    } else {
                        next = m.step_argmax(next);
                    }
                }
            }
            d.push(k as f64 / t.elapsed().as_secs_f64());
        }
        let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
        println!(
            "pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s",
            prefill.text(),
            decode_stat.text()
        );
        results.push(BenchResult {
            pp: n,
            prefill,
            decode: decode_stat,
            bytes_per_token: 0,
            decode_median: 0.0,
        });
    }
    if m.drafts.0 > 0 {
        say!(
            "speculative drafts accepted {}/{} ({:.1}%)",
            m.drafts.1,
            m.drafts.0,
            100.0 * m.drafts.1 as f64 / m.drafts.0 as f64
        );
    }
    let expert = big_expert_stats(m.cfg.n_layer, m.cfg.n_expert);
    let backend = rusting_strata::deepseek::mat::dev_info().map_or("cpu", |i| i.0);
    let meta = BenchMeta {
        backend,
        backend_arg: engine.backend.as_deref(),
        device: if backend == "cpu" {
            &[]
        } else {
            &engine.device
        },
        model,
        ctx: engine.ctx,
        chunk: 1,
        kv: &engine.kv,
        mtp: 0,
        tg,
        reps,
    };
    write_bench_json(json_out, &meta, &results, expert.as_ref())
}

/// `strata bench` for GLM-5.3-Flash (chunked reference forward, GPU matvecs when enabled).
pub(crate) fn bench_glm(
    g: &Gguf,
    model: &Path,
    pp: &[usize],
    tg: usize,
    reps: usize,
    json_out: Option<PathBuf>,
    engine: &mut Engine,
) -> anyhow::Result<()> {
    rusting_strata::glm::gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = rusting_strata::glm::forward::GlmModel::new(g)?;
    let eos = tok.eos_ids();
    let chunk = std::env::var("STRATA_GLM_CHUNK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let mut results = Vec::with_capacity(pp.len());
    for &n in pp {
        let ids = prose(&tok, n)?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            let logits = m.prefill(&ids);
            p.push(n as f64 / t.elapsed().as_secs_f64());
            let t = Instant::now();
            let k = decode_greedy_big(&mut |t| m.step(t), logits, &eos, tg);
            d.push(k as f64 / t.elapsed().as_secs_f64());
        }
        let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
        println!(
            "pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s",
            prefill.text(),
            decode_stat.text()
        );
        results.push(BenchResult {
            pp: n,
            prefill,
            decode: decode_stat,
            bytes_per_token: 0,
            decode_median: 0.0,
        });
    }
    let expert = big_expert_stats(m.cfg.n_layer.saturating_sub(m.cfg.n_dense), m.cfg.n_expert);
    let backend = rusting_strata::deepseek::mat::dev_info().map_or("cpu", |i| i.0);
    let meta = BenchMeta {
        backend,
        backend_arg: engine.backend.as_deref(),
        device: if backend == "cpu" {
            &[]
        } else {
            &engine.device
        },
        model,
        ctx: engine.ctx,
        chunk,
        kv: &engine.kv,
        mtp: 0,
        tg,
        reps,
    };
    write_bench_json(json_out, &meta, &results, expert.as_ref())
}

/// Settings shared by the v2 calibration workflow and its `spec` subcommand.
#[derive(Clone, Debug)]
pub(crate) struct CalibSettings {
    pub(crate) model: PathBuf,
    pub(crate) backend: Option<String>,
    pub(crate) device: Vec<usize>,
    pub(crate) vram_margin: Vec<String>,
    pub(crate) kv: String,
    /// (flag, path): an MTP head or a draft model used for every measurement.
    pub(crate) aux: Option<(&'static str, PathBuf)>,
    pub(crate) ctx: usize,
    pub(crate) samples: usize,
    pub(crate) reps: usize,
    pub(crate) warmup: usize,
    pub(crate) pp: Vec<usize>,
    pub(crate) tg: usize,
    pub(crate) chunk_values: Vec<usize>,
    pub(crate) tasks: Vec<String>,
    pub(crate) seed: u64,
    pub(crate) dry_run: bool,
    pub(crate) timeout: u64,
    pub(crate) minutes: u64,
    pub(crate) out: Option<PathBuf>,
    /// Only used by the `spec` subcommand.
    pub(crate) spec_types: Vec<String>,
    pub(crate) draft_max: Vec<usize>,
    pub(crate) ngram_n: Vec<usize>,
    pub(crate) mtp_values: Vec<usize>,
}

impl CalibSettings {
    pub(crate) fn new(model: PathBuf) -> Self {
        Self {
            model,
            backend: None,
            device: vec![0],
            vram_margin: vec!["512".into()],
            kv: "f16".into(),
            aux: None,
            ctx: 4096,
            samples: 24,
            reps: 2,
            warmup: 0,
            pp: vec![128, 512, 2048],
            tg: 64,
            chunk_values: vec![256, 512, 1024, 2048, 4096],
            tasks: vec!["prose".into()],
            seed: 1,
            dry_run: false,
            timeout: 0,
            minutes: 30,
            out: None,
            spec_types: vec![],
            draft_max: vec![],
            ngram_n: vec![],
            mtp_values: vec![],
        }
    }
}

pub(crate) fn calib_work_dir() -> anyhow::Result<PathBuf> {
    let d = rusting_strata::expert_cache::cache_dir().join("calibrate");
    std::fs::create_dir_all(&d)?;
    Ok(d)
}

pub(crate) static CALIB_SEQ: AtomicUsize = AtomicUsize::new(0);

/// A short, fixed coding corpus for the built-in `coding` task. The prose paragraph routes few experts; real code
/// repeats punctuation and identifiers, which changes both n-gram acceptance and the prefill cost.
pub(crate) const CALIB_CODE: &str = r#"fn parse_config(path: &str) -> Result<Config, Error> {
    let text = std::fs::read_to_string(path)?;
    let mut config = Config::default();
    for (line_no, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let mut parts = line.splitn(2, '=');
        let key = parts.next().unwrap().trim();
        let value = parts.next().ok_or(Error::Syntax(line_no))?.trim();
        match key {
            "threads" => config.threads = value.parse()?,
            "chunk" => config.chunk = value.parse()?,
            "kv" => config.kv = value.to_string(),
            _ => return Err(Error::UnknownKey(line_no)),
        }
    }
    Ok(config)
}
"#;

/// Resolve a task label to a prompt file. `None` means the built-in prose (no `--prompt-file`).
pub(crate) fn calib_prompt(task: &str, dir: &Path) -> anyhow::Result<Option<PathBuf>> {
    match task {
        "prose" => Ok(None),
        "coding" => {
            let p = dir.join("task-coding.txt");
            std::fs::write(&p, CALIB_CODE)?;
            Ok(Some(p))
        }
        t if t.starts_with("user:") => {
            let p = PathBuf::from(&t[5..]);
            anyhow::ensure!(
                p.is_file(),
                "task prompt file {} does not exist",
                p.display()
            );
            Ok(Some(p))
        }
        other => anyhow::bail!("unknown task {other:?} (expected prose, coding or user:PATH)"),
    }
}

pub(crate) struct BenchSample {
    pub(crate) measurements: Vec<Measurement>,
    pub(crate) backend: String,
}

pub(crate) struct CappedOutput {
    pub(crate) success: bool,
    pub(crate) stdout: String,
    pub(crate) stderr: String,
}

/// Run a child with a time limit. Output goes to files rather than pipes: polling a piped child without draining
/// it can deadlock once the pipe fills, and a bench failure prints a stack trace and a usage block.
pub(crate) fn run_capped(
    mut c: Command,
    secs: u64,
    dir: &Path,
    id: usize,
) -> anyhow::Result<CappedOutput> {
    let out = dir.join(format!("calib-{id}-out.txt"));
    let err = dir.join(format!("calib-{id}-err.txt"));
    c.stdout(Stdio::from(std::fs::File::create(&out)?))
        .stderr(Stdio::from(std::fs::File::create(&err)?));
    let mut child = c.spawn()?;
    if secs > 0 {
        let deadline = Instant::now() + Duration::from_secs(secs);
        loop {
            if child.try_wait()?.is_some() {
                break;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait(); // reap the child before returning the error
                let _ = std::fs::remove_file(&out);
                let _ = std::fs::remove_file(&err);
                anyhow::bail!("sample timed out after {secs}s");
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    let status = child.wait()?;
    let stdout = std::fs::read_to_string(&out).unwrap_or_default();
    let stderr = std::fs::read_to_string(&err).unwrap_or_default();
    let _ = std::fs::remove_file(&out);
    let _ = std::fs::remove_file(&err);
    Ok(CappedOutput {
        success: status.success(),
        stdout,
        stderr,
    })
}

/// Draft counts are in the main engine's bench JSON; the arch-specific benchners print them. Accept both.
pub(crate) fn parse_drafts(v: &serde_json::Value, stdout: &str) -> (usize, usize) {
    let made = v["drafts"]["made"].as_u64();
    let accepted = v["drafts"]["accepted"].as_u64();
    if let (Some(a), Some(b)) = (made, accepted) {
        return (a as usize, b as usize);
    }
    if let Some(pos) = stdout.find("drafts accepted ") {
        let rest = &stdout[pos + "drafts accepted ".len()..];
        if let Some(tok) = rest.split_whitespace().next() {
            let mut it = tok.split('/');
            if let (Some(a), Some(b)) = (it.next(), it.next()) {
                if let (Ok(accepted), Ok(made)) = (a.parse::<usize>(), b.parse::<usize>()) {
                    return (made, accepted);
                }
            }
        }
    }
    (0, 0)
}

/// One measurement sample: run `bench` as a child process with the candidate knobs applied, then read its JSON.
/// Using the public bench command as the measurement channel is what makes calibration work with every architecture:
/// there is one code path that times a prompt and a decode, and calibration never duplicates it.
pub(crate) fn bench_sample(
    s: &CalibSettings,
    knobs: &Knobs,
    task: &str,
    pps: &[usize],
) -> anyhow::Result<BenchSample> {
    let dir = calib_work_dir()?;
    let id = CALIB_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let json = dir.join(format!("bench-{}-{id}.json", std::process::id()));
    let prompt = calib_prompt(task, &dir)?;
    let exe = std::env::current_exe().context("finding this executable")?;
    let chunk = knobs.i("chunk").unwrap_or(4096);
    let short = knobs.i("short").unwrap_or(32);
    // In a spec sweep the mtp knob holds an index into --mtp; in the main search it is the value itself.
    let mtp = if s.mtp_values.is_empty() {
        knobs.i("mtp").unwrap_or(0)
    } else {
        s.mtp_values[knobs.i("mtp").unwrap_or(0).min(s.mtp_values.len() - 1)]
    };

    let build = |reps: usize| {
        let mut c = Command::new(&exe);
        c.arg("bench")
            .arg("--model")
            .arg(&s.model)
            .arg("--gpu")
            .arg("--pp")
            .arg(
                pps.iter()
                    .map(|n| n.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
            )
            .arg("--tg")
            .arg(s.tg.to_string())
            .arg("--reps")
            .arg(reps.to_string())
            .arg("--ctx")
            .arg(s.ctx.to_string())
            .arg("--kv")
            .arg(&s.kv)
            .arg("--chunk")
            .arg(chunk.to_string())
            .arg("--mtp")
            .arg(mtp.to_string())
            .arg("--short")
            .arg(short.to_string())
            .arg("--device")
            .arg(
                s.device
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
            )
            .arg("--json-out")
            .arg(&json);
        if let Some(b) = &s.backend {
            c.arg("--backend").arg(b);
        }
        if let Some((flag, p)) = &s.aux {
            c.arg(flag).arg(p);
        }
        if let Some(p) = &prompt {
            c.arg("--prompt-file").arg(p);
        }
        if !s.vram_margin.is_empty() {
            c.arg("--vram-margin").arg(s.vram_margin.join(","));
        }
        // The architectures outside the main engine read their chunk from the environment at prefill time.
        c.env("STRATA_DS_CHUNK", chunk.to_string());
        c.env("STRATA_GLM_CHUNK", chunk.to_string());
        c.env("STRATA_G4_CHUNK", chunk.to_string());
        if !s.spec_types.is_empty() {
            let ti = knobs
                .i("spec_type")
                .unwrap_or(0)
                .min(s.spec_types.len() - 1);
            let di = knobs.i("draft_max").unwrap_or(0).min(s.draft_max.len() - 1);
            let ni = knobs.i("ngram_n").unwrap_or(0).min(s.ngram_n.len() - 1);
            c.arg("--spec-type").arg(s.spec_types[ti].clone());
            c.arg("--spec-draft-n-max").arg(s.draft_max[di].to_string());
            c.arg("--spec-ngram-size-n").arg(s.ngram_n[ni].to_string());
        }
        c
    };
    if s.warmup > 0 {
        let _ = run_capped(build(1), s.timeout, &dir, id)?;
    }
    let out = run_capped(build(s.reps), s.timeout, &dir, id + 1)?;
    if !out.success {
        let _ = std::fs::remove_file(&json);
        anyhow::bail!("bench failed: {}{}", out.stdout, out.stderr);
    }
    let text =
        std::fs::read_to_string(&json).with_context(|| format!("reading {}", json.display()))?;
    let v: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            let _ = std::fs::remove_file(&json);
            return Err(e.into());
        }
    };
    if v["schema"] != "strata.bench.v1" {
        let _ = std::fs::remove_file(&json);
        anyhow::bail!("bench wrote an unexpected schema");
    }
    let rows = v["results"]
        .as_array()
        .context("bench JSON has no results")?;
    let (made, accepted) = parse_drafts(&v, &out.stdout);
    let mut ms = Vec::with_capacity(pps.len());
    for &pp in pps {
        let r = rows
            .iter()
            .find(|r| r["pp"].as_u64() == Some(pp as u64))
            .with_context(|| format!("bench JSON has no pp {pp}"))?;
        let rate = |key: &str| -> anyhow::Result<f64> {
            r[key]["mean"]
                .as_f64()
                .with_context(|| format!("bench JSON pp {pp} has no {key}.mean"))
        };
        ms.push(Measurement {
            prefill_tok_s: rate("prefill_tok_s")?,
            decode_tok_s: rate("decode_tok_s")?,
            drafts_offered: made,
            drafts_accepted: accepted,
        });
    }
    let _ = std::fs::remove_file(&json);
    Ok(BenchSample {
        measurements: ms,
        backend: v["backend"].as_str().unwrap_or("cuda").to_string(),
    })
}

/// Group workloads by task, keeping their order, so one sample can benchmark several prompt depths of a corpus in a
/// single child process while different corpora use different `--prompt-file`s.
pub(crate) fn workload_groups(ws: &[Workload]) -> Vec<(String, Vec<(usize, Workload)>)> {
    let mut out: Vec<(String, Vec<(usize, Workload)>)> = Vec::new();
    for (i, w) in ws.iter().enumerate() {
        if let Some(g) = out.iter_mut().find(|g| g.0 == w.task) {
            g.1.push((i, w.clone()));
        } else {
            out.push((w.task.clone(), vec![(i, w.clone())]));
        }
    }
    out
}

pub(crate) fn measure_fn<'a>(
    s: &'a CalibSettings,
    backend: &'a RefCell<String>,
) -> impl FnMut(&Knobs, &[Workload]) -> anyhow::Result<Vec<Measurement>> + 'a {
    move |knobs, ws| {
        let mut out: Vec<(usize, Measurement)> = Vec::with_capacity(ws.len());
        for (task, group) in workload_groups(ws) {
            let pps: Vec<usize> = group.iter().map(|(_, w)| w.pp).collect();
            let sample = bench_sample(s, knobs, &task, &pps)?;
            if backend.borrow().is_empty() {
                *backend.borrow_mut() = sample.backend.clone();
            }
            for ((i, _), m) in group.into_iter().zip(sample.measurements) {
                out.push((i, m));
            }
        }
        // Restore the caller's workload order: the JSON report indexes both arrays by the same position.
        out.sort_by_key(|(i, _)| *i);
        Ok(out.into_iter().map(|(_, m)| m).collect())
    }
}

/// A failed baseline (typically OOM at the default chunk) must not abort the run: the search can still find a
/// working point. Returning no baseline makes `search` use its neutral fallback for scoring.
pub(crate) fn baseline_samples(r: anyhow::Result<Vec<Measurement>>) -> (Vec<Measurement>, bool) {
    match r {
        Ok(v) => (v, true),
        Err(_) => (vec![], false),
    }
}

/// Whether the model has a draft head: an MTP head in the file, a DFlash/EAGLE3 head, or an auxiliary draft.
pub(crate) fn model_has_mtp(g: &Gguf, aux: bool) -> bool {
    if aux {
        return true;
    }
    let arch = g
        .get("general.architecture")
        .ok()
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let nextn = g
        .get(&format!("{arch}.nextn_predict_layers"))
        .ok()
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    nextn > 0
        || g.meta
            .keys()
            .any(|k| k.starts_with("dflash.") || k.starts_with("eagle3."))
}

/// The chunk a user gets without a calibration file. `None`: the engine prefills one token at a time and reads no
/// chunk at all, so there is no chunk to search and none to write.
pub(crate) fn arch_default_chunk(arch: &str) -> Option<usize> {
    if arch == "gemma4" {
        Some(256)
    } else if arch == "glm5-next" {
        Some(512)
    } else if arch == rusting_strata::hy4::ARCH
        || arch == rusting_strata::kolibri::ARCH
        || arch == rusting_strata::gigachat4::ARCH
    {
        Some(1024)
    } else if rusting_strata::inkling2::is_arch(arch) {
        Some(256)
    }
    // its GPU prefill clamps to 256
    else if arch == "deepseek41" {
        None
    } else {
        Some(4096)
    }
}

/// The search space. Context and KV format are deliberately absent: they are memory choices the user makes, not
/// speed knobs to be silently changed by a calibration. An own-arch model only has its chunk (read from the
/// environment at prefill time); main-engine models also have MTP drafts and the short-prompt threshold.
pub(crate) fn build_space(arch: &str, s: &CalibSettings, has_mtp: bool) -> Vec<KnobSpec> {
    let own = rusting_strata::config::OWN_ARCHS.contains(&arch);
    let mut space = Vec::new();
    if let Some(default_chunk) = arch_default_chunk(arch) {
        // A chunk larger than the context cannot be used: drop it instead of spending samples on guaranteed failures.
        let mut chunks: Vec<f64> = s
            .chunk_values
            .iter()
            .map(|n| *n as f64)
            .filter(|&c| c <= s.ctx as f64)
            .collect();
        // Inkling 2 clamps its GPU chunk to 256: larger values measure the same point under another label.
        if rusting_strata::inkling2::is_arch(arch) {
            chunks.retain(|&c| c <= 256.0);
        }
        // The engine's own default must be in the space; otherwise the baseline would be a point nobody searches.
        if default_chunk <= s.ctx && !chunks.contains(&(default_chunk as f64)) {
            chunks.push(default_chunk as f64);
        }
        if chunks.is_empty() {
            chunks.push(s.ctx.min(default_chunk) as f64);
        }
        chunks.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        space.push(KnobSpec::new("chunk", chunks, false));
    }
    if !own {
        let mtp: Vec<f64> = if has_mtp {
            vec![0.0, 1.0, 2.0, 4.0]
        } else {
            vec![0.0]
        };
        // `short` skips chunked prefill for prompts shorter than the threshold. The old 16/32/64/128 candidates
        // never crossed a workload depth (128/512/2048), so every candidate measured the same timings. One
        // threshold just above each --pp depth flips exactly that depth into the short path; 32 is the default.
        let mut short: Vec<f64> = vec![32.0];
        short.extend(s.pp.iter().map(|&pp| pp.saturating_add(1) as f64));
        short.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        short.dedup();
        debug_assert!(short.contains(&32.0));
        space.push(KnobSpec::new("mtp", mtp, false));
        space.push(KnobSpec::new("short", short, false));
    }
    space
}

/// A prompt plus its reply must fit the context the measurement will run at; the old calibrate checked this and the
/// diagnostic is much more useful than a run of failed samples ending in "no successful measurement".
pub(crate) fn check_workload_ctx(s: &CalibSettings) -> anyhow::Result<()> {
    for &pp in &s.pp {
        anyhow::ensure!(
            pp + s.tg <= s.ctx,
            "--pp {pp} + --tg {} exceeds --ctx {}; raise --ctx or shorten the workload",
            s.tg,
            s.ctx
        );
    }
    Ok(())
}

/// The baseline must be what a user runs today without a calibration file: the engine's own chunk (4096 for the
/// main engine, 256/512/1024 for Gemma 4/GLM/Hy4 and Kolibri, 256 for Inkling 2, none for DeepSeek), short 32, the physical
/// core count (left to the engine's own default), and no drafts. Not the first point of the search space.
pub(crate) fn baseline_knobs(space: &[KnobSpec], arch: &str) -> Knobs {
    let mut k = Knobs::default();
    let default_chunk = arch_default_chunk(arch).unwrap_or(4096) as f64;
    for s in space {
        let v = match s.name.as_str() {
            "chunk" => default_chunk,
            "short" => 32.0,
            "mtp" => 0.0,
            _ => s.values.first().copied().unwrap_or(0.0),
        };
        k.set(
            &s.name,
            if s.values.contains(&v) {
                v
            } else {
                s.values[0]
            },
        );
    }
    k
}

/// The backend a run will look up: the one the bench child really opened, not the `--backend` request. Without a
/// request CUDA falls back to Vulkan on some machines; writing under "cuda" would make every run miss the file.
/// The request is only a fallback when nothing was measured.
pub(crate) fn calib_backend_name(s: &CalibSettings, measured: &RefCell<String>) -> String {
    let real = measured.borrow().clone();
    if real.is_empty() {
        s.backend.clone().unwrap_or_else(|| "cuda".into())
    } else {
        real
    }
}

/// The physical device the search measured on, for the v1 `gpu` compatibility check.
pub(crate) fn calib_gpu_name(s: &CalibSettings, backend_name: &str) -> String {
    s.device
        .first()
        .and_then(|&d| backend::open(Some(backend_name), d).ok())
        .map(|b| b.device().to_string())
        .unwrap_or_default()
}

pub(crate) fn write_report(
    s: &CalibSettings,
    result: &calibrate::SearchResult,
) -> anyhow::Result<()> {
    if let Some(out) = &s.out {
        std::fs::create_dir_all(out)?;
        let stem = s
            .model
            .file_stem()
            .and_then(|x| x.to_str())
            .unwrap_or("model");
        let report = out.join(format!("strata-{stem}-calib-report.json"));
        std::fs::write(&report, serde_json::to_string_pretty(result)?)?;
        say!("full benchmark report: {}", report.display());
    }
    Ok(())
}

/// The v2 search does not measure a layer split, so a stale v1 `split` must not survive into the file it rewrites.
pub(crate) fn drop_split(v: &mut serde_json::Value) {
    if let Some(o) = v.as_object_mut() {
        o.remove("split");
    }
}

/// An engine with no tunable knobs (DeepSeek reads no chunk) still gets a file: later runs stop warning and a later
/// `calibrate spec` has somewhere to put its result. Only identity and measured rates are recorded; a stale chunk
/// left by an older file of this name must not survive.
pub(crate) fn write_knobless_calibration(
    s: &CalibSettings,
    baseline: &[Measurement],
    workloads: &[Workload],
    arch: &str,
    backend: &str,
    gpu: &str,
) -> anyhow::Result<PathBuf> {
    let path = calibration_path(&s.model, backend, &s.device);
    std::fs::create_dir_all(path.parent().unwrap())?;
    let mut v: serde_json::Value = std::fs::read(&path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    drop_split(&mut v);
    let first = baseline
        .iter()
        .find(|m| m.valid())
        .cloned()
        .unwrap_or_default();
    v["schema"] = json!(2);
    v["arch"] = json!(arch);
    v["gpu"] = json!(gpu);
    v["bytes"] = json!(std::fs::metadata(&s.model)?.len());
    v["measured"] = json!({
        "prefill_tok_s": round1(first.prefill_tok_s),
        "decode_tok_s": round1(first.decode_tok_s),
    });
    v["workloads"] = serde_json::to_value(workloads)?;
    if let Some(o) = v.as_object_mut() {
        for k in ["chunk", "mtp", "short", "best", "search"] {
            o.remove(k);
        }
    }
    std::fs::write(&path, serde_json::to_string_pretty(&v)?)?;
    Ok(path)
}

pub(crate) fn write_calibration(
    s: &CalibSettings,
    result: &calibrate::SearchResult,
    workloads: &[Workload],
    arch: &str,
    backend: &str,
    gpu: &str,
) -> anyhow::Result<PathBuf> {
    let path = calibration_path(&s.model, backend, &s.device);
    std::fs::create_dir_all(path.parent().unwrap())?;
    let mut v: serde_json::Value = std::fs::read(&path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    drop_split(&mut v);
    let best = &result.best;
    let first = best.measurements.first().cloned().unwrap_or_default();
    v["schema"] = json!(2);
    v["arch"] = json!(arch);
    v["chunk"] = json!(best.knobs.i("chunk").unwrap_or(4096));
    v["mtp"] = json!(best.knobs.i("mtp").unwrap_or(0));
    v["short"] = json!(best.knobs.i("short").unwrap_or(32));
    v["ctx"] = json!(s.ctx); // the context the measurement ran at; never a recommendation to apply later
    v["gpu"] = json!(gpu);
    v["bytes"] = json!(std::fs::metadata(&s.model)?.len());
    v["measured"] = json!({
        "prefill_tok_s": round1(first.prefill_tok_s),
        "decode_tok_s": round1(first.decode_tok_s),
    });
    v["best"] = serde_json::to_value(&best.knobs)?;
    v["search"] = json!({
        "samples_used": result.samples_used,
        "score": round1(result.best.score * 1000.0) / 1000.0,
        "stop_reason": result.stop_reason,
        "elapsed_ms": result.elapsed_ms,
        "seed": result.seed,
    });
    v["workloads"] = serde_json::to_value(workloads)?;
    if let Some(a) = &s.aux {
        if let Some(name) = a.1.file_name() {
            v["aux"] = name.to_string_lossy().into();
        }
    }
    std::fs::write(&path, serde_json::to_string_pretty(&v)?)?;
    write_report(s, result)?;
    Ok(path)
}

/// Pure merge used by a spec sweep: it must not replace the engine knobs measured by a previous run.
pub(crate) fn merge_spec_calibration(
    mut old: serde_json::Value,
    spec: &serde_json::Value,
    arch: &str,
    gpu: &str,
    bytes: u64,
) -> serde_json::Value {
    old["schema"] = json!(2);
    old["arch"] = json!(arch);
    old["gpu"] = json!(gpu);
    old["bytes"] = json!(bytes);
    old["spec"] = spec.clone();
    old
}

/// A spec sweep only adds its `spec` section: it must not replace the engine knobs measured by a previous run.
pub(crate) fn write_spec_calibration(
    s: &CalibSettings,
    result: &calibrate::SearchResult,
    arch: &str,
    backend: &str,
    gpu: &str,
    spec: &serde_json::Value,
) -> anyhow::Result<PathBuf> {
    let path = calibration_path(&s.model, backend, &s.device);
    std::fs::create_dir_all(path.parent().unwrap())?;
    let old: serde_json::Value = std::fs::read(&path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    let mut v = merge_spec_calibration(old, spec, arch, gpu, std::fs::metadata(&s.model)?.len());
    v["spec_search"] = json!({"samples_used": result.samples_used,
                              "score": round1(result.best.score * 1000.0) / 1000.0,
                              "stop_reason": result.stop_reason, "seed": result.seed});
    std::fs::write(&path, serde_json::to_string_pretty(&v)?)?;
    write_report(s, result)?;
    Ok(path)
}

/// The universal calibration workflow. Every supported architecture goes through here; the measurement is delegated
/// to `bench`, so there is no arch-specific timing code to keep in sync.
pub(crate) fn calibrate_v2(s: &CalibSettings) -> anyhow::Result<()> {
    backend::check_devices(s.backend.as_deref(), &s.device)?; // before the GGUF is read: a bad --device fails here
    check_workload_ctx(s)?;
    let g = Gguf::open(&s.model)?;
    let arch = g
        .get("general.architecture")
        .ok()
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let has_mtp = model_has_mtp(&g, s.aux.is_some());
    let space = build_space(&arch, s, has_mtp);
    let tasks: Vec<String> = if s.tasks.is_empty() {
        vec!["prose".into()]
    } else {
        s.tasks.clone()
    };
    let workloads: Vec<Workload> = tasks
        .iter()
        .flat_map(|task| s.pp.iter().map(move |&pp| Workload::new(pp, s.tg, task)))
        .collect();
    say!(
        "calibrate {arch}: {} workloads, {}-sample budget, scoring prefill and decode equally",
        workloads.len(),
        s.samples
    );
    for w in &workloads {
        say!("  {}", w.label());
    }
    say!(
        "knobs: {}",
        space
            .iter()
            .map(|k| format!(
                "{}=[{}]",
                k.name,
                k.values
                    .iter()
                    .map(|v| format!("{v:.0}"))
                    .collect::<Vec<_>>()
                    .join(",")
            ))
            .collect::<Vec<_>>()
            .join("  ")
    );
    say!(
        "baseline (current defaults): {}",
        baseline_knobs(&space, &arch).label()
    );
    if s.dry_run {
        say!("dry run: no measurements taken");
        return Ok(());
    }

    let backend = RefCell::new(String::new());
    let mut measure = measure_fn(s, &backend);
    let base_knobs = baseline_knobs(&space, &arch);
    say!("baseline (current defaults): {}", base_knobs.label());
    let t0 = std::time::Instant::now();
    let (baseline, ok) = baseline_samples(measure(&base_knobs, &workloads));
    let each = t0.elapsed().as_secs_f64();
    let limit = if s.minutes > 0 {
        format!(", stopping after {} min (--minutes)", s.minutes)
    } else {
        String::new()
    };
    say!(
        "baseline took {each:.0} s; up to {} more samples of about that, {:.0} min{limit}",
        s.samples,
        each * s.samples as f64 / 60.0
    );
    if !ok {
        say!(
            "warning: baseline failed (e.g. OOM at the default chunk); searching from a neutral reference"
        );
    }
    let backend_name = calib_backend_name(s, &backend);
    let gpu = calib_gpu_name(s, &backend_name);
    if space.is_empty() {
        let path =
            write_knobless_calibration(s, &baseline, &workloads, &arch, &backend_name, &gpu)?;
        say!("{arch}: this engine reads no chunk, MTP count or short threshold; nothing to tune");
        say!("written to {}", path.display());
        return Ok(());
    }
    let cfg = SearchConfig {
        samples: s.samples,
        coarse: (s.samples / 3).min(8),
        starts: 3,
        patience: 2,
        seed: s.seed,
        deadline: (s.minutes > 0)
            .then(|| std::time::Instant::now() + std::time::Duration::from_secs(s.minutes * 60)),
    };
    let result = calibrate::search(
        &space,
        &workloads,
        &cfg,
        &Objective::balanced(),
        &base_knobs,
        baseline,
        &mut measure,
    )?;
    anyhow::ensure!(
        result.best.error.is_none(),
        "no successful measurement; calibration not written"
    );
    // The baseline competes at score calibrate::MIN_GAIN, so this only happens when the baseline measurement itself failed. Never
    // write a setting that cannot be shown to beat the defaults.
    if result.best.score < 1.0 {
        say!(
            "best score {:.3} is below today's defaults; keeping the defaults and not writing a calibration",
            result.best.score
        );
        return Ok(());
    }
    say!(
        "best {}: score {:.3} vs baseline ({:.1} samples, {}, {:.1}s)",
        result.best.knobs.label(),
        result.best.score,
        result.samples_used,
        result.stop_reason,
        result.elapsed_ms as f64 / 1000.0
    );
    let path = write_calibration(s, &result, &workloads, &arch, &backend_name, &gpu)?;
    println!(
        "{}\nwritten to {}",
        serde_json::to_string_pretty(&serde_json::from_str::<serde_json::Value>(
            &std::fs::read_to_string(&path)?
        )?)?,
        path.display()
    );
    // `--preset`: the tuned values go into it, where later runs read them as flags.
    if let Some((preset, _)) = PRESET.get() {
        let k = &result.best.knobs;
        let set: Vec<(&str, String)> = ["chunk", "mtp", "short"]
            .into_iter()
            .filter_map(|n| Some((n, k.i(n)?.to_string())))
            .collect();
        std::fs::write(
            preset,
            set_preset_keys(&std::fs::read_to_string(preset)?, &set),
        )?;
        say!(
            "written to {}: {}",
            preset.display(),
            set.iter()
                .map(|(k, v)| format!("{k} = {v}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    Ok(())
}

/// Every spec knob is stored as an index into the flag's value list: the search only sees small contiguous ranges
/// and `bench_sample` can index the list directly.
pub(crate) fn spec_space(s: &CalibSettings) -> Vec<KnobSpec> {
    vec![
        KnobSpec::new(
            "spec_type",
            (0..s.spec_types.len()).map(|i| i as f64),
            false,
        ),
        KnobSpec::new("draft_max", (0..s.draft_max.len()).map(|i| i as f64), false),
        KnobSpec::new("ngram_n", (0..s.ngram_n.len()).map(|i| i as f64), false),
        KnobSpec::new("mtp", (0..s.mtp_values.len()).map(|i| i as f64), false),
    ]
}

/// The baseline can only be the current defaults if those defaults are in the candidate lists.
pub(crate) fn ensure_spec_defaults(s: &mut CalibSettings) {
    if !s.spec_types.iter().any(|t| t == "none") {
        s.spec_types.push("none".into());
    }
    if !s.draft_max.contains(&16) {
        s.draft_max.push(16);
    }
    if !s.ngram_n.contains(&12) {
        s.ngram_n.push(12);
    }
    if !s.mtp_values.contains(&0) {
        s.mtp_values.push(0);
    }
}

/// The spec settings a user gets without a calibration file, expressed as indices into the --lists.
pub(crate) fn spec_baseline(s: &CalibSettings) -> Knobs {
    let mut k = Knobs::default();
    k.set(
        "spec_type",
        s.spec_types.iter().position(|t| t == "none").unwrap_or(0) as f64,
    );
    k.set(
        "draft_max",
        s.draft_max.iter().position(|&n| n == 16).unwrap_or(0) as f64,
    );
    k.set(
        "ngram_n",
        s.ngram_n.iter().position(|&n| n == 12).unwrap_or(0) as f64,
    );
    k.set(
        "mtp",
        s.mtp_values.iter().position(|&n| n == 0).unwrap_or(0) as f64,
    );
    k
}

/// The `spec` subcommand: one task-specific sweep of speculative settings, written under `spec` in the calibration
/// file. It uses the same budgeted search, with each task as its own workload so acceptance can differ by corpus.
pub(crate) fn calibrate_spec(s: &CalibSettings) -> anyhow::Result<()> {
    backend::check_devices(s.backend.as_deref(), &s.device)?;
    check_workload_ctx(s)?;
    let g = Gguf::open(&s.model)?;
    let arch = g
        .get("general.architecture")
        .ok()
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let space = spec_space(s);
    let workloads: Vec<Workload> = s
        .tasks
        .iter()
        .map(|t| Workload::new(s.pp[0], s.tg, t))
        .collect();
    say!(
        "spec sweep {arch}: {} tasks x {} types x {} drafts x {} n-grams x {} mtp",
        workloads.len(),
        s.spec_types.len(),
        s.draft_max.len(),
        s.ngram_n.len(),
        s.mtp_values.len()
    );
    if s.dry_run {
        say!("dry run: no measurements taken");
        return Ok(());
    }
    let backend = RefCell::new(String::new());
    let mut measure = measure_fn(s, &backend);
    let base = spec_baseline(s);
    let (baseline, ok) = baseline_samples(measure(&base, &workloads));
    if !ok {
        say!("warning: baseline failed; searching from a neutral reference");
    }
    say!("baseline (current defaults): {}", base.label());
    let cfg = SearchConfig {
        samples: s.samples,
        coarse: (s.samples / 3).min(8),
        starts: 3,
        patience: 2,
        seed: s.seed,
        deadline: (s.minutes > 0)
            .then(|| std::time::Instant::now() + std::time::Duration::from_secs(s.minutes * 60)),
    };
    let result = calibrate::search(
        &space,
        &workloads,
        &cfg,
        &Objective::balanced(),
        &base,
        baseline,
        &mut measure,
    )?;
    anyhow::ensure!(
        result.best.error.is_none(),
        "no successful spec measurement; calibration not written"
    );
    if result.best.score < 1.0 {
        say!(
            "best spec score {:.3} is below today's defaults; keeping the defaults and not writing a spec section",
            result.best.score
        );
        return Ok(());
    }
    let idx = |name: &str, len: usize| {
        result
            .best
            .knobs
            .i(name)
            .unwrap_or(0)
            .min(len.saturating_sub(1))
    };
    let mut spec = serde_json::Map::new();
    for (i, w) in workloads.iter().enumerate() {
        let m = result.best.measurements.get(i).cloned().unwrap_or_default();
        let share = if m.drafts_offered > 0 {
            round1(10000.0 * m.drafts_accepted as f64 / m.drafts_offered as f64) / 100.0
        } else {
            0.0
        };
        spec.insert(
            w.task.clone(),
            json!({
                "spec_type": s.spec_types[idx("spec_type", s.spec_types.len())],
                "draft_max": s.draft_max[idx("draft_max", s.draft_max.len())],
                "ngram_n": s.ngram_n[idx("ngram_n", s.ngram_n.len())],
                "mtp": s.mtp_values[idx("mtp", s.mtp_values.len())],
                "decode_tok_s": round1(m.decode_tok_s),
                "acceptance_pct": share,
            }),
        );
    }
    let backend_name = calib_backend_name(s, &backend);
    let path = write_spec_calibration(
        s,
        &result,
        &arch,
        &backend_name,
        &calib_gpu_name(s, &backend_name),
        &serde_json::Value::Object(spec),
    )?;
    say!("spec sweep written to {}", path.display());
    Ok(())
}

/// Compatibility wrapper used by the chat page's calibrate button and by any code calling the old six-argument
/// function. It maps the previous defaults onto the v2 workflow.
pub(crate) fn calibrate(
    model: &Path,
    aux: Option<&Path>,
    ctx: usize,
    margin: &[usize],
    kind: Option<&str>,
    device: &[usize],
    _split: Option<Vec<f64>>,
) -> anyhow::Result<()> {
    let mut s = CalibSettings::new(model.to_path_buf());
    s.aux = aux.map(|p| ("--draft-model", p.to_path_buf()));
    s.ctx = ctx;
    s.backend = kind.map(str::to_string);
    s.device = device.to_vec();
    s.vram_margin = margin.iter().map(|m| (m >> 20).to_string()).collect();
    s.samples = 12;
    s.pp = vec![512];
    calibrate_v2(&s)
}

/// Which tokens end a DRY match: those whose text has a newline, colon, double quote or asterisk (llama.cpp's
/// default breakers). Built once per model, as decoding the whole vocabulary takes a moment.
pub(crate) fn dry_breakers(tok: &Tokenizer, model: &str) -> std::sync::Arc<Vec<bool>> {
    static CACHE: std::sync::Mutex<Option<(String, std::sync::Arc<Vec<bool>>)>> =
        std::sync::Mutex::new(None);
    let mut c = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((m, b)) = c.as_ref() {
        if m == model {
            return b.clone();
        }
    }
    let b: Vec<bool> = (0..tok.vocab_size() as u32)
        .map(|i| {
            tok.decode(&[i])
                .is_ok_and(|s| s.contains(['\n', ':', '"', '*']))
        })
        .collect();
    let b = std::sync::Arc::new(b);
    *c = Some((model.to_owned(), b.clone()));
    b
}

/// Decoding of up to `n` tokens after `logits`; `emit` gets each new complete piece of text and returns true to stop.
/// When `think_cap` is `Some((start_open, budget))` with `budget > 0`, forces `</think>\n\n` once `out.len() >= budget`
/// while still inside a `<think>` block so the model proceeds directly to the answer.
/// Returns the tokens and whether an end-of-turn token or `emit` stopped it.
pub(crate) fn decode(
    r: &mut Runner,
    tok: &Tokenizer,
    mtp: bool,
    smp: &mut Sampler,
    mut logits: Vec<f32>,
    n: usize,
    think_cap: Option<(bool, usize)>,
    emit: &mut dyn FnMut(&str) -> anyhow::Result<bool>,
) -> anyhow::Result<(Vec<u32>, bool)> {
    let eos = tok.eos_ids();
    // `ahead`: the next token when `spec_step` or `step_greedy` already picked it.
    // `start`: the first token whose text is not emitted yet (the text before it ends on a whole character).
    let (mut out, mut start, mut row, mut ahead, mut stopped) = (Vec::new(), 0, 0, None, false);
    let (mut in_think, budget) = think_cap.unwrap_or((false, 0));
    let (mut saw_close, mut tail) = (false, String::new());
    // With a logit_bias or grammar every token is picked from the logits here: no speculation, no argmax on the GPU.
    let free = smp.limit.is_none();
    'outer: while out.len() < n {
        let next = match ahead.take() {
            Some(t) => t,
            None => smp.pick(&logits)? as u32,
        };
        if eos.contains(&next) {
            stopped = true;
            break;
        }
        let toks = match r {
            Runner::Gpu(g) if free && mtp && g.ngram.is_some() => {
                let (toks, nx, rw) = g.hybrid_spec_step(next, row, smp)?;
                (ahead, row) = (Some(nx), rw);
                toks
            }
            Runner::Gpu(g) if free && mtp => {
                let (toks, nx, rw) = g.spec_step(next, row, smp)?;
                (ahead, row) = (Some(nx), rw);
                toks
            }
            Runner::Distributed(d) if free && mtp && smp.temp <= 0.0 => {
                let (toks, lg) = d.spec_step_greedy(next, &logits)?;
                logits = lg;
                row = 0;
                toks
            }
            Runner::Gpu(g) if free && g.ngram.is_some() => {
                let (toks, nx) = g.ngram_spec_step(next, smp)?;
                ahead = Some(nx);
                toks
            }
            // Greedy without MTP: the argmax on the GPU, so only the token id is copied back, not the logits.
            Runner::Gpu(g) if free && smp.temp <= 0.0 => {
                ahead = Some(g.step_greedy(next)?);
                vec![next]
            }
            Runner::Slot(c) if free && smp.temp <= 0.0 => {
                ahead = Some(c.step(next, false)?.0);
                vec![next]
            }
            _ => {
                logits = r.step(next)?;
                vec![next]
            }
        };
        for t in toks {
            if eos.contains(&t) {
                stopped = true;
                break 'outer;
            }
            if out.len() == n {
                break;
            }
            out.push(t);
            term::decoded(1);
            let s = tok.decode(&out[start..])?;
            if !s.ends_with('\u{fffd}') {
                if budget > 0 && !saw_close {
                    tail.push_str(&s);
                    while tail.len() > 64 {
                        let c = tail.char_indices().nth(1).map_or(tail.len(), |(i, _)| i);
                        tail.drain(..c);
                    }
                    if !in_think && tail.contains("<think>") {
                        in_think = true;
                    }
                    if in_think && tail.contains("</think>") {
                        in_think = false;
                        saw_close = true;
                    }
                }
                if emit(&s)? {
                    stopped = true;
                    break 'outer;
                }
                start = out.len();
            }
        }
        if budget > 0 && in_think && !saw_close && out.len() >= budget && out.len() < n {
            let close_str = if tail.ends_with('\n') {
                "</think>\n\n"
            } else {
                "\n</think>\n\n"
            };
            let mut close_ids = tok.encode(close_str)?;
            close_ids.truncate(n - out.len());
            if !close_ids.is_empty() {
                ahead = None;
                match r {
                    Runner::Gpu(g) => {
                        logits = g.force_tokens(&close_ids, &mut row)?;
                    }
                    Runner::Cpu(..)
                    | Runner::Slot(..)
                    | Runner::Own(..)
                    | Runner::Distributed(..) => {
                        for &ct in &close_ids {
                            logits = r.step(ct)?;
                        }
                    }
                }
                for ct in close_ids {
                    out.push(ct);
                    let s = tok.decode(&out[start..])?;
                    if !s.ends_with('\u{fffd}') {
                        if emit(&s)? {
                            stopped = true;
                            break 'outer;
                        }
                        start = out.len();
                    }
                }
            }
            in_think = false;
            saw_close = true;
        }
    }
    if let Runner::Gpu(g) = r
        && let Some(ng) = g.ngram.as_mut()
    {
        let _ = ng.save_dynamic();
    }
    Ok((out, stopped))
}

/// The answers `interface` asks for, as the arguments of the command to run: the model (a number from `models`, or
/// the last row and then a path to a file or to a folder to list), the mode, GPU or CPU, the context length and, for a server, the
/// address. An empty answer takes the default in brackets.
pub(crate) fn interface_args(
    input: &mut impl BufRead,
    mut models: Vec<(String, PathBuf, u64)>,
) -> anyhow::Result<Vec<String>> {
    let on = term::out();
    let mut ask = |q: &str, default: &str| -> anyhow::Result<String> {
        if default.is_empty() {
            print!("{q}: ");
        } else {
            print!("{q} {}: ", term::paint(on, "2", &format!("[{default}]")));
        }
        std::io::stdout().flush()?;
        let mut line = String::new();
        anyhow::ensure!(input.read_line(&mut line)? > 0, "no answer (end of input)");
        Ok(match line.trim() {
            "" => default.to_string(),
            a => a.to_string(),
        })
    };
    let head = |s: &str| println!("\n{}", term::paint(on, "1", s));
    let row = |k: usize, name: &str, note: &str| {
        println!(
            "  {}  {name}{}",
            term::paint(on, "36", &format!("{k:2}")),
            if note.is_empty() {
                String::new()
            } else {
                format!("  {}", term::paint(on, "2", note))
            }
        )
    };

    let model = loop {
        head("Model");
        let w = models.iter().map(|m| m.0.len()).max().unwrap_or(0);
        for (k, (name, _, bytes)) in models.iter().enumerate() {
            row(
                k + 1,
                &format!("{name:w$}"),
                &format!("{:5.1} GB", *bytes as f64 / 1e9),
            );
        }
        // The last row asks for a path; a path typed in place of a number is taken as well.
        let other = models.len() + 1;
        if !models.is_empty() {
            row(other, "another folder or .gguf file", "");
        }
        let mut a = if models.is_empty() {
            String::new()
        } else {
            ask("number", "1")?
        };
        if let Ok(k) = a.parse::<usize>() {
            if k != other {
                match models.get(k.wrapping_sub(1)) {
                    Some(m) => break m.1.clone(),
                    None => println!("no model {k}"),
                }
                continue;
            }
            a.clear();
        }
        if a.is_empty() {
            a = ask("path to a folder of .gguf files or to one file", "")?;
        }
        if a.is_empty() {
            continue;
        }
        // A path dragged into a Windows console arrives in quotes; a typed `~/` is not expanded by a shell here.
        let a = a.trim_matches(['"', '\'']);
        let p = match (a.strip_prefix("~/"), std::env::var_os("HOME")) {
            (Some(rest), Some(h)) => PathBuf::from(h).join(rest),
            _ => PathBuf::from(a),
        };
        if p.is_file() {
            break p;
        }
        if !p.is_dir() {
            println!("{a}: not a file or a folder");
            continue;
        }
        models = serve::list_models(&p);
        if models.is_empty() {
            println!("{a}: no .gguf files");
        }
    };

    head("Mode");
    for (k, m) in [
        "chat in this terminal",
        "chat page in the browser",
        "API server (OpenAI-compatible)",
        "speed test",
    ]
    .iter()
    .enumerate()
    {
        row(k + 1, m, "");
    }
    let mode = loop {
        match ask("number", "1")?.parse::<usize>() {
            Ok(k @ 1..=4) => break k,
            _ => println!("a number from 1 to 4"),
        }
    };

    head("Settings");
    let gpu = !ask("run on the GPU (y/n)", "y")?
        .to_lowercase()
        .starts_with('n');
    let ctx = loop {
        let a = ask("context length in tokens", "default")?;
        if a == "default" || a.parse::<usize>().is_ok_and(|n| n > 0) {
            break a;
        }
        println!("a number of tokens, such as 8192");
    };
    let addr = if matches!(mode, 2 | 3) {
        ask("address", "127.0.0.1:8080")?
    } else {
        String::new()
    };

    let mut args: Vec<String> = vec![
        ["chat", "serve", "serve", "bench"][mode - 1].into(),
        "--model".into(),
        model.to_string_lossy().into(),
    ];
    if gpu {
        args.push("--gpu".into());
    }
    if ctx != "default" {
        args.extend(["--ctx".into(), ctx]);
    }
    if !addr.is_empty() {
        args.extend(["--addr".into(), addr]);
    }
    if mode == 2 {
        args.push("--open".into());
    }
    Ok(args)
}
