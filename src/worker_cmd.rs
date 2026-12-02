use anyhow::Context;
use rusting_strata::config::ModelConfig;
use rusting_strata::gguf::Gguf;
use rusting_strata::model::Model;
use rusting_strata::net::config::{ClusterConfig, NodeRole};
use rusting_strata::net::cpu_executor::CpuRangeExecutor;
use rusting_strata::net::executor::StageExecutor;
use rusting_strata::net::gpu_executor::GpuRangeExecutor;
use rusting_strata::net::transport::{
    FramedConnection, HandshakeExpect, HelloParams, accept, bind_listener, server_handshake,
};
use rusting_strata::net::worker::{WorkerRuntimeConfig, spawn_worker_with_factory};
use rusting_strata::{backend, say};
use std::path::{Path, PathBuf};

use crate::{
    Engine, load_network_cfg, open_mtp_gguf, physical_cores, set_kv_env_for, vram_margins,
};

pub(crate) fn worker_node_weight(node: &rusting_strata::net::config::NodeConfig) -> f32 {
    if let Some(w) = node.capabilities.gpu_throughput_hint {
        if w.is_finite() && w > 0.0 {
            return w;
        }
    }
    if let Some(w) = node.capabilities.cpu_throughput_hint {
        if w.is_finite() && w > 0.0 {
            return w;
        }
    }
    if node.capabilities.has_gpu { 4.0 } else { 1.0 }
}

pub(crate) fn worker_bootstrap_range(
    cfg: &rusting_strata::net::config::ClusterConfig,
    node_id: &str,
    total_layers: u32,
    ple_layers: &[u32],
    require_rank0_ple: bool,
    local_has_ple_table: bool,
) -> anyhow::Result<rusting_strata::net::protocol::LayerRange> {
    use rusting_strata::net::config::NodeRole;
    use rusting_strata::net::partition::{
        NodePartitionSpec, bootstrap_contiguous_with_ple, validate_contiguous_assignments,
    };

    let specs: Vec<NodePartitionSpec> = cfg
        .nodes
        .iter()
        .filter(|n| n.role == NodeRole::Worker)
        .map(|n| NodePartitionSpec {
            node_id: n.node_id.clone(),
            weight: worker_node_weight(n),
            max_layers: None,
            has_ple_table: n.capabilities.has_ple_table || local_has_ple_table,
        })
        .collect();
    anyhow::ensure!(
        !specs.is_empty(),
        "cluster must include at least one worker node for bootstrap partition"
    );
    let assignments =
        bootstrap_contiguous_with_ple(total_layers, &specs, ple_layers, require_rank0_ple)?;
    validate_contiguous_assignments(&assignments, total_layers)?;
    let a = assignments
        .into_iter()
        .find(|a| a.node_id == node_id)
        .with_context(|| format!("node {node_id:?} not present in worker bootstrap assignment"))?;
    Ok(rusting_strata::net::protocol::LayerRange {
        start: a.layers.start,
        end: a.layers.end,
    })
}

pub(crate) fn worker_range_from_extra(
    node: &rusting_strata::net::config::NodeConfig,
) -> anyhow::Result<Option<rusting_strata::net::protocol::LayerRange>> {
    let start = node.extra.get("layer_start").and_then(|v| v.as_u64());
    let end = node.extra.get("layer_end").and_then(|v| v.as_u64());
    match (start, end) {
        (None, None) => Ok(None),
        (Some(s), Some(e)) => {
            let start = u32::try_from(s).context("node.extra.layer_start does not fit u32")?;
            let end = u32::try_from(e).context("node.extra.layer_end does not fit u32")?;
            anyhow::ensure!(end > start, "node.extra layer range must have end > start");
            Ok(Some(rusting_strata::net::protocol::LayerRange {
                start,
                end,
            }))
        }
        _ => anyhow::bail!("node.extra must set both layer_start and layer_end, or neither"),
    }
}

pub(crate) fn worker_select_model_spec<'a>(
    cfg: &'a rusting_strata::net::config::ClusterConfig,
    node: &rusting_strata::net::config::NodeConfig,
    model_path: &Path,
) -> anyhow::Result<&'a rusting_strata::net::config::ModelSpec> {
    if cfg.models.len() == 1 {
        return Ok(&cfg.models[0]);
    }
    if !node.local_models.is_empty() {
        if let Some(lm) = node.local_models.iter().find(|lm| lm.path == model_path) {
            if let Some(spec) = cfg.model(&lm.model_id) {
                return Ok(spec);
            }
        }
        if node.local_models.len() == 1 {
            if let Some(spec) = cfg.model(&node.local_models[0].model_id) {
                return Ok(spec);
            }
        }
    }
    let file = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if !file.is_empty() {
        let mut matches = cfg.models.iter().filter(|m| {
            m.path_hint
                .as_ref()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                == Some(file)
                || m.model_id == file
        });
        if let Some(m) = matches.next() {
            anyhow::ensure!(
                matches.next().is_none(),
                "multiple cluster models match {}",
                model_path.display()
            );
            return Ok(m);
        }
    }
    anyhow::bail!(
        "could not determine which cluster model corresponds to {}; set a single model, or configure node.local_models for node {}",
        model_path.display(),
        node.node_id
    )
}

pub(crate) fn worker_validate_model_compat(
    spec: &rusting_strata::net::config::ModelSpec,
    g: &Gguf,
    cfg_model: &ModelConfig,
    actual_fingerprint: &str,
) -> anyhow::Result<()> {
    let auto = spec.arch == "auto" || spec.model_id == "auto";
    if !auto {
        if !spec.arch.trim().is_empty() {
            anyhow::ensure!(
                spec.arch == cfg_model.arch,
                "model arch mismatch: cluster spec {}, gguf {}",
                spec.arch,
                cfg_model.arch
            );
        }
        anyhow::ensure!(
            spec.n_layer == cfg_model.n_layer as u32,
            "model n_layer mismatch: cluster spec {}, gguf {}",
            spec.n_layer,
            cfg_model.n_layer
        );
        anyhow::ensure!(
            spec.n_embd == cfg_model.n_embd as u32,
            "model n_embd mismatch: cluster spec {}, gguf {}",
            spec.n_embd,
            cfg_model.n_embd
        );
        if let Some(v) = spec.vocab_size {
            anyhow::ensure!(
                v == cfg_model.n_vocab as u32,
                "model vocab_size mismatch: cluster spec {}, gguf {}",
                v,
                cfg_model.n_vocab
            );
        }
    }
    if let Some(expected) = &spec.fingerprint {
        anyhow::ensure!(
            expected == actual_fingerprint,
            "model fingerprint mismatch for model {}: cluster spec {}, local {}",
            spec.model_id,
            expected,
            actual_fingerprint
        );
    }
    let _ = g;
    Ok(())
}

pub(crate) fn maybe_handle_worker_remote_shutdown(
    stream: &mut std::net::TcpStream,
    allow_remote_shutdown: bool,
) -> anyhow::Result<bool> {
    if !allow_remote_shutdown {
        return Ok(false);
    }
    let mut peek = [0u8; 8];
    #[cfg(unix)]
    let n = {
        use std::os::unix::io::AsRawFd;
        unsafe {
            libc::recv(
                stream.as_raw_fd(),
                peek.as_mut_ptr().cast(),
                peek.len(),
                libc::MSG_PEEK | libc::MSG_DONTWAIT,
            )
        }
    };
    #[cfg(not(unix))]
    let n: isize = 0;
    if n <= 0 {
        return Ok(false);
    }
    let n = n as usize;
    let head = &peek[..n];
    let is_http =
        head.starts_with(b"POST ") || head.starts_with(b"GET ") || head.starts_with(b"PUT ");
    if !is_http {
        return Ok(false);
    }
    // Read enough to see request line/path; simple one-shot read.
    stream.set_nonblocking(false).ok();
    let mut buf = [0u8; 1024];
    let read = std::io::Read::read(stream, &mut buf).unwrap_or(0);
    let req = String::from_utf8_lossy(&buf[..read]);
    let path = req
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .unwrap_or("");
    if path == "/shutdown" || path == "/api/shutdown" {
        let body = r#"{"ok":true,"message":"worker shutting down"}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = std::io::Write::write_all(stream, resp.as_bytes());
        let _ = std::io::Write::flush(stream);
        return Ok(true);
    }
    let body = r#"{"error":{"message":"not found","type":"not_found"}}"#;
    let resp = format!(
        "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let _ = std::io::Write::write_all(stream, resp.as_bytes());
    let _ = std::io::Write::flush(stream);
    Ok(true)
}

fn worker_post_json(
    url: &str,
    body: &serde_json::Value,
    worker_key: Option<&str>,
) -> anyhow::Result<(u16, serde_json::Value)> {
    let s = serde_json::to_string(body)?;
    let config = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .build();
    let agent = ureq::Agent::new_with_config(config);
    let mut req = agent.post(url).header("Content-Type", "application/json");
    if let Some(k) = worker_key {
        req = req.header("X-Worker-Key", k);
    }
    let mut resp = req
        .send(s.as_bytes())
        .map_err(|e| anyhow::anyhow!("POST {url}: {e}"))?;
    let status = resp.status().as_u16();
    let txt = resp.body_mut().read_to_string().unwrap_or_default();
    let v = serde_json::from_str(&txt).unwrap_or_else(|_| serde_json::json!({"raw": txt}));
    Ok((status, v))
}

fn worker_resp_message(v: &serde_json::Value) -> String {
    v["error"]["message"]
        .as_str()
        .or_else(|| v["message"].as_str())
        .unwrap_or_default()
        .to_string()
}

fn worker_auto_should_reregister(msg: &str) -> bool {
    let m = msg.to_ascii_lowercase();
    m.contains("reservation missing") || m.contains("re-register") || m.contains("reregister")
}

fn worker_auto_retryable(status: u16, msg: &str) -> bool {
    if status == 401 || status == 403 {
        return false;
    }
    let m = msg.to_ascii_lowercase();
    if m.contains("fingerprint mismatch")
        || (m.contains("ple") && m.contains("lacks required"))
        || m.contains("bad auth")
    {
        return false;
    }
    if status == 400 {
        return false;
    }
    if status == 409 || status == 503 || status == 429 {
        return true;
    }
    m.contains("already in progress")
        || m.contains("retry")
        || m.contains("active request boundary")
}

fn worker_auto_register(
    head_url: &str,
    advertise_addr: &str,
    node_id: &str,
    model_fingerprint: &str,
    has_gpu: bool,
    has_ple_table: bool,
    worker_key: Option<&str>,
) -> anyhow::Result<serde_json::Value> {
    let register_url = format!("{}/api/worker/register", head_url.trim_end_matches('/'));
    let mut attempt = 0u32;
    loop {
        let reg_body = serde_json::json!({
            "node_id": node_id,
            "addr": advertise_addr,
            "model_fingerprint": model_fingerprint,
            "caps": { "cpu_executor": true, "has_gpu": has_gpu, "has_ple_table": has_ple_table },
        });
        let (status, v) = match worker_post_json(&register_url, &reg_body, worker_key) {
            Ok(r) => r,
            Err(e) => {
                attempt += 1;
                if attempt > 120 {
                    return Err(e.context("worker register failed after retries"));
                }
                let backoff_ms = (500u64 * attempt.min(10) as u64).min(5000);
                say!(
                    "worker auto-discovery: register transport error: {e:#}; retry in {backoff_ms}ms"
                );
                std::thread::sleep(std::time::Duration::from_millis(backoff_ms));
                continue;
            }
        };
        let ok = status >= 200 && status < 300 && v["ok"].as_bool() == Some(true);
        if ok {
            return Ok(v);
        }
        let msg = worker_resp_message(&v);
        if worker_auto_retryable(status, &msg) {
            attempt += 1;
            if attempt > 120 {
                anyhow::bail!("worker register rejected after retries (status {status}): {v}");
            }
            let backoff_ms = (500u64 * attempt.min(10) as u64).min(5000);
            say!(
                "worker auto-discovery: register retryable status {status}: {msg}; retry in {backoff_ms}ms"
            );
            std::thread::sleep(std::time::Duration::from_millis(backoff_ms));
            continue;
        }
        anyhow::bail!("worker register rejected (status {status}): {v}");
    }
}

fn worker_auto_ready_with_retry(
    head_url: &str,
    advertise_addr: &str,
    node_id: &str,
    model_fingerprint: &str,
    has_gpu: bool,
    has_ple_table: bool,
    worker_key: Option<&str>,
    loaded_range: rusting_strata::net::protocol::LayerRange,
    accept_stop: &std::sync::Arc<std::sync::atomic::AtomicBool>,
    accepted_rx: &std::sync::mpsc::Receiver<(
        rusting_strata::net::transport::FramedConnection,
        rusting_strata::net::transport::PeerInfo,
        std::net::SocketAddr,
    )>,
) -> anyhow::Result<()> {
    let ready_url = format!("{}/api/worker/ready", head_url.trim_end_matches('/'));
    let mut attempt = 0u32;
    loop {
        let ready_body = serde_json::json!({
            "node_id": node_id,
            "addr": advertise_addr,
            "model_fingerprint": model_fingerprint,
            "loaded_start": loaded_range.start,
            "loaded_end": loaded_range.end,
            "caps": { "cpu_executor": true, "has_gpu": has_gpu, "has_ple_table": has_ple_table },
        });
        let (status, resp) = match worker_post_json(&ready_url, &ready_body, worker_key) {
            Ok(r) => r,
            Err(e) => {
                attempt += 1;
                if attempt > 120 {
                    return Err(e.context("worker ready failed after retries"));
                }
                let backoff_ms = (500u64 * attempt.min(10) as u64).min(5000);
                say!(
                    "worker auto-discovery: ready transport error: {e:#}; retry in {backoff_ms}ms"
                );
                std::thread::sleep(std::time::Duration::from_millis(backoff_ms));
                continue;
            }
        };
        let ok = status >= 200 && status < 300 && resp["ok"].as_bool() == Some(true);
        if ok {
            let ra = &resp["assignment"];
            let ready_range = rusting_strata::net::protocol::LayerRange {
                start: ra["start"].as_u64().unwrap_or(loaded_range.start as u64) as u32,
                end: ra["end"].as_u64().unwrap_or(loaded_range.end as u64) as u32,
            };
            if ready_range.start != loaded_range.start || ready_range.end != loaded_range.end {
                accept_stop.store(true, std::sync::atomic::Ordering::Relaxed);
                if let Ok((conn, _, peer_addr)) =
                    accepted_rx.recv_timeout(std::time::Duration::from_secs(5))
                {
                    drop(conn);
                    say!(
                        "worker: dropped orphaned accepted connection from {peer_addr} after ready/assignment mismatch"
                    );
                }
                anyhow::bail!(
                    "worker ready assignment {}..{} differs from loaded range {}..{}; restart worker",
                    ready_range.start,
                    ready_range.end,
                    loaded_range.start,
                    loaded_range.end
                );
            }
            say!("worker auto-discovery: ready with {head_url}");
            return Ok(());
        }
        let msg = worker_resp_message(&resp);
        if worker_auto_should_reregister(&msg) {
            let reg = worker_auto_register(
                head_url,
                advertise_addr,
                node_id,
                model_fingerprint,
                has_gpu,
                has_ple_table,
                worker_key,
            )?;
            let a = &reg["assignment"];
            let new_start = a["start"].as_u64().unwrap_or(loaded_range.start as u64) as u32;
            let new_end = a["end"].as_u64().unwrap_or(loaded_range.end as u64) as u32;
            if new_start != loaded_range.start || new_end != loaded_range.end {
                anyhow::bail!(
                    "worker auto-discovery: re-register assigned {}..{} but loaded range is {}..{}; restart worker to load new range",
                    new_start,
                    new_end,
                    loaded_range.start,
                    loaded_range.end
                );
            }
            say!("worker auto-discovery: re-registered, retrying ready");
            // retry ready immediately
            continue;
        }
        if worker_auto_retryable(status, &msg) {
            attempt += 1;
            if attempt > 120 {
                anyhow::bail!("worker ready rejected after retries (status {status}): {resp}");
            }
            let backoff_ms = (500u64 * attempt.min(10) as u64).min(5000);
            say!(
                "worker auto-discovery: ready retryable status {status}: {msg}; retry in {backoff_ms}ms"
            );
            std::thread::sleep(std::time::Duration::from_millis(backoff_ms));
            continue;
        }
        anyhow::bail!("worker ready rejected (status {status}): {resp}");
    }
}

fn worker_advertise_addr(bind_addr: &str, listen_addr: &str, head_url: &str) -> String {
    let bind_host = bind_addr.rsplit(':').next_back().unwrap_or("");
    let is_wildcard = bind_addr.starts_with("0.0.0.0:")
        || bind_addr.starts_with("[::]:")
        || bind_addr == "0.0.0.0"
        || bind_addr == "[::]";
    if !is_wildcard {
        return listen_addr.to_string();
    }
    let port = listen_addr
        .rsplit(':')
        .next()
        .and_then(|p| p.parse::<u16>().ok())
        .unwrap_or(9100);
    let head_hostport = head_url
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .split('/')
        .next()
        .unwrap_or(head_url);
    let target = if head_hostport.contains(':') {
        head_hostport.to_string()
    } else {
        format!("{head_hostport}:80")
    };
    if let Ok(sock) = std::net::UdpSocket::bind("0.0.0.0:0") {
        if sock.connect(&target).is_ok() {
            if let Ok(local) = sock.local_addr() {
                return format!("{}:{}", local.ip(), port);
            }
        }
    }
    // fallback
    if let Ok(host) = std::env::var("HOSTNAME") {
        return format!("{host}:{port}");
    }
    listen_addr.to_string()
}
pub(crate) fn run_worker(
    model: PathBuf,
    head: Option<String>,
    addr: String,
    node_id: String,
    network_config: Option<PathBuf>,
    allow_remote_shutdown: bool,
    worker_key: Option<String>,
    engine: Engine,
) -> anyhow::Result<()> {
    use rusting_strata::net::config::{ClusterConfig, NodeRole};
    use rusting_strata::net::cpu_executor::CpuRangeExecutor;
    use rusting_strata::net::gpu_executor::GpuRangeExecutor;
    use rusting_strata::net::transport::{
        FramedConnection, HandshakeExpect, HelloParams, accept, bind_listener, server_handshake,
    };
    use rusting_strata::net::worker::{WorkerRuntimeConfig, spawn_worker_with_factory};

    set_kv_env_for(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
    if engine.llama_numerics {
        unsafe { std::env::set_var("STRATA_LLAMA_NUMERICS", "1") }
    }
    if engine.fixed_experts {
        unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") }
    }
    engine.ds_env()?;

    anyhow::ensure!(model.exists(), "model not found: {}", model.display());
    let g_raw = Gguf::open(&model)?;
    let cfg_model = ModelConfig::from_gguf(&g_raw)?;
    let model_fingerprint = g_raw.weight_fingerprint();

    let mut auto_head_url: Option<String> = None;
    let mut auto_advertise_addr: Option<String> = None;
    // Bind early so head can connect back during auto-discovery registration.
    let mut cluster = if let Some(nc) = &network_config {
        ClusterConfig::from_path(nc)?
    } else {
        ClusterConfig::default()
    };
    if cluster.cluster_id.is_empty() {
        cluster.cluster_id = "auto".to_string();
    }
    let listener = bind_listener(&addr).with_context(|| format!("bind worker listener {addr}"))?;
    let listen_addr = listener
        .local_addr()
        .context("worker listener local addr")?
        .to_string();

    // Accept+handshake is started after model/runtime caps are known, just before ready/add-peer.
    let (mut accepted_tx, mut accepted_rx) = std::sync::mpsc::sync_channel::<(
        rusting_strata::net::transport::FramedConnection,
        rusting_strata::net::transport::PeerInfo,
        std::net::SocketAddr,
    )>(1);
    let mut accept_stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));

    let (mut cluster, node, assigned_range) = if let Some(nc) = &network_config {
        let _ = nc;
        let node = cluster
            .node(&node_id)
            .with_context(|| format!("node {node_id:?} not found in network config"))?
            .clone();
        anyhow::ensure!(
            node.role == NodeRole::Worker,
            "node {node_id:?} has role {:?}, but `worker` command requires a worker node",
            node.role
        );
        (
            cluster,
            node,
            None::<rusting_strata::net::protocol::LayerRange>,
        )
    } else {
        let head_addr = head
            .as_deref()
            .context("either --network-config or --head is required")?;
        let head_url = if head_addr.starts_with("http://") || head_addr.starts_with("https://") {
            head_addr.to_string()
        } else {
            format!("http://{head_addr}")
        };
        let register_url = format!("{}/api/worker/register", head_url.trim_end_matches('/'));
        let advertise_addr = worker_advertise_addr(&addr, &listen_addr, &head_url);
        auto_head_url = Some(head_url.clone());
        auto_advertise_addr = Some(advertise_addr.clone());
        let mut resp: serde_json::Value;
        let mut reg_attempt = 0u32;
        loop {
            let reg_body = serde_json::json!({
                "node_id": node_id,
                "addr": advertise_addr,
                "model_fingerprint": model_fingerprint,
                "caps": { "cpu_executor": true, "has_gpu": engine.gpu, "has_ple_table": g_raw.tensors.contains_key("per_layer_token_embd.weight") },
            });
            let (status, v) = match worker_post_json(
                &register_url,
                &reg_body,
                worker_key.as_deref(),
            ) {
                Ok(r) => r,
                Err(e) => {
                    reg_attempt += 1;
                    if reg_attempt > 120 {
                        return Err(e.context("worker register failed after retries"));
                    }
                    let backoff_ms = (500u64 * reg_attempt.min(10) as u64).min(5000);
                    say!(
                        "worker auto-discovery: register transport error: {e:#}; retry in {backoff_ms}ms"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(backoff_ms));
                    continue;
                }
            };
            let ok = status >= 200 && status < 300 && v["ok"].as_bool() == Some(true);
            if ok {
                resp = v;
                break;
            }
            let msg = worker_resp_message(&v);
            if worker_auto_retryable(status, &msg) {
                reg_attempt += 1;
                if reg_attempt > 120 {
                    anyhow::bail!(
                        "worker register rejected after retries (status {status}): {}",
                        v
                    );
                }
                let backoff_ms = (500u64 * reg_attempt.min(10) as u64).min(5000);
                say!(
                    "worker auto-discovery: register retryable status {status}: {msg}; retry in {backoff_ms}ms"
                );
                std::thread::sleep(std::time::Duration::from_millis(backoff_ms));
                continue;
            }
            anyhow::bail!("worker register rejected (status {status}): {}", v);
        }
        let model_id_resp = resp["model_id"].as_str().unwrap_or("model").to_string();
        let total_layers_resp = resp["total_layers"]
            .as_u64()
            .unwrap_or(cfg_model.n_layer as u64) as u32;
        let a = &resp["assignment"];
        let range = rusting_strata::net::protocol::LayerRange {
            start: a["start"].as_u64().unwrap_or(0) as u32,
            end: a["end"].as_u64().unwrap_or(total_layers_resp as u64) as u32,
        };
        cluster.models.push(rusting_strata::net::config::ModelSpec {
            model_id: model_id_resp.clone(),
            path_hint: Some(model.clone()),
            n_layer: total_layers_resp,
            n_embd: cfg_model.n_embd as u32,
            arch: cfg_model.arch.clone(),
            n_embd_ple: cfg_model.n_embd_ple as u32,
            ..Default::default()
        });
        let node = rusting_strata::net::config::NodeConfig {
            node_id: node_id.clone(),
            role: NodeRole::Worker,
            address: advertise_addr.clone(),
            capabilities: rusting_strata::net::config::NodeCapabilities::default(),
            ..Default::default()
        };
        cluster.nodes.push(node.clone());
        say!(
            "worker auto-discovery: registered with {head_url} as {node_id}, assignment {}..{} (advertise {advertise_addr})",
            range.start,
            range.end
        );
        (cluster, node, Some(range))
    };

    let model_spec_cfg = worker_select_model_spec(&cluster, &node, &model)?;
    let model_spec_cfg_id = model_spec_cfg.model_id.clone();
    worker_validate_model_compat(model_spec_cfg, &g_raw, &cfg_model, &model_fingerprint)?;
    let model_id = if model_spec_cfg_id == "auto" {
        model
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
        arch: cfg_model.arch.clone(),
        n_layer: cfg_model.n_layer as u32,
        n_embd: cfg_model.n_embd as u32,
        vocab_size: Some(cfg_model.n_vocab as u32),
        context_len: None,
        dtype: None,
        path_hint: Some(model.to_path_buf()),
        n_embd_ple: cfg_model.n_embd_ple as u32,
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
    if !node.local_models.is_empty() {
        if let Some(lm) = node
            .local_models
            .iter()
            .find(|lm| lm.model_id == model_spec_cfg_id || lm.model_id == model_id)
        {
            if let Some(expected) = &lm.fingerprint {
                anyhow::ensure!(
                    expected == &model_fingerprint,
                    "model fingerprint mismatch for model {} on node {}: local_models config {}, local {}",
                    model_id,
                    node.node_id,
                    expected,
                    model_fingerprint
                );
            }
        }
    }
    engine.own_warn(&g_raw);
    let aux_raw = open_mtp_gguf(engine.aux_model_path())?;
    let g: &'static Gguf = Box::leak(Box::new(g_raw));
    let aux_g: Option<&'static Gguf> = aux_raw.map(|x| &*Box::leak(Box::new(x)));
    let m = engine.load_inference_model(g, aux_g)?;
    let m: &'static Model<'static> = Box::leak(Box::new(m));

    let total_layers = m.cfg.n_layer as u32;
    let ple_layers = rusting_strata::net::partition::model_effective_ple_layers(m);
    let require_rank0_ple = rusting_strata::net::partition::model_requires_ple(m);
    let local_has_ple_table = rusting_strata::net::partition::model_has_ple_table(m);
    let range = if let Some(r) = assigned_range {
        r
    } else if let Some(r) = worker_range_from_extra(&node)? {
        anyhow::ensure!(
            r.end <= total_layers,
            "configured layer range {}..{} exceeds model layers {}",
            r.start,
            r.end,
            total_layers
        );
        r
    } else {
        worker_bootstrap_range(
            &cluster,
            &node_id,
            total_layers,
            &ple_layers,
            require_rank0_ple,
            local_has_ple_table,
        )?
    };
    if !ple_layers.is_empty()
        && rusting_strata::net::partition::range_contains_ple_layers(
            &(range.start..range.end),
            &ple_layers,
        )
    {
        anyhow::ensure!(
            node.capabilities.has_ple_table || local_has_ple_table,
            "worker node {} assigned PLE-dependent range {}..{} but has no PLE table",
            node_id,
            range.start,
            range.end
        );
    }
    if require_rank0_ple && range.start == 0 {
        anyhow::ensure!(
            node.capabilities.has_ple_table || local_has_ple_table,
            "worker node {} is rank 0 for PLE model but has no PLE table",
            node_id
        );
    }
    anyhow::ensure!(
        range.end > range.start && range.end <= total_layers,
        "invalid worker range {}..{} for {} layers",
        range.start,
        range.end,
        total_layers
    );

    let unsupported_reason = if m.cfg.mhc_streams != 0 {
        Some(format!("mHC models (mhc_streams={})", m.cfg.mhc_streams))
    } else {
        None
    };

    let want_gpu = engine.gpu;
    say!(
        "worker config: cluster {} node {} ({:?}, {:?}) listen {} model {} [{}] layers {}..{} / {}",
        cluster.cluster_id,
        node_id,
        node.role,
        node.class,
        addr,
        model.display(),
        model_spec.model_id,
        range.start,
        range.end,
        total_layers
    );

    let mem_budget = node
        .memory
        .effective_budget_bytes()
        .map(|b| b.saturating_sub(node.memory.reserve_bytes) as usize)
        .unwrap_or(0);

    let mut rt_cfg = WorkerRuntimeConfig::new(node_id.clone());
    rt_cfg.inbound_cap = 2;
    rt_cfg.outbound_cap = 2;
    rt_cfg.allowed_models = cluster.models.iter().map(|m| m.model_id.clone()).collect();
    rt_cfg.expected_range = None;
    rt_cfg.ple_layers = ple_layers.clone();
    rt_cfg.require_rank0_ple = require_rank0_ple;
    rt_cfg.has_ple_table = node.capabilities.has_ple_table || local_has_ple_table;

    let mem_sample = rusting_strata::net::telemetry::sample_memory_pressure();
    let detected_cpu_cores = std::thread::available_parallelism()
        .ok()
        .map(|n| n.get() as u32);
    let detected_gpu = want_gpu
        || node.capabilities.has_gpu
        || std::path::Path::new("/dev/nvidia0").exists()
        || std::path::Path::new("/dev/nvidiactl").exists()
        || std::path::Path::new("/dev/kfd").exists();
    let mut local_caps = rusting_strata::net::protocol::NodeWireCaps {
        has_gpu: detected_gpu,
        gpu_name: node.capabilities.gpu_name.clone(),
        gpu_vram_bytes: node.capabilities.gpu_vram_bytes,
        cpu_cores: detected_cpu_cores.or(node.capabilities.cpu_cores),
        arch: Some(std::env::consts::ARCH.to_string()),
        cpu_executor: true,
        gpu_executor: want_gpu || node.capabilities.gpu_executor || detected_gpu,
        has_ple_table: node.capabilities.has_ple_table || local_has_ple_table,
        memory_budget_bytes: node.memory.budget_bytes.or(mem_sample.total_bytes),
        memory_allocatable_bytes: node.memory.allocatable_bytes.or(mem_sample.available_bytes),
        memory_reserve_bytes: Some(node.memory.reserve_bytes),
        storage_tier: node.capabilities.storage_tier.as_str().to_string(),
        mmap_weights: node.capabilities.mmap_weights,
        storage_bytes: node.memory.storage_bytes,
        supports_rollback: !(want_gpu || node.capabilities.gpu_executor || detected_gpu),
    };
    let mut local_hello = HelloParams {
        node_id: node_id.clone(),
        models: rt_cfg.allowed_models.clone(),
        max_frame_len: cluster.transport.max_frame_len,
        has_ple_table: local_caps.has_ple_table,
        model_fingerprints: vec![rusting_strata::net::protocol::ModelFingerprint {
            model_id: model_spec.model_id.clone(),
            fingerprint: model_fingerprint.clone(),
        }],
        caps: local_caps.clone(),
    };
    let hs_expect = HandshakeExpect {
        expected_protocol: 0,
        required_models: vec![],
        min_peer_max_frame_len: 0,
        require_ple_table: false,
        expected_model_fingerprints: vec![rusting_strata::net::protocol::ModelFingerprint {
            model_id: model_spec.model_id.clone(),
            fingerprint: model_fingerprint.clone(),
        }],
    };

    let accept_listener = listener.try_clone().context("clone worker listener")?;
    let accept_transport = cluster.transport.clone();
    let accept_stop_t = accept_stop.clone();
    let accept_tx = accepted_tx.clone();
    let accept_hello = std::sync::Arc::new(std::sync::Mutex::new(local_hello.clone()));
    let accept_hello_t = accept_hello.clone();
    let accept_expect = hs_expect.clone();
    let accept_node = node_id.clone();
    std::thread::Builder::new()
        .name(format!("worker-accept-{accept_node}"))
        .spawn(move || {
            while !accept_stop_t.load(std::sync::atomic::Ordering::Relaxed) {
                match accept(&accept_listener, &accept_transport) {
                    Ok((mut stream, peer_addr)) => {
                        if maybe_handle_worker_remote_shutdown(&mut stream, allow_remote_shutdown)
                            .unwrap_or(false)
                        {
                            accept_stop_t.store(true, std::sync::atomic::Ordering::Relaxed);
                            break;
                        }
                        let mut conn =
                            FramedConnection::from_stream(stream, accept_transport.max_frame_len);
                        let hello_now = accept_hello_t
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .clone();
                        match server_handshake(&mut conn, &hello_now, &accept_expect) {
                            Ok(peer) => {
                                if accept_tx.send((conn, peer, peer_addr)).is_err() {
                                    break;
                                }
                                break;
                            }
                            Err(e) => {
                                say!("worker: handshake failed from {peer_addr}: {e:#}");
                            }
                        }
                    }
                    Err(_) => {
                        if accept_stop_t.load(std::sync::atomic::Ordering::Relaxed) {
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                }
            }
        })
        .context("spawn worker accept thread")?;

    if want_gpu {
        if let Some(reason) = &unsupported_reason {
            say!("warning: GPU range executor may not support {reason}; attempting load");
        }
        let (bk, gpu_err) = match backend::open_all(engine.backend.as_deref(), &engine.device) {
            Ok(bk) => (Some(bk), None),
            Err(e) => (None, Some(e)),
        };
        if let Some(bk) = bk {
            if bk.len() != 1 {
                anyhow::bail!(
                    "worker GPU executor currently supports a single device; got {} devices",
                    bk.len()
                );
            }
            let margins = vram_margins(&engine.vram_margin, &engine.device)?;
            let vram_margin = margins.get(0).copied().unwrap_or(512) << 20;
            let gpu = bk.into_iter().next().unwrap();
            let k = engine.mtp();
            let ns = 1usize;
            let range_usize = range.start as usize..range.end as usize;
            say!(
                "worker backend: {} device {:?} ctx {} chunk {} kv {} mtp {}",
                gpu.name(),
                engine.device.first().copied().unwrap_or(0),
                engine.ctx,
                engine.chunk(),
                engine.kv,
                k
            );
            let exec = GpuRangeExecutor::load_range(
                m,
                gpu,
                engine.ctx,
                engine.chunk(),
                vram_margin,
                k,
                range_usize,
                ns,
            )
            .with_context(|| {
                format!(
                    "failed to load GPU range executor for layers {}..{}",
                    range.start, range.end
                )
            })?;
            let reload_engine = engine.clone();
            let reload_unsupported = unsupported_reason.clone();
            let reload_vram_margin = vram_margin;
            let reload_k = k;
            let reload_ns = ns;
            let reload_factory: rusting_strata::net::worker::ExecutorReloadFactory<
                GpuRangeExecutor<'static>,
            > = Box::new(
                move |new_range: rusting_strata::net::protocol::LayerRange| {
                    anyhow::ensure!(
                        new_range.end > new_range.start && new_range.end <= total_layers,
                        "invalid worker reload range {}..{} for {} layers",
                        new_range.start,
                        new_range.end,
                        total_layers
                    );
                    if let Some(reason) = &reload_unsupported {
                        say!(
                            "warning: GPU range executor reload may not support {reason}; attempting load"
                        );
                    }
                    let bk =
                        backend::open_all(reload_engine.backend.as_deref(), &reload_engine.device)
                            .context("open GPU backend for worker reload")?;
                    anyhow::ensure!(
                        bk.len() == 1,
                        "worker GPU executor reload currently supports a single device; got {} devices",
                        bk.len()
                    );
                    let gpu = bk.into_iter().next().unwrap();
                    GpuRangeExecutor::load_range(
                        m,
                        gpu,
                        reload_engine.ctx,
                        reload_engine.chunk(),
                        reload_vram_margin,
                        reload_k,
                        new_range.start as usize..new_range.end as usize,
                        reload_ns,
                    )
                    .with_context(|| {
                        format!(
                            "failed to reload GPU range executor for layers {}..{}",
                            new_range.start, new_range.end
                        )
                    })
                },
            );
            say!("worker runtime: listening on {addr}, waiting for head connection (GPU executor)");
            if rusting_strata::net::debug::enabled() {
                say!(
                    "net: worker startup listen node={} addr={} executor=gpu",
                    node_id,
                    addr
                );
            }
            if let (Some(hurl), Some(aaddr)) = (&auto_head_url, &auto_advertise_addr) {
                worker_auto_ready_with_retry(
                    hurl,
                    aaddr,
                    &node_id,
                    &model_fingerprint,
                    engine.gpu,
                    local_has_ple_table,
                    worker_key.as_deref(),
                    range,
                    &accept_stop,
                    &accepted_rx,
                )?;
            }
            let (mut conn, peer, peer_addr) =
                accepted_rx.recv().context("worker accept thread exited")?;
            say!("worker: accepted connection from {peer_addr}");
            if rusting_strata::net::debug::enabled() {
                say!("net: connection open node={} peer={peer_addr}", node_id);
            }
            say!("worker: handshake ok with {} ({})", peer.node_id, peer_addr);
            let handle = spawn_worker_with_factory(conn, exec, Some(reload_factory), rt_cfg)
                .context("spawn worker runtime")?;
            let res = handle.join();
            match res {
                Ok(()) => {
                    if rusting_strata::net::debug::enabled() {
                        say!(
                            "net: connection close node={} peer={} reason=session_end",
                            node_id,
                            peer.node_id
                        );
                    }
                    say!("worker: connection from {} closed", peer.node_id)
                }
                Err(e) => {
                    if rusting_strata::net::debug::enabled() {
                        say!(
                            "net: connection error node={} peer={} err={e:#}",
                            node_id,
                            peer.node_id
                        );
                    }
                    say!("worker: runtime error from {}: {e:#}", peer.node_id);
                    return Err(e);
                }
            }
            say!("worker: session ended; restart worker for a new session");
            return Ok(());
        }
        let err = gpu_err.unwrap();
        say!("no GPU backend available ({err:#}); falling back to CPU executor");
    }

    if let Some(reason) = &unsupported_reason {
        anyhow::bail!(
            "CPU range executor unsupported for {reason}; cannot start worker for this model"
        );
    }

    let cpu_threads = engine.threads.or(physical_cores());
    if let Some(n) = cpu_threads {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global();
    }
    let mut exec = CpuRangeExecutor::new(m, range.clone(), mem_budget).with_context(|| {
        format!(
            "failed to create CPU range executor for {}..{}",
            range.start, range.end
        )
    })?;
    if range.end == total_layers && m.cfg.n_nextn > 0 {
        exec.set_mtp_draft_n(4);
    }
    local_caps.cpu_executor = true;
    local_caps.gpu_executor = false;
    local_caps.supports_rollback = true;
    local_hello.caps = local_caps.clone();
    local_hello.has_ple_table = local_caps.has_ple_table;
    *accept_hello.lock().unwrap_or_else(|e| e.into_inner()) = local_hello.clone();
    // GPU->CPU fallback: a peer may have already handshaked with stale GPU caps.
    accept_stop.store(true, std::sync::atomic::Ordering::Relaxed);
    if let Ok((conn, _, peer_addr)) = accepted_rx.try_recv() {
        drop(conn);
        say!(
            "worker: dropped stale accepted connection from {peer_addr} after GPU->CPU fallback cap update"
        );
    }
    let (new_accepted_tx, new_accepted_rx) = std::sync::mpsc::sync_channel::<(
        rusting_strata::net::transport::FramedConnection,
        rusting_strata::net::transport::PeerInfo,
        std::net::SocketAddr,
    )>(1);
    let new_accept_stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let new_accept_listener = listener
        .try_clone()
        .context("clone worker listener for CPU fallback")?;
    let new_accept_transport = cluster.transport.clone();
    let new_accept_stop_t = new_accept_stop.clone();
    let new_accept_tx = new_accepted_tx.clone();
    let new_accept_hello_t = accept_hello.clone();
    let new_accept_expect = hs_expect.clone();
    let new_accept_node = node_id.clone();
    std::thread::Builder::new()
        .name(format!("worker-accept-{new_accept_node}"))
        .spawn(move || {
            while !new_accept_stop_t.load(std::sync::atomic::Ordering::Relaxed) {
                match rusting_strata::net::transport::accept(
                    &new_accept_listener,
                    &new_accept_transport,
                ) {
                    Ok((mut stream, peer_addr)) => {
                        if maybe_handle_worker_remote_shutdown(&mut stream, allow_remote_shutdown)
                            .unwrap_or(false)
                        {
                            new_accept_stop_t.store(true, std::sync::atomic::Ordering::Relaxed);
                            break;
                        }
                        let mut conn =
                            rusting_strata::net::transport::FramedConnection::from_stream(
                                stream,
                                new_accept_transport.max_frame_len,
                            );
                        let hello_now = new_accept_hello_t
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .clone();
                        match rusting_strata::net::transport::server_handshake(
                            &mut conn,
                            &hello_now,
                            &new_accept_expect,
                        ) {
                            Ok(peer) => {
                                if new_accept_tx.send((conn, peer, peer_addr)).is_err() {
                                    break;
                                }
                                break;
                            }
                            Err(e) => {
                                say!("worker: handshake failed from {peer_addr}: {e:#}");
                            }
                        }
                    }
                    Err(_) => {
                        if new_accept_stop_t.load(std::sync::atomic::Ordering::Relaxed) {
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                }
            }
        })
        .context("spawn worker accept thread after CPU fallback")?;
    accepted_tx = new_accepted_tx;
    accepted_rx = new_accepted_rx;
    accept_stop = new_accept_stop;
    let reload_engine = engine.clone();
    let reload_unsupported = unsupported_reason.clone();
    let reload_mem_budget = mem_budget;
    let reload_factory: rusting_strata::net::worker::ExecutorReloadFactory<
        CpuRangeExecutor<'static>,
    > = Box::new(
        move |new_range: rusting_strata::net::protocol::LayerRange| {
            anyhow::ensure!(
                new_range.end > new_range.start && new_range.end <= total_layers,
                "invalid worker reload range {}..{} for {} layers",
                new_range.start,
                new_range.end,
                total_layers
            );
            if let Some(reason) = &reload_unsupported {
                anyhow::bail!(
                    "CPU range executor reload unsupported for {reason}; cannot reload worker range"
                );
            }
            let cpu_threads = reload_engine.threads.or(physical_cores());
            if let Some(n) = cpu_threads {
                let _ = rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build_global();
            }
            {
                let mut ex = CpuRangeExecutor::new(m, new_range.clone(), reload_mem_budget)
                    .with_context(|| {
                        format!(
                            "failed to reload CPU range executor for layers {}..{}",
                            new_range.start, new_range.end
                        )
                    })?;
                if new_range.end == total_layers && m.cfg.n_nextn > 0 {
                    ex.set_mtp_draft_n(4);
                }
                Ok(ex)
            }
        },
    );
    say!(
        "worker backend: cpu threads {} mem_budget_mb {}",
        cpu_threads.map_or_else(|| "all".to_string(), |n| n.to_string()),
        mem_budget / (1024 * 1024)
    );
    say!("worker runtime: listening on {addr}, waiting for head connection (CPU executor)");
    if rusting_strata::net::debug::enabled() {
        say!(
            "net: worker startup listen node={} addr={} executor=cpu",
            node_id,
            addr
        );
    }
    if let (Some(hurl), Some(aaddr)) = (&auto_head_url, &auto_advertise_addr) {
        worker_auto_ready_with_retry(
            hurl,
            aaddr,
            &node_id,
            &model_fingerprint,
            engine.gpu,
            local_has_ple_table,
            worker_key.as_deref(),
            range,
            &accept_stop,
            &accepted_rx,
        )?;
    }
    let (mut conn, peer, peer_addr) = accepted_rx.recv().context("worker accept thread exited")?;
    say!("worker: accepted connection from {peer_addr}");
    if rusting_strata::net::debug::enabled() {
        say!("net: connection open node={} peer={peer_addr}", node_id);
    }
    say!("worker: handshake ok with {} ({})", peer.node_id, peer_addr);
    let handle = spawn_worker_with_factory(conn, exec, Some(reload_factory), rt_cfg)
        .context("spawn worker runtime")?;
    let res = handle.join();
    match res {
        Ok(()) => {
            if rusting_strata::net::debug::enabled() {
                say!(
                    "net: connection close node={} peer={} reason=session_end",
                    node_id,
                    peer.node_id
                );
            }
            say!("worker: connection from {} closed", peer.node_id)
        }
        Err(e) => {
            if rusting_strata::net::debug::enabled() {
                say!(
                    "net: connection error node={} peer={} err={e:#}",
                    node_id,
                    peer.node_id
                );
            }
            say!("worker: runtime error from {}: {e:#}", peer.node_id);
            return Err(e);
        }
    }
    say!("worker: session ended; restart worker for a new session");
    Ok(())
}
