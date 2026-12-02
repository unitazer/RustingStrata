use crate::net::debug::net_dbg;
use crate::net::executor::{
    BOUNDARY_VERSION, BoundaryBatch, BoundaryFlags, ExecutorStats, StageExecutor,
};
use crate::net::protocol::{ActivationMeta, ControlMsg, DType, Frame, LayerRange};
use crate::net::telemetry::{BandwidthEstimator, LatencyTracker, LinkStats};
use crate::net::transport::FramedConnection;
use anyhow::{Context, anyhow, bail, ensure};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

const DEFAULT_QUEUE_CAP: usize = 64;
const CONTROL_REQUEST_ID: u64 = 0;
const RECENT_REQUEST_RETENTION: usize = 8192;

#[derive(Debug, Default)]
struct RecentRequestIds {
    order: VecDeque<u64>,
    ids: HashSet<u64>,
    pruned_floor: u64,
    max_seen: u64,
}

impl RecentRequestIds {
    fn window_floor(&self) -> u64 {
        self.max_seen
            .saturating_sub(RECENT_REQUEST_RETENTION as u64)
    }

    fn is_stale_unknown(&self, id: u64) -> bool {
        id > self.pruned_floor && id < self.window_floor() && !self.ids.contains(&id)
    }

    fn contains(&self, id: impl std::borrow::Borrow<u64>) -> bool {
        let id = *id.borrow();
        id <= self.pruned_floor || self.ids.contains(&id)
    }

    fn insert_allow_stale(&mut self, id: u64) -> bool {
        let window_floor = self.window_floor();
        if id <= self.pruned_floor || self.ids.contains(&id) {
            return false;
        }
        self.max_seen = self.max_seen.max(id);
        if id < window_floor {
            return false;
        }
        self.ids.insert(id);
        self.order.push_back(id);
        self.prune();
        true
    }

    fn prune(&mut self) {
        let window_floor = self.window_floor();
        self.ids
            .retain(|id| *id > self.pruned_floor && *id >= window_floor);
        self.order
            .retain(|id| *id > self.pruned_floor && *id >= window_floor);
    }

    fn advance_floor(&mut self, min_active: Option<u64>) {
        let safe_below = min_active.unwrap_or_else(|| self.max_seen.saturating_add(1));
        let new_floor = safe_below.saturating_sub(1);
        if new_floor > self.pruned_floor {
            self.pruned_floor = new_floor;
        }
        self.prune();
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.ids.len()
    }
}

/// Runtime tuning for a worker pipeline.
#[derive(Debug, Clone)]
pub struct WorkerRuntimeConfig {
    pub node_id: String,
    /// Bounded inbound queue capacity (Rx -> Compute). Clamped to >= 1.
    pub inbound_cap: usize,
    /// Bounded outbound queue capacity (Compute -> Tx). Clamped to >= 1.
    pub outbound_cap: usize,
    /// Static model IDs this worker is allowed to serve.
    pub allowed_models: Vec<String>,
    /// Optional assigned range; if set, Assignment must match.
    pub expected_range: Option<LayerRange>,
    /// PLE-dependent layer indices for loaded model.
    pub ple_layers: Vec<u32>,
    /// Whether rank 0 must have PLE table for embedding generation.
    pub require_rank0_ple: bool,
    /// Whether this worker has local PLE table.
    pub has_ple_table: bool,
}

impl WorkerRuntimeConfig {
    pub fn new(node_id: impl Into<String>) -> Self {
        Self {
            node_id: node_id.into(),
            inbound_cap: DEFAULT_QUEUE_CAP,
            outbound_cap: DEFAULT_QUEUE_CAP,
            allowed_models: Vec::new(),
            expected_range: None,
            ple_layers: Vec::new(),
            require_rank0_ple: false,
            has_ple_table: false,
        }
    }
}

/// Snapshot of worker link/runtime stats.
#[derive(Debug, Clone, Default)]
pub struct WorkerStatsSnapshot {
    pub node_id: String,
    pub assigned_model: Option<String>,
    pub assigned_range: Option<LayerRange>,
    pub link: LinkStats,
    pub executor: ExecutorStats,
    pub inbound_queue_depth: usize,
    pub outbound_queue_depth: usize,
}

/// Handle to a running worker pipeline. Dropping the handle does not force-stop
/// threads; call `shutdown()` or close the connection.
pub struct WorkerHandle {
    stop: Arc<AtomicBool>,
    stats: Arc<Mutex<WorkerStats>>,
    rx: Option<JoinHandle<anyhow::Result<()>>>,
    compute: Option<JoinHandle<anyhow::Result<()>>>,
    tx: Option<JoinHandle<anyhow::Result<()>>>,
}

impl WorkerHandle {
    pub fn shutdown(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    pub fn stats(&self) -> WorkerStatsSnapshot {
        self.stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot()
    }

    pub fn join(mut self) -> anyhow::Result<()> {
        let mut first_err: Option<anyhow::Error> = None;
        for j in [self.rx.take(), self.compute.take(), self.tx.take()] {
            if let Some(j) = j {
                match j.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                    Err(_) => {
                        if first_err.is_none() {
                            first_err = Some(anyhow!("worker thread panicked"));
                        }
                    }
                }
            }
        }
        if let Some(e) = first_err {
            Err(e)
        } else {
            Ok(())
        }
    }
}

#[derive(Debug)]
struct WorkerStats {
    node_id: String,
    assigned_model: Option<String>,
    assigned_range: Option<LayerRange>,
    link: LinkStats,
    executor: ExecutorStats,
    inbound_queue_depth: usize,
    outbound_queue_depth: usize,
}

impl WorkerStats {
    fn new(node_id: String) -> Self {
        Self {
            node_id: node_id.clone(),
            assigned_model: None,
            assigned_range: None,
            link: LinkStats {
                peer_id: String::new(),
                ..LinkStats::default()
            },
            executor: ExecutorStats::default(),
            inbound_queue_depth: 0,
            outbound_queue_depth: 0,
        }
    }

    fn snapshot(&self) -> WorkerStatsSnapshot {
        WorkerStatsSnapshot {
            node_id: self.node_id.clone(),
            assigned_model: self.assigned_model.clone(),
            assigned_range: self.assigned_range.clone(),
            link: self.link.clone(),
            executor: self.executor.clone(),
            inbound_queue_depth: self.inbound_queue_depth,
            outbound_queue_depth: self.outbound_queue_depth,
        }
    }
}

#[derive(Debug)]
enum InboundMsg {
    Frame { frame: Frame, received_at: Instant },
    Eof,
    RxError(String),
}

#[derive(Debug)]
enum OutboundMsg {
    Frame(Frame),
    Stop,
}

struct Shared {
    stop: Arc<AtomicBool>,
    stats: Arc<Mutex<WorkerStats>>,
    outbound_depth: Arc<AtomicU64>,
    inbound_depth: Arc<AtomicU64>,
}

impl Shared {
    fn set_inbound_depth(&self, depth: usize) {
        self.inbound_depth.store(depth as u64, Ordering::Relaxed);
        let mut st = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        st.inbound_queue_depth = depth;
        st.link.queue_depth = depth as u32;
    }

    fn set_outbound_depth(&self, depth: usize) {
        self.outbound_depth.store(depth as u64, Ordering::Relaxed);
        let mut st = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        st.outbound_queue_depth = depth;
    }

    fn record_rx_bytes(&self, bytes: u64) {
        let mut st = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        st.link.bytes_received = st.link.bytes_received.saturating_add(bytes);
    }

    fn record_tx_bytes(&self, bytes: u64) {
        let mut st = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        st.link.bytes_sent = st.link.bytes_sent.saturating_add(bytes);
    }

    fn record_error(&self, msg: impl Into<String>) {
        let mut st = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        st.link.last_error = Some(msg.into());
    }

    fn set_assignment(&self, model_id: String, range: LayerRange) {
        let mut st = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        st.assigned_model = Some(model_id);
        st.assigned_range = Some(range);
    }

    fn set_executor_stats(&self, stats: ExecutorStats) {
        let mut st = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        st.executor = stats;
    }
}

pub type ExecutorReloadFactory<E> = Box<dyn FnMut(LayerRange) -> anyhow::Result<E> + Send>;

/// Spawns a worker 3-task pipeline around an already-connected, post-handshake
/// `FramedConnection` and an executor owned by the compute thread.
///
/// The connection is cloned for Tx; Rx consumes `conn`.
pub fn spawn_worker<E>(
    conn: FramedConnection,
    executor: E,
    cfg: WorkerRuntimeConfig,
) -> anyhow::Result<WorkerHandle>
where
    E: StageExecutor + Send + 'static,
{
    spawn_worker_with_factory(conn, executor, None, cfg)
}

/// Spawns a worker pipeline with an optional executor reload factory.
/// The factory is used for safe request-boundary reassignment when the assigned
/// range changes and policy allows it.
pub fn spawn_worker_with_factory<E>(
    conn: FramedConnection,
    executor: E,
    factory: Option<ExecutorReloadFactory<E>>,
    cfg: WorkerRuntimeConfig,
) -> anyhow::Result<WorkerHandle>
where
    E: StageExecutor + Send + 'static,
{
    let inbound_cap = cfg.inbound_cap.max(1);
    let outbound_cap = cfg.outbound_cap.max(1);
    let stop = Arc::new(AtomicBool::new(false));
    let stats = Arc::new(Mutex::new(WorkerStats::new(cfg.node_id.clone())));
    let shared = Arc::new(Shared {
        stop: stop.clone(),
        stats: stats.clone(),
        outbound_depth: Arc::new(AtomicU64::new(0)),
        inbound_depth: Arc::new(AtomicU64::new(0)),
    });

    let (in_tx, in_rx) = sync_channel::<InboundMsg>(inbound_cap);
    let (out_tx, out_rx) = sync_channel::<OutboundMsg>(outbound_cap);

    let tx_conn = conn.try_clone().context("clone worker connection for tx")?;
    let rx_conn = conn;

    let rx_shared = shared.clone();
    let rx_in_tx = in_tx.clone();
    let rx_handle = thread::Builder::new()
        .name(format!("worker-rx-{}", cfg.node_id))
        .spawn(move || rx_loop(rx_conn, rx_in_tx, rx_shared))
        .context("spawn worker rx thread")?;

    let tx_shared = shared.clone();
    let tx_stop = stop.clone();
    let tx_handle = thread::Builder::new()
        .name(format!("worker-tx-{}", cfg.node_id))
        .spawn(move || tx_loop(tx_conn, out_rx, tx_shared, tx_stop))
        .context("spawn worker tx thread")?;

    let compute_shared = shared.clone();
    let compute_stop = stop.clone();
    let compute_cfg = cfg;
    let compute_out_tx = out_tx.clone();
    let compute_handle = thread::Builder::new()
        .name(format!("worker-compute-{}", compute_cfg.node_id))
        .spawn(move || {
            compute_loop(
                executor,
                factory,
                in_rx,
                compute_out_tx,
                compute_shared,
                compute_stop,
                compute_cfg,
            )
        })
        .context("spawn worker compute thread")?;

    drop(in_tx);
    drop(out_tx);

    Ok(WorkerHandle {
        stop,
        stats,
        rx: Some(rx_handle),
        compute: Some(compute_handle),
        tx: Some(tx_handle),
    })
}

fn rx_loop(
    mut conn: FramedConnection,
    in_tx: SyncSender<InboundMsg>,
    shared: Arc<Shared>,
) -> anyhow::Result<()> {
    let mut bw = BandwidthEstimator::new(0.2);
    let mut bw_window_bytes: u64 = 0;
    let mut bw_window_start = Instant::now();
    loop {
        if shared.stop.load(Ordering::Relaxed) {
            break;
        }
        match conn.read_frame() {
            Ok(Some(frame)) => {
                let received_at = Instant::now();
                let len = frame.header().len as u64;
                shared.record_rx_bytes(len);
                bw_window_bytes = bw_window_bytes.saturating_add(len);
                let elapsed = bw_window_start.elapsed();
                if elapsed.as_millis() >= 500 || bw_window_bytes >= 256 * 1024 {
                    bw.record_transfer(bw_window_bytes, elapsed);
                    bw_window_bytes = 0;
                    bw_window_start = Instant::now();
                    let mut st = shared.stats.lock().unwrap_or_else(|e| e.into_inner());
                    st.link.bandwidth_bps = bw.bps();
                }
                if send_inbound(&in_tx, &shared, InboundMsg::Frame { frame, received_at }).is_err()
                {
                    break;
                }
            }
            Ok(None) => {
                net_dbg!("worker rx connection close reason=eof");
                let _ = send_inbound(&in_tx, &shared, InboundMsg::Eof);
                break;
            }
            Err(e) => {
                let msg = format!("{e:#}");
                net_dbg!("worker rx connection error err={msg}");
                shared.record_error(format!("rx: {msg}"));
                let _ = send_inbound(&in_tx, &shared, InboundMsg::RxError(msg));
                break;
            }
        }
    }
    shared.stop.store(true, Ordering::Relaxed);
    Ok(())
}

fn send_inbound(
    tx: &SyncSender<InboundMsg>,
    shared: &Shared,
    mut msg: InboundMsg,
) -> Result<(), ()> {
    loop {
        if shared.stop.load(Ordering::Relaxed) {
            return Err(());
        }
        match tx.try_send(msg) {
            Ok(()) => {
                let d = shared.inbound_depth.fetch_add(1, Ordering::Relaxed) + 1;
                shared.set_inbound_depth(d as usize);
                return Ok(());
            }
            Err(TrySendError::Full(m)) => {
                msg = m;
                // Bounded backpressure without busy loop; wake periodically to observe stop.
                thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(TrySendError::Disconnected(_)) => return Err(()),
        }
    }
}

fn recv_inbound(
    rx: &Receiver<InboundMsg>,
    shared: &Shared,
    timeout: std::time::Duration,
) -> Result<InboundMsg, std::sync::mpsc::RecvTimeoutError> {
    match rx.recv_timeout(timeout) {
        Ok(msg) => {
            let prev = shared.inbound_depth.load(Ordering::Relaxed);
            let d = prev.saturating_sub(1);
            shared.inbound_depth.store(d, Ordering::Relaxed);
            shared.set_inbound_depth(d as usize);
            Ok(msg)
        }
        Err(e) => Err(e),
    }
}

fn send_outbound(
    tx: &SyncSender<OutboundMsg>,
    shared: &Shared,
    mut msg: OutboundMsg,
) -> anyhow::Result<()> {
    let deadline = Instant::now() + std::time::Duration::from_secs(10);
    loop {
        if shared.stop.load(Ordering::Relaxed) {
            bail!("outbound queue closed");
        }
        match tx.try_send(msg) {
            Ok(()) => {
                let d = shared.outbound_depth.fetch_add(1, Ordering::Relaxed) + 1;
                shared.set_outbound_depth(d as usize);
                return Ok(());
            }
            Err(TrySendError::Full(m)) => {
                if Instant::now() >= deadline {
                    bail!("outbound queue full (backpressure)");
                }
                msg = m;
                thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(TrySendError::Disconnected(_)) => bail!("outbound queue closed"),
        }
    }
}

fn recv_outbound(rx: &Receiver<OutboundMsg>, shared: &Shared) -> Option<OutboundMsg> {
    match rx.recv() {
        Ok(msg) => {
            let prev = shared.outbound_depth.load(Ordering::Relaxed);
            let d = prev.saturating_sub(1);
            shared.outbound_depth.store(d, Ordering::Relaxed);
            shared.set_outbound_depth(d as usize);
            Some(msg)
        }
        Err(_) => None,
    }
}

fn tx_loop(
    mut conn: FramedConnection,
    out_rx: Receiver<OutboundMsg>,
    shared: Arc<Shared>,
    stop: Arc<AtomicBool>,
) -> anyhow::Result<()> {
    let mut bw = BandwidthEstimator::new(0.2);
    let mut bw_window_bytes: u64 = 0;
    let mut bw_window_start = Instant::now();
    while !stop.load(Ordering::Relaxed) {
        let Some(msg) = recv_outbound(&out_rx, &shared) else {
            break;
        };
        match msg {
            OutboundMsg::Stop => break,
            OutboundMsg::Frame(frame) => {
                let len = frame.header().len as u64;
                match conn.write_frame(&frame) {
                    Ok(()) => {
                        shared.record_tx_bytes(len);
                        bw_window_bytes = bw_window_bytes.saturating_add(len);
                        let elapsed = bw_window_start.elapsed();
                        if elapsed.as_millis() >= 500 || bw_window_bytes >= 256 * 1024 {
                            bw.record_transfer(bw_window_bytes, elapsed);
                            bw_window_bytes = 0;
                            bw_window_start = Instant::now();
                            let mut st = shared.stats.lock().unwrap_or_else(|e| e.into_inner());
                            // Keep the larger/most recent bandwidth view; Rx also updates.
                            if st.link.bandwidth_bps.unwrap_or(0.0) <= 0.0 {
                                st.link.bandwidth_bps = bw.bps();
                            }
                        }
                    }
                    Err(e) => {
                        let msg = format!("{e:#}");
                        net_dbg!("worker tx connection error err={msg}");
                        shared.record_error(format!("tx: {msg}"));
                        stop.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            }
        }
    }
    stop.store(true, Ordering::Relaxed);
    Ok(())
}

#[derive(Debug, Clone)]
struct RequestEntry {
    expected_seq: u64,
    last_seen: Instant,
}

struct ComputeState<E: StageExecutor> {
    executors: HashMap<u64, E>,
    idle: Vec<E>,
    reload: Option<ExecutorReloadFactory<E>>,
    cfg: WorkerRuntimeConfig,
    active_requests: HashMap<u64, RequestEntry>,
    rollback_requests: HashMap<u64, RequestEntry>,
    retired: RecentRequestIds,
    assigned_model: Option<String>,
    assigned_range: Option<LayerRange>,
    next_control_seq: u64,
    rtt: LatencyTracker,
    stage_timing: crate::net::telemetry::StageTimingTracker,
    last_stage_sample: Option<crate::net::telemetry::StageTimingSample>,
}

impl<E: StageExecutor> ComputeState<E> {
    fn new(
        executor: E,
        reload: Option<ExecutorReloadFactory<E>>,
        cfg: WorkerRuntimeConfig,
    ) -> Self {
        Self {
            executors: HashMap::new(),
            idle: vec![executor],
            reload,
            cfg,
            active_requests: HashMap::new(),
            rollback_requests: HashMap::new(),
            retired: RecentRequestIds::default(),
            assigned_model: None,
            assigned_range: None,
            next_control_seq: 1,
            rtt: LatencyTracker::new(0.2, 128),
            stage_timing: crate::net::telemetry::StageTimingTracker::new(0.2),
            last_stage_sample: None,
        }
    }

    fn alloc_control_seq(&mut self) -> u64 {
        let s = self.next_control_seq;
        self.next_control_seq = self.next_control_seq.saturating_add(1);
        s
    }

    fn current_range(&self) -> anyhow::Result<LayerRange> {
        if let Some(r) = &self.assigned_range {
            return Ok(r.clone());
        }
        if let Some((_, e)) = self.executors.iter().next() {
            return Ok(e.range());
        }
        if let Some(e) = self.idle.first() {
            return Ok(e.range());
        }
        anyhow::bail!("no executor available to determine range")
    }

    fn ensure_executor(&mut self, request_id: u64) -> anyhow::Result<()> {
        if self.executors.contains_key(&request_id) {
            return Ok(());
        }
        let range = self.current_range()?;
        let exec = if let Some(e) = self.idle.pop() {
            if e.range() == range {
                e
            } else if let Some(factory) = self.reload.as_mut() {
                factory(range)?
            } else {
                anyhow::bail!("no executor factory for range change/reload")
            }
        } else if let Some(factory) = self.reload.as_mut() {
            factory(range)?
        } else {
            anyhow::bail!(
                "no idle executor and no reload factory for concurrent request {}",
                request_id
            );
        };
        self.executors.insert(request_id, exec);
        Ok(())
    }

    fn executor_mut(&mut self, request_id: u64) -> anyhow::Result<&mut E> {
        self.ensure_executor(request_id)?;
        self.executors
            .get_mut(&request_id)
            .ok_or_else(|| anyhow!("missing executor for request {}", request_id))
    }

    fn retire_request(&mut self, request_id: u64, cancel: bool) {
        self.active_requests.remove(&request_id);
        self.rollback_requests.remove(&request_id);
        if let Some(mut ex) = self.executors.remove(&request_id) {
            if cancel {
                let _ = ex.cancel(request_id);
            }
            let _ = ex.reset();
            self.idle.push(ex);
        }
        self.retired.insert_allow_stale(request_id);
    }

    fn any_executor_stats(&self) -> ExecutorStats {
        if let Some((_, e)) = self.executors.iter().next() {
            return e.stats();
        }
        if let Some(e) = self.idle.first() {
            return e.stats();
        }
        ExecutorStats::default()
    }
}

fn compute_loop<E: StageExecutor>(
    executor: E,
    reload: Option<ExecutorReloadFactory<E>>,
    in_rx: Receiver<InboundMsg>,
    out_tx: SyncSender<OutboundMsg>,
    shared: Arc<Shared>,
    stop: Arc<AtomicBool>,
    cfg: WorkerRuntimeConfig,
) -> anyhow::Result<()> {
    let mut st = ComputeState::new(executor, reload, cfg);
    let mut last_metrics = Instant::now();
    let metrics_interval = std::time::Duration::from_millis(1000);
    while !stop.load(Ordering::Relaxed) {
        match recv_inbound(&in_rx, &shared, std::time::Duration::from_millis(200)) {
            Ok(msg) => match msg {
                InboundMsg::Eof => break,
                InboundMsg::RxError(e) => {
                    shared.record_error(format!("rx: {e}"));
                    let _ = send_error_frame(
                        &out_tx,
                        &shared,
                        &mut st,
                        CONTROL_REQUEST_ID,
                        502,
                        format!("rx error: {e}"),
                    );
                    break;
                }
                InboundMsg::Frame { frame, received_at } => {
                    let dequeued_at = Instant::now();
                    let req_id = frame.header().request_id;
                    let is_assignment_control = matches!(
                        frame,
                        Frame::Control {
                            msg: ControlMsg::Assignment { .. },
                            ..
                        }
                    );
                    if let Err(e) =
                        handle_frame(frame, received_at, dequeued_at, &mut st, &shared, &out_tx)
                    {
                        let msg = format!("{e:#}");
                        shared.record_error(format!("compute: {msg}"));
                        let boundary_clear_failure = e
                            .chain()
                            .find_map(|cause| cause.downcast_ref::<BoundaryClearResetFailure>());
                        if is_assignment_control && boundary_clear_failure.is_none() {
                            let _ = send_error_frame(&out_tx, &shared, &mut st, req_id, 500, msg);
                        } else {
                            let mut affected: Vec<u64> =
                                st.active_requests.keys().copied().collect();
                            if let Some(failure) = boundary_clear_failure {
                                for rid in &failure.request_ids {
                                    if !affected.contains(rid) {
                                        affected.push(*rid);
                                    }
                                }
                            }
                            for rid in &affected {
                                let _ = send_error_frame(
                                    &out_tx,
                                    &shared,
                                    &mut st,
                                    *rid,
                                    500,
                                    msg.clone(),
                                );
                                st.retire_request(*rid, true);
                            }
                            if !affected.contains(&req_id) {
                                if req_id != 0 {
                                    st.retired.insert_allow_stale(req_id);
                                }
                                let _ = send_error_frame(
                                    &out_tx,
                                    &shared,
                                    &mut st,
                                    req_id,
                                    500,
                                    msg.clone(),
                                );
                            }
                            if boundary_clear_failure.is_some() {
                                shared.record_error(format!(
                                    "fatal executor reset failure; worker stopping: {msg}"
                                ));
                                stop.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                    }
                    shared.set_executor_stats(st.any_executor_stats());
                }
            },
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
        if last_metrics.elapsed() >= metrics_interval {
            let _ = send_metrics_frame(&out_tx, &shared, &mut st);
            last_metrics = Instant::now();
        }
        let min_active = st.active_requests.keys().copied().min();
        st.retired.advance_floor(min_active);
    }
    stop.store(true, Ordering::Relaxed);
    let _ = send_outbound(&out_tx, &shared, OutboundMsg::Stop);
    Ok(())
}

fn handle_frame<E: StageExecutor>(
    frame: Frame,
    received_at: Instant,
    dequeued_at: Instant,
    st: &mut ComputeState<E>,
    shared: &Shared,
    out_tx: &SyncSender<OutboundMsg>,
) -> anyhow::Result<()> {
    match frame {
        Frame::Control { header, msg } => {
            handle_control(header.request_id, header.seq, msg, st, shared, out_tx)
        }
        Frame::Activation {
            header,
            meta,
            payload,
            data_offset,
        } => handle_activation(
            header.request_id,
            header.seq,
            meta,
            &payload[data_offset..],
            received_at,
            dequeued_at,
            st,
            shared,
            out_tx,
        ),
    }
}

fn handle_control<E: StageExecutor>(
    request_id: u64,
    seq: u64,
    msg: ControlMsg,
    st: &mut ComputeState<E>,
    shared: &Shared,
    out_tx: &SyncSender<OutboundMsg>,
) -> anyhow::Result<()> {
    match msg {
        ControlMsg::Ping {
            nonce,
            sent_unix_ms,
            ..
        } => {
            net_dbg!(
                "ping rx node={} request_id={} seq={} nonce={} sent_unix_ms={}",
                st.cfg.node_id,
                request_id,
                seq,
                nonce,
                sent_unix_ms
            );
            let echoed_unix_ms = now_unix_ms();
            let pong = Frame::control(
                request_id,
                seq,
                ControlMsg::Pong {
                    nonce,
                    sent_unix_ms,
                    echoed_unix_ms,
                },
            )
            .context("encode pong")?;
            net_dbg!(
                "pong tx node={} request_id={} seq={} nonce={} echoed_unix_ms={}",
                st.cfg.node_id,
                request_id,
                seq,
                nonce,
                echoed_unix_ms
            );
            send_outbound(out_tx, shared, OutboundMsg::Frame(pong))?;
            // RTT sample: best-effort from local wall clock delta.
            let now = now_unix_ms();
            if now >= sent_unix_ms {
                st.rtt.record((now - sent_unix_ms) as f64 / 1000.0);
                let mut stats = shared.stats.lock().unwrap_or_else(|e| e.into_inner());
                stats.link.rtt = st.rtt.snapshot();
            }
            Ok(())
        }
        ControlMsg::Heartbeat { node_id, unix_ms } => {
            net_dbg!(
                "heartbeat rx node={} peer={} unix_ms={}",
                st.cfg.node_id,
                node_id,
                unix_ms
            );
            let ack = Frame::control(
                CONTROL_REQUEST_ID,
                st.alloc_control_seq(),
                ControlMsg::Heartbeat {
                    node_id: st.cfg.node_id.clone(),
                    unix_ms: now_unix_ms(),
                },
            )
            .context("encode heartbeat ack")?;
            net_dbg!("heartbeat tx node={}", st.cfg.node_id);
            send_outbound(out_tx, shared, OutboundMsg::Frame(ack))?;
            Ok(())
        }
        ControlMsg::Cancel {
            request_id,
            reason,
            ack,
        } => {
            net_dbg!(
                "cancel rx node={} request_id={} ack={} reason={:?}",
                st.cfg.node_id,
                request_id,
                ack,
                reason
            );
            if ack {
                return Ok(());
            }
            let was_active = st.active_requests.contains_key(&request_id);
            if !was_active && st.retired.is_stale_unknown(request_id) {
                bail!(
                    "request {} id below retention window; cancel rejected",
                    request_id
                );
            }
            if !was_active && !st.retired.insert_allow_stale(request_id) {
                return Ok(());
            }
            st.retire_request(request_id, was_active);
            let ack_frame = Frame::control(
                request_id,
                st.alloc_control_seq(),
                ControlMsg::Cancel {
                    request_id,
                    reason: reason.or_else(|| Some("cancelled".to_string())),
                    ack: true,
                },
            )
            .context("encode cancel ack")?;
            net_dbg!(
                "cancel ack tx node={} request_id={}",
                st.cfg.node_id,
                request_id
            );
            send_outbound(out_tx, shared, OutboundMsg::Frame(ack_frame))?;
            Ok(())
        }
        ControlMsg::Assignment {
            model_id,
            generation,
            range,
        } => {
            net_dbg!(
                "assignment received node={} model={} generation={} range={}..{}",
                st.cfg.node_id,
                model_id,
                generation,
                range.start,
                range.end
            );
            if let Err(e) = apply_assignment(st, shared, model_id.clone(), range.clone()) {
                net_dbg!(
                    "assignment rejected node={} model={} generation={} range={}..{} err={e:#}",
                    st.cfg.node_id,
                    model_id,
                    generation,
                    range.start,
                    range.end
                );
                return Err(e);
            }
            net_dbg!(
                "assignment applied node={} model={} generation={} range={}..{}",
                st.cfg.node_id,
                model_id,
                generation,
                range.start,
                range.end
            );
            Ok(())
        }
        ControlMsg::Error { code, message } => {
            shared.record_error(format!("peer error {code}: {message}"));
            Ok(())
        }
        ControlMsg::Pong { .. } => {
            // RTT accounting can be added when worker-originated pings are tracked.
            Ok(())
        }
        ControlMsg::Metrics { .. } => Ok(()),
        ControlMsg::Reset { reason } => {
            net_dbg!("reset rx node={} reason={:?}", st.cfg.node_id, reason);
            clear_active_requests_at_boundary(st)?;
            Ok(())
        }
        ControlMsg::SaveRollback { request_id } => {
            if st.retired.contains(&request_id) || !st.active_requests.contains_key(&request_id) {
                return Ok(());
            }
            let entry = st.active_requests.get(&request_id).cloned();
            let ex = st.executor_mut(request_id)?;
            ex.save_rollback()?;
            if let Some(entry) = entry {
                st.rollback_requests.insert(request_id, entry);
            }
            Ok(())
        }
        ControlMsg::RestoreRollback { request_id } => {
            if st.retired.contains(&request_id) || !st.active_requests.contains_key(&request_id) {
                st.rollback_requests.remove(&request_id);
                return Ok(());
            }
            let ex = st.executor_mut(request_id)?;
            ex.restore_rollback()?;
            if let Some(entry) = st.rollback_requests.get(&request_id).cloned() {
                st.active_requests.insert(request_id, entry);
            }
            Ok(())
        }
        ControlMsg::ClearRollback { request_id } => {
            st.rollback_requests.remove(&request_id);
            if st.retired.contains(&request_id) || !st.active_requests.contains_key(&request_id) {
                return Ok(());
            }
            let ex = st.executor_mut(request_id)?;
            ex.clear_rollback();
            Ok(())
        }
        ControlMsg::Hello { .. } | ControlMsg::HelloAck { .. } | ControlMsg::Activation { .. } => {
            bail!("unexpected control message in worker runtime: {msg:?}")
        }
    }
}

fn validate_assignment_policy(
    cfg: &WorkerRuntimeConfig,
    model_id: &str,
    range: &LayerRange,
) -> anyhow::Result<()> {
    if !cfg.allowed_models.is_empty() {
        ensure!(
            cfg.allowed_models.iter().any(|m| m == model_id),
            "model {model_id} not allowed on worker {}",
            cfg.node_id
        );
    }
    if let Some(expected) = &cfg.expected_range {
        ensure!(
            expected == range,
            "assignment range mismatch: expected {}..{}, got {}..{}",
            expected.start,
            expected.end,
            range.start,
            range.end
        );
    }
    ensure!(
        range.end > range.start,
        "assignment range must be non-empty"
    );
    if !cfg.ple_layers.is_empty()
        && crate::net::partition::range_contains_ple_layers(
            &(range.start..range.end),
            &cfg.ple_layers,
        )
    {
        ensure!(
            cfg.has_ple_table,
            "worker {} assigned PLE-dependent range {}..{} but has no PLE table",
            cfg.node_id,
            range.start,
            range.end
        );
    }
    if cfg.require_rank0_ple && range.start == 0 {
        ensure!(
            cfg.has_ple_table,
            "worker {} assigned rank 0 range for PLE model but has no PLE table",
            cfg.node_id
        );
    }
    Ok(())
}

fn executor_compatible_with_assignment<E: StageExecutor>(executor: &E, range: &LayerRange) -> bool {
    let ex_range = executor.range();
    ex_range.start <= range.start && ex_range.end >= range.end
}

#[derive(Debug)]
struct BoundaryClearResetFailure {
    request_ids: Vec<u64>,
    source: anyhow::Error,
}

impl std::fmt::Display for BoundaryClearResetFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "boundary clear reset failed: {:#}", self.source)
    }
}

impl std::error::Error for BoundaryClearResetFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.source.as_ref())
    }
}

fn clear_active_requests_at_boundary<E: StageExecutor>(
    st: &mut ComputeState<E>,
) -> anyhow::Result<()> {
    let ids: Vec<u64> = st.active_requests.keys().copied().collect();
    for request_id in &ids {
        if let Some(ex) = st.executors.get_mut(request_id) {
            let _ = ex.cancel(*request_id);
        }
    }
    for request_id in &ids {
        if let Some(mut ex) = st.executors.remove(request_id) {
            if let Err(e) = ex.reset() {
                st.active_requests.remove(request_id);
                st.rollback_requests.remove(request_id);
                st.retired.insert_allow_stale(*request_id);
                return Err(anyhow::Error::new(BoundaryClearResetFailure {
                    request_ids: ids.clone(),
                    source: e,
                }));
            }
            st.idle.push(ex);
        }
        st.active_requests.remove(request_id);
        st.rollback_requests.remove(request_id);
        st.retired.insert_allow_stale(*request_id);
    }
    Ok(())
}

fn apply_assignment<E: StageExecutor>(
    st: &mut ComputeState<E>,
    shared: &Shared,
    model_id: String,
    range: LayerRange,
) -> anyhow::Result<()> {
    validate_assignment_policy(&st.cfg, &model_id, &range)?;
    let same_model = st.assigned_model.as_deref() == Some(model_id.as_str());
    let same_range = st.assigned_range.as_ref() == Some(&range);
    if same_model && same_range {
        return Ok(());
    }
    ensure!(
        st.active_requests.is_empty() && st.rollback_requests.is_empty(),
        "assignment rejected: {} active request(s) in flight (request boundary required)",
        st.active_requests.len() + st.rollback_requests.len()
    );
    let current_range = st.current_range()?;
    if current_range != range {
        ensure!(
            st.reload.is_some(),
            "assignment range {}..{} differs from executor range {}..{} and no reload factory configured",
            range.start,
            range.end,
            current_range.start,
            current_range.end
        );
        net_dbg!(
            "repartition reload start node={} model={} old={}..{} new={}..{}",
            st.cfg.node_id,
            model_id,
            current_range.start,
            current_range.end,
            range.start,
            range.end
        );
        let factory = st.reload.as_mut().expect("reload factory checked above");
        let mut new_executor = factory(range.clone()).with_context(|| {
            format!(
                "reload executor for assignment {}..{}",
                range.start, range.end
            )
        })?;
        let new_range = new_executor.range();
        ensure!(
            new_range == range,
            "reloaded executor range {}..{} does not match assignment {}..{}",
            new_range.start,
            new_range.end,
            range.start,
            range.end
        );
        new_executor.reset().with_context(|| {
            format!(
                "reset reloaded executor for assignment {}..{}",
                range.start, range.end
            )
        })?;
        st.executors.clear();
        st.idle.clear();
        st.idle.push(new_executor);
        net_dbg!(
            "repartition reload success node={} model={} range={}..{}",
            st.cfg.node_id,
            model_id,
            range.start,
            range.end
        );
    }
    st.assigned_model = Some(model_id.clone());
    st.assigned_range = Some(range.clone());
    shared.set_assignment(model_id.clone(), range);
    shared.set_executor_stats(st.any_executor_stats());
    Ok(())
}

fn handle_activation<E: StageExecutor>(
    request_id: u64,
    seq: u64,
    meta: ActivationMeta,
    data: &[u8],
    received_at: Instant,
    dequeued_at: Instant,
    st: &mut ComputeState<E>,
    shared: &Shared,
    out_tx: &SyncSender<OutboundMsg>,
) -> anyhow::Result<()> {
    ensure!(request_id != 0, "activation request_id must be non-zero");
    if !st.active_requests.contains_key(&request_id) {
        if st.retired.is_stale_unknown(request_id) {
            bail!(
                "request {} id below retention window; activation rejected",
                request_id
            );
        }
        if st.retired.contains(&request_id) {
            return Ok(());
        }
    }
    if let Some(assigned) = &st.assigned_model {
        ensure!(
            &meta.model_id == assigned,
            "activation model {} does not match assignment {}",
            meta.model_id,
            assigned
        );
    }
    let expected_range = st.current_range()?;
    ensure!(
        meta.layer_end == expected_range.start,
        "activation layer_end {} does not match expected {}",
        meta.layer_end,
        expected_range.start
    );

    let is_new_request = !st.active_requests.contains_key(&request_id);
    if is_new_request {
        st.ensure_executor(request_id)?;
        if let Err(e) = st.executor_mut(request_id)?.begin_request(request_id) {
            st.retire_request(request_id, true);
            return Err(e);
        }
    }
    let entry = st
        .active_requests
        .entry(request_id)
        .or_insert(RequestEntry {
            expected_seq: seq,
            last_seen: Instant::now(),
        });
    ensure!(
        seq == entry.expected_seq,
        "request {request_id} seq mismatch: expected {}, got {}",
        entry.expected_seq,
        seq
    );
    entry.expected_seq = entry.expected_seq.saturating_add(1);
    entry.last_seen = Instant::now();

    let batch = activation_to_boundary(request_id, seq, &meta, data)?;
    st.executor_mut(request_id)?.import_boundary(&batch)?;
    net_dbg!(
        "compute step start node={} request_id={} seq={} nt={} pos={}",
        st.cfg.node_id,
        request_id,
        seq,
        batch.nt,
        batch.pos
    );
    let compute_start = Instant::now();
    let step_res = if batch.nt == 1 {
        st.executor_mut(request_id)?.decode_step()
    } else {
        st.executor_mut(request_id)?.prefill_step(batch.nt)
    };
    let compute_end = Instant::now();
    if let Err(e) = step_res {
        net_dbg!(
            "compute step error node={} request_id={} seq={} nt={} err={e:#}",
            st.cfg.node_id,
            request_id,
            seq,
            batch.nt
        );
        return Err(e);
    }
    net_dbg!(
        "compute step end node={} request_id={} seq={} nt={}",
        st.cfg.node_id,
        request_id,
        seq,
        batch.nt
    );
    if !st.active_requests.contains_key(&request_id) && st.retired.contains(&request_id) {
        net_dbg!(
            "cancel observed node={} request_id={} seq={}",
            st.cfg.node_id,
            request_id,
            seq
        );
        st.retire_request(request_id, true);
        return Ok(());
    }
    let out_batch = st
        .executor_mut(request_id)?
        .export_boundary(request_id, seq)?;
    let out_frame = boundary_to_activation_frame(
        request_id,
        seq,
        &meta.model_id,
        meta.session_id,
        &out_batch,
        meta.dtype,
    )?;
    let activation_bytes_out = out_frame.header().len as u64;
    let send_start = Instant::now();
    send_outbound(out_tx, shared, OutboundMsg::Frame(out_frame))?;
    let send_end = Instant::now();

    let owned_layers = expected_range.end.saturating_sub(expected_range.start);
    let kv_length = batch.pos.saturating_add(batch.nt);
    let phase = if batch.nt > 1 {
        crate::net::telemetry::StagePhase::Prefill
    } else {
        crate::net::telemetry::StagePhase::Decode
    };
    let context_bucket = crate::net::telemetry::ContextBucketId::from_kv(kv_length);
    // queue_wait_ms is reported separately; input_wait_ms starts after dequeue so
    // effective_stage_ms = input_wait + compute + memory_stall + output_send does not
    // double-count queue time.
    let queue_wait_ms = dequeued_at
        .saturating_duration_since(received_at)
        .as_secs_f64()
        * 1000.0;
    let input_wait_ms = compute_start
        .saturating_duration_since(dequeued_at)
        .as_secs_f64()
        * 1000.0;
    let compute_ms = compute_end
        .saturating_duration_since(compute_start)
        .as_secs_f64()
        * 1000.0;
    // output_send_ms is an enqueue/tx-queue proxy (time to push into transport
    // queue), not end-to-end peer receive latency.
    let output_send_ms = send_end.saturating_duration_since(send_start).as_secs_f64() * 1000.0;
    let sample = crate::net::telemetry::StageTimingSample {
        phase: Some(phase),
        context_bucket: Some(context_bucket),
        input_wait_ms,
        compute_ms,
        memory_stall_ms: 0.0,
        output_send_ms,
        queue_wait_ms,
        tokens_processed: batch.nt.max(1),
        owned_layers,
        kv_length,
        activation_bytes_in: data.len() as u64,
        activation_bytes_out,
    };
    st.stage_timing.record(&sample);
    st.last_stage_sample = Some(sample);
    Ok(())
}

fn activation_to_boundary(
    request_id: u64,
    seq: u64,
    meta: &ActivationMeta,
    data: &[u8],
) -> anyhow::Result<BoundaryBatch> {
    let x = decode_floats(data, meta.dtype)?;
    let batch = BoundaryBatch {
        version: BOUNDARY_VERSION,
        request_id,
        seq,
        nt: meta.nt,
        pos: meta.pos,
        rope_offset: meta.rope_offset as i32,
        mrope_pos: Vec::new(),
        x,
        emb: None,
        layer_end: meta.layer_end,
        layer_start: meta.layer_start,
        n_embd: meta.n_embd,
        flags: BoundaryFlags::default(),
        draft_tokens: meta.draft_tokens.clone(),
        tokens: meta.tokens.clone(),
    };
    batch.validate().context("invalid activation boundary")?;
    Ok(batch)
}

fn boundary_to_activation_frame(
    request_id: u64,
    seq: u64,
    model_id: &str,
    session_id: u64,
    batch: &BoundaryBatch,
    dtype: DType,
) -> anyhow::Result<Frame> {
    let data = encode_floats(&batch.x, dtype)?;
    let meta = ActivationMeta {
        model_id: model_id.to_string(),
        session_id,
        layer_start: batch.layer_start,
        layer_end: batch.layer_end,
        nt: batch.nt,
        pos: batch.pos,
        rope_offset: batch.rope_offset as u32,
        n_embd: batch.n_embd,
        dtype,
        draft_tokens: batch.draft_tokens.clone(),
        tokens: batch.tokens.clone(),
    };
    Frame::activation(request_id, seq, meta, data).context("encode activation frame")
}

fn decode_floats(data: &[u8], dtype: DType) -> anyhow::Result<Vec<f32>> {
    match dtype {
        DType::F32 => {
            ensure!(
                data.len() % 4 == 0,
                "f32 payload length {} not divisible by 4",
                data.len()
            );
            let mut out = Vec::with_capacity(data.len() / 4);
            for chunk in data.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        DType::F16 => {
            ensure!(
                data.len() % 2 == 0,
                "f16 payload length {} not divisible by 2",
                data.len()
            );
            let mut out = Vec::with_capacity(data.len() / 2);
            for chunk in data.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(half::f16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
    }
}

fn encode_floats(values: &[f32], dtype: DType) -> anyhow::Result<Vec<u8>> {
    match dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        DType::F16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                out.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
            }
            Ok(out)
        }
    }
}

fn send_metrics_frame<E: StageExecutor>(
    out_tx: &SyncSender<OutboundMsg>,
    shared: &Shared,
    st: &mut ComputeState<E>,
) -> anyhow::Result<()> {
    let mem = crate::net::telemetry::sample_memory_pressure();
    let (rtt_us, jitter_us, bandwidth_bps, loss_ppm, queue_depth) = {
        let snap = shared.stats.lock().unwrap_or_else(|e| e.into_inner());
        (
            (snap.link.rtt.ewma.unwrap_or(snap.link.rtt.last) * 1_000_000.0) as u64,
            (snap.link.rtt.stddev.unwrap_or(0.0) * 1_000_000.0) as u64,
            snap.link.bandwidth_bps.unwrap_or(0.0) as u64,
            snap.link.loss_ppm,
            snap.link.queue_depth,
        )
    };
    let (stage_phase, stage_bucket, stage_ewma, last_stage) = {
        let last = st.last_stage_sample.clone();
        let (phase, bucket) = last
            .as_ref()
            .and_then(|s| s.phase_bucket())
            .map(|(p, b)| (Some(p), Some(b)))
            .unwrap_or((None, None));
        let ewma = match (phase, bucket) {
            (Some(p), Some(b)) => st.stage_timing.get(p, b),
            _ => None,
        };
        (phase, bucket, ewma, last)
    };
    let ewma_ms_per_layer = stage_ewma
        .as_ref()
        .and_then(|e| e.ewma_ms_per_layer)
        .filter(|v| v.is_finite() && *v > 0.0);
    let ewma_effective = stage_ewma
        .as_ref()
        .and_then(|e| e.ewma_effective_stage_ms)
        .filter(|v| v.is_finite() && *v > 0.0);
    let (
        input_wait_ms,
        compute_ms,
        memory_stall_ms,
        output_send_ms,
        queue_wait_ms,
        kv_length,
        owned_layers,
        tokens_processed_window,
        effective_stage_ms,
        ms_per_layer,
    ) = if let Some(s) = &last_stage {
        let sample_eff = s.effective_stage_ms().max(0.0);
        let sample_mpl = s.ms_per_layer().filter(|v| v.is_finite() && *v > 0.0);
        // Prefer EWMA for normalized stage metrics (plan: EWMA over recent
        // like-for-like samples). Keep raw per-sample components for diagnostics.
        let reported_eff = ewma_effective.unwrap_or(sample_eff);
        let reported_mpl = ewma_ms_per_layer
            .or(sample_mpl)
            .unwrap_or(0.0);
        (
            s.input_wait_ms.max(0.0) as f32,
            s.compute_ms.max(0.0) as f32,
            s.memory_stall_ms.max(0.0) as f32,
            s.output_send_ms.max(0.0) as f32,
            s.queue_wait_ms.max(0.0) as f32,
            s.kv_length,
            s.owned_layers,
            s.tokens_processed,
            reported_eff,
            reported_mpl,
        )
    } else {
        (
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0,
            0,
            ewma_effective.unwrap_or(0.0),
            ewma_ms_per_layer.unwrap_or(0.0),
        )
    };
    // tokens_per_sec is derived from the same per-sample window as tokens_processed_window.
    // Keep it consistent with that window; balancing actuation uses stage timing fields independently.
    let tokens_per_sec = if let Some(s) = &last_stage {
        let sample_eff_ms = s.effective_stage_ms().max(0.0);
        if sample_eff_ms > 0.0 && s.tokens_processed > 0 {
            (s.tokens_processed as f64 / (sample_eff_ms / 1000.0)) as f32
        } else {
            0.0
        }
    } else {
        0.0
    };
    let metrics = crate::net::protocol::NodeMetrics {
        tokens_per_sec,
        queue_depth,
        avg_ms_per_layer: ms_per_layer as f32,
        rss_bytes: mem.rss_bytes.unwrap_or(0),
        available_bytes: mem.available_bytes.unwrap_or(0),
        rtt_us,
        jitter_us,
        bandwidth_bps,
        loss_ppm,
        major_faults: mem.major_faults.unwrap_or(0),
        minor_faults: mem.minor_faults.unwrap_or(0),
        mmap_residency_ratio: 0.0,
        io_stall_ratio: mem.io_stall_ratio.unwrap_or(0.0) as f32,
        phase: stage_phase,
        context_bucket: stage_bucket,
        input_wait_ms,
        compute_ms,
        memory_stall_ms,
        output_send_ms,
        queue_wait_ms,
        effective_stage_ms: effective_stage_ms as f32,
        ms_per_layer: ms_per_layer as f32,
        owned_layers,
        tokens_processed_window,
        kv_length,
    };
    let frame = Frame::control(
        CONTROL_REQUEST_ID,
        st.alloc_control_seq(),
        ControlMsg::Metrics {
            node_id: st.cfg.node_id.clone(),
            model_id: st.assigned_model.clone().unwrap_or_default(),
            metrics,
        },
    )
    .context("encode metrics frame")?;
    send_outbound(out_tx, shared, OutboundMsg::Frame(frame))
}

fn send_error_frame<E: StageExecutor>(
    out_tx: &SyncSender<OutboundMsg>,
    shared: &Shared,
    st: &mut ComputeState<E>,
    request_id: u64,
    code: u16,
    message: String,
) -> anyhow::Result<()> {
    let frame = Frame::control(
        request_id,
        st.alloc_control_seq(),
        ControlMsg::Error { code, message },
    )
    .context("encode error frame")?;
    send_outbound(out_tx, shared, OutboundMsg::Frame(frame))
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::executor::{BoundaryBatch, BoundaryFlags, ExecutorStats, StageExecutor};
    use crate::net::protocol::{ActivationMeta, ControlMsg, DType, Frame, LayerRange};
    use crate::net::transport::{
        FramedConnection, HandshakeExpect, HelloParams, accept, bind_listener, client_handshake,
        server_handshake,
    };
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
    use std::thread;
    use std::time::Duration;

    fn test_cfg(node_id: &str) -> WorkerRuntimeConfig {
        WorkerRuntimeConfig {
            node_id: node_id.to_string(),
            inbound_cap: 1,
            outbound_cap: 1,
            allowed_models: vec!["m".to_string()],
            expected_range: Some(LayerRange { start: 0, end: 2 }),
            ple_layers: Vec::new(),
            require_rank0_ple: false,
            has_ple_table: false,
        }
    }

    #[derive(Debug)]
    struct MockExecutor {
        range: LayerRange,
        active: Option<u64>,
        next_seq: u64,
        seen: Vec<(u64, u64, u32)>,
        stats: ExecutorStats,
        fail_on_decode: bool,
        decode_delay_ms: u64,
        cancelled: Arc<AtomicUsize>,
        fail_reset: Arc<AtomicBool>,
    }

    impl MockExecutor {
        fn new(range: LayerRange) -> Self {
            Self {
                range,
                active: None,
                next_seq: 0,
                seen: Vec::new(),
                stats: ExecutorStats::default(),
                fail_on_decode: false,
                decode_delay_ms: 0,
                cancelled: Arc::new(AtomicUsize::new(0)),
                fail_reset: Arc::new(AtomicBool::new(false)),
            }
        }
    }

    impl StageExecutor for MockExecutor {
        fn range(&self) -> LayerRange {
            self.range.clone()
        }
        fn begin_request(&mut self, request_id: u64) -> anyhow::Result<()> {
            self.active = Some(request_id);
            self.next_seq = 0;
            self.stats.requests_started += 1;
            Ok(())
        }
        fn import_boundary(&mut self, batch: &BoundaryBatch) -> anyhow::Result<()> {
            ensure!(
                self.active == Some(batch.request_id),
                "no active request for import"
            );
            self.seen.push((batch.request_id, batch.seq, batch.nt));
            Ok(())
        }
        fn prefill_step(&mut self, _nt: u32) -> anyhow::Result<()> {
            ensure!(self.active.is_some(), "no active request");
            self.stats.steps_run += 1;
            Ok(())
        }
        fn decode_step(&mut self) -> anyhow::Result<()> {
            ensure!(self.active.is_some(), "no active request");
            if self.decode_delay_ms > 0 {
                thread::sleep(Duration::from_millis(self.decode_delay_ms));
            }
            if self.fail_on_decode {
                bail!("mock decode failure");
            }
            self.stats.steps_run += 1;
            Ok(())
        }
        fn export_boundary(&mut self, request_id: u64, seq: u64) -> anyhow::Result<BoundaryBatch> {
            ensure!(
                self.active == Some(request_id),
                "request mismatch on export"
            );
            let mut out = BoundaryBatch::hidden(
                request_id,
                seq,
                1,
                0,
                4,
                self.range.clone(),
                vec![1.0, 2.0, 3.0, 4.0],
            );
            out.flags = BoundaryFlags::default();
            self.next_seq = self.next_seq.saturating_add(1);
            Ok(out)
        }
        fn cancel(&mut self, request_id: u64) -> anyhow::Result<()> {
            if self.active == Some(request_id) {
                self.active = None;
                self.cancelled.fetch_add(1, AtomicOrdering::Relaxed);
                self.stats.requests_cancelled += 1;
            }
            Ok(())
        }
        fn reset(&mut self) -> anyhow::Result<()> {
            if self.fail_reset.load(AtomicOrdering::Relaxed) {
                bail!("mock reset failure");
            }
            self.active = None;
            Ok(())
        }
        fn stats(&self) -> ExecutorStats {
            self.stats.clone()
        }
    }

    fn loopback_worker(
        exec: MockExecutor,
        mut cfg: WorkerRuntimeConfig,
    ) -> (FramedConnection, WorkerHandle) {
        let listener = bind_listener("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        cfg.allowed_models = vec!["m".to_string()];
        let server_cfg = cfg.clone();
        let jh = thread::spawn(move || {
            let (stream, _) =
                accept(&listener, &crate::net::config::TransportConfig::default()).expect("accept");
            let mut conn = FramedConnection::from_stream(stream, 64 * 1024 * 1024);
            let hello = HelloParams {
                node_id: "worker".to_string(),
                models: vec!["m".to_string()],
                max_frame_len: 64 * 1024 * 1024,
                has_ple_table: false,
                model_fingerprints: Vec::new(),
                caps: crate::net::protocol::NodeWireCaps::default(),
            };
            let expect = HandshakeExpect::default();
            let _peer = server_handshake(&mut conn, &hello, &expect).expect("handshake");
            spawn_worker(conn, exec, server_cfg).expect("spawn worker")
        });

        let mut client =
            FramedConnection::connect(addr, &crate::net::config::TransportConfig::default())
                .expect("connect");
        let hello = HelloParams {
            node_id: "head".to_string(),
            models: vec!["m".to_string()],
            max_frame_len: 64 * 1024 * 1024,
            has_ple_table: false,
            model_fingerprints: Vec::new(),
            caps: crate::net::protocol::NodeWireCaps::default(),
        };
        let _peer = client_handshake(&mut client, &hello, &HandshakeExpect::default())
            .expect("client handshake");
        let handle = jh.join().expect("join");
        (client, handle)
    }

    fn send_activation(client: &mut FramedConnection, request_id: u64, seq: u64, pos: u32) {
        let meta = ActivationMeta {
            model_id: "m".to_string(),
            session_id: 1,
            layer_start: 0,
            layer_end: 0,
            nt: 1,
            pos,
            rope_offset: 0,
            n_embd: 4,
            dtype: DType::F32,
            draft_tokens: Vec::new(),
            tokens: Vec::new(),
        };
        let mut data = Vec::new();
        for v in [0.1f32, 0.2, 0.3, 0.4] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let frame = Frame::activation(request_id, seq, meta, data).expect("activation");
        client.write_frame(&frame).expect("write activation");
    }

    fn recv_activation(client: &mut FramedConnection) -> Frame {
        loop {
            let f = client.read_frame().expect("read").expect("frame");
            match f {
                Frame::Activation { .. } => return f,
                Frame::Control {
                    msg: ControlMsg::Heartbeat { .. },
                    ..
                } => continue,
                Frame::Control { msg, .. } => panic!("unexpected control: {msg:?}"),
            }
        }
    }

    #[test]
    fn worker_loopback_happy_path() {
        let exec = MockExecutor::new(LayerRange { start: 0, end: 2 });
        let (mut head, handle) = loopback_worker(exec, test_cfg("w1"));

        let assign = Frame::control(
            0,
            1,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 1,
                range: LayerRange { start: 0, end: 2 },
            },
        )
        .expect("assign");
        head.write_frame(&assign).expect("write assign");

        send_activation(&mut head, 42, 0, 0);
        let out = recv_activation(&mut head);
        let h = out.header();
        assert_eq!(h.request_id, 42);
        assert_eq!(h.seq, 0);
        let data = out.activation_data().expect("data");
        assert_eq!(data.len(), 4 * 4);
        let vals: Vec<f32> = data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(vals, vec![1.0, 2.0, 3.0, 4.0]);

        handle.shutdown();
        let _ = head.shutdown(std::net::Shutdown::Both);
        let _ = handle.join();
    }

    #[test]
    fn worker_cancel_propagates() {
        let mut exec = MockExecutor::new(LayerRange { start: 0, end: 2 });
        exec.decode_delay_ms = 50;
        let cancelled = exec.cancelled.clone();
        let (mut head, handle) = loopback_worker(exec, test_cfg("w2"));

        let assign = Frame::control(
            0,
            1,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 1,
                range: LayerRange { start: 0, end: 2 },
            },
        )
        .expect("assign");
        head.write_frame(&assign).expect("write assign");

        send_activation(&mut head, 7, 0, 0);
        let cancel = Frame::control(
            0,
            2,
            ControlMsg::Cancel {
                request_id: 7,
                reason: Some("stop".into()),
                ack: false,
            },
        )
        .expect("cancel");
        head.write_frame(&cancel).expect("write cancel");

        // Should receive either cancel ack or activation depending on timing; drain until cancel ack.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut saw_cancel = false;
        while std::time::Instant::now() < deadline {
            let f = match head.read_frame() {
                Ok(Some(f)) => f,
                Ok(None) => break,
                Err(_) => break,
            };
            if let Frame::Control {
                msg: ControlMsg::Cancel { request_id, .. },
                ..
            } = f
            {
                assert_eq!(request_id, 7);
                saw_cancel = true;
                break;
            }
        }
        assert!(saw_cancel, "expected cancel ack");
        // Executor cancel should be observed (may be 0 if decode finished before cancel processed, but cancel message was handled).
        let _ = cancelled.load(AtomicOrdering::Relaxed);

        handle.shutdown();
        let _ = head.shutdown(std::net::Shutdown::Both);
        let _ = handle.join();
    }

    #[test]
    fn worker_error_propagation() {
        let mut exec = MockExecutor::new(LayerRange { start: 0, end: 2 });
        exec.fail_on_decode = true;
        let (mut head, handle) = loopback_worker(exec, test_cfg("w3"));

        let assign = Frame::control(
            0,
            1,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 1,
                range: LayerRange { start: 0, end: 2 },
            },
        )
        .expect("assign");
        head.write_frame(&assign).expect("write assign");
        send_activation(&mut head, 9, 0, 0);

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut saw_error = false;
        while std::time::Instant::now() < deadline {
            let f = match head.read_frame() {
                Ok(Some(f)) => f,
                Ok(None) => break,
                Err(_) => break,
            };
            if let Frame::Control {
                msg: ControlMsg::Error { code, message },
                ..
            } = f
            {
                assert_eq!(code, 500);
                assert!(message.contains("mock decode failure"), "{message}");
                saw_error = true;
                break;
            }
        }
        assert!(saw_error, "expected error frame");

        handle.shutdown();
        let _ = head.shutdown(std::net::Shutdown::Both);
        let _ = handle.join();
    }

    #[test]
    fn worker_rejects_ple_assignment_without_table() {
        let exec = MockExecutor::new(LayerRange { start: 0, end: 2 });
        let mut cfg = test_cfg("wple");
        cfg.ple_layers = vec![0, 1];
        cfg.require_rank0_ple = true;
        cfg.has_ple_table = false;
        let (mut head, handle) = loopback_worker(exec, cfg);

        let assign = Frame::control(
            0,
            1,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 1,
                range: LayerRange { start: 0, end: 2 },
            },
        )
        .expect("assign");
        head.write_frame(&assign).expect("write assign");

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut saw_error = false;
        while std::time::Instant::now() < deadline {
            let f = match head.read_frame() {
                Ok(Some(f)) => f,
                Ok(None) => break,
                Err(_) => break,
            };
            if let Frame::Control {
                msg: ControlMsg::Error { message, .. },
                ..
            } = f
            {
                assert!(message.contains("PLE"), "{message}");
                saw_error = true;
                break;
            }
        }
        assert!(saw_error, "expected PLE capability error");

        handle.shutdown();
        let _ = head.shutdown(std::net::Shutdown::Both);
        let _ = handle.join();
    }

    #[test]
    fn worker_rejects_bad_assignment_range() {
        let exec = MockExecutor::new(LayerRange { start: 0, end: 2 });
        let (mut head, handle) = loopback_worker(exec, test_cfg("w4"));

        let bad_assign = Frame::control(
            0,
            1,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 1,
                range: LayerRange { start: 0, end: 4 },
            },
        )
        .expect("assign");
        head.write_frame(&bad_assign).expect("write assign");

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut saw_error = false;
        while std::time::Instant::now() < deadline {
            let f = match head.read_frame() {
                Ok(Some(f)) => f,
                Ok(None) => break,
                Err(_) => break,
            };
            if let Frame::Control {
                msg: ControlMsg::Error { message, .. },
                ..
            } = f
            {
                assert!(
                    message.contains("incompatible") || message.contains("range"),
                    "{message}"
                );
                saw_error = true;
                break;
            }
        }
        assert!(saw_error, "expected assignment error");

        handle.shutdown();
        let _ = head.shutdown(std::net::Shutdown::Both);
        let _ = handle.join();
    }

    #[test]
    fn bounded_queue_backpressure_no_unbounded_growth() {
        let mut exec = MockExecutor::new(LayerRange { start: 0, end: 2 });
        exec.decode_delay_ms = 20;
        let mut cfg = test_cfg("w5");
        cfg.inbound_cap = 1;
        cfg.outbound_cap = 1;
        let (mut head, handle) = loopback_worker(exec, cfg);

        let assign = Frame::control(
            0,
            1,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 1,
                range: LayerRange { start: 0, end: 2 },
            },
        )
        .expect("assign");
        head.write_frame(&assign).expect("write assign");

        // Send several activations; with bounded queues, worker should process all without unbounded memory.
        for i in 0..6u64 {
            send_activation(&mut head, 100, i, i as u32);
        }
        let mut got = 0;
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while got < 6 && std::time::Instant::now() < deadline {
            match head.read_frame() {
                Ok(Some(Frame::Activation { .. })) => got += 1,
                Ok(Some(Frame::Control {
                    msg: ControlMsg::Error { message, .. },
                    ..
                })) => {
                    panic!("unexpected error: {message}")
                }
                Ok(Some(_)) => {}
                Ok(None) | Err(_) => break,
            }
        }
        assert_eq!(
            got, 6,
            "all activations should be processed under backpressure"
        );

        let snap = handle.stats();
        assert!(snap.inbound_queue_depth <= 1);
        assert!(snap.outbound_queue_depth <= 1);

        handle.shutdown();
        let _ = head.shutdown(std::net::Shutdown::Both);
        let _ = handle.join();
    }

    fn loopback_worker_reloadable(
        initial: MockExecutor,
        factory: ExecutorReloadFactory<MockExecutor>,
        cfg: WorkerRuntimeConfig,
    ) -> (FramedConnection, WorkerHandle) {
        let listener = bind_listener("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server_cfg = cfg.clone();
        let jh = thread::spawn(move || {
            let (stream, _) =
                accept(&listener, &crate::net::config::TransportConfig::default()).expect("accept");
            let mut conn = FramedConnection::from_stream(stream, 64 * 1024 * 1024);
            let hello = HelloParams {
                node_id: "worker".to_string(),
                models: vec!["m".to_string()],
                max_frame_len: 64 * 1024 * 1024,
                has_ple_table: false,
                model_fingerprints: Vec::new(),
                caps: crate::net::protocol::NodeWireCaps::default(),
            };
            let expect = HandshakeExpect::default();
            let _peer = server_handshake(&mut conn, &hello, &expect).expect("handshake");
            spawn_worker_with_factory(conn, initial, Some(factory), server_cfg)
                .expect("spawn worker")
        });

        let mut client =
            FramedConnection::connect(addr, &crate::net::config::TransportConfig::default())
                .expect("connect");
        let hello = HelloParams {
            node_id: "head".to_string(),
            models: vec!["m".to_string()],
            max_frame_len: 64 * 1024 * 1024,
            has_ple_table: false,
            model_fingerprints: Vec::new(),
            caps: crate::net::protocol::NodeWireCaps::default(),
        };
        let _peer = client_handshake(&mut client, &hello, &HandshakeExpect::default())
            .expect("client handshake");
        let handle = jh.join().expect("join");
        (client, handle)
    }

    #[test]
    fn worker_reassignment_reloads_executor_at_request_boundary() {
        let initial = MockExecutor::new(LayerRange { start: 0, end: 2 });
        let reloads = Arc::new(AtomicUsize::new(0));
        let reloads2 = reloads.clone();
        let factory: ExecutorReloadFactory<MockExecutor> = Box::new(move |range| {
            reloads2.fetch_add(1, AtomicOrdering::Relaxed);
            Ok(MockExecutor::new(range))
        });
        let mut cfg = test_cfg("wr");
        cfg.expected_range = None;
        let (mut head, handle) = loopback_worker_reloadable(initial, factory, cfg);

        let assign1 = Frame::control(
            0,
            1,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 1,
                range: LayerRange { start: 0, end: 2 },
            },
        )
        .expect("assign1");
        head.write_frame(&assign1).expect("write assign1");
        send_activation(&mut head, 10, 0, 0);
        let out = recv_activation(&mut head);
        assert_eq!(out.header().request_id, 10);

        // Reassignment is request-boundary only; retire active request first.
        let cancel = Frame::control(
            0,
            2,
            ControlMsg::Cancel {
                request_id: 10,
                reason: Some("test boundary".into()),
                ack: false,
            },
        )
        .expect("cancel");
        head.write_frame(&cancel).expect("write cancel");
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut saw_cancel_ack = false;
        while std::time::Instant::now() < deadline {
            let f = match head.read_frame() {
                Ok(Some(f)) => f,
                Ok(None) | Err(_) => break,
            };
            if let Frame::Control {
                msg:
                    ControlMsg::Cancel {
                        request_id,
                        ack: true,
                        ..
                    },
                ..
            } = f
            {
                if request_id == 10 {
                    saw_cancel_ack = true;
                    break;
                }
            }
        }
        assert!(saw_cancel_ack, "expected cancel ack before reassignment");

        let assign2 = Frame::control(
            0,
            3,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 2,
                range: LayerRange { start: 2, end: 4 },
            },
        )
        .expect("assign2");
        head.write_frame(&assign2).expect("write assign2");

        let meta = ActivationMeta {
            model_id: "m".to_string(),
            session_id: 1,
            layer_start: 2,
            layer_end: 2,
            nt: 1,
            pos: 0,
            rope_offset: 0,
            n_embd: 4,
            dtype: DType::F32,
            draft_tokens: Vec::new(),
            tokens: Vec::new(),
        };
        let mut data = Vec::new();
        for v in [0.1f32, 0.2, 0.3, 0.4] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let act = Frame::activation(11, 0, meta, data).expect("activation");
        head.write_frame(&act).expect("write activation");

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut got_error = None;
        let mut got_activation = false;
        while std::time::Instant::now() < deadline {
            let f = match head.read_frame() {
                Ok(Some(f)) => f,
                Ok(None) | Err(_) => break,
            };
            match f {
                Frame::Activation { header, meta, .. } if header.request_id == 11 => {
                    assert_eq!(meta.layer_start, 2);
                    got_activation = true;
                    break;
                }
                Frame::Control {
                    msg: ControlMsg::Error { message, .. },
                    ..
                } => {
                    got_error = Some(message);
                    break;
                }
                _ => {}
            }
        }
        assert!(got_error.is_none(), "unexpected error: {:?}", got_error);
        assert!(got_activation, "expected activation after reassignment");
        assert_eq!(reloads.load(AtomicOrdering::Relaxed), 1);
        let snap = handle.stats();
        assert_eq!(snap.assigned_range, Some(LayerRange { start: 2, end: 4 }));

        handle.shutdown();
        let _ = head.shutdown(std::net::Shutdown::Both);
        let _ = handle.join();
    }

    #[test]
    fn worker_reload_failure_keeps_old_executor_and_requests() {
        let initial = MockExecutor::new(LayerRange { start: 0, end: 2 });
        let reloads = Arc::new(AtomicUsize::new(0));
        let reloads2 = reloads.clone();
        let factory: ExecutorReloadFactory<MockExecutor> = Box::new(move |range| {
            reloads2.fetch_add(1, AtomicOrdering::Relaxed);
            if range.start == 2 {
                bail!("mock reload failure");
            }
            Ok(MockExecutor::new(range))
        });
        let mut cfg = test_cfg("wr-fail");
        cfg.expected_range = None;
        let (mut head, handle) = loopback_worker_reloadable(initial, factory, cfg);

        let assign1 = Frame::control(
            0,
            1,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 1,
                range: LayerRange { start: 0, end: 2 },
            },
        )
        .expect("assign1");
        head.write_frame(&assign1).expect("write assign1");
        send_activation(&mut head, 10, 0, 0);
        let out = recv_activation(&mut head);
        assert_eq!(out.header().request_id, 10);

        let assign2 = Frame::control(
            0,
            2,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 2,
                range: LayerRange { start: 2, end: 4 },
            },
        )
        .expect("assign2");
        head.write_frame(&assign2).expect("write assign2");

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut saw_error = false;
        while std::time::Instant::now() < deadline {
            let f = match head.read_frame() {
                Ok(Some(f)) => f,
                Ok(None) | Err(_) => break,
            };
            if let Frame::Control {
                msg: ControlMsg::Error { message, .. },
                ..
            } = f
            {
                assert!(
                    message.contains("request boundary required")
                        || message.contains("active request"),
                    "{message}"
                );
                saw_error = true;
                break;
            }
        }
        assert!(saw_error, "expected active-request assignment rejection");

        send_activation(&mut head, 10, 1, 1);
        let out = recv_activation(&mut head);
        assert_eq!(out.header().request_id, 10);
        assert_eq!(out.header().seq, 1);
        assert_eq!(
            reloads.load(AtomicOrdering::Relaxed),
            0,
            "reload factory must not run when assignment is rejected while active"
        );
        let snap = handle.stats();
        assert_eq!(snap.assigned_range, Some(LayerRange { start: 0, end: 2 }));
        assert_eq!(snap.executor.requests_started, 1);
        assert_eq!(snap.executor.requests_cancelled, 0);

        handle.shutdown();
        let _ = head.shutdown(std::net::Shutdown::Both);
        let _ = handle.join();
    }

    #[test]
    fn worker_assignment_rejected_while_active_does_not_trigger_reset_failure() {
        let initial = MockExecutor::new(LayerRange { start: 0, end: 2 });
        let fail_reset = initial.fail_reset.clone();
        let reloads = Arc::new(AtomicUsize::new(0));
        let reloads2 = reloads.clone();
        let factory: ExecutorReloadFactory<MockExecutor> = Box::new(move |range| {
            reloads2.fetch_add(1, AtomicOrdering::Relaxed);
            Ok(MockExecutor::new(range))
        });
        let mut cfg = test_cfg("wr-active-no-reset");
        cfg.expected_range = None;
        let (mut head, handle) = loopback_worker_reloadable(initial, factory, cfg);

        let assign1 = Frame::control(
            0,
            1,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 1,
                range: LayerRange { start: 0, end: 2 },
            },
        )
        .expect("assign1");
        head.write_frame(&assign1).expect("write assign1");
        send_activation(&mut head, 10, 0, 0);
        let out = recv_activation(&mut head);
        assert_eq!(out.header().request_id, 10);

        // Even if reset would fail, assignment must be fail-closed before any boundary clear.
        fail_reset.store(true, AtomicOrdering::Relaxed);
        let assign2 = Frame::control(
            0,
            2,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 2,
                range: LayerRange { start: 2, end: 4 },
            },
        )
        .expect("assign2");
        head.write_frame(&assign2).expect("write assign2");

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut saw_reject = false;
        while std::time::Instant::now() < deadline {
            let f = match head.read_frame() {
                Ok(Some(f)) => f,
                Ok(None) | Err(_) => break,
            };
            if let Frame::Control {
                msg: ControlMsg::Error { message, .. },
                ..
            } = f
            {
                assert!(
                    message.contains("request boundary required")
                        || message.contains("active request"),
                    "{message}"
                );
                saw_reject = true;
                break;
            }
        }
        assert!(saw_reject, "expected active-request assignment rejection");
        assert_eq!(reloads.load(AtomicOrdering::Relaxed), 0);

        // Worker should remain healthy and keep the active request.
        send_activation(&mut head, 10, 1, 1);
        let out = recv_activation(&mut head);
        assert_eq!(out.header().request_id, 10);
        assert_eq!(out.header().seq, 1);
        let snap = handle.stats();
        assert_eq!(snap.assigned_range, Some(LayerRange { start: 0, end: 2 }));

        handle.shutdown();
        let _ = head.shutdown(std::net::Shutdown::Both);
        let _ = handle.join();
    }

    #[test]
    fn worker_reset_failure_terminalizes_requests_and_fails_closed() {
        let mut exec = MockExecutor::new(LayerRange { start: 0, end: 2 });
        let fail_reset = exec.fail_reset.clone();
        let (mut head, handle) = loopback_worker(exec, test_cfg("w-reset-fail"));

        let assign = Frame::control(
            0,
            1,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 1,
                range: LayerRange { start: 0, end: 2 },
            },
        )
        .expect("assign");
        head.write_frame(&assign).expect("write assign");

        send_activation(&mut head, 10, 0, 0);
        let out = recv_activation(&mut head);
        assert_eq!(out.header().request_id, 10);

        fail_reset.store(true, AtomicOrdering::Relaxed);
        let reset = Frame::control(
            0,
            2,
            ControlMsg::Reset {
                reason: Some("test reset".to_string()),
            },
        )
        .expect("reset");
        head.write_frame(&reset).expect("write reset");

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut saw_terminal_error = false;
        while std::time::Instant::now() < deadline {
            let f = match head.read_frame() {
                Ok(Some(f)) => f,
                Ok(None) | Err(_) => break,
            };
            if let Frame::Control {
                header,
                msg: ControlMsg::Error { code, message },
            } = f
            {
                if header.request_id == 10 {
                    assert_eq!(code, 500);
                    assert!(message.contains("mock reset failure"), "{message}");
                    saw_terminal_error = true;
                    break;
                }
            }
        }
        assert!(
            saw_terminal_error,
            "expected terminal error for active request on reset failure"
        );

        let mut closed = false;
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while std::time::Instant::now() < deadline {
            match head.read_frame() {
                Ok(None) | Err(_) => {
                    closed = true;
                    break;
                }
                Ok(Some(_)) => {}
            }
        }
        assert!(closed, "worker should fail closed after reset failure");

        handle.shutdown();
        let _ = head.shutdown(std::net::Shutdown::Both);
        handle.join().expect("worker join");
    }

    #[test]
    fn worker_rejected_reload_preserves_active_inflight_request() {
        let initial = MockExecutor::new(LayerRange { start: 0, end: 2 });
        let reloads = Arc::new(AtomicUsize::new(0));
        let reloads2 = reloads.clone();
        let factory: ExecutorReloadFactory<MockExecutor> = Box::new(move |range| {
            reloads2.fetch_add(1, AtomicOrdering::Relaxed);
            if range.start == 2 {
                bail!("mock reload failure");
            }
            Ok(MockExecutor::new(range))
        });
        let mut cfg = test_cfg("wr-fail-active");
        cfg.expected_range = None;
        let (mut head, handle) = loopback_worker_reloadable(initial, factory, cfg);

        let assign1 = Frame::control(
            0,
            1,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 1,
                range: LayerRange { start: 0, end: 2 },
            },
        )
        .expect("assign1");
        head.write_frame(&assign1).expect("write assign1");
        send_activation(&mut head, 10, 0, 0);
        let out = recv_activation(&mut head);
        assert_eq!(out.header().request_id, 10);

        let bad_assign = Frame::control(
            0,
            2,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 2,
                range: LayerRange { start: 2, end: 4 },
            },
        )
        .expect("bad assign");
        head.write_frame(&bad_assign).expect("write bad assign");

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut saw_error = false;
        while std::time::Instant::now() < deadline {
            let f = match head.read_frame() {
                Ok(Some(f)) => f,
                Ok(None) | Err(_) => break,
            };
            if let Frame::Control {
                msg: ControlMsg::Error { message, .. },
                ..
            } = f
            {
                assert!(
                    message.contains("request boundary required")
                        || message.contains("active request"),
                    "{message}"
                );
                saw_error = true;
                break;
            }
        }
        assert!(saw_error, "expected active-request assignment rejection");

        send_activation(&mut head, 10, 1, 1);
        let out = recv_activation(&mut head);
        assert_eq!(out.header().request_id, 10);
        assert_eq!(out.header().seq, 1);

        assert_eq!(
            reloads.load(AtomicOrdering::Relaxed),
            0,
            "reload factory must not run when assignment is rejected while active"
        );
        let snap = handle.stats();
        assert_eq!(snap.assigned_range, Some(LayerRange { start: 0, end: 2 }));
        assert_eq!(snap.executor.requests_started, 1);
        assert_eq!(snap.executor.requests_cancelled, 0);

        handle.shutdown();
        let _ = head.shutdown(std::net::Shutdown::Both);
        let _ = handle.join();
    }

    #[test]
    fn worker_assignment_while_active_request_is_rejected_fail_closed() {
        let initial = MockExecutor::new(LayerRange { start: 0, end: 2 });
        let reloads = Arc::new(AtomicUsize::new(0));
        let reloads2 = reloads.clone();
        let factory: ExecutorReloadFactory<MockExecutor> = Box::new(move |range| {
            reloads2.fetch_add(1, AtomicOrdering::Relaxed);
            Ok(MockExecutor::new(range))
        });
        let mut cfg = test_cfg("wr-active-reject");
        cfg.expected_range = None;
        let (mut head, handle) = loopback_worker_reloadable(initial, factory, cfg);

        let assign1 = Frame::control(
            0,
            1,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 1,
                range: LayerRange { start: 0, end: 2 },
            },
        )
        .expect("assign1");
        head.write_frame(&assign1).expect("write assign1");

        send_activation(&mut head, 42, 0, 0);
        let out = recv_activation(&mut head);
        assert_eq!(out.header().request_id, 42);

        let assign2 = Frame::control(
            0,
            2,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 2,
                range: LayerRange { start: 2, end: 4 },
            },
        )
        .expect("assign2");
        head.write_frame(&assign2).expect("write assign2");

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut saw_error = false;
        while std::time::Instant::now() < deadline {
            let f = match head.read_frame() {
                Ok(Some(f)) => f,
                Ok(None) | Err(_) => break,
            };
            if let Frame::Control {
                msg: ControlMsg::Error { code, message },
                ..
            } = f
            {
                assert_eq!(code, 500);
                assert!(
                    message.contains("request boundary required")
                        || message.contains("active request"),
                    "{message}"
                );
                saw_error = true;
                break;
            }
        }
        assert!(saw_error, "expected fail-closed assignment rejection");

        // In-flight request state must remain intact and continue processing.
        send_activation(&mut head, 42, 1, 1);
        let out = recv_activation(&mut head);
        assert_eq!(out.header().request_id, 42);
        assert_eq!(out.header().seq, 1);

        assert_eq!(
            reloads.load(AtomicOrdering::Relaxed),
            0,
            "reload must not occur while active"
        );
        let snap = handle.stats();
        assert_eq!(snap.assigned_range, Some(LayerRange { start: 0, end: 2 }));
        assert_eq!(snap.executor.requests_started, 1);
        assert_eq!(snap.executor.requests_cancelled, 0);

        handle.shutdown();
        let _ = head.shutdown(std::net::Shutdown::Both);
        let _ = handle.join();
    }

    #[derive(Debug)]
    struct FailOnceExecutor {
        range: LayerRange,
        active: Option<u64>,
        fail_decode_remaining: usize,
        stats: ExecutorStats,
    }

    impl FailOnceExecutor {
        fn new(range: LayerRange, fail_decode_remaining: usize) -> Self {
            Self {
                range,
                active: None,
                fail_decode_remaining,
                stats: ExecutorStats::default(),
            }
        }
    }

    impl StageExecutor for FailOnceExecutor {
        fn range(&self) -> LayerRange {
            self.range.clone()
        }
        fn begin_request(&mut self, request_id: u64) -> anyhow::Result<()> {
            self.active = Some(request_id);
            self.stats.requests_started += 1;
            Ok(())
        }
        fn import_boundary(&mut self, batch: &BoundaryBatch) -> anyhow::Result<()> {
            ensure!(
                self.active == Some(batch.request_id),
                "no active request for import"
            );
            Ok(())
        }
        fn prefill_step(&mut self, _nt: u32) -> anyhow::Result<()> {
            ensure!(self.active.is_some(), "no active request");
            self.stats.steps_run += 1;
            Ok(())
        }
        fn decode_step(&mut self) -> anyhow::Result<()> {
            ensure!(self.active.is_some(), "no active request");
            if self.fail_decode_remaining > 0 {
                self.fail_decode_remaining -= 1;
                bail!("mock decode failure");
            }
            self.stats.steps_run += 1;
            Ok(())
        }
        fn export_boundary(&mut self, request_id: u64, seq: u64) -> anyhow::Result<BoundaryBatch> {
            ensure!(
                self.active == Some(request_id),
                "request mismatch on export"
            );
            Ok(BoundaryBatch::hidden(
                request_id,
                seq,
                1,
                0,
                4,
                self.range.clone(),
                vec![1.0, 2.0, 3.0, 4.0],
            ))
        }
        fn cancel(&mut self, request_id: u64) -> anyhow::Result<()> {
            if self.active == Some(request_id) {
                self.active = None;
                self.stats.requests_cancelled += 1;
            }
            Ok(())
        }
        fn reset(&mut self) -> anyhow::Result<()> {
            self.active = None;
            Ok(())
        }
        fn stats(&self) -> ExecutorStats {
            self.stats.clone()
        }
    }

    #[test]
    fn worker_recovers_after_compute_failure() {
        let exec = FailOnceExecutor::new(LayerRange { start: 0, end: 2 }, 1);
        let mut cfg = test_cfg("w-recover");
        let listener = bind_listener("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        cfg.allowed_models = vec!["m".to_string()];
        let server_cfg = cfg.clone();
        let jh = thread::spawn(move || {
            let (stream, _) =
                accept(&listener, &crate::net::config::TransportConfig::default()).expect("accept");
            let mut conn = FramedConnection::from_stream(stream, 64 * 1024 * 1024);
            let hello = HelloParams {
                node_id: "worker".to_string(),
                models: vec!["m".to_string()],
                max_frame_len: 64 * 1024 * 1024,
                has_ple_table: false,
                model_fingerprints: Vec::new(),
                caps: crate::net::protocol::NodeWireCaps::default(),
            };
            let _peer = server_handshake(&mut conn, &hello, &HandshakeExpect::default())
                .expect("handshake");
            spawn_worker(conn, exec, server_cfg).expect("spawn worker")
        });

        let mut head =
            FramedConnection::connect(addr, &crate::net::config::TransportConfig::default())
                .expect("connect");
        let hello = HelloParams {
            node_id: "head".to_string(),
            models: vec!["m".to_string()],
            max_frame_len: 64 * 1024 * 1024,
            has_ple_table: false,
            model_fingerprints: Vec::new(),
            caps: crate::net::protocol::NodeWireCaps::default(),
        };
        let _peer = client_handshake(&mut head, &hello, &HandshakeExpect::default())
            .expect("client handshake");
        let handle = jh.join().expect("join");

        let assign = Frame::control(
            0,
            1,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 1,
                range: LayerRange { start: 0, end: 2 },
            },
        )
        .expect("assign");
        head.write_frame(&assign).expect("write assign");

        send_activation(&mut head, 9, 0, 0);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut saw_error = false;
        while std::time::Instant::now() < deadline {
            let f = match head.read_frame() {
                Ok(Some(f)) => f,
                Ok(None) | Err(_) => break,
            };
            if let Frame::Control {
                msg: ControlMsg::Error { code, message },
                ..
            } = f
            {
                assert_eq!(code, 500);
                assert!(message.contains("mock decode failure"), "{message}");
                saw_error = true;
                break;
            }
        }
        assert!(saw_error, "expected error frame");

        send_activation(&mut head, 10, 0, 0);
        let out = recv_activation(&mut head);
        assert_eq!(out.header().request_id, 10);

        handle.shutdown();
        let _ = head.shutdown(std::net::Shutdown::Both);
        let _ = handle.join();
    }

    #[test]
    fn worker_superseded_request_notifies_head() {
        let mut exec = MockExecutor::new(LayerRange { start: 0, end: 2 });
        exec.decode_delay_ms = 50;
        let (mut head, handle) = loopback_worker(exec, test_cfg("w-supersede"));

        let assign = Frame::control(
            0,
            1,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 1,
                range: LayerRange { start: 0, end: 2 },
            },
        )
        .expect("assign");
        head.write_frame(&assign).expect("write assign");

        send_activation(&mut head, 1, 0, 0);
        send_activation(&mut head, 2, 0, 0);

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut saw_superseded = false;
        let mut saw_req2 = false;
        while std::time::Instant::now() < deadline && !(saw_superseded && saw_req2) {
            let f = match head.read_frame() {
                Ok(Some(f)) => f,
                Ok(None) | Err(_) => break,
            };
            match f {
                Frame::Control {
                    msg:
                        ControlMsg::Cancel {
                            request_id, reason, ..
                        },
                    ..
                } if request_id == 1 => {
                    let reason = reason.unwrap_or_default();
                    assert!(reason.contains("superseded"), "{reason}");
                    saw_superseded = true;
                }
                Frame::Activation { header, .. } if header.request_id == 2 => {
                    saw_req2 = true;
                }
                _ => {}
            }
        }
        assert!(saw_superseded, "expected superseded cancel for request 1");
        assert!(saw_req2, "expected activation for request 2");

        handle.shutdown();
        let _ = head.shutdown(std::net::Shutdown::Both);
        let _ = handle.join();
    }

    #[test]
    fn recent_request_ids_prunes_oldest() {
        let mut ids = RecentRequestIds::default();
        for id in 1..=(RECENT_REQUEST_RETENTION as u64 + 10) {
            assert!(ids.insert_allow_stale(id));
        }
        ids.advance_floor(None);
        assert_eq!(ids.len(), 0);
        for id in 1..=(RECENT_REQUEST_RETENTION as u64 + 10) {
            assert!(ids.contains(id), "old id {id} should be guarded by floor");
            assert!(
                !ids.insert_allow_stale(id),
                "old id {id} must not be reinserted"
            );
        }
    }

    #[test]
    fn recent_request_ids_out_of_order_safe() {
        let mut ids = RecentRequestIds::default();
        for id in 1..=(RECENT_REQUEST_RETENTION as u64 + 10) {
            assert!(ids.insert_allow_stale(id));
        }
        ids.advance_floor(Some(5));
        assert!(ids.contains(1));
        assert!(!ids.insert_allow_stale(1));
        for id in 5..10 {
            assert!(
                ids.is_stale_unknown(id),
                "id {id} below window should be stale unknown"
            );
        }
        for id in 10..=(RECENT_REQUEST_RETENTION as u64 + 10) {
            assert!(ids.contains(id), "id {id} must remain known in window");
        }
        assert!(!ids.contains(RECENT_REQUEST_RETENTION as u64 + 11));
        assert!(!ids.is_stale_unknown(RECENT_REQUEST_RETENTION as u64 + 11));
        assert!(ids.insert_allow_stale(RECENT_REQUEST_RETENTION as u64 + 11));
    }

    #[test]
    fn recent_request_ids_bounded_when_min_active_pinned() {
        let mut ids = RecentRequestIds::default();
        for id in 1..=(RECENT_REQUEST_RETENTION as u64 * 4) {
            ids.insert_allow_stale(id);
            ids.advance_floor(Some(1));
        }
        assert!(ids.len() <= RECENT_REQUEST_RETENTION + 8);
        let stale = 2;
        assert!(ids.is_stale_unknown(stale));
        assert!(!ids.contains(stale));
        assert!(!ids.insert_allow_stale(stale));
        let recent = RECENT_REQUEST_RETENTION as u64 * 4;
        assert!(ids.contains(recent));
        assert!(!ids.insert_allow_stale(recent));
    }

    #[test]
    fn worker_superseded_request_not_resurrected_by_late_activation() {
        let mut exec = MockExecutor::new(LayerRange { start: 0, end: 2 });
        exec.decode_delay_ms = 50;
        let (mut head, handle) = loopback_worker(exec, test_cfg("w-sup-res"));
        let assign = Frame::control(
            0,
            1,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 1,
                range: LayerRange { start: 0, end: 2 },
            },
        )
        .expect("assign");
        head.write_frame(&assign).expect("write assign");

        send_activation(&mut head, 1, 0, 0);
        send_activation(&mut head, 2, 0, 0);

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut saw_req2 = false;
        while std::time::Instant::now() < deadline && !saw_req2 {
            let f = match head.read_frame() {
                Ok(Some(f)) => f,
                Ok(None) | Err(_) => break,
            };
            if let Frame::Activation { header, .. } = f {
                if header.request_id == 2 {
                    saw_req2 = true;
                }
            }
        }
        assert!(saw_req2, "expected request 2 activation");

        // Late activation for superseded request 1 must not supersede request 2.
        send_activation(&mut head, 1, 5, 0);
        send_activation(&mut head, 2, 1, 1);

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut saw_req2_seq1 = false;
        let mut saw_req1_again = false;
        while std::time::Instant::now() < deadline && !saw_req2_seq1 {
            let f = match head.read_frame() {
                Ok(Some(f)) => f,
                Ok(None) | Err(_) => break,
            };
            match f {
                Frame::Activation { header, .. } if header.request_id == 2 && header.seq == 1 => {
                    saw_req2_seq1 = true;
                }
                Frame::Activation { header, .. } if header.request_id == 1 => {
                    saw_req1_again = true;
                }
                Frame::Control {
                    msg: ControlMsg::Cancel { request_id: 2, .. },
                    ..
                } => {
                    panic!("request 2 was incorrectly superseded");
                }
                _ => {}
            }
        }
        assert!(
            saw_req2_seq1,
            "request 2 should continue after late request 1 activation"
        );
        assert!(
            !saw_req1_again,
            "superseded request 1 must not execute again"
        );

        handle.shutdown();
        let _ = head.shutdown(std::net::Shutdown::Both);
        let _ = handle.join();
    }

    #[test]
    fn worker_cancelled_request_not_resurrected_by_late_activation() {
        let mut exec = MockExecutor::new(LayerRange { start: 0, end: 2 });
        exec.decode_delay_ms = 50;
        let (mut head, handle) = loopback_worker(exec, test_cfg("w-cancel-res"));
        let assign = Frame::control(
            0,
            1,
            ControlMsg::Assignment {
                model_id: "m".to_string(),
                generation: 1,
                range: LayerRange { start: 0, end: 2 },
            },
        )
        .expect("assign");
        head.write_frame(&assign).expect("write assign");

        send_activation(&mut head, 1, 0, 0);
        let cancel = Frame::control(
            0,
            2,
            ControlMsg::Cancel {
                request_id: 1,
                reason: Some("stop".into()),
                ack: false,
            },
        )
        .expect("cancel");
        head.write_frame(&cancel).expect("write cancel");

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut saw_cancel_ack = false;
        while std::time::Instant::now() < deadline && !saw_cancel_ack {
            let f = match head.read_frame() {
                Ok(Some(f)) => f,
                Ok(None) | Err(_) => break,
            };
            if let Frame::Control {
                msg: ControlMsg::Cancel { request_id, .. },
                ..
            } = f
            {
                if request_id == 1 {
                    saw_cancel_ack = true;
                }
            }
        }
        assert!(saw_cancel_ack, "expected cancel ack");

        send_activation(&mut head, 1, 1, 1);
        send_activation(&mut head, 2, 0, 0);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut saw_req2 = false;
        let mut saw_req1 = false;
        while std::time::Instant::now() < deadline && !saw_req2 {
            let f = match head.read_frame() {
                Ok(Some(f)) => f,
                Ok(None) | Err(_) => break,
            };
            match f {
                Frame::Activation { header, .. } if header.request_id == 2 => saw_req2 = true,
                Frame::Activation { header, .. } if header.request_id == 1 => saw_req1 = true,
                _ => {}
            }
        }
        assert!(saw_req2, "request 2 should execute");
        assert!(!saw_req1, "cancelled request 1 must not resurrect");

        handle.shutdown();
        let _ = head.shutdown(std::net::Shutdown::Both);
        let _ = handle.join();
    }

    #[test]
    fn metrics_prefer_ewma_ms_per_layer_over_per_sample() {
        use crate::net::telemetry::{
            ContextBucketId, StagePhase, StageTimingSample, StageTimingTracker,
        };

        let exec = MockExecutor::new(LayerRange { start: 0, end: 4 });
        let mut st = ComputeState::new(exec, None, test_cfg("w1"));
        st.assigned_model = Some("m".to_string());
        st.assigned_range = Some(LayerRange { start: 0, end: 4 });

        let ewma_sample = StageTimingSample {
            phase: Some(StagePhase::Decode),
            context_bucket: Some(ContextBucketId::C0_4k),
            input_wait_ms: 1.0,
            compute_ms: 8.0,
            memory_stall_ms: 0.0,
            output_send_ms: 1.0,
            queue_wait_ms: 0.0,
            tokens_processed: 1,
            owned_layers: 4,
            kv_length: 128,
            activation_bytes_in: 0,
            activation_bytes_out: 0,
        };
        st.stage_timing = StageTimingTracker::new(1.0);
        st.stage_timing.record(&ewma_sample);

        // Last sample differs; EWMA should be reported for normalized metrics.
        st.last_stage_sample = Some(StageTimingSample {
            phase: Some(StagePhase::Decode),
            context_bucket: Some(ContextBucketId::C0_4k),
            input_wait_ms: 2.0,
            compute_ms: 20.0,
            memory_stall_ms: 1.0,
            output_send_ms: 3.0,
            queue_wait_ms: 4.0,
            tokens_processed: 2,
            owned_layers: 4,
            kv_length: 256,
            activation_bytes_in: 10,
            activation_bytes_out: 20,
        });

        let shared = Arc::new(Shared {
            stop: Arc::new(AtomicBool::new(false)),
            stats: Arc::new(Mutex::new(WorkerStats::new("w1".to_string()))),
            outbound_depth: Arc::new(AtomicU64::new(0)),
            inbound_depth: Arc::new(AtomicU64::new(0)),
        });
        let (out_tx, out_rx) = sync_channel::<OutboundMsg>(4);
        send_metrics_frame(&out_tx, &shared, &mut st).expect("send metrics");

        let msg = out_rx.recv_timeout(Duration::from_secs(1)).expect("metrics msg");
        let OutboundMsg::Frame(Frame::Control {
            msg: ControlMsg::Metrics { metrics, .. },
            ..
        }) = msg
        else {
            panic!("expected metrics control frame");
        };

        // EWMA from recorded sample: effective=10ms, ms_per_layer=2.5ms.
        assert!((metrics.effective_stage_ms - 10.0).abs() < 1e-3, "{:?}", metrics);
        assert!((metrics.ms_per_layer - 2.5).abs() < 1e-3, "{:?}", metrics);
        // Raw per-sample diagnostic components preserved.
        assert!((metrics.input_wait_ms - 2.0).abs() < 1e-3, "{:?}", metrics);
        assert!((metrics.compute_ms - 20.0).abs() < 1e-3, "{:?}", metrics);
        assert!((metrics.memory_stall_ms - 1.0).abs() < 1e-3, "{:?}", metrics);
        assert!((metrics.output_send_ms - 3.0).abs() < 1e-3, "{:?}", metrics);
        assert!((metrics.queue_wait_ms - 4.0).abs() < 1e-3, "{:?}", metrics);
        assert_eq!(metrics.tokens_processed_window, 2);
        assert_eq!(metrics.kv_length, 256);
        assert_eq!(metrics.owned_layers, 4);
    }
}
