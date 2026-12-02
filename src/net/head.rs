use crate::net::config::{ClusterConfig, NodeRole};
use crate::net::debug::net_dbg;
use crate::net::executor::{BOUNDARY_VERSION, BoundaryBatch, BoundaryFlags};
use crate::net::partition::{Assignment, NodePartitionSpec, validate_contiguous_assignments};
use crate::net::protocol::{
    ActivationMeta, ControlMsg, DType, Frame, LayerRange, ModelFingerprint,
};
use crate::net::telemetry::{BandwidthEstimator, LinkStats};
use crate::net::transport::{FramedConnection, HandshakeExpect, HelloParams, client_handshake};
use anyhow::{Context, anyhow, bail, ensure};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const DEFAULT_QUEUE_CAP: usize = 64;
const CONTROL_REQUEST_ID: u64 = 0;
static NEXT_PEER_CONN_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
const RECENT_REQUEST_RETENTION: usize = 8192;
const MAX_EVENT_STASH: usize = 1024;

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

    fn remove(&mut self, id: impl std::borrow::Borrow<u64>) -> bool {
        let id = *id.borrow();
        if !self.ids.remove(&id) {
            return false;
        }
        if let Some(pos) = self.order.iter().position(|x| *x == id) {
            self.order.remove(pos);
        }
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

/// Head runtime configuration.
#[derive(Debug, Clone)]
pub struct HeadRuntimeConfig {
    pub node_id: String,
    /// Bounded queue capacity for events delivered to callers.
    pub event_cap: usize,
    /// Bounded outbound queue capacity per peer.
    pub peer_outbound_cap: usize,
    /// Bounded central inbound queue capacity from all peers.
    pub inbound_cap: usize,
    /// Max active requests tracked by head; submit returns backpressure error when exceeded.
    pub max_active_requests: usize,
    /// Optional ping interval; 0 disables periodic pings.
    pub ping_interval_ms: u64,
    /// Assignment generation broadcast to workers.
    pub assignment_generation: u64,
    pub model_fingerprints: Vec<ModelFingerprint>,
    /// Trusted PLE capability for the head node (configured capability or local model PLE table known at runtime).
    pub head_local_has_ple_table: bool,
    /// PLE layers present in the model; used to validate PLE-required assignments.
    pub ple_layers: Vec<u32>,
    /// Whether rank 0 must have a PLE table when model has PLE.
    pub require_rank0_ple: bool,
}

impl HeadRuntimeConfig {
    pub fn from_cluster(cluster: &ClusterConfig, node_id: impl Into<String>) -> Self {
        Self {
            node_id: node_id.into(),
            event_cap: 256,
            peer_outbound_cap: DEFAULT_QUEUE_CAP.max(1),
            inbound_cap: 256,
            max_active_requests: 1024,
            ping_interval_ms: cluster.transport.ping_interval_ms,
            assignment_generation: 1,
            model_fingerprints: Vec::new(),
            head_local_has_ple_table: false,
            ple_layers: Vec::new(),
            require_rank0_ple: false,
        }
    }
}

/// Terminal/completion event from the head router.
#[derive(Debug, Clone)]
pub enum HeadEvent {
    Terminal {
        request_id: u64,
        seq: u64,
        batch: BoundaryBatch,
    },
    Cancelled {
        request_id: u64,
        reason: Option<String>,
    },
    Error {
        request_id: u64,
        code: u16,
        message: String,
    },
}

pub fn head_event_request_id(ev: &HeadEvent) -> u64 {
    match ev {
        HeadEvent::Terminal { request_id, .. }
        | HeadEvent::Cancelled { request_id, .. }
        | HeadEvent::Error { request_id, .. } => *request_id,
    }
}

/// Snapshot of one peer as seen by head.
#[derive(Debug, Clone, Default)]
pub struct PeerSnapshot {
    pub node_id: String,
    pub address: String,
    pub assigned_model: Option<String>,
    pub range: Option<LayerRange>,
    pub connected: bool,
    pub link: LinkStats,
    pub last_heartbeat_unix_ms: Option<u64>,
    pub outbound_queue_depth: usize,
    pub has_ple_table: bool,
    pub caps: crate::net::protocol::NodeWireCaps,
    pub memory: crate::net::telemetry::MemoryPressureSample,
    pub mmap_residency_ratio: Option<f64>,
    pub io_stall_ratio: Option<f64>,
    pub storage_backed: bool,
    // Stage timing (additive, v6+ observability)
    pub phase: Option<crate::net::telemetry::StagePhase>,
    pub context_bucket: Option<crate::net::telemetry::ContextBucketId>,
    pub input_wait_ms: Option<f64>,
    pub compute_ms: Option<f64>,
    pub memory_stall_ms: Option<f64>,
    pub output_send_ms: Option<f64>,
    pub queue_wait_ms: Option<f64>,
    pub effective_stage_ms: Option<f64>,
    pub ms_per_layer: Option<f64>,
    pub kv_length: Option<u32>,
    pub tokens_processed_window: Option<u32>,
    pub tokens_per_sec: Option<f64>,
    pub owned_layers: Option<u32>,
}

/// Head stats snapshot.
#[derive(Debug, Clone, Default)]
pub struct HeadStatsSnapshot {
    pub node_id: String,
    pub active_requests: usize,
    pub peers: Vec<PeerSnapshot>,
    pub pending_adds: Vec<(String, LayerRange)>,
}

impl HeadStatsSnapshot {
    /// Minimal integration hook for Phase 4 scheduler. Converts peer link/range
    /// snapshots into scheduler node samples; compute/memory fields may be filled
    /// by higher-level telemetry sources when available.
    pub fn scheduler_samples(&self) -> Vec<crate::net::scheduler::SchedulerNodeSample> {
        self.peers
            .iter()
            .map(|p| {
                let stage_ms_per_layer = p.ms_per_layer.filter(|v| v.is_finite() && *v > 0.0);
                let legacy_avg_ms = stage_ms_per_layer;
                // Prefer worker-reported tokens_per_sec (same per-sample window as
                // tokens_processed_window). Do not recompute from EWMA effective_stage_ms
                // mixed with per-sample tokens_processed_window.
                let tokens_per_sec = p.tokens_per_sec.filter(|v| v.is_finite() && *v > 0.0);
                let mut s = crate::net::scheduler::SchedulerNodeSample::from_node_stats(
                    &crate::net::telemetry::NodeStats {
                        node_id: p.node_id.clone(),
                        tokens_per_sec,
                        avg_ms_per_layer: legacy_avg_ms,
                        queue_depth: p.link.queue_depth,
                        inflight_requests: 0,
                        memory: p.memory.clone(),
                        links: vec![p.link.clone()],
                    },
                    p.range.as_ref().map(|r| r.start..r.end),
                );
                s.has_ple_table = p.has_ple_table;
                s.mmap_residency_ratio = p.mmap_residency_ratio;
                s.io_stall_ratio = p.io_stall_ratio.or(p.memory.io_stall_ratio);
                s.mmap_faults = p.memory.major_faults;
                s.storage_backed = p.storage_backed;
                s.storage_tier = storage_tier_from_caps(&p.caps.storage_tier);
                s.phase = p.phase;
                s.context_bucket = p.context_bucket;
                s.input_wait_ms = p.input_wait_ms;
                s.compute_ms = p.compute_ms;
                s.memory_stall_ms = p.memory_stall_ms;
                s.output_send_ms = p.output_send_ms;
                s.queue_wait_ms = p.queue_wait_ms;
                s.effective_stage_ms = p.effective_stage_ms;
                s.stage_ms_per_layer = stage_ms_per_layer;
                s.kv_length = p.kv_length;
                s.tokens_processed_window = p.tokens_processed_window;
                s
            })
            .collect()
    }
}

/// Running head runtime. Call `shutdown()` for clean stop.
pub struct HeadRuntime {
    stop: Arc<AtomicBool>,
    event_rx: Mutex<Receiver<HeadEvent>>,
    event_stash: Arc<Mutex<VecDeque<HeadEvent>>>,
    submit_tx: SyncSender<SubmitCmd>,
    stats: Arc<Mutex<HeadStatsInner>>,
    router: Option<JoinHandle<anyhow::Result<()>>>,
    peers: Arc<Mutex<Vec<PeerRuntime>>>,
    ple_layers: Vec<u32>,
    require_rank0_ple: bool,
    trusted_ple_nodes: Arc<Mutex<BTreeSet<String>>>,
    model_fingerprints: Vec<ModelFingerprint>,
    head_local_end: Arc<std::sync::atomic::AtomicU32>,
    assignment_reservations:
        Arc<Mutex<HashMap<String, (Assignment, String, String, std::time::Instant)>>>,
}

struct PeerRuntime {
    node_id: String,
    stop: Arc<AtomicBool>,
    rx: Option<JoinHandle<anyhow::Result<()>>>,
    tx: Option<JoinHandle<anyhow::Result<()>>>,
}

impl HeadRuntime {
    /// Connects to all configured worker nodes, validates compatibility, computes
    /// bootstrap contiguous assignments, and broadcasts assignments.
    pub fn connect(cluster: &ClusterConfig, cfg: HeadRuntimeConfig) -> anyhow::Result<Self> {
        cluster.validate().context("invalid cluster config")?;
        let workers: Vec<_> = cluster
            .nodes
            .iter()
            .filter(|n| n.role == NodeRole::Worker)
            .cloned()
            .collect();
        ensure!(
            !workers.is_empty(),
            "cluster must include at least one worker node"
        );
        let model = cluster
            .models
            .first()
            .ok_or_else(|| anyhow!("cluster must include at least one model"))?;

        let specs: Vec<NodePartitionSpec> = workers
            .iter()
            .map(|n| NodePartitionSpec {
                node_id: n.node_id.clone(),
                weight: node_weight(n),
                max_layers: None,
                has_ple_table: n.capabilities.has_ple_table,
            })
            .collect();
        let ple_layers: Vec<u32> = if model.n_embd_ple > 0 {
            (0..model.n_layer).collect()
        } else {
            Vec::new()
        };
        let assignments = crate::net::partition::bootstrap_contiguous_with_ple(
            model.n_layer,
            &specs,
            &ple_layers,
            model.n_embd_ple > 0,
        )
        .with_context(|| format!("bootstrap partition for model {}", model.model_id))?;
        validate_contiguous_assignments(&assignments, model.n_layer)?;
        Self::connect_with_assignments(cluster, cfg, &model.model_id, model.n_layer, assignments)
    }

    pub fn connect_with_assignments(
        cluster: &ClusterConfig,
        cfg: HeadRuntimeConfig,
        model_id: &str,
        n_layer: u32,
        assignments: Vec<Assignment>,
    ) -> anyhow::Result<Self> {
        cluster.validate().context("invalid cluster config")?;
        if !assignments.is_empty() {
            if let Some(model_spec) = cluster.model(model_id) {
                if model_spec.n_embd_ple > 0 {
                    let ple_layers: Vec<u32> = (0..n_layer).collect();
                    let ple_capable: std::collections::BTreeSet<String> = cluster
                        .nodes
                        .iter()
                        .filter(|n| n.capabilities.has_ple_table)
                        .map(|n| n.node_id.clone())
                        .collect();
                    crate::net::partition::validate_ple_assignment(
                        &assignments,
                        &ple_layers,
                        &ple_capable,
                        true,
                    )?;
                }
            }
            let mut expected_start: Option<u32> = Some(0);
            for (idx, a) in assignments.iter().enumerate() {
                let expected_rank = u32::try_from(idx).expect("assignment count fits u32");
                ensure!(
                    a.rank == expected_rank,
                    "assignment rank must be ordered: expected {expected_rank}, got {} at index {idx}",
                    a.rank
                );
                ensure!(!a.is_empty(), "empty layer range for node {}", a.node_id);
                if let Some(s) = expected_start {
                    ensure!(
                        a.layers.start == s,
                        "gap/overlap at rank {}: expected start {}, got {}",
                        a.rank,
                        s,
                        a.layers.start
                    );
                }
                ensure!(
                    a.layers.end <= n_layer,
                    "range end {} exceeds total_layers {} for node {}",
                    a.layers.end,
                    n_layer,
                    a.node_id
                );
                expected_start = Some(a.layers.end);
            }
            if let Some(end) = expected_start {
                ensure!(
                    end == n_layer,
                    "assignment coverage ends at {end}, expected {n_layer}"
                );
            }
        }

        let (event_tx, event_rx) = sync_channel(cfg.event_cap.max(1));
        let event_stash = Arc::new(Mutex::new(VecDeque::new()));
        let (submit_tx, submit_rx) = sync_channel(cfg.max_active_requests.max(1));
        let (inbound_tx, inbound_rx) = sync_channel(cfg.inbound_cap.max(1));
        let stop = Arc::new(AtomicBool::new(false));
        let stats = Arc::new(Mutex::new(HeadStatsInner::new(cfg.node_id.clone())));

        let peers_arc: Arc<Mutex<Vec<PeerRuntime>>> =
            Arc::new(Mutex::new(Vec::with_capacity(assignments.len())));
        let mut peer_senders: HashMap<String, PeerSender> = HashMap::new();
        let mut assignment_by_node: HashMap<String, Assignment> = HashMap::new();
        for a in &assignments {
            assignment_by_node.insert(a.node_id.clone(), a.clone());
        }

        for a in &assignments {
            let node = cluster
                .node(&a.node_id)
                .ok_or_else(|| anyhow!("missing worker node {} in cluster config", a.node_id))?
                .clone();
            ensure!(
                node.role == NodeRole::Worker,
                "node {} must be worker for remote assignment",
                node.node_id
            );
            let assignment = assignment_by_node
                .get(&node.node_id)
                .ok_or_else(|| anyhow!("missing assignment for worker {}", node.node_id))?;
            match connect_peer(
                &node,
                cluster,
                model_id,
                assignment,
                cfg.peer_outbound_cap.max(1),
                cfg.assignment_generation,
                &cfg.model_fingerprints,
                inbound_tx.clone(),
                stop.clone(),
            ) {
                Ok(peer) => {
                    peer_senders.insert(
                        node.node_id.clone(),
                        PeerSender {
                            tx: peer.out_tx.clone(),
                            outbound_depth: peer.outbound_depth.clone(),
                            range: assignment.layers.clone(),
                            conn_id: peer.conn_id,
                        },
                    );
                    {
                        let mut st = stats.lock().unwrap_or_else(|e| e.into_inner());
                        let pi = &peer.peer_info;
                        st.peers.insert(
                            node.node_id.clone(),
                            PeerStatsInner {
                                node_id: node.node_id.clone(),
                                address: node.address.clone(),
                                assigned_model: Some(model_id.to_string()),
                                range: Some(LayerRange {
                                    start: assignment.layers.start,
                                    end: assignment.layers.end,
                                }),
                                connected: true,
                                link: LinkStats::default(),
                                last_heartbeat_unix_ms: None,
                                outbound_queue_depth: 0,
                                has_ple_table: node.capabilities.has_ple_table
                                    && peer.peer_info.caps.has_ple_table,
                                caps: pi.caps.clone(),
                                memory: crate::net::telemetry::MemoryPressureSample::fallback(),
                                mmap_residency_ratio: None,
                                io_stall_ratio: None,
                                storage_backed: pi.caps.mmap_weights
                                    || storage_tier_from_caps(&pi.caps.storage_tier)
                                        .is_storage_backed(),
                                ..Default::default()
                            },
                        );
                    }
                    peers_arc.lock().unwrap().push(peer.runtime);
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    if msg.contains("peer node_id mismatch") {
                        return Err(e).with_context(|| format!("connect peer {}", node.node_id));
                    }
                    net_dbg!(
                        "head: worker {} not reachable at startup (will allow auto-discovery/register): {e:#}",
                        node.node_id
                    );
                    let mut st = stats.lock().unwrap_or_else(|e| e.into_inner());
                    st.peers.insert(
                        node.node_id.clone(),
                        PeerStatsInner {
                            node_id: node.node_id.clone(),
                            address: node.address.clone(),
                            assigned_model: Some(model_id.to_string()),
                            range: Some(LayerRange {
                                start: assignment.layers.start,
                                end: assignment.layers.end,
                            }),
                            connected: false,
                            link: LinkStats::default(),
                            last_heartbeat_unix_ms: None,
                            outbound_queue_depth: 0,
                            has_ple_table: node.capabilities.has_ple_table,
                            caps: crate::net::protocol::NodeWireCaps::default(),
                            memory: crate::net::telemetry::MemoryPressureSample::fallback(),
                            mmap_residency_ratio: None,
                            io_stall_ratio: None,
                            storage_backed: false,
                            ..Default::default()
                        },
                    );
                }
            }
        }
        let router_stop = stop.clone();
        let router_stats = stats.clone();
        let router_cfg = cfg.clone();
        let model_id = model_id.to_string();
        let ordered_nodes: Vec<String> = assignments.iter().map(|a| a.node_id.clone()).collect();
        let model_id_for_router = model_id.clone();
        let router_stash = event_stash.clone();
        let router_stash_overflow = Arc::new(AtomicBool::new(false));
        let (ple_layers, require_rank0_ple) = cluster
            .model(&model_id)
            .map(|m| {
                if m.n_embd_ple > 0 {
                    ((0..n_layer).collect::<Vec<u32>>(), true)
                } else {
                    (Vec::new(), false)
                }
            })
            .unwrap_or((Vec::new(), false));
        let mut trusted_ple_nodes_set = BTreeSet::new();
        {
            let st = stats.lock().unwrap_or_else(|e| e.into_inner());
            for n in &cluster.nodes {
                let trusted = if let Some(ps) = st.peers.get(&n.node_id) {
                    if ps.connected {
                        ps.has_ple_table
                    } else {
                        n.capabilities.has_ple_table
                    }
                } else {
                    n.capabilities.has_ple_table
                };
                if trusted {
                    trusted_ple_nodes_set.insert(n.node_id.clone());
                }
            }
        }
        if cfg.head_local_has_ple_table {
            trusted_ple_nodes_set.insert(cfg.node_id.clone());
        }
        let trusted_ple_nodes = Arc::new(Mutex::new(trusted_ple_nodes_set));

        let cluster_owned = cluster.clone();
        let peers_for_router = peers_arc.clone();
        let inbound_for_router = inbound_tx.clone();
        let submit_for_router = submit_tx.clone();
        let trusted_for_router = trusted_ple_nodes.clone();
        let head_local_end_val = assignments
            .iter()
            .map(|a| a.layers.start)
            .min()
            .unwrap_or(n_layer);
        let head_local_end = Arc::new(std::sync::atomic::AtomicU32::new(head_local_end_val));
        let head_local_for_router = head_local_end.clone();
        drop(inbound_tx);
        let assignment_reservations = Arc::new(Mutex::new(HashMap::new()));
        let assignment_reservations_for_router = assignment_reservations.clone();
        let router = thread::Builder::new()
            .name(format!("head-router-{}", cfg.node_id))
            .spawn(move || {
                router_loop(RouterState {
                    stop: router_stop,
                    stats: router_stats,
                    event_tx,
                    event_stash: router_stash,
                    event_stash_overflow: router_stash_overflow,
                    submit_rx,
                    inbound_rx,
                    peer_senders,
                    ordered_nodes,
                    model_id: model_id_for_router,
                    n_layer,
                    max_active_requests: router_cfg.max_active_requests.max(1),
                    ping_interval_ms: router_cfg.ping_interval_ms,
                    cluster: cluster_owned,
                    model_fingerprints: router_cfg.model_fingerprints.clone(),
                    assignment_generation: router_cfg.assignment_generation,
                    peer_runtimes: peers_for_router,
                    inbound_tx: inbound_for_router,
                    submit_tx: submit_for_router,
                    trusted_ple_nodes: trusted_for_router,
                    head_local_end: head_local_for_router,
                    pending_adds: HashMap::new(),
                    ple_layers: router_cfg.ple_layers.clone(),
                    require_rank0_ple: router_cfg.require_rank0_ple,
                    rollback_snapshots: HashMap::new(),
                    assignment_reservations: assignment_reservations_for_router,
                })
            })
            .context("spawn head router thread")?;
        Ok(Self {
            stop,
            event_rx: Mutex::new(event_rx),
            event_stash,
            submit_tx,
            stats,
            router: Some(router),
            peers: peers_arc,
            ple_layers,
            require_rank0_ple,
            trusted_ple_nodes,
            model_fingerprints: cfg.model_fingerprints.clone(),
            head_local_end,
            assignment_reservations,
        })
    }

    /// Submits an activation/boundary batch to rank 0. `request_id` must be non-zero.
    pub fn submit(&self, batch: BoundaryBatch) -> anyhow::Result<()> {
        ensure!(
            !self.stop.load(Ordering::Relaxed),
            "head runtime is stopped"
        );
        batch.validate().context("invalid boundary batch")?;
        ensure!(batch.request_id != 0, "request_id must be non-zero");
        net_dbg!(
            "head request submit request_id={} seq={} layer_start={} layer_end={}",
            batch.request_id,
            batch.seq,
            batch.layer_start,
            batch.layer_end
        );
        self.submit_tx
            .try_send(SubmitCmd::Submit(batch))
            .map_err(|e| match e {
                TrySendError::Full(_) => anyhow!("head submit queue full (backpressure)"),
                TrySendError::Disconnected(_) => anyhow!("head router stopped"),
            })
    }

    /// Cancels a request across the pipeline.
    pub fn cancel(&self, request_id: u64, reason: Option<String>) -> anyhow::Result<()> {
        ensure!(request_id != 0, "request_id must be non-zero");
        net_dbg!(
            "head request cancel request_id={} reason={:?}",
            request_id,
            reason
        );
        self.submit_tx
            .try_send(SubmitCmd::Cancel { request_id, reason })
            .map_err(|e| match e {
                TrySendError::Full(_) => anyhow!("head submit queue full"),
                TrySendError::Disconnected(_) => anyhow!("head router stopped"),
            })
    }

    pub fn save_rollback(&self, request_id: u64) -> anyhow::Result<()> {
        let (tx, rx) = sync_channel(1);
        self.submit_tx
            .try_send(SubmitCmd::SaveRollback {
                request_id,
                resp: tx,
            })
            .map_err(|e| match e {
                TrySendError::Full(_) => anyhow!("head submit queue full"),
                TrySendError::Disconnected(_) => anyhow!("head router stopped"),
            })?;
        rx.recv()
            .map_err(|_| anyhow!("head router dropped rollback response"))?
    }

    pub fn restore_rollback(&self, request_id: u64) -> anyhow::Result<()> {
        let (tx, rx) = sync_channel(1);
        self.submit_tx
            .try_send(SubmitCmd::RestoreRollback {
                request_id,
                resp: tx,
            })
            .map_err(|e| match e {
                TrySendError::Full(_) => anyhow!("head submit queue full"),
                TrySendError::Disconnected(_) => anyhow!("head router stopped"),
            })?;
        rx.recv()
            .map_err(|_| anyhow!("head router dropped rollback response"))?
    }

    pub fn clear_rollback(&self, request_id: u64) -> anyhow::Result<()> {
        self.submit_tx
            .try_send(SubmitCmd::ClearRollback { request_id })
            .map_err(|e| match e {
                TrySendError::Full(_) => anyhow!("head submit queue full"),
                TrySendError::Disconnected(_) => anyhow!("head router stopped"),
            })
    }

    /// Applies new contiguous assignments to connected fixed peers at request boundary.
    /// Broadcasts Assignment frames and updates router/stats mappings. Fails if active
    /// requests are in flight or membership changes.
    pub fn apply_assignments(
        &self,
        assignments: Vec<Assignment>,
        generation: u64,
    ) -> anyhow::Result<()> {
        ensure!(
            !self.stop.load(Ordering::Relaxed),
            "head runtime is stopped"
        );
        let trusted = self
            .trusted_ple_nodes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        crate::net::partition::validate_ple_assignment(
            &assignments,
            &self.ple_layers,
            &trusted,
            self.require_rank0_ple,
        )?;
        let (tx, rx) = sync_channel(1);
        self.submit_tx
            .try_send(SubmitCmd::ApplyAssignments {
                assignments,
                generation,
                resp: tx,
            })
            .map_err(|e| match e {
                TrySendError::Full(_) => anyhow!("head submit queue full"),
                TrySendError::Disconnected(_) => anyhow!("head router stopped"),
            })?;
        rx.recv()
            .map_err(|_| anyhow!("head router dropped assignment response"))?
    }

    pub fn add_peer(
        &self,
        node: crate::net::config::NodeConfig,
        assignment: Assignment,
    ) -> anyhow::Result<()> {
        ensure!(
            !self.stop.load(Ordering::Relaxed),
            "head runtime is stopped"
        );
        let (tx, rx) = sync_channel(1);
        self.submit_tx
            .try_send(SubmitCmd::AddPeer {
                node,
                assignment,
                resp: tx,
            })
            .map_err(|e| match e {
                TrySendError::Full(_) => anyhow!("head submit queue full"),
                TrySendError::Disconnected(_) => anyhow!("head router stopped"),
            })?;
        rx.recv()
            .map_err(|_| anyhow!("head router dropped add_peer response"))?
    }

    pub fn reserve_assignment(
        &self,
        node_id: &str,
        assignment: Assignment,
        model_fingerprint: &str,
        addr: &str,
    ) -> bool {
        let mut m = self
            .assignment_reservations
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        m.retain(|_, (_, _, _, t)| now.duration_since(*t).as_secs() < 600);
        let st = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        for p in st.peers.values() {
            if p.node_id == node_id {
                continue;
            }
            let Some(r) = p.range.as_ref() else {
                continue;
            };
            if assignment.layers.start < r.end && r.start < assignment.layers.end {
                return false;
            }
        }
        if st.pending_adds.iter().any(|(nid, _)| nid == node_id) {
            return false;
        }
        for (nid, r) in &st.pending_adds {
            if nid == node_id {
                continue;
            }
            if assignment.layers.start < r.end && r.start < assignment.layers.end {
                return false;
            }
        }
        let overlap = m.iter().any(|(nid, (a, _, _, _))| {
            nid != node_id
                && a.layers.start < assignment.layers.end
                && assignment.layers.start < a.layers.end
        });
        if overlap {
            return false;
        }
        m.insert(
            node_id.to_string(),
            (
                assignment,
                model_fingerprint.to_string(),
                addr.to_string(),
                now,
            ),
        );
        drop(st);
        true
    }

    pub fn peek_assignment_reservation(
        &self,
        node_id: &str,
        model_fingerprint: &str,
        addr: &str,
    ) -> Option<Assignment> {
        let mut m = self
            .assignment_reservations
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        m.retain(|_, (_, _, _, t)| now.duration_since(*t).as_secs() < 600);
        m.get(node_id)
            .filter(|(_, fp, a, _)| fp == model_fingerprint && a == addr)
            .map(|(asg, _, _, _)| asg.clone())
    }

    pub fn consume_assignment_reservation(
        &self,
        node_id: &str,
        model_fingerprint: &str,
        addr: &str,
    ) -> Option<Assignment> {
        let mut m = self
            .assignment_reservations
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        m.retain(|_, (_, _, _, t)| now.duration_since(*t).as_secs() < 600);
        let ok = m
            .get(node_id)
            .is_some_and(|(_, fp, a, _)| fp == model_fingerprint && a == addr);
        if ok {
            m.remove(node_id).map(|(asg, _, _, _)| asg)
        } else {
            None
        }
    }

    pub fn clear_assignment_reservation(&self, node_id: &str) {
        let mut m = self
            .assignment_reservations
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        m.remove(node_id);
    }

    pub fn assignment_reservations_snapshot(&self) -> Vec<(String, Assignment)> {
        let mut m = self
            .assignment_reservations
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        m.retain(|_, (_, _, _, t)| now.duration_since(*t).as_secs() < 600);
        m.iter()
            .map(|(k, (a, _, _, _))| (k.clone(), a.clone()))
            .collect()
    }

    pub fn recv_event_timeout(&self, timeout: Duration) -> anyhow::Result<Option<HeadEvent>> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(ev) = self.pop_stashed_event() {
                return Ok(Some(ev));
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(None);
            }
            let wait = std::cmp::min(
                Duration::from_millis(10),
                deadline.saturating_duration_since(now),
            );
            let rx = self.event_rx.lock().unwrap_or_else(|e| e.into_inner());
            match rx.recv_timeout(wait) {
                Ok(ev) => return Ok(Some(ev)),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    drop(rx);
                    return Ok(self.pop_stashed_event());
                }
            }
        }
    }

    /// Receive an event for `request_id`, stashing other requests' events.
    pub fn recv_event_timeout_for(
        &self,
        request_id: u64,
        timeout: Duration,
    ) -> anyhow::Result<Option<HeadEvent>> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(ev) = {
                let mut stash = self.event_stash.lock().unwrap_or_else(|e| e.into_inner());
                stash
                    .iter()
                    .position(|ev| head_event_request_id(ev) == request_id)
                    .map(|pos| stash.remove(pos).unwrap())
            } {
                return Ok(Some(ev));
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(None);
            }
            let wait = std::cmp::min(
                Duration::from_millis(10),
                deadline.saturating_duration_since(now),
            );
            let rx = self.event_rx.lock().unwrap_or_else(|e| e.into_inner());
            match rx.recv_timeout(wait) {
                Ok(ev) => {
                    if head_event_request_id(&ev) == request_id {
                        return Ok(Some(ev));
                    }
                    drop(rx);
                    let mut stash = self.event_stash.lock().unwrap_or_else(|e| e.into_inner());
                    stash.push_back(ev);
                    while stash.len() >= MAX_EVENT_STASH {
                        stash.pop_front();
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    drop(rx);
                    let mut stash = self.event_stash.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(pos) = stash
                        .iter()
                        .position(|ev| head_event_request_id(ev) == request_id)
                    {
                        return Ok(Some(stash.remove(pos).unwrap()));
                    }
                    return Ok(None);
                }
            }
        }
    }

    pub fn try_recv_event(&self) -> anyhow::Result<Option<HeadEvent>> {
        if let Some(ev) = self.pop_stashed_event() {
            return Ok(Some(ev));
        }
        let rx = self.event_rx.lock().unwrap_or_else(|e| e.into_inner());
        match rx.try_recv() {
            Ok(ev) => Ok(Some(ev)),
            Err(std::sync::mpsc::TryRecvError::Empty) => Ok(None),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                drop(rx);
                Ok(self.pop_stashed_event())
            }
        }
    }

    /// Receive an event for `request_id`, stashing events for other requests.
    pub fn try_recv_event_for(&self, request_id: u64) -> anyhow::Result<Option<HeadEvent>> {
        // Check stash first.
        {
            let mut stash = self.event_stash.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = stash
                .iter()
                .position(|ev| head_event_request_id(ev) == request_id)
            {
                return Ok(Some(stash.remove(pos).unwrap()));
            }
        }
        // Drain rx, stash non-matching.
        let rx = self.event_rx.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match rx.try_recv() {
                Ok(ev) => {
                    if head_event_request_id(&ev) == request_id {
                        return Ok(Some(ev));
                    }
                    drop(rx);
                    let mut stash = self.event_stash.lock().unwrap_or_else(|e| e.into_inner());
                    stash.push_back(ev);
                    while stash.len() >= MAX_EVENT_STASH {
                        stash.pop_front();
                    }
                    return Ok(None);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => return Ok(None),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    drop(rx);
                    let mut stash = self.event_stash.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(pos) = stash
                        .iter()
                        .position(|ev| head_event_request_id(ev) == request_id)
                    {
                        return Ok(Some(stash.remove(pos).unwrap()));
                    }
                    return Ok(None);
                }
            }
        }
    }

    fn pop_stashed_event(&self) -> Option<HeadEvent> {
        let mut stash = self.event_stash.lock().unwrap_or_else(|e| e.into_inner());
        stash.pop_front()
    }

    pub fn stats(&self) -> HeadStatsSnapshot {
        self.stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot()
    }

    pub fn trusted_ple_nodes(&self) -> BTreeSet<String> {
        self.trusted_ple_nodes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn model_fingerprints(&self) -> &[ModelFingerprint] {
        &self.model_fingerprints
    }

    pub fn ple_layers(&self) -> &[u32] {
        &self.ple_layers
    }

    pub fn require_rank0_ple(&self) -> bool {
        self.require_rank0_ple
    }

    pub fn head_local_end(&self) -> u32 {
        self.head_local_end
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn set_head_local_end(&self, v: u32) {
        self.head_local_end
            .store(v, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn shutdown(&self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = self.submit_tx.try_send(SubmitCmd::Shutdown);
        let peers = self.peers.lock().unwrap_or_else(|e| e.into_inner());
        for p in peers.iter() {
            p.stop.store(true, Ordering::Relaxed);
        }
    }

    pub fn join(mut self) -> anyhow::Result<()> {
        self.shutdown();
        let mut first_err: Option<anyhow::Error> = None;
        if let Some(j) = self.router.take() {
            join_thread(j, &mut first_err);
        }
        let mut peers = self
            .peers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .collect::<Vec<_>>();
        for mut p in peers.drain(..) {
            if let Some(j) = p.rx.take() {
                join_thread(j, &mut first_err);
            }
            if let Some(j) = p.tx.take() {
                join_thread(j, &mut first_err);
            }
        }
        if let Some(e) = first_err {
            Err(e)
        } else {
            Ok(())
        }
    }
}

impl Drop for HeadRuntime {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn join_thread(j: JoinHandle<anyhow::Result<()>>, first_err: &mut Option<anyhow::Error>) {
    match j.join() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            if first_err.is_none() {
                *first_err = Some(e);
            }
        }
        Err(_) => {
            if first_err.is_none() {
                *first_err = Some(anyhow!("thread panicked"));
            }
        }
    }
}

enum SubmitCmd {
    Submit(BoundaryBatch),
    Cancel {
        request_id: u64,
        reason: Option<String>,
    },
    SaveRollback {
        request_id: u64,
        resp: SyncSender<anyhow::Result<()>>,
    },
    RestoreRollback {
        request_id: u64,
        resp: SyncSender<anyhow::Result<()>>,
    },
    ClearRollback {
        request_id: u64,
    },
    ApplyAssignments {
        assignments: Vec<Assignment>,
        generation: u64,
        resp: SyncSender<anyhow::Result<()>>,
    },
    AddPeer {
        node: crate::net::config::NodeConfig,
        assignment: Assignment,
        resp: SyncSender<anyhow::Result<()>>,
    },
    AddPeerReady {
        node: crate::net::config::NodeConfig,
        assignment: Assignment,
        peer: ConnectedPeer,
        resp: SyncSender<anyhow::Result<()>>,
    },
    AddPeerFailed {
        node_id: String,
        error: String,
        resp: SyncSender<anyhow::Result<()>>,
    },
    Shutdown,
}

#[derive(Debug)]
enum PeerInbound {
    Frame {
        peer_id: String,
        conn_id: u64,
        frame: Frame,
    },
    Eof {
        peer_id: String,
        conn_id: u64,
    },
    Error {
        peer_id: String,
        conn_id: u64,
        error: String,
    },
}

#[derive(Debug)]
enum PeerOutbound {
    Frame(Frame),
}

struct PeerSender {
    tx: SyncSender<PeerOutbound>,
    outbound_depth: Arc<AtomicU64>,
    range: std::ops::Range<u32>,
    conn_id: u64,
}

#[derive(Debug, Clone, Default)]
struct PeerStatsInner {
    node_id: String,
    address: String,
    assigned_model: Option<String>,
    range: Option<LayerRange>,
    connected: bool,
    link: LinkStats,
    last_heartbeat_unix_ms: Option<u64>,
    outbound_queue_depth: usize,
    has_ple_table: bool,
    caps: crate::net::protocol::NodeWireCaps,
    memory: crate::net::telemetry::MemoryPressureSample,
    mmap_residency_ratio: Option<f64>,
    io_stall_ratio: Option<f64>,
    storage_backed: bool,
    // Stage timing (additive)
    phase: Option<crate::net::telemetry::StagePhase>,
    context_bucket: Option<crate::net::telemetry::ContextBucketId>,
    input_wait_ms: Option<f64>,
    compute_ms: Option<f64>,
    memory_stall_ms: Option<f64>,
    output_send_ms: Option<f64>,
    queue_wait_ms: Option<f64>,
    effective_stage_ms: Option<f64>,
    ms_per_layer: Option<f64>,
    kv_length: Option<u32>,
    tokens_processed_window: Option<u32>,
    tokens_per_sec: Option<f64>,
    owned_layers: Option<u32>,
}

#[derive(Debug)]
struct HeadStatsInner {
    node_id: String,
    active_requests: usize,
    peers: HashMap<String, PeerStatsInner>,
    pending_adds: Vec<(String, LayerRange)>,
}

impl HeadStatsInner {
    fn new(node_id: String) -> Self {
        Self {
            node_id,
            active_requests: 0,
            peers: HashMap::new(),
            pending_adds: Vec::new(),
        }
    }

    fn snapshot(&self) -> HeadStatsSnapshot {
        let mut peers: Vec<PeerSnapshot> = self
            .peers
            .values()
            .map(|p| PeerSnapshot {
                node_id: p.node_id.clone(),
                address: p.address.clone(),
                assigned_model: p.assigned_model.clone(),
                range: p.range.clone(),
                connected: p.connected,
                link: p.link.clone(),
                last_heartbeat_unix_ms: p.last_heartbeat_unix_ms,
                outbound_queue_depth: p.outbound_queue_depth,
                has_ple_table: p.has_ple_table,
                caps: p.caps.clone(),
                memory: p.memory.clone(),
                mmap_residency_ratio: p.mmap_residency_ratio,
                io_stall_ratio: p.io_stall_ratio,
                storage_backed: p.storage_backed,
                phase: p.phase,
                context_bucket: p.context_bucket,
                input_wait_ms: p.input_wait_ms,
                compute_ms: p.compute_ms,
                memory_stall_ms: p.memory_stall_ms,
                output_send_ms: p.output_send_ms,
                queue_wait_ms: p.queue_wait_ms,
                effective_stage_ms: p.effective_stage_ms,
                ms_per_layer: p.ms_per_layer,
                kv_length: p.kv_length,
                tokens_processed_window: p.tokens_processed_window,
                tokens_per_sec: p.tokens_per_sec,
                owned_layers: p.owned_layers,
            })
            .collect();
        peers.sort_by(|a, b| a.node_id.cmp(&b.node_id));
        HeadStatsSnapshot {
            node_id: self.node_id.clone(),
            active_requests: self.active_requests,
            peers,
            pending_adds: self.pending_adds.clone(),
        }
    }
}

struct ConnectedPeer {
    runtime: PeerRuntime,
    out_tx: SyncSender<PeerOutbound>,
    outbound_depth: Arc<AtomicU64>,
    peer_info: crate::net::transport::PeerInfo,
    conn_id: u64,
}

#[derive(Debug, Clone, Copy)]
struct ActiveRequest {
    next_seq: u64,
    last_stage: usize,
    done: bool,
}

fn storage_tier_from_caps(s: &str) -> crate::net::config::StorageTier {
    match s {
        "ram" => crate::net::config::StorageTier::Ram,
        "ssd" => crate::net::config::StorageTier::Ssd,
        "nvme" => crate::net::config::StorageTier::Nvme,
        "hdd" => crate::net::config::StorageTier::Hdd,
        _ => crate::net::config::StorageTier::Unknown,
    }
}

fn node_weight(node: &crate::net::config::NodeConfig) -> f32 {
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

fn connect_peer(
    node: &crate::net::config::NodeConfig,
    cluster: &ClusterConfig,
    model_id: &str,
    assignment: &Assignment,
    outbound_cap: usize,
    assignment_generation: u64,
    model_fingerprints: &[ModelFingerprint],
    inbound_tx: SyncSender<PeerInbound>,
    global_stop: Arc<AtomicBool>,
) -> anyhow::Result<ConnectedPeer> {
    let mut conn = FramedConnection::connect(&node.address, &cluster.transport)
        .with_context(|| format!("tcp connect {}", node.address))?;
    let head_node = cluster.nodes.iter().find(|n| n.role == NodeRole::Head);
    let mem_sample = crate::net::telemetry::sample_memory_pressure();
    let head_caps = crate::net::protocol::NodeWireCaps {
        has_gpu: head_node.map(|n| n.capabilities.has_gpu).unwrap_or(false),
        gpu_name: head_node.and_then(|n| n.capabilities.gpu_name.clone()),
        gpu_vram_bytes: head_node.and_then(|n| n.capabilities.gpu_vram_bytes),
        cpu_cores: std::thread::available_parallelism()
            .ok()
            .map(|n| n.get() as u32)
            .or_else(|| head_node.and_then(|n| n.capabilities.cpu_cores)),
        arch: Some(std::env::consts::ARCH.to_string()),
        cpu_executor: true,
        gpu_executor: head_node
            .map(|n| n.capabilities.gpu_executor)
            .unwrap_or(false),
        has_ple_table: head_node
            .map(|n| n.capabilities.has_ple_table)
            .unwrap_or(false),
        memory_budget_bytes: head_node
            .and_then(|n| n.memory.budget_bytes)
            .or(mem_sample.total_bytes),
        memory_allocatable_bytes: head_node
            .and_then(|n| n.memory.allocatable_bytes)
            .or(mem_sample.available_bytes),
        memory_reserve_bytes: head_node.map(|n| n.memory.reserve_bytes),
        storage_tier: head_node
            .map(|n| n.capabilities.storage_tier.as_str().to_string())
            .unwrap_or_default(),
        mmap_weights: head_node
            .map(|n| n.capabilities.mmap_weights)
            .unwrap_or(false),
        storage_bytes: head_node.and_then(|n| n.memory.storage_bytes),
        supports_rollback: false,
    };
    let hello = HelloParams {
        node_id: head_node
            .map(|n| n.node_id.clone())
            .unwrap_or_else(|| "head".to_string()),
        models: cluster.models.iter().map(|m| m.model_id.clone()).collect(),
        max_frame_len: cluster.transport.max_frame_len,
        has_ple_table: head_caps.has_ple_table,
        model_fingerprints: model_fingerprints.to_vec(),
        caps: head_caps,
    };
    let expect = HandshakeExpect {
        expected_protocol: crate::net::protocol::PROTOCOL_VERSION,
        required_models: vec![model_id.to_string()],
        min_peer_max_frame_len: crate::net::protocol::HEADER_LEN as u32,
        require_ple_table: false,
        expected_model_fingerprints: model_fingerprints.to_vec(),
    };
    let peer_info = client_handshake(&mut conn, &hello, &expect)
        .with_context(|| format!("handshake with {}", node.node_id))?;
    ensure!(
        peer_info.node_id == node.node_id,
        "peer node_id mismatch: expected {}, got {}",
        node.node_id,
        peer_info.node_id
    );

    let range = LayerRange {
        start: assignment.layers.start,
        end: assignment.layers.end,
    };
    let assign_frame = Frame::control(
        CONTROL_REQUEST_ID,
        0,
        ControlMsg::Assignment {
            model_id: model_id.to_string(),
            generation: assignment_generation,
            range: range.clone(),
        },
    )
    .context("encode assignment")?;
    conn.write_frame_flush(&assign_frame)
        .with_context(|| format!("send assignment to {}", node.node_id))?;
    net_dbg!(
        "assignment sent peer={} model={} generation={} range={}..{}",
        node.node_id,
        model_id,
        assignment_generation,
        range.start,
        range.end
    );

    let tx_conn = conn.try_clone().context("clone peer connection for tx")?;
    let rx_conn = conn;
    let stop = Arc::new(AtomicBool::new(false));
    let outbound_depth = Arc::new(AtomicU64::new(0));
    let stats = Arc::new(Mutex::new(PeerStatsInner {
        node_id: node.node_id.clone(),
        address: node.address.clone(),
        assigned_model: Some(model_id.to_string()),
        range: Some(range),
        connected: true,
        link: LinkStats {
            peer_id: node.node_id.clone(),
            ..LinkStats::default()
        },
        last_heartbeat_unix_ms: None,
        outbound_queue_depth: 0,
        has_ple_table: node.capabilities.has_ple_table,
        caps: peer_info.caps.clone(),
        memory: crate::net::telemetry::MemoryPressureSample::fallback(),
        mmap_residency_ratio: None,
        io_stall_ratio: None,
        storage_backed: peer_info.caps.mmap_weights
            || storage_tier_from_caps(&peer_info.caps.storage_tier).is_storage_backed(),
        ..Default::default()
    }));
    let (out_tx, out_rx) = sync_channel::<PeerOutbound>(outbound_cap.max(1));
    let conn_id = NEXT_PEER_CONN_ID.fetch_add(1, Ordering::Relaxed);

    let rx_stop = stop.clone();
    let rx_global = global_stop.clone();
    let rx_peer = node.node_id.clone();
    let rx_stats = stats.clone();
    let rx_inbound = inbound_tx.clone();
    let rx_conn_id = conn_id;
    let rx = thread::Builder::new()
        .name(format!("head-rx-{}", node.node_id))
        .spawn(move || {
            peer_rx_loop(
                rx_conn, rx_peer, rx_conn_id, rx_inbound, rx_stats, rx_stop, rx_global,
            )
        })
        .context("spawn head peer rx")?;

    let tx_stop = stop.clone();
    let tx_global = global_stop.clone();
    let tx_peer = node.node_id.clone();
    let tx_inbound = inbound_tx;
    let tx_stats = stats.clone();
    let tx_depth = outbound_depth.clone();
    let tx_conn_id = conn_id;
    let tx = thread::Builder::new()
        .name(format!("head-tx-{}", node.node_id))
        .spawn(move || {
            peer_tx_loop(
                tx_conn, out_rx, tx_peer, tx_conn_id, tx_inbound, tx_stats, tx_depth, tx_stop,
                tx_global,
            )
        })
        .context("spawn head peer tx")?;

    Ok(ConnectedPeer {
        runtime: PeerRuntime {
            node_id: node.node_id.clone(),
            stop,
            rx: Some(rx),
            tx: Some(tx),
        },
        out_tx,
        outbound_depth,
        peer_info,
        conn_id,
    })
}

fn peer_rx_loop(
    mut conn: FramedConnection,
    peer_id: String,
    conn_id: u64,
    inbound_tx: SyncSender<PeerInbound>,
    stats: Arc<Mutex<PeerStatsInner>>,
    stop: Arc<AtomicBool>,
    global_stop: Arc<AtomicBool>,
) -> anyhow::Result<()> {
    let mut bw = BandwidthEstimator::new(0.2);
    let mut bw_window_bytes: u64 = 0;
    let mut bw_window_start = Instant::now();
    while !stop.load(Ordering::Relaxed) && !global_stop.load(Ordering::Relaxed) {
        match conn.read_frame() {
            Ok(Some(frame)) => {
                let len = frame.header().len as u64;
                bw_window_bytes = bw_window_bytes.saturating_add(len);
                let elapsed = bw_window_start.elapsed();
                if elapsed.as_millis() >= 500 || bw_window_bytes >= 256 * 1024 {
                    bw.record_transfer(bw_window_bytes, elapsed);
                    bw_window_bytes = 0;
                    bw_window_start = Instant::now();
                }
                {
                    let mut st = stats.lock().unwrap_or_else(|e| e.into_inner());
                    st.link.bytes_received = st.link.bytes_received.saturating_add(len);
                    if let Some(bps) = bw.bps() {
                        st.link.bandwidth_bps = Some(bps);
                    }
                }
                if send_peer_inbound(
                    &inbound_tx,
                    &stop,
                    &global_stop,
                    PeerInbound::Frame {
                        peer_id: peer_id.clone(),
                        conn_id,
                        frame,
                    },
                )
                .is_err()
                {
                    break;
                }
            }
            Ok(None) => {
                net_dbg!("head peer connection close peer={} reason=eof", peer_id);
                let _ = send_peer_inbound(
                    &inbound_tx,
                    &stop,
                    &global_stop,
                    PeerInbound::Eof {
                        peer_id: peer_id.clone(),
                        conn_id,
                    },
                );
                break;
            }
            Err(e) => {
                let err = format!("{e:#}");
                net_dbg!("head peer connection error peer={} err={err}", peer_id);
                {
                    let mut st = stats.lock().unwrap_or_else(|e| e.into_inner());
                    st.connected = false;
                    st.link.last_error = Some(err.clone());
                }
                let _ = send_peer_inbound(
                    &inbound_tx,
                    &stop,
                    &global_stop,
                    PeerInbound::Error {
                        peer_id: peer_id.clone(),
                        conn_id,
                        error: err,
                    },
                );
                break;
            }
        }
    }
    stop.store(true, Ordering::Relaxed);
    let mut st = stats.lock().unwrap_or_else(|e| e.into_inner());
    st.connected = false;
    Ok(())
}

fn send_peer_inbound(
    tx: &SyncSender<PeerInbound>,
    stop: &AtomicBool,
    global_stop: &AtomicBool,
    mut msg: PeerInbound,
) -> Result<(), ()> {
    loop {
        if stop.load(Ordering::Relaxed) || global_stop.load(Ordering::Relaxed) {
            return Err(());
        }
        match tx.try_send(msg) {
            Ok(()) => return Ok(()),
            Err(TrySendError::Full(m)) => {
                msg = m;
                thread::sleep(Duration::from_millis(5));
            }
            Err(TrySendError::Disconnected(_)) => return Err(()),
        }
    }
}

fn peer_tx_loop(
    mut conn: FramedConnection,
    out_rx: Receiver<PeerOutbound>,
    peer_id: String,
    conn_id: u64,
    inbound_tx: SyncSender<PeerInbound>,
    stats: Arc<Mutex<PeerStatsInner>>,
    outbound_depth: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    global_stop: Arc<AtomicBool>,
) -> anyhow::Result<()> {
    let mut bw = BandwidthEstimator::new(0.2);
    let mut bw_window_bytes: u64 = 0;
    let mut bw_window_start = Instant::now();
    let mut tx_error: Option<String> = None;
    while !stop.load(Ordering::Relaxed) && !global_stop.load(Ordering::Relaxed) {
        let msg = match out_rx.recv_timeout(Duration::from_millis(50)) {
            Ok(m) => m,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        dec_depth(&outbound_depth, &stats);
        match msg {
            PeerOutbound::Frame(frame) => {
                let len = frame.header().len as u64;
                if let Err(e) = conn.write_frame(&frame) {
                    let err = format!("{e:#}");
                    net_dbg!("head peer tx connection error peer={} err={err}", peer_id);
                    {
                        let mut st = stats.lock().unwrap_or_else(|e| e.into_inner());
                        st.connected = false;
                        st.link.last_error = Some(format!("tx: {err}"));
                    }
                    tx_error = Some(err);
                    stop.store(true, Ordering::Relaxed);
                    break;
                }
                bw_window_bytes = bw_window_bytes.saturating_add(len);
                let elapsed = bw_window_start.elapsed();
                if elapsed.as_millis() >= 500 || bw_window_bytes >= 256 * 1024 {
                    bw.record_transfer(bw_window_bytes, elapsed);
                    bw_window_bytes = 0;
                    bw_window_start = Instant::now();
                }
                let mut st = stats.lock().unwrap_or_else(|e| e.into_inner());
                st.link.bytes_sent = st.link.bytes_sent.saturating_add(len);
                if let Some(bps) = bw.bps() {
                    if st.link.bandwidth_bps.unwrap_or(0.0) <= 0.0 {
                        st.link.bandwidth_bps = Some(bps);
                    }
                }
            }
        }
    }
    stop.store(true, Ordering::Relaxed);
    {
        let mut st = stats.lock().unwrap_or_else(|e| e.into_inner());
        st.connected = false;
    }
    if !global_stop.load(Ordering::Relaxed) {
        let err = tx_error.unwrap_or_else(|| "peer tx stopped".to_string());
        let _ = send_peer_inbound(
            &inbound_tx,
            &stop,
            &global_stop,
            PeerInbound::Error {
                peer_id: peer_id.clone(),
                conn_id,
                error: err,
            },
        );
    }
    Ok(())
}

fn dec_depth(depth: &AtomicU64, stats: &Arc<Mutex<PeerStatsInner>>) {
    let prev = depth.load(Ordering::Relaxed);
    let d = prev.saturating_sub(1);
    depth.store(d, Ordering::Relaxed);
    let mut st = stats.lock().unwrap_or_else(|e| e.into_inner());
    st.outbound_queue_depth = d as usize;
}

struct RouterState {
    stop: Arc<AtomicBool>,
    stats: Arc<Mutex<HeadStatsInner>>,
    event_tx: SyncSender<HeadEvent>,
    event_stash: Arc<Mutex<VecDeque<HeadEvent>>>,
    event_stash_overflow: Arc<AtomicBool>,
    submit_rx: Receiver<SubmitCmd>,
    inbound_rx: Receiver<PeerInbound>,
    peer_senders: HashMap<String, PeerSender>,
    ordered_nodes: Vec<String>,
    model_id: String,
    n_layer: u32,
    max_active_requests: usize,
    ping_interval_ms: u64,
    cluster: crate::net::config::ClusterConfig,
    model_fingerprints: Vec<ModelFingerprint>,
    assignment_generation: u64,
    peer_runtimes: Arc<Mutex<Vec<PeerRuntime>>>,
    inbound_tx: SyncSender<PeerInbound>,
    submit_tx: SyncSender<SubmitCmd>,
    trusted_ple_nodes: Arc<Mutex<BTreeSet<String>>>,
    head_local_end: Arc<std::sync::atomic::AtomicU32>,
    pending_adds: HashMap<String, std::ops::Range<u32>>,
    ple_layers: Vec<u32>,
    require_rank0_ple: bool,
    rollback_snapshots: HashMap<u64, ActiveRequest>,
    assignment_reservations:
        Arc<Mutex<HashMap<String, (Assignment, String, String, std::time::Instant)>>>,
}

fn router_loop(mut st: RouterState) -> anyhow::Result<()> {
    let mut active: HashMap<u64, ActiveRequest> = HashMap::new();
    let mut cancelled = RecentRequestIds::default();
    let mut finished = RecentRequestIds::default();
    let mut ping_nonce: u64 = 1;
    let mut last_ping = Instant::now();
    let mut rank_by_node: HashMap<String, usize> = st
        .ordered_nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.clone(), i))
        .collect();

    while !st.stop.load(Ordering::Relaxed) {
        maybe_send_pings(&mut st, &mut ping_nonce, &mut last_ping);
        flush_head_events(&st);
        if st.event_stash_overflow.load(Ordering::Relaxed) {
            st.stop.store(true, Ordering::Relaxed);
            break;
        }
        st.rollback_snapshots
            .retain(|rid, _| active.contains_key(rid));

        // Drain submit commands non-blockingly first.
        loop {
            match st.submit_rx.try_recv() {
                Ok(cmd) => {
                    if handle_submit_cmd(
                        cmd,
                        &mut st,
                        &mut active,
                        &mut cancelled,
                        &mut finished,
                        &mut rank_by_node,
                    )? {
                        return Ok(());
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => return Ok(()),
            }
        }

        match st.inbound_rx.recv_timeout(Duration::from_millis(20)) {
            Ok(msg) => {
                // Drain pending submit cmds before handling inbound so AddPeerReady/AddPeerFailed
                // are not starved by a rejected-assignment error frame from the same peer.
                loop {
                    match st.submit_rx.try_recv() {
                        Ok(cmd) => {
                            if handle_submit_cmd(
                                cmd,
                                &mut st,
                                &mut active,
                                &mut cancelled,
                                &mut finished,
                                &mut rank_by_node,
                            )? {
                                return Ok(());
                            }
                        }
                        Err(std::sync::mpsc::TryRecvError::Empty) => break,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => return Ok(()),
                    }
                }
                handle_peer_inbound(
                    msg,
                    &mut st,
                    &mut active,
                    &mut cancelled,
                    &mut finished,
                    &mut rank_by_node,
                )?;
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }

        {
            let min_active = active.keys().copied().min();
            cancelled.advance_floor(min_active);
            finished.advance_floor(min_active);
            let mut stats = st.stats.lock().unwrap_or_else(|e| e.into_inner());
            stats.active_requests = active.len();
        }
    }

    // Best-effort cancel/notify on shutdown.
    if st.event_stash_overflow.load(Ordering::Relaxed) {
        let mut stash = st.event_stash.lock().unwrap_or_else(|e| e.into_inner());
        stash.clear();
        stash.push_back(HeadEvent::Error {
            request_id: 0,
            code: 503,
            message: "head event stash overflow; runtime stopped".to_string(),
        });
        let mut req_ids: Vec<u64> = active.keys().copied().collect();
        req_ids.sort_unstable();
        for req_id in req_ids {
            if finished.insert_allow_stale(req_id) && stash.len() < MAX_EVENT_STASH {
                stash.push_back(HeadEvent::Error {
                    request_id: req_id,
                    code: 503,
                    message: "head event stash overflow; runtime stopped".to_string(),
                });
            }
        }
    } else {
        for req_id in active.keys().copied().collect::<Vec<_>>() {
            if finished.insert_allow_stale(req_id) {
                emit_head_event(
                    &st,
                    HeadEvent::Error {
                        request_id: req_id,
                        code: 503,
                        message: "head shutdown".to_string(),
                    },
                );
            }
        }
    }
    Ok(())
}

fn handle_submit_cmd(
    cmd: SubmitCmd,
    st: &mut RouterState,
    active: &mut HashMap<u64, ActiveRequest>,
    cancelled: &mut RecentRequestIds,
    finished: &mut RecentRequestIds,
    rank_by_node: &mut HashMap<String, usize>,
) -> anyhow::Result<bool> {
    match cmd {
        SubmitCmd::Shutdown => {
            st.stop.store(true, Ordering::Relaxed);
            Ok(true)
        }
        SubmitCmd::Cancel { request_id, reason } => {
            handle_cancel(
                request_id,
                reason,
                st,
                active,
                cancelled,
                finished,
                rank_by_node,
            )?;
            Ok(false)
        }
        SubmitCmd::SaveRollback { request_id, resp } => {
            let r = handle_rollback(
                request_id,
                RollbackKind::Save,
                st,
                active,
                cancelled,
                finished,
            );
            let _ = resp.send(r);
            Ok(false)
        }
        SubmitCmd::RestoreRollback { request_id, resp } => {
            let r = handle_rollback(
                request_id,
                RollbackKind::Restore,
                st,
                active,
                cancelled,
                finished,
            );
            let _ = resp.send(r);
            Ok(false)
        }
        SubmitCmd::ClearRollback { request_id } => {
            let _ = handle_rollback(
                request_id,
                RollbackKind::Clear,
                st,
                active,
                cancelled,
                finished,
            );
            Ok(false)
        }
        SubmitCmd::ApplyAssignments {
            assignments,
            generation,
            resp,
        } => {
            let r = handle_apply_assignments(
                st,
                active,
                finished,
                rank_by_node,
                assignments,
                generation,
            );
            let _ = resp.send(r);
            Ok(false)
        }
        SubmitCmd::AddPeer {
            node,
            assignment,
            resp,
        } => {
            handle_add_peer(st, active, rank_by_node, node, assignment, resp);
            Ok(false)
        }
        SubmitCmd::AddPeerReady {
            node,
            assignment,
            peer,
            resp,
        } => {
            handle_add_peer_ready(st, active, rank_by_node, node, assignment, peer, resp);
            Ok(false)
        }
        SubmitCmd::AddPeerFailed {
            node_id,
            error,
            resp,
        } => {
            st.pending_adds.remove(&node_id);
            let min_start = st
                .peer_senders
                .values()
                .map(|s| s.range.start)
                .chain(st.pending_adds.values().map(|r| r.start))
                .min()
                .unwrap_or(st.n_layer);
            st.head_local_end
                .store(min_start, std::sync::atomic::Ordering::Relaxed);
            {
                let mut s = st.stats.lock().unwrap_or_else(|e| e.into_inner());
                s.pending_adds = st
                    .pending_adds
                    .iter()
                    .map(|(k, v)| {
                        (
                            k.clone(),
                            LayerRange {
                                start: v.start,
                                end: v.end,
                            },
                        )
                    })
                    .collect();
                if let Some(p) = s.peers.get_mut(&node_id) {
                    p.connected = false;
                    p.has_ple_table = false;
                }
            }
            st.trusted_ple_nodes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&node_id);
            let _ = resp.send(Err(anyhow!(error.clone())));
            net_dbg!("head add_peer failed node={} err={}", node_id, error);
            Ok(false)
        }
        SubmitCmd::Submit(batch) => {
            handle_submit(batch, st, active, cancelled, finished, rank_by_node)?;
            Ok(false)
        }
    }
}

fn handle_submit(
    batch: BoundaryBatch,
    st: &mut RouterState,
    active: &mut HashMap<u64, ActiveRequest>,
    cancelled: &mut RecentRequestIds,
    finished: &mut RecentRequestIds,
    rank_by_node: &mut HashMap<String, usize>,
) -> anyhow::Result<()> {
    net_dbg!(
        "head handle_submit enter request_id={} seq={} layer_end={}",
        batch.request_id,
        batch.seq,
        batch.layer_end
    );
    if let Some(existing) = active.get(&batch.request_id) {
        let expected_seq = existing.next_seq;
        let done = existing.done;
        if batch.seq != expected_seq {
            active.remove(&batch.request_id);
            st.rollback_snapshots.remove(&batch.request_id);
            if let Ok(frame) = Frame::control(
                CONTROL_REQUEST_ID,
                0,
                ControlMsg::Cancel {
                    request_id: batch.request_id,
                    reason: Some("seq mismatch".into()),
                    ack: false,
                },
            ) {
                for (nid, sender) in &st.peer_senders {
                    let _ = send_peer_frame(
                        &sender.tx,
                        &sender.outbound_depth,
                        &st.stats,
                        nid,
                        frame.clone(),
                        &st.stop,
                    );
                }
            }
            cancelled.insert_allow_stale(batch.request_id);
            if finished.insert_allow_stale(batch.request_id) {
                emit_head_event(
                    &st,
                    HeadEvent::Error {
                        request_id: batch.request_id,
                        code: 400,
                        message: format!(
                            "request {} seq mismatch: expected {}, got {}",
                            batch.request_id, expected_seq, batch.seq
                        ),
                    },
                );
            }
            return Ok(());
        }
        if done {
            active.remove(&batch.request_id);
            st.rollback_snapshots.remove(&batch.request_id);
            if let Ok(frame) = Frame::control(
                CONTROL_REQUEST_ID,
                0,
                ControlMsg::Cancel {
                    request_id: batch.request_id,
                    reason: Some("already completed".into()),
                    ack: false,
                },
            ) {
                for (nid, sender) in &st.peer_senders {
                    let _ = send_peer_frame(
                        &sender.tx,
                        &sender.outbound_depth,
                        &st.stats,
                        nid,
                        frame.clone(),
                        &st.stop,
                    );
                }
            }
            cancelled.insert_allow_stale(batch.request_id);
            if finished.insert_allow_stale(batch.request_id) {
                emit_head_event(
                    &st,
                    HeadEvent::Error {
                        request_id: batch.request_id,
                        code: 409,
                        message: format!("request {} already completed", batch.request_id),
                    },
                );
            }
            return Ok(());
        }
    } else {
        if finished.is_stale_unknown(batch.request_id)
            || cancelled.is_stale_unknown(batch.request_id)
        {
            net_dbg!(
                "head drop stale unknown request_id={} seq={}",
                batch.request_id,
                batch.seq
            );
            emit_head_event(
                &st,
                HeadEvent::Error {
                    request_id: batch.request_id,
                    code: 409,
                    message: format!(
                        "request {} id below retention window; cannot safely accept",
                        batch.request_id
                    ),
                },
            );
            return Ok(());
        }
        if finished.contains(&batch.request_id) {
            return Ok(());
        }
        if cancelled.contains(&batch.request_id) {
            active.remove(&batch.request_id);
            if finished.insert_allow_stale(batch.request_id) {
                emit_head_event(
                    &st,
                    HeadEvent::Cancelled {
                        request_id: batch.request_id,
                        reason: Some("cancelled".into()),
                    },
                );
            }
            return Ok(());
        }
        if st.ordered_nodes.is_empty() {
            active.remove(&batch.request_id);
            if finished.insert_allow_stale(batch.request_id) {
                emit_head_event(
                    &st,
                    HeadEvent::Error {
                        request_id: batch.request_id,
                        code: 503,
                        message: "no worker ranks configured".to_string(),
                    },
                );
            }
            return Ok(());
        }
        if active.len() >= st.max_active_requests {
            if finished.insert_allow_stale(batch.request_id) {
                emit_head_event(
                    &st,
                    HeadEvent::Error {
                        request_id: batch.request_id,
                        code: 429,
                        message: "max active requests exceeded".to_string(),
                    },
                );
            }
            return Ok(());
        }
        active.insert(
            batch.request_id,
            ActiveRequest {
                next_seq: batch.seq,
                last_stage: usize::MAX,
                done: false,
            },
        );
    }

    let rank0 = st.ordered_nodes[0].clone();
    let Some(sender) = st.peer_senders.get(&rank0) else {
        active.remove(&batch.request_id);
        if finished.insert_allow_stale(batch.request_id) {
            emit_head_event(
                &st,
                HeadEvent::Error {
                    request_id: batch.request_id,
                    code: 502,
                    message: format!("missing sender for rank 0 node {rank0}"),
                },
            );
        }
        return Ok(());
    };
    let expected_start = sender.range.start;
    if batch.layer_end != expected_start {
        active.remove(&batch.request_id);
        if finished.insert_allow_stale(batch.request_id) {
            emit_head_event(
                &st,
                HeadEvent::Error {
                    request_id: batch.request_id,
                    code: 400,
                    message: format!(
                        "submit batch layer_end {} does not match rank0 start {}",
                        batch.layer_end, expected_start
                    ),
                },
            );
        }
        return Ok(());
    }
    let frame = match boundary_to_activation_frame(
        batch.request_id,
        batch.seq,
        &st.model_id,
        0,
        &batch,
        DType::F32,
    ) {
        Ok(f) => f,
        Err(e) => {
            active.remove(&batch.request_id);
            if finished.insert_allow_stale(batch.request_id) {
                emit_head_event(
                    &st,
                    HeadEvent::Error {
                        request_id: batch.request_id,
                        code: 500,
                        message: format!("encode activation: {e:#}"),
                    },
                );
            }
            return Ok(());
        }
    };
    let sender = st.peer_senders.get(&rank0).expect("checked above");
    net_dbg!(
        "head handle_submit send request_id={} seq={} peer={}",
        batch.request_id,
        batch.seq,
        rank0
    );
    if let Err(e) = send_peer_frame(
        &sender.tx,
        &sender.outbound_depth,
        &st.stats,
        &rank0,
        frame,
        &st.stop,
    ) {
        active.remove(&batch.request_id);
        mark_peer_disconnected(st, &rank0, &format!("send failed: {e:#}"));
        *rank_by_node = st
            .ordered_nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), i))
            .collect();
        if finished.insert_allow_stale(batch.request_id) {
            emit_head_event(
                &st,
                HeadEvent::Error {
                    request_id: batch.request_id,
                    code: 502,
                    message: format!("failed to send to rank 0 peer {rank0}: {e:#}"),
                },
            );
        }
        return Ok(());
    }
    if let Some(entry) = active.get_mut(&batch.request_id) {
        entry.next_seq = entry.next_seq.saturating_add(1);
        entry.last_stage = 0;
    }
    Ok(())
}

fn handle_apply_assignments(
    st: &mut RouterState,
    active: &mut HashMap<u64, ActiveRequest>,
    finished: &mut RecentRequestIds,
    rank_by_node: &mut HashMap<String, usize>,
    assignments: Vec<Assignment>,
    generation: u64,
) -> anyhow::Result<()> {
    net_dbg!(
        "head assignment apply start model={} generation={} assignments={}",
        st.model_id,
        generation,
        assignments.len()
    );
    let result: anyhow::Result<()> = (|| {
        ensure!(
            active.is_empty(),
            "cannot apply assignments while requests are active (request boundary required)"
        );
        ensure!(
            st.pending_adds.is_empty(),
            "cannot apply assignments while peer adds pending"
        );
        let mut expected_start: Option<u32> = None;
        ensure!(!assignments.is_empty(), "assignments must not be empty");
        for (idx, a) in assignments.iter().enumerate() {
            let expected_rank = u32::try_from(idx).expect("assignment count fits u32");
            ensure!(
                a.rank == expected_rank,
                "assignment rank must be ordered: expected {expected_rank}, got {} at index {idx}",
                a.rank
            );
            ensure!(!a.is_empty(), "empty layer range for node {}", a.node_id);
            if let Some(s) = expected_start {
                ensure!(
                    a.layers.start == s,
                    "gap/overlap at rank {}: expected start {}, got {}",
                    a.rank,
                    s,
                    a.layers.start
                );
            }
            ensure!(
                a.layers.end <= st.n_layer,
                "range end {} exceeds total_layers {} for node {}",
                a.layers.end,
                st.n_layer,
                a.node_id
            );
            expected_start = Some(a.layers.end);
        }
        let final_end = assignments.last().map(|a| a.layers.end).unwrap_or(0);
        ensure!(
            final_end == st.n_layer,
            "assignment coverage ends at {final_end}, expected {}",
            st.n_layer
        );
        let new_nodes: HashSet<String> = assignments.iter().map(|a| a.node_id.clone()).collect();
        let cur_nodes: HashSet<String> = st.peer_senders.keys().cloned().collect();
        ensure!(
            new_nodes == cur_nodes,
            "dynamic membership changes are not supported"
        );

        let mut applied_nodes = Vec::new();
        for a in &assignments {
            let frame = Frame::control(
                CONTROL_REQUEST_ID,
                0,
                ControlMsg::Assignment {
                    model_id: st.model_id.clone(),
                    generation,
                    range: LayerRange {
                        start: a.layers.start,
                        end: a.layers.end,
                    },
                },
            )
            .context("encode reassignment")?;
            let sender = st
                .peer_senders
                .get(&a.node_id)
                .ok_or_else(|| anyhow!("missing sender for node {}", a.node_id))?;
            if let Err(e) = send_peer_frame(
                &sender.tx,
                &sender.outbound_depth,
                &st.stats,
                &a.node_id,
                frame,
                &st.stop,
            )
            .with_context(|| format!("send reassignment to {}", a.node_id))
            {
                let reason = format!(
                    "assignment broadcast failed after partial apply (applied to {:?}): {e:#}",
                    applied_nodes
                );
                if let Ok(reset_frame) = Frame::control(
                    CONTROL_REQUEST_ID,
                    0,
                    ControlMsg::Reset {
                        reason: Some(reason.clone()),
                    },
                ) {
                    for (node_id, sender) in &st.peer_senders {
                        let _ = send_peer_frame(
                            &sender.tx,
                            &sender.outbound_depth,
                            &st.stats,
                            node_id,
                            reset_frame.clone(),
                            &st.stop,
                        );
                    }
                }
                for node_id in st.peer_senders.keys().cloned().collect::<Vec<_>>() {
                    mark_peer_disconnected(st, &node_id, &reason);
                }
                let ids: Vec<u64> = active.keys().copied().collect();
                for request_id in ids {
                    active.remove(&request_id);
                    if finished.insert_allow_stale(request_id) {
                        emit_head_event(
                            &st,
                            HeadEvent::Error {
                                request_id,
                                code: 502,
                                message: reason.clone(),
                            },
                        );
                    }
                }
                st.stop.store(true, Ordering::Relaxed);
                bail!(reason);
            }
            applied_nodes.push(a.node_id.clone());
            net_dbg!(
                "assignment sent peer={} model={} generation={} range={}..{}",
                a.node_id,
                st.model_id,
                generation,
                a.layers.start,
                a.layers.end
            );
        }

        let mut new_ordered = Vec::with_capacity(assignments.len());
        for a in &assignments {
            let sender = st
                .peer_senders
                .get_mut(&a.node_id)
                .ok_or_else(|| anyhow!("missing peer sender for assignment node {}", a.node_id))?;
            sender.range = a.layers.start..a.layers.end;
            new_ordered.push(a.node_id.clone());
        }
        st.ordered_nodes = new_ordered;
        rank_by_node.clear();
        for (i, n) in st.ordered_nodes.iter().enumerate() {
            rank_by_node.insert(n.clone(), i);
        }
        let min_start = assignments
            .iter()
            .map(|a| a.layers.start)
            .min()
            .unwrap_or(st.n_layer);
        st.head_local_end
            .store(min_start, std::sync::atomic::Ordering::Relaxed);
        st.assignment_generation = generation;
        let mut stats = st.stats.lock().unwrap_or_else(|e| e.into_inner());
        for a in &assignments {
            if let Some(p) = stats.peers.get_mut(&a.node_id) {
                p.assigned_model = Some(st.model_id.clone());
                p.range = Some(LayerRange {
                    start: a.layers.start,
                    end: a.layers.end,
                });
            }
        }
        Ok(())
    })();
    match &result {
        Ok(()) => net_dbg!(
            "head assignment apply success model={} generation={}",
            st.model_id,
            generation
        ),
        Err(e) => net_dbg!(
            "head assignment apply failure model={} generation={} err={e:#}",
            st.model_id,
            generation
        ),
    }
    result
}

fn handle_add_peer(
    st: &mut RouterState,
    active: &HashMap<u64, ActiveRequest>,
    rank_by_node: &mut HashMap<String, usize>,
    node: crate::net::config::NodeConfig,
    assignment: Assignment,
    resp: SyncSender<anyhow::Result<()>>,
) {
    if let Err(e) = (|| -> anyhow::Result<()> {
        ensure!(
            active.is_empty(),
            "cannot add peer while requests are active"
        );
        ensure!(
            assignment.layers.end > assignment.layers.start,
            "empty assignment range"
        );
        ensure!(
            assignment.layers.end <= st.n_layer,
            "assignment end exceeds n_layer"
        );
        let head_local_end = st.head_local_end.load(Ordering::Relaxed);
        let mut contiguous_prefix_end = head_local_end;
        loop {
            let next = st
                .peer_senders
                .iter()
                .find(|(nid, ps)| *nid != &node.node_id && ps.range.start == contiguous_prefix_end);
            let Some((_, ps)) = next else {
                break;
            };
            contiguous_prefix_end = ps.range.end;
        }
        ensure!(
            assignment.layers.start == head_local_end
                || assignment.layers.start == contiguous_prefix_end,
            "assignment must be contiguous with head_local_end {head_local_end} or connected prefix end {contiguous_prefix_end}"
        );
        if st.pending_adds.contains_key(&node.node_id) {
            anyhow::bail!("peer {} already has a pending add", node.node_id);
        }
        for (nid, r) in &st.pending_adds {
            let a = &assignment.layers;
            let overlap = a.start < r.end && r.start < a.end;
            ensure!(!overlap, "assignment overlaps pending add for {nid}");
        }
        {
            let mut res = st
                .assignment_reservations
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let now = std::time::Instant::now();
            res.retain(|_, (_, _, _, t)| now.duration_since(*t).as_secs() < 600);
            for (nid, (a, _, _, _)) in res.iter() {
                if nid == &node.node_id {
                    continue;
                }
                let overlap = assignment.layers.start < a.layers.end
                    && a.layers.start < assignment.layers.end;
                ensure!(!overlap, "assignment overlaps active reservation for {nid}");
            }
        }
        for (nid, ps) in &st.peer_senders {
            if nid == &node.node_id {
                continue;
            }
            let a = &assignment.layers;
            let b = &ps.range;
            let overlap = a.start < b.end && b.start < a.end;
            ensure!(!overlap, "assignment overlaps existing peer {nid}");
        }
        {
            let stats = st.stats.lock().unwrap_or_else(|e| e.into_inner());
            for p in stats.peers.values() {
                if p.node_id == node.node_id {
                    continue;
                }
                let Some(r) = p.range.as_ref() else {
                    continue;
                };
                let a = &assignment.layers;
                let overlap = a.start < r.end && r.start < a.end;
                ensure!(
                    !overlap,
                    "assignment overlaps known assigned peer {}",
                    p.node_id
                );
            }
        }
        let needs_ple = (st.require_rank0_ple && assignment.layers.start == 0)
            || st
                .ple_layers
                .iter()
                .any(|&l| assignment.layers.start <= l && l < assignment.layers.end);
        ensure!(
            !needs_ple || node.capabilities.has_ple_table,
            "peer {} lacks PLE table for PLE-required range {}..{}",
            node.node_id,
            assignment.layers.start,
            assignment.layers.end
        );
        Ok(())
    })() {
        let _ = resp.send(Err(e));
        return;
    }
    if let Some(existing) = st.peer_senders.get(&node.node_id) {
        let is_connected = st
            .stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .peers
            .get(&node.node_id)
            .map(|p| p.connected)
            .unwrap_or(false);
        if is_connected {
            if existing.range.start == assignment.layers.start
                && existing.range.end == assignment.layers.end
            {
                let _ = resp.send(Ok(()));
            } else {
                let _ = resp.send(Err(anyhow!(
                    "peer {} already connected with range {}..{}, requested {}..{}",
                    node.node_id,
                    existing.range.start,
                    existing.range.end,
                    assignment.layers.start,
                    assignment.layers.end
                )));
            }
            return;
        }
        // stale sender - allow replacement
        st.peer_senders.remove(&node.node_id);
        st.ordered_nodes.retain(|n| n != &node.node_id);
        *rank_by_node = st
            .ordered_nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), i))
            .collect();
        st.trusted_ple_nodes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&node.node_id);
        if let Some(p) = st
            .stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .peers
            .get_mut(&node.node_id)
        {
            p.connected = false;
            p.has_ple_table = false;
        }
        let old_runtimes: Vec<PeerRuntime> = {
            let mut runtimes = st.peer_runtimes.lock().unwrap_or_else(|e| e.into_inner());
            let mut keep = Vec::with_capacity(runtimes.len());
            let mut old = Vec::new();
            for rt in runtimes.drain(..) {
                if rt.node_id == node.node_id {
                    old.push(rt);
                } else {
                    keep.push(rt);
                }
            }
            *runtimes = keep;
            old
        };
        for mut rt in old_runtimes {
            rt.stop.store(true, Ordering::Relaxed);
            std::thread::spawn(move || {
                if let Some(j) = rt.rx.take() {
                    let _ = j.join();
                }
                if let Some(j) = rt.tx.take() {
                    let _ = j.join();
                }
            });
        }
        let min_start = st
            .peer_senders
            .values()
            .map(|s| s.range.start)
            .chain(st.pending_adds.values().map(|r| r.start))
            .min()
            .unwrap_or(st.n_layer);
        st.head_local_end
            .store(min_start, std::sync::atomic::Ordering::Relaxed);
    }
    st.pending_adds.insert(
        node.node_id.clone(),
        assignment.layers.start..assignment.layers.end,
    );
    {
        let mut s = st.stats.lock().unwrap_or_else(|e| e.into_inner());
        s.pending_adds = st
            .pending_adds
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    LayerRange {
                        start: v.start,
                        end: v.end,
                    },
                )
            })
            .collect();
    }
    let min_start = st
        .peer_senders
        .values()
        .map(|s| s.range.start)
        .chain(st.pending_adds.values().map(|r| r.start))
        .min()
        .unwrap_or(st.n_layer);
    st.head_local_end
        .store(min_start, std::sync::atomic::Ordering::Relaxed);
    let cluster = st.cluster.clone();
    let model_id = st.model_id.clone();
    let model_fingerprints = st.model_fingerprints.clone();
    let assignment_generation = st.assignment_generation;
    let inbound_tx = st.inbound_tx.clone();
    let stop = st.stop.clone();
    let submit_tx = st.submit_tx.clone();
    let node_id = node.node_id.clone();
    let resp_thread = resp.clone();
    let spawn_res = std::thread::Builder::new()
        .name(format!("head-connect-{node_id}"))
        .spawn(move || {
            match connect_peer(
                &node,
                &cluster,
                &model_id,
                &assignment,
                64,
                assignment_generation,
                &model_fingerprints,
                inbound_tx,
                stop,
            ) {
                Ok(peer) => {
                    let _ = submit_tx.send(SubmitCmd::AddPeerReady {
                        node: node.clone(),
                        assignment: assignment.clone(),
                        peer,
                        resp: resp_thread,
                    });
                }
                Err(e) => {
                    let err = format!("{e:#}");
                    let _ = submit_tx.send(SubmitCmd::AddPeerFailed {
                        node_id: node.node_id.clone(),
                        error: err.clone(),
                        resp: resp_thread,
                    });
                }
            }
        });
    if let Err(e) = spawn_res {
        st.pending_adds.remove(&node_id);
        let min_start = st
            .peer_senders
            .values()
            .map(|s| s.range.start)
            .chain(st.pending_adds.values().map(|r| r.start))
            .min()
            .unwrap_or(st.n_layer);
        st.head_local_end
            .store(min_start, std::sync::atomic::Ordering::Relaxed);
        {
            let mut s = st.stats.lock().unwrap_or_else(|e| e.into_inner());
            s.pending_adds = st
                .pending_adds
                .iter()
                .map(|(k, v)| {
                    (
                        k.clone(),
                        LayerRange {
                            start: v.start,
                            end: v.end,
                        },
                    )
                })
                .collect();
        }
        let _ = resp.send(Err(anyhow!(e).context("spawn head add_peer connect thread")));
    }
}

fn handle_add_peer_ready(
    st: &mut RouterState,
    active: &HashMap<u64, ActiveRequest>,
    rank_by_node: &mut HashMap<String, usize>,
    node: crate::net::config::NodeConfig,
    assignment: Assignment,
    mut peer: ConnectedPeer,
    resp: SyncSender<anyhow::Result<()>>,
) {
    st.pending_adds.remove(&node.node_id);
    {
        let mut s = st.stats.lock().unwrap_or_else(|e| e.into_inner());
        s.pending_adds = st
            .pending_adds
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    LayerRange {
                        start: v.start,
                        end: v.end,
                    },
                )
            })
            .collect();
    }
    if !active.is_empty() {
        let min_start = st
            .peer_senders
            .values()
            .map(|s| s.range.start)
            .chain(st.pending_adds.values().map(|r| r.start))
            .min()
            .unwrap_or(st.n_layer);
        st.head_local_end
            .store(min_start, std::sync::atomic::Ordering::Relaxed);
        peer.runtime.stop.store(true, Ordering::Relaxed);
        drop(peer.out_tx);
        let mut runtime = peer.runtime;
        std::thread::spawn(move || {
            if let Some(j) = runtime.rx.take() {
                let _ = j.join();
            }
            if let Some(j) = runtime.tx.take() {
                let _ = j.join();
            }
        });
        let _ = resp.send(Err(anyhow!(
            "cannot add peer while requests are active (request boundary required)"
        )));
        return;
    }
    let effective_has_ple = node.capabilities.has_ple_table && peer.peer_info.caps.has_ple_table;
    let reject = (|| -> anyhow::Result<()> {
        ensure!(
            !peer.runtime.stop.load(Ordering::Relaxed),
            "peer connection stopped"
        );
        ensure!(
            !st.peer_senders.contains_key(&node.node_id),
            "peer already connected"
        );
        let head_local_end = st.head_local_end.load(Ordering::Relaxed);
        let mut contiguous_prefix_end = head_local_end;
        loop {
            let next = st
                .peer_senders
                .iter()
                .find(|(nid, ps)| *nid != &node.node_id && ps.range.start == contiguous_prefix_end);
            let Some((_, ps)) = next else {
                break;
            };
            contiguous_prefix_end = ps.range.end;
        }
        ensure!(
            assignment.layers.start == head_local_end
                || assignment.layers.start == contiguous_prefix_end,
            "stale add: assignment not contiguous with head_local_end/connected prefix (head_local_end={}, prefix_end={}, got {}..{})",
            head_local_end,
            contiguous_prefix_end,
            assignment.layers.start,
            assignment.layers.end
        );
        ensure!(
            assignment.layers.end <= st.n_layer,
            "assignment end exceeds n_layer"
        );
        for (nid, ps) in &st.peer_senders {
            let a = &assignment.layers;
            let b = &ps.range;
            ensure!(
                !(a.start < b.end && b.start < a.end),
                "stale add overlaps peer {nid}"
            );
        }
        {
            let stats = st.stats.lock().unwrap_or_else(|e| e.into_inner());
            for p in stats.peers.values() {
                if p.node_id == node.node_id {
                    continue;
                }
                let Some(r) = p.range.as_ref() else {
                    continue;
                };
                let a = &assignment.layers;
                ensure!(
                    !(a.start < r.end && r.start < a.end),
                    "stale add overlaps known assigned peer {}",
                    p.node_id
                );
            }
        }
        for (nid, r) in &st.pending_adds {
            let a = &assignment.layers;
            let overlap = a.start < r.end && r.start < a.end;
            ensure!(!overlap, "stale add overlaps pending add for {nid}");
        }
        {
            let mut res = st
                .assignment_reservations
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let now = std::time::Instant::now();
            res.retain(|_, (_, _, _, t)| now.duration_since(*t).as_secs() < 600);
            for (nid, (a, _, _, _)) in res.iter() {
                if nid == &node.node_id {
                    continue;
                }
                let overlap = assignment.layers.start < a.layers.end
                    && a.layers.start < assignment.layers.end;
                ensure!(!overlap, "stale add overlaps active reservation for {nid}");
            }
        }
        let needs_ple = (st.require_rank0_ple && assignment.layers.start == 0)
            || st
                .ple_layers
                .iter()
                .any(|&l| assignment.layers.start <= l && l < assignment.layers.end);
        ensure!(
            !needs_ple || effective_has_ple,
            "peer {} lacks effective PLE table for PLE-required range {}..{}",
            node.node_id,
            assignment.layers.start,
            assignment.layers.end
        );
        Ok(())
    })();
    if let Err(e) = reject {
        net_dbg!(
            "head add_peer_ready rejected node={} err={e:#}",
            node.node_id
        );
        let min_start = st
            .peer_senders
            .values()
            .map(|s| s.range.start)
            .chain(st.pending_adds.values().map(|r| r.start))
            .min()
            .unwrap_or(st.n_layer);
        st.head_local_end
            .store(min_start, std::sync::atomic::Ordering::Relaxed);
        peer.runtime.stop.store(true, Ordering::Relaxed);
        drop(peer.out_tx);
        let mut runtime = peer.runtime;
        std::thread::spawn(move || {
            if let Some(j) = runtime.rx.take() {
                let _ = j.join();
            }
            if let Some(j) = runtime.tx.take() {
                let _ = j.join();
            }
        });
        let _ = resp.send(Err(e));
        return;
    }
    st.peer_senders.insert(
        node.node_id.clone(),
        PeerSender {
            tx: peer.out_tx.clone(),
            outbound_depth: peer.outbound_depth.clone(),
            range: assignment.layers.clone(),
            conn_id: peer.conn_id,
        },
    );
    if !st.ordered_nodes.iter().any(|n| n == &node.node_id) {
        st.ordered_nodes.push(node.node_id.clone());
    }
    st.ordered_nodes.sort_by_key(|n| {
        st.peer_senders
            .get(n)
            .map(|s| s.range.start)
            .unwrap_or(u32::MAX)
    });
    *rank_by_node = st
        .ordered_nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.clone(), i))
        .collect();
    {
        let mut stats = st.stats.lock().unwrap_or_else(|e| e.into_inner());
        let pi = &peer.peer_info;
        stats.peers.insert(
            node.node_id.clone(),
            PeerStatsInner {
                node_id: node.node_id.clone(),
                address: node.address.clone(),
                assigned_model: Some(st.model_id.clone()),
                range: Some(LayerRange {
                    start: assignment.layers.start,
                    end: assignment.layers.end,
                }),
                connected: true,
                link: LinkStats::default(),
                last_heartbeat_unix_ms: None,
                outbound_queue_depth: 0,
                has_ple_table: effective_has_ple,
                caps: pi.caps.clone(),
                memory: crate::net::telemetry::MemoryPressureSample::fallback(),
                mmap_residency_ratio: None,
                io_stall_ratio: None,
                storage_backed: pi.caps.mmap_weights
                    || storage_tier_from_caps(&pi.caps.storage_tier).is_storage_backed(),
                ..Default::default()
            },
        );
    }
    {
        let mut trusted = st
            .trusted_ple_nodes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if effective_has_ple {
            trusted.insert(node.node_id.clone());
        } else {
            trusted.remove(&node.node_id);
        }
    }
    let min_start = st
        .peer_senders
        .values()
        .map(|s| s.range.start)
        .chain(st.pending_adds.values().map(|r| r.start))
        .min()
        .unwrap_or(st.n_layer);
    st.head_local_end
        .store(min_start, std::sync::atomic::Ordering::Relaxed);
    st.peer_runtimes
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(peer.runtime);
    let _ = resp.send(Ok(()));
}

fn handle_cancel(
    request_id: u64,
    reason: Option<String>,
    st: &mut RouterState,
    active: &mut HashMap<u64, ActiveRequest>,
    cancelled: &mut RecentRequestIds,
    finished: &mut RecentRequestIds,
    _rank_by_node: &HashMap<String, usize>,
) -> anyhow::Result<()> {
    if cancelled.is_stale_unknown(request_id) || finished.is_stale_unknown(request_id) {
        emit_head_event(
            &st,
            HeadEvent::Error {
                request_id,
                code: 409,
                message: format!(
                    "request {} id below retention window; cancel rejected",
                    request_id
                ),
            },
        );
        return Ok(());
    }
    if !active.contains_key(&request_id) && finished.contains(&request_id) {
        return Ok(());
    }
    let was_cancelled = !cancelled.insert_allow_stale(request_id);
    active.remove(&request_id);
    if !was_cancelled {
        net_dbg!(
            "head cancel broadcast request_id={} reason={:?}",
            request_id,
            reason
        );
        let frame = Frame::control(
            CONTROL_REQUEST_ID,
            0,
            ControlMsg::Cancel {
                request_id,
                reason: reason.clone().or_else(|| Some("cancelled".to_string())),
                ack: false,
            },
        )
        .context("encode cancel")?;
        for (node_id, sender) in &st.peer_senders {
            let _ = send_peer_frame(
                &sender.tx,
                &sender.outbound_depth,
                &st.stats,
                node_id,
                frame.clone(),
                &st.stop,
            );
        }
        if finished.insert_allow_stale(request_id) {
            emit_head_event(&st, HeadEvent::Cancelled { request_id, reason });
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum RollbackKind {
    Save,
    Restore,
    Clear,
}

fn handle_rollback(
    request_id: u64,
    kind: RollbackKind,
    st: &mut RouterState,
    active: &mut HashMap<u64, ActiveRequest>,
    cancelled: &mut RecentRequestIds,
    finished: &mut RecentRequestIds,
) -> anyhow::Result<()> {
    ensure!(request_id != 0, "request_id must be non-zero");
    let msg = match kind {
        RollbackKind::Save => ControlMsg::SaveRollback { request_id },
        RollbackKind::Restore => ControlMsg::RestoreRollback { request_id },
        RollbackKind::Clear => ControlMsg::ClearRollback { request_id },
    };
    if matches!(kind, RollbackKind::Save) {
        if let Some(entry) = active.get(&request_id).copied() {
            st.rollback_snapshots.insert(request_id, entry);
        } else {
            st.rollback_snapshots.remove(&request_id);
        }
    }
    let frame = Frame::control(CONTROL_REQUEST_ID, 0, msg).context("encode rollback control")?;
    let mut first_err: Option<anyhow::Error> = None;
    for (node_id, sender) in &st.peer_senders {
        if let Err(e) = send_peer_frame(
            &sender.tx,
            &sender.outbound_depth,
            &st.stats,
            node_id,
            frame.clone(),
            &st.stop,
        ) {
            if matches!(kind, RollbackKind::Save | RollbackKind::Restore) {
                first_err = first_err.or(Some(e));
            }
        }
    }
    if let Some(e) = first_err {
        if matches!(kind, RollbackKind::Save | RollbackKind::Restore) {
            // Fail-closed: partial rollback broadcast can split-brain workers.
            let _ = {
                let reset = Frame::control(
                    CONTROL_REQUEST_ID,
                    0,
                    ControlMsg::Reset {
                        reason: Some(format!(
                            "rollback {:?} broadcast failed for request {}",
                            kind, request_id
                        )),
                    },
                );
                if let Ok(frame) = reset {
                    for (node_id, sender) in &st.peer_senders {
                        let _ = send_peer_frame(
                            &sender.tx,
                            &sender.outbound_depth,
                            &st.stats,
                            node_id,
                            frame.clone(),
                            &st.stop,
                        );
                    }
                }
            };
            let req_ids: Vec<u64> = active.keys().copied().collect();
            for rid in req_ids {
                active.remove(&rid);
                st.rollback_snapshots.remove(&rid);
                let _ = cancelled.insert_allow_stale(rid);
                if finished.insert_allow_stale(rid) {
                    emit_head_event(
                        &st,
                        HeadEvent::Error {
                            request_id: rid,
                            code: 502,
                            message: format!(
                                "head rollback {:?} broadcast failed; router stopped: {e:#}",
                                kind
                            ),
                        },
                    );
                }
            }
            st.rollback_snapshots.clear();
            st.stop.store(true, Ordering::Relaxed);
        } else {
            st.rollback_snapshots.remove(&request_id);
        }
        return Err(e);
    }
    match kind {
        RollbackKind::Restore => {
            if active.contains_key(&request_id) {
                if let Some(snap) = st.rollback_snapshots.get(&request_id).copied() {
                    active.insert(request_id, snap);
                }
            } else {
                st.rollback_snapshots.remove(&request_id);
            }
        }
        RollbackKind::Clear => {
            st.rollback_snapshots.remove(&request_id);
        }
        RollbackKind::Save => {}
    }
    Ok(())
}

fn handle_peer_inbound(
    msg: PeerInbound,
    st: &mut RouterState,
    active: &mut HashMap<u64, ActiveRequest>,
    cancelled: &mut RecentRequestIds,
    finished: &mut RecentRequestIds,
    rank_by_node: &mut HashMap<String, usize>,
) -> anyhow::Result<()> {
    match msg {
        PeerInbound::Frame {
            peer_id,
            conn_id,
            frame,
        } => {
            let Some(sender) = st.peer_senders.get(&peer_id) else {
                return Ok(());
            };
            if sender.conn_id != conn_id {
                return Ok(());
            }
            handle_peer_frame(
                peer_id,
                frame,
                st,
                active,
                cancelled,
                finished,
                rank_by_node,
            )
        }
        PeerInbound::Eof { peer_id, conn_id } => {
            let Some(sender) = st.peer_senders.get(&peer_id) else {
                return Ok(());
            };
            if sender.conn_id != conn_id {
                return Ok(());
            }
            mark_peer_disconnected(st, &peer_id, "peer eof");
            *rank_by_node = st
                .ordered_nodes
                .iter()
                .enumerate()
                .map(|(i, n)| (n.clone(), i))
                .collect();
            fail_requests_for_peer(st, active, finished, &peer_id, "peer disconnected");
            Ok(())
        }
        PeerInbound::Error {
            peer_id,
            conn_id,
            error,
        } => {
            let Some(sender) = st.peer_senders.get(&peer_id) else {
                return Ok(());
            };
            if sender.conn_id != conn_id {
                return Ok(());
            }
            mark_peer_disconnected(st, &peer_id, &format!("peer error: {error}"));
            *rank_by_node = st
                .ordered_nodes
                .iter()
                .enumerate()
                .map(|(i, n)| (n.clone(), i))
                .collect();
            fail_requests_for_peer(
                st,
                active,
                finished,
                &peer_id,
                &format!("peer error: {error}"),
            );
            Ok(())
        }
    }
}

fn handle_peer_frame(
    peer_id: String,
    frame: Frame,
    st: &mut RouterState,
    active: &mut HashMap<u64, ActiveRequest>,
    cancelled: &mut RecentRequestIds,
    finished: &mut RecentRequestIds,
    rank_by_node: &mut HashMap<String, usize>,
) -> anyhow::Result<()> {
    match frame {
        Frame::Activation {
            header,
            meta,
            payload,
            data_offset,
        } => {
            let request_id = header.request_id;
            let seq = header.seq;
            if !active.contains_key(&request_id) {
                if cancelled.contains(&request_id) || finished.contains(&request_id) {
                    return Ok(());
                }
                if cancelled.is_stale_unknown(request_id) || finished.is_stale_unknown(request_id) {
                    net_dbg!(
                        "head drop stale unknown activation request_id={} seq={} peer={}",
                        request_id,
                        seq,
                        peer_id
                    );
                    emit_head_event(
                        &st,
                        HeadEvent::Error {
                            request_id,
                            code: 409,
                            message: format!(
                                "request {} id below retention window; activation rejected",
                                request_id
                            ),
                        },
                    );
                    return Ok(());
                }
                net_dbg!(
                    "head drop unknown inactive activation request_id={} seq={} peer={}",
                    request_id,
                    seq,
                    peer_id
                );
                emit_head_event(
                    &st,
                    HeadEvent::Error {
                        request_id,
                        code: 400,
                        message: format!("unknown request {} activation rejected", request_id),
                    },
                );
                return Ok(());
            }
            let Some(req) = active.get_mut(&request_id) else {
                return Ok(());
            };
            let inflight_seq = req.next_seq.saturating_sub(1);
            let expected_rank = req.last_stage;
            let Some(&sender_rank) = rank_by_node.get(&peer_id) else {
                return Ok(());
            };
            if seq != inflight_seq || sender_rank != expected_rank || req.done {
                net_dbg!(
                    "head drop activation request_id={} seq={} peer={} sender_rank={} expected_seq={} expected_rank={} done={}",
                    request_id,
                    seq,
                    peer_id,
                    sender_rank,
                    inflight_seq,
                    expected_rank,
                    req.done
                );
                return Ok(());
            }
            let mut batch =
                match activation_to_boundary(request_id, seq, &meta, &payload[data_offset..]) {
                    Ok(b) => b,
                    Err(e) => {
                        active.remove(&request_id);
                        cancelled.remove(&request_id);
                        if finished.insert_allow_stale(request_id) {
                            emit_head_event(
                                &st,
                                HeadEvent::Error {
                                    request_id,
                                    code: 502,
                                    message: format!(
                                        "invalid activation from peer {peer_id}: {e:#}"
                                    ),
                                },
                            );
                        }
                        return Ok(());
                    }
                };
            let boundary_layer = batch.layer_end;
            if boundary_layer >= st.n_layer {
                req.done = false;
                if cancelled.contains(&request_id) {
                    active.remove(&request_id);
                    return Ok(());
                }
                batch.flags.has_logits = true;
                net_dbg!(
                    "head request terminal request_id={} seq={} layer_end={}",
                    request_id,
                    seq,
                    boundary_layer
                );
                emit_head_event(
                    &st,
                    HeadEvent::Terminal {
                        request_id,
                        seq,
                        batch,
                    },
                );
                // Prevent duplicate terminal emission on replayed activation for same seq.
                req.last_stage = usize::MAX;
                return Ok(());
            }
            let Some(next_node) = find_node_for_layer_start(&st.peer_senders, boundary_layer)
            else {
                active.remove(&request_id);
                cancelled.remove(&request_id);
                if finished.insert_allow_stale(request_id) {
                    emit_head_event(
                        &st,
                        HeadEvent::Error {
                            request_id,
                            code: 502,
                            message: format!(
                                "no worker owns layer_start {boundary_layer} for request {request_id}"
                            ),
                        },
                    );
                }
                return Ok(());
            };
            if let Some(&rank) = rank_by_node.get(&next_node) {
                req.last_stage = rank;
            }
            // Forward at boundary: next stage expects layer_start == its assigned start.
            batch.layer_start = boundary_layer;
            let Some(sender) = st.peer_senders.get(&next_node) else {
                active.remove(&request_id);
                cancelled.remove(&request_id);
                if finished.insert_allow_stale(request_id) {
                    emit_head_event(
                        &st,
                        HeadEvent::Error {
                            request_id,
                            code: 502,
                            message: format!("missing sender for next node {next_node}"),
                        },
                    );
                }
                return Ok(());
            };
            let out = match boundary_to_activation_frame(
                request_id,
                seq,
                &st.model_id,
                meta.session_id,
                &batch,
                meta.dtype,
            ) {
                Ok(f) => f,
                Err(e) => {
                    active.remove(&request_id);
                    cancelled.remove(&request_id);
                    if finished.insert_allow_stale(request_id) {
                        emit_head_event(
                            &st,
                            HeadEvent::Error {
                                request_id,
                                code: 500,
                                message: format!("encode activation: {e:#}"),
                            },
                        );
                    }
                    return Ok(());
                }
            };
            if let Err(e) = send_peer_frame(
                &sender.tx,
                &sender.outbound_depth,
                &st.stats,
                &next_node,
                out,
                &st.stop,
            ) {
                active.remove(&request_id);
                cancelled.remove(&request_id);
                mark_peer_disconnected(st, &next_node, &format!("send failed: {e:#}"));
                *rank_by_node = st
                    .ordered_nodes
                    .iter()
                    .enumerate()
                    .map(|(i, n)| (n.clone(), i))
                    .collect();
                if finished.insert_allow_stale(request_id) {
                    emit_head_event(
                        &st,
                        HeadEvent::Error {
                            request_id,
                            code: 502,
                            message: format!("failed to forward to peer {next_node}: {e:#}"),
                        },
                    );
                }
                return Ok(());
            }
            Ok(())
        }
        Frame::Control { header, msg } => handle_peer_control(
            peer_id,
            header.request_id,
            msg,
            st,
            active,
            cancelled,
            finished,
        ),
    }
}

fn apply_stage_metrics(p: &mut PeerStatsInner, metrics: &crate::net::protocol::NodeMetrics) {
    let has_stage = metrics.phase.is_some()
        || metrics.context_bucket.is_some()
        || metrics.effective_stage_ms > 0.0
        || metrics.compute_ms > 0.0
        || metrics.input_wait_ms > 0.0
        || metrics.output_send_ms > 0.0
        || metrics.memory_stall_ms > 0.0
        || metrics.queue_wait_ms > 0.0
        || metrics.ms_per_layer > 0.0
        || metrics.kv_length > 0
        || metrics.tokens_processed_window > 0
        || (metrics.tokens_per_sec.is_finite() && metrics.tokens_per_sec > 0.0)
        || metrics.owned_layers > 0;
    if !has_stage {
        return;
    }
    // Stage-bearing updates are sample-consistent: missing identity clears stale
    // phase/bucket instead of mixing fresh timings with old identity.
    p.phase = metrics.phase;
    p.context_bucket = metrics.context_bucket;
    p.input_wait_ms = Some(metrics.input_wait_ms.max(0.0) as f64);
    p.compute_ms = Some(metrics.compute_ms.max(0.0) as f64);
    p.memory_stall_ms = Some(metrics.memory_stall_ms.max(0.0) as f64);
    p.output_send_ms = Some(metrics.output_send_ms.max(0.0) as f64);
    p.queue_wait_ms = Some(metrics.queue_wait_ms.max(0.0) as f64);
    p.effective_stage_ms = if metrics.effective_stage_ms > 0.0 {
        Some(metrics.effective_stage_ms as f64)
    } else {
        None
    };
    p.ms_per_layer = if metrics.ms_per_layer > 0.0 {
        Some(metrics.ms_per_layer as f64)
    } else {
        None
    };
    p.kv_length = if metrics.kv_length > 0 {
        Some(metrics.kv_length)
    } else {
        None
    };
    p.tokens_processed_window = if metrics.tokens_processed_window > 0 {
        Some(metrics.tokens_processed_window)
    } else {
        None
    };
    p.tokens_per_sec = if metrics.tokens_per_sec.is_finite() && metrics.tokens_per_sec > 0.0 {
        Some(metrics.tokens_per_sec as f64)
    } else {
        None
    };
    p.owned_layers = if metrics.owned_layers > 0 {
        Some(metrics.owned_layers)
    } else {
        None
    };
}

fn handle_peer_control(
    peer_id: String,
    request_id: u64,
    msg: ControlMsg,
    st: &mut RouterState,
    active: &mut HashMap<u64, ActiveRequest>,
    cancelled: &mut RecentRequestIds,
    finished: &mut RecentRequestIds,
) -> anyhow::Result<()> {
    match msg {
        ControlMsg::Pong {
            nonce,
            sent_unix_ms,
            ..
        } => {
            let now = now_unix_ms();
            let rtt_s = if now >= sent_unix_ms {
                (now - sent_unix_ms) as f64 / 1000.0
            } else {
                0.0
            };
            net_dbg!(
                "pong rx peer={} nonce={} sent_unix_ms={} rtt_ms={:.3}",
                peer_id,
                nonce,
                sent_unix_ms,
                rtt_s * 1000.0
            );
            let mut stats = st.stats.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = stats.peers.get_mut(&peer_id) {
                // Seed with existing ewma if present? Keep simple: store via snapshot-less update by reconstructing not possible.
                // Instead update link.rtt fields directly as EWMA-ish approximation.
                let prev = p.link.rtt.ewma.unwrap_or(rtt_s);
                let ewma = 0.2 * rtt_s + 0.8 * prev;
                p.link.rtt.last = rtt_s;
                p.link.rtt.ewma = Some(ewma);
                p.link.rtt.count = p.link.rtt.count.saturating_add(1);
                p.link.rtt.min = Some(p.link.rtt.min.map(|m| m.min(rtt_s)).unwrap_or(rtt_s));
                p.link.rtt.max = Some(p.link.rtt.max.map(|m| m.max(rtt_s)).unwrap_or(rtt_s));
                if p.link.rtt.mean.is_none() {
                    p.link.rtt.mean = Some(rtt_s);
                }
            }
            Ok(())
        }
        ControlMsg::Heartbeat { node_id, unix_ms } => {
            net_dbg!(
                "heartbeat rx peer={} node={} unix_ms={}",
                peer_id,
                node_id,
                unix_ms
            );
            let mut stats = st.stats.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = stats.peers.get_mut(&peer_id) {
                p.last_heartbeat_unix_ms = Some(unix_ms);
                p.connected = true;
            }
            Ok(())
        }
        ControlMsg::Metrics { metrics, .. } => {
            let mut stats = st.stats.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = stats.peers.get_mut(&peer_id) {
                p.link.queue_depth = metrics.queue_depth;
                p.link.loss_ppm = metrics.loss_ppm;
                p.link.bandwidth_bps = Some(metrics.bandwidth_bps as f64);
                p.link.rtt.last = metrics.rtt_us as f64 / 1_000_000.0;
                if p.link.rtt.ewma.is_none() {
                    p.link.rtt.ewma = Some(p.link.rtt.last);
                }
                let total = metrics.rss_bytes.saturating_add(metrics.available_bytes);
                let (available_ratio, pressure_ratio) = if total > 0 {
                    let avail_ratio =
                        (metrics.available_bytes as f64 / total as f64).clamp(0.0, 1.0);
                    (Some(avail_ratio), Some((1.0 - avail_ratio).clamp(0.0, 1.0)))
                } else {
                    (p.memory.available_ratio, p.memory.pressure_ratio)
                };
                p.memory = crate::net::telemetry::MemoryPressureSample {
                    source: crate::net::telemetry::MemoryPressureSource::Fallback,
                    total_bytes: if total > 0 {
                        Some(total)
                    } else {
                        p.memory.total_bytes
                    },
                    available_bytes: if metrics.available_bytes > 0 {
                        Some(metrics.available_bytes)
                    } else {
                        p.memory.available_bytes
                    },
                    rss_bytes: if metrics.rss_bytes > 0 {
                        Some(metrics.rss_bytes)
                    } else {
                        p.memory.rss_bytes
                    },
                    available_ratio,
                    pressure_ratio,
                    minor_faults: if metrics.minor_faults > 0 {
                        Some(metrics.minor_faults)
                    } else {
                        p.memory.minor_faults
                    },
                    major_faults: if metrics.major_faults > 0 {
                        Some(metrics.major_faults)
                    } else {
                        p.memory.major_faults
                    },
                    io_stall_ratio: if metrics.io_stall_ratio > 0.0 {
                        Some(metrics.io_stall_ratio as f64)
                    } else {
                        p.memory.io_stall_ratio
                    },
                    mapped_bytes: p.memory.mapped_bytes,
                };
                if metrics.mmap_residency_ratio > 0.0 {
                    p.mmap_residency_ratio =
                        Some(metrics.mmap_residency_ratio.clamp(0.0, 1.0) as f64);
                }
                if metrics.io_stall_ratio > 0.0 {
                    p.io_stall_ratio = Some(metrics.io_stall_ratio.clamp(0.0, 1.0) as f64);
                }
                p.storage_backed = p.storage_backed
                    || p.caps.mmap_weights
                    || storage_tier_from_caps(&p.caps.storage_tier).is_storage_backed();
                // Stage timing (v6+ additive). Accept when a phase or any timing component is present.
                apply_stage_metrics(p, &metrics);
            }
            Ok(())
        }
        ControlMsg::Error { code, message } => {
            {
                let mut stats = st.stats.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(p) = stats.peers.get_mut(&peer_id) {
                    p.link.last_error = Some(format!("{code}: {message}"));
                }
            }
            net_dbg!(
                "head peer error peer={} request_id={} code={} message={}",
                peer_id,
                request_id,
                code,
                message
            );
            if request_id != 0 {
                if active.remove(&request_id).is_some() {
                    cancelled.remove(&request_id);
                    if finished.insert_allow_stale(request_id) {
                        net_dbg!(
                            "head request error request_id={} code={} message={}",
                            request_id,
                            code,
                            message
                        );
                        emit_head_event(
                            &st,
                            HeadEvent::Error {
                                request_id,
                                code,
                                message,
                            },
                        );
                    }
                }
            } else {
                let ids: Vec<u64> = active.keys().copied().collect();
                for rid in ids {
                    active.remove(&rid);
                    if finished.insert_allow_stale(rid) {
                        let msg = format!("peer {peer_id}: {message}");
                        net_dbg!(
                            "head request error request_id={} code={} message={}",
                            rid,
                            code,
                            msg
                        );
                        emit_head_event(
                            &st,
                            HeadEvent::Error {
                                request_id: rid,
                                code,
                                message: msg,
                            },
                        );
                    }
                }
            }
            Ok(())
        }
        ControlMsg::Cancel {
            request_id,
            reason,
            ack,
        } => {
            net_dbg!(
                "head cancel received peer={} request_id={} ack={} reason={:?}",
                peer_id,
                request_id,
                ack,
                reason
            );
            if request_id == 0 {
                return Ok(());
            }
            if ack || (!active.contains_key(&request_id) && finished.contains(&request_id)) {
                return Ok(());
            }
            let was_cancelled = !cancelled.insert_allow_stale(request_id);
            active.remove(&request_id);
            if !was_cancelled {
                let frame = Frame::control(
                    CONTROL_REQUEST_ID,
                    0,
                    ControlMsg::Cancel {
                        request_id,
                        reason: reason.clone().or_else(|| Some("cancelled".to_string())),
                        ack: false,
                    },
                )
                .context("encode propagated cancel")?;
                for (node_id, sender) in &st.peer_senders {
                    if node_id == &peer_id {
                        continue;
                    }
                    let _ = send_peer_frame(
                        &sender.tx,
                        &sender.outbound_depth,
                        &st.stats,
                        node_id,
                        frame.clone(),
                        &st.stop,
                    );
                }
                if finished.insert_allow_stale(request_id) {
                    emit_head_event(&st, HeadEvent::Cancelled { request_id, reason });
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn mark_peer_disconnected(st: &mut RouterState, peer_id: &str, reason: &str) {
    {
        let mut stats = st.stats.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = stats.peers.get_mut(peer_id) {
            p.connected = false;
            p.link.last_error = Some(reason.to_string());
        }
    }
    st.peer_senders.remove(peer_id);
    st.ordered_nodes.retain(|n| n != peer_id);
    let min_start = st
        .peer_senders
        .values()
        .map(|s| s.range.start)
        .chain(st.pending_adds.values().map(|r| r.start))
        .min()
        .unwrap_or(st.n_layer);
    st.head_local_end
        .store(min_start, std::sync::atomic::Ordering::Relaxed);
}

fn fail_requests_for_peer(
    st: &mut RouterState,
    active: &mut HashMap<u64, ActiveRequest>,
    finished: &mut RecentRequestIds,
    peer_id: &str,
    reason: &str,
) {
    let ids: Vec<u64> = active.keys().copied().collect();
    for request_id in ids {
        active.remove(&request_id);
        if finished.insert_allow_stale(request_id) {
            emit_head_event(
                &st,
                HeadEvent::Error {
                    request_id,
                    code: 502,
                    message: format!("{reason} (peer {peer_id})"),
                },
            );
        }
    }
}

fn find_node_for_layer_start(
    peers: &HashMap<String, PeerSender>,
    layer_start: u32,
) -> Option<String> {
    peers
        .iter()
        .find(|(_, s)| s.range.start == layer_start)
        .map(|(id, _)| id.clone())
}

fn send_peer_frame(
    tx: &SyncSender<PeerOutbound>,
    depth: &AtomicU64,
    stats: &Arc<Mutex<HeadStatsInner>>,
    peer_id: &str,
    frame: Frame,
    stop: &AtomicBool,
) -> anyhow::Result<()> {
    if stop.load(Ordering::Relaxed) {
        bail!("head stopping");
    }
    {
        let st = stats.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = st.peers.get(peer_id) {
            if !p.connected {
                bail!("peer {peer_id} disconnected");
            }
        }
    }
    let deadline = Instant::now() + std::time::Duration::from_secs(10);
    let mut msg = PeerOutbound::Frame(frame);
    loop {
        if stop.load(Ordering::Relaxed) {
            bail!("peer {peer_id} outbound stopped");
        }
        match tx.try_send(msg) {
            Ok(()) => {
                let d = depth.fetch_add(1, Ordering::Relaxed) + 1;
                let mut st = stats.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(p) = st.peers.get_mut(peer_id) {
                    p.outbound_queue_depth = d as usize;
                    p.link.queue_depth = d as u32;
                }
                return Ok(());
            }
            Err(TrySendError::Full(m)) => {
                if Instant::now() >= deadline {
                    bail!("peer {peer_id} outbound queue full (backpressure)");
                }
                msg = m;
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(TrySendError::Disconnected(_)) => {
                bail!("peer {peer_id} outbound queue disconnected")
            }
        }
    }
}

fn flush_head_events(st: &RouterState) {
    let mut stash = st.event_stash.lock().unwrap_or_else(|e| e.into_inner());
    while let Some(ev) = stash.pop_front() {
        match st.event_tx.try_send(ev) {
            Ok(()) => {}
            Err(TrySendError::Full(ev)) => {
                stash.push_front(ev);
                break;
            }
            Err(TrySendError::Disconnected(_)) => {
                stash.clear();
                break;
            }
        }
    }
}

fn emit_head_event(st: &RouterState, event: HeadEvent) {
    let mut stash = st.event_stash.lock().unwrap_or_else(|e| e.into_inner());
    if st.event_stash_overflow.load(Ordering::Relaxed) {
        st.stop.store(true, Ordering::Relaxed);
        if stash.is_empty() {
            stash.push_back(HeadEvent::Error {
                request_id: 0,
                code: 503,
                message: "head event stash overflow; runtime stopped".to_string(),
            });
        }
        return;
    }
    if stash.is_empty() {
        match st.event_tx.try_send(event) {
            Ok(()) => return,
            Err(TrySendError::Full(ev)) => {
                stash.push_back(ev);
            }
            Err(TrySendError::Disconnected(_)) => return,
        }
    } else {
        stash.push_back(event);
    }
    if stash.len() > MAX_EVENT_STASH {
        st.event_stash_overflow.store(true, Ordering::Relaxed);
        st.stop.store(true, Ordering::Relaxed);
        stash.clear();
        stash.push_back(HeadEvent::Error {
            request_id: 0,
            code: 503,
            message: "head event stash overflow; runtime stopped".to_string(),
        });
        return;
    }
    while let Some(ev) = stash.pop_front() {
        match st.event_tx.try_send(ev) {
            Ok(()) => {}
            Err(TrySendError::Full(ev)) => {
                stash.push_front(ev);
                break;
            }
            Err(TrySendError::Disconnected(_)) => {
                stash.clear();
                break;
            }
        }
    }
}

fn maybe_send_pings(st: &mut RouterState, nonce: &mut u64, last_ping: &mut Instant) {
    if st.ping_interval_ms == 0 {
        return;
    }
    let interval = Duration::from_millis(st.ping_interval_ms.max(50));
    if last_ping.elapsed() < interval {
        return;
    }
    *last_ping = Instant::now();
    let sent_unix_ms = now_unix_ms();
    for (peer_id, sender) in &st.peer_senders {
        let n = *nonce;
        let frame = match Frame::control(
            CONTROL_REQUEST_ID,
            n,
            ControlMsg::Ping {
                nonce: n,
                sent_unix_ms,
                payload_bytes: 0,
            },
        ) {
            Ok(f) => f,
            Err(_) => continue,
        };
        *nonce = nonce.saturating_add(1);
        net_dbg!(
            "ping tx peer={} nonce={} sent_unix_ms={}",
            peer_id,
            n,
            sent_unix_ms
        );
        let _ = send_peer_frame(
            &sender.tx,
            &sender.outbound_depth,
            &st.stats,
            peer_id,
            frame,
            &st.stop,
        );
    }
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

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::config::{
        ClusterConfig, MemoryBudget, ModelSpec, NodeCapabilities, NodeClass, NodeConfig, NodeRole,
        TransportConfig,
    };
    use crate::net::executor::{BoundaryBatch, BoundaryFlags, ExecutorStats, StageExecutor};
    use crate::net::protocol::LayerRange;
    use crate::net::transport::{
        HandshakeExpect, HelloParams, accept, bind_listener, server_handshake,
    };
    use crate::net::worker::{
        ExecutorReloadFactory, WorkerRuntimeConfig, spawn_worker, spawn_worker_with_factory,
    };
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    use std::thread;
    use std::time::Duration;

    #[derive(Debug)]
    struct MockExecutor {
        range: LayerRange,
        active: Option<u64>,
        fail_decode: bool,
        decode_delay_ms: u64,
        seen: Arc<AtomicUsize>,
        stats: ExecutorStats,
    }

    impl MockExecutor {
        fn new(range: LayerRange) -> Self {
            Self {
                range,
                active: None,
                fail_decode: false,
                decode_delay_ms: 0,
                seen: Arc::new(AtomicUsize::new(0)),
                stats: ExecutorStats::default(),
            }
        }
    }

    impl StageExecutor for MockExecutor {
        fn range(&self) -> LayerRange {
            self.range.clone()
        }
        fn begin_request(&mut self, request_id: u64) -> anyhow::Result<()> {
            self.active = Some(request_id);
            self.stats.requests_started += 1;
            Ok(())
        }
        fn import_boundary(&mut self, batch: &BoundaryBatch) -> anyhow::Result<()> {
            ensure!(self.active == Some(batch.request_id), "no active request");
            self.seen.fetch_add(1, AtomicOrdering::Relaxed);
            Ok(())
        }
        fn prefill_step(&mut self, _nt: u32) -> anyhow::Result<()> {
            self.stats.steps_run += 1;
            Ok(())
        }
        fn decode_step(&mut self) -> anyhow::Result<()> {
            if self.decode_delay_ms > 0 {
                thread::sleep(Duration::from_millis(self.decode_delay_ms));
            }
            if self.fail_decode {
                bail!("mock decode failure");
            }
            self.stats.steps_run += 1;
            Ok(())
        }
        fn export_boundary(&mut self, request_id: u64, seq: u64) -> anyhow::Result<BoundaryBatch> {
            ensure!(self.active == Some(request_id), "request mismatch");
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
            Ok(out)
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

    struct SpawnedWorker {
        addr: String,
        join: thread::JoinHandle<anyhow::Result<crate::net::worker::WorkerHandle>>,
    }

    fn spawn_test_worker(
        node_id: &str,
        model_id: &str,
        range: LayerRange,
        exec: MockExecutor,
    ) -> SpawnedWorker {
        spawn_test_worker_with_handshake(node_id, model_id, range, exec, false)
    }

    fn spawn_test_worker_with_handshake(
        node_id: &str,
        model_id: &str,
        range: LayerRange,
        exec: MockExecutor,
        advertised_has_ple_table: bool,
    ) -> SpawnedWorker {
        let listener = bind_listener("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr").to_string();
        let nid = node_id.to_string();
        let mid = model_id.to_string();
        let jh = thread::spawn(
            move || -> anyhow::Result<crate::net::worker::WorkerHandle> {
                let (stream, _) = accept(&listener, &TransportConfig::default())?;
                let mut conn = FramedConnection::from_stream(stream, 64 * 1024 * 1024);
                let hello = HelloParams {
                    node_id: nid.clone(),
                    models: vec![mid.clone()],
                    max_frame_len: 64 * 1024 * 1024,
                    has_ple_table: advertised_has_ple_table,
                    model_fingerprints: Vec::new(),
                    caps: crate::net::protocol::NodeWireCaps {
                        has_ple_table: advertised_has_ple_table,
                        ..crate::net::protocol::NodeWireCaps::default()
                    },
                };
                let _peer = server_handshake(&mut conn, &hello, &HandshakeExpect::default())?;
                let mut cfg = WorkerRuntimeConfig::new(nid);
                cfg.allowed_models = vec![mid];
                cfg.expected_range = Some(range.clone());
                spawn_worker(conn, exec, cfg)
            },
        );
        SpawnedWorker { addr, join: jh }
    }

    fn make_cluster(
        model_id: &str,
        n_layer: u32,
        workers: &[(&str, &str, LayerRange)],
    ) -> ClusterConfig {
        let mut nodes = vec![NodeConfig {
            node_id: "head".into(),
            address: "127.0.0.1:0".into(),
            role: NodeRole::Head,
            class: NodeClass::CpuServer,
            capabilities: NodeCapabilities {
                cpu_executor: true,
                ..NodeCapabilities::default()
            },
            memory: MemoryBudget::default(),
            local_models: vec![],
            extra: serde_json::Map::new(),
        }];
        for (id, addr, _r) in workers {
            nodes.push(NodeConfig {
                node_id: (*id).to_string(),
                address: (*addr).to_string(),
                role: NodeRole::Worker,
                class: NodeClass::CpuOnly,
                capabilities: NodeCapabilities {
                    cpu_executor: true,
                    ..NodeCapabilities::default()
                },
                memory: MemoryBudget::default(),
                local_models: vec![],
                extra: serde_json::Map::new(),
            });
        }
        ClusterConfig {
            cluster_id: "test".into(),
            nodes,
            models: vec![ModelSpec {
                model_id: model_id.to_string(),
                arch: "test".into(),
                n_layer,
                n_embd: 4,
                ..ModelSpec::default()
            }],
            transport: TransportConfig::default(),
            scheduler: crate::net::config::SchedulerConfig::default(),
            ..ClusterConfig::default()
        }
    }

    fn recv_terminal(head: &HeadRuntime, request_id: u64) -> BoundaryBatch {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if let Some(ev) = head
                .recv_event_timeout(Duration::from_millis(50))
                .expect("recv")
            {
                match ev {
                    HeadEvent::Terminal {
                        request_id: rid,
                        batch,
                        ..
                    } if rid == request_id => return batch,
                    HeadEvent::Error {
                        request_id: rid,
                        code,
                        message,
                    } if rid == request_id => {
                        panic!("unexpected error for {rid}: {code} {message}");
                    }
                    HeadEvent::Cancelled {
                        request_id: rid, ..
                    } if rid == request_id => {
                        panic!("unexpected cancel for {rid}");
                    }
                    _ => {}
                }
            }
        }
        panic!("timed out waiting for terminal {request_id}");
    }

    #[test]
    fn head_routes_through_contiguous_pipeline_happy_path() {
        let w0 = spawn_test_worker(
            "w0",
            "m",
            LayerRange { start: 0, end: 2 },
            MockExecutor::new(LayerRange { start: 0, end: 2 }),
        );
        let w1 = spawn_test_worker(
            "w1",
            "m",
            LayerRange { start: 2, end: 4 },
            MockExecutor::new(LayerRange { start: 2, end: 4 }),
        );
        let cluster = make_cluster(
            "m",
            4,
            &[
                ("w0", &w0.addr, LayerRange { start: 0, end: 2 }),
                ("w1", &w1.addr, LayerRange { start: 2, end: 4 }),
            ],
        );
        let cfg = HeadRuntimeConfig::from_cluster(&cluster, "head");
        let head = HeadRuntime::connect(&cluster, cfg).expect("connect head");
        let wh0 = w0.join.join().expect("join w0").expect("worker0");
        let wh1 = w1.join.join().expect("join w1").expect("worker1");

        let batch = BoundaryBatch::hidden(
            42,
            0,
            1,
            0,
            4,
            LayerRange { start: 0, end: 0 },
            vec![0.1, 0.2, 0.3, 0.4],
        );
        head.submit(batch).expect("submit");
        let out = recv_terminal(&head, 42);
        assert_eq!(out.request_id, 42);
        assert_eq!(out.seq, 0);
        assert_eq!(out.layer_start, 2);
        assert_eq!(out.layer_end, 4);
        assert_eq!(out.x, vec![1.0, 2.0, 3.0, 4.0]);

        let stats = head.stats();
        assert_eq!(stats.peers.len(), 2);
        assert!(stats.peers.iter().all(|p| p.connected));

        head.shutdown();
        let _ = head.join();
        wh0.shutdown();
        wh1.shutdown();
        let _ = wh0.join();
        let _ = wh1.join();
    }

    #[test]
    fn head_cancel_propagates() {
        let mut exec0 = MockExecutor::new(LayerRange { start: 0, end: 2 });
        exec0.decode_delay_ms = 100;
        let w0 = spawn_test_worker("w0", "m", LayerRange { start: 0, end: 2 }, exec0);
        let w1 = spawn_test_worker(
            "w1",
            "m",
            LayerRange { start: 2, end: 4 },
            MockExecutor::new(LayerRange { start: 2, end: 4 }),
        );
        let cluster = make_cluster(
            "m",
            4,
            &[
                ("w0", &w0.addr, LayerRange { start: 0, end: 2 }),
                ("w1", &w1.addr, LayerRange { start: 2, end: 4 }),
            ],
        );
        let head =
            HeadRuntime::connect(&cluster, HeadRuntimeConfig::from_cluster(&cluster, "head"))
                .expect("connect");
        let wh0 = w0.join.join().expect("join w0").expect("worker0");
        let wh1 = w1.join.join().expect("join w1").expect("worker1");

        let batch =
            BoundaryBatch::hidden(7, 0, 1, 0, 4, LayerRange { start: 0, end: 0 }, vec![0.0; 4]);
        head.submit(batch).expect("submit");
        head.cancel(7, Some("stop".into())).expect("cancel");

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut cancel_count = 0usize;
        let mut saw_terminal = false;
        while Instant::now() < deadline {
            if let Some(ev) = head
                .recv_event_timeout(Duration::from_millis(50))
                .expect("recv")
            {
                match ev {
                    HeadEvent::Cancelled { request_id, .. } if request_id == 7 => {
                        cancel_count += 1;
                        let drain_end = Instant::now() + Duration::from_millis(300);
                        while Instant::now() < drain_end {
                            if let Some(ev2) = head
                                .recv_event_timeout(Duration::from_millis(20))
                                .expect("recv")
                            {
                                match ev2 {
                                    HeadEvent::Cancelled {
                                        request_id: rid, ..
                                    } if rid == 7 => cancel_count += 1,
                                    HeadEvent::Terminal {
                                        request_id: rid, ..
                                    } if rid == 7 => saw_terminal = true,
                                    _ => {}
                                }
                            }
                        }
                        break;
                    }
                    HeadEvent::Terminal { request_id, .. } if request_id == 7 => {
                        saw_terminal = true;
                        break;
                    }
                    HeadEvent::Error { request_id, .. } if request_id == 7 => break,
                    _ => {}
                }
            }
        }
        assert_eq!(cancel_count, 1, "expected exactly one cancellation event");
        assert!(
            !saw_terminal,
            "cancelled request should not also terminal-complete"
        );

        head.shutdown();
        let _ = head.join();
        wh0.shutdown();
        wh1.shutdown();
        let _ = wh0.join();
        let _ = wh1.join();
    }

    #[test]
    fn worker_originated_cancel_propagates_to_other_peers() {
        use crate::net::transport::FramedConnection;

        let w0 = spawn_test_worker(
            "w0",
            "m",
            LayerRange { start: 0, end: 2 },
            MockExecutor::new(LayerRange { start: 0, end: 2 }),
        );
        let listener = bind_listener("127.0.0.1:0").expect("bind w1");
        let w1_addr = listener.local_addr().expect("addr").to_string();
        let w1_jh = thread::spawn(move || -> anyhow::Result<Vec<u64>> {
            let (stream, _) = accept(&listener, &TransportConfig::default())?;
            stream.set_read_timeout(Some(Duration::from_millis(100)))?;
            let mut conn = FramedConnection::from_stream(stream, 64 * 1024 * 1024);
            let hello = HelloParams {
                node_id: "w1".to_string(),
                models: vec!["m".to_string()],
                max_frame_len: 64 * 1024 * 1024,
                has_ple_table: false,
                model_fingerprints: Vec::new(),
                caps: crate::net::protocol::NodeWireCaps::default(),
            };
            let _peer = server_handshake(&mut conn, &hello, &HandshakeExpect::default())?;
            let mut cancelled = Vec::new();
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                match conn.read_frame() {
                    Ok(Some(Frame::Control {
                        msg:
                            ControlMsg::Cancel {
                                request_id, ack, ..
                            },
                        ..
                    })) => {
                        if !ack {
                            cancelled.push(request_id);
                            let _ = conn.write_frame(&Frame::control(
                                request_id,
                                0,
                                ControlMsg::Cancel {
                                    request_id,
                                    reason: Some("ack".into()),
                                    ack: true,
                                },
                            )?);
                            if cancelled.contains(&1) {
                                break;
                            }
                        }
                    }
                    Ok(Some(_)) => {}
                    Ok(None) => break,
                    Err(_) => {}
                }
            }
            Ok(cancelled)
        });

        let cluster = make_cluster(
            "m",
            4,
            &[
                ("w0", &w0.addr, LayerRange { start: 0, end: 2 }),
                ("w1", &w1_addr, LayerRange { start: 2, end: 4 }),
            ],
        );
        let head =
            HeadRuntime::connect(&cluster, HeadRuntimeConfig::from_cluster(&cluster, "head"))
                .expect("connect head");
        let wh0 = w0.join.join().expect("join w0").expect("worker0");

        let batch1 =
            BoundaryBatch::hidden(1, 0, 1, 0, 4, LayerRange { start: 0, end: 0 }, vec![0.0; 4]);
        head.submit(batch1).expect("submit 1");

        let saw_req1_cancel = {
            let deadline = Instant::now() + Duration::from_secs(2);
            let mut seen = false;
            while Instant::now() < deadline {
                if let Some(ev) = head
                    .recv_event_timeout(Duration::from_millis(50))
                    .expect("recv")
                {
                    match ev {
                        HeadEvent::Cancelled { request_id: 1, .. } => {
                            seen = true;
                            break;
                        }
                        HeadEvent::Terminal { request_id: 1, .. } => break,
                        HeadEvent::Error { request_id: 1, .. } => break,
                        _ => {}
                    }
                }
            }
            seen
        };

        let batch2 =
            BoundaryBatch::hidden(2, 0, 1, 0, 4, LayerRange { start: 0, end: 0 }, vec![0.0; 4]);
        let _ = head.submit(batch2);

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut req1_cancel_events = 0usize;
        if saw_req1_cancel {
            req1_cancel_events += 1;
        }
        while Instant::now() < deadline && req1_cancel_events == 0 {
            if let Some(ev) = head
                .recv_event_timeout(Duration::from_millis(50))
                .expect("recv")
            {
                if let HeadEvent::Cancelled { request_id: 1, .. } = ev {
                    req1_cancel_events += 1;
                }
            }
        }

        let drain_end = Instant::now() + Duration::from_millis(300);
        while Instant::now() < drain_end {
            if let Some(ev) = head
                .recv_event_timeout(Duration::from_millis(20))
                .expect("recv")
            {
                if let HeadEvent::Cancelled { request_id: 1, .. } = ev {
                    req1_cancel_events += 1;
                }
            }
        }

        head.shutdown();
        let _ = head.join();
        wh0.shutdown();
        let _ = wh0.join();
        let w1_cancelled = w1_jh.join().expect("join w1").expect("w1 result");

        assert!(
            req1_cancel_events >= 1 || w1_cancelled.contains(&1),
            "expected worker-originated cancel to be observed or propagated; events={req1_cancel_events} w1_cancelled={w1_cancelled:?}"
        );
    }

    #[test]
    fn late_cancel_after_terminal_does_not_emit_cancelled() {
        let w0 = spawn_test_worker(
            "w0",
            "m",
            LayerRange { start: 0, end: 2 },
            MockExecutor::new(LayerRange { start: 0, end: 2 }),
        );
        let w1 = spawn_test_worker(
            "w1",
            "m",
            LayerRange { start: 2, end: 4 },
            MockExecutor::new(LayerRange { start: 2, end: 4 }),
        );
        let cluster = make_cluster(
            "m",
            4,
            &[
                ("w0", &w0.addr, LayerRange { start: 0, end: 2 }),
                ("w1", &w1.addr, LayerRange { start: 2, end: 4 }),
            ],
        );
        let head =
            HeadRuntime::connect(&cluster, HeadRuntimeConfig::from_cluster(&cluster, "head"))
                .expect("connect head");
        let wh0 = w0.join.join().expect("join w0").expect("worker0");
        let wh1 = w1.join.join().expect("join w1").expect("worker1");

        let batch = BoundaryBatch::hidden(
            55,
            0,
            1,
            0,
            4,
            LayerRange { start: 0, end: 0 },
            vec![0.0; 4],
        );
        head.submit(batch).expect("submit");
        let _ = recv_terminal(&head, 55);

        head.cancel(55, Some("late".into())).expect("cancel");
        let deadline = Instant::now() + Duration::from_millis(400);
        while Instant::now() < deadline {
            if let Some(ev) = head
                .recv_event_timeout(Duration::from_millis(50))
                .expect("recv")
            {
                match ev {
                    HeadEvent::Cancelled { request_id: 55, .. } => {
                        panic!("late cancel emitted spurious Cancelled")
                    }
                    HeadEvent::Error { request_id: 55, .. } => {
                        panic!("late cancel emitted spurious Error")
                    }
                    _ => {}
                }
            }
        }

        head.shutdown();
        let _ = head.join();
        wh0.shutdown();
        wh1.shutdown();
        let _ = wh0.join();
        let _ = wh1.join();
    }

    #[test]
    fn head_error_propagates() {
        let mut exec1 = MockExecutor::new(LayerRange { start: 2, end: 4 });
        exec1.fail_decode = true;
        let w0 = spawn_test_worker(
            "w0",
            "m",
            LayerRange { start: 0, end: 2 },
            MockExecutor::new(LayerRange { start: 0, end: 2 }),
        );
        let w1 = spawn_test_worker("w1", "m", LayerRange { start: 2, end: 4 }, exec1);
        let cluster = make_cluster(
            "m",
            4,
            &[
                ("w0", &w0.addr, LayerRange { start: 0, end: 2 }),
                ("w1", &w1.addr, LayerRange { start: 2, end: 4 }),
            ],
        );
        let head =
            HeadRuntime::connect(&cluster, HeadRuntimeConfig::from_cluster(&cluster, "head"))
                .expect("connect");
        let wh0 = w0.join.join().expect("join w0").expect("worker0");
        let wh1 = w1.join.join().expect("join w1").expect("worker1");

        let batch =
            BoundaryBatch::hidden(9, 0, 1, 0, 4, LayerRange { start: 0, end: 0 }, vec![0.0; 4]);
        head.submit(batch).expect("submit");

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut saw_error = false;
        while Instant::now() < deadline {
            if let Some(ev) = head
                .recv_event_timeout(Duration::from_millis(50))
                .expect("recv")
            {
                match ev {
                    HeadEvent::Error {
                        request_id,
                        message,
                        ..
                    } if request_id == 9 => {
                        assert!(
                            message.contains("mock decode failure") || message.contains("peer"),
                            "{message}"
                        );
                        saw_error = true;
                        break;
                    }
                    HeadEvent::Terminal { request_id, .. } if request_id == 9 => {
                        panic!("unexpected terminal")
                    }
                    _ => {}
                }
            }
        }
        assert!(saw_error, "expected propagated error");

        head.shutdown();
        let _ = head.join();
        wh0.shutdown();
        wh1.shutdown();
        let _ = wh0.join();
        let _ = wh1.join();
    }

    fn spawn_test_worker_reloadable(
        node_id: &str,
        model_id: &str,
        initial_range: LayerRange,
    ) -> SpawnedWorker {
        let listener = bind_listener("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr").to_string();
        let nid = node_id.to_string();
        let mid = model_id.to_string();
        let jh = thread::spawn(
            move || -> anyhow::Result<crate::net::worker::WorkerHandle> {
                let (stream, _) = accept(&listener, &TransportConfig::default())?;
                let mut conn = FramedConnection::from_stream(stream, 64 * 1024 * 1024);
                let hello = HelloParams {
                    node_id: nid.clone(),
                    models: vec![mid.clone()],
                    max_frame_len: 64 * 1024 * 1024,
                    has_ple_table: false,
                    model_fingerprints: Vec::new(),
                    caps: crate::net::protocol::NodeWireCaps::default(),
                };
                let _peer = server_handshake(&mut conn, &hello, &HandshakeExpect::default())?;
                let mut cfg = WorkerRuntimeConfig::new(nid);
                cfg.allowed_models = vec![mid];
                let initial = MockExecutor::new(initial_range);
                let factory: ExecutorReloadFactory<MockExecutor> =
                    Box::new(move |range| Ok(MockExecutor::new(range)));
                spawn_worker_with_factory(conn, initial, Some(factory), cfg)
            },
        );
        SpawnedWorker { addr, join: jh }
    }

    #[test]
    fn head_runtime_ple_authorization_ignores_inflated_peer_stats() {
        let w0 = spawn_test_worker(
            "w0",
            "m",
            LayerRange { start: 0, end: 2 },
            MockExecutor::new(LayerRange { start: 0, end: 2 }),
        );
        let w1 = spawn_test_worker_with_handshake(
            "w1",
            "m",
            LayerRange { start: 2, end: 4 },
            MockExecutor::new(LayerRange { start: 2, end: 4 }),
            true,
        );
        let mut cluster = make_cluster(
            "m",
            4,
            &[
                ("w0", &w0.addr, LayerRange { start: 0, end: 2 }),
                ("w1", &w1.addr, LayerRange { start: 2, end: 4 }),
            ],
        );
        cluster.nodes.iter_mut().for_each(|n| {
            n.capabilities.has_ple_table = false;
        });
        let head =
            HeadRuntime::connect(&cluster, HeadRuntimeConfig::from_cluster(&cluster, "head"))
                .expect("connect head");
        let wh0 = w0.join.join().expect("join w0").expect("worker0");
        let wh1 = w1.join.join().expect("join w1").expect("worker1");

        assert!(!head.trusted_ple_nodes().contains("w1"));
        let stats = head.stats();
        let p1 = stats
            .peers
            .iter()
            .find(|p| p.node_id == "w1")
            .expect("w1 peer");
        assert!(!p1.has_ple_table, "inflated peer stats must not be trusted");
        let samples = stats.scheduler_samples();
        let s1 = samples
            .iter()
            .find(|s| s.node_id == "w1")
            .expect("w1 sample");
        assert!(
            !s1.has_ple_table,
            "scheduler sample must not trust inflated peer PLE"
        );

        head.shutdown();
        let _ = head.join();
        wh0.shutdown();
        wh1.shutdown();
        let _ = wh0.join();
        let _ = wh1.join();
    }

    #[test]
    fn head_apply_assignments_repartitions_at_request_boundary() {
        let w0 = spawn_test_worker_reloadable("w0", "m", LayerRange { start: 0, end: 2 });
        let w1 = spawn_test_worker_reloadable("w1", "m", LayerRange { start: 2, end: 4 });
        let cluster = make_cluster(
            "m",
            4,
            &[
                ("w0", &w0.addr, LayerRange { start: 0, end: 2 }),
                ("w1", &w1.addr, LayerRange { start: 2, end: 4 }),
            ],
        );
        let head =
            HeadRuntime::connect(&cluster, HeadRuntimeConfig::from_cluster(&cluster, "head"))
                .expect("connect head");
        let wh0 = w0.join.join().expect("join w0").expect("worker0");
        let wh1 = w1.join.join().expect("join w1").expect("worker1");

        head.apply_assignments(
            vec![
                crate::net::partition::Assignment {
                    node_id: "w0".to_string(),
                    rank: 0,
                    layers: 0..1,
                },
                crate::net::partition::Assignment {
                    node_id: "w1".to_string(),
                    rank: 1,
                    layers: 1..4,
                },
            ],
            2,
        )
        .expect("apply assignments");

        let batch = BoundaryBatch::hidden(
            77,
            0,
            1,
            0,
            4,
            LayerRange { start: 0, end: 0 },
            vec![0.1, 0.2, 0.3, 0.4],
        );
        head.submit(batch).expect("submit");
        let out = recv_terminal(&head, 77);
        assert_eq!(out.request_id, 77);
        assert_eq!(out.layer_start, 1);
        assert_eq!(out.layer_end, 4);

        let stats = head.stats();
        let p0 = stats.peers.iter().find(|p| p.node_id == "w0").expect("w0");
        let p1 = stats.peers.iter().find(|p| p.node_id == "w1").expect("w1");
        assert_eq!(p0.range, Some(LayerRange { start: 0, end: 1 }));
        assert_eq!(p1.range, Some(LayerRange { start: 1, end: 4 }));

        head.shutdown();
        let _ = head.join();
        wh0.shutdown();
        wh1.shutdown();
        let _ = wh0.join();
        let _ = wh1.join();
    }

    #[test]
    fn connect_with_assignments_rejects_missing_layer_zero() {
        let cluster = make_cluster(
            "m",
            4,
            &[
                ("w0", "127.0.0.1:1", LayerRange { start: 1, end: 2 }),
                ("w1", "127.0.0.1:2", LayerRange { start: 2, end: 4 }),
            ],
        );
        let cfg = HeadRuntimeConfig::from_cluster(&cluster, "head");
        let err = HeadRuntime::connect_with_assignments(
            &cluster,
            cfg,
            "m",
            4,
            vec![
                crate::net::partition::Assignment {
                    node_id: "w0".to_string(),
                    rank: 0,
                    layers: 1..2,
                },
                crate::net::partition::Assignment {
                    node_id: "w1".to_string(),
                    rank: 1,
                    layers: 2..4,
                },
            ],
        )
        .err()
        .expect("should reject assignments not starting at layer 0");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("layer 0") || msg.contains("start") || msg.contains("gap/overlap"),
            "{msg}"
        );
    }

    #[test]
    fn connect_rejects_peer_identity_mismatch() {
        let listener = bind_listener("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr").to_string();
        let jh = thread::spawn(move || {
            let (stream, _) = accept(&listener, &TransportConfig::default()).expect("accept");
            let mut conn =
                crate::net::transport::FramedConnection::from_stream(stream, 64 * 1024 * 1024);
            let hello = HelloParams {
                node_id: "evil".to_string(),
                models: vec!["m".to_string()],
                max_frame_len: 64 * 1024 * 1024,
                has_ple_table: false,
                model_fingerprints: Vec::new(),
                caps: crate::net::protocol::NodeWireCaps::default(),
            };
            let _ = server_handshake(&mut conn, &hello, &HandshakeExpect::default());
            thread::sleep(Duration::from_millis(200));
        });

        let cluster = make_cluster("m", 2, &[("w0", &addr, LayerRange { start: 0, end: 2 })]);
        let cfg = HeadRuntimeConfig::from_cluster(&cluster, "head");
        let err = HeadRuntime::connect(&cluster, cfg)
            .err()
            .expect("should reject mismatched peer identity");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("node_id mismatch") || msg.contains("expected w0"),
            "{msg}"
        );
        let _ = jh.join();
    }

    #[test]
    fn head_router_survives_peer_send_failure() {
        let w0 = spawn_test_worker(
            "w0",
            "m",
            LayerRange { start: 0, end: 2 },
            MockExecutor::new(LayerRange { start: 0, end: 2 }),
        );
        let w1 = spawn_test_worker(
            "w1",
            "m",
            LayerRange { start: 2, end: 4 },
            MockExecutor::new(LayerRange { start: 2, end: 4 }),
        );
        let cluster = make_cluster(
            "m",
            4,
            &[
                ("w0", &w0.addr, LayerRange { start: 0, end: 2 }),
                ("w1", &w1.addr, LayerRange { start: 2, end: 4 }),
            ],
        );
        let head =
            HeadRuntime::connect(&cluster, HeadRuntimeConfig::from_cluster(&cluster, "head"))
                .expect("connect head");
        let wh0 = w0.join.join().expect("join w0").expect("worker0");
        let wh1 = w1.join.join().expect("join w1").expect("worker1");

        let batch = BoundaryBatch::hidden(
            1,
            0,
            1,
            0,
            4,
            LayerRange { start: 0, end: 0 },
            vec![0.1, 0.2, 0.3, 0.4],
        );
        head.submit(batch).expect("submit");
        let _ = recv_terminal(&head, 1);

        wh1.shutdown();
        let _ = wh1.join();

        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            let stats = head.stats();
            if stats
                .peers
                .iter()
                .any(|p| p.node_id == "w1" && !p.connected)
            {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }

        let batch2 = BoundaryBatch::hidden(
            2,
            0,
            1,
            0,
            4,
            LayerRange { start: 0, end: 0 },
            vec![0.1, 0.2, 0.3, 0.4],
        );
        head.submit(batch2).expect("submit after peer failure");

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut saw_error = false;
        while Instant::now() < deadline {
            if let Some(ev) = head
                .recv_event_timeout(Duration::from_millis(50))
                .expect("recv")
            {
                match ev {
                    HeadEvent::Error { request_id: 2, .. } => {
                        saw_error = true;
                        break;
                    }
                    HeadEvent::Terminal { request_id: 2, .. } => break,
                    HeadEvent::Cancelled { request_id: 2, .. } => break,
                    _ => {}
                }
            }
        }
        assert!(saw_error, "expected error for request after peer failure");
        assert!(
            !head.stats().peers.is_empty(),
            "router should still be alive"
        );

        head.shutdown();
        let _ = head.join();
        wh0.shutdown();
        let _ = wh0.join();
    }

    #[test]
    fn head_submit_validation_errors_do_not_kill_router() {
        let mut exec0 = MockExecutor::new(LayerRange { start: 0, end: 2 });
        exec0.decode_delay_ms = 100;
        let w0 = spawn_test_worker("w0", "m", LayerRange { start: 0, end: 2 }, exec0);
        let w1 = spawn_test_worker(
            "w1",
            "m",
            LayerRange { start: 2, end: 4 },
            MockExecutor::new(LayerRange { start: 2, end: 4 }),
        );
        let cluster = make_cluster(
            "m",
            4,
            &[
                ("w0", &w0.addr, LayerRange { start: 0, end: 2 }),
                ("w1", &w1.addr, LayerRange { start: 2, end: 4 }),
            ],
        );
        let mut cfg = HeadRuntimeConfig::from_cluster(&cluster, "head");
        cfg.max_active_requests = 1;
        let head = HeadRuntime::connect(&cluster, cfg).expect("connect");
        let wh0 = w0.join.join().expect("join w0").expect("worker0");
        let wh1 = w1.join.join().expect("join w1").expect("worker1");

        let submit_with_retry = |h: &HeadRuntime, b: BoundaryBatch| {
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                match h.submit(b.clone()) {
                    Ok(()) => return,
                    Err(e) => {
                        if Instant::now() >= deadline {
                            panic!("submit failed: {e:#}");
                        }
                        thread::sleep(Duration::from_millis(10));
                    }
                }
            }
        };

        let batch1 = BoundaryBatch::hidden(
            10,
            0,
            1,
            0,
            4,
            LayerRange { start: 0, end: 0 },
            vec![0.0; 4],
        );
        submit_with_retry(&head, batch1);

        let batch_backpressure = BoundaryBatch::hidden(
            11,
            0,
            1,
            0,
            4,
            LayerRange { start: 0, end: 0 },
            vec![0.0; 4],
        );
        submit_with_retry(&head, batch_backpressure);

        let batch_seq_mismatch = BoundaryBatch::hidden(
            10,
            7,
            1,
            0,
            4,
            LayerRange { start: 0, end: 0 },
            vec![0.0; 4],
        );
        submit_with_retry(&head, batch_seq_mismatch);

        let mut saw_seq_mismatch = false;
        let mut saw_backpressure = false;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && !(saw_seq_mismatch && saw_backpressure) {
            if let Some(ev) = head
                .recv_event_timeout(Duration::from_millis(50))
                .expect("recv")
            {
                match ev {
                    HeadEvent::Error {
                        request_id: 10,
                        code,
                        ..
                    } if code == 400 => saw_seq_mismatch = true,
                    HeadEvent::Error {
                        request_id: 11,
                        code,
                        ..
                    } if code == 429 => saw_backpressure = true,
                    HeadEvent::Terminal { request_id: 10, .. } => {}
                    HeadEvent::Cancelled { request_id: 10, .. } => {}
                    _ => {}
                }
            }
        }
        assert!(saw_seq_mismatch, "expected seq mismatch error");
        assert!(saw_backpressure, "expected backpressure error");

        let batch2 = BoundaryBatch::hidden(
            12,
            0,
            1,
            0,
            4,
            LayerRange { start: 0, end: 0 },
            vec![0.1, 0.2, 0.3, 0.4],
        );
        submit_with_retry(&head, batch2);
        let out = recv_terminal(&head, 12);
        assert_eq!(out.request_id, 12);
        assert_eq!(out.layer_end, 4);

        head.shutdown();
        let _ = head.join();
        wh0.shutdown();
        wh1.shutdown();
        let _ = wh0.join();
        let _ = wh1.join();
    }

    #[test]
    fn head_apply_assignments_failure_forces_failed_state() {
        let w0 = spawn_test_worker_reloadable("w0", "m", LayerRange { start: 0, end: 2 });
        let w1 = spawn_test_worker_reloadable("w1", "m", LayerRange { start: 2, end: 4 });
        let cluster = make_cluster(
            "m",
            4,
            &[
                ("w0", &w0.addr, LayerRange { start: 0, end: 2 }),
                ("w1", &w1.addr, LayerRange { start: 2, end: 4 }),
            ],
        );
        let head =
            HeadRuntime::connect(&cluster, HeadRuntimeConfig::from_cluster(&cluster, "head"))
                .expect("connect head");
        let wh0 = w0.join.join().expect("join w0").expect("worker0");
        let wh1 = w1.join.join().expect("join w1").expect("worker1");

        wh1.shutdown();
        let _ = wh1.join();

        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            let stats = head.stats();
            if stats
                .peers
                .iter()
                .any(|p| p.node_id == "w1" && !p.connected)
            {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }

        let err = head
            .apply_assignments(
                vec![
                    crate::net::partition::Assignment {
                        node_id: "w0".to_string(),
                        rank: 0,
                        layers: 0..1,
                    },
                    crate::net::partition::Assignment {
                        node_id: "w1".to_string(),
                        rank: 1,
                        layers: 1..4,
                    },
                ],
                2,
            )
            .expect_err("apply should fail");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("assignment broadcast failed")
                || msg.contains("send reassignment")
                || msg.contains("dynamic membership changes are not supported"),
            "{msg}"
        );

        if msg.contains("assignment broadcast failed") || msg.contains("send reassignment") {
            let batch = BoundaryBatch::hidden(
                99,
                0,
                1,
                0,
                4,
                LayerRange { start: 0, end: 0 },
                vec![0.0; 4],
            );
            let submit_err = head.submit(batch).err();
            assert!(
                submit_err.is_some()
                    || head
                        .recv_event_timeout(Duration::from_millis(200))
                        .ok()
                        .flatten()
                        .is_some()
            );
        }

        head.shutdown();
        let _ = head.join();
        wh0.shutdown();
        let _ = wh0.join();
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
    fn head_drops_stale_response_seq_and_keeps_router_alive() {
        use crate::net::transport::FramedConnection;

        let listener = bind_listener("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr").to_string();
        let worker_jh = thread::spawn(move || -> anyhow::Result<()> {
            let (stream, _) = accept(&listener, &TransportConfig::default())?;
            stream.set_read_timeout(Some(Duration::from_millis(100)))?;
            let mut conn = FramedConnection::from_stream(stream, 64 * 1024 * 1024);
            let hello = HelloParams {
                node_id: "w0".to_string(),
                models: vec!["m".to_string()],
                max_frame_len: 64 * 1024 * 1024,
                has_ple_table: false,
                model_fingerprints: Vec::new(),
                caps: crate::net::protocol::NodeWireCaps::default(),
            };
            let _peer = server_handshake(&mut conn, &hello, &HandshakeExpect::default())?;

            let mut saw_assignment = false;
            let mut saw_activation = false;
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline && !saw_activation {
                match conn.read_frame() {
                    Ok(Some(Frame::Control {
                        msg: ControlMsg::Assignment { .. },
                        ..
                    })) => {
                        saw_assignment = true;
                    }
                    Ok(Some(Frame::Activation { header, meta, .. })) if saw_assignment => {
                        let bad = BoundaryBatch::hidden(
                            header.request_id,
                            header.seq.saturating_add(1),
                            1,
                            0,
                            4,
                            LayerRange { start: 0, end: 2 },
                            vec![9.0, 9.0, 9.0, 9.0],
                        );
                        let bad_frame = boundary_to_activation_frame(
                            header.request_id,
                            bad.seq,
                            &meta.model_id,
                            meta.session_id,
                            &bad,
                            meta.dtype,
                        )?;
                        conn.write_frame(&bad_frame)?;

                        let good = BoundaryBatch::hidden(
                            header.request_id,
                            header.seq,
                            1,
                            0,
                            4,
                            LayerRange { start: 0, end: 2 },
                            vec![1.0, 2.0, 3.0, 4.0],
                        );
                        let good_frame = boundary_to_activation_frame(
                            header.request_id,
                            good.seq,
                            &meta.model_id,
                            meta.session_id,
                            &good,
                            meta.dtype,
                        )?;
                        conn.write_frame(&good_frame)?;
                        saw_activation = true;
                    }
                    Ok(Some(_)) => {}
                    Ok(None) => break,
                    Err(_) => {}
                }
            }
            Ok(())
        });

        let cluster = make_cluster("m", 2, &[("w0", &addr, LayerRange { start: 0, end: 2 })]);
        let head =
            HeadRuntime::connect(&cluster, HeadRuntimeConfig::from_cluster(&cluster, "head"))
                .expect("connect head");

        let batch = BoundaryBatch::hidden(
            88,
            0,
            1,
            0,
            4,
            LayerRange { start: 0, end: 0 },
            vec![0.1, 0.2, 0.3, 0.4],
        );
        head.submit(batch).expect("submit");
        let out = recv_terminal(&head, 88);
        assert_eq!(out.seq, 0);
        assert_eq!(out.x, vec![1.0, 2.0, 3.0, 4.0]);

        head.shutdown();
        let _ = head.join();
        worker_jh.join().expect("worker join").expect("worker ok");
    }

    #[test]
    fn head_terminal_events_not_lost_under_event_backpressure() {
        let w0 = spawn_test_worker(
            "w0",
            "m",
            LayerRange { start: 0, end: 2 },
            MockExecutor::new(LayerRange { start: 0, end: 2 }),
        );
        let w1 = spawn_test_worker(
            "w1",
            "m",
            LayerRange { start: 2, end: 4 },
            MockExecutor::new(LayerRange { start: 2, end: 4 }),
        );
        let cluster = make_cluster(
            "m",
            4,
            &[
                ("w0", &w0.addr, LayerRange { start: 0, end: 2 }),
                ("w1", &w1.addr, LayerRange { start: 2, end: 4 }),
            ],
        );
        let mut cfg = HeadRuntimeConfig::from_cluster(&cluster, "head");
        cfg.event_cap = 1;
        let head = HeadRuntime::connect(&cluster, cfg).expect("connect head");
        let wh0 = w0.join.join().expect("join w0").expect("worker0");
        let wh1 = w1.join.join().expect("join w1").expect("worker1");

        let total = 6u64;
        for rid in 1..=total {
            let batch = BoundaryBatch::hidden(
                rid,
                0,
                1,
                0,
                4,
                LayerRange { start: 0, end: 0 },
                vec![0.1, 0.2, 0.3, 0.4],
            );
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                match head.submit(batch.clone()) {
                    Ok(()) => break,
                    Err(_) if Instant::now() < deadline => thread::sleep(Duration::from_millis(5)),
                    Err(e) => panic!("submit {rid} failed: {e:#}"),
                }
            }
            let _ = recv_terminal(&head, rid);
        }

        head.shutdown();
        let _ = head.join();
        wh0.shutdown();
        wh1.shutdown();
        let _ = wh0.join();
        let _ = wh1.join();
    }

    #[test]
    fn head_event_stash_overflow_stops_runtime_with_fatal_event() {
        let mut exec0 = MockExecutor::new(LayerRange { start: 0, end: 4 });
        exec0.decode_delay_ms = 10_000;
        let w0 = spawn_test_worker("w0", "m", LayerRange { start: 0, end: 4 }, exec0);
        let cluster = make_cluster("m", 4, &[("w0", &w0.addr, LayerRange { start: 0, end: 4 })]);
        let mut cfg = HeadRuntimeConfig::from_cluster(&cluster, "head");
        cfg.event_cap = 1;
        cfg.max_active_requests = 1;
        let head = HeadRuntime::connect(&cluster, cfg).expect("connect head");
        let wh0 = w0.join.join().expect("join w0").expect("worker0");

        let batch1 = BoundaryBatch::hidden(
            1,
            0,
            1,
            0,
            4,
            LayerRange { start: 0, end: 0 },
            vec![0.1, 0.2, 0.3, 0.4],
        );
        head.submit(batch1).expect("submit first");
        thread::sleep(Duration::from_millis(50));

        let mut saw_stopped = false;
        for rid in 2u64..(MAX_EVENT_STASH as u64 + 800) {
            let batch = BoundaryBatch::hidden(
                rid,
                0,
                1,
                0,
                4,
                LayerRange { start: 0, end: 0 },
                vec![0.0; 4],
            );
            let mut submitted = false;
            for _ in 0..200 {
                match head.submit(batch.clone()) {
                    Ok(()) => {
                        submitted = true;
                        break;
                    }
                    Err(e) => {
                        let msg = format!("{e:#}");
                        if msg.contains("stopped") || msg.contains("head router stopped") {
                            saw_stopped = true;
                            break;
                        }
                        thread::sleep(Duration::from_millis(2));
                    }
                }
            }
            if saw_stopped {
                break;
            }
            if !submitted {
                break;
            }
            if rid % 128 == 0 {
                thread::sleep(Duration::from_millis(5));
            }
        }

        let mut saw_fatal = false;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && !saw_fatal {
            match head.recv_event_timeout(Duration::from_millis(50)) {
                Ok(Some(HeadEvent::Error {
                    request_id,
                    code,
                    message,
                })) if request_id == 0 && code == 503 => {
                    assert!(message.contains("stash overflow"), "{message}");
                    saw_fatal = true;
                    break;
                }
                Ok(Some(_)) => {}
                Ok(None) => {
                    if saw_stopped {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        assert!(saw_fatal, "expected fatal stash overflow event");
        assert!(
            head.submit(BoundaryBatch::hidden(
                99999,
                0,
                1,
                0,
                4,
                LayerRange { start: 0, end: 0 },
                vec![0.0; 4]
            ))
            .is_err()
        );

        head.shutdown();
        let _ = head.join();
        wh0.shutdown();
        let _ = wh0.join();
    }

    fn make_peer_stats(node_id: &str) -> PeerStatsInner {
        PeerStatsInner {
            node_id: node_id.to_string(),
            address: "127.0.0.1:1".to_string(),
            assigned_model: None,
            range: None,
            connected: true,
            link: crate::net::telemetry::LinkStats::default(),
            last_heartbeat_unix_ms: None,
            outbound_queue_depth: 0,
            has_ple_table: false,
            caps: crate::net::protocol::NodeWireCaps::default(),
            memory: crate::net::telemetry::MemoryPressureSample::default(),
            mmap_residency_ratio: None,
            io_stall_ratio: None,
            storage_backed: false,
            phase: None,
            context_bucket: None,
            input_wait_ms: None,
            compute_ms: None,
            memory_stall_ms: None,
            output_send_ms: None,
            queue_wait_ms: None,
            effective_stage_ms: None,
            ms_per_layer: None,
            kv_length: None,
            tokens_processed_window: None,
            tokens_per_sec: None,
            owned_layers: None,
        }
    }

    #[test]
    fn stage_metrics_zeroed_sample_clears_stale_per_layer_fields() {
        let mut p = make_peer_stats("w1");
        p.phase = Some(crate::net::telemetry::StagePhase::Prefill);
        p.effective_stage_ms = Some(12.0);
        p.ms_per_layer = Some(3.0);
        p.kv_length = Some(128);
        p.tokens_processed_window = Some(16);
        p.tokens_per_sec = Some(123.0);
        p.owned_layers = Some(4);

        let mut m = crate::net::protocol::NodeMetrics::default();
        m.phase = Some(crate::net::telemetry::StagePhase::Prefill);
        m.effective_stage_ms = 0.0;
        m.ms_per_layer = 0.0;
        m.kv_length = 0;
        m.tokens_processed_window = 0;
        m.tokens_per_sec = 0.0;
        m.owned_layers = 0;
        m.input_wait_ms = 0.0;
        m.compute_ms = 0.0;
        m.memory_stall_ms = 0.0;
        m.output_send_ms = 0.0;
        m.queue_wait_ms = 0.0;

        apply_stage_metrics(&mut p, &m);

        assert_eq!(p.effective_stage_ms, None);
        assert_eq!(p.ms_per_layer, None);
        assert_eq!(p.kv_length, None);
        assert_eq!(p.tokens_processed_window, None);
        assert_eq!(p.tokens_per_sec, None);
        assert_eq!(p.owned_layers, None);

        let mut inner = HeadStatsInner::new("head".to_string());
        inner.peers.insert("w1".to_string(), p);
        let snap = inner.snapshot();
        let samples = snap.scheduler_samples();
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].stage_ms_per_layer, None);
        assert_eq!(samples[0].effective_stage_ms, None);
        assert_eq!(samples[0].tokens_processed_window, None);
        assert_eq!(samples[0].tokens_per_sec, None);
    }

    #[test]
    fn stage_metrics_missing_identity_clears_stale_phase_bucket() {
        let mut p = make_peer_stats("w1");
        p.phase = Some(crate::net::telemetry::StagePhase::Prefill);
        p.context_bucket = Some(crate::net::telemetry::ContextBucketId::C4k_16k);
        p.effective_stage_ms = Some(12.0);
        p.ms_per_layer = Some(3.0);

        let mut m = crate::net::protocol::NodeMetrics::default();
        // Stage-bearing update with positive fields but missing identity.
        m.phase = None;
        m.context_bucket = None;
        m.compute_ms = 10.0;
        m.effective_stage_ms = 10.0;
        m.ms_per_layer = 2.5;
        m.tokens_processed_window = 8;
        m.kv_length = 512;
        m.owned_layers = 4;

        apply_stage_metrics(&mut p, &m);

        assert_eq!(p.phase, None);
        assert_eq!(p.context_bucket, None);
        assert_eq!(p.compute_ms, Some(10.0));
        assert_eq!(p.effective_stage_ms, Some(10.0));
        assert_eq!(p.ms_per_layer, Some(2.5));
        assert_eq!(p.tokens_processed_window, Some(8));
        assert_eq!(p.kv_length, Some(512));
    }

    #[test]
    fn scheduler_samples_prefers_reported_tokens_per_sec_over_mixed_recompute() {
        let mut p = make_peer_stats("w1");
        // EWMA effective_stage_ms mixed with per-sample tokens_processed_window would
        // recompute to 1000 tok/s, but worker-reported per-sample tokens_per_sec is authoritative.
        p.tokens_processed_window = Some(10);
        p.effective_stage_ms = Some(10.0);
        p.tokens_per_sec = Some(42.0);

        let mut inner = HeadStatsInner::new("head".to_string());
        inner.peers.insert("w1".to_string(), p.clone());
        let samples = inner.snapshot().scheduler_samples();
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].tokens_per_sec, Some(42.0));

        // Missing/invalid reported tokens_per_sec must not fall back to recomputation
        // that mixes EWMA effective_stage_ms with per-sample tokens_processed_window.
        p.tokens_per_sec = None;
        let mut inner2 = HeadStatsInner::new("head".to_string());
        inner2.peers.insert("w1".to_string(), p.clone());
        let samples2 = inner2.snapshot().scheduler_samples();
        assert_eq!(samples2[0].tokens_per_sec, None);

        p.tokens_per_sec = Some(0.0);
        let mut inner3 = HeadStatsInner::new("head".to_string());
        inner3.peers.insert("w1".to_string(), p);
        let samples3 = inner3.snapshot().scheduler_samples();
        assert_eq!(samples3[0].tokens_per_sec, None);
    }
}
