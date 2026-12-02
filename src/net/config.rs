use anyhow::{Context, bail, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Schema version for forward-compatible config evolution.
pub const CONFIG_VERSION: u32 = 1;

fn default_config_version() -> u32 {
    CONFIG_VERSION
}

fn default_true() -> bool {
    true
}

fn default_max_frame_len() -> u32 {
    64 * 1024 * 1024
}

fn default_ping_interval_ms() -> u64 {
    1_000
}

fn default_connect_timeout_ms() -> u64 {
    5_000
}

fn default_io_timeout_ms() -> u64 {
    15_000
}

fn default_inflight() -> u32 {
    2
}

fn default_scheduler_interval_ms() -> u64 {
    1_000
}

fn default_rebalance_cooldown_ms() -> u64 {
    5_000
}

fn default_memory_pressure_high() -> f32 {
    0.90
}

fn default_memory_pressure_low() -> f32 {
    0.75
}

fn default_rtt_jitter_high_us() -> u64 {
    50_000
}

fn default_loss_high_ppm() -> u32 {
    10_000
}

fn default_io_stall_high() -> f32 {
    0.20
}

fn default_mmap_fault_high() -> u64 {
    256
}

/// Top-level cluster configuration. Cluster membership is static during a run:
/// all nodes are declared here and validated before serving.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClusterConfig {
    #[serde(default = "default_config_version")]
    pub version: u32,
    pub cluster_id: String,
    /// Nodes participating in this run. Membership is fixed at startup.
    pub nodes: Vec<NodeConfig>,
    /// Models the cluster can serve. Not hardcoded to any single architecture.
    pub models: Vec<ModelSpec>,
    pub scheduler: SchedulerConfig,
    pub transport: TransportConfig,
    /// Opaque extension point for future config without schema breakage.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self {
            version: CONFIG_VERSION,
            cluster_id: String::new(),
            nodes: Vec::new(),
            models: Vec::new(),
            scheduler: SchedulerConfig::default(),
            transport: TransportConfig::default(),
            extra: serde_json::Map::new(),
        }
    }
}

impl ClusterConfig {
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            self.version == CONFIG_VERSION,
            "unsupported config version {}",
            self.version
        );
        ensure!(
            !self.cluster_id.trim().is_empty(),
            "cluster_id must not be empty"
        );
        ensure!(
            !self.nodes.is_empty(),
            "cluster must declare at least one node"
        );
        ensure!(
            !self.models.is_empty(),
            "cluster must declare at least one model"
        );

        let mut node_ids = BTreeSet::new();
        for node in &self.nodes {
            node.validate()
                .with_context(|| format!("node {}", node.node_id))?;
            ensure!(
                node_ids.insert(node.node_id.as_str()),
                "duplicate node_id {}",
                node.node_id
            );
        }

        let mut model_ids = BTreeSet::new();
        for model in &self.models {
            model
                .validate()
                .with_context(|| format!("model {}", model.model_id))?;
            ensure!(
                model_ids.insert(model.model_id.as_str()),
                "duplicate model_id {}",
                model.model_id
            );
        }

        self.scheduler.validate()?;
        self.transport.validate()?;
        Ok(())
    }

    pub fn node(&self, node_id: &str) -> Option<&NodeConfig> {
        self.nodes.iter().find(|n| n.node_id == node_id)
    }

    pub fn model(&self, model_id: &str) -> Option<&ModelSpec> {
        self.models.iter().find(|m| m.model_id == model_id)
    }

    pub fn from_path(path: &Path) -> anyhow::Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("reading network config {}", path.display()))?;
        let cfg = Self::from_bytes_auto(&bytes, Some(path))
            .with_context(|| format!("parsing network config {}", path.display()))?;
        cfg.validate()
            .with_context(|| format!("invalid network config {}", path.display()))?;
        Ok(cfg)
    }

    pub fn from_path_lenient(path: &Path) -> anyhow::Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("reading network config {}", path.display()))?;
        let mut cfg = Self::from_bytes_auto(&bytes, Some(path))
            .with_context(|| format!("parsing network config {}", path.display()))?;
        cfg.normalize_discovery_defaults();
        cfg.validate_lenient()
            .with_context(|| format!("invalid network config {}", path.display()))?;
        Ok(cfg)
    }

    pub fn from_str_lenient(s: &str) -> anyhow::Result<Self> {
        let mut cfg = Self::from_json_str(s).or_else(|je| {
            Self::from_toml_str(s).map_err(|te| {
                anyhow::anyhow!("config must be valid JSON ({je:#}) or TOML ({te:#})")
            })
        })?;
        cfg.normalize_discovery_defaults();
        cfg.validate_lenient().context("invalid network config")?;
        Ok(cfg)
    }

    pub fn from_bytes_auto(bytes: &[u8], path: Option<&Path>) -> anyhow::Result<Self> {
        let ext = path
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "toml" => Self::from_toml_bytes(bytes),
            "json" => Self::from_json_bytes(bytes),
            _ => Self::from_json_bytes(bytes).or_else(|je| {
                Self::from_toml_bytes(bytes).map_err(|te| {
                    anyhow::anyhow!("config must be valid JSON ({je:#}) or TOML ({te:#})")
                })
            }),
        }
    }

    pub fn from_json_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        serde_json::from_slice(bytes).context("cluster config must be valid JSON")
    }

    pub fn from_json_str(s: &str) -> anyhow::Result<Self> {
        Self::from_json_bytes(s.as_bytes())
    }

    pub fn from_toml_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        let s = std::str::from_utf8(bytes).context("TOML config must be valid UTF-8")?;
        Self::from_toml_str(s)
    }

    pub fn from_toml_str(s: &str) -> anyhow::Result<Self> {
        let raw: toml::Value = toml::from_str(s).context("cluster config must be valid TOML")?;
        Self::from_toml_value(raw)
    }

    fn from_toml_value(raw: toml::Value) -> anyhow::Result<Self> {
        let table = raw
            .as_table()
            .ok_or_else(|| anyhow::anyhow!("TOML config must be a table"))?
            .clone();
        if table.get("nodes").is_some()
            || table.get("cluster_id").is_some()
            || table.get("version").is_some()
        {
            let mut normalized = toml::Value::Table(table);
            normalize_toml_minimal(&mut normalized)?;
            let cfg: Self = normalized
                .try_into()
                .context("invalid TOML cluster config")?;
            return Ok(cfg);
        }
        bail!("TOML config must define nodes or cluster_id")
    }

    pub fn normalize_discovery_defaults(&mut self) {
        if self.cluster_id.trim().is_empty() {
            self.cluster_id = "strata-cluster".to_string();
        }
        let has_head = self.nodes.iter().any(|n| matches!(n.role, NodeRole::Head));
        if !has_head {
            if let Some(first) = self.nodes.first_mut() {
                first.role = NodeRole::Head;
            }
        }
        for (i, n) in self.nodes.iter_mut().enumerate() {
            if n.node_id.trim().is_empty() {
                n.node_id = sanitize_node_id(&n.address, i);
            }
            if n.address.trim().is_empty() && !n.node_id.trim().is_empty() {
                n.address = n.node_id.clone();
            }
        }
        if self.models.is_empty() {
            self.models.push(ModelSpec {
                model_id: "auto".to_string(),
                arch: "auto".to_string(),
                n_layer: 1,
                n_embd: 1,
                ..ModelSpec::default()
            });
        }
    }

    pub fn validate_lenient(&self) -> anyhow::Result<()> {
        ensure!(
            self.version == CONFIG_VERSION,
            "unsupported config version {}",
            self.version
        );
        ensure!(
            !self.cluster_id.trim().is_empty(),
            "cluster_id must not be empty"
        );
        ensure!(
            !self.nodes.is_empty(),
            "cluster must declare at least one node"
        );
        let mut node_ids = BTreeSet::new();
        for node in &self.nodes {
            node.validate()
                .with_context(|| format!("node {}", node.node_id))?;
            ensure!(
                node_ids.insert(node.node_id.as_str()),
                "duplicate node_id {}",
                node.node_id
            );
        }
        let mut model_ids = BTreeSet::new();
        for model in &self.models {
            model
                .validate_lenient()
                .with_context(|| format!("model {}", model.model_id))?;
            ensure!(
                model_ids.insert(model.model_id.as_str()),
                "duplicate model_id {}",
                model.model_id
            );
        }
        self.scheduler.validate()?;
        self.transport.validate()?;
        Ok(())
    }
}

/// Node identity, capabilities, and resource budgets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NodeConfig {
    pub node_id: String,
    /// Bind/advertise address used by transport layer.
    pub address: String,
    pub role: NodeRole,
    pub class: NodeClass,
    pub capabilities: NodeCapabilities,
    pub memory: MemoryBudget,
    /// Model files available locally on this node. Startup validation requires
    /// required models to be present; paths are local filesystem paths.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub local_models: Vec<LocalModelPath>,
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl Default for NodeConfig {
    fn default() -> Self {
        Self {
            node_id: String::new(),
            address: String::new(),
            role: NodeRole::Worker,
            class: NodeClass::CpuOnly,
            capabilities: NodeCapabilities::default(),
            memory: MemoryBudget::default(),
            local_models: Vec::new(),
            extra: serde_json::Map::new(),
        }
    }
}

impl NodeConfig {
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(!self.node_id.trim().is_empty(), "node_id must not be empty");
        ensure!(!self.address.trim().is_empty(), "address must not be empty");
        self.capabilities.validate()?;
        self.memory.validate()?;
        let mut model_ids = BTreeSet::new();
        for lm in &self.local_models {
            ensure!(
                !lm.model_id.trim().is_empty(),
                "local model_id must not be empty"
            );
            ensure!(
                model_ids.insert(lm.model_id.as_str()),
                "duplicate local model_id {}",
                lm.model_id
            );
        }
        Ok(())
    }

    pub fn has_local_model(&self, model_id: &str) -> bool {
        self.local_models.iter().any(|m| m.model_id == model_id)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeRole {
    Head,
    Worker,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeClass {
    GpuServer,
    CpuServer,
    CpuOnly,
    Sbc,
    PhoneTermux,
}

impl NodeClass {
    pub fn is_low_memory_class(self) -> bool {
        matches!(self, Self::Sbc | Self::PhoneTermux)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StorageTier {
    #[default]
    Unknown,
    Ram,
    Ssd,
    Nvme,
    Hdd,
}

impl StorageTier {
    pub fn is_storage_backed(self) -> bool {
        matches!(self, Self::Ssd | Self::Nvme | Self::Hdd)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Ram => "ram",
            Self::Ssd => "ssd",
            Self::Nvme => "nvme",
            Self::Hdd => "hdd",
        }
    }
}

impl std::fmt::Display for StorageTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Static capabilities and hints. Scheduler may also use live telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NodeCapabilities {
    pub has_gpu: bool,
    pub gpu_name: Option<String>,
    pub gpu_vram_bytes: Option<u64>,
    pub cpu_cores: Option<u32>,
    pub arch: Option<String>,
    /// Relative throughput hint; scheduler should prefer live measurements.
    pub cpu_throughput_hint: Option<f32>,
    pub gpu_throughput_hint: Option<f32>,
    /// Whether node can host CPU executor (required for CPU-only nodes).
    #[serde(default = "default_true")]
    pub cpu_executor: bool,
    /// Whether node can host GPU executor.
    pub gpu_executor: bool,
    /// Whether this node has the PLE/engram table available locally.
    #[serde(default)]
    pub has_ple_table: bool,
    #[serde(default)]
    pub storage_tier: StorageTier,
    #[serde(default)]
    pub mmap_weights: bool,
}

impl Default for NodeCapabilities {
    fn default() -> Self {
        Self {
            has_gpu: false,
            gpu_name: None,
            gpu_vram_bytes: None,
            cpu_cores: None,
            arch: None,
            cpu_throughput_hint: None,
            gpu_throughput_hint: None,
            cpu_executor: true,
            gpu_executor: false,
            has_ple_table: false,
            storage_tier: StorageTier::Unknown,
            mmap_weights: false,
        }
    }
}

impl NodeCapabilities {
    pub fn validate(&self) -> anyhow::Result<()> {
        if let Some(h) = self.cpu_throughput_hint {
            ensure!(
                h.is_finite() && h > 0.0,
                "cpu_throughput_hint must be finite and > 0"
            );
        }
        if let Some(h) = self.gpu_throughput_hint {
            ensure!(
                h.is_finite() && h > 0.0,
                "gpu_throughput_hint must be finite and > 0"
            );
        }
        if self.has_gpu {
            ensure!(
                self.gpu_executor,
                "has_gpu node should advertise gpu_executor"
            );
        }
        ensure!(
            self.cpu_executor || self.gpu_executor,
            "node must support at least one executor"
        );
        Ok(())
    }
}

/// Memory budget and pressure limits. 8GB-class nodes should set tight budgets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryBudget {
    /// Hard cap for process/model/runtime memory budget, if known.
    pub budget_bytes: Option<u64>,
    /// Expected allocatable memory on constrained devices (e.g. Termux/SBC).
    pub allocatable_bytes: Option<u64>,
    /// Reserved headroom for OS/UI/other processes.
    pub reserve_bytes: u64,
    /// Max KV bytes this node should own, if configured.
    pub kv_bytes_limit: Option<u64>,
    /// Max activation buffer bytes, if configured.
    pub activation_bytes_limit: Option<u64>,
    /// Storage budget available for mmap-backed weight paging.
    pub storage_bytes: Option<u64>,
}

impl Default for MemoryBudget {
    fn default() -> Self {
        Self {
            budget_bytes: None,
            allocatable_bytes: None,
            reserve_bytes: 256 * 1024 * 1024,
            kv_bytes_limit: None,
            activation_bytes_limit: None,
            storage_bytes: None,
        }
    }
}

impl MemoryBudget {
    pub fn validate(&self) -> anyhow::Result<()> {
        if let (Some(budget), Some(alloc)) = (self.budget_bytes, self.allocatable_bytes) {
            ensure!(
                alloc <= budget,
                "allocatable_bytes {alloc} exceeds budget_bytes {budget}"
            );
        }
        if let Some(budget) = self.budget_bytes {
            ensure!(
                self.reserve_bytes <= budget,
                "reserve_bytes exceeds budget_bytes"
            );
        }
        Ok(())
    }

    pub fn effective_budget_bytes(&self) -> Option<u64> {
        self.allocatable_bytes.or(self.budget_bytes)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LocalModelPath {
    pub model_id: String,
    pub path: PathBuf,
    /// Optional expected fingerprint/hash for startup validation.
    pub fingerprint: Option<String>,
    /// Whether the local model files include the PLE/engram table.
    #[serde(default)]
    pub has_ple_table: bool,
}

impl Default for LocalModelPath {
    fn default() -> Self {
        Self {
            model_id: String::new(),
            path: PathBuf::new(),
            fingerprint: None,
            has_ple_table: false,
        }
    }
}

/// Model identity and shape metadata. This is network-facing config, not the
/// GGUF runtime ModelConfig.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelSpec {
    pub model_id: String,
    /// Stable fingerprint/hash (GGUF metadata hash/file hash) for validation.
    pub fingerprint: Option<String>,
    pub arch: String,
    pub n_layer: u32,
    pub n_embd: u32,
    pub vocab_size: Option<u32>,
    pub context_len: Option<u32>,
    /// Quantization/dtype label, e.g. "q4_k_m", "f16".
    pub dtype: Option<String>,
    /// Optional local path hint; per-node local_models can override.
    pub path_hint: Option<PathBuf>,
    /// PLE/engram embedding width; 0 means no PLE.
    #[serde(default)]
    pub n_embd_ple: u32,
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl Default for ModelSpec {
    fn default() -> Self {
        Self {
            model_id: String::new(),
            fingerprint: None,
            arch: String::new(),
            n_layer: 0,
            n_embd: 0,
            vocab_size: None,
            context_len: None,
            dtype: None,
            path_hint: None,
            n_embd_ple: 0,
            extra: serde_json::Map::new(),
        }
    }
}

impl ModelSpec {
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            !self.model_id.trim().is_empty(),
            "model_id must not be empty"
        );
        ensure!(!self.arch.trim().is_empty(), "arch must not be empty");
        ensure!(self.n_layer > 0, "n_layer must be > 0");
        ensure!(self.n_embd > 0, "n_embd must be > 0");
        Ok(())
    }

    pub fn validate_lenient(&self) -> anyhow::Result<()> {
        ensure!(
            !self.model_id.trim().is_empty(),
            "model_id must not be empty"
        );
        if self.arch != "auto" {
            ensure!(!self.arch.trim().is_empty(), "arch must not be empty");
        }
        if self.arch != "auto" {
            ensure!(self.n_layer > 0, "n_layer must be > 0");
            ensure!(self.n_embd > 0, "n_embd must be > 0");
        }
        Ok(())
    }
}

fn default_balancing_mode() -> BalancingMode {
    // Safe default: no observation-driven actuation and no apply.
    BalancingMode::Disabled
}

fn default_phase_mode() -> PhaseMode {
    PhaseMode::DecodeOnly
}

fn default_min_improvement_pct() -> f32 {
    0.10
}

fn default_max_move_layers_per_step() -> u32 {
    1
}

fn default_hysteresis_pct() -> f32 {
    0.05
}

fn default_regression_window() -> u32 {
    3
}

fn default_revert_on_regression() -> bool {
    true
}

/// Controls whether pipeline balancing observes or applies moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BalancingMode {
    Disabled,
    Observe,
    Conservative,
}

/// Which request phase(s) balancing decisions may consider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseMode {
    DecodeOnly,
    PrefillOnly,
    Separate,
}

/// Scheduler thresholds and policy knobs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SchedulerConfig {
    #[serde(default = "default_scheduler_interval_ms")]
    pub interval_ms: u64,
    #[serde(default = "default_rebalance_cooldown_ms")]
    pub rebalance_cooldown_ms: u64,
    /// High-watermark memory pressure ratio that should trigger shedding.
    #[serde(default = "default_memory_pressure_high")]
    pub memory_pressure_high: f32,
    /// Low-watermark ratio for recovery/hysteresis.
    #[serde(default = "default_memory_pressure_low")]
    pub memory_pressure_low: f32,
    /// RTT jitter threshold above which WiFi-aware adaptation should apply.
    #[serde(default = "default_rtt_jitter_high_us")]
    pub rtt_jitter_high_us: u64,
    /// Loss threshold in parts-per-million.
    #[serde(default = "default_loss_high_ppm")]
    pub loss_high_ppm: u32,
    /// Allow in-flight decode-step moves only when explicitly enabled by runtime.
    /// Planning types may exist regardless; execution policy remains explicit.
    #[serde(default)]
    pub allow_decode_step_rebalance: bool,
    /// Prefer recompute over KV transfer above this link cost ratio.
    pub recompute_prefer_ratio: Option<f32>,
    #[serde(default = "default_io_stall_high")]
    pub io_stall_high: f32,
    #[serde(default = "default_mmap_fault_high")]
    pub mmap_fault_high: u64,
    /// Pipeline balancing actuation mode. Default is Disabled for safety.
    #[serde(default = "default_balancing_mode")]
    pub balancing_mode: BalancingMode,
    /// Which phase(s) balancing should consider for actuation decisions.
    #[serde(default = "default_phase_mode")]
    pub phase_mode: PhaseMode,
    /// Minimum predicted improvement required to apply a move.
    #[serde(default = "default_min_improvement_pct")]
    pub min_improvement_pct: f32,
    /// Maximum contiguous layers to move in a single rebalance step.
    #[serde(default = "default_max_move_layers_per_step")]
    pub max_move_layers_per_step: u32,
    /// Extra improvement required to reverse a recent move.
    #[serde(default = "default_hysteresis_pct")]
    pub hysteresis_pct: f32,
    /// Number of post-move evaluation windows before regression decision.
    #[serde(default = "default_regression_window")]
    pub regression_window: u32,
    /// Whether to revert a move when post-move regression is detected.
    #[serde(default = "default_revert_on_regression")]
    pub revert_on_regression: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            interval_ms: default_scheduler_interval_ms(),
            rebalance_cooldown_ms: default_rebalance_cooldown_ms(),
            memory_pressure_high: default_memory_pressure_high(),
            memory_pressure_low: default_memory_pressure_low(),
            rtt_jitter_high_us: default_rtt_jitter_high_us(),
            loss_high_ppm: default_loss_high_ppm(),
            allow_decode_step_rebalance: false,
            recompute_prefer_ratio: None,
            io_stall_high: default_io_stall_high(),
            mmap_fault_high: default_mmap_fault_high(),
            balancing_mode: default_balancing_mode(),
            phase_mode: default_phase_mode(),
            min_improvement_pct: default_min_improvement_pct(),
            max_move_layers_per_step: default_max_move_layers_per_step(),
            hysteresis_pct: default_hysteresis_pct(),
            regression_window: default_regression_window(),
            revert_on_regression: default_revert_on_regression(),
        }
    }
}

impl SchedulerConfig {
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(self.interval_ms > 0, "scheduler interval_ms must be > 0");
        ensure!(
            self.memory_pressure_high.is_finite(),
            "memory_pressure_high must be finite"
        );
        ensure!(
            self.memory_pressure_low.is_finite(),
            "memory_pressure_low must be finite"
        );
        ensure!(
            self.memory_pressure_low > 0.0
                && self.memory_pressure_high <= 1.0
                && self.memory_pressure_low <= self.memory_pressure_high,
            "memory pressure watermarks must satisfy 0 < low <= high <= 1"
        );
        if let Some(r) = self.recompute_prefer_ratio {
            ensure!(
                r.is_finite() && r > 0.0,
                "recompute_prefer_ratio must be finite and > 0"
            );
        }
        ensure!(
            self.io_stall_high.is_finite() && (0.0..=1.0).contains(&self.io_stall_high),
            "io_stall_high must be finite and in [0,1]"
        );
        ensure!(
            self.min_improvement_pct.is_finite() && (0.0..=1.0).contains(&self.min_improvement_pct),
            "min_improvement_pct must be finite and in [0,1]"
        );
        ensure!(
            self.max_move_layers_per_step > 0,
            "max_move_layers_per_step must be > 0"
        );
        ensure!(
            self.hysteresis_pct.is_finite() && (0.0..=1.0).contains(&self.hysteresis_pct),
            "hysteresis_pct must be finite and in [0,1]"
        );
        ensure!(self.regression_window > 0, "regression_window must be > 0");
        Ok(())
    }
}

/// Transport and network tuning knobs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TransportConfig {
    #[serde(default = "default_true")]
    pub tcp_nodelay: bool,
    #[serde(default = "default_true")]
    pub tcp_keepalive: bool,
    pub send_buffer_bytes: Option<u32>,
    pub recv_buffer_bytes: Option<u32>,
    #[serde(default = "default_max_frame_len")]
    pub max_frame_len: u32,
    #[serde(default = "default_ping_interval_ms")]
    pub ping_interval_ms: u64,
    #[serde(default = "default_connect_timeout_ms")]
    pub connect_timeout_ms: u64,
    #[serde(default = "default_io_timeout_ms")]
    pub io_timeout_ms: u64,
    #[serde(default = "default_inflight")]
    pub max_inflight_frames: u32,
    /// Compression is off by default; pure-Rust only if enabled later.
    #[serde(default)]
    pub compression: bool,
}

impl Default for TransportConfig {
    fn default() -> Self {
        Self {
            tcp_nodelay: true,
            tcp_keepalive: true,
            send_buffer_bytes: None,
            recv_buffer_bytes: None,
            max_frame_len: default_max_frame_len(),
            ping_interval_ms: default_ping_interval_ms(),
            connect_timeout_ms: default_connect_timeout_ms(),
            io_timeout_ms: default_io_timeout_ms(),
            max_inflight_frames: default_inflight(),
            compression: false,
        }
    }
}

impl TransportConfig {
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(self.max_frame_len > 0, "max_frame_len must be > 0");
        ensure!(
            self.max_inflight_frames > 0,
            "max_inflight_frames must be > 0"
        );
        ensure!(
            self.connect_timeout_ms > 0,
            "connect_timeout_ms must be > 0"
        );
        ensure!(self.io_timeout_ms > 0, "io_timeout_ms must be > 0");
        Ok(())
    }
}

fn sanitize_node_id(address: &str, idx: usize) -> String {
    let mut s: String = address
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    while s.contains("--") {
        s = s.replace("--", "-");
    }
    let s = s.trim_matches('-').to_string();
    if s.is_empty() {
        format!("node-{idx}")
    } else {
        s
    }
}

fn normalize_toml_minimal(root: &mut toml::Value) -> anyhow::Result<()> {
    let Some(table) = root.as_table_mut() else {
        return Ok(());
    };

    if let Some(cluster) = table.remove("cluster") {
        if let Some(ct) = cluster.as_table() {
            for (k, v) in ct {
                table.entry(k.clone()).or_insert(v.clone());
            }
        }
    }

    if let Some(model) = table.get_mut("model") {
        if let Some(mt) = model.as_table_mut() {
            if !mt.contains_key("model_id") {
                if let Some(id) = mt.remove("id") {
                    mt.insert("model_id".to_string(), id);
                } else if let Some(path) = mt.get("path").and_then(|v| v.as_str()) {
                    let stem = Path::new(path)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("model");
                    mt.insert(
                        "model_id".to_string(),
                        toml::Value::String(stem.to_string()),
                    );
                }
            }
            mt.entry("arch".to_string())
                .or_insert(toml::Value::String("auto".to_string()));
            mt.entry("n_layer".to_string())
                .or_insert(toml::Value::Integer(1));
            mt.entry("n_embd".to_string())
                .or_insert(toml::Value::Integer(1));
        }
    }

    if let Some(nodes) = table.get_mut("nodes") {
        match nodes {
            toml::Value::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for (i, item) in arr.iter().enumerate() {
                    match item {
                        toml::Value::String(addr) => {
                            let mut nt = toml::map::Map::new();
                            nt.insert("address".to_string(), toml::Value::String(addr.clone()));
                            nt.insert(
                                "node_id".to_string(),
                                toml::Value::String(sanitize_node_id(addr, i)),
                            );
                            if i == 0
                                && !arr.iter().any(|n| {
                                    n.as_table()
                                        .and_then(|t| t.get("role"))
                                        .and_then(|r| r.as_str())
                                        == Some("head")
                                })
                            {
                                nt.insert(
                                    "role".to_string(),
                                    toml::Value::String("head".to_string()),
                                );
                            } else {
                                nt.insert(
                                    "role".to_string(),
                                    toml::Value::String("worker".to_string()),
                                );
                            }
                            out.push(toml::Value::Table(nt));
                        }
                        toml::Value::Table(t) => {
                            let mut nt = t.clone();
                            let addr = nt
                                .get("address")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            if !nt.contains_key("node_id") {
                                let id = nt
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .map(|s| s.to_string())
                                    .unwrap_or_else(|| sanitize_node_id(&addr, i));
                                nt.insert("node_id".to_string(), toml::Value::String(id));
                            }
                            if !nt.contains_key("role") {
                                nt.insert(
                                    "role".to_string(),
                                    toml::Value::String(
                                        if i == 0 { "head" } else { "worker" }.to_string(),
                                    ),
                                );
                            }
                            out.push(toml::Value::Table(nt));
                        }
                        _ => bail!("nodes entries must be strings or tables"),
                    }
                }
                *nodes = toml::Value::Array(out);
            }
            _ => bail!("nodes must be an array"),
        }
    }

    if let Some(models) = table.get_mut("models") {
        if let Some(arr) = models.as_array_mut() {
            for (i, m) in arr.iter_mut().enumerate() {
                if let Some(mt) = m.as_table_mut() {
                    if !mt.contains_key("model_id") {
                        if let Some(id) = mt.remove("id") {
                            mt.insert("model_id".to_string(), id);
                        } else {
                            mt.insert(
                                "model_id".to_string(),
                                toml::Value::String(format!("model-{i}")),
                            );
                        }
                    }
                    mt.entry("arch".to_string())
                        .or_insert(toml::Value::String("auto".to_string()));
                    mt.entry("n_layer".to_string())
                        .or_insert(toml::Value::Integer(1));
                    mt.entry("n_embd".to_string())
                        .or_insert(toml::Value::Integer(1));
                }
            }
        }
    }

    if !table.contains_key("scheduler") {
        table.insert(
            "scheduler".to_string(),
            toml::Value::Table(toml::map::Map::new()),
        );
    }
    if !table.contains_key("transport") {
        table.insert(
            "transport".to_string(),
            toml::Value::Table(toml::map::Map::new()),
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config() -> ClusterConfig {
        ClusterConfig {
            version: CONFIG_VERSION,
            cluster_id: "lab".into(),
            nodes: vec![
                NodeConfig {
                    node_id: "head".into(),
                    address: "10.0.0.1:9000".into(),
                    role: NodeRole::Head,
                    class: NodeClass::GpuServer,
                    capabilities: NodeCapabilities {
                        has_gpu: true,
                        gpu_name: Some("RTX 3060".into()),
                        gpu_vram_bytes: Some(12 * 1024 * 1024 * 1024),
                        cpu_executor: true,
                        gpu_executor: true,
                        ..NodeCapabilities::default()
                    },
                    memory: MemoryBudget {
                        budget_bytes: Some(32 * 1024 * 1024 * 1024),
                        ..Default::default()
                    },
                    local_models: vec![LocalModelPath {
                        model_id: "qwen3-8b".into(),
                        path: PathBuf::from("/models/qwen3.gguf"),
                        fingerprint: Some("sha256:abc".into()),
                        has_ple_table: false,
                    }],
                    extra: serde_json::Map::new(),
                },
                NodeConfig {
                    node_id: "phone".into(),
                    address: "10.0.0.2:9000".into(),
                    role: NodeRole::Worker,
                    class: NodeClass::PhoneTermux,
                    capabilities: NodeCapabilities {
                        has_gpu: false,
                        cpu_cores: Some(8),
                        arch: Some("aarch64".into()),
                        cpu_executor: true,
                        gpu_executor: false,
                        ..NodeCapabilities::default()
                    },
                    memory: MemoryBudget {
                        budget_bytes: Some(8 * 1024 * 1024 * 1024),
                        allocatable_bytes: Some(6 * 1024 * 1024 * 1024),
                        reserve_bytes: 512 * 1024 * 1024,
                        ..Default::default()
                    },
                    local_models: vec![LocalModelPath {
                        model_id: "qwen3-8b".into(),
                        path: PathBuf::from("/data/qwen3.gguf"),
                        fingerprint: None,
                        has_ple_table: false,
                    }],
                    extra: serde_json::Map::new(),
                },
            ],
            models: vec![ModelSpec {
                model_id: "qwen3-8b".into(),
                fingerprint: Some("sha256:abc".into()),
                arch: "qwen3".into(),
                n_layer: 36,
                n_embd: 4096,
                vocab_size: Some(151936),
                context_len: Some(32768),
                dtype: Some("q4_k_m".into()),
                path_hint: None,
                n_embd_ple: 0,
                extra: serde_json::Map::new(),
            }],
            scheduler: SchedulerConfig::default(),
            transport: TransportConfig::default(),
            extra: serde_json::Map::new(),
        }
    }

    #[test]
    fn sample_config_validates() {
        let cfg = sample_config();
        cfg.validate().expect("sample config should validate");
    }

    #[test]
    fn rejects_duplicate_node_ids() {
        let mut cfg = sample_config();
        cfg.nodes[1].node_id = cfg.nodes[0].node_id.clone();
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("duplicate node_id"), "{err}");
    }

    #[test]
    fn rejects_duplicate_model_ids() {
        let mut cfg = sample_config();
        cfg.models.push(cfg.models[0].clone());
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("duplicate model_id"), "{err}");
    }

    #[test]
    fn rejects_bad_memory_budget() {
        let mut cfg = sample_config();
        cfg.nodes[1].memory.allocatable_bytes = Some(100);
        cfg.nodes[1].memory.budget_bytes = Some(10);
        let err = format!("{:#}", cfg.validate().unwrap_err());
        assert!(err.contains("allocatable_bytes"), "{err}");
    }

    #[test]
    fn rejects_bad_scheduler_watermarks() {
        let mut cfg = sample_config();
        cfg.scheduler.memory_pressure_low = 0.95;
        cfg.scheduler.memory_pressure_high = 0.90;
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("watermarks"), "{err}");
    }

    #[test]
    fn scheduler_balancing_defaults_are_safe() {
        let s = SchedulerConfig::default();
        assert_eq!(s.balancing_mode, BalancingMode::Disabled);
        assert_eq!(s.phase_mode, PhaseMode::DecodeOnly);
        assert!((s.min_improvement_pct - 0.10).abs() < 1e-6);
        assert_eq!(s.max_move_layers_per_step, 1);
        assert!((s.hysteresis_pct - 0.05).abs() < 1e-6);
        assert_eq!(s.regression_window, 3);
        assert!(s.revert_on_regression);
        s.validate().expect("default scheduler validates");
    }

    #[test]
    fn scheduler_balancing_fields_serde_default() {
        let json = r#"{
            "interval_ms": 1000,
            "rebalance_cooldown_ms": 5000,
            "memory_pressure_high": 0.9,
            "memory_pressure_low": 0.75,
            "rtt_jitter_high_us": 50000,
            "loss_high_ppm": 10000,
            "allow_decode_step_rebalance": false,
            "io_stall_high": 0.2,
            "mmap_fault_high": 256
        }"#;
        let s: SchedulerConfig = serde_json::from_str(json).expect("deserialize");
        assert_eq!(s.balancing_mode, BalancingMode::Disabled);
        assert_eq!(s.phase_mode, PhaseMode::DecodeOnly);
        assert_eq!(s.max_move_layers_per_step, 1);
        assert_eq!(s.regression_window, 3);
        s.validate().expect("deserialized scheduler validates");
    }

    #[test]
    fn scheduler_balancing_validation_rejects_bad_values() {
        let mut s = SchedulerConfig::default();
        s.min_improvement_pct = 1.5;
        assert!(
            s.validate()
                .unwrap_err()
                .to_string()
                .contains("min_improvement_pct")
        );
        s = SchedulerConfig::default();
        s.max_move_layers_per_step = 0;
        assert!(
            s.validate()
                .unwrap_err()
                .to_string()
                .contains("max_move_layers_per_step")
        );
        s = SchedulerConfig::default();
        s.hysteresis_pct = -0.1;
        assert!(
            s.validate()
                .unwrap_err()
                .to_string()
                .contains("hysteresis_pct")
        );
        s = SchedulerConfig::default();
        s.regression_window = 0;
        assert!(
            s.validate()
                .unwrap_err()
                .to_string()
                .contains("regression_window")
        );
    }

    #[test]
    fn serde_round_trip_json() {
        let cfg = sample_config();
        let json = serde_json::to_string(&cfg).expect("serialize");
        let back: ClusterConfig = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, cfg);
    }

    #[test]
    fn default_transport_is_sane() {
        let t = TransportConfig::default();
        t.validate().expect("default transport validates");
        assert!(t.tcp_nodelay);
        assert!(!t.compression);
        assert_eq!(t.max_frame_len, 64 * 1024 * 1024);
    }

    #[test]
    fn node_class_low_memory() {
        assert!(NodeClass::PhoneTermux.is_low_memory_class());
        assert!(NodeClass::Sbc.is_low_memory_class());
        assert!(!NodeClass::GpuServer.is_low_memory_class());
    }

    #[test]
    fn from_json_str_parses_and_round_trips() {
        let cfg = sample_config();
        let json = serde_json::to_string(&cfg).expect("serialize");
        let back = ClusterConfig::from_json_str(&json).expect("parse");
        assert_eq!(back, cfg);
    }

    #[test]
    fn from_path_loads_and_validates() {
        let cfg = sample_config();
        let json = serde_json::to_string(&cfg).expect("serialize");
        let mut path = std::env::temp_dir();
        path.push(format!(
            "rustingstrata-net-config-{}-{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, json).expect("write temp config");
        let loaded = ClusterConfig::from_path(&path).expect("load config");
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded, cfg);
    }

    #[test]
    fn from_json_str_rejects_invalid_json() {
        let err = ClusterConfig::from_json_str("{not json")
            .unwrap_err()
            .to_string();
        assert!(err.to_lowercase().contains("json"), "{err}");
    }

    #[test]
    fn from_path_rejects_invalid_config() {
        let mut cfg = sample_config();
        cfg.nodes.clear();
        let json = serde_json::to_string(&cfg).expect("serialize");
        let mut path = std::env::temp_dir();
        path.push(format!(
            "rustingstrata-net-config-bad-{}-{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, json).expect("write temp config");
        let err = format!("{:#}", ClusterConfig::from_path(&path).unwrap_err());
        let _ = std::fs::remove_file(&path);
        assert!(err.contains("invalid network config"), "{err}");
    }

    #[test]
    fn ple_capability_defaults_are_safe() {
        let caps = NodeCapabilities::default();
        assert!(!caps.has_ple_table);
        let lm = LocalModelPath::default();
        assert!(!lm.has_ple_table);
        let ms = ModelSpec::default();
        assert_eq!(ms.n_embd_ple, 0);
    }

    #[test]
    fn ple_capability_backward_compat_deserialize() {
        let json = r#"{
            "version": 1,
            "cluster_id": "c",
            "nodes": [{
                "node_id": "n1",
                "address": "127.0.0.1:1",
                "role": "worker",
                "class": "cpu_only",
                "capabilities": {"has_gpu": false, "cpu_executor": true, "gpu_executor": false},
                "memory": {},
                "local_models": [{"model_id": "m", "path": "/m.gguf"}]
            }],
            "models": [{"model_id": "m", "arch": "qwen3", "n_layer": 2, "n_embd": 64}],
            "scheduler": {},
            "transport": {}
        }"#;
        let cfg = ClusterConfig::from_json_str(json).expect("parse");
        assert!(!cfg.nodes[0].capabilities.has_ple_table);
        assert!(!cfg.nodes[0].local_models[0].has_ple_table);
        assert_eq!(cfg.models[0].n_embd_ple, 0);
    }

    #[test]
    fn minimal_toml_nodes_list_parses() {
        let toml = r#"
cluster_id = "lab"
nodes = ["10.0.0.1:9100", "10.0.0.2:9100"]
"#;
        let cfg = ClusterConfig::from_toml_str(toml).expect("parse toml");
        let cfg = {
            let mut c = cfg;
            c.normalize_discovery_defaults();
            c.validate_lenient().expect("lenient");
            c
        };
        assert_eq!(cfg.nodes.len(), 2);
        assert_eq!(cfg.nodes[0].role, NodeRole::Head);
        assert_eq!(cfg.nodes[1].role, NodeRole::Worker);
        assert!(!cfg.nodes[0].node_id.is_empty());
    }

    #[test]
    fn minimal_toml_table_nodes_parses() {
        let toml = r#"
cluster_id = "lab"

[[nodes]]
address = "10.0.0.1:9100"
role = "head"

[[nodes]]
address = "10.0.0.2:9100"
"#;
        let cfg = ClusterConfig::from_toml_str(toml).expect("parse");
        let mut cfg = cfg;
        cfg.normalize_discovery_defaults();
        cfg.validate_lenient().expect("lenient");
        assert_eq!(cfg.nodes.len(), 2);
        assert_eq!(cfg.nodes[0].node_id, "10-0-0-1-9100");
        assert_eq!(cfg.nodes[1].role, NodeRole::Worker);
    }
}
