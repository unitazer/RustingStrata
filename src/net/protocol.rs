use anyhow::{Context, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};

pub const MAGIC: [u8; 4] = *b"STRN";
/// Wire protocol v6 is an intentional breaking bump: all head/worker nodes must
/// run the same build. Mixed v5/v6 clusters fail fast at handshake/frame decode;
/// there is no backward-compat decode path.
pub const PROTOCOL_VERSION: u8 = 6;
pub const HEADER_LEN: usize = 32;
/// Hard cap for one frame on the wire (header + payload). Prevents unbounded allocation.
pub const MAX_FRAME_LEN: u32 = 64 * 1024 * 1024;

/// Header flag: `checksum` field carries a CRC32 of the payload.
pub const FLAG_HAS_CHECKSUM: u16 = 0x0001;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum FrameKind {
    Control = 1,
    Activation = 2,
}

impl FrameKind {
    pub fn from_u8(v: u8) -> anyhow::Result<Self> {
        match v {
            1 => Ok(Self::Control),
            2 => Ok(Self::Activation),
            _ => bail!("unknown frame kind {v}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub version: u8,
    pub kind: FrameKind,
    pub flags: u16,
    pub request_id: u64,
    pub seq: u64,
    pub len: u32,
    pub checksum: u32,
}

impl FrameHeader {
    pub fn encode(&self, out: &mut [u8; HEADER_LEN]) {
        out[0..4].copy_from_slice(&MAGIC);
        out[4] = self.version;
        out[5] = self.kind as u8;
        out[6..8].copy_from_slice(&self.flags.to_le_bytes());
        out[8..16].copy_from_slice(&self.request_id.to_le_bytes());
        out[16..24].copy_from_slice(&self.seq.to_le_bytes());
        out[24..28].copy_from_slice(&self.len.to_le_bytes());
        out[28..32].copy_from_slice(&self.checksum.to_le_bytes());
    }

    pub fn decode(src: &[u8; HEADER_LEN]) -> anyhow::Result<Self> {
        ensure!(src[0..4] == MAGIC, "bad frame magic");
        let version = src[4];
        ensure!(
            version == PROTOCOL_VERSION,
            "unsupported frame version {version}"
        );
        let kind = FrameKind::from_u8(src[5])?;
        let flags = u16::from_le_bytes(src[6..8].try_into().unwrap());
        let request_id = u64::from_le_bytes(src[8..16].try_into().unwrap());
        let seq = u64::from_le_bytes(src[16..24].try_into().unwrap());
        let len = u32::from_le_bytes(src[24..28].try_into().unwrap());
        let checksum = u32::from_le_bytes(src[28..32].try_into().unwrap());
        ensure!(
            len >= HEADER_LEN as u32,
            "frame length {len} smaller than header"
        );
        ensure!(
            len <= MAX_FRAME_LEN,
            "frame length {len} exceeds max {MAX_FRAME_LEN}"
        );
        Ok(Self {
            version,
            kind,
            flags,
            request_id,
            seq,
            len,
            checksum,
        })
    }
}

/// Contiguous layer range `[start, end)` assigned to a node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerRange {
    pub start: u32,
    pub end: u32,
}

/// Node capability/load snapshot reported to the head.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NodeMetrics {
    pub tokens_per_sec: f32,
    pub queue_depth: u32,
    pub avg_ms_per_layer: f32,
    pub rss_bytes: u64,
    pub available_bytes: u64,
    pub rtt_us: u64,
    pub jitter_us: u64,
    pub bandwidth_bps: u64,
    pub loss_ppm: u32,
    pub major_faults: u64,
    pub minor_faults: u64,
    pub mmap_residency_ratio: f32,
    pub io_stall_ratio: f32,
    /// Stage-timing telemetry (v6+). All fields serde-defaulted for compat.
    pub phase: Option<crate::net::telemetry::StagePhase>,
    pub context_bucket: Option<crate::net::telemetry::ContextBucketId>,
    pub input_wait_ms: f32,
    pub compute_ms: f32,
    pub memory_stall_ms: f32,
    pub output_send_ms: f32,
    pub queue_wait_ms: f32,
    pub effective_stage_ms: f32,
    pub ms_per_layer: f32,
    pub owned_layers: u32,
    pub tokens_processed_window: u32,
    pub kv_length: u32,
}

impl Default for NodeMetrics {
    fn default() -> Self {
        Self {
            tokens_per_sec: 0.0,
            queue_depth: 0,
            avg_ms_per_layer: 0.0,
            rss_bytes: 0,
            available_bytes: 0,
            rtt_us: 0,
            jitter_us: 0,
            bandwidth_bps: 0,
            loss_ppm: 0,
            major_faults: 0,
            minor_faults: 0,
            mmap_residency_ratio: 0.0,
            io_stall_ratio: 0.0,
            phase: None,
            context_bucket: None,
            input_wait_ms: 0.0,
            compute_ms: 0.0,
            memory_stall_ms: 0.0,
            output_send_ms: 0.0,
            queue_wait_ms: 0.0,
            effective_stage_ms: 0.0,
            ms_per_layer: 0.0,
            owned_layers: 0,
            tokens_processed_window: 0,
            kv_length: 0,
        }
    }
}

/// Metadata for an activation frame. The tensor payload travels as raw bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ActivationMeta {
    pub model_id: String,
    pub session_id: u64,
    pub layer_start: u32,
    pub layer_end: u32,
    pub nt: u32,
    pub pos: u32,
    pub rope_offset: u32,
    pub n_embd: u32,
    pub dtype: DType,
    /// Greedy draft tokens proposed by terminal stage (MTP/spec). Empty when none.
    #[serde(default)]
    pub draft_tokens: Vec<u32>,
    /// Input token IDs for this batch (used for MTP committed-state advance).
    #[serde(default)]
    pub tokens: Vec<u32>,
}

impl Default for ActivationMeta {
    fn default() -> Self {
        Self {
            model_id: String::new(),
            session_id: 0,
            layer_start: 0,
            layer_end: 0,
            nt: 0,
            pos: 0,
            rope_offset: 0,
            n_embd: 0,
            dtype: DType::F32,
            draft_tokens: Vec::new(),
            tokens: Vec::new(),
        }
    }
}

/// Wire dtype for activation payload elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum DType {
    F32 = 1,
    F16 = 2,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFingerprint {
    pub model_id: String,
    pub fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct NodeWireCaps {
    pub has_gpu: bool,
    pub gpu_name: Option<String>,
    pub gpu_vram_bytes: Option<u64>,
    pub cpu_cores: Option<u32>,
    pub arch: Option<String>,
    pub cpu_executor: bool,
    pub gpu_executor: bool,
    pub has_ple_table: bool,
    pub memory_budget_bytes: Option<u64>,
    pub memory_allocatable_bytes: Option<u64>,
    pub memory_reserve_bytes: Option<u64>,
    pub storage_tier: String,
    pub mmap_weights: bool,
    pub storage_bytes: Option<u64>,
    #[serde(default)]
    pub supports_rollback: bool,
}

/// Control-plane messages. Encoded with bincode v2 serde mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ControlMsg {
    Hello {
        node_id: String,
        protocol: u8,
        models: Vec<String>,
        max_frame_len: u32,
        #[serde(default)]
        has_ple_table: bool,
        #[serde(default)]
        model_fingerprints: Vec<ModelFingerprint>,
        #[serde(default)]
        caps: NodeWireCaps,
    },
    HelloAck {
        node_id: String,
        protocol: u8,
        accepted: bool,
        reason: Option<String>,
        #[serde(default)]
        has_ple_table: bool,
        #[serde(default)]
        model_fingerprints: Vec<ModelFingerprint>,
        #[serde(default)]
        caps: NodeWireCaps,
    },
    /// Contiguous partition assignment for a model.
    Assignment {
        model_id: String,
        generation: u64,
        range: LayerRange,
    },
    Heartbeat {
        node_id: String,
        unix_ms: u64,
    },
    Metrics {
        node_id: String,
        model_id: String,
        metrics: NodeMetrics,
    },
    /// Activation metadata; paired with a raw-byte activation frame on the wire.
    Activation {
        meta: ActivationMeta,
    },
    Cancel {
        request_id: u64,
        reason: Option<String>,
        #[serde(default)]
        ack: bool,
    },
    Error {
        code: u16,
        message: String,
    },
    /// RTT/bandwidth probe. Receiver should echo with Pong.
    Ping {
        nonce: u64,
        sent_unix_ms: u64,
        payload_bytes: u32,
    },
    Pong {
        nonce: u64,
        sent_unix_ms: u64,
        echoed_unix_ms: u64,
    },
    Reset {
        #[serde(default)]
        reason: Option<String>,
    },
    SaveRollback {
        request_id: u64,
    },
    RestoreRollback {
        request_id: u64,
    },
    ClearRollback {
        request_id: u64,
    },
}

/// A decoded frame. Activation payload is raw bytes, never serde-encoded.
#[derive(Debug, Clone, PartialEq)]
pub enum Frame {
    Control {
        header: FrameHeader,
        msg: ControlMsg,
    },
    Activation {
        header: FrameHeader,
        meta: ActivationMeta,
        /// Wire payload: encoded activation metadata followed by raw tensor bytes.
        payload: Vec<u8>,
        /// Byte offset where raw tensor data begins within `payload`.
        data_offset: usize,
    },
}

impl Frame {
    pub fn header(&self) -> &FrameHeader {
        match self {
            Self::Control { header, .. } | Self::Activation { header, .. } => header,
        }
    }

    pub fn control(request_id: u64, seq: u64, msg: ControlMsg) -> anyhow::Result<Self> {
        let payload = encode_control(&msg)?;
        let len = checked_frame_len(payload.len())?;
        let header = FrameHeader {
            version: PROTOCOL_VERSION,
            kind: FrameKind::Control,
            flags: 0,
            request_id,
            seq,
            len,
            checksum: 0,
        };
        Ok(Self::Control { header, msg })
    }

    pub fn activation(
        request_id: u64,
        seq: u64,
        meta: ActivationMeta,
        data: Vec<u8>,
    ) -> anyhow::Result<Self> {
        let meta_bytes = encode_control(&ControlMsg::Activation { meta: meta.clone() })?;
        let data_offset = meta_bytes.len();
        let payload_len = data_offset
            .checked_add(data.len())
            .context("activation payload length overflow")?;
        let len = checked_frame_len(payload_len)?;
        let mut payload = Vec::with_capacity(payload_len);
        payload.extend_from_slice(&meta_bytes);
        payload.extend_from_slice(&data);
        let header = FrameHeader {
            version: PROTOCOL_VERSION,
            kind: FrameKind::Activation,
            flags: 0,
            request_id,
            seq,
            len,
            checksum: 0,
        };
        Ok(Self::Activation {
            header,
            meta,
            payload,
            data_offset,
        })
    }

    /// Raw tensor bytes for an activation frame.
    pub fn activation_data(&self) -> Option<&[u8]> {
        match self {
            Self::Activation {
                payload,
                data_offset,
                ..
            } => payload.get(*data_offset..),
            Self::Control { .. } => None,
        }
    }

    pub fn encode_to_vec(&self) -> anyhow::Result<Vec<u8>> {
        let mut out = Vec::with_capacity(self.header().len as usize);
        self.write_to(&mut out)?;
        Ok(out)
    }

    pub fn write_to<W: Write>(&self, mut w: W) -> anyhow::Result<()> {
        let mut header = *self.header();
        let mut header_bytes = [0u8; HEADER_LEN];
        match self {
            Self::Control { msg, .. } => {
                let payload = encode_control(msg)?;
                header.len = checked_frame_len(payload.len())?;
                header.encode(&mut header_bytes);
                w.write_all(&header_bytes).context("write frame header")?;
                w.write_all(&payload).context("write control payload")?;
            }
            Self::Activation { payload, .. } => {
                header.len = checked_frame_len(payload.len())?;
                header.encode(&mut header_bytes);
                w.write_all(&header_bytes).context("write frame header")?;
                w.write_all(payload).context("write activation payload")?;
            }
        }
        Ok(())
    }

    /// Reads one frame. Returns `Ok(None)` on clean EOF at a frame boundary.
    pub fn read_from<R: Read>(mut r: R) -> anyhow::Result<Option<Self>> {
        let mut header_bytes = [0u8; HEADER_LEN];
        match read_exact_or_eof(&mut r, &mut header_bytes) {
            Ok(ReadStatus::Eof) => return Ok(None),
            Ok(ReadStatus::Filled) => {}
            Err(e) => return Err(e).context("read frame header"),
        }
        let header = FrameHeader::decode(&header_bytes)?;
        let payload_len = header.len as usize - HEADER_LEN;
        let mut payload = vec![0u8; payload_len];
        r.read_exact(&mut payload).context("read frame payload")?;
        Self::from_header_and_payload(header, payload).map(Some)
    }

    pub fn decode_from_slice(src: &[u8]) -> anyhow::Result<(Self, usize)> {
        ensure!(src.len() >= HEADER_LEN, "short frame: {} bytes", src.len());
        let mut header_bytes = [0u8; HEADER_LEN];
        header_bytes.copy_from_slice(&src[..HEADER_LEN]);
        let header = FrameHeader::decode(&header_bytes)?;
        let total = header.len as usize;
        ensure!(
            src.len() >= total,
            "incomplete frame: have {}, need {total}",
            src.len()
        );
        let payload = src[HEADER_LEN..total].to_vec();
        let frame = Self::from_header_and_payload(header, payload)?;
        Ok((frame, total))
    }

    pub fn from_header_and_payload(header: FrameHeader, payload: Vec<u8>) -> anyhow::Result<Self> {
        if header.flags & FLAG_HAS_CHECKSUM != 0 {
            let actual = crc32(&payload);
            ensure!(
                actual == header.checksum,
                "checksum mismatch: expected {:#x}, got {actual:#x}",
                header.checksum
            );
        }
        match header.kind {
            FrameKind::Control => {
                let msg = decode_control(&payload)?;
                Ok(Self::Control { header, msg })
            }
            FrameKind::Activation => {
                let (msg, consumed) = decode_control_with_len(&payload)?;
                let ControlMsg::Activation { meta } = msg else {
                    bail!("activation frame must start with Activation metadata");
                };
                ensure!(
                    consumed <= payload.len(),
                    "activation metadata length exceeds payload"
                );
                Ok(Self::Activation {
                    header,
                    meta,
                    payload,
                    data_offset: consumed,
                })
            }
        }
    }

    /// Reads one frame header and payload into `payload`, reusing allocation.
    /// Returns `Ok(None)` on clean EOF at frame boundary.
    pub fn read_parts_into<R: Read>(
        mut r: R,
        payload: &mut Vec<u8>,
    ) -> anyhow::Result<Option<FrameHeader>> {
        let mut header_bytes = [0u8; HEADER_LEN];
        match read_exact_or_eof(&mut r, &mut header_bytes) {
            Ok(ReadStatus::Eof) => return Ok(None),
            Ok(ReadStatus::Filled) => {}
            Err(e) => return Err(e).context("read frame header"),
        }
        let header = FrameHeader::decode(&header_bytes)?;
        let payload_len = header.len as usize - HEADER_LEN;
        payload.clear();
        if payload.capacity() < payload_len {
            payload.reserve(payload_len - payload.capacity());
        }
        payload.resize(payload_len, 0);
        r.read_exact(payload).context("read frame payload")?;
        Ok(Some(header))
    }
}

pub(crate) fn checked_frame_len(payload_len: usize) -> anyhow::Result<u32> {
    let total = payload_len
        .checked_add(HEADER_LEN)
        .context("frame length overflow")?;
    let total = u32::try_from(total).context("frame length does not fit u32")?;
    ensure!(
        total <= MAX_FRAME_LEN,
        "frame length {total} exceeds max {MAX_FRAME_LEN}"
    );
    Ok(total)
}

fn encode_control(msg: &ControlMsg) -> anyhow::Result<Vec<u8>> {
    bincode::serde::encode_to_vec(msg, bincode::config::standard())
        .map_err(|e| anyhow!("control encode failed: {e}"))
}

fn decode_control(payload: &[u8]) -> anyhow::Result<ControlMsg> {
    let (msg, consumed) = decode_control_with_len(payload)?;
    ensure!(
        consumed == payload.len(),
        "trailing bytes after control message: {} bytes",
        payload.len() - consumed
    );
    Ok(msg)
}

fn decode_control_with_len(payload: &[u8]) -> anyhow::Result<(ControlMsg, usize)> {
    bincode::serde::decode_from_slice(payload, bincode::config::standard())
        .map_err(|e| anyhow!("control decode failed: {e}"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadStatus {
    Filled,
    Eof,
}

fn read_exact_or_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> anyhow::Result<ReadStatus> {
    let mut offset = 0;
    while offset < buf.len() {
        let n = r.read(&mut buf[offset..]).context("read failed")?;
        if n == 0 {
            if offset == 0 {
                return Ok(ReadStatus::Eof);
            }
            bail!("unexpected EOF after {offset} bytes");
        }
        offset += n;
    }
    Ok(ReadStatus::Filled)
}

/// Small CRC32 for optional payload integrity checks.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn sample_meta() -> ActivationMeta {
        ActivationMeta {
            model_id: "qwen3".to_string(),
            session_id: 7,
            layer_start: 4,
            layer_end: 8,
            nt: 2,
            pos: 16,
            rope_offset: 0,
            n_embd: 4096,
            dtype: DType::F32,
            draft_tokens: Vec::new(),
            tokens: Vec::new(),
        }
    }

    #[test]
    fn control_round_trip() {
        let msg = ControlMsg::Hello {
            node_id: "node-a".to_string(),
            protocol: PROTOCOL_VERSION,
            models: vec!["qwen3".to_string()],
            max_frame_len: MAX_FRAME_LEN,
            has_ple_table: false,
            model_fingerprints: vec![ModelFingerprint {
                model_id: "qwen3".to_string(),
                fingerprint: "sha256:abc".to_string(),
            }],
            caps: crate::net::protocol::NodeWireCaps::default(),
        };
        let frame = Frame::control(42, 3, msg.clone()).unwrap();
        let bytes = frame.encode_to_vec().unwrap();
        let (decoded, used) = Frame::decode_from_slice(&bytes).unwrap();
        assert_eq!(used, bytes.len());
        match decoded {
            Frame::Control {
                header,
                msg: decoded_msg,
            } => {
                assert_eq!(header.request_id, 42);
                assert_eq!(header.seq, 3);
                assert_eq!(header.kind, FrameKind::Control);
                assert_eq!(decoded_msg, msg);
            }
            _ => panic!("expected control frame"),
        }
    }

    #[test]
    fn activation_round_trip_raw_bytes_preserved() {
        let meta = sample_meta();
        let data = vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9];
        let frame = Frame::activation(9, 11, meta.clone(), data.clone()).unwrap();
        let bytes = frame.encode_to_vec().unwrap();
        let (decoded, used) = Frame::decode_from_slice(&bytes).unwrap();
        assert_eq!(used, bytes.len());
        assert_eq!(decoded.activation_data(), Some(data.as_slice()));
        match decoded {
            Frame::Activation {
                header,
                meta: dm,
                payload,
                data_offset,
            } => {
                assert_eq!(header.kind, FrameKind::Activation);
                assert_eq!(header.request_id, 9);
                assert_eq!(header.seq, 11);
                assert_eq!(dm, meta);
                assert_eq!(&payload[data_offset..], data.as_slice());
            }
            _ => panic!("expected activation frame"),
        }
    }

    #[test]
    fn read_from_round_trip_and_clean_eof() {
        let msg = ControlMsg::Heartbeat {
            node_id: "n1".to_string(),
            unix_ms: 123,
        };
        let frame = Frame::control(1, 2, msg.clone()).unwrap();
        let bytes = frame.encode_to_vec().unwrap();
        let mut cur = Cursor::new(bytes.clone());
        let decoded = Frame::read_from(&mut cur).unwrap().expect("frame");
        match decoded {
            Frame::Control { msg: got, .. } => assert_eq!(got, msg),
            _ => panic!("expected control"),
        }

        let mut empty = Cursor::new(Vec::<u8>::new());
        let eof = Frame::read_from(&mut empty).unwrap();
        assert!(eof.is_none(), "clean EOF should return None");

        let mut short = Cursor::new(bytes[..10].to_vec());
        let err = Frame::read_from(&mut short).unwrap_err();
        assert!(
            err.to_string().contains("unexpected EOF")
                || err.to_string().contains("read frame header")
        );
    }

    #[test]
    fn rejects_oversized_frame() {
        let mut header = [0u8; HEADER_LEN];
        FrameHeader {
            version: PROTOCOL_VERSION,
            kind: FrameKind::Control,
            flags: 0,
            request_id: 0,
            seq: 0,
            len: MAX_FRAME_LEN + 1,
            checksum: 0,
        }
        .encode(&mut header);
        let err = FrameHeader::decode(&header).unwrap_err();
        assert!(err.to_string().contains("exceeds max"));
    }

    #[test]
    fn rejects_bad_version_and_magic() {
        let mut header = [0u8; HEADER_LEN];
        FrameHeader {
            version: PROTOCOL_VERSION,
            kind: FrameKind::Control,
            flags: 0,
            request_id: 0,
            seq: 0,
            len: HEADER_LEN as u32,
            checksum: 0,
        }
        .encode(&mut header);
        header[0] = b'X';
        assert!(
            FrameHeader::decode(&header)
                .unwrap_err()
                .to_string()
                .contains("bad frame magic")
        );

        let mut header = [0u8; HEADER_LEN];
        FrameHeader {
            version: PROTOCOL_VERSION,
            kind: FrameKind::Control,
            flags: 0,
            request_id: 0,
            seq: 0,
            len: HEADER_LEN as u32,
            checksum: 0,
        }
        .encode(&mut header);
        header[4] = 99;
        assert!(
            FrameHeader::decode(&header)
                .unwrap_err()
                .to_string()
                .contains("unsupported frame version")
        );
    }

    #[test]
    fn rejects_malformed_control_payload() {
        let mut header_bytes = [0u8; HEADER_LEN];
        let payload = vec![0xff, 0x00, 0x01];
        FrameHeader {
            version: PROTOCOL_VERSION,
            kind: FrameKind::Control,
            flags: 0,
            request_id: 1,
            seq: 1,
            len: (HEADER_LEN + payload.len()) as u32,
            checksum: 0,
        }
        .encode(&mut header_bytes);
        let mut bytes = header_bytes.to_vec();
        bytes.extend_from_slice(&payload);
        let err = Frame::decode_from_slice(&bytes).unwrap_err();
        assert!(err.to_string().contains("control decode failed"));
    }

    #[test]
    fn control_variants_round_trip() {
        let msgs = vec![
            ControlMsg::HelloAck {
                node_id: "n".into(),
                protocol: 1,
                accepted: true,
                reason: None,
                has_ple_table: false,
                model_fingerprints: vec![ModelFingerprint {
                    model_id: "m".into(),
                    fingerprint: "sha256:def".into(),
                }],
                caps: crate::net::protocol::NodeWireCaps::default(),
            },
            ControlMsg::Assignment {
                model_id: "m".into(),
                generation: 2,
                range: LayerRange { start: 0, end: 8 },
            },
            ControlMsg::Metrics {
                node_id: "n".into(),
                model_id: "m".into(),
                metrics: NodeMetrics {
                    tokens_per_sec: 10.0,
                    queue_depth: 1,
                    avg_ms_per_layer: 2.5,
                    rss_bytes: 1024,
                    available_bytes: 2048,
                    rtt_us: 100,
                    jitter_us: 20,
                    bandwidth_bps: 1_000_000,
                    loss_ppm: 0,
                    ..NodeMetrics::default()
                },
            },
            ControlMsg::Cancel {
                request_id: 5,
                reason: Some("stop".into()),
                ack: false,
            },
            ControlMsg::Error {
                code: 503,
                message: "busy".into(),
            },
            ControlMsg::Ping {
                nonce: 99,
                sent_unix_ms: 1234,
                payload_bytes: 64,
            },
            ControlMsg::Pong {
                nonce: 99,
                sent_unix_ms: 1234,
                echoed_unix_ms: 1235,
            },
        ];
        for (i, msg) in msgs.into_iter().enumerate() {
            let frame = Frame::control(7, i as u64, msg.clone()).unwrap();
            let bytes = frame.encode_to_vec().unwrap();
            let (decoded, _) = Frame::decode_from_slice(&bytes).unwrap();
            match decoded {
                Frame::Control { msg: got, .. } => assert_eq!(got, msg),
                _ => panic!("expected control"),
            }
        }
    }

    #[test]
    fn node_metrics_stage_fields_round_trip_v6() {
        let metrics = NodeMetrics {
            tokens_per_sec: 12.5,
            queue_depth: 2,
            avg_ms_per_layer: 1.5,
            phase: Some(crate::net::telemetry::StagePhase::Decode),
            context_bucket: Some(crate::net::telemetry::ContextBucketId::C4k_16k),
            input_wait_ms: 0.1,
            compute_ms: 2.0,
            memory_stall_ms: 0.3,
            output_send_ms: 0.4,
            queue_wait_ms: 1.2,
            effective_stage_ms: 2.8,
            ms_per_layer: 0.7,
            owned_layers: 4,
            tokens_processed_window: 16,
            kv_length: 8192,
            ..NodeMetrics::default()
        };
        let msg = ControlMsg::Metrics {
            node_id: "n1".into(),
            model_id: "m1".into(),
            metrics: metrics.clone(),
        };
        let frame = Frame::control(9, 3, msg.clone()).unwrap();
        let bytes = frame.encode_to_vec().unwrap();
        let (decoded, _) = Frame::decode_from_slice(&bytes).unwrap();
        match decoded {
            Frame::Control { msg: got, .. } => assert_eq!(got, msg),
            _ => panic!("expected control"),
        }
        assert_eq!(
            metrics.phase,
            Some(crate::net::telemetry::StagePhase::Decode)
        );
    }

    #[test]
    fn node_metrics_defaults_stage_fields() {
        let m = NodeMetrics::default();
        assert_eq!(m.phase, None);
        assert_eq!(m.context_bucket, None);
        assert_eq!(m.input_wait_ms, 0.0);
        assert_eq!(m.compute_ms, 0.0);
        assert_eq!(m.memory_stall_ms, 0.0);
        assert_eq!(m.output_send_ms, 0.0);
        assert_eq!(m.queue_wait_ms, 0.0);
        assert_eq!(m.effective_stage_ms, 0.0);
        assert_eq!(m.ms_per_layer, 0.0);
        assert_eq!(m.owned_layers, 0);
        assert_eq!(m.tokens_processed_window, 0);
        assert_eq!(m.kv_length, 0);
    }
}
