use crate::net::config::TransportConfig;
use crate::net::debug::net_dbg;
use crate::net::protocol::{
    ControlMsg, Frame, FrameHeader, HEADER_LEN, MAX_FRAME_LEN, ModelFingerprint, PROTOCOL_VERSION,
};
use anyhow::{Context, anyhow, bail, ensure};
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const DEFAULT_POOL_BUFS: usize = 32;
const DEFAULT_POOL_BUF_CAP: usize = 256 * 1024;

/// Simple reusable byte-buffer pool for frame payloads.
#[derive(Debug)]
pub struct BufferPool {
    inner: Mutex<Vec<Vec<u8>>>,
    max_idle: usize,
    max_buf_cap: usize,
}

impl BufferPool {
    pub fn new(max_idle: usize, max_buf_cap: usize) -> Self {
        Self {
            inner: Mutex::new(Vec::with_capacity(max_idle.min(DEFAULT_POOL_BUFS))),
            max_idle,
            max_buf_cap,
        }
    }

    pub fn with_defaults() -> Arc<Self> {
        Arc::new(Self::new(DEFAULT_POOL_BUFS, DEFAULT_POOL_BUF_CAP))
    }

    pub fn acquire(&self) -> Vec<u8> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_default()
    }

    pub fn acquire_with_capacity(&self, cap: usize) -> Vec<u8> {
        let mut buf = self.acquire();
        if buf.capacity() < cap {
            buf.reserve(cap - buf.capacity());
        }
        buf
    }

    pub fn release(&self, mut buf: Vec<u8>) {
        if buf.capacity() > self.max_buf_cap {
            return;
        }
        buf.clear();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.len() < self.max_idle {
            inner.push(buf);
        }
    }
}

impl Default for BufferPool {
    fn default() -> Self {
        Self::new(DEFAULT_POOL_BUFS, DEFAULT_POOL_BUF_CAP)
    }
}

/// Applies TCP tuning from transport config. Best-effort where platform-specific.
pub fn apply_tcp_tuning(stream: &TcpStream, cfg: &TransportConfig) -> anyhow::Result<()> {
    stream
        .set_nodelay(cfg.tcp_nodelay)
        .context("set TCP_NODELAY")?;
    if cfg.io_timeout_ms > 0 {
        let timeout = Some(Duration::from_millis(cfg.io_timeout_ms));
        stream
            .set_read_timeout(timeout)
            .context("set read timeout")?;
        stream
            .set_write_timeout(timeout)
            .context("set write timeout")?;
    }
    #[cfg(unix)]
    apply_unix_tuning(stream, cfg)?;
    #[cfg(not(unix))]
    {
        let _ = cfg.tcp_keepalive;
        let _ = cfg.send_buffer_bytes;
        let _ = cfg.recv_buffer_bytes;
    }
    Ok(())
}

#[cfg(unix)]
fn apply_unix_tuning(stream: &TcpStream, cfg: &TransportConfig) -> anyhow::Result<()> {
    use std::os::fd::AsRawFd;
    let fd = stream.as_raw_fd();
    set_bool_opt(fd, libc::SOL_SOCKET, libc::SO_KEEPALIVE, cfg.tcp_keepalive)
        .context("set SO_KEEPALIVE")?;
    if let Some(bytes) = cfg.send_buffer_bytes {
        set_int_opt(fd, libc::SOL_SOCKET, libc::SO_SNDBUF, bytes as libc::c_int)
            .context("set SO_SNDBUF")?;
    }
    if let Some(bytes) = cfg.recv_buffer_bytes {
        set_int_opt(fd, libc::SOL_SOCKET, libc::SO_RCVBUF, bytes as libc::c_int)
            .context("set SO_RCVBUF")?;
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    if cfg.tcp_keepalive {
        // Best-effort defaults; ignore failure on old kernels/platform quirks.
        let _ = set_int_opt(fd, libc::IPPROTO_TCP, libc::TCP_KEEPIDLE, 30);
        let _ = set_int_opt(fd, libc::IPPROTO_TCP, libc::TCP_KEEPINTVL, 10);
        let _ = set_int_opt(fd, libc::IPPROTO_TCP, libc::TCP_KEEPCNT, 3);
    }
    Ok(())
}

#[cfg(unix)]
fn set_bool_opt(
    fd: std::os::fd::RawFd,
    level: libc::c_int,
    name: libc::c_int,
    val: bool,
) -> anyhow::Result<()> {
    set_int_opt(fd, level, name, if val { 1 } else { 0 })
}

#[cfg(unix)]
fn set_int_opt(
    fd: std::os::fd::RawFd,
    level: libc::c_int,
    name: libc::c_int,
    val: libc::c_int,
) -> anyhow::Result<()> {
    let rc = unsafe {
        libc::setsockopt(
            fd,
            level,
            name,
            &val as *const libc::c_int as *const libc::c_void,
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        )
    };
    if rc != 0 {
        bail!(
            "setsockopt({level}, {name}) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(())
}

/// Connects a TCP stream with configured timeout and tuning.
pub fn connect<A: ToSocketAddrs>(addr: A, cfg: &TransportConfig) -> anyhow::Result<TcpStream> {
    let addr = addr
        .to_socket_addrs()
        .context("resolve connect address")?
        .next()
        .ok_or_else(|| anyhow!("no socket addresses resolved"))?;
    net_dbg!("connect start peer={addr}");
    let timeout = Duration::from_millis(cfg.connect_timeout_ms.max(1));
    let stream = match TcpStream::connect_timeout(&addr, timeout)
        .with_context(|| format!("connect {addr}"))
    {
        Ok(stream) => stream,
        Err(e) => {
            net_dbg!("connect failure peer={addr} err={e:#}");
            return Err(e);
        }
    };
    if let Err(e) = apply_tcp_tuning(&stream, cfg) {
        net_dbg!("connect tuning failure peer={addr} err={e:#}");
        return Err(e);
    }
    net_dbg!("connect open peer={addr}");
    Ok(stream)
}

/// Binds a TCP listener for distributed transport.
pub fn bind_listener<A: ToSocketAddrs>(addr: A) -> anyhow::Result<TcpListener> {
    let listener = TcpListener::bind(addr).context("bind TCP listener")?;
    Ok(listener)
}

/// Accepts a connection and applies transport tuning.
pub fn accept(
    listener: &TcpListener,
    cfg: &TransportConfig,
) -> anyhow::Result<(TcpStream, SocketAddr)> {
    let (stream, addr) = match listener.accept().context("accept TCP connection") {
        Ok(v) => v,
        Err(e) => {
            net_dbg!("accept failure err={e:#}");
            return Err(e);
        }
    };
    if let Err(e) = apply_tcp_tuning(&stream, cfg) {
        net_dbg!("accept tuning failure peer={addr} err={e:#}");
        return Err(e);
    }
    net_dbg!("connection open peer={addr}");
    Ok((stream, addr))
}

/// Blocking framed TCP connection with reusable read buffer and optional pool.
pub struct FramedConnection {
    stream: TcpStream,
    read_payload: Vec<u8>,
    write_buf: Vec<u8>,
    pool: Option<Arc<BufferPool>>,
    max_frame_len: u32,
}

impl FramedConnection {
    pub fn connect<A: ToSocketAddrs>(addr: A, cfg: &TransportConfig) -> anyhow::Result<Self> {
        let stream = connect(addr, cfg)?;
        Ok(Self::from_stream(stream, cfg.max_frame_len))
    }

    pub fn from_stream(stream: TcpStream, max_frame_len: u32) -> Self {
        Self {
            stream,
            read_payload: Vec::new(),
            write_buf: Vec::with_capacity(HEADER_LEN + 1024),
            pool: None,
            max_frame_len: max_frame_len.clamp(HEADER_LEN as u32, MAX_FRAME_LEN),
        }
    }

    pub fn with_pool(mut self, pool: Arc<BufferPool>) -> Self {
        self.pool = Some(pool);
        self
    }

    pub fn stream(&self) -> &TcpStream {
        &self.stream
    }

    pub fn stream_mut(&mut self) -> &mut TcpStream {
        &mut self.stream
    }

    pub fn into_stream(self) -> TcpStream {
        self.stream
    }

    pub fn peer_addr(&self) -> anyhow::Result<SocketAddr> {
        self.stream.peer_addr().context("peer_addr")
    }

    pub fn local_addr(&self) -> anyhow::Result<SocketAddr> {
        self.stream.local_addr().context("local_addr")
    }

    pub fn shutdown(&self, how: Shutdown) -> anyhow::Result<()> {
        self.stream.shutdown(how).context("shutdown")
    }

    /// Clones the underlying TCP stream. The clone has independent buffers and no pool.
    pub fn try_clone(&self) -> anyhow::Result<Self> {
        let stream = self.stream.try_clone().context("try_clone TcpStream")?;
        let mut cloned = Self::from_stream(stream, self.max_frame_len);
        cloned.pool = self.pool.clone();
        Ok(cloned)
    }

    pub fn max_frame_len(&self) -> u32 {
        self.max_frame_len
    }

    /// Reads one frame. Returns `Ok(None)` on clean EOF at frame boundary.
    pub fn read_frame(&mut self) -> anyhow::Result<Option<Frame>> {
        let mut header_bytes = [0u8; HEADER_LEN];
        match read_exact_or_eof(&mut self.stream, &mut header_bytes) {
            Ok(ReadStatus::Eof) => {
                let peer = self.stream.peer_addr().ok();
                net_dbg!("connection close peer={peer:?} reason=clean_eof");
                return Ok(None);
            }
            Ok(ReadStatus::Filled) => {}
            Err(e) => {
                let peer = self.stream.peer_addr().ok();
                let err = e.context("read frame header");
                net_dbg!("frame rx error peer={peer:?} err={err:#}");
                return Err(err);
            }
        }
        let header = match FrameHeader::decode(&header_bytes) {
            Ok(h) => h,
            Err(e) => {
                let peer = self.stream.peer_addr().ok();
                net_dbg!("frame rx error peer={peer:?} err={e:#}");
                return Err(e);
            }
        };
        if header.len > self.max_frame_len {
            let peer = self.stream.peer_addr().ok();
            let err = anyhow!(
                "frame length {} exceeds connection max {}",
                header.len,
                self.max_frame_len
            );
            net_dbg!(
                "frame rx error peer={peer:?} kind={:?} request_id={} seq={} payload_len={} err={err:#}",
                header.kind,
                header.request_id,
                header.seq,
                header.len.saturating_sub(HEADER_LEN as u32),
            );
            return Err(err);
        }
        let payload_len = header.len as usize - HEADER_LEN;
        let mut payload = self.acquire_buf();
        payload.clear();
        if payload.capacity() < payload_len {
            payload.reserve(payload_len - payload.capacity());
        }
        payload.resize(payload_len, 0);
        if let Err(e) = self
            .stream
            .read_exact(&mut payload)
            .context("read frame payload")
        {
            let peer = self.stream.peer_addr().ok();
            net_dbg!(
                "frame rx error peer={peer:?} kind={:?} request_id={} seq={} payload_len={} err={e:#}",
                header.kind,
                header.request_id,
                header.seq,
                payload_len,
            );
            self.recycle_buf(payload);
            return Err(e);
        }
        let frame = match Frame::from_header_and_payload(header, payload) {
            Ok(frame) => frame,
            Err(e) => {
                let peer = self.stream.peer_addr().ok();
                net_dbg!(
                    "frame rx error peer={peer:?} kind={:?} request_id={} seq={} payload_len={} err={e:#}",
                    header.kind,
                    header.request_id,
                    header.seq,
                    payload_len,
                );
                return Err(e);
            }
        };
        if crate::net::debug::enabled() {
            let peer = self.stream.peer_addr().ok();
            net_dbg!(
                "frame rx peer={peer:?} kind={:?} request_id={} seq={} payload_len={}",
                frame.header().kind,
                frame.header().request_id,
                frame.header().seq,
                frame.header().len.saturating_sub(HEADER_LEN as u32),
            );
        }
        Ok(Some(frame))
    }

    /// Writes one frame. Activation frames are written directly from their payload to avoid an extra copy.
    pub fn write_frame(&mut self, frame: &Frame) -> anyhow::Result<()> {
        let hdr = *frame.header();
        if hdr.len > self.max_frame_len {
            let err = anyhow!(
                "frame length {} exceeds connection max {}",
                hdr.len,
                self.max_frame_len
            );
            if crate::net::debug::enabled() {
                let peer = self.stream.peer_addr().ok();
                net_dbg!(
                    "frame tx error peer={peer:?} kind={:?} request_id={} seq={} payload_len={} err={err:#}",
                    hdr.kind,
                    hdr.request_id,
                    hdr.seq,
                    hdr.len.saturating_sub(HEADER_LEN as u32),
                );
            }
            return Err(err);
        }
        let write_res: anyhow::Result<()> = (|| match frame {
            Frame::Activation {
                header, payload, ..
            } => {
                let mut header_bytes = [0u8; HEADER_LEN];
                let mut h = *header;
                h.len = crate::net::protocol::checked_frame_len(payload.len())?;
                h.encode(&mut header_bytes);
                self.stream
                    .write_all(&header_bytes)
                    .context("write frame header")?;
                self.stream
                    .write_all(payload)
                    .context("write activation payload")?;
                Ok(())
            }
            Frame::Control { .. } => {
                self.write_buf.clear();
                frame
                    .write_to(&mut self.write_buf)
                    .context("encode frame")?;
                self.stream
                    .write_all(&self.write_buf)
                    .context("write frame")?;
                Ok(())
            }
        })();
        if crate::net::debug::enabled() {
            let peer = self.stream.peer_addr().ok();
            match &write_res {
                Ok(()) => net_dbg!(
                    "frame tx peer={peer:?} kind={:?} request_id={} seq={} payload_len={}",
                    hdr.kind,
                    hdr.request_id,
                    hdr.seq,
                    hdr.len.saturating_sub(HEADER_LEN as u32),
                ),
                Err(e) => net_dbg!(
                    "frame tx error peer={peer:?} kind={:?} request_id={} seq={} payload_len={} err={e:#}",
                    hdr.kind,
                    hdr.request_id,
                    hdr.seq,
                    hdr.len.saturating_sub(HEADER_LEN as u32),
                ),
            }
        }
        write_res
    }

    pub fn write_frame_flush(&mut self, frame: &Frame) -> anyhow::Result<()> {
        self.write_frame(frame)?;
        self.stream.flush().context("flush frame")?;
        Ok(())
    }

    /// Recycles a payload buffer back to the pool, if configured.
    pub fn recycle_buf(&self, buf: Vec<u8>) {
        if let Some(pool) = &self.pool {
            pool.release(buf);
        }
    }

    /// Recycles an activation frame's payload buffer back to the pool.
    pub fn recycle_frame(&self, frame: Frame) {
        if let Frame::Activation { payload, .. } = frame {
            self.recycle_buf(payload);
        }
    }

    fn acquire_buf(&mut self) -> Vec<u8> {
        if let Some(pool) = &self.pool {
            pool.acquire()
        } else {
            std::mem::take(&mut self.read_payload)
        }
    }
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

/// Parameters for local Hello message.
#[derive(Debug, Clone, PartialEq)]
pub struct HelloParams {
    pub node_id: String,
    pub models: Vec<String>,
    pub max_frame_len: u32,
    pub has_ple_table: bool,
    pub model_fingerprints: Vec<ModelFingerprint>,
    pub caps: crate::net::protocol::NodeWireCaps,
}

impl HelloParams {
    pub fn to_control(&self) -> ControlMsg {
        ControlMsg::Hello {
            node_id: self.node_id.clone(),
            protocol: PROTOCOL_VERSION,
            models: self.models.clone(),
            max_frame_len: self.max_frame_len,
            has_ple_table: self.has_ple_table,
            model_fingerprints: self.model_fingerprints.clone(),
            caps: self.caps.clone(),
        }
    }
}

/// Validation policy for peer Hello/HelloAck.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HandshakeExpect {
    /// Required protocol version; defaults to PROTOCOL_VERSION when zero.
    pub expected_protocol: u8,
    /// Peer must advertise all required model IDs. Empty means no model constraint.
    pub required_models: Vec<String>,
    /// Peer max_frame_len must be >= this value when non-zero.
    pub min_peer_max_frame_len: u32,
    /// Peer must advertise PLE table capability.
    pub require_ple_table: bool,
    /// Expected model fingerprints. For each entry, if the peer advertises the
    /// model, its fingerprint must match exactly.
    pub expected_model_fingerprints: Vec<ModelFingerprint>,
}

/// Peer identity/capabilities extracted from a successful handshake.
#[derive(Debug, Clone, PartialEq)]
pub struct PeerInfo {
    pub node_id: String,
    pub protocol: u8,
    pub models: Vec<String>,
    pub max_frame_len: u32,
    pub has_ple_table: bool,
    pub model_fingerprints: Vec<ModelFingerprint>,
    pub caps: crate::net::protocol::NodeWireCaps,
}

/// Client-side handshake: send Hello, receive HelloAck.
pub fn client_handshake(
    conn: &mut FramedConnection,
    local: &HelloParams,
    expect: &HandshakeExpect,
) -> anyhow::Result<PeerInfo> {
    let peer = conn.peer_addr().ok();
    net_dbg!(
        "handshake start side=client local={} peer={peer:?}",
        local.node_id
    );
    let result: anyhow::Result<PeerInfo> = (|| {
        let hello = Frame::control(0, 0, local.to_control()).context("encode hello")?;
        conn.write_frame_flush(&hello).context("send hello")?;

        let frame = conn
            .read_frame()
            .context("read hello ack")?
            .ok_or_else(|| anyhow!("clean EOF while waiting for HelloAck"))?;
        let Frame::Control {
            msg:
                ControlMsg::HelloAck {
                    node_id,
                    protocol,
                    accepted,
                    reason,
                    has_ple_table,
                    model_fingerprints,
                    caps,
                },
            ..
        } = frame
        else {
            bail!("expected HelloAck control frame");
        };
        if !accepted {
            bail!(
                "handshake rejected by {}: {}",
                node_id,
                reason.unwrap_or_else(|| "no reason".to_string())
            );
        }
        let expected_protocol = if expect.expected_protocol == 0 {
            PROTOCOL_VERSION
        } else {
            expect.expected_protocol
        };
        ensure!(
            protocol == expected_protocol,
            "protocol mismatch from {node_id}: got {protocol}, expected {expected_protocol}"
        );
        if expect.require_ple_table {
            ensure!(
                has_ple_table,
                "peer {node_id} missing required PLE table capability"
            );
        }
        validate_model_fingerprints(
            &node_id,
            &model_fingerprints,
            &expect.expected_model_fingerprints,
        )?;
        Ok(PeerInfo {
            node_id,
            protocol,
            models: Vec::new(),
            max_frame_len: 0,
            has_ple_table,
            model_fingerprints,
            caps,
        })
    })();
    match &result {
        Ok(info) => net_dbg!(
            "handshake success side=client local={} peer={} protocol={} has_ple_table={}",
            local.node_id,
            info.node_id,
            info.protocol,
            info.has_ple_table
        ),
        Err(e) => net_dbg!(
            "handshake failure side=client local={} peer={peer:?} err={e:#}",
            local.node_id
        ),
    }
    result
}

/// Server-side handshake: receive Hello, validate, send HelloAck.
pub fn server_handshake(
    conn: &mut FramedConnection,
    local: &HelloParams,
    expect: &HandshakeExpect,
) -> anyhow::Result<PeerInfo> {
    let peer = conn.peer_addr().ok();
    net_dbg!(
        "handshake start side=server local={} peer={peer:?}",
        local.node_id
    );
    let result: anyhow::Result<PeerInfo> = (|| {
        let frame = conn
            .read_frame()
            .context("read hello")?
            .ok_or_else(|| anyhow!("clean EOF while waiting for Hello"))?;
        let Frame::Control {
            msg:
                ControlMsg::Hello {
                    node_id,
                    protocol,
                    models,
                    max_frame_len,
                    has_ple_table,
                    model_fingerprints,
                    caps,
                },
            ..
        } = frame
        else {
            bail!("expected Hello control frame");
        };

        let validation = validate_peer(
            protocol,
            &models,
            max_frame_len,
            has_ple_table,
            &model_fingerprints,
            expect,
            &node_id,
        );
        let ack = match &validation {
            Ok(()) => ControlMsg::HelloAck {
                node_id: local.node_id.clone(),
                protocol: PROTOCOL_VERSION,
                accepted: true,
                reason: None,
                has_ple_table: local.has_ple_table,
                model_fingerprints: local.model_fingerprints.clone(),
                caps: local.caps.clone(),
            },
            Err(e) => ControlMsg::HelloAck {
                node_id: local.node_id.clone(),
                protocol: PROTOCOL_VERSION,
                accepted: false,
                reason: Some(format!("{e:#}")),
                has_ple_table: local.has_ple_table,
                model_fingerprints: local.model_fingerprints.clone(),
                caps: local.caps.clone(),
            },
        };
        let ack_frame = Frame::control(0, 0, ack).context("encode hello ack")?;
        conn.write_frame_flush(&ack_frame)
            .context("send hello ack")?;
        validation?;

        Ok(PeerInfo {
            node_id,
            protocol,
            models,
            max_frame_len,
            has_ple_table,
            model_fingerprints,
            caps,
        })
    })();
    match &result {
        Ok(info) => net_dbg!(
            "handshake success side=server local={} peer={} protocol={} has_ple_table={}",
            local.node_id,
            info.node_id,
            info.protocol,
            info.has_ple_table
        ),
        Err(e) => net_dbg!(
            "handshake failure side=server local={} peer={peer:?} err={e:#}",
            local.node_id
        ),
    }
    result
}

fn validate_peer(
    protocol: u8,
    models: &[String],
    max_frame_len: u32,
    has_ple_table: bool,
    model_fingerprints: &[ModelFingerprint],
    expect: &HandshakeExpect,
    peer_node_id: &str,
) -> anyhow::Result<()> {
    let expected_protocol = if expect.expected_protocol == 0 {
        PROTOCOL_VERSION
    } else {
        expect.expected_protocol
    };
    ensure!(
        protocol == expected_protocol,
        "protocol mismatch from {peer_node_id}: got {protocol}, expected {expected_protocol}"
    );
    if expect.min_peer_max_frame_len > 0 {
        ensure!(
            max_frame_len >= expect.min_peer_max_frame_len,
            "peer {peer_node_id} max_frame_len {max_frame_len} below required {}",
            expect.min_peer_max_frame_len
        );
    }
    for required in &expect.required_models {
        ensure!(
            models.iter().any(|m| m == required),
            "peer {peer_node_id} missing required model {required}"
        );
    }
    if expect.require_ple_table {
        ensure!(
            has_ple_table,
            "peer {peer_node_id} missing required PLE table capability"
        );
    }
    validate_model_fingerprints(
        peer_node_id,
        model_fingerprints,
        &expect.expected_model_fingerprints,
    )?;
    Ok(())
}

fn validate_model_fingerprints(
    peer_node_id: &str,
    peer_fingerprints: &[ModelFingerprint],
    expected_fingerprints: &[ModelFingerprint],
) -> anyhow::Result<()> {
    for expected in expected_fingerprints {
        if let Some(peer) = peer_fingerprints
            .iter()
            .find(|fp| fp.model_id == expected.model_id)
        {
            ensure!(
                peer.fingerprint == expected.fingerprint,
                "model fingerprint mismatch for model {} from node {}: expected {}, got {}",
                expected.model_id,
                peer_node_id,
                expected.fingerprint,
                peer.fingerprint
            );
            continue;
        }
        // Auto-discovery tolerance: worker may advertise fingerprint under file-stem model ID
        // while head expects cluster model ID. Accept if a unique fingerprint value matches.
        let value_matches: Vec<_> = peer_fingerprints
            .iter()
            .filter(|fp| fp.fingerprint == expected.fingerprint)
            .collect();
        ensure!(
            value_matches.len() == 1,
            "missing model fingerprint for model {} from node {}",
            expected.model_id,
            peer_node_id
        );
    }
    Ok(())
}

/// Convenience: send a control frame with request/seq.
pub fn send_control(
    conn: &mut FramedConnection,
    request_id: u64,
    seq: u64,
    msg: ControlMsg,
) -> anyhow::Result<()> {
    let frame = Frame::control(request_id, seq, msg).context("encode control frame")?;
    conn.write_frame(&frame)
}

/// Convenience: build and send a ping.
pub fn send_ping(
    conn: &mut FramedConnection,
    request_id: u64,
    seq: u64,
    nonce: u64,
    sent_unix_ms: u64,
    payload_bytes: u32,
) -> anyhow::Result<()> {
    net_dbg!(
        "ping tx request_id={} seq={} nonce={} sent_unix_ms={} payload_bytes={}",
        request_id,
        seq,
        nonce,
        sent_unix_ms,
        payload_bytes
    );
    send_control(
        conn,
        request_id,
        seq,
        ControlMsg::Ping {
            nonce,
            sent_unix_ms,
            payload_bytes,
        },
    )
}

/// Convenience: respond to a ping with a pong.
pub fn send_pong(
    conn: &mut FramedConnection,
    request_id: u64,
    seq: u64,
    nonce: u64,
    sent_unix_ms: u64,
    echoed_unix_ms: u64,
) -> anyhow::Result<()> {
    net_dbg!(
        "pong tx request_id={} seq={} nonce={} sent_unix_ms={} echoed_unix_ms={}",
        request_id,
        seq,
        nonce,
        sent_unix_ms,
        echoed_unix_ms
    );
    send_control(
        conn,
        request_id,
        seq,
        ControlMsg::Pong {
            nonce,
            sent_unix_ms,
            echoed_unix_ms,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::protocol::{ActivationMeta, DType};
    use std::net::TcpListener;
    use std::thread;

    fn test_cfg() -> TransportConfig {
        TransportConfig {
            io_timeout_ms: 5_000,
            connect_timeout_ms: 5_000,
            ..TransportConfig::default()
        }
    }

    fn loopback_pair(cfg: &TransportConfig) -> (FramedConnection, FramedConnection) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server_cfg = cfg.clone();
        let h = thread::spawn(move || {
            let (stream, _) = accept(&listener, &server_cfg).expect("accept");
            FramedConnection::from_stream(stream, server_cfg.max_frame_len)
        });
        let client = FramedConnection::connect(addr, cfg).expect("connect");
        let server = h.join().expect("join");
        (client, server)
    }

    #[test]
    fn framed_control_round_trip_loopback() {
        let cfg = test_cfg();
        let (mut c, mut s) = loopback_pair(&cfg);
        let msg = ControlMsg::Heartbeat {
            node_id: "n1".into(),
            unix_ms: 42,
        };
        let frame = Frame::control(7, 1, msg.clone()).expect("frame");
        c.write_frame(&frame).expect("write");
        let got = s.read_frame().expect("read").expect("some");
        match got {
            Frame::Control {
                msg: got_msg,
                header,
            } => {
                assert_eq!(header.request_id, 7);
                assert_eq!(header.seq, 1);
                assert_eq!(got_msg, msg);
            }
            _ => panic!("expected control"),
        }
    }

    #[test]
    fn framed_activation_round_trip_loopback() {
        let cfg = test_cfg();
        let (mut c, mut s) = loopback_pair(&cfg);
        let meta = ActivationMeta {
            model_id: "m".into(),
            session_id: 1,
            layer_start: 0,
            layer_end: 4,
            nt: 1,
            pos: 0,
            rope_offset: 0,
            n_embd: 8,
            dtype: DType::F32,
            draft_tokens: Vec::new(),
            tokens: Vec::new(),
        };
        let data: Vec<u8> = (0u8..64).collect();
        let frame = Frame::activation(9, 3, meta.clone(), data.clone()).expect("frame");
        c.write_frame(&frame).expect("write");
        let got = s.read_frame().expect("read").expect("some");
        match got {
            Frame::Activation {
                meta: got_meta,
                payload,
                data_offset,
                ..
            } => {
                assert_eq!(got_meta, meta);
                assert_eq!(&payload[data_offset..], data.as_slice());
            }
            _ => panic!("expected activation"),
        }
    }

    #[test]
    fn clean_eof_returns_none() {
        let cfg = test_cfg();
        let (c, mut s) = loopback_pair(&cfg);
        c.shutdown(Shutdown::Write).expect("shutdown");
        let got = s.read_frame().expect("read");
        assert!(got.is_none());
    }

    #[test]
    fn max_frame_rejected_on_read() {
        let cfg = test_cfg();
        let (mut c, mut s) = loopback_pair(&cfg);
        s.max_frame_len = HEADER_LEN as u32 + 8;
        let msg = ControlMsg::Error {
            code: 1,
            message: "this message is definitely too long".into(),
        };
        let frame = Frame::control(1, 1, msg).expect("frame");
        assert!(frame.header().len > s.max_frame_len);
        c.write_frame(&frame).expect("write");
        let err = s.read_frame().expect_err("should reject");
        assert!(
            err.to_string().contains("exceeds connection max"),
            "{err:#}"
        );
    }

    #[test]
    fn handshake_success() {
        let cfg = test_cfg();
        let (mut c, mut s) = loopback_pair(&cfg);
        let client_hello = HelloParams {
            node_id: "client".into(),
            models: vec!["m1".into()],
            max_frame_len: cfg.max_frame_len,
            has_ple_table: false,
            model_fingerprints: Vec::new(),
            caps: crate::net::protocol::NodeWireCaps::default(),
        };
        let server_hello = HelloParams {
            node_id: "server".into(),
            models: vec!["m1".into()],
            max_frame_len: cfg.max_frame_len,
            has_ple_table: false,
            model_fingerprints: Vec::new(),
            caps: crate::net::protocol::NodeWireCaps::default(),
        };
        let expect = HandshakeExpect {
            expected_protocol: PROTOCOL_VERSION,
            required_models: vec!["m1".into()],
            min_peer_max_frame_len: HEADER_LEN as u32,
            require_ple_table: false,
            expected_model_fingerprints: Vec::new(),
        };
        let sh = thread::spawn(move || server_handshake(&mut s, &server_hello, &expect));
        let peer =
            client_handshake(&mut c, &client_hello, &HandshakeExpect::default()).expect("client");
        assert_eq!(peer.node_id, "server");
        let server_peer = sh.join().expect("join").expect("server");
        assert_eq!(server_peer.node_id, "client");
        assert_eq!(server_peer.models, vec!["m1".to_string()]);
    }

    #[test]
    fn handshake_rejects_missing_model() {
        let cfg = test_cfg();
        let (mut c, mut s) = loopback_pair(&cfg);
        let client_hello = HelloParams {
            node_id: "client".into(),
            models: vec!["other".into()],
            max_frame_len: cfg.max_frame_len,
            has_ple_table: false,
            model_fingerprints: Vec::new(),
            caps: crate::net::protocol::NodeWireCaps::default(),
        };
        let server_hello = HelloParams {
            node_id: "server".into(),
            models: vec![],
            max_frame_len: cfg.max_frame_len,
            has_ple_table: false,
            model_fingerprints: Vec::new(),
            caps: crate::net::protocol::NodeWireCaps::default(),
        };
        let expect = HandshakeExpect {
            expected_protocol: PROTOCOL_VERSION,
            required_models: vec!["required-model".into()],
            min_peer_max_frame_len: 0,
            require_ple_table: false,
            expected_model_fingerprints: Vec::new(),
        };
        let sh = thread::spawn(move || server_handshake(&mut s, &server_hello, &expect));
        let err = client_handshake(&mut c, &client_hello, &HandshakeExpect::default())
            .expect_err("should fail");
        assert!(
            err.to_string().contains("rejected")
                || err.to_string().contains("missing required model"),
            "{err:#}"
        );
        let server_err = sh.join().expect("join").expect_err("server should fail");
        assert!(
            format!("{server_err:#}").contains("missing required model"),
            "{server_err:#}"
        );
    }

    #[test]
    fn ping_pong_control_frames_round_trip() {
        let cfg = test_cfg();
        let (mut c, mut s) = loopback_pair(&cfg);
        send_ping(&mut c, 1, 2, 99, 1000, 0).expect("ping");
        let got = s.read_frame().expect("read").expect("some");
        match got {
            Frame::Control {
                msg:
                    ControlMsg::Ping {
                        nonce,
                        sent_unix_ms,
                        ..
                    },
                ..
            } => {
                assert_eq!(nonce, 99);
                assert_eq!(sent_unix_ms, 1000);
                send_pong(&mut s, 1, 3, nonce, sent_unix_ms, 1001).expect("pong");
            }
            _ => panic!("expected ping"),
        }
        let got_pong = c.read_frame().expect("read").expect("some");
        match got_pong {
            Frame::Control {
                msg:
                    ControlMsg::Pong {
                        nonce,
                        echoed_unix_ms,
                        ..
                    },
                ..
            } => {
                assert_eq!(nonce, 99);
                assert_eq!(echoed_unix_ms, 1001);
            }
            _ => panic!("expected pong"),
        }
    }

    #[test]
    fn buffer_pool_reuses_buffers() {
        let pool = BufferPool::new(4, 1024 * 1024);
        let mut b = pool.acquire_with_capacity(128);
        b.extend_from_slice(&[1, 2, 3]);
        pool.release(b);
        let b2 = pool.acquire();
        assert!(b2.capacity() >= 128);
        assert!(b2.is_empty());
    }

    #[test]
    fn handshake_rejects_model_fingerprint_mismatch() {
        let cfg = test_cfg();
        let (mut c, mut s) = loopback_pair(&cfg);
        let fp = crate::net::protocol::ModelFingerprint {
            model_id: "m1".into(),
            fingerprint: "sha256:aaa".into(),
        };
        let bad_fp = crate::net::protocol::ModelFingerprint {
            model_id: "m1".into(),
            fingerprint: "sha256:bbb".into(),
        };
        let client_hello = HelloParams {
            node_id: "client".into(),
            models: vec!["m1".into()],
            max_frame_len: cfg.max_frame_len,
            has_ple_table: false,
            model_fingerprints: vec![bad_fp.clone()],
            caps: crate::net::protocol::NodeWireCaps::default(),
        };
        let server_hello = HelloParams {
            node_id: "server".into(),
            models: vec!["m1".into()],
            max_frame_len: cfg.max_frame_len,
            has_ple_table: false,
            model_fingerprints: vec![bad_fp.clone()],
            caps: crate::net::protocol::NodeWireCaps::default(),
        };
        let server_expect = HandshakeExpect {
            expected_protocol: PROTOCOL_VERSION,
            required_models: vec!["m1".into()],
            min_peer_max_frame_len: 0,
            require_ple_table: false,
            expected_model_fingerprints: vec![fp.clone()],
        };
        let client_expect = HandshakeExpect {
            expected_protocol: PROTOCOL_VERSION,
            required_models: vec![],
            min_peer_max_frame_len: 0,
            require_ple_table: false,
            expected_model_fingerprints: vec![fp.clone()],
        };
        let sh = thread::spawn(move || server_handshake(&mut s, &server_hello, &server_expect));
        let err = client_handshake(&mut c, &client_hello, &client_expect).expect_err("should fail");
        let msg = format!("{err:#}");
        assert!(msg.contains("model fingerprint mismatch"), "{msg}");
        assert!(msg.contains("m1"), "{msg}");
        assert!(msg.contains("server") || msg.contains("sha256"), "{msg}");
        let server_err = sh.join().expect("join").expect_err("server should fail");
        let smsg = format!("{server_err:#}");
        assert!(
            smsg.contains("model fingerprint mismatch")
                || smsg.contains("missing model fingerprint"),
            "{smsg}"
        );
    }

    #[test]
    fn handshake_rejects_missing_model_fingerprint() {
        let cfg = test_cfg();
        let (mut c, mut s) = loopback_pair(&cfg);
        let fp = crate::net::protocol::ModelFingerprint {
            model_id: "m1".into(),
            fingerprint: "sha256:aaa".into(),
        };
        let client_hello = HelloParams {
            node_id: "client".into(),
            models: vec!["m1".into()],
            max_frame_len: cfg.max_frame_len,
            has_ple_table: false,
            model_fingerprints: vec![],
            caps: crate::net::protocol::NodeWireCaps::default(),
        };
        let server_hello = HelloParams {
            node_id: "server".into(),
            models: vec!["m1".into()],
            max_frame_len: cfg.max_frame_len,
            has_ple_table: false,
            model_fingerprints: vec![fp.clone()],
            caps: crate::net::protocol::NodeWireCaps::default(),
        };
        let server_expect = HandshakeExpect {
            expected_protocol: PROTOCOL_VERSION,
            required_models: vec!["m1".into()],
            min_peer_max_frame_len: 0,
            require_ple_table: false,
            expected_model_fingerprints: vec![fp.clone()],
        };
        let sh = thread::spawn(move || server_handshake(&mut s, &server_hello, &server_expect));
        let err = client_handshake(&mut c, &client_hello, &HandshakeExpect::default())
            .expect_err("should fail");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("missing model fingerprint") || msg.contains("rejected"),
            "{msg}"
        );
        let server_err = sh.join().expect("join").expect_err("server should fail");
        let smsg = format!("{server_err:#}");
        assert!(smsg.contains("missing model fingerprint"), "{smsg}");
        assert!(smsg.contains("m1"), "{smsg}");
        assert!(smsg.contains("client"), "{smsg}");
    }

    #[test]
    fn handshake_accepts_matching_model_fingerprints() {
        let cfg = test_cfg();
        let (mut c, mut s) = loopback_pair(&cfg);
        let fp = crate::net::protocol::ModelFingerprint {
            model_id: "m1".into(),
            fingerprint: "sha256:deadbeef".into(),
        };
        let client_hello = HelloParams {
            node_id: "client".into(),
            models: vec!["m1".into()],
            max_frame_len: cfg.max_frame_len,
            has_ple_table: false,
            model_fingerprints: vec![fp.clone()],
            caps: crate::net::protocol::NodeWireCaps::default(),
        };
        let server_hello = HelloParams {
            node_id: "server".into(),
            models: vec!["m1".into()],
            max_frame_len: cfg.max_frame_len,
            has_ple_table: false,
            model_fingerprints: vec![fp.clone()],
            caps: crate::net::protocol::NodeWireCaps::default(),
        };
        let expect = HandshakeExpect {
            expected_protocol: PROTOCOL_VERSION,
            required_models: vec!["m1".into()],
            min_peer_max_frame_len: 0,
            require_ple_table: false,
            expected_model_fingerprints: vec![fp.clone()],
        };
        let server_expect = expect.clone();
        let sh = thread::spawn(move || server_handshake(&mut s, &server_hello, &server_expect));
        let peer = client_handshake(&mut c, &client_hello, &expect).expect("client");
        assert_eq!(peer.node_id, "server");
        assert_eq!(peer.model_fingerprints, vec![fp.clone()]);
        let server_peer = sh.join().expect("join").expect("server");
        assert_eq!(server_peer.node_id, "client");
        assert_eq!(server_peer.model_fingerprints, vec![fp]);
    }
}
