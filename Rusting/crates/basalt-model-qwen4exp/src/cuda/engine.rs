//! SM86 CUDA forward engine for Qwen4-Exp (Phase R5).

use super::KERNEL_SRC;
use crate::geometry::{is_qsa_layer, ModelGeometry};
use crate::provider::{ExpertsView, PackWeights, WeightStorage};
use crate::reference::{ngram_rows, PleConsts};
use basalt_container::MetaValue;
use basalt_cuda::{Arg, Device, DeviceBuffer, Function, Program};
use basalt_quant::Nvfp4Tail;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, VecDeque};

const EPS: f32 = 1e-6;

#[derive(Debug, Clone, Copy, Default)]
pub struct CudaStats {
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub ssd_reads: u64,
    pub expert_loads: u64,
}

/// A serializable copy of one conversation's GPU/host recurrent state for prompt and conversation
/// caches. Only the used `pos` K/V cells are copied.
#[derive(Clone)]
pub struct EngineSnapshot {
    pos: usize,
    prev: [i32; 2],
    gdn_state: Vec<(i64, Vec<f32>)>,
    gdn_conv: Vec<(i64, Vec<f32>)>,
    kv: Vec<(i64, Vec<f32>, Vec<f32>)>,
    ple_history: Vec<f32>,
    indexer: BTreeMap<i64, IndexerState>,
    bytes: usize,
}

impl EngineSnapshot {
    pub fn tokens_cached(&self) -> usize {
        self.pos
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

/// A loaded control vector on the residual stack (`--control-vector` / `--control-vector-scaled`).
/// `dir` is `n_layers * n_embd`, `s` is `n_layers`; `mode` 0 = project (unit direction, norm as s),
/// 1 = add.
#[derive(Clone)]
pub struct ControlVector {
    pub dir: Vec<f32>,
    pub s: Vec<f32>,
    pub mode: i32,
    pub first: i64,
    pub last: i64,
}

// ============================================================ expert residency cache ============

struct SlotEntry {
    key: (i64, i64),
    last: u64,
}

struct ExpertCache<'a> {
    experts: ExpertsView<'a>,
    vram: DeviceBuffer,
    slot_bytes: usize,
    slots: Vec<Option<SlotEntry>>,
    map: HashMap<(i64, i64), usize>,
    tick: u64,
    ram_budget: usize,
    ram_bytes: usize,
    ram: HashMap<(i64, i64), Vec<u8>>,
    ram_order: VecDeque<(i64, i64)>,
    stats: CudaStats,
}

impl<'a> ExpertCache<'a> {
    fn new(device: Device, experts: ExpertsView<'a>, vram_budget: usize, ram_budget: usize) -> Result<Self, String> {
        let max_blob = experts.layout.max_blob() as usize;
        if max_blob == 0 {
            return Err("expert cache: layout has zero-sized expert blobs".into());
        }
        let slot_bytes = max_blob.div_ceil(256) * 256;
        let max_slots = (vram_budget / slot_bytes).max(1);
        let vram = device
            .alloc(slot_bytes * max_slots)
            .map_err(|e| format!("expert cache VRAM allocation ({} slots x {slot_bytes} B): {e}", max_slots))?;
        let slots = (0..max_slots).map(|_| None).collect();
        Ok(Self {
            experts,
            vram,
            slot_bytes,
            slots,
            map: HashMap::new(),
            tick: 0,
            ram_budget,
            ram_bytes: 0,
            ram: HashMap::new(),
            ram_order: VecDeque::new(),
            stats: CudaStats::default(),
        })
    }

    fn ensure(&mut self, layer: i64, expert: i64) -> Result<(u64, Nvfp4Tail), String> {
        let key = (layer, expert);
        self.tick += 1;
        let tick = self.tick;
        let (off, len) = self.experts.expert_span(layer, expert)?;
        if off + len > self.experts.section.len() {
            return Err(format!("experts: layer {layer} expert {expert} lies outside the section"));
        }
        let tail = Nvfp4Tail::read(&self.experts.section[off..off + len]);
        if let Some(&slot) = self.map.get(&key) {
            if let Some(entry) = self.slots[slot].as_mut() {
                entry.last = tick;
            }
            self.stats.vram_hits += 1;
            return Ok((self.vram.ptr() + (slot * self.slot_bytes) as u64, tail));
        }
        let (slot, _evicted) = if let Some(s) = self.slots.iter().position(|x| x.is_none()) {
            (s, None)
        } else {
            let (s, _) = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, x)| x.as_ref().map(|e| (i, e.last)))
                .min_by_key(|&(_, last)| last)
                .ok_or_else(|| "expert cache: no slots".to_string())?;
            let old = self.slots[s].as_ref().unwrap().key;
            self.map.remove(&old);
            (s, Some(old))
        };
        if let Some(v) = self.ram.get(&key) {
            self.vram.copy_from_bytes_at(slot * self.slot_bytes, v)?;
            self.stats.ram_hits += 1;
        } else {
            let blob = &self.experts.section[off..off + len];
            self.vram.copy_from_bytes_at(slot * self.slot_bytes, blob)?;
            self.stats.ssd_reads += 1;
            if self.ram_budget > 0 && self.ram_bytes + len <= self.ram_budget {
                self.ram.insert(key, blob.to_vec());
                self.ram_order.push_back(key);
                self.ram_bytes += len;
                while self.ram_bytes > self.ram_budget {
                    let Some(old) = self.ram_order.pop_front() else { break };
                    if let Some(v) = self.ram.remove(&old) {
                        self.ram_bytes -= v.len();
                    }
                }
            }
        }
        self.slots[slot] = Some(SlotEntry { key, last: tick });
        self.map.insert(key, slot);
        self.stats.expert_loads += 1;
        Ok((self.vram.ptr() + (slot * self.slot_bytes) as u64, tail))
    }

    /// Fills free VRAM slots in profile rank order (hottest experts first).
    fn preload_profile(&mut self, pairs: &[(i64, i64)]) -> Result<usize, String> {
        let n_slots = self.slots.len();
        let mut tick = (n_slots + 1) as u64;
        let mut loaded = 0usize;
        for slot in 0..n_slots.min(pairs.len()) {
            let (layer, expert) = pairs[slot];
            if layer < 0 || expert < 0 { continue; }
            let key = (layer, expert);
            if self.map.contains_key(&key) { continue; }
            let (off, len) = self.experts.expert_span(layer, expert)?;
            if off + len > self.experts.section.len() || len > self.slot_bytes { continue; }
            self.vram
                .copy_from_bytes_at(slot * self.slot_bytes, &self.experts.section[off..off + len])
                .map_err(|e| format!("expert preload {key:?}: {e}"))?;
            tick -= 1;
            self.slots[slot] = Some(SlotEntry { key, last: tick });
            self.map.insert(key, slot);
            loaded += 1;
        }
        Ok(loaded)
    }

    /// Warms the layer's selected experts into VRAM before their projections run.
    fn prefetch(&mut self, layer: i64, experts: &[i64]) -> Result<(), String> {
        for &e in experts {
            let _ = self.ensure(layer, e)?;
        }
        Ok(())
    }
}

// ============================================================ GPU weight references ==============

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MatKind {
    I8,
    Fp8,
    F32,
    Bf16,
    F16,
}

#[derive(Clone, Copy, Debug)]
struct GpuWeight {
    kind: MatKind,
    rows: usize,
    cols: usize,
    ptr: u64,
    scales: u64,
}

// ============================================================ indexer host state ================

#[derive(Clone)]
struct IndexerState {
    tail: Vec<f32>,
    dead: Vec<f32>,
    pooled: Vec<f32>,
    rows: usize,
    n_bid: usize,
}

impl IndexerState {
    fn new(idx_dim: usize, idx_block: usize, max_context: usize) -> Self {
        let rows = max_context / idx_block + 3;
        Self {
            tail: vec![0.0; (idx_block.saturating_sub(1)) * idx_dim],
            dead: vec![0.0; idx_dim],
            pooled: vec![0.0; rows * idx_dim],
            rows,
            n_bid: 0,
        }
    }
}

// ============================================================ host math helpers ===============

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn rms_scale(row: &[f32], eps: f32) -> f32 {
    1.0 / (row.iter().map(|v| v * v).sum::<f32>() / row.len().max(1) as f32 + eps).sqrt()
}

fn rms_norm_host(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
    let s = rms_scale(x, eps);
    x.iter().zip(gamma).map(|(&v, &g)| v * s * g).collect()
}

fn rope_neox_host(x: &mut [f32], pos: usize, n_rot: usize, theta: f64) {
    let half = n_rot / 2;
    for i in 0..half {
        let angle = pos as f64 * theta.powf(-2.0 * i as f64 / n_rot as f64);
        let (s, c) = (angle.sin() as f32, angle.cos() as f32);
        let a = x[i];
        let b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

fn ple_consts_from_meta(pw: &PackWeights<'_>) -> Result<Option<PleConsts>, String> {
    let Some(layers) = pw.meta.kv("qwen4exp.ple.layers") else { return Ok(None) };
    let Some(items) = layers.as_array() else { return Ok(None) };
    if items.is_empty() {
        return Ok(None);
    }
    let arr = |key: &str, want: usize| -> Result<Vec<u64>, String> {
        let v = pw
            .meta
            .kv(key)
            .and_then(MetaValue::as_array)
            .ok_or_else(|| format!("PLE metadata missing array {key}"))?;
        if v.len() != want {
            return Err(format!("PLE metadata {key} has {} entries, expected {want}", v.len()));
        }
        let mut out = Vec::with_capacity(want);
        for x in v {
            out.push(x.as_u64().ok_or_else(|| format!("PLE metadata {key} has a non-integer"))?);
        }
        Ok(out)
    };
    let mult = arr("qwen4exp.ple.layer_multipliers", 3)?;
    let vocab = arr("qwen4exp.ple.head_vocab_sizes", 16)?;
    let offsets = arr("qwen4exp.ple.head_offsets", 16)?;
    let eos = pw
        .meta
        .kv_i64("qwen4exp.ple.eos_token_id")
        .unwrap_or(248044) as i32;
    Ok(Some(PleConsts {
        mult: [mult[0], mult[1], mult[2]],
        vocab,
        offsets,
        eos,
    }))
}

// ============================================================ engine ========================

/// A single-session Qwen4-Exp CUDA engine. Dense weights live on the GPU in compressed form;
/// routed NVFP4 experts are resident in a bounded VRAM cache with a RAM tier and SSD fallback.
pub struct Qwen4CudaEngine<'a> {
    pw: PackWeights<'a>,
    geometry: ModelGeometry,
    device: Device,
    program: Program,
    dense_i8: DeviceBuffer,
    hc_fp8: DeviceBuffer,
    dense: DeviceBuffer,
    head: DeviceBuffer,
    base_dense_i8: usize,
    base_hc_fp8: usize,
    base_dense: usize,
    base_head: usize,
    weights: RefCell<HashMap<String, GpuWeight>>,
    host_vectors: RefCell<HashMap<String, Vec<f32>>>,
    x_buf: DeviceBuffer,
    y_buf: DeviceBuffer,
    buf_a: DeviceBuffer,
    buf_b: DeviceBuffer,
    buf_c: DeviceBuffer,
    buf_d: DeviceBuffer,
    pos_buf: DeviceBuffer,
    ids_buf: DeviceBuffer,
    scores_buf: DeviceBuffer,
    kv: BTreeMap<i64, (DeviceBuffer, DeviceBuffer)>,
    indexer_pooled_gpu: BTreeMap<i64, DeviceBuffer>,
    indexer: RefCell<BTreeMap<i64, IndexerState>>,
    gdn_state: BTreeMap<i64, DeviceBuffer>,
    gdn_conv: BTreeMap<i64, DeviceBuffer>,
    ple_history: Option<DeviceBuffer>,
    ple_consts: Option<PleConsts>,
    rope_theta: f64,
    experts: RefCell<ExpertCache<'a>>,
    cvec: Option<ControlVector>,
    cvec_on: bool,
    max_context: usize,
    pos: usize,
    prev: [i32; 2],
    last_routing: RefCell<Vec<(i64, Vec<i32>, Vec<f32>)>>,
    last_r: RefCell<Vec<f32>>,
    last_mixed: RefCell<Vec<f32>>,
    layer_trace: RefCell<Vec<(i64, Vec<f32>)>>,
}

impl<'a> Qwen4CudaEngine<'a> {
    pub fn new(pw: PackWeights<'a>, max_context: usize) -> Result<Self, String> {
        if max_context == 0 {
            return Err("CUDA engine: max_context must be positive".into());
        }
        let geometry = pw.geometry.clone();
        let device = Device::new().map_err(|e| format!("CUDA init: {e}"))?;
        let program = device
            .compile(KERNEL_SRC, "86")
            .map_err(|e| format!("NVRTC Qwen4 kernels: {e}"))?;

        let di8_bytes = pw
            .mf
            .bytes("dense_i8")
            .ok_or_else(|| "CUDA engine requires a dense_i8 section (the one-copy NVFP4 pack)".to_string())?;
        let hc_bytes = pw
            .mf
            .bytes("hc_fp8")
            .ok_or_else(|| "CUDA engine requires an hc_fp8 section".to_string())?;
        let dense_bytes = pw
            .mf
            .bytes("dense")
            .ok_or_else(|| "CUDA engine requires a dense section".to_string())?;
        let head_bytes = pw
            .mf
            .bytes("head_i8")
            .ok_or_else(|| "CUDA engine requires a head_i8 section".to_string())?;
        let base_dense_i8 = di8_bytes.as_ptr() as usize;
        let base_hc_fp8 = hc_bytes.as_ptr() as usize;
        let base_dense = dense_bytes.as_ptr() as usize;
        let base_head = head_bytes.as_ptr() as usize;
        let dense_i8 = device.buffer_from_bytes(di8_bytes).map_err(|e| format!("dense_i8 upload: {e}"))?;
        let hc_fp8 = device.buffer_from_bytes(hc_bytes).map_err(|e| format!("hc_fp8 upload: {e}"))?;
        let dense = device.buffer_from_bytes(dense_bytes).map_err(|e| format!("dense upload: {e}"))?;
        let head = device.buffer_from_bytes(head_bytes).map_err(|e| format!("head_i8 upload: {e}"))?;

        let hc_dim = geometry.hc_dim() as usize;
        let max_cols = [
            geometry.n_embd as usize,
            hc_dim,
            geometry.ssm_value_dim as usize,
            geometry.ssm_conv_channels as usize,
            (geometry.n_head * geometry.head_dim) as usize,
            (geometry.idx_q_heads * geometry.idx_key_dim) as usize,
            geometry.n_ff as usize,
            geometry.hc_lr as usize,
        ]
        .into_iter()
        .max()
        .unwrap_or(8192);
        let out_rows = pw.resolve("output.weight")?.rows;
        let max_rows = out_rows.max(max_cols).max(geometry.ssm_value_dim as usize);
        let x_buf = device.alloc(max_cols * 4).map_err(|e| format!("x scratch: {e}"))?;
        let y_buf = device.alloc(max_rows * 4).map_err(|e| format!("y scratch: {e}"))?;
        let buf_a = device.alloc(max_cols * 4).map_err(|e| format!("buf_a: {e}"))?;
        let buf_b = device.alloc(max_cols * 4).map_err(|e| format!("buf_b: {e}"))?;
        let buf_c = device.alloc(max_cols * 4).map_err(|e| format!("buf_c: {e}"))?;
        let buf_d = device.alloc(max_cols * 4).map_err(|e| format!("buf_d: {e}"))?;
        let pos_buf = device.alloc(4).map_err(|e| format!("pos_buf: {e}"))?;
        let width = (geometry.idx_top_k + geometry.idx_block) as usize;
        let ids_buf = device.alloc(width.max(4) * 4).map_err(|e| format!("ids_buf: {e}"))?;
        let scores_buf = device.alloc(max_context * 4).map_err(|e| format!("scores_buf: {e}"))?;

        let mut kv = BTreeMap::new();
        let mut indexer_pooled_gpu = BTreeMap::new();
        let kv_dim = (geometry.n_head_kv * geometry.head_dim) as usize;
        let idx_dim = geometry.idx_key_dim as usize;
        let idx_block = geometry.idx_block as usize;
        for l in 0..geometry.n_layers {
            if is_qsa_layer(&geometry, l) {
                let bytes = max_context * kv_dim * 4;
                let k = device.alloc(bytes).map_err(|e| format!("KV K layer {l}: {e}"))?;
                let v = device.alloc(bytes).map_err(|e| format!("KV V layer {l}: {e}"))?;
                kv.insert(l, (k, v));
                let rows = max_context / idx_block + 3;
                let pooled = device
                    .alloc(rows * idx_dim * 4)
                    .map_err(|e| format!("indexer pooled layer {l}: {e}"))?;
                indexer_pooled_gpu.insert(l, pooled);
            }
        }
        let mut gdn_state = BTreeMap::new();
        let mut gdn_conv = BTreeMap::new();
        let s = geometry.ssm_state_size as usize;
        let hv = geometry.ssm_v_heads as usize;
        let channels = geometry.ssm_conv_channels as usize;
        let d_conv = geometry.ssm_d_conv as usize;
        for l in 0..geometry.n_layers {
            if !is_qsa_layer(&geometry, l) {
                let state = device.alloc(s * hv * s * 4).map_err(|e| format!("GDN state layer {l}: {e}"))?;
                state.zero().map_err(|e| format!("GDN state zero: {e}"))?;
                let conv = device
                    .alloc(channels * (d_conv - 1) * 4)
                    .map_err(|e| format!("GDN conv layer {l}: {e}"))?;
                conv.zero().map_err(|e| format!("GDN conv zero: {e}"))?;
                gdn_state.insert(l, state);
                gdn_conv.insert(l, conv);
            }
        }
        let ple_consts = ple_consts_from_meta(&pw)?;
        let ple_history = if ple_consts.is_some() {
            let h = device
                .alloc(9 * hc_dim * 4)
                .map_err(|e| format!("PLE history: {e}"))?;
            h.zero().map_err(|e| format!("PLE history zero: {e}"))?;
            Some(h)
        } else {
            None
        };
        let rope_theta = pw.meta.kv_f64("qwen4exp.rope.freq_base").unwrap_or(10_000_000.0);
        let experts_view = pw
            .experts
            .clone()
            .ok_or_else(|| "CUDA engine requires routed experts".to_string())?;
        let (free, _total) = device.mem_info().map_err(|e| format!("mem_info: {e}"))?;
        let env_mb = |k: &str, default: usize| -> usize {
            std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(default)
        };
        let want_vram = env_mb("BASALT_RUST_EXPERT_VRAM_MB", 3072) * 1024 * 1024;
        let reserve = env_mb("BASALT_RUST_VRAM_RESERVE_MB", 512) * 1024 * 1024;
        let vram_budget = want_vram.min(free.saturating_sub(reserve));
        if vram_budget < 16 * 1024 * 1024 {
            return Err(format!(
                "CUDA engine: only {} MiB VRAM free after dense weights; not enough for an expert cache",
                free / 1048576
            ));
        }
        let ram_budget = env_mb("BASALT_RUST_EXPERT_RAM_MB", 0) * 1024 * 1024;
        let mut experts = ExpertCache::new(device.clone(), experts_view, vram_budget, ram_budget)?;
        {
            let nl = experts.experts.layout.layers.len();
            let ne = experts.experts.layout.n_expert.max(0) as usize;
            let prof_name = format!("qwen4exp-{nl}x{ne}.prof");
            let mut cands: Vec<std::path::PathBuf> = Vec::new();
            if let Ok(cwd) = std::env::current_dir() {
                let mut p = cwd;
                loop {
                    cands.push(p.join("data").join("profiles").join(&prof_name));
                    if !p.pop() { break; }
                }
            }
            if let Ok(exe) = std::env::current_exe() {
                let mut p = exe.parent().map(|x| x.to_path_buf());
                while let Some(d) = p {
                    cands.push(d.join("data").join("profiles").join(&prof_name));
                    p = d.parent().map(|x| x.to_path_buf());
                }
            }
            if let Some(pp) = cands.into_iter().find(|x| x.is_file()) {
                if let Ok(raw) = std::fs::read(&pp) {
                    if raw.len() >= 20 {
                        let rd = |o: usize| u32::from_le_bytes([raw[o], raw[o+1], raw[o+2], raw[o+3]]);
                        let pnl = rd(4) as usize; let pne = rd(8) as usize; let n_ranked = rd(16) as usize;
                        if pnl == nl && pne == ne && raw.len() >= 20 + n_ranked * 4 {
                            let mut pairs = Vec::with_capacity(n_ranked);
                            for i in 0..n_ranked {
                                let o = 20 + i * 4;
                                let l = u16::from_le_bytes([raw[o], raw[o+1]]) as i64;
                                let e = u16::from_le_bytes([raw[o+2], raw[o+3]]) as i64;
                                pairs.push((l, e));
                            }
                            let loaded = experts.preload_profile(&pairs)?;
                            if loaded > 0 {
                                eprintln!("qwen4: preloaded {loaded} experts from {}", pp.display());
                            }
                        }
                    }
                }
            }
        }

        Ok(Self {
            pw,
            geometry,
            device,
            program,
            dense_i8,
            hc_fp8,
            dense,
            head,
            base_dense_i8,
            base_hc_fp8,
            base_dense,
            base_head,
            weights: RefCell::new(HashMap::new()),
            host_vectors: RefCell::new(HashMap::new()),
            x_buf,
            y_buf,
            buf_a,
            buf_b,
            buf_c,
            buf_d,
            pos_buf,
            ids_buf,
            scores_buf,
            kv,
            indexer_pooled_gpu,
            indexer: RefCell::new(BTreeMap::new()),
            gdn_state,
            gdn_conv,
            ple_history,
            ple_consts,
            rope_theta,
            experts: RefCell::new(experts),
            cvec: None,
            cvec_on: false,
            max_context,
            pos: 0,
            prev: [-1, -1],
            last_routing: RefCell::new(Vec::new()),
            last_r: RefCell::new(Vec::new()),
            last_mixed: RefCell::new(Vec::new()),
            layer_trace: RefCell::new(Vec::new()),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn geometry(&self) -> &ModelGeometry {
        &self.geometry
    }

    pub fn stats(&self) -> CudaStats {
        self.experts.borrow().stats
    }

    /// Routed expert ids and weights of the most recent token, per MoE layer.
    pub fn last_routing(&self) -> Vec<(i64, Vec<i32>, Vec<f32>)> {
        self.last_routing.borrow().clone()
    }

    /// Final residual stack and the final hyper-connection mixed vector of the most recent token.
    pub fn last_dumps(&self) -> (Vec<f32>, Vec<f32>) {
        (self.last_r.borrow().clone(), self.last_mixed.borrow().clone())
    }

    /// Residual stack after each layer of the most recent token (debugging / CPU-reference parity).
    pub fn last_layer_trace(&self) -> Vec<(i64, Vec<f32>)> {
        self.layer_trace.borrow().clone()
    }

    /// Copies the current conversation state for a prompt/conversation-cache entry.
    pub fn snapshot(&self) -> Result<EngineSnapshot, String> {
        let s = self.geometry.ssm_state_size as usize;
        let hv = self.geometry.ssm_v_heads as usize;
        let channels = self.geometry.ssm_conv_channels as usize;
        let d_conv = self.geometry.ssm_d_conv as usize;
        let d = self.geometry.hc_dim() as usize;
        let kv_dim = (self.geometry.n_head_kv * self.geometry.head_dim) as usize;
        let mut gdn_state = Vec::new();
        for (l, b) in &self.gdn_state {
            gdn_state.push((*l, b.to_vec_f32(s * hv * s)?));
        }
        let mut gdn_conv = Vec::new();
        for (l, b) in &self.gdn_conv {
            gdn_conv.push((*l, b.to_vec_f32(channels * (d_conv - 1))?));
        }
        let kv_len = self.pos * kv_dim;
        let mut kv = Vec::new();
        for (l, (k, v)) in &self.kv {
            let kk = if kv_len == 0 { Vec::new() } else { k.to_vec_f32(kv_len)? };
            let vv = if kv_len == 0 { Vec::new() } else { v.to_vec_f32(kv_len)? };
            kv.push((*l, kk, vv));
        }
        let ple_history = match &self.ple_history {
            Some(h) => h.to_vec_f32(9 * d)?,
            None => Vec::new(),
        };
        let indexer = self.indexer.borrow().clone();
        let mut bytes = 0usize;
        for (_, v) in &gdn_state {
            bytes += v.len() * 4;
        }
        for (_, v) in &gdn_conv {
            bytes += v.len() * 4;
        }
        for (_, k, v) in &kv {
            bytes += (k.len() + v.len()) * 4;
        }
        bytes += ple_history.len() * 4;
        for st in indexer.values() {
            bytes += (st.tail.len() + st.dead.len() + st.pooled.len()) * 4;
        }
        Ok(EngineSnapshot {
            pos: self.pos,
            prev: self.prev,
            gdn_state,
            gdn_conv,
            kv,
            ple_history,
            indexer,
            bytes,
        })
    }

    /// Restores a snapshot captured by [`Self::snapshot`] into this engine.
    pub fn restore(&mut self, snap: &EngineSnapshot) -> Result<(), String> {
        if snap.pos > self.max_context {
            return Err(format!("snapshot position {} exceeds max_context {}", snap.pos, self.max_context));
        }
        let s = self.geometry.ssm_state_size as usize;
        let hv = self.geometry.ssm_v_heads as usize;
        let channels = self.geometry.ssm_conv_channels as usize;
        let d_conv = self.geometry.ssm_d_conv as usize;
        let d = self.geometry.hc_dim() as usize;
        let kv_dim = (self.geometry.n_head_kv * self.geometry.head_dim) as usize;
        for (l, vals) in &snap.gdn_state {
            if vals.len() != s * hv * s {
                return Err("snapshot GDN state has the wrong size".into());
            }
            let b = self.gdn_state.get(l).ok_or_else(|| format!("snapshot has GDN state for unknown layer {l}"))?;
            b.copy_from_f32_at(0, vals)?;
        }
        for (l, vals) in &snap.gdn_conv {
            if vals.len() != channels * (d_conv - 1) {
                return Err("snapshot GDN conv state has the wrong size".into());
            }
            let b = self.gdn_conv.get(l).ok_or_else(|| format!("snapshot has GDN conv for unknown layer {l}"))?;
            b.copy_from_f32_at(0, vals)?;
        }
        let kv_len = snap.pos * kv_dim;
        for (l, kk, vv) in &snap.kv {
            if kk.len() != kv_len || vv.len() != kv_len {
                return Err("snapshot KV cache has the wrong size".into());
            }
            let (k, v) = self.kv.get(l).ok_or_else(|| format!("snapshot has KV cache for unknown layer {l}"))?;
            if kv_len > 0 {
                k.copy_from_f32_at(0, kk)?;
                v.copy_from_f32_at(0, vv)?;
            }
        }
        if let Some(h) = &self.ple_history {
            if snap.ple_history.len() == 9 * d {
                h.copy_from_f32_at(0, &snap.ple_history)?;
            } else if !snap.ple_history.is_empty() {
                return Err("snapshot PLE history has the wrong size".into());
            }
        }
        *self.indexer.borrow_mut() = snap.indexer.clone();
        self.pos = snap.pos;
        self.prev = snap.prev;
        self.device.sync()?;
        Ok(())
    }

    /// Installs a control vector built from `--control-vector[-scaled]`; starts disabled until a
    /// request asks for it (`cvec=1`, the serve default).
    pub fn set_control_vector(&mut self, cv: ControlVector) -> Result<(), String> {
        let n = self.geometry.n_embd as usize;
        let l = self.geometry.n_layers as usize;
        if cv.dir.len() != l * n || cv.s.len() != l {
            return Err(format!(
                "control vector tables are {}/{} values, expected {}/{}",
                cv.dir.len(),
                cv.s.len(),
                l * n,
                l
            ));
        }
        if cv.mode != 0 && cv.mode != 1 {
            return Err("control vector mode must be 0 (project) or 1 (add)".into());
        }
        self.cvec = Some(cv);
        self.cvec_on = false;
        Ok(())
    }

    pub fn set_control_vector_enabled(&mut self, on: bool) {
        self.cvec_on = on && self.cvec.is_some();
    }

    pub fn control_vector_active(&self) -> bool {
        self.cvec_on && self.cvec.is_some()
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.pos = 0;
        self.prev = [-1, -1];
        for b in self.gdn_state.values() {
            b.zero()?;
        }
        for b in self.gdn_conv.values() {
            b.zero()?;
        }
        if let Some(h) = &self.ple_history {
            h.zero()?;
        }
        self.indexer.borrow_mut().clear();
        Ok(())
    }

    fn func(&self, name: &str) -> Result<Function, String> {
        self.program.function(name)
    }

    fn gpu_weight(&self, name: &str) -> Result<GpuWeight, String> {
        if let Some(w) = self.weights.borrow().get(name) {
            return Ok(*w);
        }
        let rw = self.pw.resolve(name)?;
        let (kind, ptr, scales) = match rw.storage {
            WeightStorage::RowI8(r) => {
                let (base, buf) = if name == "output.weight" {
                    (self.base_head, &self.head)
                } else {
                    (self.base_dense_i8, &self.dense_i8)
                };
                let code_off = r.codes.as_ptr() as usize - base;
                let scale_off = r.scales.as_ptr() as usize - base;
                (MatKind::I8, buf.ptr() + code_off as u64, buf.ptr() + scale_off as u64)
            }
            WeightStorage::Fp8Row(r) => {
                let code_off = r.codes.as_ptr() as usize - self.base_hc_fp8;
                let scale_off = r.scales.as_ptr() as usize - self.base_hc_fp8;
                (
                    MatKind::Fp8,
                    self.hc_fp8.ptr() + code_off as u64,
                    self.hc_fp8.ptr() + scale_off as u64,
                )
            }
            WeightStorage::DenseF32(data) => {
                let off = data.as_ptr() as usize - self.base_dense;
                (MatKind::F32, self.dense.ptr() + off as u64, 0)
            }
            WeightStorage::DenseBf16(data) => {
                let off = data.as_ptr() as usize - self.base_dense;
                (MatKind::Bf16, self.dense.ptr() + off as u64, 0)
            }
            WeightStorage::DenseF16(data) => {
                let off = data.as_ptr() as usize - self.base_dense;
                (MatKind::F16, self.dense.ptr() + off as u64, 0)
            }
            _ => {
                return Err(format!(
                    "CUDA engine: tensor '{name}' has no GPU-supported storage form in this pack"
                ));
            }
        };
        let w = GpuWeight { kind, rows: rw.rows, cols: rw.cols, ptr, scales };
        self.weights.borrow_mut().insert(name.to_string(), w);
        Ok(w)
    }

    fn host_vec(&self, name: &str) -> Result<Vec<f32>, String> {
        if let Some(v) = self.host_vectors.borrow().get(name) {
            return Ok(v.clone());
        }
        let w = self.pw.resolve(name)?;
        let v = w.decode()?;
        self.host_vectors.borrow_mut().insert(name.to_string(), v.clone());
        Ok(v)
    }

    fn launch_matvec_to(&self, w: &GpuWeight, x_ptr: u64, y_ptr: u64) -> Result<(), String> {
        let fname = match w.kind {
            MatKind::I8 => "matvec_i8",
            MatKind::Fp8 => "matvec_fp8",
            MatKind::Bf16 => "matvec_bf16",
            MatKind::F32 => "matvec_f32",
            MatKind::F16 => return Err("CUDA engine: F16 matrix has no matvec kernel".into()),
        };
        let f = self.func(fname)?;
        let args: Vec<Arg> = match w.kind {
            MatKind::I8 | MatKind::Fp8 => vec![
                Arg::Ptr(w.ptr),
                Arg::Ptr(w.scales),
                Arg::Ptr(x_ptr),
                Arg::Ptr(y_ptr),
                Arg::I32(w.rows as i32),
                Arg::I32(w.cols as i32),
            ],
            _ => vec![
                Arg::Ptr(w.ptr),
                Arg::Ptr(x_ptr),
                Arg::Ptr(y_ptr),
                Arg::I32(w.rows as i32),
                Arg::I32(w.cols as i32),
            ],
        };
        self.device
            .launch(f, (w.rows as u32, 1, 1), (128, 1, 1), &args)
            .map_err(|e| format!("matvec {fname} ({}x{}): {e}", w.rows, w.cols))
    }

    fn matvec_host(&self, name: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        let w = self.gpu_weight(name)?;
        if x.len() != w.cols {
            return Err(format!("CUDA matvec '{name}': input {} != cols {}", x.len(), w.cols));
        }
        self.x_buf.copy_from_f32(x)?;
        self.launch_matvec_to(&w, self.x_buf.ptr(), self.y_buf.ptr())?;
        self.device.sync()?;
        self.y_buf.to_vec_f32(w.rows).map_err(|e| format!("matvec '{name}' download: {e}"))
    }

    fn matvec_nvfp4_host(
        &self,
        blob_ptr: u64,
        x: &[f32],
        rows: usize,
        cols: usize,
        block_offset: usize,
        tail_scale: f32,
    ) -> Result<Vec<f32>, String> {
        let blocks_per_row = cols / 64;
        self.x_buf.copy_from_f32(x)?;
        let f = self.func("matvec_nvfp4")?;
        self.device
            .launch(
                f,
                (rows as u32, 1, 1),
                (128, 1, 1),
                &[
                    Arg::Ptr(blob_ptr),
                    Arg::Ptr(self.x_buf.ptr()),
                    Arg::Ptr(self.y_buf.ptr()),
                    Arg::I32(rows as i32),
                    Arg::I32(cols as i32),
                    Arg::I32(blocks_per_row as i32),
                    Arg::I32(block_offset as i32),
                    Arg::F32(tail_scale),
                ],
            )
            .map_err(|e| format!("matvec_nvfp4 {rows}x{cols}: {e}"))?;
        self.device.sync()?;
        self.y_buf.to_vec_f32(rows)
    }

    fn rms_norm_gpu(
        &self,
        x: &DeviceBuffer,
        gamma_ptr: u64,
        y: &DeviceBuffer,
        rows: usize,
        cols: usize,
        gamma_per_row: bool,
    ) -> Result<(), String> {
        let f = self.func("rms_norm_weighted")?;
        self.device
            .launch(
                f,
                (rows as u32, 1, 1),
                (128, 1, 1),
                &[
                    Arg::Ptr(x.ptr()),
                    Arg::Ptr(gamma_ptr),
                    Arg::Ptr(y.ptr()),
                    Arg::I32(rows as i32),
                    Arg::I32(cols as i32),
                    Arg::I32(gamma_per_row as i32),
                    Arg::F32(EPS),
                ],
            )
            .map_err(|e| format!("rms_norm_weighted: {e}"))
    }

    fn hc_read(&self, r: &[f32], layer: i64, prefix: &str, with_inject: bool) -> Result<(Vec<f32>, Vec<f32>), String> {
        let n = self.geometry.n_embd as usize;
        let hc = self.geometry.hc as usize;
        let lr = self.geometry.hc_lr as usize;
        let name = |suffix: &str| {
            if layer < 0 {
                format!("{prefix}_{suffix}")
            } else {
                format!("blk.{layer}.{prefix}_{suffix}")
            }
        };
        let w_norm = self.gpu_weight(&name("norm.weight"))?;
        let w_down = self.gpu_weight(&name("down.weight"))?;
        let w_up = self.gpu_weight(&name("up.weight"))?;
        self.buf_a.copy_from_f32(r)?;
        self.rms_norm_gpu(&self.buf_a, w_norm.ptr, &self.buf_b, hc, n, true)?;
        // down: [lr][D] -> lo_raw
        self.launch_matvec_to(&w_down, self.buf_b.ptr(), self.y_buf.ptr())?;
        self.device.sync()?;
        let lo_raw = self.y_buf.to_vec_f32(lr)?;
        let lo: Vec<f32> = lo_raw.iter().map(|&v| silu(v / hc as f32)).collect();
        self.buf_c.copy_from_f32(&lo)?;
        let mut inject = vec![0f32; hc];
        if with_inject {
            let wi = self.gpu_weight(&name("inject.weight"))?;
            self.launch_matvec_to(&wi, self.buf_b.ptr(), self.y_buf.ptr())?;
            self.device.sync()?;
            inject = self.y_buf.to_vec_f32(hc)?;
        }
        // up: [D][lr] -> y_buf[D]
        self.launch_matvec_to(&w_up, self.buf_c.ptr(), self.y_buf.ptr())?;
        let f = self.func("hc_mix")?;
        self.device
            .launch(
                f,
                ((n as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                &[
                    Arg::Ptr(self.buf_b.ptr()),
                    Arg::Ptr(self.y_buf.ptr()),
                    Arg::Ptr(self.buf_d.ptr()),
                    Arg::I32(n as i32),
                    Arg::I32(hc as i32),
                ],
            )
            .map_err(|e| format!("hc_mix: {e}"))?;
        self.device.sync()?;
        let mixed = self.buf_d.to_vec_f32(n)?;
        Ok((mixed, inject))
    }

    fn hc_write(&self, r: &mut [f32], bo: &[f32], inject: &[f32]) -> Result<(), String> {
        let n = self.geometry.n_embd as usize;
        let hc = self.geometry.hc as usize;
        let d = hc * n;
        self.buf_a.copy_from_f32(r)?;
        self.buf_b.copy_from_f32(bo)?;
        self.buf_c.copy_from_f32(inject)?;
        let f = self.func("hc_write")?;
        self.device
            .launch(
                f,
                ((n as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                &[
                    Arg::Ptr(self.buf_a.ptr()),
                    Arg::Ptr(self.buf_b.ptr()),
                    Arg::Ptr(self.buf_c.ptr()),
                    Arg::I32(hc as i32),
                    Arg::I32(n as i32),
                ],
            )
            .map_err(|e| format!("hc_write: {e}"))?;
        self.device.sync()?;
        let out = self.buf_a.to_vec_f32(d)?;
        r.copy_from_slice(&out);
        Ok(())
    }

    fn gdn_forward(&self, layer: i64, x: &[f32]) -> Result<Vec<f32>, String> {
        let n = self.geometry.n_embd as usize;
        let s = self.geometry.ssm_state_size as usize;
        let hk = self.geometry.ssm_k_heads as usize;
        let hv = self.geometry.ssm_v_heads as usize;
        let c = self.geometry.ssm_conv_channels as usize;
        let d_conv = self.geometry.ssm_d_conv as usize;
        let vdim = self.geometry.ssm_value_dim as usize;
        let qk = s * hk;
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        let qkv = self.matvec_host(&name("attn_qkv.weight"), x)?;
        self.buf_a.copy_from_f32(&qkv)?;
        let w_conv = self.gpu_weight(&name("ssm_conv1d.weight"))?;
        let conv_state = self
            .gdn_conv
            .get(&layer)
            .ok_or_else(|| format!("GDN conv state missing for layer {layer}"))?;
        let f = self.func("gdn_conv")?;
        self.device
            .launch(
                f,
                ((c as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                &[
                    Arg::Ptr(self.buf_a.ptr()),
                    Arg::Ptr(w_conv.ptr),
                    Arg::Ptr(conv_state.ptr()),
                    Arg::Ptr(self.buf_b.ptr()),
                    Arg::I32(c as i32),
                    Arg::I32(d_conv as i32),
                ],
            )
            .map_err(|e| format!("gdn_conv: {e}"))?;
        let f = self.func("l2_norm_rows")?;
        self.device
            .launch(
                f,
                ((2 * hk) as u32, 1, 1),
                (128, 1, 1),
                &[Arg::Ptr(self.buf_b.ptr()), Arg::I32((2 * hk) as i32), Arg::I32(s as i32), Arg::F32(EPS)],
            )
            .map_err(|e| format!("gdn l2_norm: {e}"))?;

        let alpha_logits = self.matvec_host(&name("ssm_alpha.weight"), x)?;
        let beta_logits = self.matvec_host(&name("ssm_beta.weight"), x)?;
        let dt = self.host_vec(&name("ssm_dt.bias"))?;
        let ssm_a = self.host_vec(&name("ssm_a"))?;
        let mut gate = vec![0f32; hv];
        let mut beta = vec![0f32; hv];
        for h in 0..hv {
            gate[h] = softplus(alpha_logits[h] + dt[h]) * ssm_a[h];
            beta[h] = sigmoid(beta_logits[h]);
        }
        let z = self.matvec_host(&name("attn_gate.weight"), x)?;
        self.buf_c.copy_from_f32(&z)?;
        self.buf_a.copy_from_f32(&gate)?;
        self.buf_d.copy_from_f32(&beta)?;
        let gamma = self.gpu_weight(&name("ssm_norm.weight"))?;
        let state = self
            .gdn_state
            .get(&layer)
            .ok_or_else(|| format!("GDN state missing for layer {layer}"))?;
        let f = self.func("gdn_step")?;
        self.device
            .launch(
                f,
                (hv as u32, 1, 1),
                (s as u32, 1, 1),
                &[
                    Arg::Ptr(state.ptr()),
                    Arg::Ptr(self.buf_b.ptr()),
                    Arg::Ptr(self.buf_b.ptr() + (qk * 4) as u64),
                    Arg::Ptr(self.buf_b.ptr() + (2 * qk * 4) as u64),
                    Arg::Ptr(self.buf_a.ptr()),
                    Arg::Ptr(self.buf_d.ptr()),
                    Arg::Ptr(self.buf_c.ptr()),
                    Arg::Ptr(gamma.ptr),
                    Arg::Ptr(self.y_buf.ptr()),
                    Arg::I32(s as i32),
                    Arg::I32(hk as i32),
                    Arg::I32(hv as i32),
                    Arg::F32(EPS),
                ],
            )
            .map_err(|e| format!("gdn_step: {e}"))?;
        self.device.sync()?;
        let y = self.y_buf.to_vec_f32(vdim)?;
        let out = self.matvec_host(&name("ssm_out.weight"), &y)?;
        let _ = n;
        Ok(out)
    }

    fn indexer_append(
        &self,
        layer: i64,
        pos: usize,
        raw_key: &[f32],
        w_k_norm: &[f32],
    ) -> Result<(), String> {
        let dim = self.geometry.idx_key_dim as usize;
        let r = self.geometry.idx_block as usize;
        let max_context = self.max_context;
        let mut map = self.indexer.borrow_mut();
        let st = map
            .entry(layer)
            .or_insert_with(|| IndexerState::new(dim, r, max_context));
        let slot = pos % r;
        if slot < r - 1 {
            st.tail[slot * dim..(slot + 1) * dim].copy_from_slice(raw_key);
        }
        if pos == 0 {
            let mut dead = rms_norm_host(raw_key, w_k_norm, EPS);
            // At position 0 the rotation is the identity.
            rope_neox_host(&mut dead, 0, self.geometry.n_rot as usize, self.rope_theta);
            st.dead = dead.clone();
            st.pooled[..dim].copy_from_slice(&dead);
        }
        if slot == r - 1 {
            let b = pos / r;
            let mut mean = vec![0f64; dim];
            for j in 0..r - 1 {
                for d in 0..dim {
                    mean[d] += st.tail[j * dim + d] as f64;
                }
            }
            for d in 0..dim {
                mean[d] += raw_key[d] as f64;
                mean[d] /= r as f64;
            }
            let mean32: Vec<f32> = mean.iter().map(|&v| v as f32).collect();
            let mut row = rms_norm_host(&mean32, w_k_norm, EPS);
            rope_neox_host(&mut row, b * r, self.geometry.n_rot as usize, self.rope_theta);
            st.pooled[b * dim..(b + 1) * dim].copy_from_slice(&row);
            st.pooled[(b + 1) * dim..(b + 2) * dim].copy_from_slice(&st.dead);
            st.n_bid = b + 1;
        } else {
            st.n_bid = pos / r;
            st.pooled[st.n_bid * dim..(st.n_bid + 1) * dim].copy_from_slice(&st.dead);
        }
        if st.rows < st.n_bid + 1 {
            return Err("indexer pooled rows capacity exceeded".into());
        }
        Ok(())
    }

    fn qsa_forward(&self, layer: i64, x: &[f32]) -> Result<Vec<f32>, String> {
        let n = self.geometry.n_embd as usize;
        let nh = self.geometry.n_head as usize;
        let nkv = self.geometry.n_head_kv as usize;
        let hd = self.geometry.head_dim as usize;
        let nrot = self.geometry.n_rot as usize;
        let kv_dim = nkv * hd;
        let pos = self.pos;
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");

        let q_full = self.matvec_host(&name("attn_q.weight"), x)?;
        let k_raw = self.matvec_host(&name("attn_k.weight"), x)?;
        let v_raw = self.matvec_host(&name("attn_v.weight"), x)?;
        let mut q_rows = vec![0f32; nh * hd];
        let mut gate = vec![0f32; nh * hd];
        for h in 0..nh {
            let base = h * 2 * hd;
            q_rows[h * hd..(h + 1) * hd].copy_from_slice(&q_full[base..base + hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&q_full[base + hd..base + 2 * hd]);
        }
        // Q norm + RoPE on the GPU.
        self.buf_a.copy_from_f32(&q_rows)?;
        let q_norm = self.gpu_weight(&name("attn_q_norm.weight"))?;
        self.rms_norm_gpu(&self.buf_a, q_norm.ptr, &self.buf_c, nh, hd, false)?;
        let pos_bytes = (pos as i32).to_ne_bytes();
        self.pos_buf.copy_from_bytes(&pos_bytes)?;
        let f = self.func("rope_neox_rows")?;
        self.device
            .launch(
                f,
                (nh as u32, 1, 1),
                ((nrot / 2).max(1) as u32, 1, 1),
                &[
                    Arg::Ptr(self.buf_c.ptr()),
                    Arg::Ptr(self.pos_buf.ptr()),
                    Arg::Ptr(0),
                    Arg::I32(nh as i32),
                    Arg::I32(hd as i32),
                    Arg::I32(nrot as i32),
                    Arg::F32(self.rope_theta as f32),
                ],
            )
            .map_err(|e| format!("rope q: {e}"))?;
        self.device.sync()?;
        let q = self.buf_c.to_vec_f32(nh * hd)?;

        // K norm + RoPE on the GPU.
        self.buf_a.copy_from_f32(&k_raw)?;
        let k_norm = self.gpu_weight(&name("attn_k_norm.weight"))?;
        self.rms_norm_gpu(&self.buf_a, k_norm.ptr, &self.buf_c, nkv, hd, false)?;
        self.device
            .launch(
                f,
                (nkv as u32, 1, 1),
                ((nrot / 2).max(1) as u32, 1, 1),
                &[
                    Arg::Ptr(self.buf_c.ptr()),
                    Arg::Ptr(self.pos_buf.ptr()),
                    Arg::Ptr(0),
                    Arg::I32(nkv as i32),
                    Arg::I32(hd as i32),
                    Arg::I32(nrot as i32),
                    Arg::F32(self.rope_theta as f32),
                ],
            )
            .map_err(|e| format!("rope k: {e}"))?;
        self.device.sync()?;
        let k = self.buf_c.to_vec_f32(kv_dim)?;

        // Append K/V to this layer's GPU cache.
        let cells = pos;
        let (kcache, vcache) = self
            .kv
            .get(&layer)
            .ok_or_else(|| format!("QSA KV cache missing for layer {layer}"))?;
        self.buf_a.copy_from_f32(&k)?;
        self.buf_b.copy_from_f32(&v_raw)?;
        let f = self.func("kv_append")?;
        self.device
            .launch(
                f,
                ((kv_dim as u32).div_ceil(128), 1, 1),
                (128, 1, 1),
                &[
                    Arg::Ptr(self.buf_a.ptr()),
                    Arg::Ptr(self.buf_b.ptr()),
                    Arg::Ptr(kcache.ptr()),
                    Arg::Ptr(vcache.ptr()),
                    Arg::I32((cells * kv_dim) as i32),
                    Arg::I32(kv_dim as i32),
                ],
            )
            .map_err(|e| format!("kv_append: {e}"))?;

        // Indexer projections and pooled-key update.
        let idx_dim = self.geometry.idx_key_dim as usize;
        let idx_q_heads = self.geometry.idx_q_heads as usize;
        let idx_block = self.geometry.idx_block as usize;
        let raw_idx_k = self.matvec_host(&name("indexer.k_proj.weight"), x)?;
        let raw_idx_q = self.matvec_host(&name("indexer.q_proj.weight"), x)?;
        let w_kn = self.host_vec(&name("indexer.k_norm.weight"))?;
        let w_qn = self.host_vec(&name("indexer.q_norm.weight"))?;
        self.indexer_append(layer, pos, &raw_idx_k, &w_kn)?;
        let mut q_idx = vec![0f32; idx_q_heads * idx_dim];
        for h in 0..idx_q_heads {
            let row = &raw_idx_q[h * idx_dim..(h + 1) * idx_dim];
            let mut qr = rms_norm_host(row, &w_qn, EPS);
            rope_neox_host(&mut qr, pos, nrot, self.rope_theta);
            q_idx[h * idx_dim..(h + 1) * idx_dim].copy_from_slice(&qr);
        }

        let n_cells = cells + 1;
        let width = (self.geometry.idx_top_k + self.geometry.idx_block - 1) as usize;
        let (n_ids, ids_opt) = if n_cells <= width {
            (n_cells, None)
        } else {
            let st = self.indexer.borrow();
            let st = st.get(&layer).ok_or_else(|| "indexer state missing".to_string())?;
            let rows = st.n_bid + 1;
            let pooled_bytes = rows * idx_dim * 4;
            let pooled_slice = unsafe {
                std::slice::from_raw_parts(st.pooled.as_ptr() as *const u8, pooled_bytes)
            };
            let pooled_gpu = self
                .indexer_pooled_gpu
                .get(&layer)
                .ok_or_else(|| format!("indexer pooled buffer missing for layer {layer}"))?;
            pooled_gpu.copy_from_bytes_at(0, pooled_slice)?;
            self.buf_b.copy_from_f32(&q_idx)?;
            let f = self.func("qsa_index_scores")?;
            self.device
                .launch(
                    f,
                    ((n_cells as u32).div_ceil(128), 1, 1),
                    (128, 1, 1),
                    &[
                        Arg::Ptr(pooled_gpu.ptr()),
                        Arg::Ptr(self.buf_b.ptr()),
                        Arg::Ptr(self.scores_buf.ptr()),
                        Arg::I32(n_cells as i32),
                        Arg::I32(st.n_bid as i32),
                        Arg::I32(idx_dim as i32),
                        Arg::I32(idx_block as i32),
                        Arg::I32(idx_q_heads as i32),
                    ],
                )
                .map_err(|e| format!("qsa_index_scores: {e}"))?;
            self.device.sync()?;
            let scores = self.scores_buf.to_vec_f32(n_cells)?;
            let mut order: Vec<usize> = (0..n_cells).collect();
            order.sort_by(|&a, &b| {
                scores[b]
                    .partial_cmp(&scores[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            order.truncate(width);
            order.sort_unstable();
            let ids: Vec<i32> = order.iter().map(|&v| v as i32).collect();
            let id_bytes = unsafe {
                std::slice::from_raw_parts(ids.as_ptr() as *const u8, ids.len() * 4)
            };
            self.ids_buf.copy_from_bytes_at(0, id_bytes)?;
            (ids.len(), Some(ids))
        };

        self.buf_a.copy_from_f32(&q)?;
        self.buf_b.copy_from_f32(&gate)?;
        let ids_ptr = if ids_opt.is_some() { self.ids_buf.ptr() } else { 0 };
        let f = self.func("qsa_attention")?;
        self.device
            .launch(
                f,
                (nh as u32, 1, 1),
                (128, 1, 1),
                &[
                    Arg::Ptr(self.buf_a.ptr()),
                    Arg::Ptr(kcache.ptr()),
                    Arg::Ptr(vcache.ptr()),
                    Arg::Ptr(self.buf_b.ptr()),
                    Arg::Ptr(ids_ptr),
                    Arg::I32(n_cells as i32),
                    Arg::I32(n_ids as i32),
                    Arg::Ptr(self.buf_c.ptr()),
                    Arg::I32(nh as i32),
                    Arg::I32(nkv as i32),
                    Arg::I32(hd as i32),
                    Arg::F32(1.0 / (hd as f32).sqrt()),
                ],
            )
            .map_err(|e| format!("qsa_attention: {e}"))?;
        self.device.sync()?;
        let attn = self.buf_c.to_vec_f32(nh * hd)?;
        let _ = n;
        let out = self.matvec_host(&name("attn_output.weight"), &attn)?;
        Ok(out)
    }

    fn moe_forward(&self, layer: i64, x: &[f32]) -> Result<Vec<f32>, String> {
        let n = self.geometry.n_embd as usize;
        let ff = self.geometry.n_ff as usize;
        let ne = self.geometry.n_expert as usize;
        let k = self.geometry.n_expert_used as usize;
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        if self.geometry.dense() {
            let gate = self.matvec_host(&name("ffn_gate.weight"), x)?;
            let up = self.matvec_host(&name("ffn_up.weight"), x)?;
            let h: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
            return self.matvec_host(&name("ffn_down.weight"), &h);
        }
        let router = self.matvec_host(&name("ffn_gate_inp.weight"), x)?;
        let max_logit = router.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = router.iter().map(|v| (*v - max_logit).exp()).collect();
        let sum: f32 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum;
        }
        let mut order: Vec<usize> = (0..ne).collect();
        order.sort_by(|&a, &b| {
            router[b]
                .partial_cmp(&router[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        order.truncate(k);
        let mut weights: Vec<f32> = order.iter().map(|&e| probs[e]).collect();
        if self.geometry.norm_topk {
            let s: f32 = weights.iter().sum();
            if s != 0.0 {
                for w in &mut weights {
                    *w /= s;
                }
            }
        }
        let ids_i64: Vec<i64> = order.iter().map(|&e| e as i64).collect();
        self.last_routing.borrow_mut().push((layer, order.iter().map(|&e| e as i32).collect(), weights.clone()));
        let mut cache = self.experts.borrow_mut();
        cache.prefetch(layer, &ids_i64)?;
        let mut loaded = Vec::with_capacity(k);
        for &e in &ids_i64 {
            let (ptr, tail) = cache.ensure(layer, e)?;
            loaded.push((ptr, tail));
        }
        drop(cache);

        let gate_blocks = ff * (n / 64);
        let mut out = vec![0f32; n];
        for ((ptr, tail), &weight) in loaded.iter().zip(&weights) {
            let g = self.matvec_nvfp4_host(*ptr, x, ff, n, 0, tail.s_gate)?;
            let up_off = gate_blocks * 36;
            let u = self.matvec_nvfp4_host(*ptr, x, ff, n, up_off, tail.s_up)?;
            let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
            let down_off = 2 * gate_blocks * 36;
            let part = self.matvec_nvfp4_host(*ptr, &h, n, ff, down_off, tail.s_down)?;
            for i in 0..n {
                out[i] += weight * part[i];
            }
        }
        // Shared expert added plain, scaled by its scalar sigmoid gate.
        let sg = self.matvec_host(&name("ffn_gate_shexp.weight"), x)?;
        let su = self.matvec_host(&name("ffn_up_shexp.weight"), x)?;
        let sh: Vec<f32> = sg.iter().zip(&su).map(|(&g, &u)| silu(g) * u).collect();
        let shared = self.matvec_host(&name("ffn_down_shexp.weight"), &sh)?;
        let gate_in = self.matvec_host(&name("ffn_gate_inp_shexp.weight"), x)?;
        let scale = sigmoid(gate_in[0]);
        for i in 0..n {
            out[i] += scale * shared[i];
        }
        Ok(out)
    }

    fn ple_apply(&self, layer: i64, token: i32, r: &mut [f32]) -> Result<(), String> {
        let Some(consts) = &self.ple_consts else { return Ok(()) };
        let n = self.geometry.n_embd as usize;
        let hc = self.geometry.hc as usize;
        let d = hc * n;
        let rows = ngram_rows(token, self.prev, consts)?;
        let mut emb = vec![0f32; n];
        self.pw.gguf_rows("per_layer_token_embd.weight", &rows, &mut emb)?;
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        let key = self.matvec_host(&name("ple_key.weight"), &emb)?;
        let value = self.matvec_host(&name("ple_value.weight"), &emb)?;
        self.buf_a.copy_from_f32(&key)?;
        self.buf_b.copy_from_f32(r)?;
        self.x_buf.copy_from_f32(&value)?;
        let norm_key = self.gpu_weight(&name("ple_norm_key.weight"))?;
        let norm_query = self.gpu_weight(&name("ple_norm_query.weight"))?;
        let norm_conv = self.gpu_weight(&name("ple_norm_conv.weight"))?;
        let f = self.func("ple_gate_norm")?;
        self.device
            .launch(
                f,
                (hc as u32, 1, 1),
                (128, 1, 1),
                &[
                    Arg::Ptr(self.buf_a.ptr()),
                    Arg::Ptr(self.buf_b.ptr()),
                    Arg::Ptr(self.x_buf.ptr()),
                    Arg::Ptr(norm_key.ptr),
                    Arg::Ptr(norm_query.ptr),
                    Arg::Ptr(norm_conv.ptr),
                    Arg::Ptr(self.buf_c.ptr()),
                    Arg::Ptr(self.buf_d.ptr()),
                    Arg::I32(n as i32),
                    Arg::F32(EPS),
                ],
            )
            .map_err(|e| format!("ple_gate_norm: {e}"))?;
        let conv_w = self.gpu_weight(&name("ple_conv1d.weight"))?;
        let history = self
            .ple_history
            .as_ref()
            .ok_or_else(|| "PLE history buffer missing".to_string())?;
        let f = self.func("ple_conv")?;
        self.device
            .launch(
                f,
                ((d as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                &[
                    Arg::Ptr(self.buf_d.ptr()),
                    Arg::Ptr(conv_w.ptr),
                    Arg::Ptr(history.ptr()),
                    Arg::Ptr(self.buf_c.ptr()),
                    Arg::Ptr(self.buf_b.ptr()),
                    Arg::I32(d as i32),
                ],
            )
            .map_err(|e| format!("ple_conv: {e}"))?;
        self.device.sync()?;
        let out = self.buf_b.to_vec_f32(d)?;
        r.copy_from_slice(&out);
        Ok(())
    }

    /// Runs one token through the full model and returns the vocab logits.
    pub fn forward_token(&mut self, token: i64) -> Result<Vec<f32>, String> {
        if self.pos >= self.max_context {
            return Err(format!("CUDA engine: position {} reached max_context {}", self.pos, self.max_context));
        }
        let n = self.geometry.n_embd as usize;
        let hc = self.geometry.hc as usize;
        let mut emb = vec![0f32; n];
        self.pw
            .gguf_rows("token_embd.weight", &[token as u32], &mut emb)
            .map_err(|e| format!("token embedding: {e}"))?;
        self.last_routing.borrow_mut().clear();
        self.layer_trace.borrow_mut().clear();
        let mut r = vec![0f32; hc * n];
        for c in 0..hc {
            r[c * n..(c + 1) * n].copy_from_slice(&emb);
        }
        for l in 0..self.geometry.n_layers {
            if self.ple_consts.is_some() && l == self.geometry.ple_layer {
                self.ple_apply(l, token as i32, &mut r)?;
            }
            let (mixed, inject) = self.hc_read(&r, l, "hc_attn", true)?;
            let bo = if is_qsa_layer(&self.geometry, l) {
                self.qsa_forward(l, &mixed)?
            } else {
                self.gdn_forward(l, &mixed)?
            };
            self.hc_write(&mut r, &bo, &inject)?;
            let (mixed, inject) = self.hc_read(&r, l, "hc_ffn", true)?;
            let bo = self.moe_forward(l, &mixed)?;
            self.hc_write(&mut r, &bo, &inject)?;
            if self.cvec_on {
                if let Some(cv) = &self.cvec {
                    let l = l as usize;
                    if l as i64 >= cv.first && l as i64 <= cv.last && cv.s[l] != 0.0 {
                        let n = self.geometry.n_embd as usize;
                        let hc = self.geometry.hc as usize;
                        let v = &cv.dir[l * n..(l + 1) * n];
                        let s = cv.s[l];
                        for c in 0..hc {
                            let row = &mut r[c * n..(c + 1) * n];
                            if cv.mode == 0 {
                                let dot = s * row.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
                                for j in 0..n {
                                    row[j] -= dot * v[j];
                                }
                            } else {
                                for j in 0..n {
                                    row[j] += v[j];
                                }
                            }
                        }
                    }
                }
            }
            self.layer_trace.borrow_mut().push((l, r.clone()));
        }
        let (mixed, _) = self.hc_read(&r, -1, "output_hc", false)?;
        let logits = self.matvec_host("output.weight", &mixed)?;
        *self.last_r.borrow_mut() = r.clone();
        *self.last_mixed.borrow_mut() = mixed.clone();
        self.pos += 1;
        self.prev = [self.prev[1], token as i32];
        Ok(logits)
    }
}
