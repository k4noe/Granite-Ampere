use super::KERNEL_SRC;
use crate::pack::{Gemma4Pack, LayerShape, TensorEntry};
use basalt_container::ExpertsLayout;
use basalt_cuda::{Arg, Device, DeviceBuffer, Function, PinnedBuffer, Program};
use basalt_quant::{f16_to_f32, Nvfp4Tail};
use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone, Copy, Default)]
pub struct CudaStats {
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub ssd_reads: u64,
    pub expert_loads: u64,
}

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
struct GpuMat {
    ptr: u64,
    rows: usize,
    cols: usize,
    scale: f32,
    row_scales: u64,
}

struct LayerKv {
    cap: usize,
    ring: bool,
    kv_dim: usize,
    k: Vec<f32>,
    v: Vec<f32>,
    len: usize,
}

impl LayerKv {
    fn new(shape: &LayerShape, window: usize, _max_context: usize) -> Self {
        let ring = shape.window > 0;
        let cap = if ring { window } else { 0 };
        let kv_dim = shape.n_kv * shape.hd;
        Self {
            cap,
            ring,
            kv_dim,
            k: if ring { vec![0.0; cap * kv_dim] } else { Vec::new() },
            v: if ring { vec![0.0; cap * kv_dim] } else { Vec::new() },
            len: 0,
        }
    }

    fn ensure(&mut self, pos: usize, kdim: usize) {
        if self.ring {
            return;
        }
        let need = (pos + 1) * kdim;
        if self.k.len() < need {
            self.k.resize(need, 0.0);
            self.v.resize(need, 0.0);
        }
    }

    fn cell(&self, pos: usize) -> usize {
        if self.ring {
            pos % self.cap
        } else {
            pos
        }
    }

    fn write(&mut self, pos: usize, k: &[f32], v: &[f32]) {
        let kdim = k.len();
        self.ensure(pos, kdim);
        let c = self.cell(pos);
        let off = c * kdim;
        self.k[off..off + kdim].copy_from_slice(k);
        self.v[off..off + kdim].copy_from_slice(v);
        self.len = self.len.max(pos + 1);
    }

    fn key(&self, pos: usize, head: usize, hd: usize) -> &[f32] {
        let cell = self.cell(pos);
        let off = cell * self.kv_dim + head * hd;
        &self.k[off..off + hd]
    }

    fn value(&self, pos: usize, head: usize, hd: usize) -> &[f32] {
        let cell = self.cell(pos);
        let off = cell * self.kv_dim + head * hd;
        &self.v[off..off + hd]
    }
}

struct ExpertSlot {
    key: (i64, i64),
    last: u64,
}

pub struct Gemma4CudaEngine {
    pack: Gemma4Pack,
    device: Device,
    program: Program,
    mats: HashMap<String, GpuMat>,
    mat_bufs: Vec<DeviceBuffer>,
    out_row_scales: DeviceBuffer,
    x_buf: DeviceBuffer,
    y_buf: DeviceBuffer,
    h_buf: DeviceBuffer,
    out_buf: DeviceBuffer,
    // host tables
    attn_norms: Vec<Vec<f32>>,
    q_norms: Vec<Vec<f32>>,
    k_norms: Vec<Vec<f32>>,
    post_attn: Vec<Vec<f32>>,
    ffn_norms: Vec<Vec<f32>>,
    post_ffw: Vec<Vec<f32>>,
    post_ffw1: Vec<Vec<f32>>,
    post_ffw2: Vec<Vec<f32>>,
    pre_ffw2: Vec<Vec<f32>>,
    scalars: Vec<f32>,
    routers: Vec<Vec<f32>>,
    layer_scales: Vec<(f32, f32, f32, f32, f32, f32, f32)>,
    output_norm: Vec<f32>,
    embed_scale: f32,
    softcap: f32,
    kv: Vec<LayerKv>,
    // expert cache
    expert_vram: DeviceBuffer,
    expert_staging: PinnedBuffer,
    expert_slot_bytes: usize,
    expert_slots: Vec<Option<ExpertSlot>>,
    expert_map: HashMap<(i64, i64), usize>,
    expert_tick: u64,
    expert_ram_budget: usize,
    expert_ram_bytes: usize,
    expert_ram: HashMap<(i64, i64), Vec<u8>>,
    expert_ram_order: VecDeque<(i64, i64)>,
    stats: CudaStats,
    max_context: usize,
    pub pos: usize,
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) as u16) | 0x40;
    }
    let lsb = ((bits >> 16) & 1) as u32;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn bf16_round(v: f32) -> f32 {
    f32::from_bits((f32_to_bf16_bits(v) as u32) << 16)
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}


fn f16_round(v: f32) -> f32 {
    let bits = v.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7fffff;
    let out: u16;
    if (bits & 0x7fffffff) > 0x7f800000 {
        out = (sign as u16) | 0x7e00;
    } else if exp >= 31 {
        out = (sign as u16) | 0x7c00;
    } else if exp <= 0 {
        if exp < -10 {
            out = sign as u16;
        } else {
            let m = mant | 0x800000;
            let shift = 14 - exp;
            let mut half = m >> shift;
            let rem = m & ((1 << shift) - 1);
            let halfway = 1 << (shift - 1);
            if rem > halfway || (rem == halfway && (half & 1) != 0) {
                half += 1;
            }
            out = (sign as u16) | (half as u16);
        }
    } else {
        let mut half = ((exp as u32) << 10) | (mant >> 13);
        let rem = mant & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (half & 1) != 0) {
            half += 1;
        }
        out = (sign as u16) | (half as u16);
    }
    f16_to_f32(out)
}

fn bf16_round_vec(v: &mut [f32]) {
    for x in v.iter_mut() {
        *x = bf16_round(*x);
    }
}

fn rms_inv(row: &[f32], eps: f32) -> f32 {
    let ss: f32 = row.iter().map(|v| v * v).sum();
    1.0 / (ss / row.len().max(1) as f32 + eps).sqrt()
}

fn rms_weighted(row: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let inv = rms_inv(row, eps);
    row.iter().zip(weight).map(|(&v, &w)| v * inv * w).collect()
}

fn rms_unweighted(row: &[f32], eps: f32) -> Vec<f32> {
    let inv = rms_inv(row, eps);
    row.iter().map(|&v| v * inv).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.7978845608028654f32 * (x + 0.044715f32 * x * x * x)).tanh())
}

fn q8_dequant_row(v: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; v.len()];
    for (bi, blk) in v.chunks(32).enumerate() {
        let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        if amax == 0.0 {
            continue;
        }
        let d = (amax / 127.0f32).min(65504.0);
        let dh = f16_round(d);
        for (j, &x) in blk.iter().enumerate() {
            let q = (x / d).round().clamp(-127.0, 127.0);
            out[bi * 32 + j] = q * dh;
        }
    }
    out
}

fn rope_partial(x: &mut [f32], pos: usize, hd: usize, rot: usize, base: f64) {
    let half = hd / 2;
    for i in 0..rot.min(half) {
        let f = base.powf(-2.0 * i as f64 / hd as f64);
        let angle = pos as f64 * f;
        let (s, c) = (angle.sin() as f32, angle.cos() as f32);
        let a = x[i];
        let b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

impl Gemma4CudaEngine {
    pub fn open(path: impl AsRef<std::path::Path>, max_context: usize) -> Result<Self, String> {
        if max_context == 0 {
            return Err("max_context must be positive".into());
        }
        let pack = Gemma4Pack::open(path)?;
        let g = pack.geometry.clone();
        let device = Device::new().map_err(|e| format!("CUDA init: {e}"))?;
        let program = device
            .compile(KERNEL_SRC, "86")
            .map_err(|e| format!("NVRTC Gemma4 kernels: {e}"))?;

        let read_f32 = |name: &str, want: usize| -> Result<Vec<f32>, String> {
            let t = pack.tensor(name)?;
            if t.info.type_id != 0 || t.bytes != (want * 4) as u64 {
                return Err(format!("{name} is not F32 of {want} values"));
            }
            let b = pack.tensor_bytes(name)?;
            let mut out = Vec::with_capacity(want);
            for c in b.chunks_exact(4) {
                out.push(f32::from_le_bytes(c.try_into().unwrap()));
            }
            Ok(out)
        };
        let read_scalar = |name: &str| -> Result<f32, String> {
            let v = read_f32(name, 1)?;
            Ok(v[0])
        };
        let mut attn_norms = Vec::new();
        let mut q_norms = Vec::new();
        let mut k_norms = Vec::new();
        let mut post_attn = Vec::new();
        let mut ffn_norms = Vec::new();
        let mut post_ffw = Vec::new();
        let mut post_ffw1 = Vec::new();
        let mut post_ffw2 = Vec::new();
        let mut pre_ffw2 = Vec::new();
        let mut scalars = Vec::new();
        let mut routers = Vec::new();
        let mut layer_scales = Vec::new();
        let e = g.n_embd;
        for l in 0..g.n_layers {
            let s = g.shape(l);
            let b = format!("blk.{l}.");
            attn_norms.push(read_f32(&format!("{b}attn_norm.weight"), e)?);
            q_norms.push(read_f32(&format!("{b}attn_q_norm.weight"), s.hd)?);
            k_norms.push(read_f32(&format!("{b}attn_k_norm.weight"), s.hd)?);
            post_attn.push(read_f32(&format!("{b}post_attention_norm.weight"), e)?);
            ffn_norms.push(read_f32(&format!("{b}ffn_norm.weight"), e)?);
            post_ffw.push(read_f32(&format!("{b}post_ffw_norm.weight"), e)?);
            scalars.push(read_scalar(&format!("{b}layer_scalar"))?);
            if g.moe() {
                post_ffw1.push(read_f32(&format!("{b}post_ffw_norm_1.weight"), e)?);
                post_ffw2.push(read_f32(&format!("{b}post_ffw_norm_2.weight"), e)?);
                pre_ffw2.push(read_f32(&format!("{b}pre_ffw_norm_2.weight"), e)?);
                routers.push(read_f32(&format!("{b}ffn_gate_inp.weight"), g.n_expert * e)?);
            }
            let qd = s.n_head * s.hd;
            let kd = s.n_kv * s.hd;
            let _ = kd;
            let sc = |suffix: &str| read_scalar(&format!("{b}{suffix}.scale"));
            let (v_scale, o_scale, g_scale, u_scale, d_scale) = (
                if s.one { 1.0 } else { sc("attn_v")? },
                sc("attn_output")?,
                sc("ffn_gate")?,
                sc("ffn_up")?,
                sc("ffn_down")?,
            );
            let _ = qd;
            layer_scales.push((sc("attn_q")?, sc("attn_k")?, v_scale, o_scale, g_scale, u_scale, d_scale));
        }
        let output_norm = read_f32("output_norm.weight", e)?;
        // output head row scales
        {
            let t = pack.tensor("output.scale")?;
            if t.info.type_id != 0 || t.bytes != (g.n_vocab * 4) as u64 {
                return Err("output.scale is not F32 [n_vocab]".into());
            }
        }
        let out_scales_b = pack.tensor_bytes("output.scale")?;
        let out_row_scales = device
            .buffer_from_bytes(out_scales_b)
            .map_err(|e| format!("output.scale upload: {e}"))?;

        // Expert cache setup
        let (free, _total) = device.mem_info().map_err(|e| format!("mem_info: {e}"))?;
        let env_mb = |k: &str, default: usize| -> usize {
            std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(default)
        };
        let layout: Option<ExpertsLayout> = pack.experts_layout.clone();
        let max_blob = layout.as_ref().map(|l| l.max_blob() as usize).unwrap_or(0);
        let slot_bytes = if max_blob > 0 { max_blob.div_ceil(256) * 256 } else { 256 };
        let want_vram = env_mb("BASALT_RUST_EXPERT_VRAM_MB", 3072) * 1024 * 1024;
        let reserve = env_mb("BASALT_RUST_VRAM_RESERVE_MB", 512) * 1024 * 1024;
        let vram_budget = want_vram.min(free.saturating_sub(reserve));
        let n_slots = if g.moe() {
            (vram_budget / slot_bytes).max(1)
        } else {
            1
        };
        let expert_vram = device
            .alloc(slot_bytes * n_slots)
            .map_err(|e| format!("expert cache VRAM ({n_slots} x {slot_bytes} B): {e}"))?;
        let expert_staging = device
            .alloc_pinned(slot_bytes)
            .map_err(|e| format!("expert staging pinned buffer: {e}"))?;
        let ram_budget = env_mb("BASALT_RUST_EXPERT_RAM_MB", 1024) * 1024 * 1024;
        let expert_slots = (0..n_slots).map(|_| None).collect();

        let max_cols = [e, g.n_ff_pad, g.n_ff_exp, g.n_head * g.hd_swa.max(g.hd_full)]
            .into_iter()
            .max()
            .unwrap_or(8192);
        let max_rows = g.n_vocab.max(g.n_embd).max(g.n_ff_pad);
        let x_buf = device.alloc(max_cols * 4).map_err(|e| format!("x_buf: {e}"))?;
        let y_buf = device.alloc(max_cols.max(g.n_ff_pad).max(g.n_vocab) * 4).map_err(|e| format!("y_buf: {e}"))?;
        let h_buf = device.alloc(g.n_ff_pad.max(g.n_ff_exp) * 4).map_err(|e| format!("h_buf: {e}"))?;
        let out_buf = device.alloc(e * 4).map_err(|e| format!("out_buf: {e}"))?;
        let _ = max_rows;

        let kv = (0..g.n_layers)
            .map(|l| {
                let shape = g.shape(l);
                LayerKv::new(&shape, g.window, max_context)
            })
            .collect();

        Ok(Self {
            pack,
            device,
            program,
            mats: HashMap::new(),
            mat_bufs: Vec::new(),
            out_row_scales,
            x_buf,
            y_buf,
            h_buf,
            out_buf,
            attn_norms,
            q_norms,
            k_norms,
            post_attn,
            ffn_norms,
            post_ffw,
            post_ffw1,
            post_ffw2,
            pre_ffw2,
            scalars,
            routers,
            layer_scales,
            output_norm,
            embed_scale: g.embed_scale,
            softcap: g.softcap,
            kv,
            expert_vram,
            expert_staging,
            expert_slot_bytes: slot_bytes,
            expert_slots,
            expert_map: HashMap::new(),
            expert_tick: 0,
            expert_ram_budget: ram_budget,
            expert_ram_bytes: 0,
            expert_ram: HashMap::new(),
            expert_ram_order: VecDeque::new(),
            stats: CudaStats::default(),
            max_context,
            pos: 0,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn geometry(&self) -> &crate::pack::Geometry {
        &self.pack.geometry
    }

    pub fn stats(&self) -> CudaStats {
        self.stats
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.pos = 0;
        for kv in &mut self.kv {
            kv.len = 0;
            if kv.ring {
                kv.k.fill(0.0);
                kv.v.fill(0.0);
            }
        }
        Ok(())
    }

    fn func(&self, name: &str) -> Result<Function, String> {
        self.program.function(name)
    }

    fn upload_tensor(&mut self, name: &str, want_type: u32, rows: usize, cols: usize, scale: f32, row_scales: u64) -> Result<GpuMat, String> {
        if let Some(&m) = self.mats.get(name) {
            return Ok(m);
        }
        let (bytes_ptr, bytes_len) = {
            let t: &TensorEntry = self.pack.tensor(name)?;
            if t.info.type_id != want_type {
                return Err(format!("{name}: expected type {want_type}, got {}", t.info.type_id));
            }
            if t.info.shape.len() != 2 || t.info.shape[0] as usize != cols || t.info.shape[1] as usize != rows {
                return Err(format!(
                    "{name}: expected shape [{cols}, {rows}], got {:?}",
                    t.info.shape
                ));
            }
            let want = if want_type == 44 { rows * cols } else { t.bytes as usize };
            if t.bytes != want as u64 {
                return Err(format!("{name}: expected {want} bytes, got {}", t.bytes));
            }
            let b = self.pack.tensor_bytes(name)?;
            (b.as_ptr() as usize, b.len())
        };
        let bytes = unsafe { std::slice::from_raw_parts(bytes_ptr as *const u8, bytes_len) };
        let buf = self.device.buffer_from_bytes(bytes).map_err(|e| format!("{name} upload: {e}"))?;
        let ptr = buf.ptr();
        self.mat_bufs.push(buf);
        let m = GpuMat { ptr, rows, cols, scale, row_scales };
        self.mats.insert(name.to_string(), m);
        Ok(m)
    }

    fn matvec_fp8_host(&mut self, name: &str, rows: usize, cols: usize, scale: f32, x: &[f32]) -> Result<Vec<f32>, String> {
        if x.len() != cols {
            return Err(format!("matvec {name}: input {} != cols {cols}", x.len()));
        }
        let m = self.upload_tensor(name, 44, rows, cols, scale, 0)?;
        self.x_buf.copy_from_f32(x)?;
        let f = self.func("matvec_fp8_scalar")?;
        self.device
            .launch(
                f,
                (rows as u32, 1, 1),
                (256, 1, 1),
                &[
                    Arg::Ptr(m.ptr),
                    Arg::Ptr(self.x_buf.ptr()),
                    Arg::Ptr(self.y_buf.ptr()),
                    Arg::I32(rows as i32),
                    Arg::I32(cols as i32),
                    Arg::F32(scale),
                ],
            )
            .map_err(|e| format!("matvec_fp8_scalar {name}: {e}"))?;
        self.device.sync()?;
        self.y_buf.to_vec_f32(rows)
    }

    fn matvec_head(&mut self, x: &[f32]) -> Result<Vec<f32>, String> {
        let rows = self.pack.geometry.n_vocab;
        let cols = self.pack.geometry.n_embd;
        if x.len() != cols {
            return Err(format!("head: input {} != {cols}", x.len()));
        }
        let m = self.upload_tensor("output.weight", 44, rows, cols, 1.0, self.out_row_scales.ptr())?;
        self.x_buf.copy_from_f32(x)?;
        let f = self.func("matvec_fp8_rowscale")?;
        self.device
            .launch(
                f,
                (rows as u32, 1, 1),
                (256, 1, 1),
                &[
                    Arg::Ptr(m.ptr),
                    Arg::Ptr(self.out_row_scales.ptr()),
                    Arg::Ptr(self.x_buf.ptr()),
                    Arg::Ptr(self.y_buf.ptr()),
                    Arg::I32(rows as i32),
                    Arg::I32(cols as i32),
                ],
            )
            .map_err(|e| format!("matvec_fp8_rowscale output: {e}"))?;
        self.device.sync()?;
        let mut logits = self.y_buf.to_vec_f32(rows)?;
        let cap = self.softcap;
        for v in logits.iter_mut() {
            *v = cap * (*v / cap).tanh();
        }
        Ok(logits)
    }

    fn ensure_expert(&mut self, layer: i64, expert: i64) -> Result<(u64, Nvfp4Tail), String> {
        let key = (layer, expert);
        self.expert_tick += 1;
        let tick = self.expert_tick;
        let (off, len) = self.pack.expert_span(layer, expert)?;
        let (tail, maybe_blob_ptr) = {
            let sec = self.pack.experts_bytes()?;
            let blob = &sec[off..off + len];
            (Nvfp4Tail::read(blob), blob.as_ptr() as usize)
        };
        if let Some(&slot) = self.expert_map.get(&key) {
            if let Some(entry) = self.expert_slots[slot].as_mut() {
                entry.last = tick;
            }
            self.stats.vram_hits += 1;
            return Ok((self.expert_vram.ptr() + (slot * self.expert_slot_bytes) as u64, tail));
        }
        let (slot, _evicted) = if let Some(s) = self.expert_slots.iter().position(|x| x.is_none()) {
            (s, None::<(i64, i64)>)
        } else {
            let (s, _) = self
                .expert_slots
                .iter()
                .enumerate()
                .filter_map(|(i, x)| x.as_ref().map(|e| (i, e.last)))
                .min_by_key(|&(_, last)| last)
                .ok_or_else(|| "expert cache: no slots".to_string())?;
            if let Some(old) = self.expert_slots[s].as_ref() {
                self.expert_map.remove(&old.key);
            }
            (s, None)
        };
        if let Some(v) = self.expert_ram.get(&key) {
            {
                let len = v.len().min(self.expert_staging.len_bytes());
                let dst = self.expert_staging.as_mut_slice();
                dst[..len].copy_from_slice(&v[..len]);
            }
            self.expert_vram.copy_from_bytes_at(slot * self.expert_slot_bytes, &self.expert_staging.as_slice()[..len])?;
            self.stats.ram_hits += 1;
        } else {
            let blob_ptr = maybe_blob_ptr as *const u8;
            let blob = unsafe { std::slice::from_raw_parts(blob_ptr, len) };
            {
                let dst = self.expert_staging.as_mut_slice();
                dst[..len].copy_from_slice(blob);
            }
            self.expert_vram.copy_from_bytes_at(slot * self.expert_slot_bytes, &self.expert_staging.as_slice()[..len])?;
            self.stats.ssd_reads += 1;
            if self.expert_ram_budget > 0 && self.expert_ram_bytes + len <= self.expert_ram_budget {
                self.expert_ram.insert(key, blob.to_vec());
                self.expert_ram_order.push_back(key);
                self.expert_ram_bytes += len;
                while self.expert_ram_bytes > self.expert_ram_budget {
                    let Some(old) = self.expert_ram_order.pop_front() else { break };
                    if let Some(v) = self.expert_ram.remove(&old) {
                        self.expert_ram_bytes -= v.len();
                    }
                }
            }
        }
        self.expert_slots[slot] = Some(ExpertSlot { key, last: tick });
        self.expert_map.insert(key, slot);
        self.stats.expert_loads += 1;
        Ok((self.expert_vram.ptr() + (slot * self.expert_slot_bytes) as u64, tail))
    }

    pub fn forward_token(&mut self, token: i64) -> Result<Vec<f32>, String> {
        let g = self.pack.geometry.clone();
        if self.pos >= self.max_context {
            return Err(format!("position {} reached max_context {}", self.pos, self.max_context));
        }
        if token < 0 || token as usize >= g.n_vocab {
            return Err(format!("token {token} out of range"));
        }
        let pos = self.pos;
        let e = g.n_embd;
        let eps = g.rms_eps;
        // embedding row
        let mut x = {
            let b = self.pack.tensor_bytes("token_embd.weight")?;
            let off = token as usize * e * 2;
            if b.len() < off + e * 2 {
                return Err("token_embd.weight is short".into());
            }
            let mut v = Vec::with_capacity(e);
            for i in 0..e {
                let bits = u16::from_le_bytes([b[off + i * 2], b[off + i * 2 + 1]]);
                v.push(bf16_to_f32(bits) * self.embed_scale);
            }
            v
        };
        for l in 0..g.n_layers {
            let s = g.shape(l);
            let qd = s.n_head * s.hd;
            let kd = s.n_kv * s.hd;
            let group = s.n_head / s.n_kv;
            let base = format!("blk.{l}.");
            let (q_scale, k_scale, v_scale, o_scale, g_scale, u_scale, d_scale) = self.layer_scales[l];
            // attention input norm
            let mut attn_in = rms_weighted(&x, &self.attn_norms[l], eps);
            bf16_round_vec(&mut attn_in);
            let q_raw = self.matvec_fp8_host(&format!("{base}attn_q.weight"), qd, e, q_scale, &attn_in)?;
            let k_raw = self.matvec_fp8_host(&format!("{base}attn_k.weight"), kd, e, k_scale, &attn_in)?;
            let v_raw = if s.one {
                Vec::new()
            } else {
                self.matvec_fp8_host(&format!("{base}attn_v.weight"), kd, e, v_scale, &attn_in)?
            };
            let rope_base = if s.window > 0 { g.rope_base_swa } else { g.rope_base };
            let mut q = q_raw;
            for h in 0..s.n_head {
                let row = &mut q[h * s.hd..(h + 1) * s.hd];
                let normed = rms_weighted(row, &self.q_norms[l], eps);
                row.copy_from_slice(&normed);
                rope_partial(row, pos, s.hd, s.rot, rope_base);
            }
            let mut kvec = vec![0.0f32; kd];
            let mut vvec = vec![0.0f32; kd];
            if s.one {
                for h in 0..s.n_kv {
                    let raw = &k_raw[h * s.hd..(h + 1) * s.hd];
                    let vn = rms_unweighted(raw, eps);
                    vvec[h * s.hd..(h + 1) * s.hd].copy_from_slice(&vn);
                    let mut kn: Vec<f32> = vn.iter().zip(&self.k_norms[l]).map(|(&a, &b)| a * b).collect();
                    rope_partial(&mut kn, pos, s.hd, s.rot, rope_base);
                    kvec[h * s.hd..(h + 1) * s.hd].copy_from_slice(&kn);
                }
            } else {
                for h in 0..s.n_kv {
                    let raw = &k_raw[h * s.hd..(h + 1) * s.hd];
                    let mut kn = rms_weighted(raw, &self.k_norms[l], eps);
                    rope_partial(&mut kn, pos, s.hd, s.rot, rope_base);
                    kvec[h * s.hd..(h + 1) * s.hd].copy_from_slice(&kn);
                    let rawv = &v_raw[h * s.hd..(h + 1) * s.hd];
                    let vn = rms_unweighted(rawv, eps);
                    vvec[h * s.hd..(h + 1) * s.hd].copy_from_slice(&vn);
                }
            }
            for v in kvec.iter_mut() { *v = f16_round(*v); }
            for v in vvec.iter_mut() { *v = f16_round(*v); }
            {
                let kv = &mut self.kv[l];
                kv.write(pos, &kvec, &vvec);
            }
            // attention over keys
            let lo = if s.window > 0 {
                (pos + 1).saturating_sub(s.window)
            } else {
                0
            };
            let kv = &self.kv[l];
            let mut attn_out = vec![0.0f32; qd];
            for h in 0..s.n_head {
                let qh = &q[h * s.hd..(h + 1) * s.hd];
                let kvh = h / group;
                let mut scores = Vec::with_capacity(pos + 1 - lo);
                for j in lo..=pos {
                    let kr = kv.key(j, kvh, s.hd);
                    scores.push(dot(qh, kr));
                }
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for sc in scores.iter_mut() {
                    *sc = (*sc - mx).exp();
                    sum += *sc;
                }
                let inv = 1.0 / sum;
                let out = &mut attn_out[h * s.hd..(h + 1) * s.hd];
                for (idx, j) in (lo..=pos).enumerate() {
                    let w = scores[idx] * inv;
                    let vr = kv.value(j, kvh, s.hd);
                    for d in 0..s.hd {
                        out[d] += w * vr[d];
                    }
                }
            }
            bf16_round_vec(&mut attn_out);
            let tmp = self.matvec_fp8_host(&format!("{base}attn_output.weight"), e, qd, o_scale, &attn_out)?;
            let add = rms_weighted(&tmp, &self.post_attn[l], eps);
            for i in 0..e {
                x[i] += add[i];
            }
            // dense MLP
            let mut ffn_in = rms_weighted(&x, &self.ffn_norms[l], eps);
            bf16_round_vec(&mut ffn_in);
            let gate = self.matvec_fp8_host(&format!("{base}ffn_gate.weight"), g.n_ff_pad, e, g_scale, &ffn_in)?;
            let up = self.matvec_fp8_host(&format!("{base}ffn_up.weight"), g.n_ff_pad, e, u_scale, &ffn_in)?;
            let mut hmlp = vec![0.0f32; g.n_ff_pad];
            for i in 0..g.n_ff_pad {
                hmlp[i] = if i < g.n_ff { gelu_tanh(gate[i]) * up[i] } else { 0.0 };
            }
            bf16_round_vec(&mut hmlp);
            let mlp = self.matvec_fp8_host(&format!("{base}ffn_down.weight"), e, g.n_ff_pad, d_scale, &hmlp)?;
            // experts
            let mut expert_sum = vec![0.0f32; e];
            if g.moe() {
                let xr = rms_unweighted(&x, eps);
                let router = &self.routers[l];
                let mut logits = Vec::with_capacity(g.n_expert);
                for ex in 0..g.n_expert {
                    logits.push(dot(&xr, &router[ex * e..(ex + 1) * e]));
                }
                let mut order: Vec<usize> = (0..g.n_expert).collect();
                order.sort_by(|&a, &b| {
                    logits[b]
                        .partial_cmp(&logits[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.cmp(&b))
                });
                order.truncate(g.n_used);
                let mx = logits[order[0]];
                let mut weights: Vec<f32> = order.iter().map(|&ex| (logits[ex] - mx).exp()).collect();
                let wsum: f32 = weights.iter().sum();
                for w in weights.iter_mut() {
                    *w /= wsum;
                }
                let mut xq: Vec<f32> = xr.iter().zip(&self.pre_ffw2[l]).map(|(&a, &b)| a * b).collect();
                xq = q8_dequant_row(&xq);
                self.x_buf.copy_from_f32(&xq)?;
                self.out_buf.zero()?;
                let block_row = e / 64 * 36;
                let gate_blocks = g.n_ff_exp * (e / 64);
                let up_off = gate_blocks * 36;
                let down_off = 2 * gate_blocks * 36;
                let slot_blob = self.expert_slot_bytes;
                let _ = slot_blob;
                let mut loaded = Vec::with_capacity(order.len());
                for (&ex, &w) in order.iter().zip(&weights) {
                    let (ptr, tail) = self.ensure_expert(l as i64, ex as i64)?;
                    loaded.push((ptr, tail, w));
                }
                let f_gelu = self.func("matvec_nvfp4_gelu")?;
                let f_down = self.func("matvec_nvfp4_down_add")?;
                for (ptr, tail, w) in loaded {
                    self.device
                        .launch(
                            f_gelu,
                            (g.n_ff_exp as u32, 1, 1),
                            (256, 1, 1),
                            &[
                                Arg::Ptr(ptr),
                                Arg::Ptr(self.x_buf.ptr()),
                                Arg::Ptr(self.h_buf.ptr()),
                                Arg::I32(g.n_ff_exp as i32),
                                Arg::I32(e as i32),
                                Arg::I32((e / 64) as i32),
                                Arg::I32(0),
                                Arg::I32(up_off as i32),
                                Arg::F32(tail.s_gate),
                                Arg::F32(tail.s_up),
                            ],
                        )
                        .map_err(|e| format!("expert gate/up layer {l}: {e}"))?;
                    self.device
                        .launch(
                            f_down,
                            (e as u32, 1, 1),
                            (256, 1, 1),
                            &[
                                Arg::Ptr(ptr),
                                Arg::Ptr(self.h_buf.ptr()),
                                Arg::Ptr(self.out_buf.ptr()),
                                Arg::I32(e as i32),
                                Arg::I32(g.n_ff_exp as i32),
                                Arg::I32((g.n_ff_exp / 64) as i32),
                                Arg::I32(down_off as i32),
                                Arg::F32(tail.s_down),
                                Arg::F32(w),
                            ],
                        )
                        .map_err(|e| format!("expert down layer {l}: {e}"))?;
                }
                self.device.sync()?;
                expert_sum = self.out_buf.to_vec_f32(e)?;
                let _ = block_row;
            }
            let n1 = rms_weighted(&mlp, &self.post_ffw1[l], eps);
            let n2 = rms_weighted(&expert_sum, &self.post_ffw2[l], eps);
            let mut a = vec![0.0f32; e];
            for i in 0..e {
                a[i] = n1[i] + n2[i];
            }
            let npost = rms_weighted(&a, &self.post_ffw[l], eps);
            let sc = self.scalars[l];
            for i in 0..e {
                x[i] = (x[i] + npost[i]) * sc;
            }
        }
        let mut xn = rms_weighted(&x, &self.output_norm, eps);
        bf16_round_vec(&mut xn);
        let logits = self.matvec_head(&xn)?;
        self.pos += 1;
        Ok(logits)
    }
}




