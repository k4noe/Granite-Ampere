use super::KERNEL_SRC;
use crate::pack::{Gemma4Pack, LayerShape, TensorEntry};
use basalt_container::ExpertsLayout;
use basalt_cuda::{Arg, Device, DeviceBuffer, Function, PinnedBuffer, Program};
use basalt_quant::{f16_to_f32, Nvfp4Tail};
use std::collections::{HashMap, VecDeque};

const CHUNK: usize = 8;

#[derive(Debug, Clone, Copy, Default)]
pub struct CudaStats {
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub ssd_reads: u64,
    pub expert_loads: u64,
    pub cpu_experts: u64,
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

struct LayerGpu {
    attn_norm: DeviceBuffer,
    q_norm: DeviceBuffer,
    k_norm: DeviceBuffer,
    post_attn: DeviceBuffer,
    ffn_norm: DeviceBuffer,
    post_ffw: DeviceBuffer,
    post_ffw1: DeviceBuffer,
    post_ffw2: DeviceBuffer,
    pre_ffw2: DeviceBuffer,
    router: DeviceBuffer,
    kv_k: DeviceBuffer,
    kv_v: DeviceBuffer,
    kv_cap: usize,
    kv_dim: usize,
    ring: bool,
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
    // Resident-GPU decode state (Phase R9).
    gpu_layers: Vec<LayerGpu>,
    output_norm_g: DeviceBuffer,
    x_g: DeviceBuffer,
    xn_g: DeviceBuffer,
    attn_in_g: DeviceBuffer,
    q_g: DeviceBuffer,
    kraw_g: DeviceBuffer,
    vraw_g: DeviceBuffer,
    attn_g: DeviceBuffer,
    proj_g: DeviceBuffer,
    ffn_in_g: DeviceBuffer,
    gate_g: DeviceBuffer,
    up_g: DeviceBuffer,
    hmlp_g: DeviceBuffer,
    mlp_g: DeviceBuffer,
    xr_g: DeviceBuffer,
    xq_g: DeviceBuffer,
    expert_h_g: DeviceBuffer,
    expert_out_g: DeviceBuffer,
    a_g: DeviceBuffer,
    logits_g: DeviceBuffer,
    rlogits_g: DeviceBuffer,
    top_ids_g: DeviceBuffer,
    top_weights_g: DeviceBuffer,
    rope_swa_g: DeviceBuffer,
    rope_full_g: DeviceBuffer,
    // Chunked prefill buffers [CHUNK][...].
    cx_g: DeviceBuffer,
    cxn_g: DeviceBuffer,
    cattn_in_g: DeviceBuffer,
    cq_g: DeviceBuffer,
    ckraw_g: DeviceBuffer,
    cvraw_g: DeviceBuffer,
    cattn_g: DeviceBuffer,
    cproj_g: DeviceBuffer,
    cffn_in_g: DeviceBuffer,
    cgate_g: DeviceBuffer,
    cup_g: DeviceBuffer,
    chmlp_g: DeviceBuffer,
    cmlp_g: DeviceBuffer,
    cxq_g: DeviceBuffer,
    cexpert_out_g: DeviceBuffer,
    ca_g: DeviceBuffer,
    crope_swa_g: DeviceBuffer,
    crope_full_g: DeviceBuffer,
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

        // Expert cache setup: use the free VRAM left after the dense weights (uploaded lazily
        // on first use) and the KV caches, keeping a safety reserve.
        let (free, _total) = device.mem_info().map_err(|e| format!("mem_info: {e}"))?;
        let env_mb = |k: &str, default: usize| -> usize {
            std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(default)
        };
        let layout: Option<ExpertsLayout> = pack.experts_layout.clone();
        let max_blob = layout.as_ref().map(|l| l.max_blob() as usize).unwrap_or(0);
        let slot_bytes = if max_blob > 0 { max_blob.div_ceil(256) * 256 } else { 256 };
        let dense_bytes: u64 = pack
            .tensors
            .iter()
            .filter(|(_, t)| t.info.type_id == 44)
            .map(|(_, t)| t.bytes)
            .sum::<u64>()
            + (g.n_vocab as u64) * 4;
        let mut kv_bytes: u64 = 0;
        for l in 0..g.n_layers {
            let sh = g.shape(l);
            let kvd = sh.n_kv * sh.hd;
            let cap = if sh.window > 0 { g.window } else { max_context };
            kv_bytes += (cap * kvd * 4 * 2) as u64;
        }
        let reserve = env_mb("BASALT_RUST_VRAM_RESERVE_MB", 256) * 1024 * 1024;
        let auto_vram = free
            .saturating_sub(reserve)
            .saturating_sub(dense_bytes as usize)
            .saturating_sub(kv_bytes as usize);
        let want_vram = match std::env::var("BASALT_RUST_EXPERT_VRAM_MB") {
            Ok(v) => v.parse::<usize>().unwrap_or(3072).saturating_mul(1024 * 1024),
            Err(_) => auto_vram,
        };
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
        let ram_budget = env_mb("BASALT_RUST_EXPERT_RAM_MB", 0) * 1024 * 1024;
        let mut expert_slots: Vec<Option<ExpertSlot>> = (0..n_slots).map(|_| None).collect();
        let mut expert_map: HashMap<(i64, i64), usize> = HashMap::new();
        let mut preloaded = 0usize;
        if g.moe() && g.n_layers == 30 && g.n_expert == 128 && n_slots > 0 {
            let prof_path = std::env::var("BASALT_RUST_EXPERT_PROFILE")
                .ok()
                .map(std::path::PathBuf::from)
                .or_else(|| {
                    let mut cands: Vec<std::path::PathBuf> = Vec::new();
                    if let Ok(cwd) = std::env::current_dir() {
                        let mut p = cwd;
                        loop {
                            cands.push(p.join("data").join("profiles").join("gemma4-30x128.prof"));
                            if !p.pop() { break; }
                        }
                    }
                    if let Ok(exe) = std::env::current_exe() {
                        let mut p = exe.parent().map(|x| x.to_path_buf());
                        while let Some(d) = p {
                            cands.push(d.join("data").join("profiles").join("gemma4-30x128.prof"));
                            p = d.parent().map(|x| x.to_path_buf());
                        }
                    }
                    cands.into_iter().find(|x| x.is_file())
                });
            if let Some(pp) = prof_path {
                if let Ok(raw) = std::fs::read(&pp) {
                    if raw.len() >= 20 {
                        let rd = |o: usize| u32::from_le_bytes([raw[o], raw[o+1], raw[o+2], raw[o+3]]);
                        let nl = rd(4); let ne = rd(8); let n_ranked = rd(16) as usize;
                        if nl as usize == g.n_layers && ne as usize == g.n_expert
                            && raw.len() >= 20 + n_ranked * 4
                        {
                            let take = n_ranked.min(n_slots);
                            let sec = pack.experts_bytes().map_err(|e| format!("experts preload: {e}"))?;
                            let mut tick = (n_slots + 1) as u64;
                            for slot in 0..take {
                                let o = 20 + slot * 4;
                                let l = u16::from_le_bytes([raw[o], raw[o+1]]) as i64;
                                let e = u16::from_le_bytes([raw[o+2], raw[o+3]]) as i64;
                                if l < 0 || l >= g.n_layers as i64 || e < 0 || e >= g.n_expert as i64 {
                                    continue;
                                }
                                let key = (l, e);
                                if expert_map.contains_key(&key) { continue; }
                                let (off, len) = pack.expert_span(l, e)?;
                                if off + len > sec.len() { continue; }
                                expert_vram
                                    .copy_from_bytes_at(slot * slot_bytes, &sec[off..off + len])
                                    .map_err(|er| format!("expert preload {key:?}: {er}"))?;
                                tick -= 1;
                                expert_slots[slot] = Some(ExpertSlot { key, last: tick });
                                expert_map.insert(key, slot);
                                preloaded += 1;
                            }
                            if preloaded > 0 {
                                eprintln!("gemma4: preloaded {preloaded} experts from {}", pp.display());
                            }
                        }
                    }
                }
            }
        }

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

        // Resident-GPU decode buffers and weight tables.
        let up = |v: &[f32]| -> Result<DeviceBuffer, String> {
            if v.is_empty() {
                device.alloc(4).map_err(|e| format!("scratch upload: {e}"))
            } else {
                device.buffer_from_f32(v).map_err(|e| format!("weight upload: {e}"))
            }
        };
        let mut gpu_layers = Vec::with_capacity(g.n_layers);
        for l in 0..g.n_layers {
            let sh = g.shape(l);
            let kvd = sh.n_kv * sh.hd;
            let cap = if sh.window > 0 { g.window } else { max_context };
            let kv_bytes_l = cap * kvd * 4;
            gpu_layers.push(LayerGpu {
                attn_norm: up(&attn_norms[l])?,
                q_norm: up(&q_norms[l])?,
                k_norm: up(&k_norms[l])?,
                post_attn: up(&post_attn[l])?,
                ffn_norm: up(&ffn_norms[l])?,
                post_ffw: up(&post_ffw[l])?,
                post_ffw1: up(post_ffw1.get(l).map(|v| v.as_slice()).unwrap_or(&[]))?,
                post_ffw2: up(post_ffw2.get(l).map(|v| v.as_slice()).unwrap_or(&[]))?,
                pre_ffw2: up(pre_ffw2.get(l).map(|v| v.as_slice()).unwrap_or(&[]))?,
                router: up(routers.get(l).map(|v| v.as_slice()).unwrap_or(&[]))?,
                kv_k: device.alloc(kv_bytes_l).map_err(|e| format!("kv_k layer {l}: {e}"))?,
                kv_v: device.alloc(kv_bytes_l).map_err(|e| format!("kv_v layer {l}: {e}"))?,
                kv_cap: cap,
                kv_dim: kvd,
                ring: sh.window > 0,
            });
        }
        let output_norm_g = up(&output_norm)?;
        let max_qd = (0..g.n_layers)
            .map(|l| { let sh = g.shape(l); sh.n_head * sh.hd })
            .max()
            .unwrap_or(g.n_embd);
        let max_kd = (0..g.n_layers)
            .map(|l| { let sh = g.shape(l); sh.n_kv * sh.hd })
            .max()
            .unwrap_or(g.n_embd);
        let alloc_f32 = |n: usize, name: &str| -> Result<DeviceBuffer, String> {
            device.alloc(n.max(1) * 4).map_err(|e| format!("{name}: {e}"))
        };
        let max_ff = g.n_ff_pad.max(g.n_ff_exp);
        let x_g = alloc_f32(e, "x_g")?;
        let xn_g = alloc_f32(e, "xn_g")?;
        let attn_in_g = alloc_f32(e, "attn_in_g")?;
        let q_g = alloc_f32(max_qd, "q_g")?;
        let kraw_g = alloc_f32(max_kd, "kraw_g")?;
        let vraw_g = alloc_f32(max_kd, "vraw_g")?;
        let attn_g = alloc_f32(max_qd, "attn_g")?;
        let proj_g = alloc_f32(e, "proj_g")?;
        let ffn_in_g = alloc_f32(e, "ffn_in_g")?;
        let max_ff = max_ff.max(e);
        let gate_g = alloc_f32(max_ff, "gate_g")?;
        let up_g = alloc_f32(max_ff, "up_g")?;
        let hmlp_g = alloc_f32(max_ff, "hmlp_g")?;
        let mlp_g = alloc_f32(e, "mlp_g")?;
        let xr_g = alloc_f32(e, "xr_g")?;
        let xq_g = alloc_f32(e, "xq_g")?;
        let expert_h_g = alloc_f32(g.n_ff_exp.max(1), "expert_h_g")?;
        let expert_out_g = alloc_f32(e, "expert_out_g")?;
        let a_g = alloc_f32(e, "a_g")?;
        let logits_g = alloc_f32(g.n_vocab, "logits_g")?;
        let rlogits_g = alloc_f32(g.n_expert.max(1), "rlogits_g")?;
        let top_ids_g = device.alloc(g.n_used.max(1) * 4).map_err(|e| format!("top_ids_g: {e}"))?;
        let top_weights_g = alloc_f32(g.n_used.max(1), "top_weights_g")?;
        let rope_swa_g = alloc_f32(256, "rope_swa_g")?;
        let rope_full_g = alloc_f32(256, "rope_full_g")?;
        let c_alloc = |n: usize, name: &str| -> Result<DeviceBuffer, String> {
            device.alloc((n * CHUNK).max(1) * 4).map_err(|e| format!("{name}: {e}"))
        };
        let c_e = c_alloc(e, "cx_g")?;
        let c_xn = c_alloc(e, "cxn_g")?;
        let c_attn_in = c_alloc(e, "cattn_in_g")?;
        let c_q = c_alloc(max_qd, "cq_g")?;
        let c_kraw = c_alloc(max_kd, "ckraw_g")?;
        let c_vraw = c_alloc(max_kd, "cvraw_g")?;
        let c_attn = c_alloc(max_qd, "cattn_g")?;
        let c_proj = c_alloc(e, "cproj_g")?;
        let c_ffn_in = c_alloc(e, "cffn_in_g")?;
        let c_gate = c_alloc(max_ff, "cgate_g")?;
        let c_up = c_alloc(max_ff, "cup_g")?;
        let c_hmlp = c_alloc(max_ff, "chmlp_g")?;
        let c_mlp = c_alloc(e, "cmlp_g")?;
        let c_xq = c_alloc(e, "cxq_g")?;
        let c_expert_out = c_alloc(e, "cexpert_out_g")?;
        let c_a = c_alloc(e, "ca_g")?;
        let c_rope_swa = c_alloc(256, "crope_swa_g")?;
        let c_rope_full = c_alloc(256, "crope_full_g")?;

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
            expert_map,
            expert_tick: 0,
            expert_ram_budget: ram_budget,
            expert_ram_bytes: 0,
            expert_ram: HashMap::new(),
            expert_ram_order: VecDeque::new(),
            stats: CudaStats::default(),
            max_context,
            pos: 0,
            gpu_layers,
            output_norm_g,
            x_g,
            xn_g,
            attn_in_g,
            q_g,
            kraw_g,
            vraw_g,
            attn_g,
            proj_g,
            ffn_in_g,
            gate_g,
            up_g,
            hmlp_g,
            mlp_g,
            xr_g,
            xq_g,
            expert_h_g,
            expert_out_g,
            a_g,
            logits_g,
            rlogits_g,
            top_ids_g,
            top_weights_g,
            rope_swa_g,
            rope_full_g,
            cx_g: c_e,
            cxn_g: c_xn,
            cattn_in_g: c_attn_in,
            cq_g: c_q,
            ckraw_g: c_kraw,
            cvraw_g: c_vraw,
            cattn_g: c_attn,
            cproj_g: c_proj,
            cffn_in_g: c_ffn_in,
            cgate_g: c_gate,
            cup_g: c_up,
            chmlp_g: c_hmlp,
            cmlp_g: c_mlp,
            cxq_g: c_xq,
            cexpert_out_g: c_expert_out,
            ca_g: c_a,
            crope_swa_g: c_rope_swa,
            crope_full_g: c_rope_full,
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
            self.expert_vram.copy_from_bytes_at(slot * self.expert_slot_bytes, v)?;
            self.stats.ram_hits += 1;
        } else {
            let blob_ptr = maybe_blob_ptr as *const u8;
            let blob = unsafe { std::slice::from_raw_parts(blob_ptr, len) };
            self.expert_vram.copy_from_bytes_at(slot * self.expert_slot_bytes, blob)?;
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

    fn launch(&self, name: &str, grid: (u32, u32, u32), block: (u32, u32, u32), args: &[Arg]) -> Result<(), String> {
        let f = self.func(name)?;
        self.device.launch(f, grid, block, args).map_err(|e| format!("{name}: {e}"))
    }

    fn launch_fp8_mv(&self, fast: bool, w: u64, x: u64, y: u64, rows: usize, cols: usize, scale: f32) -> Result<(), String> {
        if fast {
            self.launch("g4_matvec_fp8_warp", (((rows + 7) / 8) as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(w), Arg::Ptr(x), Arg::Ptr(y),
                Arg::I32(rows as i32), Arg::I32(cols as i32), Arg::F32(scale),
            ])
        } else {
            self.launch("g4_matvec_fp8", (rows as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(w), Arg::Ptr(x), Arg::Ptr(y),
                Arg::I32(rows as i32), Arg::I32(cols as i32), Arg::F32(scale),
            ])
        }
    }

    fn launch_fp8_rowscale(&self, fast: bool, w: u64, scales: u64, x: u64, y: u64, rows: usize, cols: usize) -> Result<(), String> {
        if fast {
            self.launch("g4_matvec_fp8_rowscale_warp", (((rows + 7) / 8) as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(w), Arg::Ptr(scales), Arg::Ptr(x), Arg::Ptr(y),
                Arg::I32(rows as i32), Arg::I32(cols as i32),
            ])
        } else {
            self.launch("g4_matvec_fp8_rowscale", (rows as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(w), Arg::Ptr(scales), Arg::Ptr(x), Arg::Ptr(y),
                Arg::I32(rows as i32), Arg::I32(cols as i32),
            ])
        }
    }

    fn launch_expert_gu(&self, fast: bool, ptr: u64, xq: u64, h: u64, ff: usize, e: usize,
                        blocks: usize, up_off: usize, sg: f32, su: f32) -> Result<(), String> {
        if fast {
            self.launch("g4_expert_nvfp4_gelu_warp", (((ff + 7) / 8) as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(ptr), Arg::Ptr(xq), Arg::Ptr(h),
                Arg::I32(ff as i32), Arg::I32(e as i32), Arg::I32(blocks as i32),
                Arg::I32(0), Arg::I32(up_off as i32), Arg::F32(sg), Arg::F32(su),
            ])
        } else {
            self.launch("g4_expert_nvfp4_gelu", (ff as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(ptr), Arg::Ptr(xq), Arg::Ptr(h),
                Arg::I32(ff as i32), Arg::I32(e as i32), Arg::I32(blocks as i32),
                Arg::I32(0), Arg::I32(up_off as i32), Arg::F32(sg), Arg::F32(su),
            ])
        }
    }

    fn launch_expert_dn(&self, fast: bool, ptr: u64, h: u64, out: u64, e: usize, ff: usize,
                        blocks: usize, down_off: usize, sd: f32, wt: f32) -> Result<(), String> {
        if fast {
            self.launch("g4_expert_nvfp4_down_warp", (((e + 7) / 8) as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(ptr), Arg::Ptr(h), Arg::Ptr(out),
                Arg::I32(e as i32), Arg::I32(ff as i32), Arg::I32(blocks as i32),
                Arg::I32(down_off as i32), Arg::F32(sd), Arg::F32(wt),
            ])
        } else {
            self.launch("g4_expert_nvfp4_down", (e as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(ptr), Arg::Ptr(h), Arg::Ptr(out),
                Arg::I32(e as i32), Arg::I32(ff as i32), Arg::I32(blocks as i32),
                Arg::I32(down_off as i32), Arg::F32(sd), Arg::F32(wt),
            ])
        }
    }

    /// Chunked prefill following the C++ prompt path's row-chunk structure: up to CHUNK tokens
    /// run through each layer together (batched projections and norms, per-row attention and
    /// experts). Results match token-by-token `forward_token` bit-for-bit; the chunk path is used
    /// only with the default GPU attention path (host-attention/legacy modes fall back to tokens).
    pub fn forward_chunk(&mut self, tokens: &[i64]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("empty prompt".into());
        }
        let legacy = std::env::var("BASALT_RUST_LEGACY").map(|v| v == "1").unwrap_or(false);
        let gpu_attn = std::env::var("BASALT_RUST_GPU_ATTN").map(|v| v != "0").unwrap_or(true);
        let cpu_exp = std::env::var("BASALT_RUST_CPU_EXPERTS").map(|v| v == "1").unwrap_or(false);
        if legacy || !gpu_attn || cpu_exp || tokens.len() == 1 {
            let mut logits = Vec::new();
            for &t in tokens {
                logits = self.forward_token(t)?;
            }
            return Ok(logits);
        }
        let mut logits = Vec::new();
        for part in tokens.chunks(CHUNK) {
            logits = self.forward_chunk_part(part)?;
        }
        Ok(logits)
    }

    fn forward_chunk_part(&mut self, tokens: &[i64]) -> Result<Vec<f32>, String> {
        let g = self.pack.geometry.clone();
        let t_count = tokens.len();
        if t_count == 0 || t_count > CHUNK {
            return Err(format!("chunk size {t_count} outside 1..={CHUNK}"));
        }
        let pos0 = self.pos;
        if pos0 + t_count > self.max_context {
            return Err(format!("position {} + {t_count} reached max_context {}", pos0, self.max_context));
        }
        for &tok in tokens {
            if tok < 0 || tok as usize >= g.n_vocab {
                return Err(format!("token {tok} out of range"));
            }
        }
        let e = g.n_embd;
        let eps = g.rms_eps;
        // Embedding rows [T][e].
        let emb_bytes = self.pack.tensor_bytes("token_embd.weight")?;
        let mut x_host = vec![0.0f32; t_count * e];
        for (r, &tok) in tokens.iter().enumerate() {
            let off = tok as usize * e * 2;
            if emb_bytes.len() < off + e * 2 {
                return Err("token_embd.weight is short".into());
            }
            for i in 0..e {
                let bits = u16::from_le_bytes([emb_bytes[off + i * 2], emb_bytes[off + i * 2 + 1]]);
                x_host[r * e + i] = bf16_to_f32(bits) * self.embed_scale;
            }
        }
        self.cx_g.copy_from_f32(&x_host)?;

        // Rope tables for the chunk's positions, both layer kinds.
        let rope_swa_hd = g.hd_swa;
        let rope_swa_rot = rope_swa_hd / 2;
        let rope_full_hd = g.hd_full;
        let rope_full_rot = ((g.partial_rotary * rope_full_hd as f32) / 2.0).round() as usize;
        let mut swa_tabs = vec![0.0f32; t_count * 256];
        let mut full_tabs = vec![0.0f32; t_count * 256];
        for r in 0..t_count {
            let pos = pos0 + r;
            for i in 0..rope_swa_rot.min(128) {
                let f = g.rope_base_swa.powf(-2.0 * i as f64 / rope_swa_hd as f64);
                let ang = pos as f64 * f;
                swa_tabs[r * 256 + i] = ang.sin() as f32;
                swa_tabs[r * 256 + rope_swa_rot + i] = ang.cos() as f32;
            }
            for i in 0..rope_full_rot.min(128) {
                let f = g.rope_base.powf(-2.0 * i as f64 / rope_full_hd as f64);
                let ang = pos as f64 * f;
                full_tabs[r * 256 + i] = ang.sin() as f32;
                full_tabs[r * 256 + rope_full_rot + i] = ang.cos() as f32;
            }
        }
        self.crope_swa_g.copy_from_f32(&swa_tabs)?;
        self.crope_full_g.copy_from_f32(&full_tabs)?;

        let cx_ptr = self.cx_g.ptr();
        let cxn_ptr = self.cxn_g.ptr();
        let cattn_in_ptr = self.cattn_in_g.ptr();
        let cq_ptr = self.cq_g.ptr();
        let ckraw_ptr = self.ckraw_g.ptr();
        let cvraw_ptr = self.cvraw_g.ptr();
        let cattn_ptr = self.cattn_g.ptr();
        let cproj_ptr = self.cproj_g.ptr();
        let cffn_in_ptr = self.cffn_in_g.ptr();
        let cgate_ptr = self.cgate_g.ptr();
        let cup_ptr = self.cup_g.ptr();
        let chmlp_ptr = self.chmlp_g.ptr();
        let cmlp_ptr = self.cmlp_g.ptr();
        let cxq_ptr = self.cxq_g.ptr();
        let cexpert_out_ptr = self.cexpert_out_g.ptr();
        let ca_ptr = self.ca_g.ptr();
        let crope_swa_ptr = self.crope_swa_g.ptr();
        let crope_full_ptr = self.crope_full_g.ptr();
        let xn_ptr = self.xn_g.ptr();
        let logits_ptr = self.logits_g.ptr();
        let expert_h_ptr = self.expert_h_g.ptr();
        let out_norm_ptr = self.output_norm_g.ptr();
        let t_i = t_count as i32;

        for l in 0..g.n_layers {
            let sh = g.shape(l);
            let qd = sh.n_head * sh.hd;
            let kd = sh.n_kv * sh.hd;
            let base = format!("blk.{l}.");
            let (q_scale, k_scale, v_scale, o_scale, g_scale, u_scale, d_scale) = self.layer_scales[l];
            let (attn_norm_ptr, q_norm_ptr, k_norm_ptr, post_attn_ptr, ffn_norm_ptr, post_ffw_ptr,
                 post_ffw1_ptr, post_ffw2_ptr, kv_cap, kv_dim, ring, kvk_ptr, kvv_ptr) = {
                let lg = &self.gpu_layers[l];
                (lg.attn_norm.ptr(), lg.q_norm.ptr(), lg.k_norm.ptr(), lg.post_attn.ptr(),
                 lg.ffn_norm.ptr(), lg.post_ffw.ptr(), lg.post_ffw1.ptr(), lg.post_ffw2.ptr(),
                 lg.kv_cap, lg.kv_dim, lg.ring, lg.kv_k.ptr(), lg.kv_v.ptr())
            };
            let wq = self.upload_tensor(&format!("{base}attn_q.weight"), 44, qd, e, q_scale, 0)?;
            let wk = self.upload_tensor(&format!("{base}attn_k.weight"), 44, kd, e, k_scale, 0)?;
            let wv = if sh.one {
                None
            } else {
                Some(self.upload_tensor(&format!("{base}attn_v.weight"), 44, kd, e, v_scale, 0)?)
            };
            let wo = self.upload_tensor(&format!("{base}attn_output.weight"), 44, e, qd, o_scale, 0)?;
            let wg = self.upload_tensor(&format!("{base}ffn_gate.weight"), 44, g.n_ff_pad, e, g_scale, 0)?;
            let wu = self.upload_tensor(&format!("{base}ffn_up.weight"), 44, g.n_ff_pad, e, u_scale, 0)?;
            let wd = self.upload_tensor(&format!("{base}ffn_down.weight"), 44, e, g.n_ff_pad, d_scale, 0)?;

            // Stage 1: norm + batched Q/K/V, then per-row rope/KV/attention (queued in order).
            self.launch("g4_rms_bf16_rows", (t_count as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(cx_ptr), Arg::Ptr(attn_norm_ptr), Arg::Ptr(cattn_in_ptr),
                Arg::I32(t_i), Arg::I32(e as i32), Arg::F32(eps),
            ])?;
            self.launch("g4_matvec_fp8_rows", (qd as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(wq.ptr), Arg::Ptr(cattn_in_ptr), Arg::Ptr(cq_ptr),
                Arg::I32(qd as i32), Arg::I32(e as i32), Arg::I32(t_i), Arg::F32(q_scale),
            ])?;
            self.launch("g4_matvec_fp8_rows", (kd as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(wk.ptr), Arg::Ptr(cattn_in_ptr), Arg::Ptr(ckraw_ptr),
                Arg::I32(kd as i32), Arg::I32(e as i32), Arg::I32(t_i), Arg::F32(k_scale),
            ])?;
            if let Some(wv) = wv {
                self.launch("g4_matvec_fp8_rows", (kd as u32, 1, 1), (256, 1, 1), &[
                    Arg::Ptr(wv.ptr), Arg::Ptr(cattn_in_ptr), Arg::Ptr(cvraw_ptr),
                    Arg::I32(kd as i32), Arg::I32(e as i32), Arg::I32(t_i), Arg::F32(v_scale),
                ])?;
            }
            let attn_grid = ((sh.n_head as u32) + 7) / 8;
            let rope_table_base = if sh.window > 0 { crope_swa_ptr } else { crope_full_ptr };
            for r in 0..t_count {
                let qrow = cq_ptr + (r * qd * 4) as u64;
                let krow = ckraw_ptr + (r * kd * 4) as u64;
                let vrow = cvraw_ptr + (r * kd * 4) as u64;
                let arow = cattn_ptr + (r * qd * 4) as u64;
                let rope_row = rope_table_base + (r * 256 * 4) as u64;
                self.launch("g4_rope_q", (sh.n_head as u32, 1, 1), (256, 1, 1), &[
                    Arg::Ptr(qrow), Arg::Ptr(q_norm_ptr), Arg::Ptr(rope_row),
                    Arg::I32(sh.n_head as i32), Arg::I32(sh.hd as i32), Arg::I32(sh.rot as i32),
                    Arg::F32(eps),
                ])?;
                let pos_r = pos0 + r;
                let cell = if ring { pos_r % kv_cap } else { pos_r };
                let kcell = kvk_ptr + (cell * kv_dim * 4) as u64;
                let vcell = kvv_ptr + (cell * kv_dim * 4) as u64;
                self.launch("g4_rope_store_kv", (sh.n_kv as u32, 1, 1), (256, 1, 1), &[
                    Arg::Ptr(krow), Arg::Ptr(vrow), Arg::Ptr(k_norm_ptr),
                    Arg::Ptr(kcell), Arg::Ptr(vcell), Arg::Ptr(rope_row),
                    Arg::I32(sh.n_kv as i32), Arg::I32(sh.hd as i32), Arg::I32(sh.rot as i32),
                    Arg::F32(eps), Arg::I32(if sh.one { 1 } else { 0 }),
                ])?;
                self.launch("g4_attention", (attn_grid, 1, 1), (256, 1, 1), &[
                    Arg::Ptr(qrow), Arg::Ptr(kvk_ptr), Arg::Ptr(kvv_ptr), Arg::Ptr(arow),
                    Arg::I32(sh.n_head as i32), Arg::I32(sh.n_kv as i32), Arg::I32(sh.hd as i32),
                    Arg::I32(kv_dim as i32), Arg::I32(kv_cap as i32), Arg::I32(if ring { 1 } else { 0 }),
                    Arg::I32(pos_r as i32), Arg::I32(sh.window as i32),
                ])?;
            }
            self.launch("g4_matvec_fp8_rows", (e as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(wo.ptr), Arg::Ptr(cattn_ptr), Arg::Ptr(cproj_ptr),
                Arg::I32(e as i32), Arg::I32(qd as i32), Arg::I32(t_i), Arg::F32(o_scale),
            ])?;
            self.launch("g4_rms_add_rows", (t_count as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(cx_ptr), Arg::Ptr(cproj_ptr), Arg::Ptr(post_attn_ptr),
                Arg::I32(t_i), Arg::I32(e as i32), Arg::F32(eps),
            ])?;
            self.launch("g4_rms_bf16_rows", (t_count as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(cx_ptr), Arg::Ptr(ffn_norm_ptr), Arg::Ptr(cffn_in_ptr),
                Arg::I32(t_i), Arg::I32(e as i32), Arg::F32(eps),
            ])?;
            self.launch("g4_matvec_fp8_rows", (g.n_ff_pad as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(wg.ptr), Arg::Ptr(cffn_in_ptr), Arg::Ptr(cgate_ptr),
                Arg::I32(g.n_ff_pad as i32), Arg::I32(e as i32), Arg::I32(t_i), Arg::F32(g_scale),
            ])?;
            self.launch("g4_matvec_fp8_rows", (g.n_ff_pad as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(wu.ptr), Arg::Ptr(cffn_in_ptr), Arg::Ptr(cup_ptr),
                Arg::I32(g.n_ff_pad as i32), Arg::I32(e as i32), Arg::I32(t_i), Arg::F32(u_scale),
            ])?;
            self.device.sync()?;

            let gate = self.cgate_g.to_vec_f32(t_count * g.n_ff_pad)?;
            let up = self.cup_g.to_vec_f32(t_count * g.n_ff_pad)?;
            let x_rows = self.cx_g.to_vec_f32(t_count * e)?;
            let mut hmlp = vec![0.0f32; t_count * g.n_ff_pad];
            let mut xq = vec![0.0f32; t_count * e];
            let mut orders: Vec<Vec<(usize, f32)>> = Vec::with_capacity(t_count);
            let pre_w = &self.pre_ffw2[l];
            let router = &self.routers[l];
            for r in 0..t_count {
                for i in 0..g.n_ff_pad {
                    let v = if i < g.n_ff {
                        gelu_tanh(gate[r * g.n_ff_pad + i]) * up[r * g.n_ff_pad + i]
                    } else {
                        0.0
                    };
                    hmlp[r * g.n_ff_pad + i] = bf16_round(v);
                }
                let xr = rms_unweighted(&x_rows[r * e..(r + 1) * e], eps);
                let mut rlog = vec![0.0f32; g.n_expert];
                for ex in 0..g.n_expert {
                    rlog[ex] = dot(&xr, &router[ex * e..(ex + 1) * e]);
                }
                let mut order: Vec<usize> = (0..g.n_expert).collect();
                order.sort_by(|&a, &b| {
                    rlog[b].partial_cmp(&rlog[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b))
                });
                order.truncate(g.n_used);
                let mx = rlog[order[0]];
                let mut weights: Vec<f32> = order.iter().map(|&ex| (rlog[ex] - mx).exp()).collect();
                let wsum: f32 = weights.iter().sum();
                for w in weights.iter_mut() { *w /= wsum; }
                orders.push(order.into_iter().zip(weights).collect());
                let xqv = q8_dequant_row(&xr.iter().zip(pre_w).map(|(&a, &b)| a * b).collect::<Vec<f32>>());
                xq[r * e..(r + 1) * e].copy_from_slice(&xqv);
            }
            self.chmlp_g.copy_from_f32(&hmlp)?;
            self.cxq_g.copy_from_f32(&xq)?;

            // Stage 3: batched down; per-row expert kernels on their row offsets; batched post-FFN.
            self.launch("g4_matvec_fp8_rows", (e as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(wd.ptr), Arg::Ptr(chmlp_ptr), Arg::Ptr(cmlp_ptr),
                Arg::I32(e as i32), Arg::I32(g.n_ff_pad as i32), Arg::I32(t_i), Arg::F32(d_scale),
            ])?;
            self.cexpert_out_g.zero()?;
            let gate_blocks = g.n_ff_exp * (e / 64);
            let up_off = gate_blocks * 36;
            let down_off = 2 * gate_blocks * 36;
            for r in 0..t_count {
                let xqrow = cxq_ptr + (r * e * 4) as u64;
                let outrow = cexpert_out_ptr + (r * e * 4) as u64;
                for &(ex, wt) in &orders[r] {
                    let (ptr, tail) = self.ensure_expert(l as i64, ex as i64)?;
                    self.launch("g4_expert_nvfp4_gelu", (g.n_ff_exp as u32, 1, 1), (256, 1, 1), &[
                        Arg::Ptr(ptr), Arg::Ptr(xqrow), Arg::Ptr(expert_h_ptr),
                        Arg::I32(g.n_ff_exp as i32), Arg::I32(e as i32), Arg::I32((e / 64) as i32),
                        Arg::I32(0), Arg::I32(up_off as i32),
                        Arg::F32(tail.s_gate), Arg::F32(tail.s_up),
                    ])?;
                    self.launch("g4_expert_nvfp4_down", (e as u32, 1, 1), (256, 1, 1), &[
                        Arg::Ptr(ptr), Arg::Ptr(expert_h_ptr), Arg::Ptr(outrow),
                        Arg::I32(e as i32), Arg::I32(g.n_ff_exp as i32), Arg::I32((g.n_ff_exp / 64) as i32),
                        Arg::I32(down_off as i32), Arg::F32(tail.s_down), Arg::F32(wt),
                    ])?;
                }
            }
            let scalar = self.scalars[l];
            self.launch("g4_post_norm_sum_rows", (t_count as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(cmlp_ptr), Arg::Ptr(post_ffw1_ptr), Arg::Ptr(cexpert_out_ptr),
                Arg::Ptr(post_ffw2_ptr), Arg::Ptr(ca_ptr),
                Arg::I32(t_i), Arg::I32(e as i32), Arg::F32(eps),
            ])?;
            self.launch("g4_rms_add_scalar_rows", (t_count as u32, 1, 1), (256, 1, 1), &[
                Arg::Ptr(cx_ptr), Arg::Ptr(ca_ptr), Arg::Ptr(post_ffw_ptr),
                Arg::I32(t_i), Arg::I32(e as i32), Arg::F32(eps), Arg::F32(scalar),
            ])?;
        }
        // Head over the last row only.
        let last_x_ptr = cx_ptr + ((t_count - 1) * e * 4) as u64;
        self.launch("g4_rms_bf16", (1, 1, 1), (256, 1, 1), &[
            Arg::Ptr(last_x_ptr), Arg::Ptr(out_norm_ptr), Arg::Ptr(xn_ptr),
            Arg::I32(e as i32), Arg::F32(eps),
        ])?;
        let out_scales_ptr = self.out_row_scales.ptr();
        let n_vocab = g.n_vocab;
        let wh = self.upload_tensor("output.weight", 44, n_vocab, e, 1.0, out_scales_ptr)?;
        self.launch("g4_matvec_fp8_rowscale", (n_vocab as u32, 1, 1), (256, 1, 1), &[
            Arg::Ptr(wh.ptr), Arg::Ptr(out_scales_ptr), Arg::Ptr(xn_ptr), Arg::Ptr(logits_ptr),
            Arg::I32(n_vocab as i32), Arg::I32(e as i32),
        ])?;
        self.device.sync()?;
        let mut logits = self.logits_g.to_vec_f32(n_vocab)?;
        let cap = self.softcap;
        for v in logits.iter_mut() {
            *v = cap * (*v / cap).tanh();
        }
        self.pos += t_count;
        let _ = t_count;
        Ok(logits)
    }

    /// Hybrid resident-GPU decode (Phase R9.1): all dense projections and expert
    /// projections are queued as CUDA kernels (no sync per matvec); the small nonlinear
    /// operations (attention, GELU, router top-k) run on the host so results stay bit-identical
    /// to the reference path. `BASALT_RUST_LEGACY=1` selects the old host-orchestrated path.
    pub fn forward_token(&mut self, token: i64) -> Result<Vec<f32>, String> {
        if std::env::var("BASALT_RUST_LEGACY").map(|v| v == "1").unwrap_or(false) {
            return self.forward_token_host(token);
        }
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
        let x_host = {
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
        self.x_g.copy_from_f32(&x_host)?;
        let use_gpu_attn = std::env::var("BASALT_RUST_GPU_ATTN").map(|v| v != "0").unwrap_or(true);
        let fast = std::env::var("BASALT_RUST_FAST").map(|v| v == "1").unwrap_or(false);
        let rope_swa_hd = g.hd_swa;
        let rope_swa_rot = rope_swa_hd / 2;
        let rope_full_hd = g.hd_full;
        let rope_full_rot = ((g.partial_rotary * rope_full_hd as f32) / 2.0).round() as usize;
        let make_rope = |hd: usize, rot: usize, base: f64| -> Vec<f32> {
            let mut t = vec![0.0f32; 256];
            for i in 0..rot.min(128) {
                let f = base.powf(-2.0 * i as f64 / hd as f64);
                let ang = pos as f64 * f;
                t[i] = ang.sin() as f32;
                t[rot + i] = ang.cos() as f32;
            }
            t
        };
        if use_gpu_attn {
            let swa_tab = make_rope(rope_swa_hd, rope_swa_rot, g.rope_base_swa);
            let full_tab = make_rope(rope_full_hd, rope_full_rot, g.rope_base);
            self.rope_swa_g.copy_from_f32(&swa_tab)?;
            self.rope_full_g.copy_from_f32(&full_tab)?;
        }
        let prof = std::env::var("BASALT_RUST_PROFILE").is_ok();
        let mut pr = [0f64; 8];
        let st0 = self.stats;
        let tp_all = std::time::Instant::now();
        let x_ptr = self.x_g.ptr();
        let xn_ptr = self.xn_g.ptr();
        let attn_in_ptr = self.attn_in_g.ptr();
        let q_ptr = self.q_g.ptr();
        let kraw_ptr = self.kraw_g.ptr();
        let vraw_ptr = self.vraw_g.ptr();
        let attn_ptr = self.attn_g.ptr();
        let proj_ptr = self.proj_g.ptr();
        let ffn_in_ptr = self.ffn_in_g.ptr();
        let gate_ptr = self.gate_g.ptr();
        let up_ptr = self.up_g.ptr();
        let hmlp_ptr = self.hmlp_g.ptr();
        let mlp_ptr = self.mlp_g.ptr();
        let xq_ptr = self.xq_g.ptr();
        let expert_h_ptr = self.expert_h_g.ptr();
        let expert_out_ptr = self.expert_out_g.ptr();
        let a_ptr = self.a_g.ptr();
        let logits_ptr = self.logits_g.ptr();
        let out_norm_ptr = self.output_norm_g.ptr();
        let rope_swa_ptr = self.rope_swa_g.ptr();
        let rope_full_ptr = self.rope_full_g.ptr();

        for l in 0..g.n_layers {
            let tl = std::time::Instant::now();
            let sh = g.shape(l);
            let qd = sh.n_head * sh.hd;
            let kd = sh.n_kv * sh.hd;
            let group = sh.n_head / sh.n_kv;
            let base = format!("blk.{l}.");
            let (q_scale, k_scale, v_scale, o_scale, g_scale, u_scale, d_scale) = self.layer_scales[l];
            let rope_base = if sh.window > 0 { g.rope_base_swa } else { g.rope_base };
            let (attn_norm_ptr, q_norm_ptr, k_norm_ptr, post_attn_ptr, ffn_norm_ptr, post_ffw_ptr,
                 post_ffw1_ptr, post_ffw2_ptr, kv_cap, kv_dim, ring, kvk_ptr, kvv_ptr) = {
                let lg = &self.gpu_layers[l];
                (lg.attn_norm.ptr(), lg.q_norm.ptr(), lg.k_norm.ptr(), lg.post_attn.ptr(),
                 lg.ffn_norm.ptr(), lg.post_ffw.ptr(), lg.post_ffw1.ptr(), lg.post_ffw2.ptr(),
                 lg.kv_cap, lg.kv_dim, lg.ring, lg.kv_k.ptr(), lg.kv_v.ptr())
            };
            let wq = self.upload_tensor(&format!("{base}attn_q.weight"), 44, qd, e, q_scale, 0)?;
            let wk = self.upload_tensor(&format!("{base}attn_k.weight"), 44, kd, e, k_scale, 0)?;
            let wv = if sh.one {
                None
            } else {
                Some(self.upload_tensor(&format!("{base}attn_v.weight"), 44, kd, e, v_scale, 0)?)
            };
            let wo = self.upload_tensor(&format!("{base}attn_output.weight"), 44, e, qd, o_scale, 0)?;
            let wg = self.upload_tensor(&format!("{base}ffn_gate.weight"), 44, g.n_ff_pad, e, g_scale, 0)?;
            let wu = self.upload_tensor(&format!("{base}ffn_up.weight"), 44, g.n_ff_pad, e, u_scale, 0)?;
            let wd = self.upload_tensor(&format!("{base}ffn_down.weight"), 44, e, g.n_ff_pad, d_scale, 0)?;

            // Stage 1 on GPU: attention input norm and Q/K/V projections.
            self.launch("g4_rms_bf16", (1, 1, 1), (256, 1, 1), &[
                Arg::Ptr(x_ptr), Arg::Ptr(attn_norm_ptr), Arg::Ptr(attn_in_ptr),
                Arg::I32(e as i32), Arg::F32(eps),
            ])?;
            self.launch_fp8_mv(fast, wq.ptr, attn_in_ptr, q_ptr, qd, e, q_scale)?;
            self.launch_fp8_mv(fast, wk.ptr, attn_in_ptr, kraw_ptr, kd, e, k_scale)?;
            if let Some(wv) = wv {
                self.launch_fp8_mv(fast, wv.ptr, attn_in_ptr, vraw_ptr, kd, e, v_scale)?;
            }
            if use_gpu_attn {
                let rope_tab_ptr = if sh.window > 0 { rope_swa_ptr } else { rope_full_ptr };
                self.launch("g4_rope_q", (sh.n_head as u32, 1, 1), (256, 1, 1), &[
                    Arg::Ptr(q_ptr), Arg::Ptr(q_norm_ptr), Arg::Ptr(rope_tab_ptr),
                    Arg::I32(sh.n_head as i32), Arg::I32(sh.hd as i32), Arg::I32(sh.rot as i32),
                    Arg::F32(eps),
                ])?;
                let cell = if ring { pos % kv_cap } else { pos };
                let kcell_ptr = kvk_ptr + (cell * kv_dim * 4) as u64;
                let vcell_ptr = kvv_ptr + (cell * kv_dim * 4) as u64;
                self.launch("g4_rope_store_kv", (sh.n_kv as u32, 1, 1), (256, 1, 1), &[
                    Arg::Ptr(kraw_ptr), Arg::Ptr(vraw_ptr), Arg::Ptr(k_norm_ptr),
                    Arg::Ptr(kcell_ptr), Arg::Ptr(vcell_ptr), Arg::Ptr(rope_tab_ptr),
                    Arg::I32(sh.n_kv as i32), Arg::I32(sh.hd as i32), Arg::I32(sh.rot as i32),
                    Arg::F32(eps), Arg::I32(if sh.one { 1 } else { 0 }),
                ])?;
                let attn_grid = ((sh.n_head as u32) + 7) / 8;
                self.launch("g4_attention", (attn_grid, 1, 1), (256, 1, 1), &[
                    Arg::Ptr(q_ptr), Arg::Ptr(kvk_ptr), Arg::Ptr(kvv_ptr), Arg::Ptr(attn_ptr),
                    Arg::I32(sh.n_head as i32), Arg::I32(sh.n_kv as i32), Arg::I32(sh.hd as i32),
                    Arg::I32(kv_dim as i32), Arg::I32(kv_cap as i32), Arg::I32(if ring { 1 } else { 0 }),
                    Arg::I32(pos as i32), Arg::I32(sh.window as i32),
                ])?;
                if prof { pr[0] += tl.elapsed().as_secs_f64(); }
            } else {
                self.device.sync()?;
                if prof { pr[0] += tl.elapsed().as_secs_f64(); }
                let th = std::time::Instant::now();
            let mut q = self.q_g.to_vec_f32(qd)?;
            let k_raw = self.kraw_g.to_vec_f32(kd)?;
            let v_raw = if sh.one { Vec::new() } else { self.vraw_g.to_vec_f32(kd)? };
            for h in 0..sh.n_head {
                let row = &mut q[h * sh.hd..(h + 1) * sh.hd];
                let normed = rms_weighted(row, &self.q_norms[l], eps);
                row.copy_from_slice(&normed);
                rope_partial(row, pos, sh.hd, sh.rot, rope_base);
            }
            let mut kvec = vec![0.0f32; kd];
            let mut vvec = vec![0.0f32; kd];
            if sh.one {
                for h in 0..sh.n_kv {
                    let raw = &k_raw[h * sh.hd..(h + 1) * sh.hd];
                    let vn = rms_unweighted(raw, eps);
                    vvec[h * sh.hd..(h + 1) * sh.hd].copy_from_slice(&vn);
                    let mut kn: Vec<f32> = vn.iter().zip(&self.k_norms[l]).map(|(&a, &b)| a * b).collect();
                    rope_partial(&mut kn, pos, sh.hd, sh.rot, rope_base);
                    kvec[h * sh.hd..(h + 1) * sh.hd].copy_from_slice(&kn);
                }
            } else {
                for h in 0..sh.n_kv {
                    let raw = &k_raw[h * sh.hd..(h + 1) * sh.hd];
                    let mut kn = rms_weighted(raw, &self.k_norms[l], eps);
                    rope_partial(&mut kn, pos, sh.hd, sh.rot, rope_base);
                    kvec[h * sh.hd..(h + 1) * sh.hd].copy_from_slice(&kn);
                    let rawv = &v_raw[h * sh.hd..(h + 1) * sh.hd];
                    let vn = rms_unweighted(rawv, eps);
                    vvec[h * sh.hd..(h + 1) * sh.hd].copy_from_slice(&vn);
                }
            }
            for v in kvec.iter_mut() { *v = f16_round(*v); }
            for v in vvec.iter_mut() { *v = f16_round(*v); }
            self.kv[l].write(pos, &kvec, &vvec);
            let lo = if sh.window > 0 { (pos + 1).saturating_sub(sh.window) } else { 0 };
            let mut attn_out = vec![0.0f32; qd];
            {
                let kv = &self.kv[l];
                for h in 0..sh.n_head {
                    let qh = &q[h * sh.hd..(h + 1) * sh.hd];
                    let kvh = h / group;
                    let mut scores = Vec::with_capacity(pos + 1 - lo);
                    for j in lo..=pos {
                        let kr = kv.key(j, kvh, sh.hd);
                        scores.push(dot(qh, kr));
                    }
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for sc in scores.iter_mut() {
                        *sc = (*sc - mx).exp();
                        sum += *sc;
                    }
                    let inv = 1.0 / sum;
                    let out = &mut attn_out[h * sh.hd..(h + 1) * sh.hd];
                    for (idx, j) in (lo..=pos).enumerate() {
                        let w = scores[idx] * inv;
                        let vr = kv.value(j, kvh, sh.hd);
                        for d in 0..sh.hd {
                            out[d] += w * vr[d];
                        }
                    }
                }
            }
            bf16_round_vec(&mut attn_out);
            if prof { pr[1] += th.elapsed().as_secs_f64(); }
            self.attn_g.copy_from_f32(&attn_out)?;
            }
            let th2 = std::time::Instant::now();

            // Stage 2 on GPU: attention output, residual, dense MLP gate/up, router logits.
            self.launch_fp8_mv(fast, wo.ptr, attn_ptr, proj_ptr, e, qd, o_scale)?;
            self.launch("g4_rms_add", (1, 1, 1), (256, 1, 1), &[
                Arg::Ptr(x_ptr), Arg::Ptr(proj_ptr), Arg::Ptr(post_attn_ptr),
                Arg::I32(e as i32), Arg::F32(eps),
            ])?;
            self.launch("g4_rms_bf16", (1, 1, 1), (256, 1, 1), &[
                Arg::Ptr(x_ptr), Arg::Ptr(ffn_norm_ptr), Arg::Ptr(ffn_in_ptr),
                Arg::I32(e as i32), Arg::F32(eps),
            ])?;
            self.launch_fp8_mv(fast, wg.ptr, ffn_in_ptr, gate_ptr, g.n_ff_pad, e, g_scale)?;
            self.launch_fp8_mv(fast, wu.ptr, ffn_in_ptr, up_ptr, g.n_ff_pad, e, u_scale)?;
            self.device.sync()?;
            if prof { pr[2] += th2.elapsed().as_secs_f64(); }
            let th3 = std::time::Instant::now();
            let gate = self.gate_g.to_vec_f32(g.n_ff_pad)?;
            let up = self.up_g.to_vec_f32(g.n_ff_pad)?;
            let x_vec = self.x_g.to_vec_f32(e)?;
            let mut hmlp = vec![0.0f32; g.n_ff_pad];
            for i in 0..g.n_ff_pad {
                hmlp[i] = if i < g.n_ff { gelu_tanh(gate[i]) * up[i] } else { 0.0 };
            }
            bf16_round_vec(&mut hmlp);
            self.hmlp_g.copy_from_f32(&hmlp)?;
            let xr = rms_unweighted(&x_vec, eps);
            let mut router_logits = vec![0.0f32; g.n_expert];
            {
                let router = &self.routers[l];
                for ex in 0..g.n_expert {
                    router_logits[ex] = dot(&xr, &router[ex * e..(ex + 1) * e]);
                }
            }
            let mut order: Vec<usize> = (0..g.n_expert).collect();
            order.sort_by(|&a, &b| {
                router_logits[b].partial_cmp(&router_logits[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b))
            });
            order.truncate(g.n_used);
            let mx = router_logits[order[0]];
            let mut weights: Vec<f32> = order.iter().map(|&ex| (router_logits[ex] - mx).exp()).collect();
            let wsum: f32 = weights.iter().sum();
            for w in weights.iter_mut() { *w /= wsum; }
            let xq_host = {
                let mut v: Vec<f32> = xr.iter().zip(&self.pre_ffw2[l]).map(|(&a, &b)| a * b).collect();
                v = q8_dequant_row(&v);
                v
            };
            if prof { pr[3] += th3.elapsed().as_secs_f64(); }
            let th4 = std::time::Instant::now();

            // Stage 3 on GPU: down projection; resident experts on GPU, misses on CPU.
            self.launch_fp8_mv(fast, wd.ptr, hmlp_ptr, mlp_ptr, e, g.n_ff_pad, d_scale)?;
            if g.moe() {
                self.expert_out_g.zero()?;
                self.xq_g.copy_from_f32(&xq_host)?;
                let gate_blocks = g.n_ff_exp * (e / 64);
                let up_off = gate_blocks * 36;
                let down_off = 2 * gate_blocks * 36;
                let row_gu = (e / 64) * 36;
                let mut gout = vec![0.0f32; g.n_ff_exp];
                let mut uout = vec![0.0f32; g.n_ff_exp];
                let mut eh = vec![0.0f32; g.n_ff_exp];
                let mut ed = vec![0.0f32; e];
                let mut cpu_out = vec![0.0f32; e];
                let mut cpu_used = false;
                for (&ex, &wt) in order.iter().zip(&weights) {
                    let key = (l as i64, ex as i64);
                    let resident = self.expert_map.contains_key(&key);
                    let use_cpu = !resident
                        && std::env::var("BASALT_RUST_CPU_EXPERTS").map(|v| v == "1").unwrap_or(false);
                    if !use_cpu {
                        let (ptr, tail) = self.ensure_expert(l as i64, ex as i64)?;
                        self.launch_expert_gu(fast, ptr, xq_ptr, expert_h_ptr, g.n_ff_exp, e,
                            e / 64, up_off, tail.s_gate, tail.s_up)?;
                        self.launch_expert_dn(fast, ptr, expert_h_ptr, expert_out_ptr, e,
                            g.n_ff_exp, g.n_ff_exp / 64, down_off, tail.s_down, wt)?;
                    } else {
                        let (off, len) = self.pack.expert_span(l as i64, ex as i64)?;
                        let sec = self.pack.experts_bytes()?;
                        let blob = &sec[off..off + len];
                        let tail = Nvfp4Tail::read(blob);
                        basalt_cpu::nvfp4_matvec_pair_tree(
                            blob, 0, up_off, g.n_ff_exp, e, &xq_host,
                            &mut gout, &mut uout,
                        );
                        for i in 0..g.n_ff_exp {
                            let gv = gout[i] * tail.s_gate;
                            let uv = uout[i] * tail.s_up;
                            eh[i] = gelu_tanh(gv) * uv;
                        }
                        basalt_cpu::nvfp4_matvec_tree(blob, down_off, e, g.n_ff_exp, &eh, &mut ed);
                        for i in 0..e {
                            cpu_out[i] += (wt * ed[i]) * tail.s_down;
                        }
                        cpu_used = true;
                        let _ = row_gu;
                    }
                }
                if std::env::var("BASALT_RUST_CPU_EXPERTS").map(|v| v == "1").unwrap_or(false) {
                    self.stats.cpu_experts += order.iter().filter(|&&ex| !self.expert_map.contains_key(&(l as i64, ex as i64))).count() as u64;
                }
                if cpu_used {
                    self.gate_g.copy_from_f32(&cpu_out)?;
                    self.launch("g4_add_inplace", (1, 1, 1), (256, 1, 1), &[
                        Arg::Ptr(expert_out_ptr), Arg::Ptr(gate_ptr), Arg::I32(e as i32),
                    ])?;
                }
                let scalar = self.scalars[l];
                self.launch("g4_post_norm_sum", (1, 1, 1), (256, 1, 1), &[
                    Arg::Ptr(mlp_ptr), Arg::Ptr(post_ffw1_ptr), Arg::Ptr(expert_out_ptr),
                    Arg::Ptr(post_ffw2_ptr), Arg::Ptr(a_ptr), Arg::I32(e as i32), Arg::F32(eps),
                ])?;
                self.launch("g4_rms_add_scalar", (1, 1, 1), (256, 1, 1), &[
                    Arg::Ptr(x_ptr), Arg::Ptr(a_ptr), Arg::Ptr(post_ffw_ptr),
                    Arg::I32(e as i32), Arg::F32(eps), Arg::F32(scalar),
                ])?;
            } else {
                let scalar = self.scalars[l];
                self.launch("g4_rms_add_scalar", (1, 1, 1), (256, 1, 1), &[
                    Arg::Ptr(x_ptr), Arg::Ptr(mlp_ptr), Arg::Ptr(post_ffw_ptr),
                    Arg::I32(e as i32), Arg::F32(eps), Arg::F32(scalar),
                ])?;
            }
            if prof {
                self.device.sync()?;
                pr[4] += th4.elapsed().as_secs_f64();
            }
        }
        self.launch("g4_rms_bf16", (1, 1, 1), (256, 1, 1), &[
            Arg::Ptr(x_ptr), Arg::Ptr(out_norm_ptr), Arg::Ptr(xn_ptr),
            Arg::I32(e as i32), Arg::F32(eps),
        ])?;
        let out_scales_ptr = self.out_row_scales.ptr();
        let n_vocab = g.n_vocab;
        let wh = self.upload_tensor("output.weight", 44, n_vocab, e, 1.0, out_scales_ptr)?;
        self.launch_fp8_rowscale(fast, wh.ptr, out_scales_ptr, xn_ptr, logits_ptr, n_vocab, e)?;
        self.device.sync()?;
        let mut logits = self.logits_g.to_vec_f32(n_vocab)?;
        let cap = self.softcap;
        for v in logits.iter_mut() {
            *v = cap * (*v / cap).tanh();
        }
        self.pos += 1;
        if prof {
            let st = self.stats;
            eprintln!("PROF total={:.1}ms stage1+sync={:.1} host_attn={:.1} stage2+sync={:.1} host_mlp={:.1} stage3+sync={:.1} expert_ensure={:.1} loads={} hits={}",
                tp_all.elapsed().as_secs_f64()*1e3, pr[0]*1e3, pr[1]*1e3, pr[2]*1e3, pr[3]*1e3, pr[4]*1e3, pr[6]*1e3, st.expert_loads-st0.expert_loads, st.vram_hits-st0.vram_hits);
        }
        Ok(logits)
    }

    #[allow(dead_code)]
    pub fn forward_token_host(&mut self, token: i64) -> Result<Vec<f32>, String> {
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




