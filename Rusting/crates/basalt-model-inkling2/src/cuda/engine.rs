use super::KERNEL_SRC;
use crate::pack::{Geometry, Inkling2Pack, TensorEntry, K_PROJ, K_PROJ_KV, K_ROW_K, K_ROW_V};
use basalt_cuda::{Arg, Device, DeviceBuffer, Function, Program};
use basalt_quant::{f16_to_f32, Nvfp4Tail};
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;


const STREAMS: usize = 4;
const MAX_MIX: usize = 6;

#[derive(Debug, Clone, Copy, Default)]
pub struct CudaStats {
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub ssd_reads: u64,
    pub expert_loads: u64,
    pub cpu_experts: u64,
    pub cpu_ns: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Buf {
    X0 = 0,
    Pre,
    I12a,
    I12b,
    BankOut,
    I18,
    H0,
    H1,
}
const NBUF: usize = 8;

#[derive(Clone)]
struct Step {
    visit: usize,
    hid: Buf,
    out: Buf,
    blocks: Vec<Buf>,
    msgs: bool,
    bank: [Buf; 2],
}

struct Walk {
    steps: Vec<Step>,
    final_hid: Buf,
    blocks: Vec<Buf>,
}

fn build_walk(g: &Geometry) -> Result<Walk, String> {
    if g.block == 0
        || g.loop_start != g.block
        || g.loop_end - g.loop_start != 2 * g.block
        || g.n_layers - g.loop_end != g.block
        || g.loop_passes == 0
    {
        return Err("the forward takes a prelude of one block, a loop of two blocks and a coda of one block".into());
    }
    let mut steps = Vec::new();
    let mut blocks: Vec<Buf> = Vec::new();
    let mut pre_blocks: Vec<Buf> = Vec::new();
    let mut hid = Buf::X0;
    let mid = |pass: usize| if pass % 2 == 1 { Buf::I12b } else { Buf::I12a };
    for (i, v) in g.visits.iter().enumerate() {
        let l = v.layer;
        if l == g.loop_start {
            if v.pass == 0 {
                pre_blocks = blocks.clone();
            } else {
                blocks = pre_blocks.clone();
            }
        }
        let mut s = Step {
            visit: i,
            hid,
            out: Buf::H0,
            blocks: blocks.clone(),
            msgs: v.pass > 0,
            bank: [Buf::X0, Buf::X0],
        };
        if v.pass > 0 {
            s.bank = [mid(v.pass - 1), Buf::BankOut];
        }
        let nx = g.visits.get(i + 1);
        if let Some(nx) = nx {
            if nx.layer == g.loop_start {
                s.out = if nx.pass == 0 { Buf::Pre } else { Buf::BankOut };
            } else if nx.layer == g.loop_start + g.block {
                s.out = mid(nx.pass);
            } else if nx.layer == g.loop_end {
                s.out = Buf::I18;
            } else {
                s.out = if hid == Buf::H0 { Buf::H1 } else { Buf::H0 };
            }
        } else {
            s.out = if hid == Buf::H0 { Buf::H1 } else { Buf::H0 };
        }
        steps.push(s);
        if g.boundary(l) {
            blocks.push(hid);
        }
        hid = if nx.map(|n| n.layer == g.loop_start).unwrap_or(false) {
            Buf::Pre
        } else {
            steps.last().unwrap().out
        };
    }
    if blocks.len() + 1 > MAX_MIX {
        return Err("more finished blocks than a mix reads".into());
    }
    Ok(Walk { steps, final_hid: hid, blocks })
}

struct LayerWeights {
    full: bool,
    norms: [Vec<f32>; 3],
    attn_query: Option<Vec<f32>>,
    q_clip: Vec<f32>,
    r_clip: Vec<f32>,
    rel_table: Vec<f32>,
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    attn_post_conv: Vec<f32>,
    ffn_post_conv: Vec<f32>,
    ffn_query: Vec<f32>,
    ffn_norm: Vec<f32>,
    router: Vec<f32>,
    router_bias: Vec<f32>,
    ctrl_down: Vec<Vec<f32>>,
    ctrl_gain: Vec<Vec<f32>>,
    ctrl_forget: Vec<Vec<f32>>,
}

struct VisitKv {
    ring: bool,
    cap: usize,
    kv_dim: usize,
    k: Vec<f32>,
    v: Vec<f32>,
    ring_k: VecDeque<Vec<f32>>,
    ring_v: VecDeque<Vec<f32>>,
    ring_a: VecDeque<Vec<f32>>,
    ring_m: VecDeque<Vec<f32>>,
}

impl VisitKv {
    fn new(ring: bool, window: usize, kv_dim: usize) -> Self {
        Self {
            ring,
            cap: if ring { window } else { 0 },
            kv_dim,
            k: Vec::new(),
            v: Vec::new(),
            ring_k: VecDeque::new(),
            ring_v: VecDeque::new(),
            ring_a: VecDeque::new(),
            ring_m: VecDeque::new(),
        }
    }
    fn ensure_cell(&mut self, pos: usize) -> usize {
        if self.ring {
            if self.k.is_empty() {
                self.k.resize(self.cap * self.kv_dim, 0.0);
                self.v.resize(self.cap * self.kv_dim, 0.0);
            }
            pos % self.cap
        } else {
            let need = (pos + 1) * self.kv_dim;
            if self.k.len() < need {
                self.k.resize(need, 0.0);
                self.v.resize(need, 0.0);
            }
            pos
        }
    }
    fn write_kv(&mut self, pos: usize, k: &[f32], v: &[f32]) {
        let cell = self.ensure_cell(pos);
        let off = cell * self.kv_dim;
        self.k[off..off + self.kv_dim].copy_from_slice(k);
        self.v[off..off + self.kv_dim].copy_from_slice(v);
    }
    fn cell(&self, pos: usize) -> usize {
        if self.ring { pos % self.cap } else { pos }
    }
    fn key(&self, pos: usize, g: usize) -> &[f32] {
        let off = self.cell(pos) * self.kv_dim + g * 128;
        &self.k[off..off + 128]
    }
    fn value(&self, pos: usize, g: usize) -> &[f32] {
        let off = self.cell(pos) * self.kv_dim + g * 128;
        &self.v[off..off + 128]
    }
}

fn push_ring(r: &mut VecDeque<Vec<f32>>, v: Vec<f32>) {
    if r.len() == 3 {
        r.pop_front();
    }
    r.push_back(v);
}

fn ring_back<'a>(r: &'a VecDeque<Vec<f32>>, j: usize) -> Option<&'a [f32]> {
    if j == 0 || r.len() < j {
        None
    } else {
        Some(r[r.len() - j].as_slice())
    }
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7fffff;
    if (bits & 0x7fffffff) > 0x7f800000 {
        return sign | 0x7e00;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = mant | 0x800000;
        let shift = (14 - exp) as u32;
        let mut half = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (half & 1) != 0) {
            half += 1;
        }
        return sign | (half as u16);
    }
    let mut half = ((exp as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (half & 1) != 0) {
        half += 1;
    }
    sign | (half as u16)
}

fn f16_round(v: f32) -> f32 {
    f16_to_f32(f32_to_f16_bits(v))
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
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

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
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

fn quantize_bf16_to_q8_0(bytes: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
    if cols % 32 != 0 {
        return Err("q8_0 columns must be a multiple of 32".into());
    }
    let nb = cols / 32;
    let row_bytes = nb * 34;
    if bytes.len() < rows * cols * 2 {
        return Err("bf16 tensor is short".into());
    }
    let mut out = vec![0u8; rows * row_bytes];
    let mut vals = [0.0f32; 32];
    for r in 0..rows {
        let src = &bytes[r * cols * 2..(r + 1) * cols * 2];
        let dst = &mut out[r * row_bytes..(r + 1) * row_bytes];
        for b in 0..nb {
            let mut amax = 0.0f32;
            for j in 0..32 {
                let off = (b * 32 + j) * 2;
                let v = bf16_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
                vals[j] = v;
                amax = amax.max(v.abs());
            }
            let d = amax / 127.0;
            let bits = if amax == 0.0 { 0 } else { f32_to_f16_bits(d) };
            let dh = if bits == 0 { 0.0 } else { f16_to_f32(bits) };
            dst[b * 34] = (bits & 0xff) as u8;
            dst[b * 34 + 1] = (bits >> 8) as u8;
            for j in 0..32 {
                let q = if amax == 0.0 || dh == 0.0 {
                    0i8
                } else {
                    (vals[j] / dh).round().clamp(-127.0, 127.0) as i8
                };
                dst[b * 34 + 2 + j] = q as u8;
            }
        }
    }
    Ok(out)
}

fn mix_states_refs(states: &[&[f32]], query: &[f32], eps: f32) -> Vec<f32> {
    let e = states[0].len();
    let scale = 1.0 / (e as f32).sqrt();
    let norms: Vec<f32> = states.iter().map(|s| rms_inv(s, eps)).collect();
    let scores: Vec<f32> = states
        .iter()
        .enumerate()
        .map(|(i, s)| dot(query, s) * norms[i] * scale)
        .collect();
    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut ws: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
    let sum: f32 = ws.iter().sum();
    for w in ws.iter_mut() {
        *w /= sum;
    }
    let mut out = vec![0.0f32; e];
    for (i, s) in states.iter().enumerate() {
        let w = ws[i] * norms[i];
        for j in 0..e {
            out[j] += w * s[j];
        }
    }
    out
}

#[derive(Clone, Copy, Debug)]
struct GpuQ8 {
    ptr: u64,
    rows: usize,
    cols: usize,
}

struct ExpertSlot {
    key: (i64, i64),
    last: u64,
}

pub struct Inkling2CudaEngine {
    pack: Inkling2Pack,
    geometry: Geometry,
    walk: Walk,
    device: Device,
    program: Program,
    q8_mats: HashMap<String, GpuQ8>,
    mat_bufs: Vec<DeviceBuffer>,
    x_bufs: [DeviceBuffer; 3],
    y_buf: DeviceBuffer,
    proj_buf: DeviceBuffer,
    h_buf: DeviceBuffer,
    out_buf: DeviceBuffer,
    head_q8: DeviceBuffer,
    layers: Vec<Rc<LayerWeights>>,
    embed_norm: Vec<f32>,
    output_norm: Vec<f32>,
    output_query: Vec<f32>,
    msg_queries: Vec<Vec<f32>>,
    visit_kv: Vec<VisitKv>,
    expert_vram: DeviceBuffer,
    expert_nv_slots: usize,
    expert_slot_bytes_nv: usize,
    expert_slot_bytes_mx: usize,
    expert_slots: Vec<Option<ExpertSlot>>,
    expert_map: HashMap<(i64, i64), usize>,
    expert_tick: u64,
    expert_ram_budget: usize,
    expert_ram_bytes: usize,
    expert_ram: HashMap<(i64, i64), Vec<u8>>,
    expert_ram_order: VecDeque<(i64, i64)>,
    expert_use_counts: Vec<u32>,
    stats: CudaStats,
    max_context: usize,
    pub pos: usize,
}

impl Inkling2CudaEngine {
    pub fn open(path: impl AsRef<std::path::Path>, max_context: usize) -> Result<Self, String> {
        if max_context == 0 {
            return Err("max_context must be positive".into());
        }
        let pack = Inkling2Pack::open(path)?;
        let g = pack.geometry.clone();
        let walk = build_walk(&g)?;
        let device = Device::new().map_err(|e| format!("CUDA init: {e}"))?;
        let program = device
            .compile(KERNEL_SRC, "86")
            .map_err(|e| format!("NVRTC Inkling2 kernels: {e}"))?;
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
        let read_bf16 = |name: &str, want: usize| -> Result<Vec<f32>, String> {
            let t = pack.tensor(name)?;
            if t.info.type_id != 30 || t.bytes != (want * 2) as u64 {
                return Err(format!("{name} is not BF16 of {want} values"));
            }
            let b = pack.tensor_bytes(name)?;
            let mut out = Vec::with_capacity(want);
            for c in b.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(out)
        };
        let e = g.n_embd;
        let rank = g.gate_rank;
        let embed_norm = read_f32("token_embd_norm.weight", e)?;
        let output_norm = read_f32("output_norm.weight", e)?;
        let output_query = read_f32("output_res_query.weight", e)?;
        let core = g.loop_end - g.loop_start;
        let mut msg_queries: Vec<Vec<f32>> = Vec::with_capacity(core * STREAMS);
        for l in g.loop_start..g.loop_end {
            let q = read_f32(&format!("blk.{l}.loop_msg_query.weight"), STREAMS * e)?;
            for s in 0..STREAMS {
                msg_queries.push(q[s * e..(s + 1) * e].to_vec());
            }
        }
        let mut layers = Vec::with_capacity(g.n_layers);
        for l in 0..g.n_layers {
            let b = format!("blk.{l}.");
            let full = !g.swa[l];
            let attn_norm = if full {
                Vec::new()
            } else {
                read_f32(&format!("{b}attn_norm.weight"), e)?
            };
            let norms = if full {
                [
                    read_f32(&format!("{b}attn_q_inp_norm.weight"), e)?,
                    read_f32(&format!("{b}attn_k_inp_norm.weight"), e)?,
                    read_f32(&format!("{b}attn_v_inp_norm.weight"), e)?,
                ]
            } else {
                [attn_norm.clone(), attn_norm.clone(), attn_norm.clone()]
            };
            let attn_query = if l > 0 {
                Some(read_f32(&format!("{b}attn_res_query.weight"), (if full { 3 } else { 1 }) * e)?)
            } else {
                None
            };
            let q_clip = read_f32(&format!("{b}attn_q_clip.weight"), 24 * 128)?;
            let r_clip = read_f32(&format!("{b}attn_rel_clip.weight"), 24 * 16)?;
            let rel_table = read_f32(&format!("{b}attn_rel_bias.weight"), 16 * 1024)?;
            let k_conv = read_f32(&format!("{b}attn_k_conv.weight"), 1024 * 4)?;
            let v_conv = read_f32(&format!("{b}attn_v_conv.weight"), 1024 * 4)?;
            let attn_post_conv = read_f32(&format!("{b}attn_post_conv.weight"), e * 4)?;
            let ffn_post_conv = read_f32(&format!("{b}ffn_post_conv.weight"), e * 4)?;
            let ffn_query = read_f32(&format!("{b}ffn_res_query.weight"), e)?;
            let ffn_norm = read_f32(&format!("{b}ffn_norm.weight"), e)?;
            let router = read_f32(&format!("{b}ffn_gate_inp.weight"), g.n_expert * e)?;
            let router_bias = read_f32(&format!("{b}exp_probs_b.bias"), g.n_expert)?;
            let (ctrl_down, ctrl_gain, ctrl_forget) = if g.looped(l) {
                let mut cd = Vec::with_capacity(STREAMS);
                let mut cg = Vec::with_capacity(STREAMS);
                let mut cf = Vec::with_capacity(STREAMS);
                for s in 0..STREAMS {
                    let name = ["q", "k", "v", "ffn"][s];
                    let c = format!("{b}loop_{name}_ctrl_");
                    cd.push(read_bf16(&format!("{c}down.weight"), rank * 2 * e)?);
                    cg.push(read_bf16(&format!("{c}gain.weight"), e * rank)?);
                    cf.push(read_bf16(&format!("{c}forget.weight"), e * rank)?);
                }
                (cd, cg, cf)
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            };
            layers.push(Rc::new(LayerWeights {
                full,
                norms,
                attn_query,
                q_clip,
                r_clip,
                rel_table,
                k_conv,
                v_conv,
                attn_post_conv,
                ffn_post_conv,
                ffn_query,
                ffn_norm,
                router,
                router_bias,
                ctrl_down,
                ctrl_gain,
                ctrl_forget,
            }));
        }
        let head_q8_bytes = {
            let t = pack.tensor("output.weight")?;
            if t.info.type_id != 30
                || t.info.shape.len() != 2
                || t.info.shape[0] as usize != e
                || t.info.shape[1] as usize != g.n_vocab
            {
                return Err("output.weight is not BF16 [n_embd][n_vocab]".into());
            }
            let raw = pack.tensor_bytes("output.weight")?;
            quantize_bf16_to_q8_0(raw, g.n_vocab, e)?
        };
        let head_q8 = device
            .buffer_from_bytes(&head_q8_bytes)
            .map_err(|e| format!("head q8 upload: {e}"))?;
        drop(head_q8_bytes);

        let (free, _total) = device.mem_info().map_err(|e| format!("mem_info: {e}"))?;
        let env_mb = |k: &str, default: usize| -> usize {
            std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(default)
        };
        let mut nv_len = 0usize;
        let mut mx_len = 0usize;
        for l in 0..g.n_layers {
            let is_mx = pack.experts_layout.layers[l].gu_type == 46;
            if let Ok((_, len)) = pack.expert_span(l as i64, 0) {
                if is_mx { mx_len = mx_len.max(len); } else { nv_len = nv_len.max(len); }
            }
        }
        if nv_len == 0 { nv_len = pack.experts_layout.max_blob() as usize; }
        if mx_len == 0 { mx_len = pack.experts_layout.max_blob() as usize; }
        let slot_nv = nv_len.div_ceil(256) * 256;
        let slot_mx = mx_len.div_ceil(256) * 256;
        let want_vram = env_mb("BASALT_RUST_EXPERT_VRAM_MB", 5120) * 1024 * 1024;
        let reserve = env_mb("BASALT_RUST_VRAM_RESERVE_MB", 1024) * 1024 * 1024;
        let vram_budget = want_vram.min(free.saturating_sub(reserve));
        let ram_budget = env_mb("BASALT_RUST_EXPERT_RAM_MB", 4096) * 1024 * 1024;
        let is_mx_layer = |l: i64| -> bool {
            l >= 0 && (l as usize) < pack.experts_layout.layers.len()
                && pack.experts_layout.layers[l as usize].gu_type == 46
        };
        let prof: Option<(std::path::PathBuf, Vec<(i64, i64)>)> = {
            let mut out = None;
            if g.n_layers == 24 && g.n_expert == 128 {
                let mut cands: Vec<std::path::PathBuf> = Vec::new();
                if let Ok(cwd) = std::env::current_dir() {
                    let mut p = cwd;
                    loop {
                        cands.push(p.join("data").join("profiles").join("inkling2-24x128.prof"));
                        if !p.pop() { break; }
                    }
                }
                if let Ok(exe) = std::env::current_exe() {
                    let mut p = exe.parent().map(|x| x.to_path_buf());
                    while let Some(d) = p {
                        cands.push(d.join("data").join("profiles").join("inkling2-24x128.prof"));
                        p = d.parent().map(|x| x.to_path_buf());
                    }
                }
                if let Some(pp) = cands.into_iter().find(|x| x.is_file()) {
                    if let Ok(raw) = std::fs::read(&pp) {
                        if raw.len() >= 20 {
                            let rd = |o: usize| u32::from_le_bytes([raw[o], raw[o+1], raw[o+2], raw[o+3]]);
                            let nl = rd(4) as usize; let ne = rd(8) as usize; let n_ranked = rd(16) as usize;
                            if nl == g.n_layers && ne == g.n_expert && raw.len() >= 20 + n_ranked * 4 {
                                let mut pairs = Vec::with_capacity(n_ranked);
                                for i in 0..n_ranked {
                                    let o = 20 + i * 4;
                                    let l = u16::from_le_bytes([raw[o], raw[o+1]]) as i64;
                                    let e = u16::from_le_bytes([raw[o+2], raw[o+3]]) as i64;
                                    pairs.push((l, e));
                                }
                                out = Some((pp, pairs));
                            }
                        }
                    }
                }
            }
            out
        };
        let (mut n_nv, mut n_mx) = (0usize, 0usize);
        if let Some((_, pairs)) = &prof {
            // Fixed point: the MXFP8 pool must cover the MX experts that appear in the
            // top-ranked prefix (x NV slots + y MX slots); the rest of the budget is NV slots.
            let mut y = 0usize;
            for _ in 0..16 {
                let cost_y = y.saturating_mul(slot_mx);
                if cost_y > vram_budget { y = 0; break; }
                let x = (vram_budget - cost_y) / slot_nv;
                let n = (x + y).min(pairs.len());
                let mx = pairs[..n].iter().filter(|&&(l, _)| is_mx_layer(l)).count();
                if mx <= y { break; }
                y = mx;
            }
            if y.saturating_mul(slot_mx) <= vram_budget {
                n_mx = y;
                n_nv = (vram_budget - n_mx * slot_mx) / slot_nv;
            }
        }
        if n_nv + n_mx == 0 {
            n_mx = ((vram_budget / 5) / slot_mx).max(1);
            let rest = vram_budget.saturating_sub(n_mx * slot_mx);
            n_nv = (rest / slot_nv).max(1);
            if n_mx * slot_mx > vram_budget {
                n_mx = 0;
                n_nv = (vram_budget / slot_nv).max(1);
            }
        }
        let nv_pool_bytes = n_nv * slot_nv;
        let mx_pool_bytes = n_mx * slot_mx;
        let n_slots = n_nv + n_mx;
        let expert_vram = device
            .alloc((nv_pool_bytes + mx_pool_bytes).max(256))
            .map_err(|e| format!("expert cache VRAM ({n_nv} NV + {n_mx} MX): {e}"))?;
        let mut expert_slots: Vec<Option<ExpertSlot>> = (0..n_slots).map(|_| None).collect();
        let mut expert_map: HashMap<(i64, i64), usize> = HashMap::new();
        let mut expert_tick = 0u64;
        let mut preloaded = 0usize;
        let mut ram_map: HashMap<(i64, i64), Vec<u8>> = HashMap::new();
        let mut ram_order: VecDeque<(i64, i64)> = VecDeque::new();
        let mut ram_bytes = 0usize;
        if let Some((pp, pairs)) = &prof {
            let sec = pack.experts_bytes().map_err(|e| format!("experts preload: {e}"))?;
            let n_ranked = pairs.len();
            let (mut ux, mut uy) = (0usize, 0usize);
            for (rank, &(l, e)) in pairs.iter().enumerate() {
                if l < 0 || l >= g.n_layers as i64 || e < 0 || e >= g.n_expert as i64 { continue; }
                let key = (l, e);
                if expert_map.contains_key(&key) { continue; }
                let mx = is_mx_layer(l);
                let (slot, pool_off, slot_bytes, max_off) = if mx {
                    if uy >= n_mx { continue; }
                    (n_nv + uy, nv_pool_bytes + uy * slot_mx, slot_mx, mx_pool_bytes)
                } else {
                    if ux >= n_nv { continue; }
                    (ux, ux * slot_nv, slot_nv, nv_pool_bytes)
                };
                let (off, len) = pack.expert_span(l, e)?;
                if off + len > sec.len() || len > slot_bytes || pool_off + len > nv_pool_bytes + max_off { continue; }
                expert_vram.copy_from_bytes_at(pool_off, &sec[off..off + len])
                    .map_err(|er| format!("expert preload {key:?}: {er}"))?;
                if mx { uy += 1; } else { ux += 1; }
                let last = (n_ranked - rank) as u64;
                expert_slots[slot] = Some(ExpertSlot { key, last });
                expert_map.insert(key, slot);
                preloaded += 1;
            }
            expert_tick = n_ranked as u64 + 1;
            if preloaded > 0 {
                eprintln!("inkling2: preloaded {preloaded} experts ({}/{} NV, {}/{} MX slots) from {}",
                    ux, n_nv, uy, n_mx, pp.display());
            }
            if ram_budget > 0 {
                for &(l, e) in pairs.iter() {
                    if l < 0 || l >= g.n_layers as i64 || e < 0 || e >= g.n_expert as i64 { continue; }
                    let key = (l, e);
                    if expert_map.contains_key(&key) || ram_map.contains_key(&key) { continue; }
                    let (off, len) = pack.expert_span(l, e)?;
                    if off + len > sec.len() || ram_bytes + len > ram_budget { continue; }
                    ram_map.insert(key, sec[off..off + len].to_vec());
                    ram_order.push_back(key);
                    ram_bytes += len;
                }
                if ram_bytes > 0 {
                    eprintln!("inkling2: cached {} MiB of expert blobs in RAM", ram_bytes >> 20);
                }
            }
        }

        let x_cap = 3072usize.max(e);
        let x_bufs = [
            device.alloc(x_cap * 4).map_err(|e| format!("x_buf0: {e}"))?,
            device.alloc(x_cap * 4).map_err(|e| format!("x_buf1: {e}"))?,
            device.alloc(x_cap * 4).map_err(|e| format!("x_buf2: {e}"))?,
        ];
        let y_buf = device
            .alloc(g.n_vocab.max(e).max(K_PROJ) * 4)
            .map_err(|e| format!("y_buf: {e}"))?;
        let proj_buf = device.alloc(K_PROJ * 4).map_err(|e| format!("proj_buf: {e}"))?;
        let h_buf = device.alloc(g.n_ff_exp * 4).map_err(|e| format!("h_buf: {e}"))?;
        let out_buf = device.alloc(e * 4).map_err(|e| format!("out_buf: {e}"))?;
        let kv_dim = g.n_head_kv * g.head_dim;
        let expert_use_counts = vec![0u32; g.n_layers * g.n_expert];
        let visit_kv = g
            .visits
            .iter()
            .map(|v| VisitKv::new(g.swa[v.layer], g.window, kv_dim))
            .collect();
        Ok(Self {
            pack,
            geometry: g,
            walk,
            device,
            program,
            q8_mats: HashMap::new(),
            mat_bufs: Vec::new(),
            x_bufs,
            y_buf,
            proj_buf,
            h_buf,
            out_buf,
            head_q8,
            layers,
            embed_norm,
            output_norm,
            output_query,
            msg_queries,
            visit_kv,
            expert_vram,
            expert_nv_slots: n_nv,
            expert_slot_bytes_nv: slot_nv,
            expert_slot_bytes_mx: slot_mx,
            expert_slots,
            expert_map,
            expert_tick,
            expert_ram_budget: ram_budget,
            expert_ram_bytes: ram_bytes,
            expert_ram: ram_map,
            expert_ram_order: ram_order,
            expert_use_counts,
            stats: CudaStats::default(),
            max_context,
            pos: 0,
        })
    }

    pub fn device(&self) -> &Device { &self.device }
    pub fn geometry(&self) -> &Geometry { &self.geometry }
    pub fn stats(&self) -> CudaStats { self.stats }

    pub fn reset(&mut self) -> Result<(), String> {
        self.pos = 0;
        for v in self.visit_kv.iter_mut() {
            v.k.clear();
            v.v.clear();
            v.ring_k.clear();
            v.ring_v.clear();
            v.ring_a.clear();
            v.ring_m.clear();
        }
        Ok(())
    }

    fn func(&self, name: &str) -> Result<Function, String> {
        self.program.function(name)
    }

    fn q8_mat(&mut self, name: &str, rows: usize, cols: usize) -> Result<GpuQ8, String> {
        if let Some(&m) = self.q8_mats.get(name) {
            return Ok(m);
        }
        let t: &TensorEntry = self.pack.tensor(name)?;
        let row_bytes = cols / 32 * 34;
        if t.info.type_id != 8 {
            return Err(format!("{name}: expected Q8_0, got type {}", t.info.type_id));
        }
        if t.info.shape.len() != 2 || t.info.shape[0] as usize != cols || t.info.shape[1] as usize != rows {
            return Err(format!("{name}: expected shape [{cols}, {rows}], got {:?}", t.info.shape));
        }
        if t.bytes != (rows * row_bytes) as u64 {
            return Err(format!("{name}: expected {} bytes, got {}", rows * row_bytes, t.bytes));
        }
        let bytes = self.pack.tensor_bytes(name)?;
        let buf = self.device.buffer_from_bytes(bytes).map_err(|e| format!("{name} upload: {e}"))?;
        let ptr = buf.ptr();
        self.mat_bufs.push(buf);
        let m = GpuQ8 { ptr, rows, cols };
        self.q8_mats.insert(name.to_string(), m);
        Ok(m)
    }

    fn launch_q8(&self, m: GpuQ8, x_ptr: u64, y_ptr: u64) -> Result<(), String> {
        let f = self.func("matvec_q8")?;
        self.device
            .launch(
                f,
                (m.rows.div_ceil(8) as u32, 1, 1),
                (256, 1, 1),
                &[
                    Arg::Ptr(m.ptr),
                    Arg::Ptr(x_ptr),
                    Arg::Ptr(y_ptr),
                    Arg::I32(m.rows as i32),
                    Arg::I32(m.cols as i32),
                ],
            )
            .map_err(|e| format!("matvec_q8: {e}"))
    }

    fn cache_ram_insert(&mut self, key: (i64, i64), blob: Vec<u8>) {
        if self.expert_ram_budget == 0 || blob.len() > self.expert_ram_budget {
            return;
        }
        if self.expert_ram.contains_key(&key) {
            return;
        }
        self.expert_ram_bytes += blob.len();
        self.expert_ram.insert(key, blob);
        self.expert_ram_order.push_back(key);
        while self.expert_ram_bytes > self.expert_ram_budget {
            let Some(old) = self.expert_ram_order.pop_front() else { break };
            if let Some(v) = self.expert_ram.remove(&old) {
                self.expert_ram_bytes -= v.len();
            }
        }
    }

    fn expert_slot_offset(&self, slot: usize) -> usize {
        if slot < self.expert_nv_slots {
            slot * self.expert_slot_bytes_nv
        } else {
            self.expert_nv_slots * self.expert_slot_bytes_nv
                + (slot - self.expert_nv_slots) * self.expert_slot_bytes_mx
        }
    }

    fn ensure_expert(&mut self, layer: i64, expert: i64) -> Result<(u64, Nvfp4Tail), String> {
        let key = (layer, expert);
        self.expert_tick += 1;
        let tick = self.expert_tick;
        let (off, len) = self.pack.expert_span(layer, expert)?;
        let ty = self.pack.experts_layout.layers[layer as usize].gu_type;
        let is_mx = ty == 46;
        let (lo_slot, hi_slot) = if is_mx {
            (self.expert_nv_slots, self.expert_slots.len())
        } else {
            (0, self.expert_nv_slots)
        };
        let (tail, blob_ptr) = {
            let sec = self.pack.experts_bytes()?;
            let blob = &sec[off..off + len];
            let tail = if ty == 46 {
                Nvfp4Tail { s_gate: 1.0, s_up: 1.0, s_down: 1.0 }
            } else {
                Nvfp4Tail::read(blob)
            };
            (tail, blob.as_ptr() as usize)
        };
        if let Some(&slot) = self.expert_map.get(&key) {
            if let Some(entry) = self.expert_slots[slot].as_mut() {
                entry.last = tick;
            }
            self.stats.vram_hits += 1;
            return Ok((self.expert_vram.ptr() + self.expert_slot_offset(slot) as u64, tail));
        }
        let (slot, _evicted) = if let Some(s) = self.expert_slots[lo_slot..hi_slot]
            .iter()
            .position(|x| x.is_none())
            .map(|i| i + lo_slot)
        {
            (s, None::<(i64, i64)>)
        } else {
            let (s, _) = self
                .expert_slots[lo_slot..hi_slot]
                .iter()
                .enumerate()
                .filter_map(|(i, x)| x.as_ref().map(|e| (i + lo_slot, e.last)))
                .min_by_key(|&(_, last)| last)
                .ok_or_else(|| "expert cache: no slots".to_string())?;
            if let Some(old) = self.expert_slots[s].as_ref() {
                self.expert_map.remove(&old.key);
            }
            (s, None)
        };
        if let Some(v) = self.expert_ram.get(&key) {
            self.expert_vram.copy_from_bytes_at(self.expert_slot_offset(slot), v)?;
            self.stats.ram_hits += 1;
        } else {
            let blob = unsafe { std::slice::from_raw_parts(blob_ptr as *const u8, len) };
            self.expert_vram.copy_from_bytes_at(self.expert_slot_offset(slot), blob)?;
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
        Ok((self.expert_vram.ptr() + self.expert_slot_offset(slot) as u64, tail))
    }

    fn controller(
        &self,
        w: &LayerWeights,
        s: usize,
        dest: &[f32],
        msg: &[f32],
        eps: f32,
    ) -> Vec<f32> {
        let e = self.geometry.n_embd;
        let rank = self.geometry.gate_rank;
        let nd = rms_unweighted(dest, 1e-6);
        let nm = rms_unweighted(msg, 1e-6);
        let down = &w.ctrl_down[s];
        let gain = &w.ctrl_gain[s];
        let forget = &w.ctrl_forget[s];
        let mut h = vec![0.0f32; rank];
        for o in 0..rank {
            let row = &down[o * 2 * e..(o + 1) * 2 * e];
            h[o] = dot(&row[..e], &nd) + dot(&row[e..], &nm);
        }
        let mut blended = vec![0.0f32; e];
        for i in 0..e {
            let gr = &gain[i * rank..(i + 1) * rank];
            let fr = &forget[i * rank..(i + 1) * rank];
            let g = dot(gr, &h).tanh();
            let f = dot(fr, &h).tanh();
            blended[i] = (1.0 - f) * dest[i] + g * msg[i];
        }
        let norm = if s < 3 { &w.norms[s] } else { &w.ffn_norm };
        let normed = rms_weighted(&blended, norm, eps);
        q8_dequant_row(&normed)
    }

    fn run_layer(
        &mut self,
        visit_idx: usize,
        hid: &[f32],
        blocks: &[Vec<f32>],
        msgs: Option<&[Vec<f32>]>,
        pos: usize,
    ) -> Result<Vec<f32>, String> {
        let g = self.geometry.clone();
        let visit = g.visits[visit_idx];
        let l = visit.layer;
        let w = Rc::clone(&self.layers[l]);
        let e = g.n_embd;
        let eps = g.rms_eps;
        let full = w.full;
        let n_in = if full { 3 } else { 1 };

        // ---- attention inputs ----
        let mut inputs: Vec<Vec<f32>> = Vec::with_capacity(3);
        if msgs.is_none() {
            let mut states: Vec<&[f32]> = blocks.iter().map(|b| b.as_slice()).collect();
            states.push(hid);
            for j in 0..n_in {
                let mixed = if let Some(q) = &w.attn_query {
                    mix_states_refs(&states, &q[j * e..(j + 1) * e], 1e-6)
                } else {
                    hid.to_vec()
                };
                let normed = rms_weighted(&mixed, &w.norms[j], eps);
                inputs.push(q8_dequant_row(&normed));
            }
        } else {
            let msgv = msgs.unwrap();
            let mut states: Vec<&[f32]> = blocks.iter().map(|b| b.as_slice()).collect();
            states.push(hid);
            let mut mixed_in: Vec<Vec<f32>> = Vec::with_capacity(n_in);
            for j in 0..n_in {
                let q = &w.attn_query.as_ref().unwrap()[j * e..(j + 1) * e];
                mixed_in.push(mix_states_refs(&states, q, 1e-6));
            }
            for s in 0..3 {
                let dest: &[f32] = if full { &mixed_in[s] } else { &mixed_in[0] };
                inputs.push(self.controller(&w, s, dest, &msgv[s], eps));
            }
        }
        let single_input = !full && msgs.is_none();

        // ---- fused projection parts ----
        self.proj_buf.zero()?;
        for s in 0..3 {
            self.x_bufs[s].copy_from_f32(&inputs[s.min(inputs.len() - 1)])?;
        }
        struct Part {
            name: &'static str,
            start: usize,
            rows: usize,
            stream: usize,
            full_only: bool,
        }
        let parts = [
            Part { name: "attn_q.weight", start: 0, rows: 3072, stream: 0, full_only: false },
            Part { name: "attn_rel.weight", start: 3072, rows: 384, stream: 0, full_only: false },
            Part { name: "attn_gate.weight", start: 3456, rows: 3072, stream: 0, full_only: false },
            Part { name: "attn_sink.weight", start: 6528, rows: 24, stream: 0, full_only: false },
            Part { name: "attn_k.weight", start: 6552, rows: 1024, stream: if single_input { 0 } else { 1 }, full_only: false },
            Part { name: "attn_k_conv_proj.weight", start: 7576, rows: 32, stream: 1, full_only: true },
            Part { name: "attn_v.weight", start: 7608, rows: 1024, stream: if single_input { 0 } else { 2 }, full_only: false },
            Part { name: "attn_v_conv_proj.weight", start: 8632, rows: 32, stream: 2, full_only: true },
        ];
        for p in &parts {
            if p.full_only && !full {
                continue;
            }
            let name = format!("blk.{l}.{}", p.name);
            let m = self.q8_mat(&name, p.rows, e)?;
            let x_ptr = self.x_bufs[p.stream].ptr();
            let y_ptr = self.proj_buf.ptr() + (p.start * 4) as u64;
            self.launch_q8(m, x_ptr, y_ptr)?;
        }
        self.device.sync()?;
        let proj = self.proj_buf.to_vec_f32(K_PROJ)?;
        // ---- attention prep ----
        let inv_k = if full { 1.0f32 / 3.0 } else { 1.0 / (5.0f32).sqrt() };
        let mut kcur = vec![0.0f32; 8 * 128];
        let mut vcur = vec![0.0f32; 8 * 128];
        {
            let vk = &self.visit_kv[visit.slot];
            for which in 0..2 {
                let (taps, ring, ysrc) = if which == 0 {
                    (&w.k_conv, &vk.ring_k, &proj[K_ROW_K..K_ROW_K + K_PROJ_KV])
                } else {
                    (&w.v_conv, &vk.ring_v, &proj[K_ROW_V..K_ROW_V + K_PROJ_KV])
                };
                let dst = if which == 0 { &mut kcur } else { &mut vcur };
                for gidx in 0..8usize {
                    let base = gidx * 128;
                    for u in 0..128usize {
                        let c = base + u;
                        let mut x0 = 0.0f32;
                        let mut acc = 0.0f32;
                        for j in 0..4usize {
                            let x = if j == 0 {
                                let val = ysrc[c];
                                x0 = val;
                                val
                            } else if let Some(r) = ring_back(ring, j) {
                                r[c]
                            } else {
                                0.0
                            };
                            let mut t = taps[c * 4 + (3 - j)];
                            if full {
                                t += ysrc[1024 + gidx * 4 + j];
                            }
                            acc += t * x;
                        }
                        dst[c] = (acc + x0) * inv_k;
                    }
                    let ss: f32 = dst[base..base + 128].iter().map(|v| v * v).sum();
                    if which == 0 {
                        let f = (g.qk_clip / (ss.sqrt() + 1e-6)).min(1.0);
                        for u in 0..128 {
                            let c = base + u;
                            dst[c] = f16_round(dst[c] * f);
                        }
                    } else {
                        let f = 1.0 / (ss / 128.0 + eps).sqrt();
                        for u in 0..128 {
                            let c = base + u;
                            dst[c] = f16_round(dst[c] * f);
                        }
                    }
                }
            }
        }
        let tau = if full {
            let ratio = (pos + 1) as f32 / g.log_floor;
            1.0 + g.log_alpha * ratio.max(1.0).ln()
        } else {
            1.0
        };
        let mut qclip = vec![0.0f32; g.n_head * 128];
        let mut rclip = vec![0.0f32; g.n_head * 16];
        let mut sinks = vec![0.0f32; g.n_head];
        for h in 0..g.n_head {
            let mut ss = 0.0f32;
            let mut qv = [0.0f32; 128];
            for i in 0..128 {
                let q0 = proj[h * 128 + i] * w.q_clip[h * 128 + i];
                qv[i] = q0;
                ss += q0 * q0;
            }
            let f = (g.qk_clip / (ss.sqrt() + 1e-6)).min(1.0) * tau;
            for i in 0..128 {
                qclip[h * 128 + i] = qv[i] * f;
            }
            let mut rs = 0.0f32;
            let mut rv = [0.0f32; 16];
            for i in 0..16 {
                let v = proj[3072 + h * 16 + i] * w.r_clip[h * 16 + i];
                rv[i] = v;
                rs += v * v;
            }
            let fr = (g.rel_clip / (rs.sqrt() + 1e-6)).min(1.0) * tau;
            for i in 0..16 {
                rclip[h * 16 + i] = rv[i] * fr;
            }
            sinks[h] = proj[6528 + h];
        }
        {
            let vk = &mut self.visit_kv[visit.slot];
            vk.write_kv(pos, &kcur, &vcur);
            let raw_k = proj[K_ROW_K..K_ROW_K + 1024].to_vec();
            let raw_v = proj[K_ROW_V..K_ROW_V + 1024].to_vec();
            push_ring(&mut vk.ring_k, raw_k);
            push_ring(&mut vk.ring_v, raw_v);
        }
        // ---- attention ----
        let lo = if g.window > 0 { (pos + 1).saturating_sub(g.window) } else { 0 };
        let scale = 1.0 / (128.0f32).sqrt();
        let mut xo = vec![0.0f32; 24 * 128];
        {
            let vk = &self.visit_kv[visit.slot];
            for gidx in 0..8usize {
                for k in 0..3usize {
                    let h = gidx * 3 + k;
                    let qh = &qclip[h * 128..(h + 1) * 128];
                    let rh = &rclip[h * 16..(h + 1) * 16];
                    let mut scores = Vec::with_capacity(pos + 1 - lo);
                    for j in lo..=pos {
                        let kr = vk.key(j, gidx);
                        let mut sc = dot(qh, kr) * scale;
                        let dist = pos - j;
                        if dist < g.extent {
                            let mut b = 0.0f32;
                            for i in 0..16 {
                                b += rh[i] * w.rel_table[i * g.extent + dist];
                            }
                            sc += b;
                        }
                        scores.push(sc);
                    }
                    let sink = sinks[h];
                    let mx = scores.iter().copied().fold(sink, f32::max);
                    let mut den = (sink - mx).exp();
                    let mut ws = Vec::with_capacity(scores.len());
                    for &sc in &scores {
                        let ex = (sc - mx).exp();
                        ws.push(ex);
                        den += ex;
                    }
                    let inv = 1.0 / den;
                    let out = &mut xo[h * 128..(h + 1) * 128];
                    for (idx, j) in (lo..=pos).enumerate() {
                        let wgt = ws[idx] * inv;
                        let vr = vk.value(j, gidx);
                        for d in 0..128 {
                            out[d] += wgt * vr[d];
                        }
                    }
                    for d in 0..128 {
                        let gate = proj[3456 + h * 128 + d];
                        out[d] *= sigmoid(gate);
                    }
                }
            }
        }
        let xo_q8 = q8_dequant_row(&xo);
        self.x_bufs[0].copy_from_f32(&xo_q8)?;
        let out_m = self.q8_mat(&format!("blk.{l}.attn_output.weight"), e, 24 * 128)?;
        let y_ptr = self.y_buf.ptr();
        self.launch_q8(out_m, self.x_bufs[0].ptr(), y_ptr)?;
        self.device.sync()?;
        let o = self.y_buf.to_vec_f32(e)?;
        // ---- post attention conv + residual ----
        let boundary = g.boundary(l);
        let mut resid = vec![0.0f32; e];
        {
            let vk = &self.visit_kv[visit.slot];
            let inv = 1.0 / (5.0f32).sqrt();
            for c in 0..e {
                let mut x0 = 0.0f32;
                let mut acc = 0.0f32;
                for j in 0..4usize {
                    let x = if j == 0 {
                        let v = o[c];
                        x0 = v;
                        v
                    } else if let Some(r) = ring_back(&vk.ring_a, j) {
                        r[c]
                    } else {
                        0.0
                    };
                    let t = w.attn_post_conv[c * 4 + (3 - j)];
                    acc += t * x;
                }
                let conv = (acc + x0) * inv;
                resid[c] = if boundary { conv } else { conv + hid[c] };
            }
            let vk = &mut self.visit_kv[visit.slot];
            push_ring(&mut vk.ring_a, o.clone());
        }
        // ---- MLP input mix + optional controller ----
        let nrm = if let Some(msgv) = msgs {
            let mut states: Vec<&[f32]> = blocks.iter().map(|b| b.as_slice()).collect();
            if boundary {
                states.push(hid);
            }
            states.push(&resid);
            let mixed = mix_states_refs(&states, &w.ffn_query, 1e-6);
            let blended = self.controller(&w, 3, &mixed, &msgv[3], eps);
            q8_dequant_row(&blended)
        } else {
            let mut states: Vec<&[f32]> = blocks.iter().map(|b| b.as_slice()).collect();
            if boundary {
                states.push(hid);
            }
            states.push(&resid);
            let mixed = if states.len() == 1 {
                states[0].to_vec()
            } else {
                mix_states_refs(&states, &w.ffn_query, 1e-6)
            };
            let normed = rms_weighted(&mixed, &w.ffn_norm, eps);
            q8_dequant_row(&normed)
        };
        // ---- router ----
        let mut logits = vec![0.0f32; g.n_expert];
        for ex in 0..g.n_expert {
            logits[ex] = dot(&nrm, &w.router[ex * e..(ex + 1) * e]);
        }
        let mut scores = vec![0.0f32; g.n_expert];
        let mut biased = vec![0.0f32; g.n_expert];
        for ex in 0..g.n_expert {
            let s = sigmoid(logits[ex]);
            scores[ex] = if s.is_nan() { 0.0 } else { s };
            let b = s + w.router_bias[ex];
            biased[ex] = if b.is_nan() { f32::NEG_INFINITY } else { b };
        }
        let mut order: Vec<usize> = (0..g.n_expert).collect();
        order.sort_by(|&a, &b| {
            biased[b]
                .partial_cmp(&biased[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        order.truncate(g.n_used);
        let wsum: f32 = order.iter().map(|&ex| scores[ex]).sum();
        let weights: Vec<f32> = order.iter().map(|&ex| scores[ex] / (wsum + 1e-20) * g.expert_scale).collect();
        // ---- experts ----
        let xh: Vec<f32> = nrm.iter().map(|&v| f16_round(v)).collect();
        self.x_bufs[0].copy_from_f32(&xh)?;
        self.out_buf.zero()?;
        let ff = g.n_ff_exp;
        let ex_type = self.pack.experts_layout.layers[l].gu_type;
        let is_mx = ex_type == 46;
        let block_row_gu = if is_mx { e / 128 * 132 } else { e / 64 * 36 };
        let gate_off = 0usize;
        let up_off = ff * block_row_gu;
        let down_off = 2 * ff * block_row_gu;
        self.out_buf.zero()?;
        let f_gu = self.func(if is_mx { "expert_gate_up_mxfp8" } else { "expert_gate_up_softcap" })?;
        let f_dn = self.func(if is_mx { "expert_down_add_mxfp8" } else { "expert_down_add" })?;
        let mut loaded = Vec::with_capacity(order.len());
        let mut cpu_tasks: Vec<(usize, f32)> = Vec::new();
        for (&ex, &wt) in order.iter().zip(&weights) {
            let key = (l as i64, ex as i64);
            let count = {
                let c = &mut self.expert_use_counts[l * g.n_expert + ex];
                *c += 1;
                *c
            };
            let has = self.expert_map.contains_key(&key);
            let free = self.expert_slots.iter().any(|x| x.is_none());
            let promote = free || count == 2 || (count >= 4 && count % 8 == 0);
            if has || promote {
                let (ptr, tail) = self.ensure_expert(l as i64, ex as i64)?;
                loaded.push((ptr, tail, wt));
            } else {
                cpu_tasks.push((ex, wt));
            }
        }
        // Launch the GPU-resident experts first, then overlap the CPU expert tier with them.
        for &(ptr, tail, wt) in &loaded {
            if is_mx {
                self.device
                    .launch(
                        f_gu,
                        (ff.div_ceil(8) as u32, 1, 1),
                        (256, 1, 1),
                        &[
                            Arg::Ptr(ptr),
                            Arg::Ptr(self.x_bufs[0].ptr()),
                            Arg::Ptr(self.h_buf.ptr()),
                            Arg::I32(ff as i32),
                            Arg::I32(e as i32),
                            Arg::I32((e / 128) as i32),
                            Arg::I32(gate_off as i32),
                            Arg::I32(up_off as i32),
                            Arg::F32(g.gate_softcap),
                            Arg::F32(g.up_softcap),
                        ],
                    )
                    .map_err(|e| format!("expert gate/up layer {l}: {e}"))?;
                self.device
                    .launch(
                        f_dn,
                        (e.div_ceil(8) as u32, 1, 1),
                        (256, 1, 1),
                        &[
                            Arg::Ptr(ptr),
                            Arg::Ptr(self.h_buf.ptr()),
                            Arg::Ptr(self.out_buf.ptr()),
                            Arg::I32(e as i32),
                            Arg::I32(ff as i32),
                            Arg::I32((ff / 128) as i32),
                            Arg::I32(down_off as i32),
                            Arg::F32(wt),
                        ],
                    )
                    .map_err(|e| format!("expert down layer {l}: {e}"))?;
            } else {
                self.device
                    .launch(
                        f_gu,
                        (ff.div_ceil(8) as u32, 1, 1),
                        (256, 1, 1),
                        &[
                            Arg::Ptr(ptr),
                            Arg::Ptr(self.x_bufs[0].ptr()),
                            Arg::Ptr(self.h_buf.ptr()),
                            Arg::I32(ff as i32),
                            Arg::I32(e as i32),
                            Arg::I32((e / 64) as i32),
                            Arg::I32(gate_off as i32),
                            Arg::I32(up_off as i32),
                            Arg::F32(tail.s_gate),
                            Arg::F32(tail.s_up),
                            Arg::F32(g.gate_softcap),
                            Arg::F32(g.up_softcap),
                        ],
                    )
                    .map_err(|e| format!("expert gate/up layer {l}: {e}"))?;
                self.device
                    .launch(
                        f_dn,
                        (e.div_ceil(8) as u32, 1, 1),
                        (256, 1, 1),
                        &[
                            Arg::Ptr(ptr),
                            Arg::Ptr(self.h_buf.ptr()),
                            Arg::Ptr(self.out_buf.ptr()),
                            Arg::I32(e as i32),
                            Arg::I32(ff as i32),
                            Arg::I32((ff / 64) as i32),
                            Arg::I32(down_off as i32),
                            Arg::F32(tail.s_down),
                            Arg::F32(wt),
                        ],
                    )
                    .map_err(|e| format!("expert down layer {l}: {e}"))?;
            }
        }
        let mut cpu_out = vec![0.0f32; e];
        if !cpu_tasks.is_empty() {
            let t_cpu = std::time::Instant::now();
            let mut gout = vec![0.0f32; ff];
            let mut uout = vec![0.0f32; ff];
            let mut h = vec![0.0f32; ff];
            let mut d = vec![0.0f32; e];
            for (ex, wt) in &cpu_tasks {
                let key = (l as i64, *ex as i64);
                let ex_type = self.pack.experts_layout.layers[l].gu_type;
                let mx = ex_type == 46;
                let (off, len) = self.pack.expert_span(l as i64, *ex as i64)?;
                let blob: &[u8] = if let Some(v) = self.expert_ram.get(&key) {
                    v.as_slice()
                } else {
                    let sec = self.pack.experts_bytes()?;
                    &sec[off..off + len]
                };
                let (s_gate, s_up, s_down) = if mx {
                    (1.0f32, 1.0f32, 1.0f32)
                } else {
                    let tail = Nvfp4Tail::read(blob);
                    (tail.s_gate, tail.s_up, tail.s_down)
                };
                let row_gu = if mx { e / 128 * 132 } else { e / 64 * 36 };
                let up_off_c = ff * row_gu;
                let down_off_c = 2 * ff * row_gu;
                if mx {
                    basalt_cpu::mxfp8_matvec_pair(blob, 0, up_off_c, ff, e, &xh, &mut gout, &mut uout, s_gate, s_up);
                } else {
                    basalt_cpu::nvfp4_matvec_pair(blob, 0, up_off_c, ff, e, &xh, &mut gout, &mut uout, s_gate, s_up);
                }
                let cg = g.gate_softcap;
                let cu = g.up_softcap;
                for i in 0..ff {
                    let gc = if cg > 0.0 { cg * (gout[i] / cg).tanh() } else { gout[i] };
                    let uc = if cu > 0.0 { cu * (uout[i] / cu).tanh() } else { uout[i] };
                    h[i] = gc * sigmoid(gout[i]) * uc;
                }
                if mx {
                    basalt_cpu::mxfp8_matvec(blob, down_off_c, e, ff, &h, &mut d, s_down);
                } else {
                    basalt_cpu::nvfp4_matvec(blob, down_off_c, e, ff, &h, &mut d, s_down);
                }
                for i in 0..e {
                    cpu_out[i] += *wt * d[i];
                }
            }
            self.stats.cpu_experts += cpu_tasks.len() as u64;
            self.stats.cpu_ns += t_cpu.elapsed().as_nanos() as u64;
        }
        let x0 = if loaded.is_empty() {
            cpu_out
        } else {
            self.device.sync()?;
            let gpu = self.out_buf.to_vec_f32(e)?;
            let mut x = gpu;
            for i in 0..e {
                x[i] += cpu_out[i];
            }
            x
        };
        let mut out = vec![0.0f32; e];
        {
            let vk = &self.visit_kv[visit.slot];
            let inv = 1.0 / (5.0f32).sqrt();
            for c in 0..e {
                let mut acc = 0.0f32;
                let mut cur = 0.0f32;
                for j in 0..4usize {
                    let x = if j == 0 {
                        let v = x0[c];
                        cur = v;
                        v
                    } else if let Some(r) = ring_back(&vk.ring_m, j) {
                        r[c]
                    } else {
                        0.0
                    };
                    let t = w.ffn_post_conv[c * 4 + (3 - j)];
                    acc += t * x;
                }
                out[c] = (acc + cur) * inv + resid[c];
            }
            let vk = &mut self.visit_kv[visit.slot];
            push_ring(&mut vk.ring_m, x0);
        }
        Ok(out)
    }

    pub fn forward_token(&mut self, token: i64) -> Result<Vec<f32>, String> {
        let g = self.geometry.clone();
        if self.pos >= self.max_context {
            return Err(format!("position {} reached max_context {}", self.pos, self.max_context));
        }
        if token < 0 || token as usize >= g.n_vocab {
            return Err(format!("token {token} out of range"));
        }
        let pos = self.pos;
        let e = g.n_embd;
        let eps = g.rms_eps;
        let emb = {
            let b = self.pack.tensor_bytes("token_embd.weight")?;
            let off = token as usize * e * 2;
            if b.len() < off + e * 2 {
                return Err("token_embd.weight is short".into());
            }
            let mut v = Vec::with_capacity(e);
            for i in 0..e {
                let bits = u16::from_le_bytes([b[off + i * 2], b[off + i * 2 + 1]]);
                v.push(bf16_to_f32(bits));
            }
            v
        };
        let x0 = rms_weighted(&emb, &self.embed_norm, eps);
        let mut bufs: Vec<Vec<f32>> = vec![Vec::new(); NBUF];
        bufs[Buf::X0 as usize] = x0;
        let steps = self.walk.steps.clone();
        let mut msgs_all: Vec<Vec<f32>> = Vec::new();
        for step in &steps {
            let visit = g.visits[step.visit];
            if step.msgs && visit.layer == g.loop_start {
                let b0 = &bufs[step.bank[0] as usize];
                let b1 = &bufs[step.bank[1] as usize];
                let n0 = rms_unweighted(b0, 1e-6);
                let n1 = rms_unweighted(b1, 1e-6);
                let scale = 1.0 / (e as f32).sqrt();
                msgs_all.clear();
                for q in &self.msg_queries {
                    let s0 = dot(q, &n0) * scale;
                    let s1 = dot(q, &n1) * scale;
                    let mx = s0.max(s1);
                    let e0 = (s0 - mx).exp();
                    let e1 = (s1 - mx).exp();
                    let sum = e0 + e1;
                    let w0 = e0 / sum;
                    let w1 = e1 / sum;
                    let mut m = vec![0.0f32; e];
                    for i in 0..e {
                        m[i] = w0 * n0[i] + w1 * n1[i];
                    }
                    msgs_all.push(m);
                }
            }
            let msgs_slice: Option<Vec<Vec<f32>>> = if step.msgs {
                let base = (visit.layer - g.loop_start) * STREAMS;
                Some(msgs_all[base..base + STREAMS].to_vec())
            } else {
                None
            };
            let hid = bufs[step.hid as usize].clone();
            let blocks: Vec<Vec<f32>> = step.blocks.iter().map(|&b| bufs[b as usize].clone()).collect();
            let out = self.run_layer(step.visit, &hid, &blocks, msgs_slice.as_deref(), pos)?;
            if !out.iter().all(|v| v.is_finite()) {
                return Err(format!("visit {} layer {} pass {} output non-finite: {:?}", step.visit, visit.layer, visit.pass, &out[..8.min(out.len())]));
            }
            bufs[step.out as usize] = out;
        }
        let mut states: Vec<&[f32]> = self.walk.blocks.iter().map(|&b| bufs[b as usize].as_slice()).collect();
        states.push(bufs[self.walk.final_hid as usize].as_slice());
        let mixed = if states.len() == 1 {
            states[0].to_vec()
        } else {
            mix_states_refs(&states, &self.output_query, 1e-6)
        };
        let final_norm = rms_weighted(&mixed, &self.output_norm, eps);
        let head_in = q8_dequant_row(&final_norm);
        self.x_bufs[0].copy_from_f32(&head_in)?;
        let head = GpuQ8 { ptr: self.head_q8.ptr(), rows: g.n_vocab, cols: e };
        self.launch_q8(head, self.x_bufs[0].ptr(), self.y_buf.ptr())?;
        self.device.sync()?;
        let mut logits = self.y_buf.to_vec_f32(g.n_vocab)?;
        let cap = g.logit_softcap;
        if cap > 0.0 {
            for v in logits.iter_mut() {
                *v = cap * (*v / cap).tanh();
            }
        }
        self.pos += 1;
        Ok(logits)
    }
}






