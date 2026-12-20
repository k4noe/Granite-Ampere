//! Single-token CPU reference forward for Qwen4-Exp.
//!
//! This is an architectural oracle, not a fast path: it runs every operation in FP32 on the CPU
//! and is meant to validate the typed weight view and the GDN / QSA / hyper-connection / PLE /
//! MoE math on a small synthetic fixture before the CUDA kernels exist. The equations follow the
//! C++ kernels' documented contracts:
//!
//! * hyper-connections: `R' = R + bo * 2 sigmoid(inj / hc)`, per-stream RMSNorm, bottleneck
//!   `lo = silu(down . xn / hc)`, `mixed = mean_c xn[c] * sigmoid(up . lo)`;
//! * GDN: causal four-tap conv (GGML-native `w[c * 4 + k]`, oldest history first), SiLU, head
//!   L2 norms on q/k (absolute epsilon), `gate = softplus(alpha + dt) * ssm_a`, `beta = sigmoid`,
//!   state `(S, h_v, S)` with `i` slowest, decay-before-update delta rule, output RMSNorm and
//!   sigmoid/SiLU gate;
//! * QSA: partial NEOX RoPE over `n_rot`, RMSNorm without weight on q/k, GQA with integer
//!   `q_head / (n_head / n_head_kv)`, sigmoid output gate, both q and gate halves inside one
//!   `attn_q` projection;
//! * MoE: full softmax router, top-k by descending logit (ties lower id), optional renormalisation,
//!   SwiGLU routed experts, shared expert scaled by its scalar sigmoid gate and added plain;
//! * PLE: 16 n-gram rows gathered head-slowest, grouped RMSNorm of key and hidden, signed-sqrt
//!   sigmoid gate, grouped RMSNorm of gated value, four-tap dilated conv with history, residual;
//! * output head: final hyper-connection read with no inject, then `output.weight @ mixed`.
//!
//! The QSA indexer is not evaluated: the reference is exact while `n_kv` is below the selection
//! width (`idx_top_k + idx_block - 1`), where selection is the identity. Longer contexts return an
//! error instead of silently attending the wrong cells.

use crate::geometry::{is_qsa_layer, ModelGeometry};
use std::collections::BTreeMap;

/// A row-major f32 matrix (`rows x cols`).
#[derive(Debug, Clone, PartialEq)]
pub struct RefMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl RefMatrix {
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), rows * cols, "matrix {rows}x{cols} has {} values", data.len());
        Self { rows, cols, data }
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }

    pub fn get(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.cols + c]
    }
}

/// The PLE n-gram hash constants a pack states.
#[derive(Debug, Clone)]
pub struct PleConsts {
    pub mult: [u64; 3],
    pub vocab: Vec<u64>,
    pub offsets: Vec<u64>,
    pub eos: i32,
}

/// The PLE table plus its hash constants.
#[derive(Debug, Clone)]
pub struct RefPle {
    pub consts: PleConsts,
    pub table: RefMatrix,
}

/// In-memory f32 weights for the reference forward. Names are the pack tensor names; routed experts
/// live under `blk.{l}.expert.{e}.{gate,up,down}.weight`.
#[derive(Debug, Clone, Default)]
pub struct RefWeights {
    pub matrices: BTreeMap<String, RefMatrix>,
    pub ple: Option<RefPle>,
    pub rope_theta: f64,
    pub eps: f32,
}

impl RefWeights {
    pub fn new() -> Self {
        Self { matrices: BTreeMap::new(), ple: None, rope_theta: 10_000_000.0, eps: 1e-6 }
    }

    pub fn set(&mut self, name: impl Into<String>, rows: usize, cols: usize, data: Vec<f32>) {
        self.matrices.insert(name.into(), RefMatrix::new(rows, cols, data));
    }

    pub fn set_matrix(&mut self, name: impl Into<String>, m: RefMatrix) {
        self.matrices.insert(name.into(), m);
    }

    pub fn set_ple(&mut self, consts: PleConsts, table: RefMatrix) {
        self.ple = Some(RefPle { consts, table });
    }

    fn matrix(&self, name: &str) -> Result<&RefMatrix, String> {
        self.matrices.get(name).ok_or_else(|| format!("reference forward: missing weight '{name}'"))
    }

    fn expect(&self, name: &str, rows: usize, cols: usize) -> Result<&RefMatrix, String> {
        let m = self.matrix(name)?;
        if m.rows != rows || m.cols != cols {
            return Err(format!(
                "reference forward: '{name}' is {}x{}, expected {rows}x{cols}",
                m.rows, m.cols
            ));
        }
        Ok(m)
    }

    fn vector(&self, name: &str, len: usize) -> Result<&[f32], String> {
        let m = self.matrix(name)?;
        if m.rows * m.cols != len {
            return Err(format!(
                "reference forward: '{name}' has {} elements, expected {len}",
                m.rows * m.cols
            ));
        }
        Ok(&m.data)
    }
}

/// Per-sequence recurrent and cache state of the reference forward.
#[derive(Debug, Clone)]
pub struct RefState {
    /// Hyper-connection streams `[hc][n_embd]`.
    pub r: Vec<f32>,
    /// Per GDN layer state `[S][h_v][S]`, indexed `((i * h_v) + head) * S + j`.
    pub gdn_state: BTreeMap<i64, Vec<f32>>,
    /// Per GDN layer convolution history `[channels][d_conv - 1]`, oldest first.
    pub gdn_conv: BTreeMap<i64, Vec<f32>>,
    /// Per QSA layer cached K and V rows (`cells * n_head_kv * head_dim` each).
    pub qsa_k: BTreeMap<i64, Vec<f32>>,
    pub qsa_v: BTreeMap<i64, Vec<f32>>,
    pub qsa_cells: BTreeMap<i64, usize>,
    /// PLE normalized history `[9][hc * n_embd]`, oldest first.
    pub ple_history: Vec<f32>,
    /// The two preceding token ids, oldest first (`-1` when absent).
    pub prev: [i32; 2],
    /// Number of tokens consumed so far.
    pub pos: usize,
}

impl RefState {
    pub fn new(cfg: &ModelGeometry) -> Self {
        Self {
            r: vec![0.0; (cfg.hc * cfg.n_embd) as usize],
            gdn_state: BTreeMap::new(),
            gdn_conv: BTreeMap::new(),
            qsa_k: BTreeMap::new(),
            qsa_v: BTreeMap::new(),
            qsa_cells: BTreeMap::new(),
            ple_history: vec![0.0; 9 * (cfg.hc * cfg.n_embd) as usize],
            prev: [-1, -1],
            pos: 0,
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn rms_scale(row: &[f32], eps: f32) -> f32 {
    let mean = row.iter().map(|v| v * v).sum::<f32>() / row.len().max(1) as f32;
    1.0 / (mean + eps).sqrt()
}

fn rms_norm_weighted(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
    let s = rms_scale(x, eps);
    x.iter().zip(gamma).map(|(&v, &g)| v * s * g).collect()
}

fn l2_norm_abs(x: &mut [f32], eps: f32) {
    let ss = x.iter().map(|v| v * v).sum::<f32>();
    let s = 1.0 / (ss + eps).sqrt();
    for v in x {
        *v *= s;
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn project(m: &RefMatrix, x: &[f32]) -> Vec<f32> {
    debug_assert_eq!(m.cols, x.len());
    let mut y = vec![0.0f32; m.rows];
    for r in 0..m.rows {
        y[r] = dot(&m.data[r * m.cols..(r + 1) * m.cols], x);
    }
    y
}

fn rope_neox_inplace(x: &mut [f32], pos: usize, n_rot: usize, theta: f64) {
    let half = n_rot / 2;
    for i in 0..half {
        let inv = theta.powf(-2.0 * i as f64 / n_rot as f64);
        let angle = pos as f64 * inv;
        let (s, c) = (angle.sin() as f32, angle.cos() as f32);
        let a = x[i];
        let b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

/// The 16 PLE row indices for one token, mirroring `ngram_rows`.
pub fn ngram_rows(token: i32, prev: [i32; 2], c: &PleConsts) -> Result<[u32; 16], String> {
    if c.vocab.len() != 16 || c.offsets.len() != 16 {
        return Err(format!(
            "PLE constants need 16 head vocab sizes and offsets, got {} and {}",
            c.vocab.len(),
            c.offsets.len()
        ));
    }
    let mut ctx = [0i64; 3];
    ctx[0] = token as i64;
    let mut cut = false;
    for s in 1..3 {
        // prev is oldest first; predecessor s positions back is prev[2 - s].
        let t = if cut { -1 } else { prev[2 - s] as i64 };
        cut = cut || t < 0 || t == c.eos as i64;
        ctx[s] = if cut { c.eos as i64 } else { t };
    }
    let mut out = [0u32; 16];
    for n in 2..=3 {
        let mut mixed = (ctx[0] as u64).wrapping_mul(c.mult[0]);
        for j in 1..n {
            mixed ^= (ctx[j] as u64).wrapping_mul(c.mult[j]);
        }
        let base = (n - 2) * 8;
        for g in 0..8 {
            let h = base + g;
            if c.vocab[h] == 0 {
                return Err(format!("PLE head {h} has vocab size 0"));
            }
            out[h] = (mixed % c.vocab[h] + c.offsets[h]) as u32;
        }
    }
    Ok(out)
}

fn hc_read(
    cfg: &ModelGeometry,
    w: &RefWeights,
    r: &[f32],
    prefix: &str,
    l: i64,
    with_inject: bool,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let n = cfg.n_embd as usize;
    let hc = cfg.hc as usize;
    let lr = cfg.hc_lr as usize;
    let d = hc * n;
    let name = |suffix: &str| {
        if l < 0 {
            format!("{prefix}_{suffix}")
        } else {
            format!("blk.{l}.{prefix}_{suffix}")
        }
    };
    let w_norm = w.vector(&name("norm.weight"), d)?;
    let w_down = w.expect(&name("down.weight"), lr, d)?;
    let w_up = w.expect(&name("up.weight"), d, lr)?;
    let w_inject = if with_inject { Some(w.expect(&name("inject.weight"), hc, d)?) } else { None };

    let mut xn = vec![0.0f32; d];
    for c in 0..hc {
        let row = &r[c * n..(c + 1) * n];
        let s = rms_scale(row, w.eps);
        for i in 0..n {
            xn[c * n + i] = row[i] * w_norm[c * n + i] * s;
        }
    }
    let mut lo = vec![0.0f32; lr];
    for k in 0..lr {
        let row = &w_down.data[k * d..(k + 1) * d];
        lo[k] = silu(dot(row, &xn) / hc as f32);
    }
    let mut inject = vec![0.0f32; hc];
    if let Some(wi) = w_inject {
        for c in 0..hc {
            let row = &wi.data[c * d..(c + 1) * d];
            inject[c] = dot(row, &xn);
        }
    }
    let mut mixed = vec![0.0f32; n];
    for c in 0..hc {
        for i in 0..n {
            let row = &w_up.data[(c * n + i) * lr..(c * n + i + 1) * lr];
            mixed[i] += xn[c * n + i] * sigmoid(dot(row, &lo));
        }
    }
    for v in &mut mixed {
        *v /= hc as f32;
    }
    Ok((mixed, inject))
}

fn hc_write(cfg: &ModelGeometry, r: &mut [f32], bo: &[f32], inject: &[f32]) {
    let n = cfg.n_embd as usize;
    let hc = cfg.hc as usize;
    for c in 0..hc {
        let weight = 2.0 * sigmoid(inject[c] / hc as f32);
        for i in 0..n {
            r[c * n + i] += bo[i] * weight;
        }
    }
}

fn gdn_forward(
    cfg: &ModelGeometry,
    w: &RefWeights,
    st: &mut RefState,
    l: i64,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let n = cfg.n_embd as usize;
    let s = cfg.ssm_state_size as usize;
    let hk = cfg.ssm_k_heads as usize;
    let hv = cfg.ssm_v_heads as usize;
    let c = cfg.ssm_conv_channels as usize;
    let d_conv = cfg.ssm_d_conv as usize;
    let vdim = cfg.ssm_value_dim as usize;
    let qk = s * hk;
    if c != 2 * qk + vdim {
        return Err(format!("reference GDN: conv channels {c} != 2*qk + value_dim"));
    }
    let name = |suffix: &str| format!("blk.{l}.{suffix}");
    let w_qkv = w.expect(&name("attn_qkv.weight"), c, n)?;
    let w_gate = w.expect(&name("attn_gate.weight"), vdim, n)?;
    let w_out = w.expect(&name("ssm_out.weight"), n, vdim)?;
    let w_conv = w.expect(&name("ssm_conv1d.weight"), c, d_conv)?;
    let w_alpha = w.expect(&name("ssm_alpha.weight"), hv, n)?;
    let w_beta = w.expect(&name("ssm_beta.weight"), hv, n)?;
    let dt = w.vector(&name("ssm_dt.bias"), hv)?;
    let ssm_a = w.vector(&name("ssm_a"), hv)?;
    let gamma = w.vector(&name("ssm_norm.weight"), s)?;

    let qkv = project(w_qkv, x);
    let conv_state = st.gdn_conv.entry(l).or_insert_with(|| vec![0.0; c * (d_conv - 1)]);
    let mut h = vec![0.0f32; c];
    for ch in 0..c {
        let base = ch * (d_conv - 1);
        let mut sum = 0.0f32;
        for j in 0..d_conv - 1 {
            sum += conv_state[base + j] * w_conv.data[ch * d_conv + j];
        }
        sum += qkv[ch] * w_conv.data[ch * d_conv + d_conv - 1];
        h[ch] = silu(sum);
    }
    // q and k each have hk heads of width S and are L2-normalized with an absolute epsilon.
    for head in 0..2 * hk {
        l2_norm_abs(&mut h[head * s..(head + 1) * s], w.eps);
    }
    // Advance the convolution history oldest-first.
    for ch in 0..c {
        let base = ch * (d_conv - 1);
        for j in 0..d_conv - 2 {
            conv_state[base + j] = conv_state[base + j + 1];
        }
        conv_state[base + d_conv - 2] = qkv[ch];
    }

    let alpha_logits = project(w_alpha, x);
    let beta_logits = project(w_beta, x);
    let z = project(w_gate, x);
    let mut gate = vec![0.0f32; hv];
    let mut beta = vec![0.0f32; hv];
    for head in 0..hv {
        gate[head] = softplus(alpha_logits[head] + dt[head]) * ssm_a[head];
        beta[head] = sigmoid(beta_logits[head]);
    }
    let state = st.gdn_state.entry(l).or_insert_with(|| vec![0.0; s * hv * s]);
    let q = &h[..qk];
    let k = &h[qk..2 * qk];
    let v = &h[2 * qk..];
    let mut y = vec![0.0f32; vdim];
    for head in 0..hv {
        let qh = head % hk;
        let qrow = &q[qh * s..(qh + 1) * s];
        let krow = &k[qh * s..(qh + 1) * s];
        let vrow = &v[head * s..(head + 1) * s];
        let dec = gate[head].exp();
        // Decay the state first, then apply the rank-1 delta update.
        for i in 0..s {
            let base = (i * hv + head) * s;
            for j in 0..s {
                state[base + j] *= dec;
            }
        }
        let mut oc = vec![0.0f32; s];
        for j in 0..s {
            let mut sk = 0.0f32;
            for i in 0..s {
                sk += state[(i * hv + head) * s + j] * krow[i];
            }
            let delta = (vrow[j] - sk) * beta[head];
            let mut o = 0.0f32;
            for i in 0..s {
                let idx = (i * hv + head) * s + j;
                state[idx] += krow[i] * delta;
                o += state[idx] * qrow[i];
            }
            oc[j] = o;
        }
        let inv_sqrt = 1.0 / (s as f32).sqrt();
        for j in 0..s {
            oc[j] *= inv_sqrt;
        }
        let norm = rms_scale(&oc, w.eps);
        for j in 0..s {
            let zz = z[head * s + j];
            let zgate = if cfg.gdn_gate_silu { silu(zz) } else { sigmoid(zz) };
            y[head * s + j] = oc[j] * norm * gamma[j] * zgate;
        }
    }
    Ok(project(w_out, &y))
}

fn qsa_forward(
    cfg: &ModelGeometry,
    w: &RefWeights,
    st: &mut RefState,
    l: i64,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let n = cfg.n_embd as usize;
    let nh = cfg.n_head as usize;
    let nkv = cfg.n_head_kv as usize;
    let hd = cfg.head_dim as usize;
    let kv_dim = nkv * hd;
    let n_rot = cfg.n_rot as usize;
    if nh % nkv != 0 || n_rot > hd || n_rot % 2 != 0 || cfg.idx_q_heads != 4 {
        return Err("reference QSA: unsupported geometry".into());
    }
    let cells = st.qsa_cells.get(&l).copied().unwrap_or(0);
    let width = cfg.idx_top_k + cfg.idx_block - 1;
    if cells + 1 > width as usize {
        return Err(format!(
            "reference QSA: context {} exceeds the identity selection width {width}; the indexer is not implemented in the CPU reference",
            cells + 1
        ));
    }
    let name = |suffix: &str| format!("blk.{l}.{suffix}");
    let wq = w.expect(&name("attn_q.weight"), 2 * nh * hd, n)?;
    let wk = w.expect(&name("attn_k.weight"), kv_dim, n)?;
    let wv = w.expect(&name("attn_v.weight"), kv_dim, n)?;
    let wo = w.expect(&name("attn_output.weight"), n, nh * hd)?;
    let q_norm = w.vector(&name("attn_q_norm.weight"), hd)?;
    let k_norm = w.vector(&name("attn_k_norm.weight"), hd)?;

    let q_full = project(wq, x);
    let mut kcur = project(wk, x);
    let vcur = project(wv, x);
    let mut q = vec![0.0f32; nh * hd];
    let mut gate = vec![0.0f32; nh * hd];
    for h in 0..nh {
        let base = h * 2 * hd;
        let qrow = &mut q[h * hd..(h + 1) * hd];
        let normed = rms_norm_weighted(&q_full[base..base + hd], q_norm, w.eps);
        qrow.copy_from_slice(&normed);
        rope_neox_inplace(qrow, st.pos, n_rot, w.rope_theta);
        gate[h * hd..(h + 1) * hd].copy_from_slice(&q_full[base + hd..base + 2 * hd]);
    }
    for h in 0..nkv {
        let row = &mut kcur[h * hd..(h + 1) * hd];
        let normed = rms_norm_weighted(row, k_norm, w.eps);
        row.copy_from_slice(&normed);
        rope_neox_inplace(row, st.pos, n_rot, w.rope_theta);
    }

    let k_cache = st.qsa_k.entry(l).or_default();
    k_cache.extend_from_slice(&kcur);
    let v_cache = st.qsa_v.entry(l).or_default();
    v_cache.extend_from_slice(&vcur);
    let n_cells = cells + 1;
    *st.qsa_cells.entry(l).or_insert(0) = n_cells;

    let group = nh / nkv;
    let inv_sqrt = 1.0 / (hd as f32).sqrt();
    let mut attn = vec![0.0f32; nh * hd];
    for h in 0..nh {
        let kvh = h / group;
        let qrow = &q[h * hd..(h + 1) * hd];
        let mut scores = vec![0.0f32; n_cells];
        let mut max_score = f32::NEG_INFINITY;
        for t in 0..n_cells {
            let krow = &k_cache[t * kv_dim + kvh * hd..t * kv_dim + (kvh + 1) * hd];
            let v = dot(qrow, krow) * inv_sqrt;
            scores[t] = v;
            if v > max_score {
                max_score = v;
            }
        }
        let mut total = 0.0f32;
        for v in &mut scores {
            *v = (*v - max_score).exp();
            total += *v;
        }
        for v in &mut scores {
            *v /= total;
        }
        let out = &mut attn[h * hd..(h + 1) * hd];
        for t in 0..n_cells {
            let vrow = &v_cache[t * kv_dim + kvh * hd..t * kv_dim + (kvh + 1) * hd];
            let wgt = scores[t];
            for d in 0..hd {
                out[d] += wgt * vrow[d];
            }
        }
        for d in 0..hd {
            out[d] *= sigmoid(gate[h * hd + d]);
        }
    }
    Ok(project(wo, &attn))
}

fn swiglu_named(
    w: &RefWeights,
    gate_name: &str,
    up_name: &str,
    down_name: &str,
    n: usize,
    ff: usize,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let gate = w.expect(gate_name, ff, n)?;
    let up = w.expect(up_name, ff, n)?;
    let down = w.expect(down_name, n, ff)?;
    let g = project(gate, x);
    let u = project(up, x);
    let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
    Ok(project(down, &h))
}

fn swiglu_ffn(w: &RefWeights, prefix: &str, n: usize, ff: usize, x: &[f32]) -> Result<Vec<f32>, String> {
    swiglu_named(
        w,
        &format!("{prefix}.gate.weight"),
        &format!("{prefix}.up.weight"),
        &format!("{prefix}.down.weight"),
        n,
        ff,
        x,
    )
}

fn moe_forward(
    cfg: &ModelGeometry,
    w: &RefWeights,
    l: i64,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let n = cfg.n_embd as usize;
    let ff = cfg.n_ff as usize;
    if cfg.dense() {
        return swiglu_ffn(w, &format!("blk.{l}.ffn"), n, ff, x);
    }
    let ne = cfg.n_expert as usize;
    let k = cfg.n_expert_used as usize;
    let router = w.expect(&format!("blk.{l}.ffn_gate_inp.weight"), ne, n)?;
    let logits = project(router, x);
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs = logits.iter().map(|v| (*v - max_logit).exp()).collect::<Vec<f32>>();
    let sum: f32 = probs.iter().sum();
    for p in &mut probs {
        *p /= sum;
    }
    let mut order: Vec<usize> = (0..ne).collect();
    order.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    order.truncate(k);
    let mut weights: Vec<f32> = order.iter().map(|&e| probs[e]).collect();
    if cfg.norm_topk {
        let s: f32 = weights.iter().sum();
        if s != 0.0 {
            for v in &mut weights {
                *v /= s;
            }
        }
    }
    let mut out = vec![0.0f32; n];
    for (&e, &weight) in order.iter().zip(&weights) {
        let part = swiglu_ffn(w, &format!("blk.{l}.expert.{e}"), n, ff, x)?;
        for i in 0..n {
            out[i] += weight * part[i];
        }
    }
    let shared = swiglu_named(
        w,
        &format!("blk.{l}.ffn_gate_shexp.weight"),
        &format!("blk.{l}.ffn_up_shexp.weight"),
        &format!("blk.{l}.ffn_down_shexp.weight"),
        n,
        ff,
        x,
    )?;
    let gate_row = w.expect(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), 1, n)?;
    let g = sigmoid(dot(&gate_row.data, x));
    for i in 0..n {
        out[i] += g * shared[i];
    }
    Ok(out)
}

fn ple_apply(
    cfg: &ModelGeometry,
    w: &RefWeights,
    st: &mut RefState,
    l: i64,
    token: i32,
) -> Result<(), String> {
    let Some(ple) = &w.ple else { return Ok(()) };
    let n = cfg.n_embd as usize;
    let hc = cfg.hc as usize;
    let d = hc * n;
    let head_dim = cfg.ple_dim as usize;
    if cfg.ple_dim * 16 != cfg.n_embd {
        return Err(format!("reference PLE: ple_dim {} x 16 != n_embd {}", cfg.ple_dim, cfg.n_embd));
    }
    let rows = ngram_rows(token, st.prev, &ple.consts)?;
    if ple.table.cols != head_dim {
        return Err(format!("reference PLE: table row width {} != {}", ple.table.cols, head_dim));
    }
    let mut emb = vec![0.0f32; n];
    for (h, &row) in rows.iter().enumerate() {
        let row = row as usize;
        if row >= ple.table.rows {
            return Err(format!("reference PLE: row {row} is past {} rows", ple.table.rows));
        }
        emb[h * head_dim..(h + 1) * head_dim]
            .copy_from_slice(&ple.table.data[row * head_dim..(row + 1) * head_dim]);
    }
    let name = |suffix: &str| format!("blk.{l}.{suffix}");
    let key = project(w.expect(&name("ple_key.weight"), d, n)?, &emb);
    let value = project(w.expect(&name("ple_value.weight"), n, n)?, &emb);
    let norm_key = w.vector(&name("ple_norm_key.weight"), d)?;
    let norm_query = w.vector(&name("ple_norm_query.weight"), d)?;
    let norm_conv = w.vector(&name("ple_norm_conv.weight"), d)?;
    let conv_w = w.expect(&name("ple_conv1d.weight"), d, 4)?;

    let mut gated = vec![0.0f32; d];
    let mut normalized = vec![0.0f32; d];
    for c in 0..hc {
        let key_row = rms_norm_weighted(&key[c * n..(c + 1) * n], &norm_key[c * n..(c + 1) * n], w.eps);
        let hid_row = rms_norm_weighted(&st.r[c * n..(c + 1) * n], &norm_query[c * n..(c + 1) * n], w.eps);
        let s = dot(&key_row, &hid_row) / (n as f32).sqrt();
        let sign = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 };
        let gate = sigmoid(sign * s.abs().max(1e-6).sqrt());
        for i in 0..n {
            gated[c * n + i] = value[i] * gate;
        }
        normalized[c * n..(c + 1) * n]
            .copy_from_slice(&rms_norm_weighted(&gated[c * n..(c + 1) * n], &norm_conv[c * n..(c + 1) * n], w.eps));
    }
    for c in 0..d {
        let h0 = st.ple_history[c];
        let h1 = st.ple_history[3 * d + c];
        let h2 = st.ple_history[6 * d + c];
        let x3 = normalized[c];
        let sum = h0 * conv_w.data[c * 4]
            + h1 * conv_w.data[c * 4 + 1]
            + h2 * conv_w.data[c * 4 + 2]
            + x3 * conv_w.data[c * 4 + 3];
        st.r[c] += gated[c] + silu(sum);
    }
    // Advance the nine-row normalized history (oldest first).
    for row in 0..8 {
        for c in 0..d {
            st.ple_history[row * d + c] = st.ple_history[(row + 1) * d + c];
        }
    }
    st.ple_history[8 * d..9 * d].copy_from_slice(&normalized);
    Ok(())
}

/// Runs one token through the reference Qwen4-Exp model and returns the logits.
///
/// The state is advanced: GDN state/convolution history, QSA K/V cells, PLE history, the two
/// preceding token ids and the position. Callers can reuse the same state for the next token.
pub fn forward_token(
    cfg: &ModelGeometry,
    w: &RefWeights,
    st: &mut RefState,
    token: i64,
) -> Result<Vec<f32>, String> {
    let n = cfg.n_embd as usize;
    let r = forward_layers(cfg, w, st, token, 0..cfg.n_layers)?;
    let (mixed, _) = hc_read(cfg, w, &r, "output_hc", -1, false)?;
    let head = w.matrix("output.weight")?;
    if head.cols != n {
        return Err(format!("output.weight cols {} != n_embd {n}", head.cols));
    }
    let logits = project(head, &mixed);
    st.r = r;
    finish_token(st, token);
    Ok(logits)
}

/// Runs a sub-range of layers and returns the residual stack at the end (for layer-by-layer parity
/// against another backend). State is updated for the layers run; `forward_token` composes the full
/// range with the head and token-history update.
pub fn forward_layers(
    cfg: &ModelGeometry,
    w: &RefWeights,
    st: &mut RefState,
    token: i64,
    layers: std::ops::Range<i64>,
) -> Result<Vec<f32>, String> {
    let n = cfg.n_embd as usize;
    let hc = cfg.hc as usize;
    let embed = w.matrix("token_embd.weight")?;
    if embed.cols != n {
        return Err(format!("token_embd.weight cols {} != n_embd {n}", embed.cols));
    }
    if token < 0 || token as usize >= embed.rows {
        return Err(format!("token {token} out of range 0..{}", embed.rows));
    }
    let emb = &embed.data[token as usize * n..(token as usize + 1) * n];
    for c in 0..hc {
        st.r[c * n..(c + 1) * n].copy_from_slice(emb);
    }
    let mut r = st.r.clone();
    for l in layers {
        if l == cfg.ple_layer && w.ple.is_some() {
            // PLE reads the current residual stack, not the stale pre-layer snapshot in st.r.
            st.r.copy_from_slice(&r);
            ple_apply(cfg, w, st, l, token as i32)?;
            r.copy_from_slice(&st.r);
        }
        let (mixed, inject) = hc_read(cfg, w, &r, "hc_attn", l, true)?;
        let bo = if is_qsa_layer(cfg, l) {
            qsa_forward(cfg, w, st, l, &mixed)?
        } else {
            gdn_forward(cfg, w, st, l, &mixed)?
        };
        hc_write(cfg, &mut r, &bo, &inject);
        let (mixed, inject) = hc_read(cfg, w, &r, "hc_ffn", l, true)?;
        let bo = moe_forward(cfg, w, l, &mixed)?;
        hc_write(cfg, &mut r, &bo, &inject);
    }
    Ok(r)
}

fn finish_token(st: &mut RefState, token: i64) {
    st.pos += 1;
    st.prev = [st.prev[1], token as i32];
}


