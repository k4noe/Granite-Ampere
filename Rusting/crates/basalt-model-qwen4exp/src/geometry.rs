//! What a qwen4exp pack's metadata says about the model.
//!
//! This mirrors `src/models/qwen4exp/meta.hpp` and the `ModelGeometry` / `Shape` definitions in
//! `include/basalt/models/qwen4exp/decode/layout.hpp` and `include/basalt/models/qwen4exp/shape.hpp`.
//! Every width that is a kernel contract is checked here, at load time, with the same refusal text
//! the C++ engine produces — a pack whose metadata names another width is refused instead of running
//! a kernel on a shape it does not take.

use basalt_container::{MetaValue, PackMeta};

/// One of the shapes the kernels are built for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// Hidden size.
    pub embd: i64,
    /// Attention query heads (head width 256).
    pub heads: i64,
    /// GDN value heads (key heads 16, head width 128).
    pub gdn_v: i64,
    /// Indexer head width (4 query heads, one key head).
    pub idx_dim: i64,
    /// Routed (and shared) expert width.
    pub ff: i64,
    /// Hyper-connection low rank.
    pub lr: i64,
}

impl Shape {
    /// GDN conv channels: `2 * 128 * 16 + 128 * gdn_v`.
    pub const fn conv(&self) -> i64 {
        2 * 128 * 16 + 128 * self.gdn_v
    }

    /// GDN value width: `128 * gdn_v`, equal to `heads * 256`.
    pub const fn value(&self) -> i64 {
        128 * self.gdn_v
    }

    /// Indexer query width: `4 * idx_dim`.
    pub const fn idx_q(&self) -> i64 {
        4 * self.idx_dim
    }
}

/// Flash-Next's shape.
pub const K_FLASH: Shape = Shape { embd: 2560, heads: 24, gdn_v: 48, idx_dim: 128, ff: 640, lr: 320 };
/// Qwen4-MoE's shape (transformers' `Qwen4MoeTextConfig` defaults).
pub const K_MOE: Shape = Shape { embd: 2048, heads: 16, gdn_v: 32, idx_dim: 256, ff: 512, lr: 320 };
/// Qwen4-35B-A3B's shape.
pub const K_A3B: Shape = Shape { embd: 2048, heads: 16, gdn_v: 32, idx_dim: 128, ff: 512, lr: 256 };

/// Every shape built in, by index.
pub const K_SHAPES: [Shape; 3] = [K_FLASH, K_MOE, K_A3B];
/// The index of [`K_FLASH`].
pub const K_FLASH_SHAPE: usize = 0;
/// The index of [`K_MOE`].
pub const K_MOE_SHAPE: usize = 1;
/// The index of [`K_A3B`].
pub const K_A3B_SHAPE: usize = 2;

/// The per-layer embedding constants (`include/basalt/models/qwen4exp/kernels/ngram.hpp`).
pub const PLE_N_HEADS: i64 = 16;
pub const PLE_HEAD_DIM: i64 = 160;

/// The model's geometry, taken from the model definition and the artifact's metadata. Every field
/// here is a number a kernel depends on, so a change is a change to a kernel contract and not a
/// tuning knob.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelGeometry {
    pub n_embd: i64,
    pub n_layers: i64,
    /// Every 4th layer is full attention: layers 3, 7, ..., 47 (for the default).
    pub qsa_interval: i64,

    // GDN
    pub ssm_state_size: i64,
    pub ssm_k_heads: i64,
    pub ssm_v_heads: i64,
    pub ssm_d_conv: i64,
    pub ssm_conv_channels: i64,
    pub ssm_value_dim: i64,

    // QSA
    pub n_head: i64,
    pub n_head_kv: i64,
    pub head_dim: i64,
    pub idx_q_heads: i64,
    pub idx_key_dim: i64,
    /// The indexer's budget in cells (a whole number of blocks).
    pub idx_top_k: i64,
    /// Cells pooled into one indexer key.
    pub idx_block: i64,
    /// Rotated dims of an attention head (and of the indexer head).
    pub n_rot: i64,

    // Gated residual, on every layer.
    pub hc: i64,
    pub hc_lr: i64,
    /// The forms the pack's weights are in (from its sections, not its metadata).
    pub native_dense: bool,
    pub hc_bf16: bool,

    // MoE, on every layer.
    /// Routed experts per layer; 0 means a dense model.
    pub n_expert: i64,
    pub n_ff: i64,
    /// Experts the router picks per token. A dense model keeps the default, unused.
    pub n_expert_used: i64,
    /// The router's top-k weights are renormalised to sum to one.
    pub norm_topk: bool,
    /// The GDN output gate is `silu(z)`; false means `sigmoid(z)`.
    pub gdn_gate_silu: bool,

    // Per-layer embeddings (PLE): the layer it feeds, the table's row width and the doc-end id.
    pub ple_layer: i64,
    pub ple_dim: i64,
    pub ple_eos: i64,
}

impl Default for ModelGeometry {
    fn default() -> Self {
        Self {
            n_embd: 2560,
            n_layers: 48,
            qsa_interval: 4,
            ssm_state_size: 128,
            ssm_k_heads: 16,
            ssm_v_heads: 48,
            ssm_d_conv: 4,
            ssm_conv_channels: 10240,
            ssm_value_dim: 6144,
            n_head: 24,
            n_head_kv: 2,
            head_dim: 256,
            idx_q_heads: 4,
            idx_key_dim: 128,
            idx_top_k: 2048,
            idx_block: 4,
            n_rot: 64,
            hc: 4,
            hc_lr: 320,
            native_dense: false,
            hc_bf16: false,
            n_expert: 512,
            n_ff: 640,
            n_expert_used: 10,
            norm_topk: true,
            gdn_gate_silu: false,
            ple_layer: 1,
            ple_dim: 160,
            ple_eos: 248044,
        }
    }
}

impl ModelGeometry {
    /// A dense model has no routed experts.
    pub fn dense(&self) -> bool {
        self.n_expert == 0
    }

    pub fn hc_dim(&self) -> i64 {
        self.hc * self.n_embd
    }

    /// The width of the gated MLP a layer runs besides its routed experts.
    pub fn ffn_width(&self) -> i64 {
        self.n_ff
    }

    /// `layer % qsa_interval == qsa_interval - 1` is full attention.
    pub fn n_qsa_layers(&self) -> i64 {
        self.n_layers / self.qsa_interval
    }

    pub fn n_gdn_layers(&self) -> i64 {
        self.n_layers - self.n_qsa_layers()
    }
}

/// True for the full-attention layers.
pub fn is_qsa_layer(g: &ModelGeometry, layer: i64) -> bool {
    layer % g.qsa_interval == g.qsa_interval - 1
}

/// The index of the shape a geometry's widths make, or `None` when they are none of them.
pub fn shape_of(g: &ModelGeometry) -> Option<usize> {
    K_SHAPES.iter().position(|s| {
        // a dense model has no experts: its feed-forward width is its own, not the shape's expert width
        s.embd == g.n_embd
            && s.heads == g.n_head
            && s.gdn_v == g.ssm_v_heads
            && s.idx_dim == g.idx_key_dim
            && s.lr == g.hc_lr
            && (g.dense() || s.ff == g.n_ff)
    })
}

/// The raw `u` payload of a metadata value, the way the C++ `MetaValue::u` reads (0 when the value
/// carries a string, an array, or a float).
fn u_of(v: &MetaValue) -> i64 {
    v.as_u64().unwrap_or(0) as i64
}

fn widths_text(e: i64, h: i64, v: i64, i: i64, f: i64, r: i64) -> String {
    format!("({e}, {h}, {v}, {i}, {f}, {r})")
}

/// The geometry a pack's metadata states.
///
/// The layer count, the expert count and the top-k are the pack's own; the widths that make a shape
/// must be one of the built shapes together; every other width is a kernel contract, so a pack whose
/// metadata names another one is refused here with the key and the width the kernels are built for.
/// A key the pack leaves out keeps the model's width.
///
/// Returns `Ok(geometry)` or the same semicolon-joined refusal text `geometry_from_meta` returns.
pub fn geometry_from_meta(meta: &PackMeta) -> Result<ModelGeometry, String> {
    let built = ModelGeometry::default();
    let mut out = built.clone();

    struct Field {
        key: &'static str,
        builtin: i64,
        free: bool,
    }
    let fields = [
        Field { key: "qwen4exp.block_count", builtin: built.n_layers, free: true },
        Field { key: "qwen4exp.expert_count", builtin: built.n_expert, free: true },
        Field { key: "qwen4exp.embedding_length", builtin: built.n_embd, free: true },
        Field { key: "qwen4exp.attention.head_count", builtin: built.n_head, free: true },
        Field { key: "qwen4exp.attention.head_count_kv", builtin: built.n_head_kv, free: false },
        Field { key: "qwen4exp.attention.key_length", builtin: built.head_dim, free: false },
        Field { key: "qwen4exp.full_attention_interval", builtin: built.qsa_interval, free: false },
        Field { key: "qwen4exp.ssm.state_size", builtin: built.ssm_state_size, free: false },
        Field { key: "qwen4exp.ssm.group_count", builtin: built.ssm_k_heads, free: false },
        Field { key: "qwen4exp.ssm.time_step_rank", builtin: built.ssm_v_heads, free: true },
        Field { key: "qwen4exp.ssm.conv_kernel", builtin: built.ssm_d_conv, free: false },
        Field { key: "qwen4exp.attention.indexer.head_count", builtin: built.idx_q_heads, free: false },
        Field { key: "qwen4exp.attention.indexer.key_length", builtin: built.idx_key_dim, free: true },
        Field { key: "qwen4exp.attention.indexer.top_k", builtin: built.idx_top_k, free: true },
        Field { key: "qwen4exp.rope.dimension_count", builtin: built.n_rot, free: false },
        Field { key: "qwen4exp.hyper_connection.count", builtin: built.hc, free: false },
        Field { key: "qwen4exp.hyper_connection.low_rank", builtin: built.hc_lr, free: true },
        Field { key: "qwen4exp.expert_feed_forward_length", builtin: built.n_ff, free: true },
        Field { key: "qwen4exp.expert_used_count", builtin: built.n_expert_used, free: true },
    ];

    let mut refused = String::new();
    let mut refuse = |msg: String| {
        if !refused.is_empty() {
            refused.push_str("; ");
        }
        refused.push_str(&msg);
    };

    for f in &fields {
        let Some(v) = meta.kv(f.key) else { continue };
        let val = u_of(v);
        match f.key {
            "qwen4exp.block_count" => out.n_layers = val,
            "qwen4exp.expert_count" => out.n_expert = val,
            "qwen4exp.embedding_length" => out.n_embd = val,
            "qwen4exp.attention.head_count" => out.n_head = val,
            "qwen4exp.attention.head_count_kv" => out.n_head_kv = val,
            "qwen4exp.attention.key_length" => out.head_dim = val,
            "qwen4exp.full_attention_interval" => out.qsa_interval = val,
            "qwen4exp.ssm.state_size" => out.ssm_state_size = val,
            "qwen4exp.ssm.group_count" => out.ssm_k_heads = val,
            "qwen4exp.ssm.time_step_rank" => out.ssm_v_heads = val,
            "qwen4exp.ssm.conv_kernel" => out.ssm_d_conv = val,
            "qwen4exp.attention.indexer.head_count" => out.idx_q_heads = val,
            "qwen4exp.attention.indexer.key_length" => out.idx_key_dim = val,
            "qwen4exp.attention.indexer.top_k" => out.idx_top_k = val,
            "qwen4exp.rope.dimension_count" => out.n_rot = val,
            "qwen4exp.hyper_connection.count" => out.hc = val,
            "qwen4exp.hyper_connection.low_rank" => out.hc_lr = val,
            "qwen4exp.expert_feed_forward_length" => out.n_ff = val,
            "qwen4exp.expert_used_count" => out.n_expert_used = val,
            _ => unreachable!(),
        }
        if !f.free && val != f.builtin {
            refuse(format!("{} = {}, the kernels are built for {}", f.key, val, f.builtin));
        }
    }

    // A dense model: no expert_count (llama.cpp writes none), its feed-forward width in
    // feed_forward_length.
    if meta.kv("qwen4exp.expert_count").is_none() {
        out.n_expert = 0;
    }
    if out.n_expert == 0 {
        if let Some(v) = meta.kv("qwen4exp.feed_forward_length") {
            out.n_ff = u_of(v);
        } else {
            refuse("no qwen4exp.expert_count and no qwen4exp.feed_forward_length".into());
        }
    }

    if shape_of(&out).is_none() {
        let built_in = K_SHAPES
            .iter()
            .map(|s| widths_text(s.embd, s.heads, s.gdn_v, s.idx_dim, s.ff, s.lr))
            .collect::<Vec<_>>()
            .join(", ");
        refuse(format!(
            "the widths (hidden, heads, GDN value heads, indexer, expert, hyper-connection rank) {} are none of the built shapes: {}",
            widths_text(out.n_embd, out.n_head, out.ssm_v_heads, out.idx_key_dim, out.n_ff, out.hc_lr),
            built_in
        ));
    }

    if let Some(v) = meta.kv("qwen4exp.attention.compress_ratios") {
        if let Some(items) = v.as_array() {
            for r in items {
                let r = u_of(r);
                if r != 0 {
                    out.idx_block = r;
                    break;
                }
            }
        }
        if out.idx_block != built.idx_block {
            refuse(format!(
                "qwen4exp.attention.compress_ratios = {}, the kernels are built for {}",
                out.idx_block, built.idx_block
            ));
        }
    }

    // The router and GDN gate knobs (a pack that leaves them out is Flash-Next's: renormalised
    // weights, sigmoid gate).
    if let Some(v) = meta.kv("qwen4exp.expert_weights_norm") {
        out.norm_topk = u_of(v) != 0;
    }
    if let Some(v) = meta.kv("qwen4exp.ssm.output_gate_activation") {
        let s = v.as_str().unwrap_or("");
        if s == "silu" {
            out.gdn_gate_silu = true;
        } else if s != "sigmoid" {
            refuse(format!(
                "qwen4exp.ssm.output_gate_activation = '{s}', the engine knows sigmoid and silu"
            ));
        }
    }

    // The per-layer embeddings: one layer, a row width and an end id, all the pack's own.
    if let Some(v) = meta.kv("qwen4exp.ple.layers") {
        let n = v.as_array().map(|a| a.len()).unwrap_or(0);
        if n > 1 {
            refuse(format!(
                "qwen4exp.ple.layers names {n} layers, the engine feeds one"
            ));
        } else if n == 1 {
            if let Some(items) = v.as_array() {
                out.ple_layer = u_of(&items[0]);
            }
        }
    }
    if let Some(v) = meta.kv("qwen4exp.embedding_length_per_layer_input") {
        out.ple_dim = u_of(v);
    }
    if let Some(v) = meta.kv("qwen4exp.ple.eos_token_id") {
        out.ple_eos = u_of(v);
    }
    if let Some(v) = meta.kv("qwen4exp.ple.layers") {
        if v.as_array().is_some_and(|a| !a.is_empty()) {
            // The per-layer embeddings feed layer 1; a token's sixteen table rows make one
            // hidden-wide vector (the value projection is square), built for 2560 and 2048.
            let width_ok = out.ple_dim * PLE_N_HEADS == out.n_embd
                && out.ple_dim % 32 == 0
                && out.ple_dim <= PLE_HEAD_DIM
                && (out.n_embd == 2560 || out.n_embd == 2048);
            if out.ple_layer != 1 || !width_ok {
                refuse(format!(
                    "the per-layer embeddings (layer {}, rows of {}, hidden {}) are built for layer 1, sixteen rows of a sixteenth of a 2560 or 2048 hidden size",
                    out.ple_layer, out.ple_dim, out.n_embd
                ));
            }
        }
    }

    if out.idx_block == 0 || out.idx_top_k % out.idx_block != 0 {
        refuse("qwen4exp.attention.indexer.top_k is not whole blocks".into());
    }

    out.ssm_conv_channels = 2 * out.ssm_state_size * out.ssm_k_heads + out.ssm_state_size * out.ssm_v_heads;
    out.ssm_value_dim = out.ssm_state_size * out.ssm_v_heads;

    if let Some(v) = meta.kv("qwen4exp.expert_shared_feed_forward_length") {
        if !out.dense() {
            let ff = u_of(v);
            if ff != out.n_ff {
                refuse(format!(
                    "qwen4exp.expert_shared_feed_forward_length = {ff}, it must equal the routed experts' width {}",
                    out.n_ff
                ));
            }
        }
    }

    // The engine's per-token expert buffers (the peers' entries, the hit scratch) hold up to 10
    // picks, Flash-Next's top-k.
    if !out.dense() && (out.n_expert_used < 1 || out.n_expert_used > 10 || out.n_expert_used > out.n_expert) {
        refuse(format!(
            "qwen4exp.expert_used_count = {}, the engine picks 1 to 10 of the layer's {} experts",
            out.n_expert_used, out.n_expert
        ));
    }

    if out.qsa_interval == 0 || out.n_layers % out.qsa_interval != 0 {
        refuse(format!(
            "the layer count is not whole groups of {}",
            out.qsa_interval
        ));
    }

    if refused.is_empty() { Ok(out) } else { Err(refused) }
}

/// The architecture guard `validate_meta` performs: the architecture name, the four required keys,
/// then the geometry.
pub fn validate_meta(meta: &PackMeta) -> Result<ModelGeometry, String> {
    let Some(arch) = meta.kv("general.architecture") else {
        return Err("missing general.architecture".into());
    };
    let arch = arch.as_str().unwrap_or("");
    if arch != "qwen4exp" {
        return Err(format!(
            "architecture is '{arch}', this adapter requires 'qwen4exp'"
        ));
    }
    for key in [
        "qwen4exp.block_count",
        "qwen4exp.embedding_length",
        "qwen4exp.attention.head_count",
        "qwen4exp.attention.head_count_kv",
    ] {
        if meta.kv(key).is_none() {
            return Err(format!("missing {key}"));
        }
    }
    geometry_from_meta(meta)
}

/// What `describe_meta` reports to the shared engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDesc {
    pub arch: &'static str,
    pub n_layers: i64,
    pub n_embd: i64,
    pub n_expert: i64,
    pub n_expert_used: i64,
    pub n_ff_exp: i64,
    pub n_vocab: i64,
}

/// The engine-facing description a pack's metadata states (vocabulary size is qwen4exp's fixed
/// `248320`).
pub fn describe_meta(meta: &PackMeta) -> Result<ModelDesc, String> {
    let g = geometry_from_meta(meta)?;
    Ok(ModelDesc {
        arch: "qwen4exp",
        n_layers: g.n_layers,
        n_embd: g.n_embd,
        n_expert: g.n_expert,
        n_expert_used: if g.dense() { 0 } else { g.n_expert_used },
        n_ff_exp: g.n_ff,
        n_vocab: 248320,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn params(meta: &PackMeta) -> Result<ModelGeometry, String> {
        validate_meta(meta)
    }

    // A tiny helper to build a PackMeta straight from a gguf_kv object without a container.
    fn meta_with(kv: serde_json::Value) -> PackMeta {
        let json = json!({ "gguf_kv": kv, "tensors": {} });
        // PackMeta::load needs a file; build the GgufMeta by hand through serde values the same
        // way meta.rs does.
        use basalt_container::{GgufMeta, MetaValue};
        fn conv(j: &serde_json::Value) -> MetaValue {
            match j {
                serde_json::Value::Bool(b) => MetaValue::Bool(*b),
                serde_json::Value::Number(n) => {
                    if let Some(u) = n.as_u64() {
                        MetaValue::U64(u)
                    } else if let Some(i) = n.as_i64() {
                        MetaValue::I64(i)
                    } else {
                        MetaValue::F64(n.as_f64().unwrap_or(0.0))
                    }
                }
                serde_json::Value::String(s) => MetaValue::String(s.clone()),
                serde_json::Value::Array(a) => MetaValue::Array(a.iter().map(conv).collect()),
                _ => MetaValue::U32(0),
            }
        }
        let mut kv_map = std::collections::BTreeMap::new();
        if let Some(o) = kv.as_object() {
            for (k, v) in o {
                kv_map.insert(k.clone(), conv(v));
            }
        }
        PackMeta { json, gguf: GgufMeta { kv: kv_map, tensors: vec![] } }
    }

    fn a3b_kv() -> serde_json::Value {
        json!({
            "general.architecture": "qwen4exp",
            "qwen4exp.block_count": 40,
            "qwen4exp.embedding_length": 2048,
            "qwen4exp.attention.head_count": 16,
            "qwen4exp.attention.head_count_kv": 2,
            "qwen4exp.attention.key_length": 256,
            "qwen4exp.full_attention_interval": 4,
            "qwen4exp.ssm.state_size": 128,
            "qwen4exp.ssm.group_count": 16,
            "qwen4exp.ssm.time_step_rank": 32,
            "qwen4exp.ssm.conv_kernel": 4,
            "qwen4exp.attention.indexer.head_count": 4,
            "qwen4exp.attention.indexer.key_length": 128,
            "qwen4exp.attention.indexer.top_k": 2048,
            "qwen4exp.rope.dimension_count": 64,
            "qwen4exp.hyper_connection.count": 4,
            "qwen4exp.hyper_connection.low_rank": 256,
            "qwen4exp.expert_count": 256,
            "qwen4exp.expert_used_count": 8,
            "qwen4exp.expert_feed_forward_length": 512,
            "qwen4exp.expert_shared_feed_forward_length": 512,
            "qwen4exp.ssm.output_gate_activation": "sigmoid",
            "qwen4exp.ple.layers": [1],
            "qwen4exp.embedding_length_per_layer_input": 128,
            "qwen4exp.attention.compress_ratios": [0, 0, 0, 4]
        })
    }

    #[test]
    fn a3b_metadata_selects_the_a3b_shape() {
        let g = params(&meta_with(a3b_kv())).unwrap();
        assert_eq!(shape_of(&g), Some(K_A3B_SHAPE));
        assert_eq!(g.n_layers, 40);
        assert_eq!(g.n_expert, 256);
        assert_eq!(g.n_expert_used, 8);
        assert_eq!(g.n_ff, 512);
        assert_eq!(g.ssm_conv_channels, 2 * 128 * 16 + 128 * 32);
        assert_eq!(g.ssm_value_dim, 128 * 32);
        assert_eq!(g.hc_dim(), 8192);
        assert_eq!(g.n_qsa_layers(), 10);
        assert_eq!(g.n_gdn_layers(), 30);
        for l in 0..40 {
            assert_eq!(is_qsa_layer(&g, l), l % 4 == 3, "layer {l}");
        }
        assert!(g.norm_topk);
        assert!(!g.gdn_gate_silu);
    }

    #[test]
    fn a_missing_architecture_is_refused() {
        let err = params(&meta_with(json!({}))).unwrap_err();
        assert_eq!(err, "missing general.architecture");
    }

    #[test]
    fn another_architecture_is_refused() {
        let err = params(&meta_with(json!({"general.architecture": "gemma4"}))).unwrap_err();
        assert_eq!(err, "architecture is 'gemma4', this adapter requires 'qwen4exp'");
    }

    #[test]
    fn a_missing_required_key_is_named() {
        let mut kv = a3b_kv();
        kv.as_object_mut().unwrap().remove("qwen4exp.attention.head_count_kv");
        let err = params(&meta_with(kv)).unwrap_err();
        assert_eq!(err, "missing qwen4exp.attention.head_count_kv");
    }

    #[test]
    fn a_contract_width_is_refused_with_the_built_value() {
        let mut kv = a3b_kv();
        kv["qwen4exp.attention.key_length"] = json!(128);
        let err = params(&meta_with(kv)).unwrap_err();
        assert!(err.contains("qwen4exp.attention.key_length = 128, the kernels are built for 256"), "{err}");
    }

    #[test]
    fn a_pack_width_that_matches_no_shape_is_refused() {
        let mut kv = a3b_kv();
        kv["qwen4exp.hyper_connection.low_rank"] = json!(320);
        kv["qwen4exp.expert_feed_forward_length"] = json!(512);
        // (2048, 16, 32, 128, 512, 320) is not one of the built shapes (Flash/MoE/A3B).
        let err = params(&meta_with(kv)).unwrap_err();
        assert!(err.contains("are none of the built shapes"), "{err}");
    }

    #[test]
    fn a_dense_model_takes_its_own_feed_forward_width() {
        let mut kv = a3b_kv();
        kv.as_object_mut().unwrap().remove("qwen4exp.expert_count");
        kv.as_object_mut().unwrap().remove("qwen4exp.expert_feed_forward_length");
        kv["qwen4exp.feed_forward_length"] = json!(1024);
        let g = params(&meta_with(kv)).unwrap();
        assert!(g.dense());
        assert_eq!(g.n_ff, 1024);
        assert_eq!(shape_of(&g), Some(K_A3B_SHAPE));
    }

    #[test]
    fn a_dense_pack_without_any_feed_forward_width_is_refused() {
        let mut kv = a3b_kv();
        kv.as_object_mut().unwrap().remove("qwen4exp.expert_count");
        kv.as_object_mut().unwrap().remove("qwen4exp.expert_feed_forward_length");
        let err = params(&meta_with(kv)).unwrap_err();
        assert!(err.contains("no qwen4exp.expert_count and no qwen4exp.feed_forward_length"), "{err}");
    }

    #[test]
    fn the_gate_activation_and_top_k_are_checked() {
        let mut kv = a3b_kv();
        kv["qwen4exp.ssm.output_gate_activation"] = json!("gelu");
        let err = params(&meta_with(kv)).unwrap_err();
        assert!(err.contains("the engine knows sigmoid and silu"), "{err}");

        let mut kv = a3b_kv();
        kv["qwen4exp.ssm.output_gate_activation"] = json!("silu");
        assert!(params(&meta_with(kv)).unwrap().gdn_gate_silu);

        let mut kv = a3b_kv();
        kv["qwen4exp.attention.indexer.top_k"] = json!(2050);
        let err = params(&meta_with(kv)).unwrap_err();
        assert!(err.contains("not whole blocks"), "{err}");
    }

    #[test]
    fn the_ple_rules_are_checked() {
        let mut kv = a3b_kv();
        kv["qwen4exp.ple.layers"] = json!([1, 2]);
        let err = params(&meta_with(kv)).unwrap_err();
        assert!(err.contains("names 2 layers, the engine feeds one"), "{err}");

        let mut kv = a3b_kv();
        kv["qwen4exp.embedding_length_per_layer_input"] = json!(96);
        let err = params(&meta_with(kv)).unwrap_err();
        assert!(err.contains("the per-layer embeddings"), "{err}");
    }

    #[test]
    fn the_expert_range_and_layer_group_are_checked() {
        let mut kv = a3b_kv();
        kv["qwen4exp.expert_used_count"] = json!(11);
        let err = params(&meta_with(kv)).unwrap_err();
        assert!(err.contains("the engine picks 1 to 10"), "{err}");

        let mut kv = a3b_kv();
        kv["qwen4exp.block_count"] = json!(42);
        let err = params(&meta_with(kv)).unwrap_err();
        assert!(err.contains("the layer count is not whole groups of 4"), "{err}");
    }

    #[test]
    fn the_shared_expert_width_must_equal_the_routed_width() {
        let mut kv = a3b_kv();
        kv["qwen4exp.expert_shared_feed_forward_length"] = json!(1024);
        let err = params(&meta_with(kv)).unwrap_err();
        assert!(err.contains("must equal the routed experts' width 512"), "{err}");
    }

    #[test]
    fn describe_reports_the_engine_dimensions() {
        let d = describe_meta(&meta_with(a3b_kv())).unwrap();
        assert_eq!(d.arch, "qwen4exp");
        assert_eq!(d.n_layers, 40);
        assert_eq!(d.n_embd, 2048);
        assert_eq!(d.n_expert, 256);
        assert_eq!(d.n_expert_used, 8);
        assert_eq!(d.n_ff_exp, 512);
        assert_eq!(d.n_vocab, 248320);
    }
}
