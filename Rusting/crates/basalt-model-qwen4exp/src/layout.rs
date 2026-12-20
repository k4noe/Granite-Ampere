//! The shape checks over every qwen4exp layer, mirroring `src/models/qwen4exp/decode/layout.cpp`.
//!
//! A mismatch is reported with the tensor name, the shape found and the shape required, at load
//! time — not as a wrong number inside a GEMV at token 4000.

use crate::geometry::{is_qsa_layer, ModelGeometry};
use crate::weights::{LayerView, WeightTable};
use basalt_container::WeightKind;

struct Want2 {
    suffix: &'static str,
    ne0: i64,
    ne1: i64,
    qsa_only: bool,
    gdn_only: bool,
}

struct Want1 {
    suffix: &'static str,
    elements: i64,
    kind: WeightKind,
    qsa_only: bool,
    gdn_only: bool,
}

fn kind_id(k: WeightKind) -> i32 {
    match k {
        WeightKind::Verbatim => 0,
        WeightKind::Bf16InF32 => 1,
        WeightKind::F32 => 2,
        WeightKind::F16InF32 => 3,
    }
}

fn fail(v: &LayerView<'_>, suffix: &str, what: &str, got: i64, want: i64) -> String {
    format!(
        "layer {}: {} {what} is {got}, the kernels require {want}",
        v.layer(),
        v.name(suffix)
    )
}

fn check_one(table: &WeightTable, g: &ModelGeometry, layer: i64) -> Result<(), String> {
    let v = LayerView::new(table, layer);
    let qsa = is_qsa_layer(g, layer);

    // The 2-D tensor set, per layer family.
    let want2 = [
        // Gated residual, EVERY layer: the pack's orientation is [hc_dim, hc_lr] and [hc_lr, hc_dim].
        Want2 { suffix: "hc_attn_down.weight", ne0: g.hc_dim(), ne1: g.hc_lr, qsa_only: false, gdn_only: false },
        Want2 { suffix: "hc_attn_up.weight", ne0: g.hc_lr, ne1: g.hc_dim(), qsa_only: false, gdn_only: false },
        Want2 { suffix: "hc_attn_inject.weight", ne0: g.hc_dim(), ne1: g.hc, qsa_only: false, gdn_only: false },
        Want2 { suffix: "hc_ffn_down.weight", ne0: g.hc_dim(), ne1: g.hc_lr, qsa_only: false, gdn_only: false },
        Want2 { suffix: "hc_ffn_up.weight", ne0: g.hc_lr, ne1: g.hc_dim(), qsa_only: false, gdn_only: false },
        Want2 { suffix: "hc_ffn_inject.weight", ne0: g.hc_dim(), ne1: g.hc, qsa_only: false, gdn_only: false },
        // The dense feed-forward, EVERY layer of a dense model.
        Want2 { suffix: "ffn_gate.weight", ne0: g.n_embd, ne1: g.n_ff, qsa_only: false, gdn_only: false },
        Want2 { suffix: "ffn_up.weight", ne0: g.n_embd, ne1: g.n_ff, qsa_only: false, gdn_only: false },
        Want2 { suffix: "ffn_down.weight", ne0: g.n_ff, ne1: g.n_embd, qsa_only: false, gdn_only: false },
        // MoE, EVERY layer.
        Want2 { suffix: "ffn_gate_inp.weight", ne0: g.n_embd, ne1: g.n_expert, qsa_only: false, gdn_only: false },
        Want2 { suffix: "ffn_gate_shexp.weight", ne0: g.n_embd, ne1: g.n_ff, qsa_only: false, gdn_only: false },
        Want2 { suffix: "ffn_up_shexp.weight", ne0: g.n_embd, ne1: g.n_ff, qsa_only: false, gdn_only: false },
        Want2 { suffix: "ffn_down_shexp.weight", ne0: g.n_ff, ne1: g.n_embd, qsa_only: false, gdn_only: false },
        // GDN only.
        Want2 { suffix: "attn_qkv.weight", ne0: g.n_embd, ne1: g.ssm_conv_channels, qsa_only: false, gdn_only: true },
        Want2 { suffix: "attn_gate.weight", ne0: g.n_embd, ne1: g.ssm_value_dim, qsa_only: false, gdn_only: true },
        Want2 { suffix: "ssm_out.weight", ne0: g.ssm_value_dim, ne1: g.n_embd, qsa_only: false, gdn_only: true },
        Want2 { suffix: "ssm_conv1d.weight", ne0: g.ssm_d_conv, ne1: g.ssm_conv_channels, qsa_only: false, gdn_only: true },
        Want2 { suffix: "ssm_alpha.weight", ne0: g.n_embd, ne1: g.ssm_v_heads, qsa_only: false, gdn_only: true },
        Want2 { suffix: "ssm_beta.weight", ne0: g.n_embd, ne1: g.ssm_v_heads, qsa_only: false, gdn_only: true },
        // QSA only.
        Want2 { suffix: "attn_q.weight", ne0: g.n_embd, ne1: 2 * g.n_head * g.head_dim, qsa_only: true, gdn_only: false },
        Want2 { suffix: "attn_k.weight", ne0: g.n_embd, ne1: g.n_head_kv * g.head_dim, qsa_only: true, gdn_only: false },
        Want2 { suffix: "attn_v.weight", ne0: g.n_embd, ne1: g.n_head_kv * g.head_dim, qsa_only: true, gdn_only: false },
        Want2 { suffix: "attn_output.weight", ne0: g.n_head * g.head_dim, ne1: g.n_embd, qsa_only: true, gdn_only: false },
        // The indexer: `q_proj` is the QUERY count and `k_proj` is the KEY width.
        Want2 { suffix: "indexer.q_proj.weight", ne0: g.n_embd, ne1: g.idx_q_heads * g.idx_key_dim, qsa_only: true, gdn_only: false },
        Want2 { suffix: "indexer.k_proj.weight", ne0: g.n_embd, ne1: g.idx_key_dim, qsa_only: true, gdn_only: false },
    ];

    let dense_only = |name: &str| {
        name.starts_with("ffn_") && !name.contains("exps") && !name.contains("inp") && !name.contains("shexp")
    };
    let routed_only = |name: &str| name.contains("inp") || name.contains("shexp");

    for w in &want2 {
        if if g.dense() { routed_only(w.suffix) } else { dense_only(w.suffix) } {
            continue;
        }
        if w.qsa_only && !qsa {
            continue;
        }
        if w.gdn_only && qsa {
            continue;
        }
        let Some(r) = v.get(w.suffix) else {
            return Err(format!("layer {layer}: missing {}", v.name(w.suffix)));
        };
        if r.ne0 != w.ne0 {
            return Err(fail(&v, w.suffix, "ne0", r.ne0, w.ne0));
        }
        if r.ne1 != w.ne1 {
            return Err(fail(&v, w.suffix, "ne1", r.ne1, w.ne1));
        }
    }

    // The 1-D set. Every one of these is F32 except the shared expert's scalar gate, BF16.
    let want1 = [
        Want1 { suffix: "hc_attn_norm.weight", elements: g.hc_dim(), kind: WeightKind::F32, qsa_only: false, gdn_only: false },
        Want1 { suffix: "hc_ffn_norm.weight", elements: g.hc_dim(), kind: WeightKind::F32, qsa_only: false, gdn_only: false },
        Want1 { suffix: "ffn_gate_inp_shexp.weight", elements: g.n_embd, kind: WeightKind::Bf16InF32, qsa_only: false, gdn_only: false },
        Want1 { suffix: "ssm_a", elements: g.ssm_v_heads, kind: WeightKind::F32, qsa_only: false, gdn_only: true },
        Want1 { suffix: "ssm_dt.bias", elements: g.ssm_v_heads, kind: WeightKind::F32, qsa_only: false, gdn_only: true },
        Want1 { suffix: "ssm_norm.weight", elements: g.ssm_state_size, kind: WeightKind::F32, qsa_only: false, gdn_only: true },
        Want1 { suffix: "attn_q_norm.weight", elements: g.head_dim, kind: WeightKind::F32, qsa_only: true, gdn_only: false },
        Want1 { suffix: "attn_k_norm.weight", elements: g.head_dim, kind: WeightKind::F32, qsa_only: true, gdn_only: false },
        Want1 { suffix: "indexer.q_norm.weight", elements: g.idx_key_dim, kind: WeightKind::F32, qsa_only: true, gdn_only: false },
        Want1 { suffix: "indexer.k_norm.weight", elements: g.idx_key_dim, kind: WeightKind::F32, qsa_only: true, gdn_only: false },
    ];

    for w in &want1 {
        if g.dense() && routed_only(w.suffix) {
            continue;
        }
        if w.qsa_only && !qsa {
            continue;
        }
        if w.gdn_only && qsa {
            continue;
        }
        let Some(r) = v.get(w.suffix) else {
            return Err(format!("layer {layer}: missing {}", v.name(w.suffix)));
        };
        if r.elements != w.elements {
            return Err(fail(&v, w.suffix, "elements", r.elements, w.elements));
        }
        if r.kind != w.kind {
            let want_bytes = w.elements as u64 * if w.kind == WeightKind::Bf16InF32 { 2 } else { 4 };
            return Err(format!(
                "layer {layer}: {} is engine form {} ({} B), the kernels read it as form {} ({want_bytes} B)",
                v.name(w.suffix),
                kind_id(r.kind),
                r.bytes,
                kind_id(w.kind)
            ));
        }
    }
    Ok(())
}

/// The shape checks over every layer, plus the cross-layer properties.
pub fn check_all(table: &WeightTable, g: &ModelGeometry) -> Result<(), String> {
    let mut n_qsa = 0i64;
    let mut n_gdn = 0i64;
    for l in 0..g.n_layers {
        check_one(table, g, l)?;
        if is_qsa_layer(g, l) {
            n_qsa += 1;
        } else {
            n_gdn += 1;
        }
    }
    if n_qsa != g.n_qsa_layers() || n_gdn != g.n_gdn_layers() {
        return Err(format!(
            "layer split is {n_qsa} QSA / {n_gdn} GDN, the geometry says {} / {}",
            g.n_qsa_layers(),
            g.n_gdn_layers()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{geometry_from_meta, ModelGeometry};
    use basalt_container::{DenseIndex, GgufMeta, MetaValue, PackMeta};
    use serde_json::json;

    fn meta_with(kv: serde_json::Value) -> PackMeta {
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
        PackMeta {
            json: json!({"gguf_kv": kv, "tensors": {}}),
            gguf: GgufMeta { kv: kv_map, tensors: vec![] },
        }
    }

    fn a3b_meta() -> PackMeta {
        meta_with(json!({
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
        }))
    }

    /// A synthetic dense index with every tensor the layout check requires for a 4-layer qwen4exp
    /// geometry (layers 0-2 GDN, layer 3 QSA).
    fn synthetic_index(g: &ModelGeometry) -> DenseIndex {
        let mut lines = vec![
            "# dense index v3".to_string(),
            "# align 64 pool 1048576 tensors 0".to_string(),
        ];
        let mut add = |name: String, kind: &str, ne0: i64, ne1: i64| {
            let bits = if kind == "0" { 8 } else { 0 };
            lines.push(format!("{name} 0 {kind} 0 0 0 0 {ne0} {ne1} {bits} 0 32 0 0 0 0 0 0 0"));
        };
        for l in 0..g.n_layers {
            let qsa = is_qsa_layer(g, l);
            add(format!("blk.{l}.hc_attn_down.weight"), "0", g.hc_dim(), g.hc_lr);
            add(format!("blk.{l}.hc_attn_up.weight"), "0", g.hc_lr, g.hc_dim());
            add(format!("blk.{l}.hc_attn_inject.weight"), "4", g.hc_dim(), g.hc);
            add(format!("blk.{l}.hc_ffn_down.weight"), "0", g.hc_dim(), g.hc_lr);
            add(format!("blk.{l}.hc_ffn_up.weight"), "0", g.hc_lr, g.hc_dim());
            add(format!("blk.{l}.hc_ffn_inject.weight"), "4", g.hc_dim(), g.hc);
            add(format!("blk.{l}.ffn_gate_inp.weight"), "4", g.n_embd, g.n_expert);
            add(format!("blk.{l}.ffn_gate_shexp.weight"), "0", g.n_embd, g.n_ff);
            add(format!("blk.{l}.ffn_up_shexp.weight"), "0", g.n_embd, g.n_ff);
            add(format!("blk.{l}.ffn_down_shexp.weight"), "0", g.n_ff, g.n_embd);
            add(format!("blk.{l}.hc_attn_norm.weight"), "2", g.hc_dim(), 0);
            add(format!("blk.{l}.hc_ffn_norm.weight"), "2", g.hc_dim(), 0);
            add(format!("blk.{l}.ffn_gate_inp_shexp.weight"), "4", g.n_embd, 1);
            if qsa {
                add(format!("blk.{l}.attn_q.weight"), "0", g.n_embd, 2 * g.n_head * g.head_dim);
                add(format!("blk.{l}.attn_k.weight"), "0", g.n_embd, g.n_head_kv * g.head_dim);
                add(format!("blk.{l}.attn_v.weight"), "0", g.n_embd, g.n_head_kv * g.head_dim);
                add(format!("blk.{l}.attn_output.weight"), "0", g.n_head * g.head_dim, g.n_embd);
                add(format!("blk.{l}.indexer.q_proj.weight"), "0", g.n_embd, g.idx_q_heads * g.idx_key_dim);
                add(format!("blk.{l}.indexer.k_proj.weight"), "0", g.n_embd, g.idx_key_dim);
                add(format!("blk.{l}.attn_q_norm.weight"), "2", g.head_dim, 0);
                add(format!("blk.{l}.attn_k_norm.weight"), "2", g.head_dim, 0);
                add(format!("blk.{l}.indexer.q_norm.weight"), "2", g.idx_key_dim, 0);
                add(format!("blk.{l}.indexer.k_norm.weight"), "2", g.idx_key_dim, 0);
            } else {
                add(format!("blk.{l}.attn_qkv.weight"), "0", g.n_embd, g.ssm_conv_channels);
                add(format!("blk.{l}.attn_gate.weight"), "0", g.n_embd, g.ssm_value_dim);
                add(format!("blk.{l}.ssm_out.weight"), "0", g.ssm_value_dim, g.n_embd);
                add(format!("blk.{l}.ssm_conv1d.weight"), "2", g.ssm_d_conv, g.ssm_conv_channels);
                add(format!("blk.{l}.ssm_alpha.weight"), "4", g.n_embd, g.ssm_v_heads);
                add(format!("blk.{l}.ssm_beta.weight"), "4", g.n_embd, g.ssm_v_heads);
                add(format!("blk.{l}.ssm_a"), "2", g.ssm_v_heads, 0);
                add(format!("blk.{l}.ssm_dt.bias"), "2", g.ssm_v_heads, 0);
                add(format!("blk.{l}.ssm_norm.weight"), "2", g.ssm_state_size, 0);
            }
        }
        DenseIndex::parse(&lines.join("\n"), "test").unwrap()
    }

    #[test]
    fn the_synthetic_index_passes_for_a_four_layer_shape() {
        let mut meta = a3b_meta();
        meta.gguf.kv.insert("qwen4exp.block_count".into(), MetaValue::U64(4));
        let g = geometry_from_meta(&meta).unwrap();
        let idx = synthetic_index(&g);
        let t = WeightTable::from_dense_index(&idx).unwrap();
        check_all(&t, &g).unwrap();
    }

    #[test]
    fn a_wrong_shape_is_reported_by_name() {
        let mut meta = a3b_meta();
        meta.gguf.kv.insert("qwen4exp.block_count".into(), MetaValue::U64(4));
        let g = geometry_from_meta(&meta).unwrap();
        let mut idx = synthetic_index(&g);
        for r in &mut idx.rows {
            if r.name == "blk.3.attn_q.weight" {
                r.ne1 = 1234;
            }
        }
        let t = WeightTable::from_dense_index(&idx).unwrap();
        let err = check_all(&t, &g).unwrap_err();
        assert_eq!(err, "layer 3: blk.3.attn_q.weight ne1 is 1234, the kernels require 8192");
    }

    #[test]
    fn a_missing_tensor_is_reported_by_name() {
        let mut meta = a3b_meta();
        meta.gguf.kv.insert("qwen4exp.block_count".into(), MetaValue::U64(4));
        let g = geometry_from_meta(&meta).unwrap();
        let mut idx = synthetic_index(&g);
        idx.rows.retain(|r| r.name != "blk.0.attn_qkv.weight");
        let t = WeightTable::from_dense_index(&idx).unwrap();
        let err = check_all(&t, &g).unwrap_err();
        assert_eq!(err, "layer 0: missing blk.0.attn_qkv.weight");
    }

    #[test]
    fn a_1d_tensor_in_the_wrong_engine_form_is_refused_with_both_sizes() {
        let mut meta = a3b_meta();
        meta.gguf.kv.insert("qwen4exp.block_count".into(), MetaValue::U64(4));
        let g = geometry_from_meta(&meta).unwrap();
        let mut idx = synthetic_index(&g);
        for r in &mut idx.rows {
            if r.name == "blk.0.ffn_gate_inp_shexp.weight" {
                // F32 (kind 2) instead of BF16 (kind 4): 2048 elements, 8192 B instead of 4096 B.
                r.kind = WeightKind::F32;
                r.raw16 = false;
                r.dst_bytes = 8192;
                r.src_bytes = 8192;
            }
        }
        let t = WeightTable::from_dense_index(&idx).unwrap();
        let err = check_all(&t, &g).unwrap_err();
        assert_eq!(
            err,
            "layer 0: blk.0.ffn_gate_inp_shexp.weight is engine form 2 (8192 B), the kernels read it as form 1 (4096 B)"
        );
    }
}
