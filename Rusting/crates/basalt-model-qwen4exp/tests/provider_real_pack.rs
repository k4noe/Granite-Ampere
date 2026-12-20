//! Validation of the typed weight view over the real Qwen4-35B-A3B NVFP4 pack.
//!
//! The test locates the pack from `BASALT_QWEN4_PACK` or the machine's default path. When neither
//! exists it skips (a checkout without the 39 GiB model must still run unit tests); CI or a machine
//! with the pack gets the full mapping and decoding checks.

use basalt_container::ModelFile;
use basalt_model_qwen4exp::{
    decode_nvfp4_expert, MtpKind, PackWeights, WeightStorage, K_A3B_SHAPE,
};
use basalt_quant::{decode_nvfp4_block, Nvfp4Tail};
use std::path::PathBuf;

fn pack_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("BASALT_QWEN4_PACK") {
        let p = PathBuf::from(p);
        if p.exists() {
            return Some(p);
        }
    }
    let default = PathBuf::from(r"C:\AI\Model\basalt\Qwen4-35B-A3B-Basalt\Qwen4-35B-A3B-NVFP4.basalt");
    default.exists().then_some(default)
}

#[test]
fn real_qwen4_pack_maps_and_decodes_every_weight_source() {
    let Some(path) = pack_path() else {
        eprintln!("skipping real-pack weight-view test: no Qwen4 pack at BASALT_QWEN4_PACK or the default path");
        return;
    };
    let mf = ModelFile::open(&path).expect("open real Qwen4 pack");
    let pw = PackWeights::open(&mf).expect("validate and map the real Qwen4 pack");

    assert_eq!(pw.shape_index, Some(K_A3B_SHAPE));
    assert_eq!(pw.geometry.n_layers, 40);
    assert_eq!(pw.geometry.n_expert, 256);
    assert_eq!(pw.geometry.n_expert_used, 8);
    assert_eq!(pw.geometry.n_ff, 512);
    assert_eq!(pw.geometry.hc_lr, 256);
    assert_eq!(pw.dense_i8.len(), 270);
    assert_eq!(pw.hc_fp8.len(), 168);
    assert_eq!(pw.gguf_tensors.len(), 2);
    assert_eq!(pw.dense_index.as_ref().unwrap().rows.len(), 739);
    // 739 dense-index rows plus the 162 non-draft hc_fp8 rows added to the table.
    assert_eq!(pw.dense_table.len(), 901);

    // Dense pool row (F32), raw BF16 and raw F16 rows.
    let a = pw.resolve("blk.0.ssm_a").unwrap();
    assert!(matches!(a.storage, WeightStorage::DenseF32(_)));
    assert_eq!((a.rows, a.cols), (1, 32));
    assert_eq!(a.decode().unwrap().len(), 32);

    let ple_key = pw.resolve("blk.1.ple_key.weight").unwrap();
    assert!(matches!(ple_key.storage, WeightStorage::DenseBf16(_)));
    assert_eq!((ple_key.rows, ple_key.cols), (8192, 2048));

    let ple_conv = pw.resolve("blk.1.ple_conv1d.weight").unwrap();
    assert!(matches!(ple_conv.storage, WeightStorage::DenseF16(_)));
    assert_eq!((ple_conv.rows, ple_conv.cols), (8192, 4));

    // int8 rows: a layer projection, the shared expert and the output head.
    let qkv = pw.resolve("blk.0.attn_qkv.weight").unwrap();
    assert!(matches!(qkv.storage, WeightStorage::RowI8(_)));
    assert_eq!((qkv.rows, qkv.cols), (8192, 2048));
    let row = match qkv.storage {
        WeightStorage::RowI8(r) => r,
        _ => unreachable!(),
    };
    let scale0 = f32::from_le_bytes(row.scales[..4].try_into().unwrap());
    let qkv_values = qkv.decode().unwrap();
    for c in 0..16 {
        let want = (row.codes[c] as i8) as f32 * scale0;
        assert_eq!(qkv_values[c], want, "row-int8 value {c}");
    }
    let shexp = pw.resolve("blk.0.ffn_gate_shexp.weight").unwrap();
    assert!(matches!(shexp.storage, WeightStorage::RowI8(_)));
    assert_eq!((shexp.rows, shexp.cols), (512, 2048));
    let head = pw.resolve("output.weight").unwrap();
    assert!(matches!(head.storage, WeightStorage::RowI8(_)));
    assert_eq!((head.rows, head.cols), (248320, 2048));

    // FP8 rows: a non-draft hyper-connection matrix and the MTP hyper-connection matrix.
    for (name, rows, cols) in [
        ("blk.0.hc_attn_down.weight", 256, 8192),
        ("blk.29.hc_ffn_up.weight", 8192, 256),
        ("output_hc_up.weight", 8192, 256),
        ("mtp.attn_hyper_connection.input_mix_weight_down.weight", 256, 8192),
    ] {
        let w = pw.resolve(name).unwrap();
        assert!(matches!(w.storage, WeightStorage::Fp8Row(_)), "{name}");
        assert_eq!((w.rows, w.cols), (rows, cols), "{name}");
    }
    let down = pw.resolve("blk.0.hc_attn_down.weight").unwrap();
    let fpr = match down.storage {
        WeightStorage::Fp8Row(r) => r,
        _ => unreachable!(),
    };
    let scale0 = basalt_quant::bf16_to_f32(u16::from_le_bytes(fpr.scales[..2].try_into().unwrap()));
    let decoded = down.decode().unwrap();
    for c in 0..16 {
        assert_eq!(decoded[c], basalt_quant::decode_e4m3(fpr.codes[c]) * scale0, "fp8 value {c}");
    }

    // GGUF view: token embedding Q8_0 and the PLE table IQ4_NL, including a row gather.
    let emb = pw.resolve("token_embd.weight").unwrap();
    match &emb.storage {
        WeightStorage::Gguf(g) => {
            assert_eq!(g.type_id, 8);
            assert_eq!(g.type_name, "Q8_0");
        }
        _ => panic!("token embedding is not GGUF"),
    }
    assert_eq!((emb.rows, emb.cols), (248320, 2048));
    let mut emb_row = vec![0f32; 2048];
    pw.gguf_rows("token_embd.weight", &[0], &mut emb_row).unwrap();
    assert!(emb_row.iter().all(|v| v.is_finite()));

    let ple = pw.resolve("per_layer_token_embd.weight").unwrap();
    match &ple.storage {
        WeightStorage::Gguf(g) => {
            assert_eq!(g.type_id, 20);
            assert_eq!(g.type_name, "IQ4_NL");
        }
        _ => panic!("PLE table is not GGUF"),
    }
    assert_eq!((ple.rows, ple.cols), (160003584, 128));
    let mut gathered = vec![0f32; 2 * 128];
    pw.gguf_rows("per_layer_token_embd.weight", &[0, 77], &mut gathered).unwrap();
    assert!(gathered.iter().all(|v| v.is_finite()));
    assert!(gathered.iter().any(|v| *v != 0.0));

    // MTP drafter: simple dense index (Q8_0, BF16, F32), Q2_0 experts and draft vocabulary.
    let mtp = pw.mtp.as_ref().expect("mtp view");
    assert_eq!(mtp.tensors.len(), 23);
    assert_eq!(mtp.find("fc_embedding.weight").unwrap().kind, MtpKind::Q8_0);
    assert_eq!(mtp.find("fc_embedding.weight").unwrap().rows, 2048);
    assert!(mtp.draft_vocab.is_some());
    assert_eq!(mtp.expert_blob_bytes, 884_736);
    let blob = mtp.expert_blob(0).unwrap();
    assert_eq!(blob.len(), 884_736);
    let fc = pw.resolve("fc_embedding.weight").unwrap();
    assert_eq!((fc.rows, fc.cols), (2048, 2048));
    assert_eq!(fc.decode().unwrap().len(), 2048 * 2048);

    // DFlash 2 drafter: config and tensor table (BF16, Q8_0, candidate codebooks).
    let df = pw.dflash2.as_ref().expect("dflash2 view");
    assert_eq!(df.config.layers, 5);
    assert_eq!(df.config.block, 8);
    assert_eq!(df.config.target_layers.len(), 5);
    assert_eq!(df.tensors.len(), 81);
    let fc = pw.resolve("fc.weight").unwrap();
    match &fc.storage {
        WeightStorage::Dflash2(t) => {
            assert_eq!(t.type_name, "Q8_0");
            assert_eq!((t.rows, t.cols), (2048, 10240));
        }
        _ => panic!("dflash2 fc is not mapped"),
    }
    assert_eq!(fc.decode().unwrap().len(), 2048 * 10240);
    let selector = pw.resolve("candidate_selector.hidden_projection.weight").unwrap();
    assert!(matches!(selector.storage, WeightStorage::Dflash2(_)));
    assert_eq!(selector.decode().unwrap().len(), 256 * 2048);

    // Routed experts: layout and one complete NVFP4 expert decode with its FP32 tail.
    let ex = pw.experts.as_ref().expect("experts view");
    assert_eq!(ex.layout.version, 6);
    assert_eq!(ex.layout.n_expert, 256);
    assert_eq!(ex.layout.layers.len(), 40);
    assert_eq!(ex.layout.total_bytes, Some(18_119_557_120));
    assert!(ex.section.len() as u64 >= ex.layout.total);
    let blob = ex.blob(0, 0).unwrap();
    assert_eq!(blob.len(), 1_769_488);
    let decoded = ex.decode_nvfp4_expert(0, 0, 2048, 512).unwrap();
    assert_eq!(decoded.gate_up.len(), 2 * 512 * 2048);
    assert_eq!(decoded.down.len(), 2048 * 512);
    assert_eq!(decoded.tail, Nvfp4Tail::read(blob));
    assert!(decoded.tail.s_gate.is_finite() && decoded.tail.s_up.is_finite() && decoded.tail.s_down.is_finite());
    assert!(decoded.gate_up.iter().all(|v| v.is_finite()));
    assert!(decoded.down.iter().all(|v| v.is_finite()));
    // Exact first block: the block decoder times the gate tail scale.
    let mut scratch = [0f32; 64];
    decode_nvfp4_block(&blob[..36], &mut scratch);
    for k in 0..64 {
        assert_eq!(decoded.gate_up[k], scratch[k] * decoded.tail.s_gate, "expert gate value {k}");
    }
    // The standalone decoder agrees with the view's expert decoder.
    let direct = decode_nvfp4_expert(blob, 2048, 512).unwrap();
    assert_eq!(direct.tail, decoded.tail);
    assert_eq!(&direct.gate_up[..1024], &decoded.gate_up[..1024]);
}


