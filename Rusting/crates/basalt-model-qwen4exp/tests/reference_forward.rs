//! CPU reference forward over a small synthetic Qwen4-Exp fixture.
//!
//! The fixture is a dense-width-free tiny model with four layers (three GDN, one QSA), four
//! hyper-connection streams, four routed experts (top-2) plus a shared expert, and PLE on layer 1.
//! It exercises every operation of `reference::forward_token` and checks recurrence, cache growth,
//! determinism and prefix independence.

use basalt_model_qwen4exp::{forward_token, ModelGeometry, PleConsts, RefMatrix, RefState, RefWeights};

const N: usize = 16;
const HC: usize = 4;
const LR: usize = 4;
const D: usize = HC * N;
const S: usize = 4;
const HK: usize = 2;
const HV: usize = 4;
const C: usize = 2 * S * HK + S * HV;
const VDIM: usize = S * HV;
const NH: usize = 4;
const NKV: usize = 2;
const HD: usize = 8;
const KV_DIM: usize = NKV * HD;
const FF: usize = 6;
const N_EXPERT: usize = 4;
const VOCAB: usize = 10;
const HEAD_VOCAB: usize = 8;

fn tiny_geometry() -> ModelGeometry {
    ModelGeometry {
        n_embd: N as i64,
        n_layers: 4,
        qsa_interval: 4,
        ssm_state_size: S as i64,
        ssm_k_heads: HK as i64,
        ssm_v_heads: HV as i64,
        ssm_d_conv: 4,
        ssm_conv_channels: C as i64,
        ssm_value_dim: VDIM as i64,
        n_head: NH as i64,
        n_head_kv: NKV as i64,
        head_dim: HD as i64,
        idx_q_heads: 4,
        idx_key_dim: 4,
        idx_top_k: 8,
        idx_block: 2,
        n_rot: 4,
        hc: HC as i64,
        hc_lr: LR as i64,
        native_dense: false,
        hc_bf16: false,
        n_expert: N_EXPERT as i64,
        n_ff: FF as i64,
        n_expert_used: 2,
        norm_topk: true,
        gdn_gate_silu: false,
        ple_layer: 1,
        ple_dim: 1,
        ple_eos: 99,
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = ((self.0 >> 33) as u32) as f32 / 2147483648.0; // [0, 1)
        v - 0.5
    }
    fn mat(&mut self, rows: usize, cols: usize, scale: f32) -> RefMatrix {
        let data = (0..rows * cols).map(|_| self.next() * scale).collect();
        RefMatrix::new(rows, cols, data)
    }
    fn gamma(&mut self, rows: usize, cols: usize) -> RefMatrix {
        let data = (0..rows * cols).map(|_| 1.0 + self.next() * 0.2).collect();
        RefMatrix::new(rows, cols, data)
    }
}

fn fixture() -> (ModelGeometry, RefWeights) {
    let cfg = tiny_geometry();
    let mut r = Rng(0x1234_5678_9abc_def0);
    let mut w = RefWeights::new();
    w.rope_theta = 10_000.0;
    w.set_matrix("token_embd.weight", r.mat(VOCAB, N, 0.6));
    w.set_matrix("output.weight", r.mat(HEAD_VOCAB, N, 0.4));

    // Final hyper-connection read.
    w.set_matrix("output_hc_norm.weight", r.gamma(D, 1));
    w.set_matrix("output_hc_down.weight", r.mat(LR, D, 0.25));
    w.set_matrix("output_hc_up.weight", r.mat(D, LR, 0.25));

    for l in 0..cfg.n_layers {
        for prefix in ["hc_attn", "hc_ffn"] {
            w.set_matrix(format!("blk.{l}.{prefix}_norm.weight"), r.gamma(D, 1));
            w.set_matrix(format!("blk.{l}.{prefix}_down.weight"), r.mat(LR, D, 0.25));
            w.set_matrix(format!("blk.{l}.{prefix}_up.weight"), r.mat(D, LR, 0.25));
            w.set_matrix(format!("blk.{l}.{prefix}_inject.weight"), r.mat(HC, D, 0.2));
        }
        let k = format!("blk.{l}");
        w.set_matrix(format!("{k}.ffn_gate_inp.weight"), r.mat(N_EXPERT, N, 0.4));
        w.set_matrix(format!("{k}.ffn_gate_inp_shexp.weight"), r.mat(1, N, 0.3));
        for (name, rows, cols) in [
            ("ffn_gate_shexp.weight", FF, N),
            ("ffn_up_shexp.weight", FF, N),
            ("ffn_down_shexp.weight", N, FF),
        ] {
            w.set_matrix(format!("{k}.{name}"), r.mat(rows, cols, 0.4));
        }
        for e in 0..N_EXPERT {
            for (name, rows, cols) in [
                ("gate.weight", FF, N),
                ("up.weight", FF, N),
                ("down.weight", N, FF),
            ] {
                w.set_matrix(format!("{k}.expert.{e}.{name}"), r.mat(rows, cols, 0.35));
            }
        }
        if l == 3 {
            // QSA layer.
            w.set_matrix(format!("{k}.attn_q.weight"), r.mat(2 * NH * HD, N, 0.3));
            w.set_matrix(format!("{k}.attn_k.weight"), r.mat(KV_DIM, N, 0.3));
            w.set_matrix(format!("{k}.attn_v.weight"), r.mat(KV_DIM, N, 0.3));
            w.set_matrix(format!("{k}.attn_output.weight"), r.mat(N, NH * HD, 0.3));
            w.set_matrix(format!("{k}.attn_q_norm.weight"), r.gamma(HD, 1));
            w.set_matrix(format!("{k}.attn_k_norm.weight"), r.gamma(HD, 1));
            w.set_matrix(format!("{k}.indexer.q_proj.weight"), r.mat(16, N, 0.2));
            w.set_matrix(format!("{k}.indexer.k_proj.weight"), r.mat(4, N, 0.2));
        } else {
            // GDN layer.
            w.set_matrix(format!("{k}.attn_qkv.weight"), r.mat(C, N, 0.25));
            w.set_matrix(format!("{k}.attn_gate.weight"), r.mat(VDIM, N, 0.25));
            w.set_matrix(format!("{k}.ssm_out.weight"), r.mat(N, VDIM, 0.25));
            w.set_matrix(format!("{k}.ssm_conv1d.weight"), r.mat(C, 4, 0.35));
            w.set_matrix(format!("{k}.ssm_alpha.weight"), r.mat(HV, N, 0.25));
            w.set_matrix(format!("{k}.ssm_beta.weight"), r.mat(HV, N, 0.25));
            let dt = (0..HV).map(|_| r.next() * 0.4).collect();
            w.set_matrix(format!("{k}.ssm_dt.bias"), RefMatrix::new(HV, 1, dt));
            // ssm_a is negative in this model, giving a decaying recurrence.
            let a = (0..HV).map(|_| -0.2 - r.next().abs() * 0.4).collect();
            w.set_matrix(format!("{k}.ssm_a"), RefMatrix::new(HV, 1, a));
            w.set_matrix(format!("{k}.ssm_norm.weight"), r.gamma(S, 1));
        }
    }

    // PLE on layer 1. The table has 32 rows of one value (16 heads x two rows each).
    w.set_matrix("blk.1.ple_key.weight", r.mat(D, N, 0.2));
    w.set_matrix("blk.1.ple_value.weight", r.mat(N, N, 0.2));
    w.set_matrix("blk.1.ple_norm_key.weight", r.gamma(D, 1));
    w.set_matrix("blk.1.ple_norm_query.weight", r.gamma(D, 1));
    w.set_matrix("blk.1.ple_norm_conv.weight", r.gamma(D, 1));
    w.set_matrix("blk.1.ple_conv1d.weight", r.mat(D, 4, 0.35));
    let consts = PleConsts {
        mult: [23703573157769, 20109073645365, 8052911324071],
        vocab: vec![2; 16],
        offsets: (0..16).map(|h| (h * 2) as u64).collect(),
        eos: 99,
    };
    w.set_ple(consts, r.mat(32, 1, 0.8));
    (cfg, w)
}

#[test]
fn synthetic_qwen4_reference_forward_is_finite_and_deterministic() {
    let (cfg, w) = fixture();
    let mut st = RefState::new(&cfg);
    let mut logits = Vec::new();
    for tok in [1i64, 2, 3] {
        let out = forward_token(&cfg, &w, &mut st, tok).unwrap();
        assert_eq!(out.len(), HEAD_VOCAB);
        assert!(out.iter().all(|v| v.is_finite()), "non-finite logits at token {tok}");
        logits.push(out);
    }
    assert_eq!(st.pos, 3);
    assert_eq!(st.prev, [2, 3]);
    assert!(logits[0] != logits[1] && logits[1] != logits[2]);

    // All recurrent/cache state advanced.
    for l in [0i64, 1, 2] {
        assert_eq!(st.gdn_state[&l].len(), S * HV * S);
        assert!(st.gdn_state[&l].iter().any(|v| *v != 0.0), "GDN state layer {l}");
        assert_eq!(st.gdn_conv[&l].len(), C * 3);
        assert!(st.gdn_conv[&l].iter().any(|v| *v != 0.0), "GDN conv layer {l}");
    }
    assert_eq!(st.qsa_cells[&3], 3);
    assert_eq!(st.qsa_k[&3].len(), 3 * KV_DIM);
    assert_eq!(st.qsa_v[&3].len(), 3 * KV_DIM);
    assert!(st.ple_history[8 * D..9 * D].iter().any(|v| *v != 0.0));

    // The same token fixtures on a fresh state give bit-identical logits.
    let mut st2 = RefState::new(&cfg);
    for (i, tok) in [1i64, 2, 3].into_iter().enumerate() {
        let out = forward_token(&cfg, &w, &mut st2, tok).unwrap();
        assert_eq!(out, logits[i], "determinism at step {i}");
    }

    // The first token's logits do not depend on tokens that follow it (causal prefix property).
    let mut st3 = RefState::new(&cfg);
    let first_alone = forward_token(&cfg, &w, &mut st3, 1).unwrap();
    assert_eq!(first_alone, logits[0]);
    assert_eq!(st3.pos, 1);
}

#[test]
fn synthetic_qwen4_reference_uses_history_after_the_first_token() {
    let (cfg, w) = fixture();
    let mut st_seq = RefState::new(&cfg);
    let _ = forward_token(&cfg, &w, &mut st_seq, 1).unwrap();
    let second_with_history = forward_token(&cfg, &w, &mut st_seq, 2).unwrap();
    let mut st_fresh = RefState::new(&cfg);
    let second_alone = forward_token(&cfg, &w, &mut st_fresh, 2).unwrap();
    assert!(second_with_history != second_alone);
    // Both remain finite and the QSA layer sees the right number of cells.
    assert!(second_with_history.iter().all(|v| v.is_finite()));
    assert_eq!(st_seq.qsa_cells[&3], 2);
    assert_eq!(st_fresh.qsa_cells[&3], 1);
}

#[test]
fn reference_ngram_rows_matches_the_documented_cut_and_prefix_rules() {
    use basalt_model_qwen4exp::ngram_rows;
    let consts = PleConsts {
        mult: [3, 5, 7],
        vocab: vec![100; 16],
        offsets: (0..16).map(|h| (h * 100) as u64).collect(),
        eos: 42,
    };
    // prev is oldest first: [2, 3] means newest = 3, older = 2.
    let rows = ngram_rows(1, [2, 3], &consts).unwrap();
    let bigram = (1u64 * 3) ^ (3u64 * 5); // 12
    let trigram = bigram ^ (2u64 * 7); // 2
    assert_eq!(rows[0], bigram as u32 % 100);
    assert_eq!(rows[1], bigram as u32 % 100 + 100);
    assert_eq!(rows[8], trigram as u32 % 100 + 800);

    // An EOS in the older predecessor cuts only the trigram context.
    let cut_old = ngram_rows(1, [42, 3], &consts).unwrap();
    assert_eq!(cut_old[0], bigram as u32 % 100);
    let trigram_old = bigram ^ (42u64 * 7);
    assert_eq!(cut_old[8], trigram_old as u32 % 100 + 800);

    // An EOS in the newest predecessor cuts both predecessor positions.
    let cut_new = ngram_rows(1, [3, 42], &consts).unwrap();
    let bigram_cut = (1u64 * 3) ^ (42u64 * 5);
    let trigram_cut = bigram_cut ^ (42u64 * 7);
    assert_eq!(cut_new[0], bigram_cut as u32 % 100);
    assert_eq!(cut_new[8], trigram_cut as u32 % 100 + 800);
}
