Step Opsi A lanjutan sudah dikerjakan, diuji, di-commit, dan di-push — tapi saya harus jujur: target 5x (500%) belum tercapai di step ini. Ini masih port struktural + batch awal, belum port kernel tensor-core C++.
Yang dikerjakan
- Port struktur chunked prefill dari src/models/gemma4/prompt.cpp ke Gemma 4 Rust:
- forward_chunk(tokens) memproses hingga 8 token per chunk melewati tiap layer bersama-sama.
- Kernel batched exact-order baru: g4_matvec_fp8_rows, g4_rms_bf16_rows, g4_rms_add_rows, g4_post_norm_sum_rows, g4_rms_add_scalar_rows.
- Rope/KV/attention GPU di-queue per baris; head dihitung untuk baris terakhir.
- Native CLI Gemma 4 sekarang memakai forward_chunk untuk prompt.
- Ditambahkan eksperimen env BASALT_RUST_FAST=1 (warp-per-row kernels) — default off, karena outputnya belum parity; tidak dipakai di default.
Hasil benchmarking
Pengujian	Hasil
Chunk vs token-by-token logits (16 token)	max diff 0, mean diff 0
Prefill 64 token (warm)	9.5 → 12.7 tok/s (+34%)
Prefill 15 token CLI (cold)	5.35 → 6.01 tok/s (+12%)
Decode 16 token Gemma 4	11.02 tok/s (output tetap identik)
C++ reference Gemma 4	~49.4 tok/s
Jadi kenaikan prefill baru puluhan persen, dan decode belum naik signifikan. Sesuai standar Anda, ini belum dianggap naik 5x.
Dokumentasi & push
- PLAN.MD: progress R9 update (chunked prefill, GPU attention, expert pool/RAM, angka benchmark, sisa pekerjaan).
- CHANGELOG.md: entry R9 ditambah detail chunked prefill dan hasil tes.
- cargo test --workspace: lulus.
- Commit: 2c0de6dcc — feat(rusting): R9 performance work-in-progress (expert profile preload, Gemma4 GPU attention, chunked prefill)
- Push ke origin/main: berhasil (4446c76c8..2c0de6dcc).
Kenapa belum 5x
Penyebab utamanya masih sama seperti yang saya jelaskan sebelumnya, dan step ini baru menyentuh struktur prefill:
- Dense matvec/expert masih memakai kernel exact-order sendiri, bukan window_gemm tensor-core C++.
- Expert masih dijalankan per token, belum grouped MoE tensor-core seperti moe_fp4/native_expert_grouped.
- Decode belum memakai CUDA graph + device router/topk + device expert table + off-card worker seperti session.cpp.
- Prefill chunk baru 8 token; C++ memakai chunk besar (ratusan token) + tensor cores.
Untuk mengejar 5x, langkah berikutnya harus port langsung kernel C++:
1. window_gemm F8 decode (BF16 activation + mma m16n8k16).
2. fp8_gemm/moe_fp4 SM86 untuk prefill chunk besar + grouped MoE.
3. native_expert_grouped NVFP4 + Q8 activation.
4. CUDA graph decode window (session.cpp) + expert table/off-card worker.
Tanpa 3–4 bagian itu, kenaikan hanya akan puluhan persen, bukan 5x.