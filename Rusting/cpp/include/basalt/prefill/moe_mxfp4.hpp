// include/basalt/prefill/moe_mxfp4.hpp - the prompt path's native MXFP4 experts (GGML type 39: one E8M0 scale per
// 32 values, then 16 bytes of packed E2M1 nibbles = 17 bytes a block).
// On Ampere (sm_86) the activations are plain BF16 rows and the weights are dequantized to BF16 tiles in shared memory
// on mma.m16n8k16; the Ada/Blackwell builds keep using the engine's MMQ/int8 path for type 39.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::mxfp4 {

constexpr int kBlockTokens = 128;

/// Bytes of activation rows for `rows` rows of `cols` values (cols a multiple of 128): BF16 [rows][cols] on Ampere.
size_t act_bytes(int64_t rows, int64_t cols);

/// Plans 128-row GEMM blocks per expert into blk_off[0..n] (n <= 1024).
void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream);
inline int64_t max_blocks(int64_t rows, int n) { return (rows + kBlockTokens - 1) / kBlockTokens + n; }

/// Quantizes `rows` FP32 rows (`ld` floats apart) into BF16 activation rows.
void quantize_tokens(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream);
/// Quantizes `rows` FP16 rows (`ld` halfs apart) into BF16 activation rows.
void quantize_f16(const uint16_t* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream);
/// Quantizes FP32 rows [*first, *end) of x (`ld` floats apart; first and end on the device, end - first <= max_rows)
/// into the same rows of BF16 activation rows holding `act_rows` rows.
void quantize_range(const float* x, int64_t cols, int64_t ld, void* act, int64_t act_rows, const int32_t* first,
                    const int32_t* end, int64_t max_rows, void* stream);

/// Expert blob addresses a write_table launch carries in its arguments.
constexpr int kTableMax = 128;
struct BlobTable {
    int n = 0;
    const uint8_t* blob[kTableMax] = {};
};
void write_table(const BlobTable& t, unsigned long long* dst, void* stream);

struct Product {
    const uint8_t* base = nullptr;      ///< expert 0's blob; expert j is at base + j * stride
    size_t stride = 0;
    const unsigned long long* blobs = nullptr;   ///< in place of base + j * stride: expert j's blob at blobs[j] (device [n])
    size_t w_off = 0;
    int64_t w_rows = 0, w_cols = 0;     ///< w_rows a multiple of 128, w_cols a multiple of 128
    int n = 0;                          ///< number of experts (<= 1024)
    const void* act = nullptr;          ///< BF16 activation rows (act_bytes(act_rows, w_cols))
    int64_t act_rows = 0;               ///< rows in `act` (tokens for GATHER, pairs otherwise)
    const int32_t* bounds = nullptr;    ///< [n + 1] expert row bounds
    const int32_t* blk_off = nullptr;   ///< [n + 1] from plan_blocks (128-row GEMM blocks per expert)
    int64_t blocks = 0;                 ///< max GEMM blocks (max_blocks(pairs, n))
    const int32_t* ids = nullptr;       ///< GATHER: row i reads act row ids[i]; null: row i reads act row i
    const int32_t* dst_ids = nullptr;   ///< optional output scatter: row i writes dst[dst_ids[i] * ld_dst]
    float* dst = nullptr;               ///< FP32 output (when dst_f16 is null)
    uint16_t* dst_f16 = nullptr;        ///< optional FP16 output (replaces dst)
    int64_t ld_dst = 0;
    bool swiglu = false;                ///< fused gate/up + SwiGLU (w_rows = 2 * F, outputs F values per row)
    bool gelu = false;                  ///< with swiglu: the GELU (tanh form) gate, h = gelu(g) u (not with the softcaps)
    float gate_softcap = 0.0f;          ///< > 0: cg * tanh(g / cg) * sigmoid(g) * cu * tanh(u / cu)
    float up_softcap = 0.0f;
};

void run(const Product& p, void* stream);

}  // namespace basalt::prefill::mxfp4
