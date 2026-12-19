// src/prefill/moe_mxfp4.cu - see include/basalt/prefill/moe_mxfp4.hpp.
// Ampere (sm_86): BF16 activations and BF16 shared-memory tiles dequantized from the MXFP4 blocks, on BF16 tensor-core
// MMA (moe_mxfp4_ampere.inc).  Other architectures have no caller of this path (MXFP4 experts go through MMQ there).
#include "basalt/prefill/moe_mxfp4.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>

#include "basalt/log.hpp"

namespace basalt::prefill::mxfp4 {
#if BASALT_CUDA_CC >= 86 && BASALT_CUDA_CC < 89
#include "moe_mxfp4_ampere.inc"
#else
size_t act_bytes(int64_t rows, int64_t cols) { return (size_t) rows * (size_t) cols * sizeof(uint16_t); }
void plan_blocks(const int32_t*, int, int32_t*, void*) {
    basalt::log::error("basalt", "prefill mxfp4 (ampere path) requires sm_86");
    std::exit(1);
}
void quantize_tokens(const float*, int64_t, int64_t, int64_t, void*, void*) {
    basalt::log::error("basalt", "prefill mxfp4 (ampere path) requires sm_86");
    std::exit(1);
}
void quantize_f16(const uint16_t*, int64_t, int64_t, int64_t, void*, void*) {
    basalt::log::error("basalt", "prefill mxfp4 (ampere path) requires sm_86");
    std::exit(1);
}
void quantize_range(const float*, int64_t, int64_t, void*, int64_t, const int32_t*, const int32_t*, int64_t, void*) {
    basalt::log::error("basalt", "prefill mxfp4 (ampere path) requires sm_86");
    std::exit(1);
}
void write_table(const BlobTable&, unsigned long long*, void*) {
    basalt::log::error("basalt", "prefill mxfp4 (ampere path) requires sm_86");
    std::exit(1);
}
void run(const Product&, void*) {
    basalt::log::error("basalt", "prefill mxfp4 (ampere path) requires sm_86");
    std::exit(1);
}
#endif
}  // namespace basalt::prefill::mxfp4
