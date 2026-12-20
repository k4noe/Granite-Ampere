// src/prefill/moe_mxfp8_ampere.inc - the Ampere (sm_86) path of prefill/moe_mxfp8.hpp.
//
// Ampere has no FP8 tensor cores (sm_89) and no block-scaled FP8 MMA (sm_100): the activations are plain BF16 rows
// (quantize_tokens / quantize_f16 / quantize_range write BF16, no E4M3 rounding), the MXFP8 weights are dequantized
// block by block into BF16 tiles in shared memory (E4M3 code * UE8M0 block scale, exact in BF16 for the model's range),
// and the products run on mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.  The tiling and the epilogue are the
// Blackwell kernel's: 128 token rows x 128 weight rows per CTA, K in blocks of 64, two cp.async stages.

namespace {

constexpr int kAmpBT = 128;          // token rows per CTA
constexpr int kAmpBR = 128;          // weight rows per CTA (64 gate + 64 up for SWIGLU)
constexpr int kAmpK = 64;            // K values per stage (two 32-value MXFP8 blocks)
constexpr int kAmpStages = 2;
constexpr int kAmpThreads = 256;
constexpr int kAmpRowB = kAmpK * 2;                 // 128 B per tile row (64 BF16)
constexpr int kAmpTileA = kAmpBT * kAmpRowB;        // 16384 B
constexpr int kAmpTileB = kAmpBR * kAmpRowB;        // 16384 B
constexpr int kAmpSmem = kAmpStages * (kAmpTileA + kAmpTileB);   // 65536 B
constexpr int kAmpBlockBytes = 132;  // block_mxfp8: 4 UE8M0 scales + 128 E4M3 codes

__device__ __forceinline__ unsigned amp_smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void amp_ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void amp_cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(amp_smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void amp_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void amp_cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// 128-byte tile rows, 16-byte chunks swizzled by the row's low three bits (the layout ldmatrix and the B loads read)
__device__ __forceinline__ int amp_swa(int row, int byte_col) { return row * kAmpRowB + (byte_col ^ ((row & 7) << 4)); }

__device__ __forceinline__ void amp_mma_bf16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// MXFP8's UE8M0 block scale (0xFF as 0, 0 as 2^-127)
__device__ __forceinline__ float amp_ue8m0(uint32_t u) {
    return u == 0xFFu ? 0.0f : u == 0u ? __uint_as_float(0x00400000u) : __uint_as_float(u << 23);
}

// one E4M3 code as exact BF16 bits.  Normal magnitudes are (a << 4) + 0x3C00; a < 8 is zero or subnormal.
__device__ __forceinline__ uint32_t amp_e4m3_bf16(uint32_t c) {
    const uint32_t s = (c & 0x80u) << 8;
    const uint32_t a = c & 0x7fu;
    uint32_t h = (a << 4) + 0x3C00u;
    if (a < 8u) {
        if (a == 0u) {
            h = 0u;
        } else {
            const uint32_t m = a;
            const uint32_t p = 31u - __clz(m);
            h = ((118u + p) << 7) | (((m << (3u - p)) & 7u) << 4);
        }
    } else if (a == 0x7fu) {
        h = 0x7fc0u;
    }
    return s | h;
}

__device__ __forceinline__ uint32_t amp_pack_bf16x2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// 8 E4M3 codes (two uint32 words) of one 32-value block times its UE8M0 scale, as 8 BF16 (16 bytes)
__device__ __forceinline__ uint4 amp_cvt8(uint32_t w0, uint32_t w1, float s) {
    auto f = [s](uint32_t code) { return __uint_as_float(amp_e4m3_bf16(code & 0xffu) << 16) * s; };
    uint4 r;
    r.x = amp_pack_bf16x2(f(w0), f(w0 >> 8));
    r.y = amp_pack_bf16x2(f(w0 >> 16), f(w0 >> 24));
    r.z = amp_pack_bf16x2(f(w1), f(w1 >> 8));
    r.w = amp_pack_bf16x2(f(w1 >> 16), f(w1 >> 24));
    return r;
}

template <bool SWIGLU>
__device__ __forceinline__ int amp_b_row(int rb, int sr, int half) {
    return SWIGLU ? (sr < 64 ? rb * 64 + sr : half + rb * 64 + (sr - 64)) : rb * kAmpBR + sr;
}
template <bool SWIGLU>
__device__ __forceinline__ int amp_b_tile_row(int warp_n, int r) {
    return SWIGLU ? (r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8) : warp_n * 32 + r * 8;
}

__device__ __forceinline__ float amp_fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float amp_fast_sigmoid(float x) {
    float t, e, d, r;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(x));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}
__device__ __forceinline__ float amp_gelu_tanh(float g) {
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

__global__ void amp_plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off) {
    __shared__ int32_t bs[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    bs[j] = (cnt + kAmpBT - 1) / kAmpBT;
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int32_t v = j >= o ? bs[j - o] : 0;
        __syncthreads();
        bs[j] += v;
        __syncthreads();
    }
    if (j < n) blk_off[j + 1] = bs[j];
    if (j == 0) blk_off[0] = 0;
}

// ---- activation rows: FP32 / FP16 -> BF16 row-major -------------------------------------------------------------

__global__ void amp_quant_f32_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                     uint16_t* __restrict__ out, const int32_t* __restrict__ first,
                                     const int32_t* __restrict__ end) {
    const int64_t r = (int64_t) blockIdx.x + (first ? (int64_t) *first : 0);
    if (r >= (end ? (int64_t) *end : rows)) return;
    const int64_t n4 = cols >> 2;
    const float4* src = reinterpret_cast<const float4*>(x + r * ld);
    uint2* dst = reinterpret_cast<uint2*>(out + r * cols);
    for (int64_t c4 = threadIdx.x; c4 < n4; c4 += blockDim.x) {
        const float4 v = src[c4];
        uint2 o;
        o.x = amp_pack_bf16x2(v.x, v.y);
        o.y = amp_pack_bf16x2(v.z, v.w);
        dst[c4] = o;
    }
}

__global__ void amp_quant_f16_kernel(const uint16_t* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                     uint16_t* __restrict__ out, const int32_t* __restrict__ first,
                                     const int32_t* __restrict__ end) {
    const int64_t r = (int64_t) blockIdx.x + (first ? (int64_t) *first : 0);
    if (r >= (end ? (int64_t) *end : rows)) return;
    const int64_t n4 = cols >> 2;
    const uint2* src = reinterpret_cast<const uint2*>(x + r * ld);
    uint2* dst = reinterpret_cast<uint2*>(out + r * cols);
    for (int64_t c4 = threadIdx.x; c4 < n4; c4 += blockDim.x) {
        const uint2 v = src[c4];
        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        uint2 o;
        o.x = amp_pack_bf16x2(lo.x, lo.y);
        o.y = amp_pack_bf16x2(hi.x, hi.y);
        dst[c4] = o;
    }
}

__global__ void amp_write_table_kernel(const BlobTable t, unsigned long long* __restrict__ dst) {
    if ((int) threadIdx.x < t.n) dst[threadIdx.x] = (unsigned long long) (uintptr_t) t.blob[threadIdx.x];
}

// ---- GEMM ---------------------------------------------------------------------------------------------------------

struct AmpGemmArgs {
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off;
    const uint16_t* a16;                 // BF16 activation rows [act_rows][w_cols], row-major
    const int32_t *bounds, *blk_off, *ids, *dst_ids;
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    int n, w_cols, half;
    float gate_softcap, up_softcap;
    bool gelu;
};

template <bool GATHER, bool SWIGLU>
__device__ __forceinline__ void amp_load_stage(int stage, int kt, uint8_t* smem, const int32_t* tok_s, int brow0,
                                               int cnt, int first, const AmpGemmArgs& a, const uint8_t* w_src,
                                               size_t row_bytes, int rb) {
    uint8_t* as = smem + stage * kAmpTileA;
    const uint16_t* a16 = a.a16;
    for (int i = threadIdx.x; i < kAmpBT * 8; i += kAmpThreads) {
        const int r = i >> 3, c = i & 7;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        amp_cp_async16(as + amp_swa(r, c * 16),
                       a16 + (size_t) src_row * (size_t) a.w_cols + (size_t) kt * kAmpK + (size_t) c * 8);
    }
    uint8_t* bs = smem + kAmpStages * kAmpTileA + stage * kAmpTileB;
    const int tid = threadIdx.x;
    const int chunk = tid & 7;                       // 16-byte BF16 chunk: 8 codes
    const int blk = kt >> 1, h = kt & 1;             // 128-value MXFP8 block, its first or second 64 codes
    const int sub = 2 * h + (chunk >> 2);            // the 32-value sub-block's scale byte
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int row = it * 32 + (tid >> 3);
        const int wr = amp_b_row<SWIGLU>(rb, row, a.half);
        const uint8_t* blkp = w_src + (size_t) wr * row_bytes + (size_t) blk * kAmpBlockBytes;
        const float s = amp_ue8m0(blkp[sub]);
        const uint32_t* codes = reinterpret_cast<const uint32_t*>(blkp + 4 + 64 * h);
        const uint32_t w0 = codes[chunk * 2], w1 = codes[chunk * 2 + 1];
        *reinterpret_cast<uint4*>(bs + amp_swa(row, chunk * 16)) = amp_cvt8(w0, w1, s);
    }
}

template <bool GATHER, bool SWIGLU>
__global__ __launch_bounds__(kAmpThreads, 1) void amp_gemm_kernel(const AmpGemmArgs a) {
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kAmpBT];

    const int y = blockIdx.y;
    if (y >= a.blk_off[a.n]) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int j = lo;
    const int tp = y - a.blk_off[lo];
    const int rb = blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kAmpBT;
    if (first >= cnt) return;
    const int nkt = a.w_cols / kAmpK;                 // w_cols is a multiple of 128
    const size_t row_bytes = (size_t) (a.w_cols / 128) * kAmpBlockBytes;
    const uint8_t* w_src = (a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride) + a.w_off;
    const int brow0 = a.bounds[j] + first;

    if constexpr (GATHER) {
        if ((int) threadIdx.x < kAmpBT)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // 2 token halves x 4 row quarters
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;

    float acc[4][4][4] = {};

    if (nkt > 0)
        amp_load_stage<GATHER, SWIGLU>(0, 0, smem, tok_s, brow0, cnt, first, a, w_src, row_bytes, rb);
    amp_cp_commit();

    for (int kt = 0; kt < nkt; ++kt) {
        if (kt + 1 < nkt)
            amp_load_stage<GATHER, SWIGLU>((kt + 1) & 1, kt + 1, smem, tok_s, brow0, cnt, first, a, w_src, row_bytes, rb);
        amp_cp_commit();
        amp_cp_wait<1>();
        __syncthreads();

        const int st = kt & 1;
        const uint8_t* as = smem + st * kAmpTileA;
        const uint8_t* bs = smem + kAmpStages * kAmpTileA + st * kAmpTileB;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            unsigned af[4][4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
                amp_ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                          amp_smem_addr(as + amp_swa(warp_m * 64 + mt * 16 + a_row, s * 32 + a_col)));
            unsigned b0[4], b1[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = amp_b_tile_row<SWIGLU>(warp_n, r) + group;
                b0[r] = *reinterpret_cast<const uint32_t*>(bs + amp_swa(sr, s * 32 + 4 * tig));
                b1[r] = *reinterpret_cast<const uint32_t*>(bs + amp_swa(sr, s * 32 + 16 + 4 * tig));
            }
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                for (int r = 0; r < 4; ++r) amp_mma_bf16(acc[mt][r], af[mt], b0[r], b1[r]);
        }
        __syncthreads();
    }
    amp_cp_wait<0>();

    const int base_m = warp_m * 64 + group;
    if constexpr (SWIGLU) {
        const bool scg = a.gate_softcap > 0.0f, scu = a.up_softcap > 0.0f;
        const float cg = a.gate_softcap, cu = a.up_softcap;
        const float inv_cg = scg ? 1.0f / cg : 0.0f, inv_cu = scu ? 1.0f / cu : 0.0f;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int col = rb * 64 + warp_n * 16 + r * 8 + 2 * tig;
                    const float g0 = acc[mt][r][2 * h], g1 = acc[mt][r][2 * h + 1];
                    const float u0 = acc[mt][r + 2][2 * h], u1 = acc[mt][r + 2][2 * h + 1];
                    float v0, v1;
                    if (a.gelu) {
                        v0 = __fmul_rn(amp_gelu_tanh(g0), u0);
                        v1 = __fmul_rn(amp_gelu_tanh(g1), u1);
                    } else {
                        const float gc0 = scg ? cg * amp_fast_tanh(g0 * inv_cg) : g0;
                        const float gc1 = scg ? cg * amp_fast_tanh(g1 * inv_cg) : g1;
                        const float uc0 = scu ? cu * amp_fast_tanh(u0 * inv_cu) : u0;
                        const float uc1 = scu ? cu * amp_fast_tanh(u1 * inv_cu) : u1;
                        v0 = __fmul_rn(__fmul_rn(gc0, amp_fast_sigmoid(g0)), uc0);
                        v1 = __fmul_rn(__fmul_rn(gc1, amp_fast_sigmoid(g1)), uc1);
                    }
                    if (a.dst_f16) {
                        const __half2 hv = __floats2half2_rn(v0, v1);
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = hv;
                    } else {
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kAmpBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = acc[mt][r][2 * h], v1 = acc[mt][r][2 * h + 1];
                    if (a.dst_f16) {
                        const __half2 hv = __floats2half2_rn(v0, v1);
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = hv;
                    } else {
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                    }
                }
            }
        }
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) { return (size_t) rows * (size_t) cols * sizeof(uint16_t); }

void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    if (n <= 0 || n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: plan_blocks n=%d", n);
        std::exit(1);
    }
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    amp_plan_blocks_kernel<<<1, p2, 0, (cudaStream_t) stream>>>(bounds, n, blk_off);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp8 (ampere): plan_blocks: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void quantize_tokens(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_tokens cols %lld", (long long) cols);
        std::exit(1);
    }
    amp_quant_f32_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, static_cast<uint16_t*>(act), nullptr, nullptr);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp8 (ampere): quantize_tokens: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void quantize_f16(const uint16_t* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_f16 cols %lld", (long long) cols);
        std::exit(1);
    }
    amp_quant_f16_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, static_cast<uint16_t*>(act), nullptr, nullptr);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp8 (ampere): quantize_f16: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void quantize_range(const float* x, int64_t cols, int64_t ld, void* act, int64_t act_rows, const int32_t* first,
                    const int32_t* end, int64_t max_rows, void* stream) {
    if (max_rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_range cols %lld", (long long) cols);
        std::exit(1);
    }
    amp_quant_f32_kernel<<<(unsigned) max_rows, 256, 0, (cudaStream_t) stream>>>(
        x, act_rows, cols, ld, static_cast<uint16_t*>(act), first, end);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp8 (ampere): quantize_range: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void write_table(const BlobTable& t, unsigned long long* dst, void* stream) {
    if (t.n <= 0) return;
    if (t.n > kTableMax) {
        basalt::log::error("basalt", "prefill mxfp8: write_table n=%d", t.n);
        std::exit(1);
    }
    amp_write_table_kernel<<<1, kTableMax, 0, (cudaStream_t) stream>>>(t, dst);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp8 (ampere): write_table: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void run(const Product& p, void* stream) {
    if (p.blocks <= 0 || p.n <= 0) return;
    if (p.w_rows % kAmpBR != 0 || p.w_cols % 128 != 0 || p.n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8 (ampere): bad shape [%lld x %lld] n=%d",
                           (long long) p.w_rows, (long long) p.w_cols, p.n);
        std::exit(1);
    }
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) dev = 0;
    if (!raised[dev].load(std::memory_order_acquire)) {
        auto opt = [](auto fn) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kAmpSmem) != cudaSuccess) {
                basalt::log::error("basalt", "prefill mxfp8 (ampere): shared-memory opt-in failed");
                std::exit(1);
            }
        };
        opt(amp_gemm_kernel<true, true>);
        opt(amp_gemm_kernel<false, true>);
        opt(amp_gemm_kernel<true, false>);
        opt(amp_gemm_kernel<false, false>);
        raised[dev].store(true, std::memory_order_release);
    }
    AmpGemmArgs a{};
    a.base = p.base;
    a.blobs = p.blobs;
    a.stride = p.stride;
    a.w_off = p.w_off;
    a.a16 = static_cast<const uint16_t*>(p.act);
    a.bounds = p.bounds;
    a.blk_off = p.blk_off;
    a.ids = p.ids;
    a.dst_ids = p.dst_ids;
    a.dst = p.dst;
    a.dst_f16 = p.dst_f16;
    a.ld_dst = p.ld_dst;
    a.n = p.n;
    a.w_cols = (int) p.w_cols;
    a.half = (int) (p.w_rows / 2);
    a.gate_softcap = p.gate_softcap;
    a.up_softcap = p.up_softcap;
    a.gelu = p.gelu;
    const dim3 grid((unsigned) (p.w_rows / kAmpBR), (unsigned) p.blocks);
    cudaStream_t s = (cudaStream_t) stream;
    if (p.ids && p.swiglu)       amp_gemm_kernel<true, true><<<grid, kAmpThreads, kAmpSmem, s>>>(a);
    else if (!p.ids && p.swiglu) amp_gemm_kernel<false, true><<<grid, kAmpThreads, kAmpSmem, s>>>(a);
    else if (p.ids && !p.swiglu) amp_gemm_kernel<true, false><<<grid, kAmpThreads, kAmpSmem, s>>>(a);
    else                         amp_gemm_kernel<false, false><<<grid, kAmpThreads, kAmpSmem, s>>>(a);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp8 (ampere): run: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}
