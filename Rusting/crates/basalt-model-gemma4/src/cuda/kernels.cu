// Gemma 4 SM86 CUDA kernels, compiled at run time through NVRTC.
// Straightforward per-row matvec kernels with FP32 accumulation; weights stay compressed.

__device__ __forceinline__ float bf16_as_f32(unsigned short h) {
    return __uint_as_float(((unsigned int) h) << 16);
}

__device__ __forceinline__ float e4m3_as_f32(unsigned char x) {
    unsigned int sign = ((unsigned int) x >> 7) & 1u;
    unsigned int exp = ((unsigned int) x >> 3) & 15u;
    unsigned int m = ((unsigned int) x) & 7u;
    if (exp == 15u && m == 7u) return 0.0f;
    float mag;
    if (exp == 0u) {
        mag = ((float) m) * (1.0f / 512.0f);
    } else {
        mag = (1.0f + ((float) m) * 0.125f) * __int_as_float((int) ((exp + 120u) << 23));
    }
    return sign ? -mag : mag;
}

__device__ __forceinline__ float ue4m3_half_as_f32(unsigned char b) {
    unsigned int x = ((unsigned int) b) & 0x7fu;
    if (x == 0u || x == 0x7fu) return 0.0f;
    unsigned int e = (x >> 3) & 15u;
    unsigned int m = x & 7u;
    if (e == 0u) return ((float) m) * (1.0f / 1024.0f);
    return (1.0f + ((float) m) * 0.125f) * __int_as_float((int) ((e + 119u) << 23));
}

__device__ __forceinline__ float kvalue_fp4(unsigned int code) {
    const float table[16] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
                             0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};
    return table[code & 15u];
}

__device__ __forceinline__ float block_sum(float v, float* sh) {
    int t = threadIdx.x;
    int n = blockDim.x;
    sh[t] = v;
    __syncthreads();
    for (int s = n >> 1; s > 0; s >>= 1) {
        if (t < s) sh[t] += sh[t + s];
        __syncthreads();
    }
    return sh[0];
}

__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

extern "C" __global__ void matvec_fp8_scalar(const unsigned char* __restrict__ codes,
                                             const float* __restrict__ x, float* __restrict__ y,
                                             int rows, int cols, float scale) {
    __shared__ float sh[256];
    int row = blockIdx.x;
    if (row >= rows) return;
    float acc = 0.0f;
    const unsigned char* cr = codes + (size_t) row * cols;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        acc += e4m3_as_f32(cr[i]) * x[i];
    }
    acc = block_sum(acc, sh);
    if (threadIdx.x == 0) y[row] = acc * scale;
}

extern "C" __global__ void matvec_fp8_rowscale(const unsigned char* __restrict__ codes,
                                               const float* __restrict__ row_scales,
                                               const float* __restrict__ x, float* __restrict__ y,
                                               int rows, int cols) {
    __shared__ float sh[256];
    int row = blockIdx.x;
    if (row >= rows) return;
    float acc = 0.0f;
    const unsigned char* cr = codes + (size_t) row * cols;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        acc += e4m3_as_f32(cr[i]) * x[i];
    }
    acc = block_sum(acc, sh);
    if (threadIdx.x == 0) y[row] = acc * row_scales[row];
}

// Gate and up NVFP4 projections in one pass, then the tanh-GELU gate into h.
extern "C" __global__ void matvec_nvfp4_gelu(const unsigned char* __restrict__ blob,
                                             const float* __restrict__ x, float* __restrict__ h,
                                             int rows, int cols, int blocks_per_row,
                                             int gate_off, int up_off,
                                             float s_gate, float s_up) {
    __shared__ float sh[256];
    int row = blockIdx.x;
    if (row >= rows) return;
    float g = 0.0f, u = 0.0f;
    const unsigned char* gr = blob + gate_off + (size_t) row * blocks_per_row * 36;
    const unsigned char* ur = blob + up_off + (size_t) row * blocks_per_row * 36;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        int b = i >> 6;
        int within = i & 63;
        int sub = within >> 4;
        int j = within & 15;
        int byte_off = 4 + sub * 8 + (j & 7);
        int code_shift = (j < 8) ? 0 : 4;
        unsigned char gb = gr[(size_t) b * 36 + byte_off];
        unsigned char ub = ur[(size_t) b * 36 + byte_off];
        float gsc = ue4m3_half_as_f32(gr[(size_t) b * 36 + sub]);
        float usc = ue4m3_half_as_f32(ur[(size_t) b * 36 + sub]);
        float xv = x[i];
        g += kvalue_fp4((gb >> code_shift) & 15u) * gsc * xv;
        u += kvalue_fp4((ub >> code_shift) & 15u) * usc * xv;
    }
    g = block_sum(g, sh);
    __syncthreads();
    u = block_sum(u, sh);
    if (threadIdx.x == 0) {
        float gv = g * s_gate;
        float uv = u * s_up;
        h[row] = gelu_tanh(gv) * uv;
    }
}

extern "C" __global__ void matvec_nvfp4_down_add(const unsigned char* __restrict__ blob,
                                                 const float* __restrict__ h,
                                                 float* __restrict__ out,
                                                 int rows, int cols, int blocks_per_row,
                                                 int down_off, float s_down, float weight) {
    __shared__ float sh[256];
    int row = blockIdx.x;
    if (row >= rows) return;
    float acc = 0.0f;
    const unsigned char* dr = blob + down_off + (size_t) row * blocks_per_row * 36;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        int b = i >> 6;
        int within = i & 63;
        int sub = within >> 4;
        int j = within & 15;
        int byte_off = 4 + sub * 8 + (j & 7);
        unsigned char db = dr[(size_t) b * 36 + byte_off];
        unsigned int code = (j < 8) ? (db & 15u) : (db >> 4);
        float sc = ue4m3_half_as_f32(dr[(size_t) b * 36 + sub]);
        acc += kvalue_fp4(code) * sc * h[i];
    }
    acc = block_sum(acc, sh);
    if (threadIdx.x == 0) out[row] += weight * acc * s_down;
}

// ============================ Resident-GPU decode kernels (Phase R9) ============================

__device__ __forceinline__ float bf16_round_dev(float v) {
    unsigned int bits = __float_as_uint(v);
    if (isnan(v)) {
        return __uint_as_float((((bits >> 16) | 0x40u) & 0xffffu) << 16);
    }
    unsigned int lsb = (bits >> 16) & 1u;
    unsigned int rounded = bits + 0x7fffu + lsb;
    return __uint_as_float((rounded >> 16) << 16);
}

__device__ __forceinline__ float f16_round_dev(float v) {
    unsigned int bits = __float_as_uint(v);
    unsigned int sign = (bits >> 16) & 0x8000u;
    int exp = (int)((bits >> 23) & 0xffu) - 127 + 15;
    unsigned int mant = bits & 0x7fffffu;
    unsigned int out;
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        out = sign | 0x7e00u;
    } else if (exp >= 31) {
        out = sign | 0x7c00u;
    } else if (exp <= 0) {
        if (exp < -10) {
            out = sign;
        } else {
            unsigned int m = mant | 0x800000u;
            int shift = 14 - exp;
            unsigned int half = m >> shift;
            unsigned int rem = m & ((1u << shift) - 1u);
            unsigned int halfway = 1u << (shift - 1);
            if (rem > halfway || (rem == halfway && (half & 1u) != 0u)) half += 1u;
            out = sign | half;
        }
    } else {
        unsigned int half = ((unsigned int)exp << 10) | (mant >> 13);
        unsigned int rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (half & 1u) != 0u)) half += 1u;
        out = sign | half;
    }
    unsigned int s = (out >> 15) & 1u;
    unsigned int e = (out >> 10) & 31u;
    unsigned int f = out & 1023u;
    unsigned int fbits;
    if (e == 0u) {
        if (f == 0u) fbits = s << 31;
        else {
            int sh = __clz((int)f) - 21;
            unsigned int ee = (unsigned int)(113 - sh);
            fbits = (s << 31) | (ee << 23) | (((f << sh) & 1023u) << 13);
        }
    } else if (e == 31u) {
        fbits = (s << 31) | 0x7f800000u | (f << 13);
    } else {
        fbits = (s << 31) | ((e + 112u) << 23) | (f << 13);
    }
    return __uint_as_float(fbits);
}

__device__ __forceinline__ float warp_sum_g4(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void fill_e4m3_lut(float* lut, int t, int n) {
    for (int i = t; i < 256; i += n) lut[i] = e4m3_as_f32((unsigned char)i);
    __syncthreads();
}

__device__ __forceinline__ void fill_ue4m3_lut(float* lut, int t, int n) {
    for (int i = t; i < 256; i += n) lut[i] = ue4m3_half_as_f32((unsigned char)i);
    __syncthreads();
}

__device__ __forceinline__ float e4m3_fast(unsigned char x) {
    unsigned int b = (unsigned int)x;
    unsigned int mag = b & 0x7fu;
    unsigned int e = mag >> 3;
    unsigned int m = mag & 7u;
    float v = (e == 0u) ? ((float)m * (1.0f / 512.0f))
                        : ((1.0f + (float)m * 0.125f) * __uint_as_float((e + 120u) << 23));
    v = (mag == 0x7fu) ? 0.0f : v;
    return (b & 0x80u) ? -v : v;
}

__device__ __forceinline__ float ue4m3_fast(unsigned char x) {
    unsigned int b = (unsigned int)x & 0x7fu;
    unsigned int e = b >> 3;
    unsigned int m = b & 7u;
    float v = (e == 0u) ? ((float)m * (1.0f / 1024.0f))
                        : ((1.0f + (float)m * 0.125f) * __uint_as_float((e + 119u) << 23));
    return (b == 0u || b == 0x7fu) ? 0.0f : v;
}

// out = bf16_round(x * inv_rms * w)
extern "C" __global__ void g4_rms_bf16(const float* __restrict__ x, const float* __restrict__ w,
                                       float* __restrict__ out, int n, float eps) {
    __shared__ float sh[1];
    int t = threadIdx.x;
    if (t == 0) {
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) { float v = x[i]; ss = __fadd_rn(ss, __fmul_rn(v, v)); }
        sh[0] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, (float)n), eps)));
    }
    __syncthreads();
    float inv = sh[0];
    for (int i = t; i < n; i += blockDim.x) out[i] = bf16_round_dev(x[i] * inv * w[i]);
}

// x += rms_weighted(src, w)
extern "C" __global__ void g4_rms_add(float* __restrict__ x, const float* __restrict__ src,
                                      const float* __restrict__ w, int n, float eps) {
    __shared__ float sh[1];
    int t = threadIdx.x;
    if (t == 0) {
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) { float v = src[i]; ss = __fadd_rn(ss, __fmul_rn(v, v)); }
        sh[0] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, (float)n), eps)));
    }
    __syncthreads();
    float inv = sh[0];
    for (int i = t; i < n; i += blockDim.x) {
        float add = __fmul_rn(__fmul_rn(src[i], inv), w[i]);
        x[i] = __fadd_rn(x[i], add);
    }
}

extern "C" __global__ void g4_rms_unweighted(const float* __restrict__ x, float* __restrict__ out,
                                             int n, float eps) {
    __shared__ float sh[1];
    int t = threadIdx.x;
    if (t == 0) {
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) { float v = x[i]; ss = __fadd_rn(ss, __fmul_rn(v, v)); }
        sh[0] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, (float)n), eps)));
    }
    __syncthreads();
    float inv = sh[0];
    for (int i = t; i < n; i += blockDim.x) out[i] = x[i] * inv;
}

// One block per row; shared E4M3 LUT; scalar scale.
extern "C" __global__ void g4_matvec_fp8(const unsigned char* __restrict__ w, const float* __restrict__ x,
                                         float* __restrict__ y, int rows, int cols, float scale) {
    __shared__ unsigned char srow[8192];
    __shared__ float sh[256];
    int t = threadIdx.x;
    int row = blockIdx.x;
    if (row >= rows) return;
    const unsigned char* wr = w + (size_t)row * cols;
    if (cols <= 8192 && (cols & 15) == 0) {
        int nvec = cols >> 4;
        for (int v = t; v < nvec; v += blockDim.x) ((uint4*)srow)[v] = ((const uint4*)wr)[v];
        __syncthreads();
        wr = srow;
    }
    float acc = 0.0f;
    int b = blockDim.x;
    int i = t;
    for (; i + 3 * b < cols; i += 4 * b) {
        unsigned char c0 = wr[i], c1 = wr[i + b], c2 = wr[i + 2 * b], c3 = wr[i + 3 * b];
        float x0 = x[i], x1 = x[i + b], x2 = x[i + 2 * b], x3 = x[i + 3 * b];
        acc += e4m3_fast(c0) * x0;
        acc += e4m3_fast(c1) * x1;
        acc += e4m3_fast(c2) * x2;
        acc += e4m3_fast(c3) * x3;
    }
    for (; i < cols; i += b) acc += e4m3_fast(wr[i]) * x[i];
    acc = block_sum(acc, sh);
    if (t == 0) y[row] = acc * scale;
}

extern "C" __global__ void g4_matvec_fp8_rowscale(const unsigned char* __restrict__ w,
                                                  const float* __restrict__ row_scales,
                                                  const float* __restrict__ x, float* __restrict__ y,
                                                  int rows, int cols) {
    __shared__ unsigned char srow[8192];
    __shared__ float sh[256];
    int t = threadIdx.x;
    int row = blockIdx.x;
    if (row >= rows) return;
    const unsigned char* wr = w + (size_t)row * cols;
    if (cols <= 8192 && (cols & 15) == 0) {
        int nvec = cols >> 4;
        for (int v = t; v < nvec; v += blockDim.x) ((uint4*)srow)[v] = ((const uint4*)wr)[v];
        __syncthreads();
        wr = srow;
    }
    float acc = 0.0f;
    int b = blockDim.x;
    int i = t;
    for (; i + 3 * b < cols; i += 4 * b) {
        unsigned char c0 = wr[i], c1 = wr[i + b], c2 = wr[i + 2 * b], c3 = wr[i + 3 * b];
        float x0 = x[i], x1 = x[i + b], x2 = x[i + 2 * b], x3 = x[i + 3 * b];
        acc += e4m3_fast(c0) * x0;
        acc += e4m3_fast(c1) * x1;
        acc += e4m3_fast(c2) * x2;
        acc += e4m3_fast(c3) * x3;
    }
    for (; i < cols; i += b) acc += e4m3_fast(wr[i]) * x[i];
    acc = block_sum(acc, sh);
    if (t == 0) y[row] = acc * row_scales[row];
}

// Gate + up FP8 projections, GELU(gate) * up, bf16 rounded; rows >= n_ff write zero.
extern "C" __global__ void g4_matvec_fp8_pair_gelu(const unsigned char* __restrict__ wg,
                                                   const unsigned char* __restrict__ wu,
                                                   const float* __restrict__ x, float* __restrict__ h,
                                                   int rows, int cols, float sg, float su, int n_ff) {
    __shared__ float lut[256];
    __shared__ float sh[256];
    int t = threadIdx.x;
    fill_e4m3_lut(lut, t, blockDim.x);
    int row = blockIdx.x;
    if (row >= rows) return;
    const unsigned char* gr = wg + (size_t)row * cols;
    const unsigned char* ur = wu + (size_t)row * cols;
    float g = 0.0f, u = 0.0f;
    for (int i = t; i < cols; i += blockDim.x) {
        float xv = x[i];
        g += lut[gr[i]] * xv;
        u += lut[ur[i]] * xv;
    }
    g = block_sum(g, sh);
    __syncthreads();
    u = block_sum(u, sh);
    if (t == 0) {
        if (row < n_ff) {
            float gv = g * sg;
            float uv = u * su;
            h[row] = bf16_round_dev(gelu_tanh(gv) * uv);
        } else {
            h[row] = 0.0f;
        }
    }
}

// Q: per-head weighted RMS norm + partial NEOX rope, in place.
extern "C" __global__ void g4_rope_q(float* __restrict__ q, const float* __restrict__ w,
                                     const float* __restrict__ sincos,
                                     int n_head, int hd, int rot, float eps) {
    __shared__ float sh[256];
    __shared__ float tmp[512];
    int h = blockIdx.x;
    if (h >= n_head) return;
    int t = threadIdx.x;
    float* row = q + (size_t)h * hd;
    if (t == 0) {
        float ss = 0.0f;
        for (int i = 0; i < hd; ++i) { float v = row[i]; ss = __fadd_rn(ss, __fmul_rn(v, v)); }
        sh[0] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, (float)hd), eps)));
    }
    __syncthreads();
    float inv = sh[0];
    for (int i = t; i < hd; i += blockDim.x) tmp[i] = row[i] * inv * w[i];
    __syncthreads();
    int half = hd / 2;
    int rr = rot < half ? rot : half;
    for (int i = t; i < half; i += blockDim.x) {
        if (i < rr) {
            float s = sincos[i];
            float c = sincos[rot + i];
            float a = tmp[i];
            float b = tmp[i + half];
            row[i] = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
            row[i + half] = __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c));
        } else {
            row[i] = tmp[i];
            row[i + half] = tmp[i + half];
        }
    }
}

// K/V: norm + rope for K, unweighted norm for V; store f16-rounded values into the KV cache.
extern "C" __global__ void g4_rope_store_kv(const float* __restrict__ kraw, const float* __restrict__ vraw,
                                            const float* __restrict__ knorm,
                                            float* __restrict__ kout, float* __restrict__ vout,
                                            const float* __restrict__ sincos,
                                            int n_kv, int hd, int rot, float eps,
                                            int one) {
    __shared__ float sh[256];
    __shared__ float tmpk[512];
    __shared__ float tmpv[512];
    int h = blockIdx.x;
    if (h >= n_kv) return;
    int t = threadIdx.x;
    const float* kr = kraw + (size_t)h * hd;
    const float* vr = vraw + (size_t)h * hd;
    if (t == 0) {
        float ssk = 0.0f, ssv = 0.0f;
        for (int i = 0; i < hd; ++i) {
            float kv = kr[i]; ssk = __fadd_rn(ssk, __fmul_rn(kv, kv));
            float vv = one ? kv : vr[i]; ssv = __fadd_rn(ssv, __fmul_rn(vv, vv));
        }
        sh[0] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ssk, (float)hd), eps)));
        sh[1] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ssv, (float)hd), eps)));
    }
    __syncthreads();
    float invk = sh[0];
    float invv = sh[1];
    for (int i = t; i < hd; i += blockDim.x) {
        tmpk[i] = kr[i] * invk * knorm[i];
        tmpv[i] = one ? (kr[i] * invk) : (vr[i] * invv);
    }
    __syncthreads();
    int half = hd / 2;
    int rr = rot < half ? rot : half;
    for (int i = t; i < half; i += blockDim.x) {
        if (i < rr) {
            float s = sincos[i];
            float c = sincos[rot + i];
            float a = tmpk[i];
            float b = tmpk[i + half];
            tmpk[i] = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
            tmpk[i + half] = __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c));
        }
    }
    __syncthreads();
    float* ko = kout + (size_t)h * hd;
    float* vo = vout + (size_t)h * hd;
    for (int i = t; i < hd; i += blockDim.x) {
        ko[i] = f16_round_dev(tmpk[i]);
        vo[i] = f16_round_dev(tmpv[i]);
    }
}

// Attention: one warp per query head, two-pass softmax, bf16-rounded output.
extern "C" __global__ void g4_attention(const float* __restrict__ q,
                                        const float* __restrict__ kv_k,
                                        const float* __restrict__ kv_v,
                                        float* __restrict__ out,
                                        int n_head, int n_kv, int hd, int kv_dim,
                                        int cap, int ring, int pos, int window) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * (blockDim.x >> 5) + warp;
    if (h >= n_head) return;
    int group = n_head / n_kv;
    int kvh = h / group;
    int lo = window > 0 ? (pos + 1 > window ? pos + 1 - window : 0) : 0;
    const float* qh = q + (size_t)h * hd;
    float acc[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) acc[k] = 0.0f;
    float mx = -3.402823466e+38f;
    for (int j = lo; j <= pos; ++j) {
        int cell = ring ? (j % cap) : j;
        const float* kr = kv_k + ((size_t)cell * kv_dim + (size_t)kvh * hd);
        float d = 0.0f;
        if (lane == 0) {
            for (int k = 0; k < hd; ++k) d = __fadd_rn(d, __fmul_rn(qh[k], kr[k]));
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        if (d > mx) mx = d;
    }
    float sum = 0.0f;
    for (int j = lo; j <= pos; ++j) {
        int cell = ring ? (j % cap) : j;
        const float* kr = kv_k + ((size_t)cell * kv_dim + (size_t)kvh * hd);
        float d = 0.0f;
        if (lane == 0) {
            for (int k = 0; k < hd; ++k) d = __fadd_rn(d, __fmul_rn(qh[k], kr[k]));
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        sum += (float)exp((double)(d - mx));
    }
    float inv = 1.0f / sum;
    for (int j = lo; j <= pos; ++j) {
        int cell = ring ? (j % cap) : j;
        const float* kr = kv_k + ((size_t)cell * kv_dim + (size_t)kvh * hd);
        float d = 0.0f;
        if (lane == 0) {
            for (int k = 0; k < hd; ++k) d = __fadd_rn(d, __fmul_rn(qh[k], kr[k]));
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        float w = (float)exp((double)(d - mx)) * inv;
        const float* vr = kv_v + ((size_t)cell * kv_dim + (size_t)kvh * hd);
        for (int k = 0; lane + 32 * k < hd; ++k) acc[k] = __fadd_rn(acc[k], __fmul_rn(w, vr[lane + 32 * k]));
    }
    float* oh = out + (size_t)h * hd;
    for (int k = 0; lane + 32 * k < hd; ++k) oh[lane + 32 * k] = bf16_round_dev(acc[k]);
}

// Q8_0-style dequant of xr * pre_ffw2 (per 32-value block), matching host q8_dequant_row.
extern "C" __global__ void g4_q8_mul(const float* __restrict__ xr, const float* __restrict__ pre,
                                     float* __restrict__ out, int n) {
    int blk = blockIdx.x;
    int base = blk * 32;
    if (base >= n) return;
    float y[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float v = xr[base + i] * pre[base + i];
        y[i] = v;
        float a = fabsf(v);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        for (int i = 0; i < 32; ++i) out[base + i] = 0.0f;
        return;
    }
    float d = __fdiv_rn(amax, 127.0f);
    if (d > 65504.0f) d = 65504.0f;
    float dh = f16_round_dev(d);
    for (int i = 0; i < 32; ++i) {
        float q = roundf(__fdiv_rn(y[i], d));
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        out[base + i] = __fmul_rn(q, dh);
    }
}

// Router dot products: one block per expert.
extern "C" __global__ void g4_router_logits(const float* __restrict__ router,
                                            const float* __restrict__ xr,
                                            float* __restrict__ logits,
                                            int n_expert, int n) {
    __shared__ float sh[256];
    int ex = blockIdx.x;
    if (ex >= n_expert) return;
    int t = threadIdx.x;
    if (t != 0) return;
    const float* r = router + (size_t)ex * n;
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) acc = __fadd_rn(acc, __fmul_rn(r[i], xr[i]));
    logits[ex] = acc;
}

// Top-k over router logits with deterministic tie-break (lower id first), softmax weights.
extern "C" __global__ void g4_router_topk(const float* __restrict__ logits,
                                          unsigned int* __restrict__ ids,
                                          float* __restrict__ weights,
                                          int n_expert, int n_used) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    unsigned char used[256];
    for (int i = 0; i < n_expert; ++i) used[i] = 0;
    int order[16];
    for (int k = 0; k < n_used; ++k) {
        int best = -1;
        float bv = -3.402823466e+38f;
        for (int e = 0; e < n_expert; ++e) {
            if (used[e]) continue;
            float v = logits[e];
            if (best < 0 || v > bv) { best = e; bv = v; }
        }
        used[best] = 1;
        order[k] = best;
    }
    float mx = logits[order[0]];
    float sum = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        float w = (float)exp((double)(logits[order[k]] - mx));
        weights[k] = w;
        sum += w;
    }
    for (int k = 0; k < n_used; ++k) {
        ids[k] = (unsigned int)order[k];
        weights[k] /= sum;
    }
}

// Post-FFN: a = rms_weighted(mlp, w1) + rms_weighted(expert, w2)
extern "C" __global__ void g4_post_norm_sum(const float* __restrict__ mlp, const float* __restrict__ w1,
                                            const float* __restrict__ ex, const float* __restrict__ w2,
                                            float* __restrict__ a, int n, float eps) {
    __shared__ float sh[2];
    int t = threadIdx.x;
    if (t == 0) {
        float s1 = 0.0f, s2 = 0.0f;
        for (int i = 0; i < n; ++i) {
            float v1 = mlp[i]; s1 = __fadd_rn(s1, __fmul_rn(v1, v1));
            float v2 = ex[i]; s2 = __fadd_rn(s2, __fmul_rn(v2, v2));
        }
        sh[0] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(s1, (float)n), eps)));
        sh[1] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(s2, (float)n), eps)));
    }
    __syncthreads();
    float i1 = sh[0];
    float i2 = sh[1];
    for (int i = t; i < n; i += blockDim.x) {
        float t1 = __fmul_rn(__fmul_rn(mlp[i], i1), w1[i]);
        float t2 = __fmul_rn(__fmul_rn(ex[i], i2), w2[i]);
        a[i] = __fadd_rn(t1, t2);
    }
}

// x = (x + rms_weighted(a, wpost)) * scalar
extern "C" __global__ void g4_rms_add_scalar(float* __restrict__ x, const float* __restrict__ a,
                                             const float* __restrict__ w, int n, float eps, float scalar) {
    __shared__ float sh[1];
    int t = threadIdx.x;
    if (t == 0) {
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) { float v = a[i]; ss = __fadd_rn(ss, __fmul_rn(v, v)); }
        sh[0] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, (float)n), eps)));
    }
    __syncthreads();
    float inv = sh[0];
    for (int i = t; i < n; i += blockDim.x) {
        float add = __fmul_rn(__fmul_rn(a[i], inv), w[i]);
        x[i] = __fmul_rn(__fadd_rn(x[i], add), scalar);
    }
}

extern "C" __global__ void g4_softcap(float* __restrict__ logits, int n, float cap) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float v = logits[i];
        logits[i] = cap * (float)tanh((double)(v / cap));
    }
}

// Fast NVFP4 expert gate/up + GELU; one block per row.
extern "C" __global__ void g4_expert_nvfp4_gelu(const unsigned char* __restrict__ blob,
                                                const float* __restrict__ x, float* __restrict__ h,
                                                int rows, int cols, int blocks_per_row,
                                                int gate_off, int up_off,
                                                float s_gate, float s_up) {
    __shared__ float sh[256];
    int t = threadIdx.x;
    int row = blockIdx.x;
    if (row >= rows) return;
    const unsigned char* gr = blob + gate_off + (size_t)row * blocks_per_row * 36;
    const unsigned char* ur = blob + up_off + (size_t)row * blocks_per_row * 36;
    float g = 0.0f, u = 0.0f;
    int bd = blockDim.x;
    int i = t;
    for (; i + 3 * bd < cols; i += 4 * bd) {
        int idx[4] = { i, i + bd, i + 2 * bd, i + 3 * bd };
        for (int r = 0; r < 4; ++r) {
            int ii = idx[r];
            int b = ii >> 6;
            int within = ii & 63;
            int sub = within >> 4;
            int j = within & 15;
            int byte_off = 4 + sub * 8 + (j & 7);
            int code_shift = (j < 8) ? 0 : 4;
            const unsigned char* gb = gr + (size_t)b * 36;
            const unsigned char* ub = ur + (size_t)b * 36;
            float gsc = ue4m3_fast(gb[sub]);
            float usc = ue4m3_fast(ub[sub]);
            float xv = x[ii];
            g += kvalue_fp4((gb[byte_off] >> code_shift) & 15u) * gsc * xv;
            u += kvalue_fp4((ub[byte_off] >> code_shift) & 15u) * usc * xv;
        }
    }
    for (; i < cols; i += bd) {
        int b = i >> 6;
        int within = i & 63;
        int sub = within >> 4;
        int j = within & 15;
        int byte_off = 4 + sub * 8 + (j & 7);
        int code_shift = (j < 8) ? 0 : 4;
        const unsigned char* gb = gr + (size_t)b * 36;
        const unsigned char* ub = ur + (size_t)b * 36;
        float gsc = ue4m3_fast(gb[sub]);
        float usc = ue4m3_fast(ub[sub]);
        float xv = x[i];
        g += kvalue_fp4((gb[byte_off] >> code_shift) & 15u) * gsc * xv;
        u += kvalue_fp4((ub[byte_off] >> code_shift) & 15u) * usc * xv;
    }
    g = block_sum(g, sh);
    __syncthreads();
    u = block_sum(u, sh);
    if (t == 0) h[row] = gelu_tanh(g * s_gate) * (u * s_up);
}

// Fast NVFP4 expert down + weighted add; one block per row.
extern "C" __global__ void g4_expert_nvfp4_down(const unsigned char* __restrict__ blob,
                                                const float* __restrict__ h, float* __restrict__ out,
                                                int rows, int cols, int blocks_per_row,
                                                int down_off, float s_down, float weight) {
    __shared__ float sh[256];
    int t = threadIdx.x;
    int row = blockIdx.x;
    if (row >= rows) return;
    const unsigned char* dr = blob + down_off + (size_t)row * blocks_per_row * 36;
    float acc = 0.0f;
    int bd = blockDim.x;
    int i = t;
    for (; i + 3 * bd < cols; i += 4 * bd) {
        int idx[4] = { i, i + bd, i + 2 * bd, i + 3 * bd };
        for (int r = 0; r < 4; ++r) {
            int ii = idx[r];
            int b = ii >> 6;
            int within = ii & 63;
            int sub = within >> 4;
            int j = within & 15;
            int byte_off = 4 + sub * 8 + (j & 7);
            int code_shift = (j < 8) ? 0 : 4;
            const unsigned char* db = dr + (size_t)b * 36;
            float sc = ue4m3_fast(db[sub]);
            unsigned char byte = db[byte_off];
            acc += kvalue_fp4((byte >> code_shift) & 15u) * sc * h[ii];
        }
    }
    for (; i < cols; i += bd) {
        int b = i >> 6;
        int within = i & 63;
        int sub = within >> 4;
        int j = within & 15;
        int byte_off = 4 + sub * 8 + (j & 7);
        int code_shift = (j < 8) ? 0 : 4;
        const unsigned char* db = dr + (size_t)b * 36;
        float sc = ue4m3_fast(db[sub]);
        unsigned char byte = db[byte_off];
        acc += kvalue_fp4((byte >> code_shift) & 15u) * sc * h[i];
    }
    acc = block_sum(acc, sh);
    if (t == 0) out[row] += weight * acc * s_down;
}


extern "C" __global__ void g4_add_inplace(float* __restrict__ out, const float* __restrict__ add, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = __fadd_rn(out[i], add[i]);
    }
}

// ============================ Chunked prefill row kernels (C++ prompt-path structure, exact per-row order) ============================

extern "C" __global__ void g4_rms_bf16_rows(const float* __restrict__ x, const float* __restrict__ w,
                                            float* __restrict__ out, int T, int n, float eps) {
    int r = blockIdx.x;
    if (r >= T) return;
    __shared__ float sh[1];
    int t = threadIdx.x;
    const float* xr = x + (size_t)r * n;
    float* orow = out + (size_t)r * n;
    if (t == 0) {
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) { float v = xr[i]; ss = __fadd_rn(ss, __fmul_rn(v, v)); }
        sh[0] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, (float)n), eps)));
    }
    __syncthreads();
    float inv = sh[0];
    for (int i = t; i < n; i += blockDim.x) orow[i] = bf16_round_dev(xr[i] * inv * w[i]);
}

extern "C" __global__ void g4_rms_add_rows(float* __restrict__ x, const float* __restrict__ src,
                                           const float* __restrict__ w, int T, int n, float eps) {
    int r = blockIdx.x;
    if (r >= T) return;
    __shared__ float sh[1];
    int t = threadIdx.x;
    float* xr = x + (size_t)r * n;
    const float* sr = src + (size_t)r * n;
    if (t == 0) {
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) { float v = sr[i]; ss = __fadd_rn(ss, __fmul_rn(v, v)); }
        sh[0] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, (float)n), eps)));
    }
    __syncthreads();
    float inv = sh[0];
    for (int i = t; i < n; i += blockDim.x) {
        float add = __fmul_rn(__fmul_rn(sr[i], inv), w[i]);
        xr[i] = __fadd_rn(xr[i], add);
    }
}

extern "C" __global__ void g4_post_norm_sum_rows(const float* __restrict__ mlp, const float* __restrict__ w1,
                                                 const float* __restrict__ ex, const float* __restrict__ w2,
                                                 float* __restrict__ a, int T, int n, float eps) {
    int r = blockIdx.x;
    if (r >= T) return;
    __shared__ float sh[2];
    int t = threadIdx.x;
    const float* mr = mlp + (size_t)r * n;
    const float* er = ex + (size_t)r * n;
    float* ar = a + (size_t)r * n;
    if (t == 0) {
        float s1 = 0.0f, s2 = 0.0f;
        for (int i = 0; i < n; ++i) {
            float v1 = mr[i]; s1 = __fadd_rn(s1, __fmul_rn(v1, v1));
            float v2 = er[i]; s2 = __fadd_rn(s2, __fmul_rn(v2, v2));
        }
        sh[0] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(s1, (float)n), eps)));
        sh[1] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(s2, (float)n), eps)));
    }
    __syncthreads();
    float i1 = sh[0], i2 = sh[1];
    for (int i = t; i < n; i += blockDim.x) {
        float t1 = __fmul_rn(__fmul_rn(mr[i], i1), w1[i]);
        float t2 = __fmul_rn(__fmul_rn(er[i], i2), w2[i]);
        ar[i] = __fadd_rn(t1, t2);
    }
}

extern "C" __global__ void g4_rms_add_scalar_rows(float* __restrict__ x, const float* __restrict__ a,
                                                  const float* __restrict__ w, int T, int n, float eps, float scalar) {
    int r = blockIdx.x;
    if (r >= T) return;
    __shared__ float sh[1];
    int t = threadIdx.x;
    float* xr = x + (size_t)r * n;
    const float* ar = a + (size_t)r * n;
    if (t == 0) {
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) { float v = ar[i]; ss = __fadd_rn(ss, __fmul_rn(v, v)); }
        sh[0] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, (float)n), eps)));
    }
    __syncthreads();
    float inv = sh[0];
    for (int i = t; i < n; i += blockDim.x) {
        float add = __fmul_rn(__fmul_rn(ar[i], inv), w[i]);
        xr[i] = __fmul_rn(__fadd_rn(xr[i], add), scalar);
    }
}

// T <= 8 rows share one weight read; each row keeps the single-row accumulation and block_sum tree order.
extern "C" __global__ void g4_matvec_fp8_rows(const unsigned char* __restrict__ w,
                                              const float* __restrict__ x,
                                              float* __restrict__ y,
                                              int rows, int cols, int T, float scale) {
    __shared__ unsigned char srow[8192];
    __shared__ float sh[8 * 256];
    int t = threadIdx.x;
    int row = blockIdx.x;
    if (row >= rows) return;
    const unsigned char* wr = w + (size_t)row * cols;
    if (cols <= 8192 && (cols & 15) == 0) {
        int nvec = cols >> 4;
        for (int v = t; v < nvec; v += blockDim.x) ((uint4*)srow)[v] = ((const uint4*)wr)[v];
        __syncthreads();
        wr = srow;
    }
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
    int b = blockDim.x;
    int i = t;
    for (; i + 3 * b < cols; i += 4 * b) {
        unsigned char c0 = wr[i], c1 = wr[i + b], c2 = wr[i + 2 * b], c3 = wr[i + 3 * b];
        float f0 = e4m3_fast(c0), f1 = e4m3_fast(c1), f2 = e4m3_fast(c2), f3 = e4m3_fast(c3);
        for (int k = 0; k < T; ++k) {
            const float* xk = x + (size_t)k * cols;
            acc[k] += f0 * xk[i];
            acc[k] += f1 * xk[i + b];
            acc[k] += f2 * xk[i + 2 * b];
            acc[k] += f3 * xk[i + 3 * b];
        }
    }
    for (; i < cols; i += b) {
        float f = e4m3_fast(wr[i]);
        for (int k = 0; k < T; ++k) acc[k] += f * x[(size_t)k * cols + i];
    }
    for (int k = 0; k < T; ++k) sh[k * 256 + t] = acc[k];
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        for (int k = 0; k < T; ++k) if (t < s) sh[k * 256 + t] += sh[k * 256 + t + s];
        __syncthreads();
    }
    if (t == 0) {
        for (int k = 0; k < T; ++k) y[(size_t)k * rows + row] = sh[k * 256] * scale;
    }
}

// ============================ Warp-per-row fast paths (C++ window-style coalesced reads) ============================

__device__ __forceinline__ float warp_sum_fast(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

extern "C" __global__ void g4_matvec_fp8_warp(const unsigned char* __restrict__ w,
                                              const float* __restrict__ x, float* __restrict__ y,
                                              int rows, int cols, float scale) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const unsigned char* wr = w + (size_t)row * cols;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int i = lane * 4;
    for (; i + 3 < cols; i += 128) {
        uchar4 c = *(const uchar4*)(wr + i);
        float4 xv = *(const float4*)(x + i);
        a0 += e4m3_fast(c.x) * xv.x;
        a1 += e4m3_fast(c.y) * xv.y;
        a2 += e4m3_fast(c.z) * xv.z;
        a3 += e4m3_fast(c.w) * xv.w;
    }
    for (; i < cols; ++i) a0 += e4m3_fast(wr[i]) * x[i];
    float acc = (a0 + a1) + (a2 + a3);
    acc = warp_sum_fast(acc);
    if (lane == 0) y[row] = acc * scale;
}

extern "C" __global__ void g4_matvec_fp8_rowscale_warp(const unsigned char* __restrict__ w,
                                                       const float* __restrict__ row_scales,
                                                       const float* __restrict__ x, float* __restrict__ y,
                                                       int rows, int cols) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const unsigned char* wr = w + (size_t)row * cols;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int i = lane * 4;
    for (; i + 3 < cols; i += 128) {
        uchar4 c = *(const uchar4*)(wr + i);
        float4 xv = *(const float4*)(x + i);
        a0 += e4m3_fast(c.x) * xv.x;
        a1 += e4m3_fast(c.y) * xv.y;
        a2 += e4m3_fast(c.z) * xv.z;
        a3 += e4m3_fast(c.w) * xv.w;
    }
    for (; i < cols; ++i) a0 += e4m3_fast(wr[i]) * x[i];
    float acc = (a0 + a1) + (a2 + a3);
    acc = warp_sum_fast(acc);
    if (lane == 0) y[row] = acc * row_scales[row];
}

extern "C" __global__ void g4_expert_nvfp4_gelu_warp(const unsigned char* __restrict__ blob,
                                                     const float* __restrict__ x, float* __restrict__ h,
                                                     int rows, int cols, int blocks_per_row,
                                                     int gate_off, int up_off,
                                                     float s_gate, float s_up) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const unsigned char* gr = blob + gate_off + (size_t)row * blocks_per_row * 36;
    const unsigned char* ur = blob + up_off + (size_t)row * blocks_per_row * 36;
    int sub = lane >> 3, j = lane & 7;
    float g = 0.0f, u = 0.0f;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* gb = gr + (size_t)b * 36;
        const unsigned char* ub = ur + (size_t)b * 36;
        float gs = ue4m3_fast(gb[sub]);
        float us = ue4m3_fast(ub[sub]);
        int i0 = b * 64 + sub * 16 + j;
        unsigned char gbyte = gb[4 + sub * 8 + j];
        unsigned char ubyte = ub[4 + sub * 8 + j];
        float x0 = x[i0], x1 = x[i0 + 8];
        g += (kvalue_fp4(gbyte & 15u) * gs) * x0 + (kvalue_fp4(gbyte >> 4) * gs) * x1;
        u += (kvalue_fp4(ubyte & 15u) * us) * x0 + (kvalue_fp4(ubyte >> 4) * us) * x1;
    }
    g = warp_sum_fast(g);
    u = warp_sum_fast(u);
    if (lane == 0) h[row] = gelu_tanh(g * s_gate) * (u * s_up);
}

extern "C" __global__ void g4_expert_nvfp4_down_warp(const unsigned char* __restrict__ blob,
                                                     const float* __restrict__ h, float* __restrict__ out,
                                                     int rows, int cols, int blocks_per_row,
                                                     int down_off, float s_down, float weight) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const unsigned char* dr = blob + down_off + (size_t)row * blocks_per_row * 36;
    int sub = lane >> 3, j = lane & 7;
    float acc = 0.0f;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* db = dr + (size_t)b * 36;
        float sc = ue4m3_fast(db[sub]);
        int i0 = b * 64 + sub * 16 + j;
        unsigned char byte = db[4 + sub * 8 + j];
        acc += (kvalue_fp4(byte & 15u) * sc) * h[i0] + (kvalue_fp4(byte >> 4) * sc) * h[i0 + 8];
    }
    acc = warp_sum_fast(acc);
    if (lane == 0) out[row] += weight * acc * s_down;
}
