// Qwen4-Exp SM86 CUDA reference kernels, compiled at run time through NVRTC.
// Straightforward per-row / per-head kernels: correctness first, with the same arithmetic
// contracts as the C++ SM86 paths (FP32 activations, raw compressed weights).

#define QSA_MAX_SEL 2052

__device__ __forceinline__ float bf16_as_f32(unsigned short h) {
    return __uint_as_float(((unsigned int) h) << 16);
}

__device__ __forceinline__ float f16_as_f32(unsigned short h) {
    unsigned int sign = ((unsigned int) h >> 15) & 1u;
    unsigned int exp = ((unsigned int) h >> 10) & 31u;
    unsigned int frac = ((unsigned int) h) & 1023u;
    unsigned int out;
    if (exp == 0u) {
        if (frac == 0u) {
            out = sign << 31;
        } else {
            int sh = __clz((int) frac) - 21;
            unsigned int e = (unsigned int) (113 - sh);
            out = (sign << 31) | (e << 23) | (((frac << sh) & 1023u) << 13);
        }
    } else if (exp == 31u) {
        out = (sign << 31) | 0x7f800000u | (frac << 13);
    } else {
        out = (sign << 31) | ((exp + 112u) << 23) | (frac << 13);
    }
    return __uint_as_float(out);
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

__device__ __forceinline__ float my_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float my_silu(float x) {
    return x * my_sigmoid(x);
}

// ---------------------------------------------------------------- matvec kernels

extern "C" __global__ void matvec_i8(const signed char* __restrict__ w, const float* __restrict__ scales,
                                     const float* __restrict__ x, float* __restrict__ y,
                                     int rows, int cols) {
    __shared__ float sh[256];
    int row = blockIdx.x;
    if (row >= rows) return;
    float acc = 0.0f;
    const signed char* wr = w + (size_t) row * cols;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        acc += ((float) wr[i]) * x[i];
    }
    acc = block_sum(acc, sh);
    if (threadIdx.x == 0) y[row] = acc * scales[row];
}

extern "C" __global__ void matvec_fp8(const unsigned char* __restrict__ codes,
                                      const unsigned short* __restrict__ scales,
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
    if (threadIdx.x == 0) y[row] = acc * bf16_as_f32(scales[row]);
}

extern "C" __global__ void matvec_bf16(const unsigned short* __restrict__ w,
                                       const float* __restrict__ x, float* __restrict__ y,
                                       int rows, int cols) {
    __shared__ float sh[256];
    int row = blockIdx.x;
    if (row >= rows) return;
    float acc = 0.0f;
    const unsigned short* wr = w + (size_t) row * cols;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        acc += bf16_as_f32(wr[i]) * x[i];
    }
    acc = block_sum(acc, sh);
    if (threadIdx.x == 0) y[row] = acc;
}

extern "C" __global__ void matvec_f32(const float* __restrict__ w,
                                      const float* __restrict__ x, float* __restrict__ y,
                                      int rows, int cols) {
    __shared__ float sh[256];
    int row = blockIdx.x;
    if (row >= rows) return;
    float acc = 0.0f;
    const float* wr = w + (size_t) row * cols;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        acc += wr[i] * x[i];
    }
    acc = block_sum(acc, sh);
    if (threadIdx.x == 0) y[row] = acc;
}

// One NVFP4 expert matrix (gate, up or down) from a blob. `block_offset` is the matrix's first
// 36-byte block within the blob; `tail_scale` is the matrix's FP32 scale from the blob tail.
extern "C" __global__ void matvec_nvfp4(const unsigned char* __restrict__ blob,
                                        const float* __restrict__ x, float* __restrict__ y,
                                        int rows, int cols, int blocks_per_row,
                                        int block_offset, float tail_scale) {
    __shared__ float sh[256];
    int row = blockIdx.x;
    if (row >= rows) return;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        int b = i >> 6;
        int within = i & 63;
        int sub = within >> 4;
        int j = within & 15;
        const unsigned char* blk = blob + block_offset + ((size_t) row * blocks_per_row + b) * 36;
        unsigned char byte = blk[4 + sub * 8 + (j & 7)];
        unsigned int code = (j < 8) ? (byte & 15u) : (byte >> 4);
        float sc = ue4m3_half_as_f32(blk[sub]);
        acc += kvalue_fp4(code) * sc * x[i];
    }
    acc = block_sum(acc, sh);
    if (threadIdx.x == 0) y[row] = acc * tail_scale;
}

// ---------------------------------------------------------------- normalisation / elementwise

extern "C" __global__ void rms_norm_weighted(const float* __restrict__ x,
                                             const float* __restrict__ gamma,
                                             float* __restrict__ y,
                                             int rows, int cols, int gamma_per_row, float eps) {
    __shared__ float sh[256];
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t) row * cols;
    float* yr = y + (size_t) row * cols;
    const float* g = gamma + (gamma_per_row ? (size_t) row * cols : 0);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    ss = block_sum(ss, sh);
    float scale = rsqrtf(ss / (float) cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        yr[i] = xr[i] * scale * g[i];
    }
}

extern "C" __global__ void l2_norm_rows(float* __restrict__ x, int rows, int cols, float eps) {
    __shared__ float sh[256];
    int row = blockIdx.x;
    if (row >= rows) return;
    float* xr = x + (size_t) row * cols;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    ss = block_sum(ss, sh);
    float scale = rsqrtf(ss + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        xr[i] *= scale;
    }
}

// ---------------------------------------------------------------- hyper-connections

extern "C" __global__ void hc_mix(const float* __restrict__ xn, const float* __restrict__ up,
                                  float* __restrict__ mixed, int n_embd, int hc) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        acc += xn[(size_t) c * n_embd + d] * my_sigmoid(up[(size_t) c * n_embd + d]);
    }
    mixed[d] = acc / (float) hc;
}

extern "C" __global__ void hc_write(float* __restrict__ r, const float* __restrict__ bo,
                                    const float* __restrict__ inject, int hc, int n_embd) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    for (int c = 0; c < hc; ++c) {
        float w = 2.0f * my_sigmoid(inject[c] / (float) hc);
        r[(size_t) c * n_embd + d] += bo[d] * w;
    }
}

// ---------------------------------------------------------------- GDN

extern "C" __global__ void gdn_conv(const float* __restrict__ qkv,
                                    const float* __restrict__ conv_w,
                                    float* __restrict__ conv_state,
                                    float* __restrict__ h,
                                    int channels, int d_conv) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    int hist = d_conv - 1;
    float* hs = conv_state + (size_t) c * hist;
    float sum = 0.0f;
    for (int j = 0; j < hist; ++j) sum += hs[j] * conv_w[(size_t) c * d_conv + j];
    float x = qkv[c];
    sum += x * conv_w[(size_t) c * d_conv + d_conv - 1];
    for (int j = 0; j < hist - 1; ++j) hs[j] = hs[j + 1];
    hs[hist - 1] = x;
    h[c] = my_silu(sum);
}

// One token of the delta-rule recurrence plus the gated RMSNorm output.
// state is [S][h_v][S] (i slowest, j fastest; thread j owns column j of head h).
extern "C" __global__ void gdn_step(float* __restrict__ state,
                                    const float* __restrict__ q,
                                    const float* __restrict__ k,
                                    const float* __restrict__ v,
                                    const float* __restrict__ gate,
                                    const float* __restrict__ beta,
                                    const float* __restrict__ z,
                                    const float* __restrict__ gamma,
                                    float* __restrict__ y,
                                    int s, int h_k, int h_v, float eps) {
    __shared__ float sh[256];
    int h = blockIdx.x;
    int j = threadIdx.x;
    if (j >= s) return;
    int qh = h % h_k;
    float decay = __expf(gate[h]);
    const float* qr = q + (size_t) qh * s;
    const float* kr = k + (size_t) qh * s;
    float sk = 0.0f;
    for (int i = 0; i < s; ++i) {
        float st = state[((size_t) i * h_v + h) * s + j] * decay;
        sk += st * kr[i];
    }
    float delta = (v[(size_t) h * s + j] - sk) * beta[h];
    float o = 0.0f;
    for (int i = 0; i < s; ++i) {
        size_t idx = ((size_t) i * h_v + h) * s + j;
        float st = state[idx] * decay + kr[i] * delta;
        state[idx] = st;
        o += st * qr[i];
    }
    float oc = o * rsqrtf((float) s);
    float ss = block_sum(oc * oc, sh);
    float scale = rsqrtf(ss / (float) s + eps);
    float zz = z[(size_t) h * s + j];
    y[(size_t) h * s + j] = oc * scale * gamma[j] * my_sigmoid(zz);
}

// ---------------------------------------------------------------- RoPE (NEOX partial, text M-RoPE)

extern "C" __global__ void rope_neox_rows(float* __restrict__ x, const int* __restrict__ positions,
                                          const int* __restrict__ mrope, int rows, int head_dim,
                                          int n_rot, float theta) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int pair = threadIdx.x;
    int half = n_rot >> 1;
    if (pair >= half) return;
    int pos = positions ? positions[row] : 0;
    // M-RoPE: positions[row] is a cell index into the [cells][3] (t,h,w) table; pair % 3 picks the stream.
    int rpos = mrope ? mrope[(size_t) pos * 3 + (pair % 3)] : pos;
    float inv = powf(theta, -2.0f * (float) pair / (float) n_rot);
    float angle = (float) rpos * inv;
    float s = sinf(angle);
    float c = cosf(angle);
    float* r = x + (size_t) row * head_dim;
    float a = r[pair];
    float b = r[pair + half];
    r[pair] = a * c - b * s;
    r[pair + half] = a * s + b * c;
}

// ---------------------------------------------------------------- QSA

extern "C" __global__ void kv_append(const float* __restrict__ kcur, const float* __restrict__ vcur,
                                     float* __restrict__ kcache, float* __restrict__ vcache,
                                     int offset, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        kcache[offset + i] = kcur[i];
        vcache[offset + i] = vcur[i];
    }
}

// GQA attention over `n_ids` selected cells (ids == NULL selects cells 0..n_ids-1). One block per
// query head; scores are softmaxed in shared memory and the output is multiplied by sigmoid(gate).
extern "C" __global__ void qsa_attention(const float* __restrict__ q,
                                         const float* __restrict__ kcache,
                                         const float* __restrict__ vcache,
                                         const float* __restrict__ gate,
                                         const int* __restrict__ ids,
                                         int n_cells, int n_ids,
                                         float* __restrict__ attn,
                                         int n_head, int n_head_kv, int head_dim, float scale) {
    __shared__ float sc[QSA_MAX_SEL];
    __shared__ float sh[128];
    int head = blockIdx.x;
    if (head >= n_head) return;
    int kvh = head / (n_head / n_head_kv);
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    const float* qr = q + (size_t) head * head_dim;
    int kv_dim = n_head_kv * head_dim;
    float local_max = -1e30f;
    for (int t = tid; t < n_ids; t += nthreads) {
        int cell = ids ? ids[t] : t;
        const float* kr = kcache + (size_t) cell * kv_dim + (size_t) kvh * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += qr[d] * kr[d];
        float s = dot * scale;
        sc[t] = s;
        if (s > local_max) local_max = s;
    }
    // Reduce max in shared `sh` (blockDim <= 128).
    sh[tid] = local_max;
    __syncthreads();
    for (int s = nthreads >> 1; s > 0; s >>= 1) {
        if (tid < s && sh[tid + s] > sh[tid]) sh[tid] = sh[tid + s];
        __syncthreads();
    }
    float max_score = sh[0];
    float local_sum = 0.0f;
    for (int t = tid; t < n_ids; t += nthreads) {
        float e = __expf(sc[t] - max_score);
        sc[t] = e;
        local_sum += e;
    }
    sh[tid] = local_sum;
    __syncthreads();
    for (int s = nthreads >> 1; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    float inv_sum = (sh[0] > 0.0f) ? (1.0f / sh[0]) : 0.0f;
    float* out = attn + (size_t) head * head_dim;
    for (int d = 0; d < head_dim; ++d) {
        float acc = 0.0f;
        for (int t = tid; t < n_ids; t += nthreads) {
            int cell = ids ? ids[t] : t;
            const float* vr = vcache + (size_t) cell * kv_dim + (size_t) kvh * head_dim;
            acc += sc[t] * inv_sum * vr[d];
        }
        acc = block_sum(acc, sh);
        if (tid == 0) out[d] = acc * my_sigmoid(gate[(size_t) head * head_dim + d]);
    }
}

// Per-cell indexer scores: sum_h ReLU(dot(pooled[cb], q_idx[h])) plus the incomplete-tail bias.
extern "C" __global__ void qsa_index_scores(const float* __restrict__ pooled,
                                            const float* __restrict__ q_idx,
                                            float* __restrict__ scores,
                                            int n_cells, int n_bid, int idx_dim,
                                            int idx_block, int idx_q_heads) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_cells) return;
    int cb = j / idx_block;
    if (cb > n_bid) cb = n_bid;
    const float* row = pooled + (size_t) cb * idx_dim;
    float score = 0.0f;
    for (int h = 0; h < idx_q_heads; ++h) {
        const float* qr = q_idx + (size_t) h * idx_dim;
        float dot = 0.0f;
        for (int d = 0; d < idx_dim; ++d) dot += row[d] * qr[d];
        if (dot > 0.0f) score += dot;
    }
    if (j >= (n_cells / idx_block) * idx_block) score += 1e9f;
    scores[j] = score;
}

// ---------------------------------------------------------------- PLE

// Grouped RMSNorm of key and hidden, signed-sqrt gate, gated value norm. One block per stream.
extern "C" __global__ void ple_gate_norm(const float* __restrict__ key,
                                         const float* __restrict__ hidden,
                                         const float* __restrict__ value,
                                         const float* __restrict__ norm_key,
                                         const float* __restrict__ norm_query,
                                         const float* __restrict__ norm_conv,
                                         float* __restrict__ gated,
                                         float* __restrict__ normalized,
                                         int n_embd, float eps) {
    __shared__ float sh[256];
    int h = blockIdx.x;
    const float* kr = key + (size_t) h * n_embd;
    const float* hr = hidden + (size_t) h * n_embd;
    const float* nk = norm_key + (size_t) h * n_embd;
    const float* nq = norm_query + (size_t) h * n_embd;
    const float* nc = norm_conv + (size_t) h * n_embd;
    float sk = 0.0f, shd = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float kv = kr[i];
        float hv = hr[i];
        sk += kv * kv;
        shd += hv * hv;
    }
    sk = block_sum(sk, sh);
    __syncthreads();
    shd = block_sum(shd, sh);
    float skv = rsqrtf(sk / (float) n_embd + eps);
    float shv = rsqrtf(shd / (float) n_embd + eps);
    float dot = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float kn = kr[i] * skv * nk[i];
        float qn = hr[i] * shv * nq[i];
        dot += kn * qn;
    }
    dot = block_sum(dot, sh);
    float s = dot / sqrtf((float) n_embd);
    float sign = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    float mag = fmaxf(fabsf(s), 1e-6f);
    float gate = my_sigmoid(sign * sqrtf(mag));
    float* gr = gated + (size_t) h * n_embd;
    float sg = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float gv = value[i] * gate;
        gr[i] = gv;
        sg += gv * gv;
    }
    sg = block_sum(sg, sh);
    float sgs = rsqrtf(sg / (float) n_embd + eps);
    float* nr = normalized + (size_t) h * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        nr[i] = gr[i] * sgs * nc[i];
    }
}

// Dilated conv (taps 9, 6, 3 tokens back and this one) plus residual, updating the row-fastest
// history [9][D]. `conv_w` is F16 in GGML-native layout w[c * 4 + k].
extern "C" __global__ void ple_conv(const float* __restrict__ normalized,
                                    const unsigned short* __restrict__ conv_w,
                                    float* __restrict__ history,
                                    const float* __restrict__ gated,
                                    float* __restrict__ hidden,
                                    int d) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d) return;
    float h0 = history[(size_t) c];
    float h1 = history[(size_t) 3 * d + c];
    float h2 = history[(size_t) 6 * d + c];
    float x3 = normalized[c];
    float sum = h0 * f16_as_f32(conv_w[(size_t) c * 4 + 0])
              + h1 * f16_as_f32(conv_w[(size_t) c * 4 + 1])
              + h2 * f16_as_f32(conv_w[(size_t) c * 4 + 2])
              + x3 * f16_as_f32(conv_w[(size_t) c * 4 + 3]);
    hidden[c] += gated[c] + my_silu(sum);
    for (int r = 0; r < 8; ++r) history[(size_t) r * d + c] = history[(size_t) (r + 1) * d + c];
    history[(size_t) 8 * d + c] = normalized[c];
}

