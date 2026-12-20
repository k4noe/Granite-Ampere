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
