// Inkling 2 SM86 CUDA kernels: warp-per-row Q8_0 dense matvec and NVFP4/MXFP8 expert projections.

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

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float sigmoid_(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float e8m0_as_f32(unsigned char b) {
    if (b == 0xffu) return 0.0f;
    if (b == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float((unsigned int) b << 23);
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

// Q8_0 weights: rows of cols/32 blocks of 34 bytes (fp16 scale + 32 int8 codes).
// One warp per row; lane l holds code l of every 32-value block.
extern "C" __global__ void matvec_q8(const unsigned char* __restrict__ w,
                                     const float* __restrict__ x, float* __restrict__ y,
                                     int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    int nb = cols / 32;
    const unsigned char* wr = w + (size_t) row * nb * 34;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = wr + (size_t) b * 34;
        unsigned short sb = (unsigned short) (blk[0] | ((unsigned short) blk[1] << 8));
        float d = f16_as_f32(sb);
        float q = (float) ((signed char) blk[2 + lane]);
        acc += d * q * x[b * 32 + lane];
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// NVFP4 expert gate/up with the softcapped SwiGLU, one warp per row.
// Each 36-byte block is 4 sub-block scales then 32 packed bytes; lane l (sub = l/8,
// j = l%8) reads data byte l and forms values j and j+8 of its 16-value sub-block.
extern "C" __global__ void expert_gate_up_softcap(const unsigned char* __restrict__ blob,
                                                  const float* __restrict__ x, float* __restrict__ h,
                                                  int rows, int cols, int blocks_per_row,
                                                  int gate_off, int up_off,
                                                  float s_gate, float s_up,
                                                  float cg, float cu) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const unsigned char* gr = blob + gate_off + (size_t) row * blocks_per_row * 36;
    const unsigned char* ur = blob + up_off + (size_t) row * blocks_per_row * 36;
    int sub = lane >> 3;
    int jp = lane & 7;
    float g = 0.0f, u = 0.0f;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* gb = gr + (size_t) b * 36;
        const unsigned char* ub = ur + (size_t) b * 36;
        float gsc = ue4m3_half_as_f32(gb[sub]);
        float usc = ue4m3_half_as_f32(ub[sub]);
        unsigned char gbyte = gb[4 + lane];
        unsigned char ubyte = ub[4 + lane];
        int i0 = b * 64 + sub * 16 + jp;
        int i1 = i0 + 8;
        float x0 = x[i0];
        float x1 = x[i1];
        g += (kvalue_fp4(gbyte & 15u) * x0 + kvalue_fp4(gbyte >> 4) * x1) * gsc;
        u += (kvalue_fp4(ubyte & 15u) * x0 + kvalue_fp4(ubyte >> 4) * x1) * usc;
    }
    g = warp_sum(g);
    u = warp_sum(u);
    if (lane == 0) {
        float gv = g * s_gate;
        float uv = u * s_up;
        float gc = cg > 0.0f ? cg * tanhf(gv / cg) : gv;
        float uc = cu > 0.0f ? cu * tanhf(uv / cu) : uv;
        h[row] = gc * sigmoid_(gv) * uc;
    }
}

extern "C" __global__ void expert_down_add(const unsigned char* __restrict__ blob,
                                           const float* __restrict__ h,
                                           float* __restrict__ out,
                                           int rows, int cols, int blocks_per_row,
                                           int down_off, float s_down, float weight) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const unsigned char* dr = blob + down_off + (size_t) row * blocks_per_row * 36;
    int sub = lane >> 3;
    int jp = lane & 7;
    float acc = 0.0f;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* db = dr + (size_t) b * 36;
        float sc = ue4m3_half_as_f32(db[sub]);
        unsigned char byte = db[4 + lane];
        int i0 = b * 64 + sub * 16 + jp;
        acc += (kvalue_fp4(byte & 15u) * h[i0] + kvalue_fp4(byte >> 4) * h[i0 + 8]) * sc;
    }
    acc = warp_sum(acc);
    if (lane == 0) out[row] += weight * acc * s_down;
}

// MXFP8 (type 46): 128-value blocks of 4 UE8M0 scales + 128 E4M3 codes = 132 bytes.
extern "C" __global__ void expert_gate_up_mxfp8(const unsigned char* __restrict__ blob,
                                                const float* __restrict__ x, float* __restrict__ h,
                                                int rows, int cols, int blocks_per_row,
                                                int gate_off, int up_off,
                                                float cg, float cu) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const unsigned char* gr = blob + gate_off + (size_t) row * blocks_per_row * 132;
    const unsigned char* ur = blob + up_off + (size_t) row * blocks_per_row * 132;
    float g = 0.0f, u = 0.0f;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* gb = gr + (size_t) b * 132;
        const unsigned char* ub = ur + (size_t) b * 132;
        int base = b * 128 + lane;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int idx = base + sub * 32;
            float gsc = e8m0_as_f32(gb[sub]);
            float usc = e8m0_as_f32(ub[sub]);
            float xv = x[idx];
            g += e4m3_as_f32(gb[4 + sub * 32 + lane]) * gsc * xv;
            u += e4m3_as_f32(ub[4 + sub * 32 + lane]) * usc * xv;
        }
    }
    g = warp_sum(g);
    u = warp_sum(u);
    if (lane == 0) {
        float gc = cg > 0.0f ? cg * tanhf(g / cg) : g;
        float uc = cu > 0.0f ? cu * tanhf(u / cu) : u;
        h[row] = gc * sigmoid_(g) * uc;
    }
}

extern "C" __global__ void expert_down_add_mxfp8(const unsigned char* __restrict__ blob,
                                                 const float* __restrict__ h,
                                                 float* __restrict__ out,
                                                 int rows, int cols, int blocks_per_row,
                                                 int down_off, float weight) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const unsigned char* dr = blob + down_off + (size_t) row * blocks_per_row * 132;
    float acc = 0.0f;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = dr + (size_t) b * 132;
        int base = b * 128 + lane;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int idx = base + sub * 32;
            acc += e4m3_as_f32(blk[4 + sub * 32 + lane]) * e8m0_as_f32(blk[sub]) * h[idx];
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) out[row] += weight * acc;
}


