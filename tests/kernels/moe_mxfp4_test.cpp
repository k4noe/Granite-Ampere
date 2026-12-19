// tests/kernels/moe_mxfp4_test.cpp - prefill::mxfp4 (Ampere BF16 path) parity against a double-precision CPU reference
// on Inkling 2 Mini's expert geometry (2304 x 1152) and on the small uneven-row case. Exit 77 without a GPU.
#include "basalt/prefill/moe_mxfp4.hpp"
#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mx = basalt::prefill::mxfp4;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "moe_mxfp4_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
double e2m1_d(uint8_t c) {
    static const double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double v = kMag[c & 7u];
    return (c & 8u) ? -v : v;
}
double e8m0_d(uint8_t e) { return std::ldexp(1.0, (int) e - 127); }
float bf16_to_f32(uint16_t u) {
    const uint32_t bits = (uint32_t) u << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
uint16_t f32_to_bf16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint32_t r = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
    return (uint16_t) r;
}
void fill_blocks(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    const size_t nblk = buf.size() / sizeof(block_mxfp4);
    auto* blk = reinterpret_cast<block_mxfp4*>(buf.data());
    for (size_t i = 0; i < nblk; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        blk[i].e = (uint8_t) (115 + (x % 6));   // 2^-12 .. 2^-7
        for (int k = 0; k < 16; ++k) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            blk[i].qs[k] = (uint8_t) (x >> 24);
        }
    }
}
}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 1;

    const int E = 256, F = 128, n = 3, tokens = 91;
    const int counts[3] = {0, 67, 271};
    const int pairs = counts[0] + counts[1] + counts[2];
    const size_t gu_bytes = (size_t) (2 * F) * (E / 32) * sizeof(block_mxfp4);
    const size_t d_bytes = (size_t) E * (F / 32) * sizeof(block_mxfp4);
    const size_t stride = ((gu_bytes + d_bytes + 15) / 16) * 16;

    std::vector<uint8_t> hw((size_t) n * stride + 64, 0);
    for (int j = 0; j < n; ++j) {
        std::vector<uint8_t> tmp(gu_bytes + d_bytes);
        fill_blocks(tmp, 100 + j);
        std::memcpy(hw.data() + j * stride, tmp.data(), tmp.size());
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> hx((size_t) tokens * E);
    for (float& v : hx) v = nd(rng);
    std::vector<int32_t> hb = {0, counts[0], counts[0] + counts[1], pairs};
    std::vector<int32_t> hids(pairs), hdst(pairs);
    for (int i = 0; i < pairs; ++i) { hids[i] = (i * 17 + 3) % tokens; hdst[i] = pairs - 1 - i; }

    uint8_t* dw; float *dx, *dout; uint16_t* dh16; void *da_x, *da_h;
    int32_t *db, *dids, *ddst, *dblk;
    ck(cudaMalloc(&dw, hw.size()), "malloc dw"); ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "copy dw");
    ck(cudaMalloc(&dx, hx.size() * 4), "malloc dx"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy dx");
    ck(cudaMalloc(&dh16, (size_t) pairs * F * 2), "malloc dh16");
    ck(cudaMalloc(&dout, (size_t) pairs * E * 4), "malloc dout");
    ck(cudaMalloc(&da_x, mx::act_bytes(tokens, E)), "malloc da_x");
    ck(cudaMalloc(&da_h, mx::act_bytes(pairs, F)), "malloc da_h");
    ck(cudaMalloc(&db, 4 * 4), "malloc db"); ck(cudaMemcpy(db, hb.data(), 16, cudaMemcpyHostToDevice), "copy db");
    ck(cudaMalloc(&dids, pairs * 4), "malloc dids"); ck(cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice), "copy dids");
    ck(cudaMalloc(&ddst, pairs * 4), "malloc ddst"); ck(cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice), "copy ddst");
    ck(cudaMalloc(&dblk, 16), "malloc dblk");

    mx::plan_blocks(db, n, dblk, nullptr);
    mx::quantize_tokens(dx, tokens, E, E, da_x, nullptr);

    mx::Product gu{};
    gu.base = dw; gu.stride = stride; gu.w_off = 0; gu.w_rows = 2 * F; gu.w_cols = E; gu.n = n;
    gu.act = da_x; gu.act_rows = tokens; gu.bounds = db; gu.blk_off = dblk; gu.blocks = mx::max_blocks(pairs, n);
    gu.ids = dids; gu.dst_f16 = dh16; gu.ld_dst = F; gu.swiglu = true; gu.gate_softcap = 15.0f; gu.up_softcap = 15.0f;
    mx::run(gu, nullptr);

    mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr);
    mx::Product dn{};
    dn.base = dw; dn.stride = stride; dn.w_off = gu_bytes; dn.w_rows = E; dn.w_cols = F; dn.n = n;
    dn.act = da_h; dn.act_rows = pairs; dn.bounds = db; dn.blk_off = dblk; dn.blocks = mx::max_blocks(pairs, n);
    dn.dst_ids = ddst; dn.dst = dout; dn.ld_dst = E; dn.swiglu = false;
    mx::run(dn, nullptr);
    ck(cudaDeviceSynchronize(), "sync parity");

    const size_t ax_bytes = mx::act_bytes(tokens, E);
    const size_t ah_bytes = mx::act_bytes(pairs, F);
    std::vector<uint16_t> hax(ax_bytes / 2), hah(ah_bytes / 2), hh16((size_t) pairs * F);
    std::vector<float> hout((size_t) pairs * E);
    ck(cudaMemcpy(hax.data(), da_x, ax_bytes, cudaMemcpyDeviceToHost), "copy hax");
    ck(cudaMemcpy(hah.data(), da_h, ah_bytes, cudaMemcpyDeviceToHost), "copy hah");
    ck(cudaMemcpy(hh16.data(), dh16, hh16.size() * 2, cudaMemcpyDeviceToHost), "copy hh16");
    ck(cudaMemcpy(hout.data(), dout, hout.size() * 4, cudaMemcpyDeviceToHost), "copy hout");

    auto dot_row = [](const uint16_t* a_bf, const block_mxfp4* wb, int cols) {
        double sum = 0.0, mag = 0.0;
        for (int b = 0; b < cols / 32; ++b) {
            const double d_w = e8m0_d(wb[b].e);
            double part = 0.0, part_mag = 0.0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = wb[b].qs[j];
                const double w0 = e2m1_d(q & 0xfu), w1 = e2m1_d(q >> 4);
                const double t0 = (double) bf16_to_f32(a_bf[b * 32 + j]) * w0;
                const double t1 = (double) bf16_to_f32(a_bf[b * 32 + j + 16]) * w1;
                part += t0 + t1;
                part_mag += std::fabs(t0) + std::fabs(t1);
            }
            sum += part * d_w;
            mag += part_mag * d_w;
        }
        return std::pair<double, double>(sum, mag);
    };

    double max_h_err = 0.0, max_d_err = 0.0, max_d_mag = 0.0;
    int non_finite = 0;
    for (int j = 0; j < n; ++j) {
        const uint8_t* w_gu = hw.data() + j * stride;
        const uint8_t* w_dn = w_gu + gu_bytes;
        const int rg = E / 32, rd = F / 32;
        for (int i = hb[j]; i < hb[j + 1]; ++i) {
            const int tk = hids[i];
            for (int r = 0; r < F; ++r) {
                const auto g = dot_row(hax.data() + (size_t) tk * E,
                                       reinterpret_cast<const block_mxfp4*>(w_gu) + (size_t) r * rg, E);
                const auto u = dot_row(hax.data() + (size_t) tk * E,
                                       reinterpret_cast<const block_mxfp4*>(w_gu) + (size_t) (F + r) * rg, E);
                const double g_cap = 15.0 * std::tanh(g.first / 15.0);
                const double u_cap = 15.0 * std::tanh(u.first / 15.0);
                const double ref_h = g_cap / (1.0 + std::exp(-g.first)) * u_cap;
                const double got_h = (double) __half2float(__ushort_as_half(hh16[(size_t) i * F + r]));
                const double denom_h = 1.0 + std::fabs(ref_h) + (std::fabs(g_cap) * u.second + std::fabs(u_cap) * g.second) / 15.0;
                if (!std::isfinite(got_h)) ++non_finite;
                else max_h_err = std::max(max_h_err, std::fabs(got_h - ref_h) / denom_h);
            }
            const int out_r = hdst[i];
            for (int r = 0; r < E; ++r) {
                const auto d = dot_row(hah.data() + (size_t) i * F,
                                       reinterpret_cast<const block_mxfp4*>(w_dn) + (size_t) r * rd, F);
                const double got_d = (double) hout[(size_t) out_r * E + r];
                if (!std::isfinite(got_d)) ++non_finite;
                else {
                    max_d_err = std::max(max_d_err, std::fabs(got_d - d.first) / (1.0 + std::fabs(d.first)));
                    max_d_mag = std::max(max_d_mag, std::fabs(got_d - d.first) / std::max(d.second, 1e-30));
                }
            }
        }
    }
    std::printf("moe_mxfp4_test (sm_%d%d): gate/up rel err %.3e, down rel err %.3e (relative to |wa| %.3e), non-finite %d\n",
                prop.major, prop.minor, max_h_err, max_d_err, max_d_mag, non_finite);
    const bool ok = non_finite == 0 && max_h_err < 2e-2 && max_d_err < 2e-2 && max_d_mag < 2e-2;
    std::printf("moe_mxfp4_test: %s\n", ok ? "passed" : "FAILED");
    return ok ? 0 : 1;
}
