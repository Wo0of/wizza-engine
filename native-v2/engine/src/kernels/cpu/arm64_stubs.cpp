// src/kernels/cpu/arm64_stubs.cpp - Portable ARM64 (DGX Spark Grace CPU) & non-x86 CPU kernel fallbacks.
// Compiled ONLY when targeting non-x86 hosts (aarch64 / ARM64); on x86_64 the AVX / AVX2 / AVX-512 TUs run instead.
#include "wizza/kernels/cpu/expert.hpp"
#include "wizza/kernels/cpu/iq_avx1.hpp"
#include "wizza/kernels/cpu/iq_avx2.hpp"
#include "wizza/kernels/cpu/iq_avx512.hpp"
#include "wizza/kernels/cpu/kq_avx1.hpp"
#include "wizza/kernels/cpu/kq_avx2.hpp"
#include "wizza/kernels/cpu/kq_avx512.hpp"
#include "wizza/kernels/cpu/nvfp4_avx2.hpp"
#include "wizza/kernels/cpu/nvfp4_avx512.hpp"
#include "wizza/kernels/cpu/tq_cpu.hpp"

#include <atomic>
#include <cmath>
#include <cstring>

namespace wizza::kernels::cpu {

namespace {
std::atomic<bool> g_oracle_q8_0{false};

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, f;
    if (exp == 0) {
        if (man == 0) {
            f = sign << 31;
        } else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            man &= 0x3FFu;
            f = (sign << 31) | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (man << 13);
    } else {
        f = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline float q2_block_dot_scalar(const uint8_t* codes, uint16_t dw_bits, const ActQ& a, int b) {
    const float dw = fp16_to_f32(dw_bits);
    float acc = 0.0f;
    for (int half = 0; half < 2; ++half) {
        const int c = b * 2 + half;
        int32_t s = 0;
        const int8_t* xq = a.q + c * QKA;
        for (int g = 0; g < 8; ++g) {
            const uint8_t byte = codes[half * 8 + g];
            s += (int32_t) ((byte >> 0) & 3) * xq[g * 4 + 0];
            s += (int32_t) ((byte >> 2) & 3) * xq[g * 4 + 1];
            s += (int32_t) ((byte >> 4) & 3) * xq[g * 4 + 2];
            s += (int32_t) ((byte >> 6) & 3) * xq[g * 4 + 3];
        }
        acc += dw * (a.scale[c] * (float) s - a.hx[c]);
    }
    return acc;
}
}  // namespace

const char* CpuFeatures::reason() const { return "ARM64 host (GPU-resident / scalar fallback)"; }
CpuFeatures cpu_features() { return CpuFeatures{}; }
void cpu_require_expert_support() {}
void expert_set_oracle_q8_0(bool enabled) { g_oracle_q8_0.store(enabled, std::memory_order_relaxed); }
bool expert_oracle_q8_0_enabled() { return g_oracle_q8_0.load(std::memory_order_relaxed); }

void act_quant_q8_1(const float* x, int n, ActQ& a) {
    const int nc = n / QKA;
    a.nchunks = nc;
    a.bp_pairs = 0;
    for (int c = 0; c < nc; ++c) {
        const float* xc = x + c * QKA;
        float amax = 0.0f;
        for (int i = 0; i < QKA; ++i) {
            const float v = std::fabs(xc[i]);
            if (v > amax) amax = v;
        }
        const float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float isc = sc > 0.0f ? 1.0f / sc : 0.0f;
        int32_t sum = 0;
        int8_t* dst = a.q + c * QKA;
        for (int i = 0; i < QKA; ++i) {
            int v = (int) std::lround(xc[i] * isc);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            dst[i] = (int8_t) v;
            sum += v;
        }
        a.scale[c] = sc;
        a.sum[c] = sum;
        a.hx[c] = sc * (float) sum;
    }
}

void s2_expert_gu_rows(const uint8_t* blob, const ActQ& a1, float* ff, int r0, int r1) {
    const uint8_t* gc = blob + O_GU_CODES;
    const uint8_t* gs = blob + O_GU_SCALES;
    for (int r = r0; r < r1; ++r) {
        float gsum = 0.0f, usum = 0.0f;
        const uint8_t* gr = gc + (size_t) r * ROW_GU;
        const uint8_t* ur = gc + (size_t) (r + FF) * ROW_GU;
        const uint8_t* gsc = gs + (size_t) r * SC_GU * 2;
        const uint8_t* usc = gs + (size_t) (r + FF) * SC_GU * 2;
        for (int b = 0; b < SC_GU; ++b) {
            uint16_t gd, ud;
            std::memcpy(&gd, gsc + b * 2, 2);
            std::memcpy(&ud, usc + b * 2, 2);
            gsum += q2_block_dot_scalar(gr + b * 16, gd, a1, b);
            usum += q2_block_dot_scalar(ur + b * 16, ud, a1, b);
        }
        ff[r] = (gsum / (1.0f + std::exp(-gsum))) * usum;
    }
}

void s2_expert_down_rows(const uint8_t* blob, const ActQ& a2, float* out, int r0, int r1) {
    const uint8_t* dc = blob + O_D_CODES;
    const uint8_t* ds = blob + O_D_SCALES;
    for (int r = r0; r < r1; ++r) {
        float sum = 0.0f;
        const uint8_t* dr = dc + (size_t) r * ROW_D;
        const uint8_t* dsc = ds + (size_t) r * SC_D * 2;
        for (int b = 0; b < SC_D; ++b) {
            uint16_t dd;
            std::memcpy(&dd, dsc + b * 2, 2);
            sum += q2_block_dot_scalar(dr + b * 16, dd, a2, b);
        }
        out[r] = sum;
    }
}

void s2_expert_vnni_q(const uint8_t* blob, const ActQ& a1, float* out, ExpertScratch& ws) {
    s2_expert_gu_rows(blob, a1, ws.ff, 0, FF);
    act_quant_q8_1(ws.ff, FF, ws.a2);
    s2_expert_down_rows(blob, ws.a2, out, 0, H);
}

void s2_expert_vnni(const uint8_t* blob, const float* x, float* out, ExpertScratch& ws) {
    act_quant_q8_1(x, H, ws.a1);
    s2_expert_vnni_q(blob, ws.a1, out, ws);
}

void s2_expert_gu_rows_multi(const uint8_t* blob, const ActQ* const* a1, int nt, float* const* ff, int r0, int r1) {
    for (int t = 0; t < nt; ++t) s2_expert_gu_rows(blob, *a1[t], ff[t], r0, r1);
}

void s2_expert_down_rows_multi(const uint8_t* blob, const ActQ* const* a2, int nt, float* const* out, int r0, int r1) {
    for (int t = 0; t < nt; ++t) s2_expert_down_rows(blob, *a2[t], out[t], r0, r1);
}

void s2_expert_vnni_multi(const uint8_t* blob, const ActQ* const* a1, int nt, float* const* out, ExpertScratchMulti& ws) {
    for (int t = 0; t < nt; ++t) s2_expert_vnni_q(blob, *a1[t], out[t], ws.single);
}

void s2_expert_scalar(const uint8_t* blob, const float* x, float* out, bool) {
    ExpertScratch ws{};
    s2_expert_vnni(blob, x, out, ws);
}

void q2_0_gguf_rows_multi(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                          float* const* out, int r0, int r1) {
    for (int t = 0; t < nt; ++t) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row = w + (size_t) r * row_bytes;
            float sum = 0.0f;
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* blk = row + (size_t) b * BB;
                uint16_t d;
                std::memcpy(&d, blk, 2);
                sum += q2_block_dot_scalar(blk + 2, d, *a[t], b);
            }
            out[t][r] = sum;
        }
    }
}

bool q2_bitplane_enabled() { return false; }
void q2_0_gguf_rows_multi_avx2(const uint8_t* w, size_t rb, int nb, const ActQ* const* a, int nt, float* const* o, int r0, int r1) { q2_0_gguf_rows_multi(w, rb, nb, a, nt, o, r0, r1); }
void q2_0_gguf_rows_multi_avx2_legacy(const uint8_t* w, size_t rb, int nb, const ActQ* const* a, int nt, float* const* o, int r0, int r1) { q2_0_gguf_rows_multi(w, rb, nb, a, nt, o, r0, r1); }
void q2_0_gguf_rows_multi_avx2_v(bool, const uint8_t* w, size_t rb, int nb, const ActQ* const* a, int nt, float* const* o, int r0, int r1) { q2_0_gguf_rows_multi(w, rb, nb, a, nt, o, r0, r1); }
void act_quant_q8_1_avx2(const float* x, int n, ActQ& a) { act_quant_q8_1(x, n, a); }
void q2_0_gguf_rows_multi_avx1(const uint8_t* w, size_t rb, int nb, const ActQ* const* a, int nt, float* const* o, int r0, int r1) { q2_0_gguf_rows_multi(w, rb, nb, a, nt, o, r0, r1); }
void q2_0_gguf_rows_multi_avx1_legacy(const uint8_t* w, size_t rb, int nb, const ActQ* const* a, int nt, float* const* o, int r0, int r1) { q2_0_gguf_rows_multi(w, rb, nb, a, nt, o, r0, r1); }
void act_quant_q8_1_avx1(const float* x, int n, ActQ& a) { act_quant_q8_1(x, n, a); }

// Portable BF16 router dots (used by L3 prefetch estimator on ARM64)
void bf16_rows_dot(const uint16_t* w, int rows, int cols, const float* x, float* out) {
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t) r * cols;
        float s = 0.0f;
        for (int c = 0; c < cols; ++c) s += bf16_to_f32(wr[c]) * x[c];
        out[r] = s;
    }
}

void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    for (int t = 0; t < nt; ++t) bf16_rows_dot(w, rows, cols, x + (size_t) t * cols, out + (size_t) t * rows);
}

void bf16_rows_dot_multi_avx1(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    bf16_rows_dot_multi(w, rows, cols, x, nt, out);
}

// x86-only AVX/AVX2/AVX-512 kernel dispatch stubs (never taken on ARM64 because cpu_avx*_ok() == false)
bool iq128_supported(int) noexcept { return false; }
void iq128_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {}
bool iq128_down_supported(int) noexcept { return false; }
void iq128_down_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
void q8k_quant_avx1(const float*, void*, int64_t) {}

bool iq256_supported(int) noexcept { return false; }
void iq256_gu_rows_exact_one(int, const uint8_t*, size_t, size_t, int, const void*, float*, int, int) {}
void iq256_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {}
void iq256_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
bool iq256x_supported(int) noexcept { return false; }
void iq256x_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
int iq256_variant() noexcept { return 0; }
int iq256_variants() noexcept { return 0; }
void iq256_gu_rows_v(int, int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {}
void iq256_rows_v(int, int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
void q8k_quant_avx2(const float*, void*, int64_t) {}
void iq4nl256_down_rows(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
void iq4nl256_down_rows_v(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
void iq4nl_reference_rows(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}

bool iq512_supported(int) noexcept { return false; }
bool iq512_gather_on() noexcept { return false; }
void iq512_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {}
void iq512_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
bool iq512x_supported(int) noexcept { return false; }
void iq512x_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
void iq512_reference_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {}
bool iq512f_supported(int) noexcept { return false; }
void iq512_fused_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {}
void q50_512_down_rows(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}

bool kq256_supported(int) noexcept { return false; }
void kq256_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {}
void kq256_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
bool kq512_supported(int) noexcept { return false; }
void kq512_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {}
void kq512_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}

bool nvfp4_256_fits(int) { return false; }
void nvfp4_256_gu_rows(const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {}
void nvfp4_256_rows(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
bool nvfp4_512_fits(int) { return false; }
void nvfp4_512_gu_rows(const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {}
void nvfp4_512_rows(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}

namespace tq_detail {
void tq_rows_avx2(int kb, const int16_t* tab, const uint8_t* w, size_t rb, int n, const TqAct* const* a, int nt, float* const* o, int r0, int r1) {
    tq_rows_scalar(kb, tab, w, rb, n, a, nt, o, r0, r1);
}
void tq_rows_avx2_tqp(int kb, const uint8_t* w, size_t rb, int n, const TqAct* const* a, int nt, float* const* o, int r0, int r1) {
    tq_rows_scalar_tqp(kb, w, rb, n, a, nt, o, r0, r1);
}
void tq_rows_avx512(int kb, const int16_t* tab, const uint8_t* w, size_t rb, int n, const TqAct* const* a, int nt, float* const* o, int r0, int r1) {
    tq_rows_scalar(kb, tab, w, rb, n, a, nt, o, r0, r1);
}
}  // namespace tq_detail

}  // namespace wizza::kernels::cpu
