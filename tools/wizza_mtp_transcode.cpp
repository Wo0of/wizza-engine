// wizza_mtp_transcode.cpp - Multi-threaded Optimal Least-Squares Q8_0 -> IQ4_NL MTP Expert Transcoder
// Shrinks 816 MiB Q8_0/Q8_0 MTP draft experts -> 432 MiB IQ4_NL/IQ4_NL (-384 MiB VRAM, 1.89x faster GDDR6X draft bandwidth)
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
#include <immintrin.h>

static constexpr int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static inline float fp16_to_fp32(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}
static inline uint16_t fp32_to_fp16(float f) {
    return (uint16_t) _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT), 0);
}

static inline int nearest_iq4nl(float scaled) {
    // Midpoints between consecutive kIq4Nl values:
    // -115.5, -93.5, -74, -57, -42, -28.5, -16, -4.5, 7, 19, 31.5, 45.5, 61, 79, 101
    if (scaled < -16.0f) {
        if (scaled < -57.0f) {
            if (scaled < -93.5f) return scaled < -115.5f ? 0 : 1;
            return scaled < -74.0f ? 2 : 3;
        } else {
            if (scaled < -42.0f) return 4;
            return scaled < -28.5f ? 5 : 6;
        }
    } else {
        if (scaled < 31.5f) {
            if (scaled < 7.0f) return scaled < -4.5f ? 7 : 8;
            return scaled < 19.0f ? 9 : 10;
        } else {
            if (scaled < 61.0f) return scaled < 45.5f ? 11 : 12;
            if (scaled < 79.0f) return 13;
            return scaled < 101.0f ? 14 : 15;
        }
    }
}

static inline void transcode_block_q8_to_iq4nl(const uint8_t* src34, uint8_t* dst18) {
    uint16_t d8_bits = 0;
    std::memcpy(&d8_bits, src34, 2);
    const float d8 = fp16_to_fp32(d8_bits);
    const int8_t* q8 = reinterpret_cast<const int8_t*>(src34 + 2);

    float x[32];
    float max_abs = 0.0f;
    float min_val = 0.0f;
    float max_val = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float v = d8 * (float) q8[i];
        x[i] = v;
        if (v < min_val) min_val = v;
        if (v > max_val) max_val = v;
        const float av = std::fabs(v);
        if (av > max_abs) max_abs = av;
    }
    if (max_abs == 0.0f) {
        std::memset(dst18, 0, 2);
        std::memset(dst18 + 2, 0x88, 16);  // code 8 => +1 * 0.0 = +0.0
        return;
    }

    // Asymmetric IQ4_NL range [-127, 113]: choose initial scale covering both extremes, then 2-pass least-squares refinement
    const float d_neg = -min_val / 127.0f;
    const float d_pos =  max_val / 113.0f;
    float d = std::max(d_neg, d_pos);
    if (d <= 0.0f) d = max_abs / 127.0f;

    uint8_t idx[32];
    for (int pass = 0; pass < 2; ++pass) {
        const float inv_d = 1.0f / d;
        float sum_xq = 0.0f;
        float sum_qq = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const int c = nearest_iq4nl(x[i] * inv_d);
            idx[i] = (uint8_t) c;
            const float qv = (float) kIq4Nl[c];
            sum_xq += x[i] * qv;
            sum_qq += qv * qv;
        }
        if (sum_qq > 0.0f && sum_xq > 0.0f) {
            d = sum_xq / sum_qq;
        }
    }

    const uint16_t dh = fp32_to_fp16(d);
    std::memcpy(dst18, &dh, 2);
    for (int j = 0; j < 16; ++j) {
        dst18[2 + j] = (uint8_t) ((idx[j] & 0x0F) | ((idx[j + 16] & 0x0F) << 4));
    }
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s <in_q8_experts.bin> <out_iq4nl_experts.bin>\n", argv[0]);
        return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();
    FILE* fin = std::fopen(argv[1], "rb");
    if (!fin) { std::perror("fopen input"); return 1; }
    _fseeki64(fin, 0, SEEK_END);
    const int64_t in_bytes = _ftelli64(fin);
    _fseeki64(fin, 0, SEEK_SET);
    if (in_bytes <= 0 || in_bytes % 34 != 0) {
        std::fprintf(stderr, "Invalid Q8_0 input size: %lld\n", (long long) in_bytes);
        std::fclose(fin);
        return 1;
    }
    const size_t n_blocks = (size_t) (in_bytes / 34);
    const size_t out_bytes = n_blocks * 18;

    std::vector<uint8_t> in_buf((size_t) in_bytes);
    if (std::fread(in_buf.data(), 1, (size_t) in_bytes, fin) != (size_t) in_bytes) {
        std::fprintf(stderr, "Short read\n");
        std::fclose(fin);
        return 1;
    }
    std::fclose(fin);

    std::vector<uint8_t> out_buf(out_bytes);
    const unsigned n_thr = std::max(1u, std::min(24u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < n_thr; ++t) {
        pool.emplace_back([&, t] {
            const size_t lo = (n_blocks * t) / n_thr;
            const size_t hi = (n_blocks * (t + 1)) / n_thr;
            for (size_t b = lo; b < hi; ++b) {
                transcode_block_q8_to_iq4nl(in_buf.data() + b * 34, out_buf.data() + b * 18);
            }
        });
    }
    for (auto& th : pool) th.join();

    FILE* fout = std::fopen(argv[2], "wb");
    if (!fout) { std::perror("fopen output"); return 1; }
    if (std::fwrite(out_buf.data(), 1, out_bytes, fout) != out_bytes) {
        std::fprintf(stderr, "Short write\n");
        std::fclose(fout);
        return 1;
    }
    std::fclose(fout);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[WIZZA-HYPERMTP] Transcoded %zu blocks (%.1f MiB Q8_0 -> %.1f MiB IQ4_NL) across %u threads in %.2f s\n",
                n_blocks, (double) in_bytes / 1048576.0, (double) out_bytes / 1048576.0, n_thr, dt);
    return 0;
}
