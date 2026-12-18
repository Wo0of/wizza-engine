// src/quant/x86/sk_codecs_avx2.cpp - sk_codecs.cpp as the AVX2 tier (wizza::quant::sk::avx2), compiled with -mavx2 -mfma -mf16c (MSVC /arch:AVX2).
// Called only after wizza::quant::caps().avx2 (sk_dispatch.cpp).
#define WIZZA_SK_TIER_AVX2 1
#define WIZZA_SK_TIER_NS avx2
#include "../sk_codecs.cpp"
