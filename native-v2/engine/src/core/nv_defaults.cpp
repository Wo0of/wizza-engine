// src/core/nv_defaults.cpp - see include/wizza/core/nv_defaults.hpp.
#include "wizza/core/nv_defaults.hpp"

#include "wizza/core/defaults_026.hpp"
#include "wizza/core/emulate.hpp"
#include "wizza/core/sm120_series.hpp"
#include "wizza/prefill/fused_tile_rule.hpp"

#include <cstdio>
#include <cstdlib>

namespace wizza::core {

namespace {
bool off(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '0';
}
}  // namespace

bool adapt_fetch_default_card(int major, int minor, uint64_t vram_bytes) {
    const int cc = wizza::cc_of(major, minor);
    if (vram_bytes == 0) return false;
    if ((cc / 10) == 12) return vram_bytes <= kAdaptFetchMaxVramBytes;
    if (cc == 75 || cc == 86 || cc == 89) return vram_bytes <= kAdaptFetchLowVramBytes;
    return false;
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor) {
    return nv_default_env(major, minor, wizza::qwen_defaults_026());
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026) {
    return nv_default_env(major, minor, defaults026, 0);
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026, uint64_t main_vram_bytes) {
    std::vector<std::pair<std::string, std::string>> t;
    const int cc = wizza::cc_of(major, minor);
    const int mj = cc / 10, mn = cc % 10;
    if (mj == 7 && mn == 5) {
        // RTX 20 / T4 / Quadro RTX Turing (compute capability 7.5): Wizza HyperCore Turing profile + m8n8k16 fused prompt kernels.
        if (off("WIZZA_SM75_PERF") || defaults026) return t;
        t = {
            {"WIZZA_ADAPT_LAG", "2"},
            {"WIZZA_CPU_IQ_ALL_EXACT1", "1"},
            {"WIZZA_SIDE_MIXER", "2"},
            {"WIZZA_ATTN_DAILY", "1"},
            {"WIZZA_GR_UP75", "1"},
            {"WIZZA_GU_SWIGLU", "1"},
            {"WIZZA_QSA_ROWS", "1"},
            {"WIZZA_B6_MMVQ_ROWS", "1"},
            {"WIZZA_DEQUANT_SIDE", "1"},
            {"WIZZA_LFUSE", "1"},
            {"WIZZA_PLE_COMPACT", "1"},
            {"WIZZA_PLE_COPY_STREAM", "1"},
            {"WIZZA_Q80_ROWS1", "1"},
            {"WIZZA_EXP_MODE", "8"},
            {"WIZZA_PF_FUSED_SM75", "1"},
            {"WIZZA_PF_FUSED_KQ", "1"},
            {"WIZZA_PF_HC_REGION", "1"},
            {"WIZZA_ROUTE_WIN", "1"},
            {"WIZZA_VERIFY_ASYNC_LAUNCH", "1"},
            {"WIZZA_DF2_EARLY_LAUNCH", "1"},
            {"WIZZA_SPEC_PROB_GATE", "top"},
            {"WIZZA_PREFILL_CPU_SHARE_NT", "32"},
        };
        if (adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"WIZZA_ADAPT_FETCH", "2"});
        else if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"WIZZA_VERIFY_DEVICE_HITS", "1"});
    } else if (mj == 8 && (mn == 0 || mn == 6 || mn == 7)) {
        // Ampere: A100 / A30 (sm_80), RTX 30 series / A4000 / A6000 (sm_86), and Jetson AGX Orin (sm_87).
        if ((mn == 0 && (off("WIZZA_SM80_PERF") || defaults026)) || ((mn == 6 || mn == 7) && off("WIZZA_SM86_PERF"))) return t;
        t = {
            {"WIZZA_ADAPT_LAG", "2"},
            {"WIZZA_CPU_IQ_ALL_EXACT1", "1"},
            {"WIZZA_SIDE_MIXER", "2"},
            {"WIZZA_ATTN_DAILY", "1"},
            {"WIZZA_GR_UP75", "1"},
            {"WIZZA_GU_SWIGLU", "1"},
            {"WIZZA_QSA_ROWS", "1"},
            {"WIZZA_B6_MMVQ_ROWS", "1"},
            {"WIZZA_DEQUANT_SIDE", "1"},
            {"WIZZA_LFUSE", "1"},
            {"WIZZA_PLE_COMPACT", "1"},
            {"WIZZA_PLE_COPY_STREAM", "1"},
            {"WIZZA_PF_FUSED_KQ", "1"},
            {"WIZZA_PF_HC_REGION", "1"},
            {"WIZZA_HC_UPMIX", "1"},
            {"WIZZA_Q80_ROWS1", "1"},
            {"WIZZA_EXP_MODE", "8"},
            {"WIZZA_ROUTE_WIN", "1"},
            {"WIZZA_VERIFY_ASYNC_LAUNCH", "1"},
            {"WIZZA_SELECT_TWO_PASS", "1"},
            {"WIZZA_DF2_GEMM_TC", "1"},
            {"WIZZA_DF2_EARLY_LAUNCH", "1"},
            {"WIZZA_SPEC_PROB_GATE", "top"},
            {"WIZZA_PREFILL_CPU_SHARE_NT", "32"},
        };
        if (!defaults026 && adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"WIZZA_ADAPT_FETCH", "2"});
        else if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"WIZZA_VERIFY_DEVICE_HITS", "1"});
    } else if ((mj == 8 && mn == 9) || (mj == 9 && mn == 0)) {
        // RTX 40 / Ada Lovelace (sm_89: RTX 4060-4090 / L4 / L40S / RTX 6000 Ada) and Hopper (sm_90: H100 / H200).
        if ((mj == 8 && off("WIZZA_SM89_PERF")) || (mj == 9 && off("WIZZA_SM90_PERF")) || defaults026) return t;
        t = {
            {"WIZZA_ADAPT_LAG", "2"},
            {"WIZZA_CPU_IQ_ALL_EXACT1", "1"},
            {"WIZZA_SPEC_COST", "1"},
            {"WIZZA_ATTN_DAILY", "1"},
            {"WIZZA_GR_UP75", "1"},
            {"WIZZA_GU_SWIGLU", "1"},
            {"WIZZA_QSA_ROWS", "1"},
            {"WIZZA_B6_MMVQ_ROWS", "1"},
            {"WIZZA_HC_UPMIX", "1"},
            {"WIZZA_Q80_ROWS1", "1"},
            {"WIZZA_EXP_MODE", "8"},
            {"WIZZA_SIDE_MIXER", "2"},
            {"WIZZA_DEQUANT_SIDE", "1"},
            {"WIZZA_LFUSE", "1"},
            {"WIZZA_PLE_COMPACT", "1"},
            {"WIZZA_PLE_COPY_STREAM", "1"},
            {"WIZZA_PF_FUSED_KQ", "1"},
            {"WIZZA_PF_HC_REGION", "1"},
            {"WIZZA_ROUTE_WIN", "1"},
            {"WIZZA_VERIFY_ASYNC_LAUNCH", "1"},
            {"WIZZA_SELECT_TWO_PASS", "1"},
            {"WIZZA_DF2_GEMM_TC", "1"},
            {"WIZZA_DF2_EARLY_LAUNCH", "1"},
            {"WIZZA_SPEC_PROB_GATE", "top"},
            {"WIZZA_PREFILL_CPU_SHARE_NT", "32"},
            {"WIZZA_PREFILL_CPU_SHARE_MAX", "6144"},
        };
        // IQ4_XS gate/up with Q4_K down needs both switches. Kernel setup
        // still checks geometry, device support and occupancy before dispatch.
        t.push_back({"WIZZA_PF_FUSED", "1"});
        if (cc == 89) t.push_back({"WIZZA_KDOWN", "1"});
        if (adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"WIZZA_ADAPT_FETCH", "2"});
        else if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"WIZZA_VERIFY_DEVICE_HITS", "1"});
    } else if (mj == 10 && (mn == 0 || mn == 3)) {
        // Blackwell Datacenter (sm_100 / sm_103: B100 / B200 / GB200). WIZZA_SM100_PERF=0 and WIZZA_DEFAULTS=026 leave it out.
        if (off("WIZZA_SM100_PERF") || defaults026) return t;
        t = {
            {"WIZZA_HC_UPMIX", "1"},
            {"WIZZA_Q80_ROWS1", "1"},
            {"WIZZA_EXP_MODE", "8"},
            {"WIZZA_SIDE_MIXER", "2"},
            {"WIZZA_DEQUANT_SIDE", "1"},
            {"WIZZA_QFUSE", "1"},
            {"WIZZA_LFUSE", "1"},
            {"WIZZA_PLE_COMPACT", "1"},
            {"WIZZA_PLE_COPY_STREAM", "1"},
            {"WIZZA_PF_FUSED", "1"},
            {"WIZZA_PF_FUSED_KQ", "1"},
            {"WIZZA_PF_HC_REGION", "1"},
            {"WIZZA_ATTN_DAILY", "1"},
            {"WIZZA_GU_SWIGLU", "1"},
            {"WIZZA_QSA_ROWS", "1"},
            {"WIZZA_B6_MMVQ_ROWS", "1"},
            {"WIZZA_ROUTE_WIN", "1"},
            {"WIZZA_VERIFY_ASYNC_LAUNCH", "1"},
            {"WIZZA_SELECT_TWO_PASS", "1"},
            {"WIZZA_DF2_GEMM_TC", "1"},
            {"WIZZA_DF2_EARLY_LAUNCH", "1"},
            {"WIZZA_SPEC_PROB_GATE", "top"},
            {"WIZZA_PREFILL_CPU_SHARE_NT", "32"},
            {"WIZZA_PREFILL_NVFP4", "w4a4"},
            {"WIZZA_VERIFY_DEVICE_HITS", "1"},
        };
    } else if (mj == 12 && mn == 0) {
        // RTX 50 / PRO Blackwell (compute capability 12.0). WIZZA_SM120_PERF=0 and WIZZA_DEFAULTS=026 leave it out.
        if (off("WIZZA_SM120_PERF") || defaults026) return t;
        t = {
            {"WIZZA_HC_UPMIX", "1"},
            // #6431: WIZZA_L2_PF=1 stays off on sm_120 (regressed Blackwell decode by 8-12%).
            {"WIZZA_Q80_ROWS1", "1"},
            {"WIZZA_EXP_MODE", "8"},
            {"WIZZA_SIDE_MIXER", "2"},
            {"WIZZA_DEQUANT_SIDE", "1"},
            {"WIZZA_QFUSE", "1"},
            {"WIZZA_LFUSE", "1"},
            {"WIZZA_PLE_COMPACT", "1"},
            {"WIZZA_PLE_COPY_STREAM", "1"},
            {"WIZZA_PF_FUSED_KQ", "1"},
            {"WIZZA_PF_HC_REGION", "1"},
            {"WIZZA_ATTN_DAILY", "1"},
            {"WIZZA_GU_SWIGLU", "1"},
            {"WIZZA_QSA_ROWS", "1"},
            {"WIZZA_B6_MMVQ_ROWS", "1"},
            {"WIZZA_ROUTE_WIN", "1"},
            {"WIZZA_VERIFY_ASYNC_LAUNCH", "1"},
            {"WIZZA_SELECT_TWO_PASS", "1"},
            {"WIZZA_DF2_GEMM_TC", "1"},
            {"WIZZA_DF2_EARLY_LAUNCH", "1"},
            {"WIZZA_SPEC_PROB_GATE", "top"},
            {"WIZZA_PREFILL_CPU_SHARE_NT", "32"},
            {"WIZZA_PREFILL_NVFP4", "w4a4"},
        };
        if (adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"WIZZA_ADAPT_FETCH", "2"});
        else if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"WIZZA_VERIFY_DEVICE_HITS", "1"});
    } else if (mj == 7 && mn == 0) {
        // Volta (Tesla V100 / Titan V / Quadro GV100, sm_70): 21 validated bit-exact switches measured on locked-clock
        // dual V100-SXM2-16GB (200 W / 1020 MHz and 300 W / 1530 MHz SM / 877 MHz MEM; identical sha and needle checks).
        // WIZZA_SM70_PERF=0 and WIZZA_DEFAULTS=026 leave the table out.
        if (off("WIZZA_SM70_PERF") || defaults026) return t;
        t = {
            {"WIZZA_ADAPT_OVERLAP", "1"},
            {"WIZZA_SM70_TABLE", "1"},
            {"WIZZA_B6_MMVQ_ROWS", "1"},
            {"WIZZA_TSUM", "1"},
            {"WIZZA_SMALL_UNR", "3"},
            {"WIZZA_GR_NORM_FAST", "1"},
            {"WIZZA_SIDE_MIXER", "2"},
            {"WIZZA_ARGMAX_ROWS_SM70", "1"},
            {"WIZZA_LFUSE", "1"},
            {"WIZZA_GDN_SPLIT", "1"},
            {"WIZZA_SH_STREAM", "1"},
            {"WIZZA_Q80_ROWS1", "1"},
            {"WIZZA_NO_MMVQ_ROWS2", "1"},
            {"WIZZA_CPU_IQ_ALL_EXACT1", "1"},
            {"WIZZA_GR_Q8_DOWN_MODE", "2"},
            {"WIZZA_GR_Q8_UP_COLS", "16"},
            {"WIZZA_GR_Q8_UP_MODE", "2"},
            {"WIZZA_SCORES_HALVE", "1"},
            {"WIZZA_SCORES_THREAD", "1"},
            {"WIZZA_TOPK_SAMPLE", "1"},
            {"WIZZA_SELECT_LONG", "1"},
        };
    } else if (mj == 6 && mn == 0) {
        if (off("WIZZA_SM60_PERF")) return t;
        t = {
            // 148-nv, Tesla P100 (IQ3_XXS, default flags, 8 pairs): the stack +17.8% (8/8), identity gate IDENTICAL.
            {"WIZZA_ADAPT_NOWAIT", "1"},        // -10 points when removed (with ADAPT_LAG)
            {"WIZZA_ADAPT_LAG", "2"},
            {"WIZZA_SIDE_MIXER", "2"},          // -1.8
            {"WIZZA_FUSE_WAIT", "2"},           // -1.6
            {"WIZZA_B6_MMVQ_ROWS", "1"},        // -1.3
            {"WIZZA_FUSE_DECODE", "1"},         // -1.3
            {"WIZZA_GR_UP75", "1"},             // -1.2
        };
    } else if (mj == 12 && mn == 1) {
        // GB10 (NVIDIA DGX Spark, 48 SMs, 128 GB Unified Memory): full BW-7 + Wizza HyperCore DGX Spark profile.
        if (off("WIZZA_SM121_PERF") || defaults026) return t;
        t = {
            {"WIZZA_PF_FUSED", "1"},
            {"WIZZA_PF_FUSED_KQ", "1"},
            {"WIZZA_PF_HC_REGION", "1"},
            {"WIZZA_HC_UPMIX", "1"},
            {"WIZZA_Q80_ROWS1", "1"},
            {"WIZZA_EXP_MODE", "8"},
            {"WIZZA_SIDE_MIXER", "2"},
            {"WIZZA_SPEC_COST", "1"},
            {"WIZZA_DEQUANT_SIDE", "1"},
            {"WIZZA_QFUSE", "1"},
            {"WIZZA_LFUSE", "1"},
            {"WIZZA_PLE_COMPACT", "1"},
            {"WIZZA_PLE_COPY_STREAM", "1"},
            {"WIZZA_ROUTE_WIN", "1"},
            {"WIZZA_VERIFY_ASYNC_LAUNCH", "1"},
            {"WIZZA_SELECT_TWO_PASS", "1"},
            {"WIZZA_DF2_GEMM_TC", "1"},
            {"WIZZA_DF2_EARLY_LAUNCH", "1"},
            {"WIZZA_SPEC_PROB_GATE", "top"},
            {"WIZZA_PREFILL_NVFP4", "w4a4"},
            {"WIZZA_UMA_DROP_PAGES", "1"},
        };
        // GB10 reports its 128 GiB unified memory (> 16 GiB), so ADAPT_FETCH stays off and device-side hit planning turns on
        if (adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"WIZZA_ADAPT_FETCH", "2"});
        else t.push_back({"WIZZA_VERIFY_DEVICE_HITS", "1"});
    }
    return t;
}

std::vector<std::string> apply_nv_defaults(int major, int minor, uint64_t main_vram_bytes) {
    const int cc = wizza::cc_of(major, minor);
    const int mj = cc / 10, mn = cc % 10;
    std::vector<std::string> set;
    bool fetch_set = false, split_set = false;
    for (const auto& kv : nv_default_env(major, minor, wizza::qwen_defaults_026(), main_vram_bytes)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
#if defined(_WIN32)
        _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
        setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
        set.push_back(kv.first);
        if (kv.first == "WIZZA_ADAPT_FETCH") fetch_set = true;
        if (kv.first == "WIZZA_GDN_SPLIT") split_set = true;
    }
    adapt_fetch_default_flag() = fetch_set;
    gdn_split_default_flag() = split_set;
    if (!set.empty()) {
        const bool sm75 = mj == 7 && mn == 5;
        const bool sm80 = mj == 8 && mn == 0;
        const bool sm86 = mj == 8 && (mn == 6 || mn == 7);
        const bool sm89 = mj == 8 && mn == 9;
        const bool sm90 = mj == 9 && mn == 0;
        const bool sm100 = mj == 10 && (mn == 0 || mn == 3);
        const bool sm121 = mj == 12 && mn == 1;
        const bool sm120 = mj == 12 && mn == 0;
        const bool sm70 = mj == 7 && mn == 0;
        const char* arch_label =
            sm75 ? "sm_75 (Turing / RTX 20)" :
            sm80 ? "sm_80 (Ampere / A100)" :
            sm86 ? (mn == 7 ? "sm_87 (Ampere / Orin)" : "sm_86 (Ampere / RTX 30)") :
            sm89 ? "sm_89 (Ada / RTX 40)" :
            sm90 ? "sm_90 (Hopper / H100-H200)" :
            sm100 ? "sm_100 (Blackwell / B100-B200)" :
            sm121 ? "sm_121 (Blackwell GB10 / DGX Spark)" :
            sm120 ? "sm_120 (Blackwell / RTX 50)" :
            sm70 ? "sm_70 (Volta)" : "sm_60 (Pascal)";
        const char* perf_var =
            sm75 ? "WIZZA_SM75_PERF" :
            sm80 ? "WIZZA_SM80_PERF" :
            sm86 ? "WIZZA_SM86_PERF" :
            sm89 ? "WIZZA_SM89_PERF" :
            sm90 ? "WIZZA_SM90_PERF" :
            sm100 ? "WIZZA_SM100_PERF" :
            sm121 ? "WIZZA_SM121_PERF" :
            sm120 ? "WIZZA_SM120_PERF" :
            sm70 ? "WIZZA_SM70_PERF" : "WIZZA_SM60_PERF";
        std::fprintf(stderr, "wizza-hypercore: [WIZZA ENGINE] %s NVIDIA HyperCore Profile ACTIVE\n", arch_label);
        std::fprintf(stderr, "wizza: %s: %zu %sspeed switches on by default (%s=0 turns them off%s; a switch you set is kept%s): ",
                     arch_label, set.size(), sm121 || fetch_set ? "" : "exact ",
                     perf_var,
                     sm75 || sm80 || sm89 || sm90 || sm100 || sm121 || sm120 || sm70 ? ", as does WIZZA_DEFAULTS=026" : "",
                     fetch_set ? "; ADAPT_FETCH is on because this card has 16 GiB of memory or less, it does not give bit-for-bit the same text, WIZZA_ADAPT_FETCH=0 turns it off" : "");
        for (size_t i = 0; i < set.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", set[i].c_str() + (sizeof("WIZZA_") - 1));
        std::fprintf(stderr, "\n");
    }
    return set;
}

std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int min_major, int min_minor) {
    return nv_kq_default_env(min_major, min_minor, wizza::qwen_defaults_026());
}

std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int min_major, int min_minor, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (defaults026) return t;
    if (wizza::cc_of(min_major, min_minor) / 10 < 8) return t;   // Volta / Turing / Pascal: not measured, keep the FP16 prompt path
    const char* sw = std::getenv("WIZZA_NV_KQ_DEFAULT");
    if (sw != nullptr && sw[0] == '0') return t;
    if (!kNvKqDefaultOn && !(sw != nullptr && sw[0] == '1')) return t;
    t.push_back({"WIZZA_MMQ_KQ", "1"});
    (void) min_minor;
    return t;
}

bool nv_kq_fused_here(int major, int minor, int sms) {
    namespace ft = wizza::prefill::fused_tile;
    if (ft::pf_env(std::getenv("WIZZA_PF_FUSED")) == 0) return false;
    const ft::Card c{wizza::sm120_default(major, minor), major == 12 && minor == 1, sms, ft::s86_class(major, minor, off("WIZZA_PF_FUSED_SM86"))};
    return ft::kq_takes(ft::pf_env(std::getenv("WIZZA_PF_FUSED_KQ")), c, ft::sm40_env_of(std::getenv("WIZZA_PF_FUSED_SM40")));
}

std::string nv_kq_default_line(bool fused_here) {
    return nv_kq_default_line(fused_here, true);
}

std::string nv_kq_default_line(bool fused_here, bool mmq_built) {
    if (!mmq_built) {   // a build without MMQ: Wizza's own kernels read every K-quant layer
        if (fused_here)
            return "wizza: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Wizza's own kernels "
                   "(Q4_K and Q5_K gate/up with a Q5_1 or Q8_0 down); the 'prompt kernels' line below gives the counts";
        return "wizza: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Wizza's own int8 kernels (this engine has no MMQ kernels)";
    }
    if (fused_here)
        return "wizza: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Wizza's own kernels where they cover the layer "
               "(Q4_K and Q5_K gate/up with a Q5_1 or Q8_0 down) and on llama.cpp's MMQ kernels for the rest (WIZZA_PF_FUSED_KQ=0 gives all of them back to MMQ)";
    return "wizza: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on llama.cpp's MMQ kernels "
           "(WIZZA_MMQ_KQ=0 or WIZZA_NV_KQ_DEFAULT=0 turns it off)";
}

bool nv_kq_expert_type(int ggml_type) {
    // ggml type ids: Q5_1 = 7, Q4_K = 12, Q5_K = 13, Q6_K = 14 (the cases of prefill::mmq::supported() behind kq_ok())
    return ggml_type == 7 || ggml_type == 12 || ggml_type == 13 || ggml_type == 14;
}

bool nv_kq_line_wanted(const std::vector<std::pair<int, int>>& layer_gate_up_down_types) {
    for (const auto& l : layer_gate_up_down_types)
        if (nv_kq_expert_type(l.first) || nv_kq_expert_type(l.second)) return true;
    return false;
}

std::vector<std::string> apply_nv_kq_default(int min_major, int min_minor, bool fused_here, bool say) {
    std::vector<std::string> set;
    for (const auto& kv : nv_kq_default_env(min_major, min_minor)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
#if defined(_WIN32)
        _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
        setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
        set.push_back(kv.first);
    }
    if (say && !set.empty())   // the engine passes say = false and prints the line after the expert layout is loaded, only for a set with K-quant experts (nv_kq_line_wanted)
        std::fprintf(stderr, "%s\n", nv_kq_default_line(fused_here).c_str());
    return set;
}

void apply_spec_adapt_default(int major, int minor) {
    const int cc = wizza::cc_of(major, minor);
    const int mj = cc / 10, mn = cc % 10;
    // sm_86 only: the P100 (sm_60) gained 4-16% on JSON/code/chat/tool calls but lost 3% on the 4K agent transcript (5/5 pairs), so there it stays opt-in
    // Owner round 9 (2026-10-22): on the z440 A4000s the 5-pair A/B against 0.2.2 was 0.995 (code 0.996, json 1.019, tool 0.973,
    // agent 0.991) and the 3060 was length-confounded, so the earlier +9..17% did not reproduce: opt-in (WIZZA_SPEC_ADAPT_SM86=1)
    // until a clean A/B shows it.
    const bool sm80 = mj == 8 && mn == 0;
    const bool sm86 = mj == 8 && (mn == 6 || mn == 7);
    const bool sm89 = mj == 8 && mn == 9;
    const bool sm90 = mj == 9 && mn == 0;
    const bool sm100 = mj == 10 && (mn == 0 || mn == 3);
    const bool sm120 = mj == 12 && mn == 0;
    const bool sm121 = mj == 12 && mn == 1;
    const bool fast_warm_arch =
        (sm80 && !off("WIZZA_SM80_PERF")) ||
        (sm89 && !off("WIZZA_SM89_PERF")) ||
        (sm90 && !off("WIZZA_SM90_PERF")) ||
        (sm100 && !off("WIZZA_SM100_PERF")) ||
        (sm120 && !off("WIZZA_SM120_PERF")) ||
        (sm121 && !off("WIZZA_SM121_PERF"));
    if (fast_warm_arch && !off("WIZZA_FAST_WARM_ADAPT")) {
        const std::pair<const char*, const char*> kv_fast[2] = {{"WIZZA_SPEC_ADAPT_EVERY", "2"}, {"WIZZA_SPEC_ADAPT_WARM", "200"}};
        for (const auto& p : kv_fast) {
            if (std::getenv(p.first) != nullptr) continue;
#if defined(_WIN32)
            _putenv_s(p.first, p.second);
#else
            setenv(p.first, p.second, 0);
#endif
        }
        return;
    }
    if (!sm86) return;
    if (const char* v = std::getenv("WIZZA_SPEC_ADAPT_SM86"); v == nullptr || v[0] != '1') return;
    if (off("WIZZA_SM86_PERF")) return;
    const std::pair<const char*, const char*> kv[2] = {{"WIZZA_SPEC_ADAPT_EVERY", "2"}, {"WIZZA_SPEC_ADAPT_WARM", "200"}};
    for (const auto& p : kv) {
        if (std::getenv(p.first) != nullptr) continue;
#if defined(_WIN32)
        _putenv_s(p.first, p.second);
#else
        setenv(p.first, p.second, 0);
#endif
    }
}

}  // namespace wizza::core
