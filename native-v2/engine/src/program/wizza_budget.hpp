#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdint>

namespace wizza {
inline bool enabled(const char* key) {
    const char* v = std::getenv(key);
    return v && v[0]=='1';
}

// Per-request. Only COMPLETED rounds inform the threshold of the *next*
// proposal. Never choose whether to verify a sample based on its drawn id.
// The probabilistic sampler must expose max(q) before sampling (gate=top).
struct VerifyBudget {
    struct Bin { double cost=0, kept=0; int n=0; };
    std::array<Bin,9> bins{};
    int rounds=0, updates=0;
    float floor;
    bool active;
    VerifyBudget(float base, bool use) : floor(base), active(use && base>0 && base<1) {}
    void observe(int width, int accepted, double ms) {
        if (!active || width<1 || width>8 || accepted<0 || accepted>=width ||
            !(ms>0 && ms<100)) return;
        Bin& b=bins[width];
        const double alpha=1./std::min(24,++b.n);
        b.cost += alpha*(ms-b.cost);
        b.kept += alpha*(accepted+1-b.kept);
        if (++rounds%12 || bins[1].n<3 || bins[2].n<3) return;
        // How much acceptance pays for an extra row at current throughput?
        // Use margins between adjacent widths and smooth the noisy host cost.
        const auto& one=bins[1];
        const auto& two=bins[2];
        double tax=two.cost/one.cost-1;
        if (bins[3].n>=4) {
            const double more=(bins[3].cost/two.cost-1)*two.kept;
            tax=0.6*tax+0.4*more;
        }
        const double margin=std::clamp(tax,0.08,0.70);
        const double gain=(two.kept-1)-margin;
        const double next=std::clamp(0.54+0.45*(margin-0.24)-0.24*(gain-0.42),0.44,0.78);
        floor=float(0.65*floor+0.35*next);
        ++updates;
    }
};

// Track distinct experts that really fell back to host compute per layer.
// The worker pool still uses its predictive BF16 router and abortable reads.
// Bound speculative traffic without changing residency or actual routing.
struct ExpertBudget {
    struct Layer { float misses=0; int seen=0; };
    std::array<Layer,128> layers{};
    int64_t issued=0, skipped=0, candidates=0;
    bool active=false;
    void observe(int64_t layer, int64_t misses) {
        if (!active || layer<0 || layer>=int64_t(layers.size()) || misses<0) return;
        auto& s=layers[size_t(layer)];
        s.misses+=(float(misses)-s.misses)/(s.seen<12 ? ++s.seen : 12);
    }
    int top(int64_t next, int rows, int maximum) {
        if (!active || next<0 || next>=int64_t(layers.size()) || maximum<=0) return maximum;
        const auto& s=layers[size_t(next)];
        int n=maximum;
        if (s.seen>=6) {
            const int need=int(std::ceil(s.misses * 0.78f));
            n=s.misses<0.15f ? 0 : std::min(maximum,need+(rows>=4 ? 1 : 0));
        }
        if (n) ++issued; else ++skipped;
        candidates+=n;
        return n;
    }
};
}

