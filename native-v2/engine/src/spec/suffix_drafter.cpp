// src/spec/suffix_drafter.cpp - Wizza Chrono-Suffix Cascade (8-way Trigram + Cross-Turn Chrono Ring + Consensus Bigram).
#include "wizza/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstdlib>

namespace wizza::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
uint64_t tri_hash(int32_t t0, int32_t t1, int32_t t2) {
    const uint64_t a = (uint32_t) t0, b = (uint32_t) t1, c = (uint32_t) t2;
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
}
uint64_t bi_hash(int32_t t0, int32_t t1) {
    const uint64_t a = (uint32_t) t0, b = (uint32_t) t1;
    return mix(a * 0xBF58476D1CE4E5B9ull ^ (b * 0x94D049BB133111EBull)) | 1ull;
}
// A direct-mapped index for long repeats. A collision is only a miss:
 // compare all tokens against the current request before using a position.
constexpr size_t span_len = 24;
static size_t anchor(const int32_t* t) {
    uint64_t h = 0;
    for (size_t i=0; i<span_len; ++i)
        h = h*0x9e3779b97f4a7c15ull + static_cast<uint32_t>(t[i]);
    return mix(h ^ static_cast<uint32_t>(t[span_len-1])) & ((1u<<18)-1);
}
bool chrono_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("WIZZA_CHRONO_SUFFIX");
        return e == nullptr || e[0] != '0';
    }();
    return on;
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)), chrono_on_(chrono_enabled()) {
    size_t cap = 1;
    while (cap < capacity_tokens * 2) cap <<= 1;          // load factor <= 0.5 at the nominal capacity
    table_.assign(cap, Slot{});
    mask_ = cap - 1;

    size_t bcap = 1;
    const size_t btarget = std::min<size_t>(capacity_tokens, 1u << 17);
    while (bcap < btarget * 2) bcap <<= 1;
    bi_table_.assign(bcap, BiSlot{});
    bi_mask_ = bcap - 1;

    if (chrono_on_) {
        size_t ccap = 1;
        while (ccap < kChronoCap * 2) ccap <<= 1;
        chrono_table_.assign(ccap, Slot{});
        chrono_mask_ = ccap - 1;
        chrono_hist_.reserve(kChronoCap);
    }
    hist_.reserve(capacity_tokens);
    const auto* anchors = std::getenv("WIZZA_ANCHORS");
    if (anchors && *anchors=='1') anchors_.resize(1u<<18);
}

void SuffixDrafter::archive_to_chrono() {
    if (!chrono_on_ || hist_.size() < 8 || chrono_table_.empty()) return;
    // Keep the freshest tail up to kChronoCap / 2 from the completed turn
    const size_t take = std::min<size_t>(hist_.size(), kChronoCap / 2);
    const size_t start = hist_.size() - take;
    if (chrono_hist_.size() + take > kChronoCap) {
        // Compact chrono ring: keep newest half and rebuild fast O(N) index
        const size_t keep = std::min<size_t>(chrono_hist_.size(), kChronoCap - take);
        if (keep < chrono_hist_.size()) {
            chrono_hist_.erase(chrono_hist_.begin(), chrono_hist_.begin() + (std::ptrdiff_t) (chrono_hist_.size() - keep));
        }
        std::fill(chrono_table_.begin(), chrono_table_.end(), Slot{});
        for (size_t i = 2; i < chrono_hist_.size(); ++i) {
            Slot* cs = find_chrono_slot(tri_hash(chrono_hist_[i - 2], chrono_hist_[i - 1], chrono_hist_[i]), true);
            if (cs != nullptr) {
                for (int w = WAYS - 1; w > 0; --w) cs->pos[w] = cs->pos[w - 1];
                cs->pos[0] = (uint32_t) i;
                if (cs->n < WAYS) ++cs->n;
            }
        }
    }
    for (size_t j = start; j < hist_.size(); ++j) {
        chrono_hist_.push_back(hist_[j]);
        const size_t end = chrono_hist_.size() - 1;
        if (end < 2) continue;
        Slot* cs = find_chrono_slot(tri_hash(chrono_hist_[end - 2], chrono_hist_[end - 1], chrono_hist_[end]), true);
        if (cs != nullptr) {
            for (int w = WAYS - 1; w > 0; --w) cs->pos[w] = cs->pos[w - 1];
            cs->pos[0] = (uint32_t) end;
            if (cs->n < WAYS) ++cs->n;
        }
    }
}

void SuffixDrafter::reset() {
    archive_to_chrono();
    hist_.clear();
    std::fill(anchors_.begin(), anchors_.end(), 0u);
    if (++generation_ == 0) {
        std::fill(table_.begin(), table_.end(), Slot{});
        std::fill(bi_table_.begin(), bi_table_.end(), BiSlot{});
        generation_ = 1;
    }
    last_match_ = 0;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    return tri_hash(hist_[end - 2], hist_[end - 1], hist_[end]);
}

uint64_t SuffixDrafter::bi_key_at(size_t end) const {
    return bi_hash(hist_[end - 1], hist_[end]);
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table_[i];
        if (s.generation != generation_) {
            if (!insert) return nullptr;
            s = {};
            s.generation = generation_;
        }
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            return &s;
        }
    }
    return nullptr;
}

SuffixDrafter::BiSlot* SuffixDrafter::find_bi_slot(uint64_t key, bool insert) {
    if (bi_table_.empty()) return nullptr;
    for (size_t i = key & bi_mask_, probes = 0; probes <= bi_mask_ && probes < 16; i = (i + 1) & bi_mask_, ++probes) {
        BiSlot& s = bi_table_[i];
        if (s.generation != generation_) {
            if (!insert) return nullptr;
            s = {};
            s.generation = generation_;
        }
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            return &s;
        }
    }
    return nullptr;
}

SuffixDrafter::Slot* SuffixDrafter::find_chrono_slot(uint64_t key, bool insert) {
    if (chrono_table_.empty()) return nullptr;
    for (size_t i = key & chrono_mask_, probes = 0; probes <= chrono_mask_ && probes < 32; i = (i + 1) & chrono_mask_, ++probes) {
        Slot& s = chrono_table_[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            return &s;
        }
    }
    return nullptr;
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        // Only index spans with a known next token, excluding the live suffix.
        if (!anchors_.empty() && hist_.size() >= span_len)
            anchors_[anchor(hist_.data()+hist_.size()-span_len)] = (uint32_t)hist_.size();
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end >= 1 && hist_[end - 1] >= 256 && hist_[end] >= 256) {
            BiSlot* bs = find_bi_slot(bi_key_at(end), true);
            if (bs != nullptr) {
                for (int w = BI_WAYS - 1; w > 0; --w) bs->pos[w] = bs->pos[w - 1];
                bs->pos[0] = (uint32_t) end;
                if (bs->n < BI_WAYS) ++bs->n;
            }
        }
        if (end < 2) continue;
        Slot* s = find_slot(key_at(end), true);
        if (s == nullptr) continue;
        for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = (uint32_t) end;
        if (s->n < WAYS) ++s->n;
    }
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;

    if (!anchors_.empty() && n>span_len && min_match_ <= (int)span_len && max_match_ >= (int)span_len) {
        const auto* start = hist_.data()+n-span_len;
        const size_t q = anchors_[anchor(start)];
        if (q>=span_len && q<n && std::equal(start, start+span_len, hist_.data()+q-span_len)) {
            last_match_ = (int)span_len;
            const int k = std::min(max_k, (int)(n-q));
            std::copy_n(hist_.data()+q, k, out);
            return k;
        }
    }
    // Tier 1: 8-way in-session Trigram+ longest suffix match
    if (const Slot* s = find_slot(key_at(cur), false); s != nullptr) {
        size_t best_end = 0;
        int best_len = 0;
        for (int w = 0; w < s->n; ++w) {
            const size_t p = s->pos[w];
            if (p >= cur) continue;
            int len = 0;
            while (len < max_match_ && len <= (int) p && len <= (int) cur && hist_[p - (size_t) len] == hist_[cur - (size_t) len]) ++len;
            if (len > best_len) { best_len = len; best_end = p; }
        }
        if (best_len >= min_match_) {
            last_match_ = best_len;
            int k = 0;
            for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
            if (k > 0) return k;
            last_match_ = 0;
        }
    }

    // Tier 2: Wizza Cross-Turn Chrono-Lexicon Ring (>= 4-token phrase match)
    if (chrono_on_ && chrono_hist_.size() >= 8) {
        const int need_chrono = std::max(4, min_match_);
        if (const Slot* cs = find_chrono_slot(key_at(cur), false); cs != nullptr) {
            size_t best_end = 0;
            int best_len = 0;
            for (int w = 0; w < cs->n; ++w) {
                const size_t p = cs->pos[w];
                if (p + 1 >= chrono_hist_.size()) continue;
                int len = 0;
                while (len < max_match_ && len <= (int) p && len <= (int) cur &&
                       chrono_hist_[p - (size_t) len] == hist_[cur - (size_t) len]) ++len;
                if (len > best_len) { best_len = len; best_end = p; }
            }
            if (best_len >= need_chrono) {
                int k = 0;
                for (size_t q = best_end + 1; q < chrono_hist_.size() && k < max_k; ++q) out[k++] = chrono_hist_[q];
                if (k > 0) {
                    last_match_ = best_len;
                    return k;
                }
            }
        }
    }

    // Tier 3: High-Entropy Bigram Consensus Fallback (requires >= 2 matching continuations on content subwords >= 256)
    if (chrono_on_ && hist_[cur - 1] >= 256 && hist_[cur] >= 256) {
        if (const BiSlot* bs = find_bi_slot(bi_key_at(cur), false); bs != nullptr && bs->n >= 2) {
            size_t p0 = 0;
            int32_t next_tok = -1;
            int agree = 0;
            for (int w = 0; w < bs->n; ++w) {
                const size_t p = bs->pos[w];
                if (p >= cur) continue;
                if (hist_[p - 1] != hist_[cur - 1] || hist_[p] != hist_[cur]) continue;
                const int32_t cand = hist_[p + 1];
                if (agree == 0) {
                    p0 = p;
                    next_tok = cand;
                    agree = 1;
                } else if (cand == next_tok) {
                    ++agree;
                }
            }
            if (agree >= 2) {
                const int cap_bi = std::min(max_k, 3);
                int k = 0;
                for (size_t q = p0 + 1; q <= cur && k < cap_bi; ++q) out[k++] = hist_[q];
                if (k > 0) {
                    last_match_ = min_match_;
                    return k;
                }
            }
        }
    }

    return 0;
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    if (n_extra <= 0) return propose(max_k, out);
    const size_t n0 = hist_.size();
    hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose(max_k, out);
    hist_.resize(n0);
    return k;
}

}  // namespace wizza::spec
