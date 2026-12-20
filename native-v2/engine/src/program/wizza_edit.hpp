#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace wizza {
// Request-local, speculative only. Match an unchanged run in the source, then
// track its cursor across isolated substitutions. Never emit these tokens:
// the standard target verifier decides the length and contents of each commit.
class EditDraft {
    struct Change { int32_t from=-1, to=-1; int hits=0; };
    std::array<Change, 8> changes{};
    std::vector<int> index;
    int cursor=-1, agrees=0, miss=0, seen=0;
    static constexpr int span=7;
    static constexpr int slots=16384;
    static unsigned hash(const int32_t* t) {
        uint32_t h=2166136261u;
        for (int i=0;i<span;i++) h=(h ^ uint32_t(t[i]))*16777619u;
        return (h ^ (h>>16)) & (slots-1);
    }
    void record(int32_t src,int32_t dst) {
        auto* room=&changes[0];
        for(auto& c:changes) {
            if(c.from==src) {
                if(c.to==dst) c.hits=std::min(8,c.hits+1);
                else if(--c.hits<=0) c={src,dst,1};
                return;
            }
            if(c.hits<room->hits)room=&c;
        }
        *room={src,dst,1};
    }
public:
    int proposals=0;
    int propose(const std::vector<int32_t>& h,int prompt,int cap,int32_t* out) {
        if(prompt<96 || cap<7 || int(h.size())<prompt+span)return 0;
        if(index.empty()) {
            index.resize(slots,-1);
            for(int i=span;i+7<=prompt;i++)index[hash(h.data()+i-span)]=i;
            seen=prompt;
        }
        for(;seen<int(h.size());++seen) {
            if(cursor>=0 && cursor<prompt) {
                const auto src=h[cursor++],actual=h[seen];
                if(src==actual){miss=0;agrees=std::min(128,agrees+1);}
                else if(++miss>=2){cursor=-1;agrees=0;}
                else if(agrees>=span){record(src,actual);agrees-=2;}
            }
            if(cursor>=prompt)cursor=-1;
            if(cursor<0 && seen+1>=prompt+span) {
                const auto* suffix=h.data()+seen+1-span;
                int pos=index[hash(suffix)];
                if(pos>=span && std::equal(suffix,suffix+span,h.data()+pos-span)) {
                    cursor=pos;agrees=span;miss=0;
                }
            }
        }
        if(cursor<0 || agrees<10 || miss>0 || cursor+7>prompt)return 0;
        const int k=std::min(cap,prompt-cursor);
        for(int i=0;i<k;i++) {
            int32_t token=h[cursor+i];
            for(const auto& c:changes)
                if(c.hits>=2 && c.from==token){token=c.to;break;}
            out[i]=token;
        }
        ++proposals;
        return k;
    }
};
}

