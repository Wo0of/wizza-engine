// Startup only, before any graphs or worker threads. Probe the actual grouped
// implementation including the down projection and intermediate quantization.
#include "wizza/kernels/cpu/expert_layout.hpp"
#include "wizza/kernels/iq_kernels.hpp"
#include "wizza/quant/dequant.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>
#include <vector>
namespace wizza::kernels {
void rtx_install_layout(int gu,int down,int mode);
namespace {
void checked(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template<class T> struct Buffer {
    T *p=nullptr;
    explicit Buffer(size_t count) { checked(cudaMalloc(&p,sizeof(T)*count)); }
    ~Buffer() { cudaFree(p); }
    void put(const std::vector<T>& v) { checked(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice)); }
    Buffer(const Buffer&) = delete;
};
struct Event {
    cudaEvent_t v;
    Event(){checked(cudaEventCreate(&v));}
    ~Event(){cudaEventDestroy(v);}
};
struct Restore { ~Restore(){native_expert_set_mode(-1,0);} };
constexpr int n=2048,m=512;
bool probe(int gu,int down,int alt) {
    Restore reset;
    const auto L=native_expert_layout(gu,down,n,m);
    constexpr int max_groups=20;
    Buffer<unsigned char> weights(L.bytes*max_groups);
    std::vector<unsigned char> bytes(L.bytes);
    unsigned seed=42;
    auto random_byte=[&](){seed=1664525u*seed+1013904223u;return seed>>24;};
    for (auto& b:bytes) b=(unsigned char)random_byte();
    for (size_t off=0;off<bytes.size();) {
        const int t=off<L.down_off?gu:down;
        const size_t step=wizza::quant::type_info(t)->bytes;
        const size_t j=off+(t==14?step-2:0);
        bytes[j+1]=0x14;
        if(t==12 || t==13) bytes[j+3]=0x10;
        off+=step;
    }
    std::vector<unsigned long long> pointers;
    for(int i=0;i<max_groups;i++){
        auto ptr=weights.p+i*L.bytes;
        bytes[0]=(unsigned char)random_byte();
        checked(cudaMemcpy(ptr,bytes.data(),L.bytes,cudaMemcpyHostToDevice));
        pointers.push_back((unsigned long long)ptr);
    }
    Buffer<unsigned long long> gp(max_groups);gp.put(pointers);
    Event start,end;
    bool accept=true;
    for(auto [groups,reps]:{std::pair{8,1},std::pair{20,2},std::pair{10,6}}) {
        const int count=groups*reps;
        std::vector<int> index(count),starts(groups+2);
        for(int i=0;i<count;i++) index[i]=i;
        for(int i=0;i<=groups;i++) starts[i]=i*reps;
        starts.back()=groups;
        Buffer<int> offsets(groups+2), ids(count);
        offsets.put(starts);ids.put(index);
        std::vector<float> input(count*n),ref(count*n),test(count*n);
        for(float& f:input) f=(int(random_byte())-128)*0.01f;
        Buffer<float> x(count*n),y(count*n);x.put(input);
        Buffer<unsigned char> act(count*n/32*36),scratch(native_expert_scratch_bytes(count,m));
        quantize_q8_1_rows(x.p,count,n,act.p,nullptr);
        auto run=[&](){
            native_expert_grouped(L,gp.p,offsets.p,offsets.p+groups+1,ids.p,ids.p,groups,count,
                                  act.p,scratch.p,y.p,nullptr);
        };
        auto output=[&](int mode,std::vector<float>& dst){
            native_expert_set_mode(mode,0);
            checked(cudaMemset(y.p,0xff,dst.size()*sizeof(float)));
            checked(cudaMemset(scratch.p,mode==-1?0x55:0xaa,native_expert_scratch_bytes(count,m)));
            run();
            checked(cudaMemcpy(dst.data(),y.p,dst.size()*sizeof(float),cudaMemcpyDeviceToHost));
        };
        output(-1,ref);output(alt,test);
        if(!std::all_of(ref.begin(),ref.end(),[](float f){return std::isfinite(f);}) ||
           std::all_of(ref.begin(),ref.end(),[](float f){return f==0;}) ||
           std::memcmp(ref.data(),test.data(),ref.size()*sizeof(float))) {
            std::fprintf(stderr,"wizza RTX: %d/%d %dx%d parity rejected, retaining default\n",gu,down,groups,reps);
            return false;
        }
        auto timing=[&](int mode) {
            native_expert_set_mode(mode,0);
            run();
            checked(cudaEventRecord(start.v));
            for(int j=0;j<12;j++)run();
            checked(cudaEventRecord(end.v));checked(cudaEventSynchronize(end.v));
            float ms=0;checked(cudaEventElapsedTime(&ms,start.v,end.v));
            if(!(ms>0 && std::isfinite(ms)))throw std::runtime_error("invalid event time");
            return ms;
        };
        std::array<float,10> ratios{};
        int wins=0;
        for(int j=0;j<10;j++){
            float a=timing((j&1)?alt:-1),b=timing((j&1)?-1:alt);
            ratios[j]=(j&1)?a/b:b/a;
            wins+=ratios[j]<1;
        }
        std::sort(ratios.begin(),ratios.end());
        const float median=(ratios[4]+ratios[5])*0.5f;
        std::fprintf(stderr,"wizza RTX: %d/%d %dx%d parity OK, layout %d/default time %.3f (%d/10 wins)\n",
                     gu,down,groups,reps,alt,median,wins);
        accept=accept && median<=0.97f && wins>=8;
    }
    return accept;
}
} // namespace

void tune_rtx_experts() {
    const char* enabled=std::getenv("WIZZA_RTX_EXPERT_TUNE");
    if (!enabled || std::strcmp(enabled,"1")) return;
    try {
        int dev=0;
        cudaDeviceProp prop{};
        checked(cudaGetDevice(&dev));checked(cudaGetDeviceProperties(&prop,dev));
        size_t free=0,total=0;
        checked(cudaMemGetInfo(&free,&total));
        if(!std::strstr(prop.name,"RTX") || prop.major*10+prop.minor<75 || free<(256ull<<20))return;
        const char* e=std::getenv("WIZZA_EXP_MODE");
        if(e && std::strcmp(e,"8") && std::strcmp(e,"0"))return;
        const int alt=e && e[0]=='8'?0:8;
        std::set<std::pair<int,int>> pairs;
        for(const auto& f:cpu::expert_layout().fmt){
            if (f.n_embd!=n || f.n_ff!=m) return;
            if ((f.gu_type==12 || f.gu_type==13 || f.gu_type==23) && f.d_type>=12 && f.d_type<=14)
                pairs.emplace(f.gu_type,f.d_type);
        }
        std::vector<std::pair<int,int>> accepted;
        for(auto [gu,d]:pairs)
            if(probe(gu,d,alt))accepted.emplace_back(gu,d);
        for(auto [gu,d]:accepted) rtx_install_layout(gu,d,alt);
        std::fprintf(stderr,"wizza RTX: %zu/%zu layout changes on %s (sm_%d%d)\n",
                     accepted.size(),pairs.size(),prop.name,prop.major,prop.minor);
    } catch(const std::exception& err) {
        std::fprintf(stderr,"wizza RTX: keeping defaults, calibration unavailable (%s)\n",err.what());
        (void)cudaGetLastError();
    }
}
} // namespace wizza::kernels
