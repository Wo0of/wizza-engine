// All homogeneous expert pairs for the compiled geometry. Run with a CUDA build of Wizza.
#include "wizza/kernels/iq_kernels.hpp"
#include "wizza/kernels/cpu/native_expert.hpp"
#include "wizza/quant/dequant.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>
#include <string>
#include <tuple>
using namespace wizza::kernels;
namespace q = wizza::quant;
void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> struct Dev {
    T *p;
    explicit Dev(size_t n) { check(cudaMalloc(&p, sizeof(T)*n)); }
    void put(const T *v, size_t n) { check(cudaMemcpy(p,v,sizeof(T)*n,cudaMemcpyHostToDevice)); }
    void get(T *v, size_t n) { check(cudaMemcpy(v,p,sizeof(T)*n,cudaMemcpyDeviceToHost)); }
    ~Dev() { cudaFree(p); }
};
void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }
int main() try {
    setvbuf(stdout,nullptr,_IONBF,0);
    constexpr int n=int(wizza::core::kCompiledGeometry.n_embd), m=int(wizza::core::kCompiledGeometry.n_ff), rows=16;
    std::vector<std::pair<int,int>> pairs;
    for (int g=0;g<=149;++g) for(int d=0;d<=149;++d) {
        if(!native_expert_supported(g,d,n,m)) continue;
        cpu::NativeFmt f{};
        std::string err;
        bool valid=cpu::native_fmt(g,d,n,m,f,err);require(valid,("CPU "+std::to_string(g)+"/"+std::to_string(d)+": "+err).c_str());
        const auto L=native_expert_layout(g,d,n,m);
        require(L.gu_row==f.gu_row && L.d_row==f.d_row && L.bytes==f.bytes,"layout mismatch");
        pairs.emplace_back(g,d);
    }
    printf("%d CPU/CUDA layout pairs\n",int(pairs.size()));
    require(pairs.size() >= (m == 512 ? 841 : 464),"build is missing expert layouts");
    require(native_expert_supported(21,12,n,m)==(m%256==0),"Q4_K block alignment");
    std::mt19937 r(42);
    // Integer Q8_1 activations with an exact unit scale, independent CPU references.
    std::vector<float> x(n);
    for(int i=0;i<n;++i) x[i]=float(i%32?int(r()%31)-15:127);
    Dev<float> dx(n),dy(n*rows);
    Dev<unsigned char> act(n/32*36);
    dx.put(x.data(),n);
    quantize_q8_1_rows(dx.p,1,n,act.p,nullptr);
    for(int t:{19,39,41,7,21,23,10,11,12,13,8}) {
        printf("testing %d\n",t);
        const auto* info=q::type_info(t);
        std::vector<unsigned char> b(iq_row_bytes(t,n)*rows);
        for(auto& a:b) a=r()&255;
        for(size_t j=0;j<b.size();j+=info->bytes) {
            if(t==39) {b[j]=126+(r()%3);continue;}
            size_t v=j+((t==10||t==11)?info->bytes-(t==10?4:2):0);
            b[v]=0;b[v+1]=0x38;
            if(t==7||t==10||t==12||t==13){b[v+2]=0;b[v+3]=0x34;}
        }
        std::vector<float> cpu(n*rows),gpu(n*rows);
        Dev<unsigned char> w(b.size());
        w.put(b.data(),b.size());
        require(q::dequant_row(q::Type(t),b.data(),cpu.data(),n*rows),"CPU dequant");
        iq_dequant_f32(t,w.p,n*rows,dy.p,nullptr);
        dy.get(gpu.data(),gpu.size());
        require(cpu==gpu,"CPU/CUDA dequant");
        iq_mmvq(t,w.p,act.p,dy.p,n,rows,1,nullptr);
        dy.get(gpu.data(),rows);
        for(int i=0;i<rows;++i){
            double ref=0;
            for(int j=0;j<n;++j) ref+=cpu[i*n+j]*x[j];
            require(std::abs(ref-gpu[i])<=1e-5*std::max(1.,std::abs(ref)),"MMVQ mismatch");
        }
        printf("type %d dequant and MMVQ passed\n",t);
    }
    for(auto [g,d]:pairs){
        printf("group %d/%d\n",g,d);fflush(stdout);
        require(native_expert_supported(g,d,n,m),"missing pair");
        const auto L=native_expert_layout(g,d,n,m);
        Dev<unsigned char> weights(L.bytes),scratch(native_expert_scratch_bytes(1,m));
        std::vector<unsigned char> b(L.bytes,0);
        for(auto [type,lo,hi]: {std::tuple{g,size_t(0),L.down_off},std::tuple{d,L.down_off,L.down_off+L.d_row*n}}){
            const size_t stride=iq_row_bytes(type,type>=144?128:256)/(type>=144?1:256/q::type_info(type)->blck);
            require(stride && (hi-lo)%stride==0, "invalid stride");
            for(size_t i=lo;i<hi;i+=stride) {
                for(size_t k=0;k<stride;++k)b[i+k]=1+(i+k)%7;
                if(type==39)b[i]=117;
                else if(type!=29){size_t j=i+((type==11||type==14)?stride-2:type==10?stride-4:0);b[j]=0;b[j+1]=0x14;}
            }
        }
        if(g==40 || d==40){
            const float scale[4]={1,1,1,0};
            std::memcpy(b.data()+L.tail_off,scale,sizeof(scale));
        }
        weights.put(b.data(),b.size());
        unsigned long long ptr=(unsigned long long)weights.p;
        Dev<unsigned long long> gp(1);gp.put(&ptr,1);
        Dev<int> a(3);int arr[]={0,1,1};a.put(arr,3);
        check(cudaMemset(dy.p,0xff,n*sizeof(float)));
        native_expert_grouped(L,gp.p,a.p,a.p+2,a.p,a.p,1,1,act.p,scratch.p,dy.p,nullptr);
        std::vector<float> vals(n);dy.get(vals.data(),n);
        for(float val:vals)require(std::isfinite(val),"non-finite group result");
    }
    puts("PASS");
} catch (const std::exception& e) {fprintf(stderr,"%s\n",e.what());return 1;}
