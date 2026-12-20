#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <cstdio>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <random>
#include <algorithm>
#include <chrono>
#include <fstream>

static void require(bool c) { if(!c){fprintf(stderr,"FAILED\n");exit(2);} }
int main(int argc, char **argv) {
 if(argc<7 || (argc-3)%4)return 1;
 auto dev = ggml_backend_cuda_init(0);
 require(dev!=nullptr);
 std::ifstream fp(argv[1],std::ios::binary);
 require(fp.good());
 FILE *out=fopen(argv[2],"wb");require(out!=nullptr);
 std::mt19937 rng(432);
 for(int a=3;a<argc;a+=4) {
   int k=atoi(argv[a]),m=atoi(argv[a+1]);
   const char * name=argv[a+2];
   size_t bytes=(size_t)k*m/256*74;
   std::vector<unsigned char> w(bytes),readback(bytes);
   fp.seekg(std::strtoll(argv[a+3],nullptr,10));
   require(bool(fp.read((char *)w.data(),bytes)));
   for(int col:{1,2,3,4,5,6,7,8,9,12,16,32,64,127,128}) {
    auto ctx=ggml_init({4<<20,nullptr,true});
    auto weight=ggml_new_tensor_2d(ctx,GGML_TYPE_IQ2_XS,k,m);
    ggml_set_name(weight,name);
    auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,col);
    auto z=ggml_mul_mat(ctx,weight,x);
    auto graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,z);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,dev);
    require(buf!=nullptr);
    std::vector<float> input(k*col), y(m*col);
    for(auto &f:input)f=(int(rng()%4001)-2000)/1300.f;
    ggml_backend_tensor_set(weight,w.data(),0,bytes);
    if (col==1) {
     ggml_backend_tensor_get(weight,readback.data(),0,bytes);
     require(memcmp(w.data(),readback.data(),bytes)==0);
    }
    ggml_backend_tensor_set(x,input.data(),0,input.size()*4);
    for(int j=0;j<3;++j) require(ggml_backend_graph_compute(dev,graph)==GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(z,y.data(),0,y.size()*4);
    for(float f:y) require(std::isfinite(f));
    require(fwrite(y.data(),4,y.size(),out)==y.size());
    std::vector<double> times;
    for(int r=0;r<5;r++) {
     auto t=std::chrono::steady_clock::now();
     for(int j=0;j<12;++j)require(ggml_backend_graph_compute_async(dev,graph)==GGML_STATUS_SUCCESS);
     ggml_backend_synchronize(dev);
     times.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count()/12);
    }
    std::sort(times.begin(),times.end());
    printf("%s %d %d %.2f\n",name,col,weight->extra!=nullptr,times[2]);fflush(stdout);
    ggml_backend_buffer_free(buf); ggml_free(ctx);
   }
 }
 fclose(out);ggml_backend_free(dev);
}
