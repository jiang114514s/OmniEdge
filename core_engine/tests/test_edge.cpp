#include "omni/omni_graph.h"
#include "omni/omni_ops.h"
#include "omni/omni_accel.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cmath>
#include <stdexcept>
using namespace omni;
#define CHECK(x) do { if(!(x)){std::fprintf(stderr,"FAIL %d: %s %s\n",__LINE__,#x,err.c_str());return 1;} }while(0)
int main(int argc,char**argv){
 std::string err;
 for(int n:{1,2,4,5}){
  ThreadPool p(n,false);
  for(int spin:{0,20}){
   p.set_spin_us(spin);
   for(int rep=0;rep<200;++rep){
    int count=1+(rep*137)%1021;
    std::vector<std::atomic<int>> seen(count);
    for(auto& v:seen)v.store(0);
    p.parallel_for(count,[&](int64_t b,int64_t e){for(;b<e;++b) ++seen[b];});
    for(auto& v:seen) CHECK(v.load()==1);
   }
   bool caught=false;
   try { p.parallel_for(777,[](int64_t,int64_t){throw std::runtime_error("worker");}); }
   catch(const std::runtime_error&){caught=true;}
   CHECK(caught);
   std::atomic<int> total{0};p.parallel_for(999,[&](int64_t b,int64_t e){total+=int(e-b);}); CHECK(total==999);
  }
 }
 std::puts("pool 1600 dispatches + exception recovery PASS");
 if(argc<2)return 0;
 auto gpu=make_vulkan_backend(); CHECK(gpu && gpu->init(&err));
 const int R=130,C=896;
 std::vector<float> w(R*C),x(C),y(R),ref(R);
 for(int i=0;i<R*C;++i) w[i]=std::sin(i*0.379f)*0.09f;
 for(int i=0;i<C;++i)x[i]=std::cos(i*0.217f);
 std::vector<block_q4_0> a(R*C/32);std::vector<block_q8_0> b(R*C/32);
 quantize_row_q4_0(w.data(),a.data(),R*C); quantize_row_q8_0(w.data(),b.data(),R*C);
 for(bool q4:{true,false,true}){
  int h=-1;CHECK(gpu->import_weights(q4?(void*)a.data():(void*)b.data(),q4?a.size()*sizeof(a[0]):b.size()*sizeof(b[0]),&h,&err));
  for(int j=0;j<R;++j)ref[j]=q4?vec_dot_q4_0(a.data()+j*C/32,x.data(),C):vec_dot_q8_0(b.data()+j*C/32,x.data(),C);
  float mx=0;
  for(int t=0;t<24;++t){
   CHECK(gpu->matvec_async(h,q4?DType::Q4_0:DType::Q8_0,x.data(),y.data(),R,C,&err));CHECK(gpu->finish(&err));
   for(int i=0;i<R;++i){float d=std::fabs(ref[i]-y[i]);CHECK(std::isfinite(d));mx=std::max(mx,d);}
  }
  gpu->release_weights(h);std::printf("q%d 24 dispatches max_abs=%g\n",q4?4:8,mx);CHECK(mx<1e-4f);
 }
 Qwen2Runner cpu,mix;CHECK(cpu.load(argv[1],4,256,&err));CHECK(mix.load(argv[1],4,256,&err));CHECK(mix.enable_gpu(gpu.get(),&err));
 std::vector<float> u,v; float mx=0;int same=0;
 for(int i=0;i<32;++i){
  CHECK(cpu.decode(10+i,i,&u));CHECK(mix.decode(10+i,i,&v));CHECK(u.size()==v.size()&&!u.empty());
  for(size_t j=0;j<u.size();++j){float d=std::fabs(u[j]-v[j]);CHECK(std::isfinite(d));mx=std::max(mx,d);}
  if(std::max_element(u.begin(),u.end())-u.begin()==std::max_element(v.begin(),v.end())-v.begin())++same;
 }
 auto st=mix.hybrid_stats();CHECK(st&&st->gpu_calls==32&&!st->gpu_failures);
 std::printf("decode 32 x %zu max_abs=%g same_argmax=%d gpu_rows=%lld\n",u.size(),mx,same,(long long)st->gpu_rows);CHECK(mx<1e-4f&&same==32);
}
