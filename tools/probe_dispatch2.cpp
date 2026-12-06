// tools/probe_dispatch2.cpp —— 验证"连续派发导致唤醒延迟累积"这个假设
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include "omni/omni_thread_pool.h"
using namespace omni;
static double now_us(){using C=std::chrono::steady_clock;
  return std::chrono::duration<double,std::micro>(C::now().time_since_epoch()).count();}
static void stat(const char* tag,int64_t blocks,std::vector<double> v){
  std::sort(v.begin(),v.end());
  std::printf("{\"tag\":\"%s\",\"blocks\":%lld,\"min\":%.2f,\"p25\":%.2f,"
              "\"med\":%.2f,\"p75\":%.2f,\"max\":%.2f}\n",tag,(long long)blocks,
              v.front(),v[v.size()/4],v[v.size()/2],v[v.size()*3/4],v.back());
}
int main(int argc,char** argv){
  const int rounds = argc>1?std::atoi(argv[1]):41;
  ThreadPool pool(8,false);
  pool.set_serial_shortcut(true);
  // A: 连续 41 次，中间不睡
  {std::vector<double> t;
   for(int r=0;r<rounds;++r){const double t0=now_us();
     pool.parallel_for(32,[](int64_t,int64_t){}); t.push_back(now_us()-t0);}
   stat("A_burst_no_sleep",32,t);}
  // B: 连续 41 次，每次之间睡 2ms（让 worker 回到条件变量上）
  {std::vector<double> t;
   for(int r=0;r<rounds;++r){const double t0=now_us();
     pool.parallel_for(32,[](int64_t,int64_t){}); t.push_back(now_us()-t0);
     std::this_thread::sleep_for(std::chrono::milliseconds(2));}
   stat("B_burst_with_sleep",32,t);}
  // C: 睡眠后再测（worker 已入睡）
  {std::this_thread::sleep_for(std::chrono::milliseconds(50));
   std::vector<double> t;
   for(int r=0;r<rounds;++r){const double t0=now_us();
     pool.parallel_for(32,[](int64_t,int64_t){}); t.push_back(now_us()-t0);}
   stat("C_after_50ms_sleep",32,t);}
  // D: 大任务让 worker 保持热（模拟真实 decode 连续派发）
  {std::vector<double> t;
   for(int r=0;r<rounds;++r){
     pool.parallel_for(4096,[](int64_t b,int64_t e){volatile double a=0;
       for(int64_t i=b;i<e;++i) for(int k=0;k<32;++k) a+=k*1e-9; (void)a;});
     const double t0=now_us();
     pool.parallel_for(32,[](int64_t,int64_t){}); t.push_back(now_us()-t0);}
   stat("D_after_hot_dispatch",32,t);}
  return 0;
}
