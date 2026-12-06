// tools/probe_dispatch.cpp  —— 派发固定成本拆解（诊断专用，不进闸门）
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include "omni/omni_thread_pool.h"
using namespace omni;

static double now_us() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(C::now().time_since_epoch()).count();
}
static double med(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
int main(int argc, char** argv) {
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 41;
    ThreadPool pool(8, false);
    const int64_t nt = pool.size();
    pool.set_serial_shortcut(true);   // 关掉短路，强制并行

    std::printf("{\"probe\":\"config\",\"threads\":%lld,\"rounds\":%d}\n", (long long)nt, rounds);

    // A) 空 lambda，改变块数（总工作量恒为 0）—— 直接测"每块固定成本"
    const char* names[] = {"8", "16", "32", "64", "128", "256", "512", "1024"};
    const int64_t blk[] = {8, 16, 32, 64, 128, 256, 512, 1024};
    for (int i = 0; i < 8; ++i) {
        std::vector<double> t;
        for (int r = 0; r < rounds; ++r) {
            const double t0 = now_us();
            pool.parallel_for(blk[i], [](int64_t, int64_t) {});
            t.push_back(now_us() - t0);
        }
        const double m = med(t);
        std::printf("{\"probe\":\"empty_blocks\",\"blocks\":%lld,\"median_us\":%.3f,"
                    "\"per_block_ns\":%.1f}\n",
                    (long long)blk[i], m, m * 1000.0 / (double)blk[i]);
    }

    // B) 单块派发（total = 1..8，全部小于 2*nt，会命中第一处小派发直通）
    for (int64_t total = 1; total <= 16; total *= 2) {
        std::vector<double> t;
        for (int r = 0; r < rounds; ++r) {
            const double t0 = now_us();
            pool.parallel_for(total, [](int64_t, int64_t) {});
            t.push_back(now_us() - t0);
        }
        std::printf("{\"probe\":\"tiny_total\",\"total\":%lld,\"median_us\":%.3f}\n",
                    (long long)total, med(t));
    }

    // C) 每块工作量扫描：块数固定 8（=线程数），每块做不同行数
    for (int64_t per = 1; per <= 4096; per *= 4) {
        std::vector<double> t;
        for (int r = 0; r < rounds; ++r) {
            const double t0 = now_us();
            pool.parallel_for(8, [per](int64_t, int64_t) {
                volatile double acc = 0.0;
                for (int64_t k = 0; k < per; ++k) acc += (double)k * 1e-9;
                (void)acc;
            });
            t.push_back(now_us() - t0);
        }
        std::printf("{\"probe\":\"work_per_block\",\"rows\":%lld,\"median_us\":%.3f}\n",
                    (long long)per, med(t));
    }

    // D) 单线程基线：同样的空 lambda 循环，不开线程池
    {
        std::vector<double> t;
        for (int r = 0; r < rounds; ++r) {
            const double t0 = now_us();
            volatile int acc = 0;
            for (int64_t b = 0; b < 1024; ++b) acc = acc + 1;
            t.push_back(now_us() - t0);
        }
        std::printf("{\"probe\":\"serial_1024_calls\",\"median_us\":%.3f}\n", med(t));
    }
    return 0;
}
