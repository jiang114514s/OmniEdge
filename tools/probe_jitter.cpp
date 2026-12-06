// tools/probe_jitter.cpp —— 看 parallel_for 的耗时分布，不是均值
//
// 上一轮 probe_overhead 发现：4 线程下 min=0.55 ms 但 mean=1.66 ms，稳定 3 倍差。
// 均值稳定说明不是环境噪声，是代码里有"等固定时间"的东西。
//
// 本探针把手动分桶，看耗时集中在哪几个档位。若集中在 (0.55+k*0.05) ms，
// 就说明 cv_done_.wait_for(microseconds(50)) 的 50us 档位被反复吃满。
#include <cstdio>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cstdlib>

#include "omni/omni_thread_pool.h"
#include "omni/omni_ops.h"

using namespace omni;

static double now_ms() {
    using namespace std::chrono;
    return duration_cast<duration<double, std::milli>>(
               steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    const int64_t rows = argc > 1 ? std::atoll(argv[1]) : 4864;
    const int64_t cols = argc > 2 ? std::atoll(argv[2]) : 896;
    const int reps     = argc > 3 ? std::atoi(argv[3]) : 400;
    const int nt       = argc > 4 ? std::atoi(argv[4]) : 4;

    const int64_t nb = cols / kQK;
    std::vector<block_q4_0> w(static_cast<size_t>(rows * nb));
    for (auto& b : w) {
        for (int i = 0; i < 16; ++i) b.qs[i] = 0x88;
        b.d = static_cast<uint16_t>(0x3000);
    }
    std::vector<float> x(static_cast<size_t>(cols), 0.01f);
    std::vector<float> y(static_cast<size_t>(rows), 0.0f);

    ThreadPool pool(nt, false);
    auto one = [&]() {
        pool.parallel_for(rows, [&](int64_t begin, int64_t end) {
            for (int64_t r = begin; r < end; ++r) {
                y[static_cast<size_t>(r)] = vec_dot_q4_0(w.data() + r * nb, x.data(), cols);
            }
        });
    };
    for (int i = 0; i < 20; ++i) one();

    std::vector<double> t;
    t.reserve(static_cast<size_t>(reps));
    for (int i = 0; i < reps; ++i) {
        const double a = now_ms();
        one();
        t.push_back(now_ms() - a);
    }
    std::sort(t.begin(), t.end());

    auto pct = [&](double p) { return t[static_cast<size_t>(p * (t.size() - 1))]; };
    std::printf("# threads=%d reps=%d  min=%.3f  p10=%.3f  p25=%.3f  p50=%.3f  p75=%.3f  p90=%.3f  p99=%.3f  max=%.3f ms\n",
                nt, reps, t.front(), pct(0.10), pct(0.25), pct(0.50),
                pct(0.75), pct(0.90), pct(0.99), t.back());

    // 直方图：以 50us 为桶宽，正好对齐 cv_done_.wait_for 的档位
    const double bw = 0.05;
    const int NB = 40;
    int hist[NB] = {0};
    for (double v : t) {
        int k = static_cast<int>(v / bw);
        if (k < 0) k = 0;
        if (k >= NB) k = NB - 1;
        ++hist[k];
    }
    std::printf("## histogram (bucket = 50us, i.e. the cv_done_ wait_for granularity)\n");
    for (int k = 0; k < NB; ++k) {
        if (!hist[k]) continue;
        std::printf("  %6.2f-%6.2f ms : %5d  %5.1f%%  %s\n",
                    k * bw, (k + 1) * bw, hist[k],
                    100.0 * hist[k] / reps,
                    std::string(static_cast<size_t>(hist[k] * 60 / reps + 1), '#').c_str());
    }
    return 0;
}
