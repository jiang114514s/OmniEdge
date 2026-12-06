// tools/probe_overhead.cpp —— 量"派发开销 vs 有效工作"的比值
//
// 目的：找出 decode 慢 1.5 倍的真因。
//
// 已知（perf_probe，单线程 min-of-N）：
//   vec_dot_q4_0 跑 4864x896 只要 0.791 ms。
// 已知（omni_dev profile，4 线程）：
//   ffn_gate/up 一层一次 = 2.120 ms。
//
// 单线程内核比别人的 4 线程整层还快 2.7 倍 —— 那多出来的时间只能花在
// **调用它**的路上。这个探针就把"派发一次 + 干 r 行活"的总时间拆开：
// 固定 ROW 行，改线程数，看耗时怎么变。若线程数增加而总时间不降反升，
// 说明派发固定开销已经压过并行收益。
#include <cstdio>
#include <chrono>
#include <vector>
#include <cstdlib>

#include "omni/omni_thread_pool.h"
#include "omni/omni_ops.h"

using namespace omni;

static double now_ms() {
    using namespace std::chrono;
    return duration_cast<duration<double, std::milli>>(
               steady_clock::now().time_since_epoch()).count();
}

// 模拟引擎里最典型的派发形态：把 rows 行切成块，每块调一次 vec_dot_q4_0。
// 这正是 ffn_gate/up 的形态（4864 行 × 896 列）。
int main(int argc, char** argv) {
    const int64_t rows = argc > 1 ? std::atoll(argv[1]) : 4864;
    const int64_t cols = argc > 2 ? std::atoll(argv[2]) : 896;
    const int reps     = argc > 3 ? std::atoi(argv[3]) : 200;

    const int64_t nb = cols / kQK;
    std::vector<block_q4_0> w(static_cast<size_t>(rows * nb));
    // 造合法量化值：qs 填 0x88（两个半字节都=8，解出 0），d 用一个正常量级
    for (auto& b : w) {
        for (int i = 0; i < 16; ++i) b.qs[i] = 0x88;
        b.d = static_cast<uint16_t>(0x3000);  // 约 0.125
    }
    std::vector<float> x(static_cast<size_t>(cols), 0.01f);
    std::vector<float> y(static_cast<size_t>(rows), 0.0f);

    std::printf("# rows=%lld cols=%lld reps=%d  work=%lld bytes\n",
                (long long)rows, (long long)cols, reps,
                (long long)(rows * nb * (int64_t)sizeof(block_q4_0)));

    for (int nt : {1, 2, 4, 8}) {
        ThreadPool pool(nt, false);

        // 单次派发：把 rows 行按线程数切段，每段逐行 vec_dot_q4_0
        auto one = [&]() {
            pool.parallel_for(rows, [&](int64_t begin, int64_t end) {
                for (int64_t r = begin; r < end; ++r) {
                    y[static_cast<size_t>(r)] =
                        vec_dot_q4_0(w.data() + r * nb, x.data(), cols);
                }
            });
        };

        // 预热
        for (int i = 0; i < 5; ++i) one();

        double best = 1e18, sum = 0.0;
        for (int i = 0; i < reps; ++i) {
            const double t0 = now_ms();
            one();
            const double dt = now_ms() - t0;
            if (dt < best) best = dt;
            sum += dt;
        }
        const double mean = sum / reps;
        const double bytes = (double)(rows * nb * (int64_t)sizeof(block_q4_0));

        // 纯串行对照：完全不经过线程池
        double sbest = 1e18;
        for (int i = 0; i < reps; ++i) {
            const double t0 = now_ms();
            for (int64_t r = 0; r < rows; ++r) {
                y[static_cast<size_t>(r)] = vec_dot_q4_0(w.data() + r * nb, x.data(), cols);
            }
            const double dt = now_ms() - t0;
            if (dt < sbest) sbest = dt;
        }

        std::printf(
            "threads=%d  parallel min=%.3f ms mean=%.3f ms (%.2f GB/s)   "
            "raw-serial min=%.3f ms (%.2f GB/s)\n",
            nt, best, mean, bytes / (best * 1e6), sbest, bytes / (sbest * 1e6));
    }
    return 0;
}
