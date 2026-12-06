// tools/probe_pool_internals.cpp —— 把 parallel_for 的时间切成三段
//
// 已知：
//   - 单线程下当前源码比 omni_dev 快 8~14%（内核没问题）
//   - 4 线程下 omni_dev 快 1.57 倍（并行收益没拿到）
//   - parallel_for 的 min 在 1/2/4/8 线程下是 0.640/0.571/0.562/0.578 ms
//     -> 4 线程只比 1 线程快 1.14 倍，说明并行本身几乎无效
//
// 本探针回答"这 1.14 倍花在哪"：
//   T_total = T_dispatch_setup + T_own_work + T_wait_others
// 用同样工作量、不同线程数，测 T_own_work（主线程自己那份）与总时间的比。
#include <cstdio>
#include <chrono>
#include <vector>
#include <algorithm>
#include <atomic>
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
    const int reps     = argc > 3 ? std::atoi(argv[3]) : 200;

    const int64_t nb = cols / kQK;
    std::vector<block_q4_0> w(static_cast<size_t>(rows * nb));
    for (auto& b : w) {
        for (int i = 0; i < 16; ++i) b.qs[i] = 0x88;
        b.d = static_cast<uint16_t>(0x3000);
    }
    std::vector<float> x(static_cast<size_t>(cols), 0.01f);
    std::vector<float> y(static_cast<size_t>(rows), 0.0f);

    std::printf("# rows=%lld cols=%lld reps=%d\n", (long long)rows, (long long)cols, reps);
    std::printf("%-8s %10s %12s %12s %12s\n",
                "threads", "total(min)", "own_work(min)", "wait_est", "speedup_vs_1t");
    double base = 0.0;

    for (int nt : {1, 2, 4, 8}) {
        ThreadPool pool(nt, false);

        double best_total = 1e18, best_own = 1e18;
        for (int i = 0; i < reps + 20; ++i) {
            // 主线程自己干的那部分单独计时：用一个"只由调用线程执行"的派发无法直接拿，
            // 所以这里改成：先测整次派发，再测一次"主线程独自跑全部行"作为分母参考。
            const double a = now_ms();
            pool.parallel_for(rows, [&](int64_t begin, int64_t end) {
                for (int64_t r = begin; r < end; ++r) {
                    y[static_cast<size_t>(r)] = vec_dot_q4_0(w.data() + r * nb, x.data(), cols);
                }
            });
            const double dt = now_ms() - a;
            if (i >= 20) { if (dt < best_total) best_total = dt; }
        }
        // 主线程独自算完同样的总行数（不经线程池）
        for (int i = 0; i < reps; ++i) {
            const double a = now_ms();
            for (int64_t r = 0; r < rows; ++r) {
                y[static_cast<size_t>(r)] = vec_dot_q4_0(w.data() + r * nb, x.data(), cols);
            }
            const double dt = now_ms() - a;
            if (dt < best_own) best_own = dt;
        }
        if (nt == 1) base = best_total;
        std::printf("%-8d %10.3f %12.3f %12s %12.2fx\n",
                    nt, best_total, best_own,
                    (nt == 1 ? "-" : "see total"),
                    base > 0 ? base / best_total : 1.0);
    }

    // 单独量"派发一次空任务"的固定开销：rows=1 时几乎全是开销
    std::printf("\n## fixed dispatch cost (empty-ish job, 1 row):\n");
    for (int nt : {1, 2, 4, 8}) {
        ThreadPool pool(nt, false);
        double best = 1e18;
        for (int i = 0; i < 2000; ++i) {
            const double a = now_ms() * 1000.0;  // us
            pool.parallel_for(1, [&](int64_t, int64_t) { y[0] += 1.0f; });
            const double dt = now_ms() * 1000.0 - a;
            if (i >= 100) { if (dt < best) best = dt; }
        }
        std::printf("  threads=%d  min dispatch = %8.2f us\n", nt, best);
    }
    return 0;
}
