// tools/probe_serial.cpp —— 证明/否证"串行短路吃掉了并行收益"
//
// 假设 H1：parallel_for 在 4864 行这种规模上被串行短路（serial_mode_），
//           于是 4 线程和 1 线程一样快。
// 检验：比较默认 vs 强制并行（set_serial_shortcut(true) 关闭短路），
//       看 4 线程耗时是否显著下降。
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

int run(int nt, bool force_parallel, int64_t rows, int64_t cols, int reps,
        const std::vector<block_q4_0>& w, const std::vector<float>& x,
        std::vector<float>& y) {
    const int64_t nb = cols / kQK;
    ThreadPool pool(nt, false);
    pool.set_serial_shortcut(force_parallel);
    auto one = [&]() {
        pool.parallel_for(rows, [&](int64_t begin, int64_t end) {
            for (int64_t r = begin; r < end; ++r) {
                y[static_cast<size_t>(r)] = vec_dot_q4_0(w.data() + r * nb, x.data(), cols);
            }
        });
    };
    for (int i = 0; i < 30; ++i) one();
    double best = 1e18;
    for (int i = 0; i < reps; ++i) {
        const double a = now_ms();
        one();
        const double dt = now_ms() - a;
        if (dt < best) best = dt;
    }
    std::printf("  threads=%d  shortcut=%s  min=%.3f ms  serial_hits=%llu\n",
                nt, force_parallel ? "OFF(force parallel)" : "ON(default)",
                best, (unsigned long long)pool.serial_hits());
    return 0;
}

int main(int argc, char** argv) {
    const int64_t rows = argc > 1 ? std::atoll(argv[1]) : 4864;
    const int64_t cols = argc > 2 ? std::atoll(argv[2]) : 896;
    const int reps     = argc > 3 ? std::atoi(argv[3]) : 300;

    const int64_t nb = cols / kQK;
    std::vector<block_q4_0> w(static_cast<size_t>(rows * nb));
    for (auto& b : w) {
        for (int i = 0; i < 16; ++i) b.qs[i] = 0x88;
        b.d = static_cast<uint16_t>(0x3000);
    }
    std::vector<float> x(static_cast<size_t>(cols), 0.01f);
    std::vector<float> y(static_cast<size_t>(rows), 0.0f);

    std::printf("# rows=%lld cols=%lld  (ffn_gate/up shape)\n", (long long)rows, (long long)cols);
    std::printf("## default (serial shortcut allowed)\n");
    for (int nt : {1, 2, 4, 8}) run(nt, false, rows, cols, reps, w, x, y);
    std::printf("## forced parallel (serial shortcut disabled)\n");
    for (int nt : {1, 2, 4, 8}) run(nt, true, rows, cols, reps, w, x, y);
    return 0;
}
