// tools/probe_chunk.cpp —— 块粒度扫描：并行收益到底被什么吃掉
//
// 已否证的假设：
//   - 派发固定开销：实测 0.00~0.10 us，可忽略
//   - 串行短路：serial_hits=0，强制并行也不变快
//   - 自旋：默认关，开了更慢（-39%）
//
// 剩下的事实：4864 行 × 896 列，1 线程 0.645 ms，4 线程 0.550 ms -> 只有 1.17x。
//
// 本探针直接改 parallel_for 的块数（通过 n_threads 与行数的组合），
// 分离"每线程连续大块" vs "很多交叉小块" 两种形态。
// 做法：不经过 ThreadPool，手工用 std::thread 起 N 个线程，每线程吃一段连续大块。
#include <cstdio>
#include <chrono>
#include <vector>
#include <thread>
#include <algorithm>
#include <cstdlib>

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

    std::printf("# rows=%lld cols=%lld  weights=%.2f MB\n",
                (long long)rows, (long long)cols,
                (double)(rows * nb * (int64_t)sizeof(block_q4_0)) / 1e6);
    std::printf("%-8s %12s %10s %10s\n", "threads", "min(ms)", "GB/s", "speedup");

    double base = 0.0;
    for (int nt : {1, 2, 4, 8}) {
        // 每线程吃**一整段连续行**（不做细粒度认领），这是最有利于带宽的切法
        std::vector<std::thread> th;
        auto work = [&](int idx) {
            const int64_t per = (rows + nt - 1) / nt;
            const int64_t b0 = std::min(rows, per * idx);
            const int64_t b1 = std::min(rows, b0 + per);
            for (int64_t r = b0; r < b1; ++r) {
                y[static_cast<size_t>(r)] = vec_dot_q4_0(w.data() + r * nb, x.data(), cols);
            }
        };
        auto one = [&]() {
            th.clear();
            for (int i = 1; i < nt; ++i) th.emplace_back(work, i);
            work(0);
            for (auto& t : th) t.join();
        };
        for (int i = 0; i < 20; ++i) one();
        double best = 1e18;
        for (int i = 0; i < reps; ++i) {
            const double a = now_ms();
            one();
            const double dt = now_ms() - a;
            if (dt < best) best = dt;
        }
        const double bytes = (double)(rows * nb * (int64_t)sizeof(block_q4_0));
        if (nt == 1) base = best;
        std::printf("%-8d %12.3f %10.2f %9.2fx\n",
                    nt, best, bytes / (best * 1e6), base / best);
    }
    return 0;
}
