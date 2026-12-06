// tools/probe_scaling.cpp —— 为什么 Q4_0 GEMV 多线程只有 1.1x，而纯流式有 9x
//
// 已知矛盾：
//   probe_bw.cpp      纯流式读 2x256MB，8 线程 9.19x
//   probe_chunk.cpp   Q4_0 GEMV 4864x896，手工 std::thread，4 线程 1.16x
//   probe_overhead    同形状经线程池，4 线程 1.17x
//
// 差别在哪？候选：
//   H1 共享只读 x（896 float = 3.5KB）被所有线程反复读 -> 缓存/总线争用
//   H2 Q4_0 内核自身是每核发射上限，多核无收益（单核已饱和）
//   H3 数据量太小（2.45MB），线程启动/退出开销占比大
//
// 检验 H1：把 x 复制成"每线程一份"再跑。若加速比上升 -> 是共享读的问题。
// 检验 H3：把 rows 放大 16 倍（39MB），若加速比上升 -> 是小数据量的问题。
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

// shared_x = true 时所有线程读同一份 x；false 时每线程读自己的副本
// tiles_per_thread > 1 时，线程按"交错块"领活（模拟细粒度认领）
static double run_once(int64_t rows, int64_t cols, int nt, bool shared_x, int reps) {
    const int64_t nb = cols / kQK;
    std::vector<block_q4_0> w(static_cast<size_t>(rows * nb));
    for (auto& b : w) {
        for (int i = 0; i < 16; ++i) b.qs[i] = 0x88;
        b.d = static_cast<uint16_t>(0x3000);
    }
    const int copies = shared_x ? 1 : nt;
    std::vector<std::vector<float>> xs(static_cast<size_t>(copies),
                                       std::vector<float>(static_cast<size_t>(cols), 0.01f));
    std::vector<float> y(static_cast<size_t>(rows), 0.0f);

    auto work = [&](int idx) {
        const float* xp = xs[static_cast<size_t>(shared_x ? 0 : idx)].data();
        const int64_t per = (rows + nt - 1) / nt;
        const int64_t b0 = std::min(rows, per * idx);
        const int64_t b1 = std::min(rows, b0 + per);
        for (int64_t r = b0; r < b1; ++r) {
            y[static_cast<size_t>(r)] = vec_dot_q4_0(w.data() + r * nb, xp, cols);
        }
    };
    auto once = [&]() {
        std::vector<std::thread> th;
        for (int i = 1; i < nt; ++i) th.emplace_back(work, i);
        work(0);
        for (auto& t : th) t.join();
    };

    for (int i = 0; i < 10; ++i) once();
    double best = 1e18;
    for (int i = 0; i < reps; ++i) {
        const double a = now_ms();
        once();
        const double dt = now_ms() - a;
        if (dt < best) best = dt;
    }
    return best;
}

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 50;
    const int64_t cols = 896;

    std::printf("# Q4_0 GEMV scaling: shared-x vs per-thread-x, small vs large rows\n");
    std::printf("%-10s %-12s %8s %10s %10s %9s\n",
                "rows", "x-mode", "threads", "min(ms)", "MB", "speedup");

    for (int64_t mult : {1, 16}) {
        const int64_t rows = 4864 * mult;
        const double mb = (double)(rows * (cols / kQK) * 18) / 1e6;
        for (int mode = 0; mode < 2; ++mode) {
            const bool shared = (mode == 0);
            double base = 0.0;
            char label[64];
            std::snprintf(label, sizeof(label), "%lld", (long long)rows);
            for (int nt : {1, 2, 4, 8}) {
                const double t = run_once(rows, cols, nt, shared, reps);
                if (nt == 1) base = t;
                std::printf("%-10s %-12s %8d %10.3f %10.1f %8.2fx\n",
                            label, shared ? "shared" : "per-thread", nt, t, mb, base / t);
            }
        }
    }
    return 0;
}
