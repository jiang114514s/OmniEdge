// tools/probe_batch.py 的 C++ 版：probe_merge.cpp
//
// §9.19 的结论：2.45 MB 单层在缓存内 -> 多线程 0.88x（负收益）；
// 39 MB 超出缓存 -> 多线程 2.64~3.33x（真并行）。
//
// 于是有一个直接的推论可以验证：
//   **把 24 层的 ffn_gate 权重当成一个 24*2.45 = 58.8 MB 的大矩阵来算，
//     同样的多线程就应该拿到 2~3x。**
//
// 这个探针就是验证这个推论。如果成立，decode 的正确改法不是"逐层并行"，
// 而是"跨层合并成大批量再并行"（需要改调用结构，但机制上可行）。
//
// 注意：本探针只量**内存访问模式**，不做真实的分层累加 ——
// 目的是验证"数据规模 -> 并行收益"这条因果，不是算出一个能用的结果。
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

struct Mat {
    int64_t rows, cols, nb;
    std::vector<block_q4_0> w;
    Mat(int64_t r, int64_t c) : rows(r), cols(c), nb(c / kQK),
                                w(static_cast<size_t>(r * (c / kQK))) {
        for (auto& b : w) {
            for (int i = 0; i < 16; ++i) b.qs[i] = 0x88;
            b.d = static_cast<uint16_t>(0x3000);
        }
    }
};

// 把 n_layers 个同形状矩阵看作一个整体，用 nt 个线程去算
static double run_merged(const std::vector<Mat*>& mats, int nt, int reps) {
    const int64_t total_rows = [&] {
        int64_t t = 0;
        for (auto* m : mats) t += m->rows;
        return t;
    }();
    std::vector<float> x(896, 0.01f);
    std::vector<float> y(static_cast<size_t>(total_rows), 0.0f);

    auto work = [&](int idx) {
        const int64_t per = (total_rows + nt - 1) / nt;
        int64_t b0 = std::min(total_rows, per * idx);
        const int64_t b1 = std::min(total_rows, b0 + per);
        int64_t cur = 0;
        for (auto* m : mats) {
            const int64_t m_end = cur + m->rows;
            const int64_t lo = std::max(b0, cur);
            const int64_t hi = std::min(b1, m_end);
            for (int64_t r = lo; r < hi; ++r) {
                y[static_cast<size_t>(r)] =
                    vec_dot_q4_0(m->w.data() + (r - cur) * m->nb, x.data(), m->cols);
            }
            cur = m_end;
        }
    };
    auto once = [&]() {
        std::vector<std::thread> th;
        for (int i = 1; i < nt; ++i) th.emplace_back(work, i);
        work(0);
        for (auto& t : th) t.join();
    };
    for (int i = 0; i < 5; ++i) once();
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
    const int reps = argc > 1 ? std::atoi(argv[1]) : 30;
    std::printf("# 每层 ffn_gate 4864x896 (2.45 MB) vs 24 层合并 (58.8 MB)\n");
    std::printf("%-14s %8s %8s %10s %12s %9s\n",
                "config", "layers", "MB", "threads", "min(ms)", "speedup");

    for (int L : {1, 6, 24}) {
        std::vector<Mat*> mats;
        std::vector<Mat> owned;
        owned.reserve(static_cast<size_t>(L));
        for (int i = 0; i < L; ++i) owned.emplace_back(4864, 896);
        for (auto& m : owned) mats.push_back(&m);
        const double mb = (double)(4864 * (896 / kQK) * 18 * L) / 1e6;

        double base = 0.0;
        for (int nt : {1, 2, 4, 8}) {
            const double t = run_merged(mats, nt, reps);
            if (nt == 1) base = t;
            std::printf("%-14s %8d %8.1f %10d %12.3f %8.2fx\n",
                        "ffn_gate", L, mb, nt, t, base / t);
        }
        std::printf("\n");
    }
    return 0;
}
