// tools/probe_rowcost.cpp —— lm_head 逐行调用到底把时间花在哪
//
// §9.18 的结论：vec_dot_q8_0 拆 4 链后内核快 6.6%~9.6%，
// 但端到端中位数 -0.2%。归因写的是"每行的固定开销没变"。
//
// 这一节要**证实**那个归因，并量出固定开销的具体数值。
// 做法：同一个 vec_dot_q8_0，改 n_cols（权重每行的 block 数 nb）。
// 总字节数 = rows * nb * 34，若耗时对 nb 近似线性 -> 算术主导；
// 若有明显截距 -> 那就是每行固定开销（函数调用 + 末尾横向归约）。
#include <cstdio>
#include <chrono>
#include <vector>
#include <cstdlib>
#include <cmath>

#include "omni/omni_ops.h"

using namespace omni;

static double now_ms() {
    using namespace std::chrono;
    return duration_cast<duration<double, std::milli>>(
               steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 5;

    // 固定总工作量：rows * nb 恒定 = 151936 * 28（真实 lm_head 的 block 总数）
    const int64_t total_blocks = 151936LL * 28LL;
    std::printf("# fixed total_blocks = %lld, sweep rows (nb = total/rows)\n",
                (long long)total_blocks);
    std::printf("%8s %8s %10s %12s %12s %14s\n",
                "rows", "cols", "nb", "min(ms)", "ns/block", "ns/row-overhead");

    // 用两个不同 rows 的结果做线性回归，求每行截距
    double x_rows[8]; double y_ms[8]; int n = 0;

    for (int64_t rows : {1024LL, 2048LL, 4864LL, 151936LL}) {
        const int64_t nb = total_blocks / rows;
        const int64_t cols = nb * kQK;
        std::vector<block_q8_0> w(static_cast<size_t>(rows * nb));
        for (auto& b : w) {
            for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<int8_t>((i % 7) - 3);
            b.d = static_cast<uint16_t>(0x2c00);
        }
        std::vector<float> x(static_cast<size_t>(cols), 0.01f);

        double best = 1e18;
        volatile float sink = 0.0f;
        for (int r = 0; r < reps; ++r) {
            const double t0 = now_ms();
            float acc = 0.0f;
            for (int64_t i = 0; i < rows; ++i) {
                acc += vec_dot_q8_0(w.data() + i * nb, x.data(), cols);
            }
            const double dt = now_ms() - t0;
            if (dt < best) best = dt;
            sink = acc;
        }
        const double ns_per_block = best * 1e6 / (double)(rows * nb);
        std::printf("%8lld %8lld %10lld %12.3f %12.3f\n",
                    (long long)rows, (long long)cols, (long long)nb, best, ns_per_block);
        if (n < 8) { x_rows[n] = (double)rows; y_ms[n] = best; ++n; }
    }

    // 线性拟合 y = a*rows + b  (a = 每行总成本, b 可解释为调度/预热)
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int i = 0; i < n; ++i) { sx += x_rows[i]; sy += y_ms[i]; sxx += x_rows[i]*x_rows[i]; sxy += x_rows[i]*y_ms[i]; }
    const double denom = n * sxx - sx * sx;
    const double a = (n * sxy - sx * sy) / denom;
    const double b = (sy - a * sx) / n;
    std::printf("\n  linear fit: y = %.6f ns/row * rows + %.3f ms\n", a * 1e6, b);
    std::printf("  => per-row cost = %.1f ns  (含函数调用 + 末尾 3 次 _mm_hadd_ps 横向归约)\n", a * 1e6);
    std::printf("  at rows=151936 that per-row cost totals %.2f ms\n", a * 151936.0);
    return 0;
}
