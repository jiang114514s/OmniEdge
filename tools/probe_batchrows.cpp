// tools/probe_batchrows.cpp —— matmul_q4_0_q8 的"每批行数"扫描（查表之后重新标定）
//
// 背景：matmul_group 里的注释写着"分发粒度 4 行一组"，理由是
//   "单行时每块两次 fp16→f32 的转换占了三分之一的时间"（实测 0.87 vs 0.71 ms）。
//
// 但那两次 fp16→f32 已经在 v0.11.0-dev.9 换成查表了（§9.17，实测内核 -15%~-24%）。
// 也就是说，**当初选 4 行的那个理由已经被削掉了一大半**。
//
// 本探针重新标定：在查表版内核下，每批 1/2/4/8/16 行哪个最快。
#include <cstdio>
#include <chrono>
#include <vector>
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
    // 激活量化成 Q8_0（matmul_q4_0_q8 的输入形式）
    std::vector<block_q8_0> xq(static_cast<size_t>(nb));
    std::vector<int32_t> xs(static_cast<size_t>(nb));
    std::vector<float> x(static_cast<size_t>(cols));
    for (int64_t i = 0; i < cols; ++i) x[static_cast<size_t>(i)] = 0.01f;
    quantize_row_q8_0_sums(x.data(), xq.data(), xs.data(), cols);

    std::vector<float> y(static_cast<size_t>(rows), 0.0f);
    std::printf("# matmul_q4_0_q8 rows=%lld cols=%lld (LUT kernel)\n",
                (long long)rows, (long long)cols);
    std::printf("%8s %12s %10s %12s\n", "batch", "min(ms)", "GB/s", "vs_batch4");

    double base = 0.0;
    for (int batch : {1, 2, 4, 8, 16, 32}) {
        auto one = [&]() {
            for (int64_t r = 0; r < rows; r += batch) {
                const int64_t n = std::min<int64_t>(batch, rows - r);
                matmul_q4_0_q8(w.data() + r * nb, n, cols, xq.data(), xs.data(), y.data() + r);
            }
        };
        for (int i = 0; i < 10; ++i) one();
        double best = 1e18;
        for (int i = 0; i < reps; ++i) {
            const double a = now_ms();
            one();
            const double dt = now_ms() - a;
            if (dt < best) best = dt;
        }
        if (batch == 4) base = best;
        const double bytes = (double)(rows * nb * (int64_t)sizeof(block_q4_0));
        std::printf("%8d %12.3f %10.2f %11.2fx\n",
                    batch, best, bytes / (best * 1e6), base > 0 ? base / best : 0.0);
    }
    return 0;
}
