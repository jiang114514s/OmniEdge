// tools/bench_shapes.cpp
// -----------------------------------------------------------------------------
// 纯内核级微基准：不经 runner、不读模型，直接对指定形状比三种内核：
//   float1row = vec_dot_q4_0        逐行单行点积（引擎 decode 实际走的路径）
//   int4row   = matmul_q4_0_q8      整数点积 4 行一批（OMNI_INT_DOT=1 时走这条）
//   float8row = matmul_q4_0         浮点 8 行一批
//
// 为什么单独一个工具：docs/benchmark.md §7.2 的逐形状表就是它跑出来的，
// 而 omni_cli kernel-bench 为了不占内存把行数封顶在 8192，跑不到 151936 行那种超宽形状。
//
// 编译：
//   g++ -std=c++17 -O2 -mavx2 -mfma -ffp-contract=off -Icore_engine/include \
//       tools/bench_shapes.cpp core_engine/src/omni_ops.cpp core_engine/src/omni_types.cpp -o bench_shapes
//   ./bench_shapes
// -----------------------------------------------------------------------------
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "omni/omni_ops.h"

using namespace omni;   // NOLINT

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

int main() {
    const int64_t shapes[][2] = {{896, 896}, {128, 896}, {4864, 896}, {896, 4864}, {896, 151936}};
    std::printf("%-8s %-8s %11s %11s %11s  %8s %8s\n", "rows", "cols", "float1row", "int4row",
                "float8row", "int/1row", "int/8row");
    for (const auto& s : shapes) {
        const int64_t rows = s[0], cols = s[1], nb = cols / kQK;
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> U(-1.f, 1.f);
        std::vector<float> x(static_cast<size_t>(cols));
        for (auto& v : x) v = U(rng);
        std::vector<block_q4_0> w(static_cast<size_t>(rows * nb));
        for (auto& b : w) {
            b.d = fp32_to_fp16(0.01f);
            for (int j = 0; j < 16; ++j) b.qs[j] = static_cast<uint8_t>(rng() & 0xFF);
        }
        std::vector<block_q8_0> xq(static_cast<size_t>(nb));
        std::vector<int32_t> xs(static_cast<size_t>(nb));
        quantize_row_q8_0_sums(x.data(), xq.data(), xs.data(), cols);
        std::vector<float> y(static_cast<size_t>(rows));

        double bf = 1e18, bi = 1e18, b8 = 1e18;
        for (int rep = 0; rep < 5; ++rep) {
            const double t0 = now_ms();
            for (int64_t r = 0; r < rows; ++r) y[static_cast<size_t>(r)] = vec_dot_q4_0(&w[r * nb], x.data(), cols);
            const double t1 = now_ms();
            matmul_q4_0_q8(w.data(), rows, cols, xq.data(), xs.data(), y.data());
            const double t2 = now_ms();
            matmul_q4_0(w.data(), rows, cols, x.data(), y.data());
            const double t3 = now_ms();
            bf = std::min(bf, t1 - t0);
            bi = std::min(bi, t2 - t1);
            b8 = std::min(b8, t3 - t2);
        }
        std::printf("%-8lld %-8lld %9.2f ms %9.2f ms %9.2f ms  %+7.0f%% %+7.0f%%\n",
                    (long long)rows, (long long)cols, bf, bi, b8,
                    (bi / bf - 1.0) * 100.0, (bi / b8 - 1.0) * 100.0);
    }
    std::printf("\n说明：负值 = 整数路径更快。x86 AVX2 上 cols=896 的投影普遍偏正（整数不划算），\n"
                "      只有内存带宽受限的超宽行才明显为负。详见 docs/benchmark.md §7。\n");
    return 0;
}
