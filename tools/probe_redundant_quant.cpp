// tools/probe_redundant_quant.cpp
//
// 假设：layer_forward_batch 在 T=1 时，对同一份输入 x 重复量化。
//
// 依据（omni_graph.cpp matmul_group 的注释）：
//   "一次量化、全部输出行共享：q/k/v 三块 + gate/up 两块各自是一次 matmul_group，
//    所以每个 token 只量化 2 次（hidden 一份给 qkv，一份给 ffn）。"
//
// 而 layer_forward_batch 调 matmul_batch 3 次（Q/K/V）+ 2 次（gate/up）+ 1 次（down）
// + 1 次（attn O），每次内部都各做一次 quantize_row_q8_0_sums。
// T=1 时就是 7 次量化，其中 Q/K/V 那 3 次输入完全相同（都是 bxn_）。
//
// 这个探针直接量 quantize_row_q8_0_sums 本身耗时，再乘 24 层，
// 看它能不能解释掉那 20 ms 的差距。
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "omni/omni_ops.h"

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    const int hidden = (argc > 1) ? std::atoi(argv[1]) : 896;
    const int ffn = (argc > 2) ? std::atoi(argv[2]) : 4864;
    const int reps = (argc > 3) ? std::atoi(argv[3]) : 2000;

    std::vector<float> x(static_cast<size_t>(ffn));
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.01f * static_cast<float>(i));

    const int64_t nb_h = hidden / omni::kQK;
    const int64_t nb_f = ffn / omni::kQK;
    std::vector<omni::block_q8_0> q8(static_cast<size_t>(std::max(nb_h, nb_f)));
    std::vector<int32_t> qs(static_cast<size_t>(std::max(nb_h, nb_f)));

    auto bench = [&](int64_t cols, int64_t nb, const char* name) {
        std::vector<double> t;
        for (int r = 0; r < reps; ++r) {
            const double t0 = now_ms();
            omni::quantize_row_q8_0_sums(x.data(), q8.data(), qs.data(), cols);
            t.push_back(now_ms() - t0);
        }
        std::sort(t.begin(), t.end());
        const double us = t.front() * 1000.0;
        std::printf("  %-18s cols=%5lld  nb=%4lld  min %8.3f us\n",
                    name, static_cast<long long>(cols), static_cast<long long>(nb), us);
        (void)nb;
        return us;
    };

    std::printf("\n=== quantize_row_q8_0_sums 单次耗时（min of %d）===\n", reps);
    const double uh = bench(hidden, nb_h, "hidden=896");
    const double uf = bench(ffn, nb_f, "ffn=4864");

    // 每层实际量化次数（T=1）：
    //   QKV: matmul_batch × 3，每次都对 bxn_(hidden) 量化  -> 3 × uh（其中 2 次完全冗余）
    //   AttnO: matmul_batch × 1，对 attn(Q=896) 量化       -> 1 × uh
    //   gate/up: matmul_batch × 2，对 bxn_(hidden) 量化    -> 2 × uh（其中 1 次冗余）
    //   down: matmul_batch × 1，对 bg_(ffn) 量化           -> 1 × uf
    const double per_layer_us = 6 * uh + 1 * uf;
    const double redundant_us = 2 * uh + 1 * uh;   // QKV 冗余 2 次 + gate/up 冗余 1 次
    const int layers = 24;

    std::printf("\n=== 外推到 24 层 ===\n");
    std::printf("  每层量化总耗时      %8.3f us\n", per_layer_us);
    std::printf("  其中冗余部分        %8.3f us  (3 次对相同输入重复量化)\n", redundant_us);
    std::printf("  24 层总冗余         %8.3f us = %.3f ms\n",
                redundant_us * layers, redundant_us * layers / 1000.0);
    std::printf("\n  对比：实测 prefill(T=1) 比 decode 慢 20 ms 量级\n");
    std::printf("  若这里的冗余只值 %.3f ms，说明量化不是主因，要继续找。\n",
                redundant_us * layers / 1000.0);
    return 0;
}
