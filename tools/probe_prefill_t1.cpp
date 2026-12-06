// tools/probe_prefill_t1.cpp
//
// 问题：prefill(T=1, start_pos=prefix) 比 decode(1 token) 慢 27.1%（28.7 ms）。
// 两者都走 24 层 + lm_head，理论上应该一样快。
//
// 已定位的差异（omni_graph.cpp）：
//   layer_forward       (decode)   L662: matmul_group(3 个 QKV 投影, 一次派发)
//   layer_forward_batch (prefill)  L184-186: matmul_batch × 3（各自派发）
//
// T=1 时 layer_forward_batch 仍然走完整批量路径：
//   每层 3 次 parallel_for 派发 + 3 次独立的 q8 量化 + 批量 kernel。
//
// 这个探针把 24 层的时间分段量出来，确认差距是否集中在 QKV 投影段。
// 做法：直接对比 prefill(T=1) 与 decode(1) 在**相同 KV 状态**下的耗时，
// 并给出两者的 per-layer 估计。
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "omni/omni_graph.h"

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: probe_prefill_t1 MODEL.omniex [prefix] [rounds]\n");
        return 2;
    }
    const int prefix = (argc > 2) ? std::atoi(argv[2]) : 128;
    const int rounds = (argc > 3) ? std::atoi(argv[3]) : 10;

    std::string err;
    omni::Qwen2Runner r;
    if (!r.load(argv[1], 4, 512, &err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    const int vocab = r.vocab_size();
    std::vector<int32_t> ids(static_cast<size_t>(prefix + 8));
    for (int i = 0; i < prefix + 8; ++i) ids[static_cast<size_t>(i)] = (i * 7 + 11) % vocab;
    std::vector<float> logits;

    // 不同 prefix 长度下分别测：历史越长，attention 越重，差距会变化
    const int lens[] = {32, 128, 512};
    std::printf("\n=== prefill(T=1) vs decode(1)，不同历史长度 ===\n");
    std::printf("  %-8s %10s %10s %10s\n", "prefix", "prefill", "decode", "差值");

    for (int len : lens) {
        if (len > prefix) continue;
        std::vector<double> tp, td;
        for (int k = 0; k < rounds; ++k) {
            r.reset(0);
            if (!r.prefill(ids.data(), len, &logits)) return 1;

            r.reset(len);
            double t0 = now_ms();
            if (!r.prefill(ids.data(), len + 1, &logits, len)) return 1;
            tp.push_back(now_ms() - t0);

            r.reset(len);
            t0 = now_ms();
            if (!r.decode(ids[static_cast<size_t>(len)], len, &logits)) return 1;
            td.push_back(now_ms() - t0);
        }
        std::sort(tp.begin(), tp.end());
        std::sort(td.begin(), td.end());
        const double a = tp.front();
        const double b = td.front();
        std::printf("  %-8d %10.2f %10.2f %10.2f  (%.1f%%)\n", len, a, b, a - b, 100.0 * (a - b) / b);
    }

    std::printf("\n  若差值在各历史长度下都稳定存在，说明它与 attention 无关，\n");
    std::printf("  而是 QKV 投影的派发/kernel 选择差异（每层固定开销 × 24 层）。\n");
    return 0;
}
