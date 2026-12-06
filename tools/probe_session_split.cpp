// tools/probe_session_split.cpp
//
// 为什么写这个：`omni_cli session` 报出 incremental_ms ≈ 135 ms/token，
// 而同一二进制 `omni_cli bench` 的 decode 只有 109 ms/token。
// 两者都是「24 层 + lm_head 走一遍」，却差 24%。
//
// 三个候选解释：
//   (a) prefill 路径本身比 decode 路径慢（批量代码没针对 T=1 优化）
//   (b) reset(keep) 有隐藏开销（重建 KV 页、清指针）
//   (c) session 的计时把某些一次性开销算进去了
//
// 这个探针把三段分别量出来：reset / prefill(T=1,start=prefix) / decode。
// 同一进程、同一 runner、同一份 KV 状态，交替重复多轮。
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
        std::printf("usage: probe_session_split MODEL.omniex [prefix] [rounds]\n");
        return 2;
    }
    const int prefix = (argc > 2) ? std::atoi(argv[2]) : 64;
    const int rounds = (argc > 3) ? std::atoi(argv[3]) : 12;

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

    // 先建好 prefix 的 KV，后面每轮只测增量
    if (!r.prefill(ids.data(), prefix, &logits)) return 1;

    std::vector<double> t_reset, t_prefill1, t_decode1;

    for (int k = 0; k < rounds; ++k) {
        // ---- (b) reset 开销 ----
        r.reset(prefix);
        double t0 = now_ms();
        r.reset(prefix);
        t_reset.push_back(now_ms() - t0);

        // ---- (a) 增量 prefill 1 个 token ----
        t0 = now_ms();
        if (!r.prefill(ids.data(), prefix + 1, &logits, prefix)) return 1;
        t_prefill1.push_back(now_ms() - t0);

        // ---- decode 1 个 token（同一位置，重新算一遍） ----
        r.reset(prefix);
        t0 = now_ms();
        if (!r.decode(ids[static_cast<size_t>(prefix)], prefix, &logits)) return 1;
        t_decode1.push_back(now_ms() - t0);
    }

    auto stat = [](std::vector<double>& v, const char* name) {
        std::sort(v.begin(), v.end());
        const double mn = v.front();
        const double md = v[v.size() / 2];
        const double mx = v.back();
        std::printf("  %-22s min %7.2f  median %7.2f  max %7.2f  ms\n", name, mn, md, mx);
        return mn;
    };

    std::printf("\n=== 三段拆开（prefix=%d, %d 轮，min 为准）===\n", prefix, rounds);
    const double a = stat(t_reset, "reset(keep=prefix)");
    const double b = stat(t_prefill1, "prefill(T=1, start=prefix)");
    const double c = stat(t_decode1, "decode(1 tok)");

    std::printf("\n  reset 占比            %.2f%%\n", 100.0 * a / (a + b + c));
    std::printf("  prefill(T=1) - decode %.2f ms  (%.1f%%)\n", b - c, 100.0 * (b - c) / c);
    std::printf("\n  判据：若 prefill(T=1) 明显慢于 decode，说明批量路径没为 T=1 走捷径。\n");
    return 0;
}
