// tools/bench_breakdown.cpp
// -----------------------------------------------------------------------------
// 把一次 decode 拆开，量出时间到底花在哪一段。
//
// 为什么需要这个：
//   tools/stress_test.py 测到真实规模模型（24 层 / hidden=896 / vocab=32768）
//   decode 只有 ~7 tok/s，即每 token ~140 ms。但这个数字不告诉你时间花在哪。
//   候选：
//     a) 24 层主干（每层 4 个 attn GEMV + 3 个 ffn GEMV）
//     b) lm_head（32768 x 896 的一次大 GEMV）
//     c) KV cache 读写
//   不知道是哪个就没法优化 —— 优化错地方等于白做。
//
// 三个量：
//   1. full     : decode()          —— 完整路径
//   2. topk(1)  : decode_topk(k=1)  —— 省掉整块 [vocab] logits 写回
//   3. lm_head  : 单独跑一次同形状的 matmul_topk
//
// 编译（Windows / zig c++，src/*.cpp 必须展开）：
//   zig c++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math \
//       -Icore_engine/include tools/bench_breakdown.cpp <all src/*.cpp> \
//       -o build/bench_breakdown.exe
//
// 运行：
//   ./build/bench_breakdown.exe MODEL.omniex [reps]
// -----------------------------------------------------------------------------
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "omni/omni_graph.h"
#include "omni/omni_loader.h"
#include "omni/omni_ops.h"
#include "omni/omni_types.h"

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static double median(std::vector<double>& v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static void report(std::vector<double>& v, const char* name) {
    if (v.empty()) {
        std::printf("  %-12s (no samples)\n", name);
        return;
    }
    std::sort(v.begin(), v.end());
    double med = v[v.size() / 2], mn = v.front(), mx = v.back();
    std::printf("  %-12s median %9.2f ms  min %9.2f  max %9.2f   %8.2f tok/s\n",
                name, med, mn, mx, med > 0 ? 1000.0 / med : 0.0);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s MODEL.omniex [reps]\n", argv[0]);
        return 2;
    }
    const std::string model = argv[1];
    const int reps = argc > 2 ? std::atoi(argv[2]) : 20;
    if (reps < 3) {
        std::fprintf(stderr, "reps >= 3\n");
        return 2;
    }

    omni::Qwen2Runner runner;
    std::string err;
    // 线程数与 omni_cli 统一走 OMNI_THREADS（默认 8）。
    // 硬编码会让"同一台机器上两个工具的数字不可比" —— 文档里"lm_head 占 decode 33~35%"
    // 这个数就是拿这个工具量的，别人复现时线程数必须能对上。
    int n_threads = 8;
    if (const char* e = std::getenv("OMNI_THREADS")) {
        const int v = std::atoi(e);
        if (v >= 1 && v <= 1024) n_threads = v;
    }
    if (!runner.load(model, n_threads, 4096, &err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    const int V = runner.vocab_size();
    std::printf("model   = %s\n", model.c_str());
    std::printf("vocab   = %d\n", V);
    std::printf("threads = %d\n", runner.n_threads());
    std::printf("reps    = %d\n\n", reps);

    const int n_seed = 8;
    std::vector<int32_t> seed(n_seed);
    for (int i = 0; i < n_seed; ++i) seed[i] = 1 + i * 7;
    std::vector<float> logits;

    auto t0 = Clock::now();
    if (!runner.prefill(seed.data(), n_seed, &logits)) {
        std::fprintf(stderr, "prefill failed: %s\n", err.c_str());
        return 1;
    }
    const double prefill_ms = ms_since(t0);
    std::printf("prefill(%d tokens) = %.2f ms  (%.2f ms/token)\n\n",
                n_seed, prefill_ms, prefill_ms / n_seed);

    const int pos0 = n_seed;

    // ---- 1. 完整 decode ----
    std::vector<double> full_ms;
    for (int i = 0; i < reps; ++i) {
        const int32_t tok = 1 + (i * 13) % (V - 2);
        auto a = Clock::now();
        if (!runner.decode(tok, pos0 + i, &logits)) {
            std::fprintf(stderr, "decode failed at %d: %s\n", i, err.c_str());
            return 1;
        }
        full_ms.push_back(ms_since(a));
    }

    // ---- 2. decode_topk(k=1) ----
    runner.reset(0);
    if (!runner.prefill(seed.data(), n_seed, &logits)) {
        std::fprintf(stderr, "prefill#2 failed\n");
        return 1;
    }
    std::vector<double> topk_ms;
    float tv = 0.f;
    int32_t ti = 0;
    for (int i = 0; i < reps; ++i) {
        const int32_t tok = 1 + (i * 13) % (V - 2);
        auto a = Clock::now();
        if (!runner.decode_topk(tok, pos0 + i, 1, &tv, &ti)) {
            std::fprintf(stderr, "decode_topk failed at %d\n", i);
            return 1;
        }
        topk_ms.push_back(ms_since(a));
    }

    std::printf("[1] decode 分解\n");
    report(full_ms, "full");
    report(topk_ms, "topk(1)");
    const double med_full = median(full_ms);
    const double med_topk = median(topk_ms);
    if (med_full > 0) {
        std::printf("  topk 省下 %.1f%%\n", (med_full - med_topk) / med_full * 100.0);
        std::printf("  => 含输出层的 topk 总耗时约 %.2f ms/token\n", med_topk);
    }

    // ---- 3. lm_head 单独 ----
    //
    // lm_head 在 .omniex 里的名字可能是 output.weight 或 lm_head.weight，
    // 两种都试。它是 Q8_0（embed 与 lm_head 都是 q8_0，见模型 .json 的 quant 段），
    // 所以走 matmul_topk 这个通用入口。
    //
    // 这里**不能**用 runner.ensure_tensor() —— 它是 private。改用公开的
    // OmniFile 再 mmap 打开一次同一个文件：只读、零拷贝，和 runner 内部的
    // 那份映射互不干扰，也不会把整个模型读进内存。
    omni::OmniFile lf;
    if (!lf.open(model, &err)) {
        std::fprintf(stderr, "reopen for lm_head failed: %s\n", err.c_str());
        return 1;
    }
    const omni::TensorView* lh = lf.find("output.weight");
    if (!lh) lh = lf.find("lm_head.weight");
    if (!lh) lh = lf.find("tok_embeddings.weight"); // tied output, as in Qwen2Runner
    if (!lh) {
        std::printf("\n[2] lm_head 单独：文件里没有 output.weight / lm_head.weight\n");
        return 0;
    }

    // n_elem = rows * cols。lm_head 是 [V, hidden] 或 [hidden, V]，
    // 两种布局都可能，取 V 作为 rows，另一维作 cols。
    const int64_t rows = V;
    const int64_t cols = (int64_t)(lh->n_elem / (uint64_t)V);
    std::printf("\n[2] lm_head 单独\n");
    std::printf("  tensor=%s dtype=%d n_elem=%llu layout=%lldx%lld\n",
                lh->name.c_str(), (int)lh->dtype,
                (unsigned long long)lh->n_elem,
                (long long)rows, (long long)cols);

    std::vector<float> x((size_t)cols, 0.01f);
    std::vector<float> y((size_t)rows, 0.0f);

    // 预热一次，把 mmap 页拉进来（否则第一次全在 major fault 上）
    omni::matmul_topk(lh->data, lh->dtype, rows, cols, x.data(),
                      /*chunk_rows=*/4096, y.data(), 0, nullptr, nullptr);

    std::vector<double> lh_ms;
    for (int i = 0; i < reps; ++i) {
        auto a = Clock::now();
        omni::matmul_topk(lh->data, lh->dtype, rows, cols, x.data(),
                          4096, y.data(), 0, nullptr, nullptr);
        lh_ms.push_back(ms_since(a));
    }
    report(lh_ms, "lm_head");
    const double med_lh = median(lh_ms);
    if (med_full > 0) {
        std::printf("  单独串行耗时 / full decode（非占比） %.1f%%\n", med_lh / med_full * 100.0);
        std::printf("  单独串行耗时 / topk decode（非占比） %.1f%%\n",
                    med_topk > 0 ? med_lh / med_topk * 100.0 : 0.0);
    }

    return 0;
}
