// tools/eval_ppl.cpp —— 用真实 token 序列的 next-token 交叉熵，比较两个 .omniex 的质量
//
// 为什么需要它：embed / lm_head 从 q8_0 降到 q4_0 能让 decode 快 5%~9%
// （实测 4.40/4.21/4.28 -> 4.64/4.58/4.50），但 converter 是有意把这两块保成 q8_0 的
// （converter/convert.py 第 16 行："对质量最敏感的两块不省"）。
//
// 要动这个取舍必须先量出代价。这个探针就是那把尺子：
// 同一串 token、同一个 runner，逐位置算 -log p(t[i+1] | t[0..i])，取平均。
// 两个模型吃**完全相同**的序列，所以差异只来自量化，不来自采样。
//
// 用法：
//   eval_ppl MODEL.omniex [threads] TOK [TOK...]
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

#include "omni/omni_graph.h"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
            "usage: eval_ppl MODEL.omniex [threads] TOK [TOK...]   (>=2 tokens)\n");
        return 2;
    }
    const char* path = argv[1];
    int argi = 2;
    int threads = 4;
    // 第二个参数如果是个小整数就当成线程数
    if (argi < argc) {
        const int v = std::atoi(argv[argi]);
        if (v >= 1 && v <= 64) { threads = v; ++argi; }
    }
    std::vector<int32_t> toks;
    for (int i = argi; i < argc; ++i) toks.push_back(static_cast<int32_t>(std::atoi(argv[i])));
    if (toks.size() < 2) {
        std::fprintf(stderr, "need >= 2 tokens\n");
        return 2;
    }

    omni::Qwen2Runner runner;
    std::string err;
    if (!runner.load(path, threads, static_cast<int>(toks.size() + 8), &err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    const int V = runner.vocab_size();

    std::vector<float> logits;
    double nll = 0.0;
    int counted = 0;

    for (size_t i = 0; i + 1 < toks.size(); ++i) {
        if (!runner.decode(toks[i], static_cast<int>(i), &logits)) {
            std::fprintf(stderr, "forward failed at pos %zu\n", i);
            return 1;
        }
        const float* L = logits.data();
        float mx = L[0];
        for (int k = 1; k < V; ++k) mx = std::max(mx, L[k]);
        double sum = 0.0;
        for (int k = 0; k < V; ++k) sum += std::exp(static_cast<double>(L[k] - mx));
        const double logZ = std::log(sum) + static_cast<double>(mx);
        const double lp = static_cast<double>(L[toks[i + 1]]) - logZ;
        nll += -lp;
        ++counted;
        std::printf("  pos %2zu  in=%6d  target=%6d  logp=%9.5f\n",
                    i, toks[i], toks[i + 1], lp);
    }

    const double ce = nll / counted;
    std::printf("\n  model=%s\n", path);
    std::printf("  tokens=%d  mean CE = %.6f nats  perplexity = %.4f\n",
                counted, ce, std::exp(ce));
    return 0;
}
