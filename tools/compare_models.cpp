// tools/compare_models.cpp —— 直接对比两个 .omniex 的 logits，衡量量化保真度
//
// 为什么不做"困惑度对比"：本机没有 Qwen 的 tokenizer（repo 里只有 Android 端的
// Tokenizer.kt 和一个 587 字节的 tiny_qwen 测试 tokenizer），拿不到真实自然语言
// token 序列。用随机 token 算 CE 只会得到"两个模型都很差"，区分度低。
//
// 更合适的判据是**直接比 logits**：同一串 token、同一位置，两个模型给出的
// 分布有多接近。这与文本内容无关，衡量的是纯粹的数值保真度。
//
// 指标：
//   argmax 一致率      —— 贪心解码时下一步会不会选同一个词（用户最能感知）
//   top-10 集合重叠率  —— 采样时候选池的重合度
//   KL(q8 || q4)       —— 分布差异（以 q8 为基准，因为它精度更高）
//   max|logit diff|    —— 最坏单点偏差
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>

#include "omni/omni_graph.h"

static bool load_and_run(const char* path, const std::vector<int32_t>& toks, int threads,
                         std::vector<std::vector<float>>* out, std::string* err) {
    omni::Qwen2Runner runner;
    if (!runner.load(path, threads, static_cast<int>(toks.size() + 8), err)) return false;
    out->assign(toks.size(), {});
    for (size_t i = 0; i < toks.size(); ++i) {
        if (!runner.decode(toks[i], static_cast<int>(i), &(*out)[i])) {
            *err = "decode failed at " + std::to_string(i);
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
            "usage: compare_models A.omniex B.omniex TOK [TOK...]\n");
        return 2;
    }
    const char* pa = argv[1];
    const char* pb = argv[2];
    std::vector<int32_t> toks;
    for (int i = 3; i < argc; ++i) toks.push_back(static_cast<int32_t>(std::atoi(argv[i])));
    if (toks.size() < 1) return 2;

    std::vector<std::vector<float>> la, lb;
    std::string err;
    if (!load_and_run(pa, toks, 4, &la, &err)) {
        std::fprintf(stderr, "A load failed: %s\n", err.c_str());
        return 1;
    }
    if (!load_and_run(pb, toks, 4, &lb, &err)) {
        std::fprintf(stderr, "B load failed: %s\n", err.c_str());
        return 1;
    }

    const size_t V = la[0].size();
    int argmax_same = 0, top10_same = 0;
    double kl_sum = 0.0, max_diff = 0.0, sum_abs = 0.0;
    int npos = 0;

    std::printf("%-5s %8s %8s %10s %9s %8s\n",
                "pos", "argmaxA", "argmaxB", "same", "top10ovl", "KL");
    for (size_t i = 0; i < toks.size(); ++i) {
        const std::vector<float>& A = la[i];
        const std::vector<float>& B = lb[i];

        int amA = 0, amB = 0;
        for (size_t k = 1; k < V; ++k) {
            if (A[k] > A[amA]) amA = static_cast<int>(k);
            if (B[k] > B[amB]) amB = static_cast<int>(k);
        }
        if (amA == amB) ++argmax_same;

        // top-10 集合
        std::vector<int> ia(V), ib(V);
        std::iota(ia.begin(), ia.end(), 0);
        std::iota(ib.begin(), ib.end(), 0);
        std::partial_sort(ia.begin(), ia.begin() + 10, ia.end(),
                          [&](int x, int y) { return A[x] > A[y]; });
        std::partial_sort(ib.begin(), ib.begin() + 10, ib.end(),
                          [&](int x, int y) { return B[x] > B[y]; });
        int ovl = 0;
        for (int x = 0; x < 10; ++x)
            for (int y = 0; y < 10; ++y)
                if (ia[x] == ib[y]) { ++ovl; break; }
        if (ovl >= 7) ++top10_same;

        // KL(A||B) 与逐点偏差
        double mA = A[0], mB = B[0];
        for (size_t k = 1; k < V; ++k) { mA = std::max<double>(mA, A[k]); mB = std::max<double>(mB, B[k]); }
        double sA = 0.0, sB = 0.0;
        for (size_t k = 0; k < V; ++k) {
            sA += std::exp(static_cast<double>(A[k]) - mA);
            sB += std::exp(static_cast<double>(B[k]) - mB);
        }
        const double lzA = std::log(sA) + mA;
        const double lzB = std::log(sB) + mB;
        double kl = 0.0;
        for (size_t k = 0; k < V; ++k) {
            const double lpA = static_cast<double>(A[k]) - lzA;
            const double lpB = static_cast<double>(B[k]) - lzB;
            const double diff = lpA - lpB;
            max_diff = std::max(max_diff, std::fabs(diff));
            sum_abs += std::fabs(diff);
            const double pA = std::exp(lpA);
            if (pA > 1e-12) kl += pA * diff;
        }
        kl_sum += kl;
        ++npos;

        std::printf("%-5zu %8d %8d %10s %9d %8.2e\n",
                    i, amA, amB, amA == amB ? "YES" : "-", ovl, kl);
    }

    std::printf("\n  A = %s\n  B = %s\n", pa, pb);
    std::printf("  positions            = %d\n", npos);
    std::printf("  argmax agreement     = %d/%d (%.1f%%)\n",
                argmax_same, npos, 100.0 * argmax_same / npos);
    std::printf("  top-10 overlap >=7   = %d/%d (%.1f%%)\n",
                top10_same, npos, 100.0 * top10_same / npos);
    std::printf("  mean KL(A||B)        = %.6e nats\n", kl_sum / npos);
    std::printf("  max |logp diff|      = %.6f\n", max_diff);
    std::printf("  mean |logp diff|     = %.6f\n", sum_abs / (npos * (double)V));
    return 0;
}
