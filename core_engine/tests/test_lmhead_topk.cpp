// core_engine/tests/test_lmhead_topk.cpp
// -----------------------------------------------------------------------------
// lm_head 分块 top-k 的**端到端**回归（v0.11 roadmap 第 3 条）：
//   Qwen2Runner::decode_topk() 不物化整行 logits，但它的 top-5 必须与
//   "整份 logits 物化出来再取 top-5" **完全相同**（相同值、相同下标）。
//
// 为什么需要这个测试（不能只靠 test_kernel_correctness 的 G 组）：
//   G 组测的是 matmul_topk 这个内核本身；而真正上线的是 runner 里那条路径 ——
//   它要先走完 24 层、拿到 xn_，再用 chunk 行分段算 lm_head。任何一处接线错误
//   （用错激活、用了没归一化的 x_、chunk 传 0、top-k 缓冲被复用覆盖）G 组都抓不到。
//
//   ./test_lmhead_topk MODEL.omniex [chunk]
//   不带 chunk 时依次跑 1 / 7 / 2048 / vocab 四种块大小。
// -----------------------------------------------------------------------------
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "omni/omni_graph.h"

namespace {

// 全量 logits 上的 top-k：值降序、值相同取下标小的（与内核的排序键一致）
void topk_full(const std::vector<float>& v, int k, int* idx) {
    for (int q = 0; q < k; ++q) {
        int best = -1;
        for (size_t i = 0; i < v.size(); ++i) {
            bool used = false;
            for (int p = 0; p < q; ++p) {
                if (idx[p] == static_cast<int>(i)) { used = true; break; }
            }
            if (used) continue;
            if (best < 0 || v[i] > v[static_cast<size_t>(best)]) best = static_cast<int>(i);
        }
        idx[q] = best;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) {
        std::printf("usage: test_lmhead_topk MODEL.omniex [chunk]\n");
        return 2;
    }
    const int32_t toks[] = {1, 2, 3, 4, 5, 6};
    const int n_tok = static_cast<int>(sizeof(toks) / sizeof(toks[0]));

    std::string err;
    omni::Qwen2Runner runner;
    if (!runner.load(argv[1], 4, 256, &err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }

    std::vector<int> chunks;
    if (argc > 2) {
        chunks.push_back(std::max(1, std::atoi(argv[2])));
    } else {
        chunks = {1, 7, 2048, runner.vocab_size()};
    }

    int bad = 0;
    for (int chunk : chunks) {
        runner.set_topk_chunk_rows(chunk);
        runner.reset(0);
        for (int i = 0; i < n_tok; ++i) {
            float tv[5];
            int32_t ti[5];
            if (!runner.decode_topk(toks[i], i, 5, tv, ti)) {
                std::fprintf(stderr, "decode_topk failed\n");
                return 1;
            }
            // 同一串 token 走"全部物化"的路径拿参考 top-5（新开一个 runner，避免 KV 互相污染）
            omni::Qwen2Runner ref;
            if (!ref.load(argv[1], 4, 256, &err)) {
                std::fprintf(stderr, "load failed: %s\n", err.c_str());
                return 1;
            }
            std::vector<float> logits;
            if (!ref.prefill(toks, i + 1, &logits)) return 1;
            int want[5];
            topk_full(logits, 5, want);
            bool ok = true;
            for (int q = 0; q < 5; ++q) {
                if (ti[q] != want[q]) ok = false;
            }
            if (!ok) {
                ++bad;
                std::printf("  [FAIL] chunk=%d pos=%d got=[%d %d %d %d %d] want=[%d %d %d %d %d]\n", chunk, i,
                            ti[0], ti[1], ti[2], ti[3], ti[4], want[0], want[1], want[2], want[3], want[4]);
            }
        }
        std::printf("  chunk=%-6d 6 个位置比对完成（累计不一致 %d）\n", chunk, bad);
    }
    std::printf("%s\n", bad == 0 ? "PASS: decode_topk 的 top-5 == 全量 logits 的 top-5"
                                  : "FAIL: 分块 top-k 与全量不一致");
    return bad == 0 ? 0 : 1;
}
