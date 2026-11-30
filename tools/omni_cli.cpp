// tools/omni_cli.cpp
// -----------------------------------------------------------------------------
// 桌面端命令行：不装 Android、不装 Python，直接用 core_engine 跑 .omniex。
//
//   omni_cli info  models/tiny.omniex
//   omni_cli run   models/tiny.omniex "hello" 32      # 字节级分词（冒烟用）
//   omni_cli bench models/tiny.omniex 32 64           # prefill 32 / decode 64
//
// 编译（见 docs/build.md）：
//   g++ -std=c++17 -O2 -ffp-contract=off -Icore_engine/include \
//       tools/omni_cli.cpp core_engine/src/*.cpp -o omni_cli -lpthread
// -----------------------------------------------------------------------------
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "omni/omni_graph.h"

namespace {

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

// 字节级分词：把 UTF-8 每个字节映射成 token id（仅用于链路冒烟/benchmark）。
// 真实分词在 Android 端由 Kotlin 的 BPE 完成（见 android_app/.../Tokenizer.kt）。
std::vector<int32_t> byte_tokenize(const std::string& text, int vocab) {
    std::vector<int32_t> ids;
    ids.reserve(text.size());
    for (unsigned char c : text) ids.push_back(static_cast<int32_t>(c) % (vocab > 0 ? vocab : 256));
    return ids;
}

std::string byte_detokenize(const std::vector<int>& ids) {
    std::string out;
    out.reserve(ids.size());
    for (int id : ids) {
        if (id >= 32 && id < 127) out.push_back(static_cast<char>(id));
        else out.push_back('?');
    }
    return out;
}

int cmd_info(omni::Qwen2Runner& runner) {
    const auto& h = runner.file().header();
    const auto& topo = runner.pool().topology();
    std::printf("file      : %zu MB (mmap)\n", runner.file().file_size() / (1024 * 1024));
    std::printf("arch_id   : %u   layers=%u  hidden=%u  head_dim=%u\n", h.arch_id, h.n_layer,
                h.hidden, h.head_dim);
    std::printf("heads     : %u q / %u kv   vocab=%u  rope_theta=%.0f\n", h.n_head, h.n_kv_head,
                h.vocab_size, h.rope_theta);
    std::printf("tensors   : %u (dir bytes=%u)\n", h.n_tensors, h.n_tensors * 64u);
    std::printf("cores     : %d total, %zu big [", topo.n_cores, topo.big_cores.size());
    for (size_t i = 0; i < topo.big_cores.size(); ++i) std::printf("%s%d", i ? "," : "", topo.big_cores[i]);
    std::printf("]  max_freq=%d MHz\n", topo.max_freq_khz / 1000);
    std::printf("threads   : %d (mapped: caller + %d workers)\n", runner.n_threads(),
                runner.n_threads() - 1);
    return 0;
}

int cmd_run(omni::Qwen2Runner& runner, const std::string& prompt, int max_tokens) {
    std::vector<int32_t> ids = byte_tokenize(prompt, runner.vocab_size());
    std::vector<float> logits;
    const double t0 = now_ms();
    if (!runner.prefill(ids.data(), static_cast<int>(ids.size()), &logits)) {
        std::fprintf(stderr, "prefill failed\n");
        return 1;
    }
    const double ttft = now_ms() - t0;
    std::printf("[prefill] %zu tok in %.1f ms  (TTFT %.1f ms)\n", ids.size(), ttft, ttft);

    std::vector<int> out_ids;
    int pos = static_cast<int>(ids.size());
    const double t1 = now_ms();
    for (int i = 0; i < max_tokens; ++i) {
        // greedy：argmax
        int best = 0;
        for (int v = 1; v < runner.vocab_size(); ++v) {
            if (logits[v] > logits[best]) best = v;
        }
        out_ids.push_back(best);
        if (!runner.decode(best, pos++, &logits)) break;
    }
    const double dt = now_ms() - t1;
    std::printf("[decode ] %d tok in %.1f ms  (%.2f tok/s)\n", static_cast<int>(out_ids.size()), dt,
                out_ids.empty() ? 0.0 : out_ids.size() * 1000.0 / dt);
    std::printf("[text   ] %s\n", byte_detokenize(out_ids).c_str());
    std::printf("[kv     ] pages_peak=%d\n", runner.stats().kv_pages_peak);
    return 0;
}

int cmd_bench(omni::Qwen2Runner& runner, int prefill_tokens, int decode_tokens) {
    std::vector<int32_t> ids(static_cast<size_t>(prefill_tokens));
    for (int i = 0; i < prefill_tokens; ++i) ids[static_cast<size_t>(i)] = (i * 7) % runner.vocab_size();
    std::vector<float> logits;
    const double t0 = now_ms();
    runner.prefill(ids.data(), prefill_tokens, &logits);
    const double prefill_ms = now_ms() - t0;

    int pos = prefill_tokens;
    const double t1 = now_ms();
    for (int i = 0; i < decode_tokens; ++i) {
        int best = 0;
        for (int v = 1; v < runner.vocab_size(); ++v) {
            if (logits[v] > logits[best]) best = v;
        }
        runner.decode(best, pos++, &logits);
    }
    const double decode_ms = now_ms() - t1;
    std::printf("{\"prefill_tokens\": %d, \"prefill_ms\": %.2f, \"decode_tokens\": %d, "
                "\"decode_ms\": %.2f, \"tok_per_sec\": %.2f, \"threads\": %d}\n",
                prefill_tokens, prefill_ms, decode_tokens, decode_ms,
                decode_tokens * 1000.0 / decode_ms, runner.n_threads());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) {
        std::printf("usage:\n  omni_cli info  MODEL.omniex\n"
                    "  omni_cli run   MODEL.omniex \"text\" [max_tokens]\n"
                    "  omni_cli bench MODEL.omniex [prefill] [decode]\n");
        return 2;
    }
    const std::string cmd = argv[1];
    const std::string path = argv[2];

    omni::Qwen2Runner runner;
    std::string err;
    const int threads = 4;
    if (!runner.load(path, threads, 4096, &err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    if (cmd == "info") return cmd_info(runner);
    if (cmd == "run") {
        const std::string prompt = argc > 3 ? argv[3] : "hello";
        const int max_tokens = argc > 4 ? std::atoi(argv[4]) : 32;
        return cmd_run(runner, prompt, max_tokens);
    }
    if (cmd == "bench") {
        const int pre = argc > 3 ? std::atoi(argv[3]) : 32;
        const int dec = argc > 4 ? std::atoi(argv[4]) : 64;
        return cmd_bench(runner, pre, dec);
    }
    std::fprintf(stderr, "unknown command: %s\n", cmd.c_str());
    return 2;
}
