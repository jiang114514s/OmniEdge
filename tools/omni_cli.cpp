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
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <utility>
#include <cstdlib>
#include <cstring>

#if defined(__linux__) || defined(__ANDROID__)
#include <dirent.h>
#endif
#include <string>
#include <thread>
#include <vector>

#include "omni/omni_accel.h"
#include "omni/omni_graph.h"
#include "omni/omni_hybrid.h"
#include "omni/omni_ops.h"

namespace {

// 加速后端的生命周期必须长于 runner（HybridExecutor 里只持有裸指针）
std::unique_ptr<omni::AccelBackend> g_backend;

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

    // ---- 进程级测量（docs/benchmark.md §1 列的三项，之前只有"名词"没有实现）----
    const omni::RunStats& st = runner.stats();
    if (st.rss_before_kb || st.rss_after_kb) {
        const double fsz = static_cast<double>(runner.file().file_size()) / 1024.0;
        std::printf("rss       : before=%.1f MB after=%.1f MB (+%.1f MB)  file=%.1f MB\n",
                    st.rss_before_kb / 1024.0, st.rss_after_kb / 1024.0,
                    (static_cast<double>(st.rss_after_kb) - static_cast<double>(st.rss_before_kb)) / 1024.0,
                    fsz / 1024.0);
        std::printf("            ^ 增量应≈文件大小；接近 2× 就说明权重被 copy 了，mmap 没生效\n");
    } else {
        std::printf("rss       : n/a（本平台没有 /proc）\n");
    }
    const std::vector<int>& cpus = runner.sampled_cpus();
    if (!cpus.empty()) {
        std::printf("落核      : [");
        for (size_t i = 0; i < cpus.size(); ++i) {
            if (cpus[i] < 0) std::printf("%s?", i ? "," : "");
            else std::printf("%s%d", i ? "," : "", cpus[i]);
        }
        std::printf("]  (affinity 想绑的: [");
        const std::vector<int>& aff = runner.pool().affinities();
        for (size_t i = 0; i < aff.size(); ++i) std::printf("%s%d", i ? "," : "", aff[i]);
        std::printf("])\n");
    }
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

// 打印 logits（与 core_engine/tests/test_forward.cpp 同样的格式，方便脚本比对）
int cmd_logits(omni::Qwen2Runner& runner, const std::vector<int32_t>& tokens) {
    std::vector<float> logits;
    if (!runner.prefill(tokens.data(), static_cast<int>(tokens.size()), &logits)) {
        std::fprintf(stderr, "prefill failed\n");
        return 1;
    }
    std::printf("LOGITS %zu\n", logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        std::printf("%.6f", logits[i]);
        std::printf(i + 1 == logits.size() ? "\n" : " ");
    }
    return 0;
}

// 从给定 token id 继续生成（供外部脚本做"真实文本"验证用）：
//   omni_cli gen MODEL "1,2,3" max_tokens temperature
// 输出形如：IDS <n>\n<id> <id> ...
// 从 META 里取 eos token id。
//
// 为什么不能写死：Qwen2.5 的 eos 是 151645（<|im_end|>），而 base 模型是 151643
// （<|endoftext|>），别的家族又不一样。写死 151645 会在换模型时静默跑飞。
// 这里做的是最小解析：找 "eos_token_id" 之后第一个整数。META 里出现多次也无妨，
// 我们写进去的那份排在前面。
static int meta_eos_id(const std::string& meta) {
    const std::string key = "\"eos_token_id\"";
    size_t p = meta.find(key);
    if (p == std::string::npos) return -1;
    p = meta.find(':', p + key.size());
    if (p == std::string::npos) return -1;
    return std::atoi(meta.c_str() + p + 1);
}

int cmd_gen(omni::Qwen2Runner& runner, const std::string& csv, int max_tokens, float temperature) {
    std::vector<int32_t> ids;
    size_t start = 0;
    while (start < csv.size()) {
        const size_t comma = csv.find(',', start);
        const std::string piece = csv.substr(start, comma == std::string::npos ? std::string::npos
                                                                             : comma - start);
        if (!piece.empty()) ids.push_back(static_cast<int32_t>(std::atoi(piece.c_str())));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (ids.empty()) {
        std::fprintf(stderr, "no token ids\n");
        return 1;
    }

    std::vector<float> logits;
    const double t0 = now_ms();
    if (!runner.prefill(ids.data(), static_cast<int>(ids.size()), &logits)) return 1;
    const double prefill_ms = now_ms() - t0;

    std::mt19937 rng(12345);
    std::vector<int> out;
    int pos = static_cast<int>(ids.size());
    // 与 JNI 路径保持一致：撞到 eos 就停，且 eos 本身不计入输出。
    // 少了这一步，会接着编 "<|endoftext|>Human: ..." 之类的下一轮对话 ——
    // 看着像模型坏了，其实是没人告诉它"说完了"。
    const int eos = meta_eos_id(runner.file().meta_json());

    // 重复惩罚：与 android_app/app/src/main/cpp/omni_jni.cpp 同参数同公式，
    // 这样"桌面端看到的输出"与"手机上看到的输出"才是同一回事。
    constexpr float kRepeatPenalty = 1.15f;
    constexpr int   kRepeatLastN   = 64;
    std::vector<int32_t> recent(ids.end() - std::min<size_t>(ids.size(), kRepeatLastN), ids.end());

    for (int step = 0; step < max_tokens; ++step) {
        if (temperature > 0.0f) {
            for (int32_t id : recent) {
                if (id < 0 || id >= runner.vocab_size()) continue;
                float& v = logits[static_cast<size_t>(id)];
                v = (v > 0.0f) ? v / kRepeatPenalty : v * kRepeatPenalty;
            }
        }
        int next = 0;
        if (temperature <= 0.0f) {
            for (int v = 1; v < runner.vocab_size(); ++v) if (logits[v] > logits[next]) next = v;
        } else {
            // 温度采样（只取 top-64 再按 softmax 抽样，够用且快）
            std::vector<std::pair<float, int>> cand;
            cand.reserve(runner.vocab_size());
            float mx = logits[0];
            for (int v = 1; v < runner.vocab_size(); ++v) mx = std::max(mx, logits[v]);
            for (int v = 0; v < runner.vocab_size(); ++v) {
                cand.emplace_back(std::exp((logits[v] - mx) / temperature), v);
            }
            const size_t k = std::min<size_t>(64, cand.size());
            std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            double sum = 0.0;
            for (size_t i = 0; i < k; ++i) sum += cand[i].first;
            std::uniform_real_distribution<double> dist(0.0, sum);
            double r = dist(rng);
            next = cand[0].second;
            for (size_t i = 0; i < k; ++i) {
                r -= cand[i].first;
                if (r <= 0.0) { next = cand[i].second; break; }
            }
        }
        if (eos >= 0 && next == eos) break;
        out.push_back(next);
        recent.push_back(next);
        if (recent.size() > static_cast<size_t>(kRepeatLastN)) recent.erase(recent.begin());
        if (!runner.decode(next, pos++, &logits)) break;
    }

    std::printf("IDS %zu\n", out.size());
    for (size_t i = 0; i < out.size(); ++i) std::printf("%d%c", out[i], i + 1 == out.size() ? '\n' : ' ');
    std::fprintf(stderr, "[cli] prefill=%.1f ms  gen=%zu tok\n", prefill_ms, out.size());
    return 0;
}

// 会话模式：验证"TTFT 只与新增 token 相关"（真机报告 §3.3 的待验证项）。
//   omni_cli session MODEL prefix_len new_len
// 第一步冷启动 prefill prefix 个 token；第二步 reset(keep=prefix) 后只算 new 个 token。
// 一次会话前缀复用测试：给定若干 prefix 长度，各做一次"冷 prefill + 增量 prefill"，
// 看**每个新 token 的耗时**是否随历史长度变化。
// README 里"TTFT 只跟新增 token 数相关，不跟历史长度相关"这句话，就是由这条命令验证的 ——
// 没有这张表，那句话只是设计意图。
int cmd_session(omni::Qwen2Runner& runner, const std::vector<int>& prefixes, int new_len) {
    const int vocab = runner.vocab_size();
    const int max_prefix = prefixes.empty() ? 64 : *std::max_element(prefixes.begin(), prefixes.end());
    std::vector<int32_t> ids(static_cast<size_t>(max_prefix + new_len));
    for (int i = 0; i < max_prefix + new_len; ++i) {
        ids[static_cast<size_t>(i)] = (i * 7 + 11) % vocab;
    }
    std::vector<float> logits;
    std::vector<double> per_token;

    for (int prefix_len : prefixes) {
        // 每一轮都从干净状态开始：冷 prefill 前 prefix 个 token
        runner.reset(0);
        const double t0 = now_ms();
        if (!runner.prefill(ids.data(), prefix_len, &logits)) return 1;
        const double cold_ms = now_ms() - t0;

        // 关键一步：保留前 prefix 个位置的 KV 页，只算新来的 new_len 个 token
        runner.reset(prefix_len);
        const double t1 = now_ms();
        if (!runner.prefill(ids.data(), prefix_len + new_len, &logits, prefix_len)) return 1;
        const double inc_ms = now_ms() - t1;

        per_token.push_back(inc_ms / new_len);
        std::printf("{\"prefix\": %d, \"new_tokens\": %d, \"cold_prefill_ms\": %.1f, "
                    "\"incremental_ms\": %.1f, \"per_new_token_ms\": %.1f, "
                    "\"cold_per_token_ms\": %.1f, \"kv_pages\": %d}\n",
                    prefix_len, new_len, cold_ms, inc_ms, inc_ms / new_len, cold_ms / prefix_len,
                    runner.stats().kv_pages_peak);
    }

    // 判据：增量 prefill 的"每 token 耗时"不应随历史长度显著增长。
    // 这里用 max/min 比值，> 1.5 就说明前缀复用没生效（或 KV 页被反复重建）。
    double lo = per_token.empty() ? 0.0 : per_token.front();
    double hi = lo;
    for (double v : per_token) {
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    const double ratio = lo > 0.0 ? hi / lo : 0.0;
    std::printf("{\"reuse_verdict\": \"%s\", \"per_new_token_max_over_min\": %.2f}\n",
                ratio > 0.0 && ratio < 1.5 ? "前缀复用生效：每新 token 耗时不随历史增长"
                                           : "存在随历史增长的开销，前缀复用没吃满",
                ratio);
    return 0;
}

// 测量环境自检：手机 benchmark 最大的噪声源是"上一轮残留进程"和"温控降频"。
// 真机实测过：4 个残留的 omni_cli 进程会让 2 线程从 7.39 掉到 4.52 tok/s；
// 机身 83°C 时 cpu7 从 3.19 GHz 降到 1.59 GHz，prefill 直接 +46%。
void bench_env_check() {
#if defined(__linux__) || defined(__ANDROID__)
    // 1) 同名残留进程
    DIR* d = opendir("/proc");
    int strays = 0;
    if (d) {
        struct dirent* ent;
        while ((ent = readdir(d)) != nullptr) {
            if (ent->d_name[0] < '0' || ent->d_name[0] > '9') continue;
            char path[280];
            std::snprintf(path, sizeof(path), "/proc/%s/comm", ent->d_name);
            FILE* f = std::fopen(path, "r");
            if (!f) continue;
            char comm[64] = {0};
            if (std::fgets(comm, sizeof(comm), f)) {
                if (std::strncmp(comm, "omni_cli", 8) == 0) ++strays;
            }
            std::fclose(f);
        }
        closedir(d);
    }
    if (strays > 1) {
        std::fprintf(stderr, "[omni] 警告：发现 %d 个 omni_cli 进程（含本进程），残留会严重污染测量\n",
                     strays);
    }
    // 2) 温度
    for (int zone = 0; zone < 8; ++zone) {
        char path[128];
        std::snprintf(path, sizeof(path), "/sys/class/thermal/thermal_zone%d/temp", zone);
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        int milli = 0;
        if (std::fscanf(f, "%d", &milli) == 1) {
            std::fprintf(stderr, "[omni] thermal_zone%d = %.1f C\n", zone, milli / 1000.0);
            break;
        }
        std::fclose(f);
    }
#else
    std::fprintf(stderr, "[omni] 环境自检：Windows 下跳过残留进程/温度检查\n");
#endif
}

// 多次重复取中位数：这台机器上"后台跑个下载就会慢 2 倍"，单次测量不可信。
// 输出仍是单行 JSON，额外给出 min/median/max，方便直接贴进 benchmark 表。
int cmd_bench_repeat(omni::Qwen2Runner& runner, int prefill_tokens, int decode_tokens,
                     int repeat) {
    bench_env_check();
    std::vector<double> tps, pre;
    for (int i = 0; i < repeat; ++i) {
        runner.reset(0);
        std::vector<int32_t> ids(static_cast<size_t>(prefill_tokens));
        for (int k = 0; k < prefill_tokens; ++k) {
            ids[static_cast<size_t>(k)] = (k * 7 + 3) % runner.vocab_size();
        }
        std::vector<float> logits;
        const double t0 = now_ms();
        if (!runner.prefill(ids.data(), prefill_tokens, &logits)) return 1;
        pre.push_back(now_ms() - t0);

        int pos = prefill_tokens;
        const double t1 = now_ms();
        for (int k = 0; k < decode_tokens; ++k) {
            int best = 0;
            for (int v = 1; v < runner.vocab_size(); ++v) {
                if (logits[v] > logits[best]) best = v;
            }
            if (!runner.decode(best, pos++, &logits)) break;
        }
        const double dt = now_ms() - t1;
        tps.push_back(decode_tokens * 1000.0 / dt);
    }
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    std::sort(tps.begin(), tps.end());
    std::sort(pre.begin(), pre.end());
    std::printf("{\"prefill_tokens\": %d, \"decode_tokens\": %d, \"repeat\": %d, "
                "\"prefill_ms_min\": %.1f, \"prefill_ms_median\": %.1f, "
                "\"tok_per_sec_min\": %.2f, \"tok_per_sec_median\": %.2f, "
                "\"tok_per_sec_max\": %.2f, \"threads\": %d}\n",
                prefill_tokens, decode_tokens, repeat, pre.front(), median(pre),
                tps.front(), median(tps), tps.back(), runner.n_threads());
    // 真 TTFT（prefill + 第一次 decode）与次缺页增量：这两个数是 docs/benchmark.md 的口径，
    // 之前一个是"prefill 冒充 TTFT"，另一个根本没采集。
    const omni::RunStats& st = runner.stats();
    std::printf("{\"ttft_ms\": %.1f, \"ttft_measured\": %s, \"minflt_delta\": %llu}\n",
                st.ttft_ms(), st.ttft_measured ? "true" : "false",
                (unsigned long long)st.minflt_delta);
    return 0;
}

// 对比 "整份 logits + 外部 argmax" 与 "lm_head 分块 top-k（不物化整行）" 两条解码路径。
//
// 为什么放在 CLI 而不是只放测试里：这个优化的收益在**内存流量**层面
// （每 token 少写 vocab*4 字节），只有在真实模型的 decode 循环里量得出来；
// 单测只能证明它算得对（见 core_engine/tests/test_lmhead_topk.cpp）。
void run_bench_variant(omni::Qwen2Runner& runner, int prefill_tokens, int decode_tokens, int repeat,
                       int topk_chunk, const char* tag) {
    std::vector<double> tps;
    for (int i = 0; i < repeat; ++i) {
        runner.reset(0);
        runner.set_topk_chunk_rows(topk_chunk);
        std::vector<int32_t> ids(static_cast<size_t>(prefill_tokens));
        for (int k = 0; k < prefill_tokens; ++k) {
            ids[static_cast<size_t>(k)] = (k * 7 + 3) % runner.vocab_size();
        }
        std::vector<float> logits;
        if (!runner.prefill(ids.data(), prefill_tokens, &logits)) return;
        int pos = prefill_tokens;
        const double t1 = now_ms();
        if (topk_chunk > 0) {
            // 喂进去的必须是**上一次**得到的 argmax（贪心解码）。
            // 第一版直接用了未初始化的 ti[0]，两条路径走的根本不是同一串 token，
            // 那个 A/B 数字（分块反而慢 2 倍）是假的，已作废。
            float tv[5];
            int32_t ti[5] = {0, 0, 0, 0, 0};
            int next = 0;
            for (int k = 0; k < decode_tokens; ++k) {
                if (!runner.decode_topk(next, pos++, 5, tv, ti)) break;
                next = ti[0];
            }
        } else {
            for (int k = 0; k < decode_tokens; ++k) {
                int best = 0;
                for (int v = 1; v < runner.vocab_size(); ++v) {
                    if (logits[v] > logits[best]) best = v;
                }
                if (!runner.decode(best, pos++, &logits)) break;
            }
        }
        tps.push_back(decode_tokens * 1000.0 / (now_ms() - t1));
    }
    std::sort(tps.begin(), tps.end());
    std::printf("{\"variant\": \"%s\", \"topk_chunk\": %d, \"repeat\": %d, "
                "\"tok_per_sec_min\": %.2f, \"tok_per_sec_median\": %.2f, \"tok_per_sec_max\": %.2f}\n",
                tag, topk_chunk, repeat, tps.front(), tps[tps.size() / 2], tps.back());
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

// ---------------------------------------------------------------------------
// kernel-bench：不加载模型，直接量内核本身。
//
// 存在的理由很具体：整数点积（Q4_0×Q8_0）在 x86 上实测不划算（docs/benchmark.md §7），
// 但在 ARMv8.2 + dotprod 上理论上是 4×。这个结论只能在真机上定，所以给一条
// 不依赖模型、不依赖 Python、一条命令就能跑完的对比，跑到手机上量完就知道该开哪个。
//
//   omni_cli kernel-bench                      # 默认 896/4864/151936
//   omni_cli kernel-bench 896 4864 151936 5    # hidden ffn vocab reps
// ---------------------------------------------------------------------------
int cmd_kernel_bench(int argc, char** argv) {
    const int64_t hidden = argc > 2 ? std::atoll(argv[2]) : 896;
    const int64_t ffn = argc > 3 ? std::atoll(argv[3]) : 4864;
    const int64_t vocab = argc > 4 ? std::atoll(argv[4]) : 151936;
    const int reps = argc > 5 ? std::max(1, std::atoi(argv[5])) : 5;
    const int64_t kRowCap = 8192;   // 行数封顶：vocab 全量要 76 MB 权重，手机上不必要

    struct Case { const char* name; int64_t rows; int64_t cols; };
    const Case cases[] = {
        {"q/o 投影", hidden, hidden},
        {"gate/up", ffn, hidden},
        {"lm_head", std::min(vocab, kRowCap), hidden},
    };

    // 这里必须打印**实际用的**执行方式，不能打 hardware_concurrency()。
    //
    // 原来打的是 std::thread::hardware_concurrency()，本机是 8，于是表头写着
    // "线程=8"。但 cmd_kernel_bench 根本不用线程池 —— 它就是单线程内核微基准
    // （每行串行、行间也不并行）。读表的人会以为 0.11 ms 是 8 线程跑出来的，
    // 进而拿它跟端到端 4 线程的 109 ms/token 对比，得出错误结论。
    //
    // v0.11.0-dev.30 修正：明确写 单线程，并把硬件核数单独标出。
    std::printf("# kernel-bench  hidden=%lld ffn=%lld vocab=%lld  reps=%d  单线程（内核微基准，不用线程池）",
                (long long)hidden, (long long)ffn, (long long)vocab, reps);
#if defined(__aarch64__)
    std::printf("  arch=arm64");
#elif defined(__AVX2__)
    std::printf("  arch=x86+AVX2");
#else
    std::printf("  arch=scalar");
#endif
#if defined(__ARM_FEATURE_DOTPROD)
    std::printf("+dotprod");
#endif
    std::printf("  整数点积缺省=%s\n", omni::int_dot_enabled() ? "开" : "关");

    std::printf("| 形状 (rows×cols) | 权重 | 浮点单行 | 整数 4 行 | 整数/浮点 |\n");
    std::printf("|---|---|---:|---:|---:|\n");

    for (const Case& c : cases) {
        const int64_t rows = c.rows, cols = c.cols, nb = cols / omni::kQK;
        std::vector<float> x(static_cast<size_t>(cols));
        for (int64_t i = 0; i < cols; ++i) {
            x[static_cast<size_t>(i)] = std::sin(0.017f * static_cast<float>(i));
        }
        std::vector<float> y(static_cast<size_t>(rows), 0.0f);

        // ---- Q4_0 权重 ----
        std::vector<omni::block_q4_0> w4(static_cast<size_t>(rows * nb));
        uint32_t st = 22222u;
        for (auto& b : w4) {
            b.d = omni::fp32_to_fp16(0.0123f);
            for (int j = 0; j < 16; ++j) {
                st = st * 1103515245u + 12345u;
                b.qs[j] = static_cast<uint8_t>((st >> 17) & 0xFF);
            }
        }
        std::vector<omni::block_q8_0> xq(static_cast<size_t>(nb));
        std::vector<int32_t> xs(static_cast<size_t>(nb));
        omni::quantize_row_q8_0_sums(x.data(), xq.data(), xs.data(), cols);

        double best_f = 1e18, best_i = 1e18;
        for (int rep = 0; rep < reps; ++rep) {
            const double t0 = now_ms();
            for (int64_t r = 0; r < rows; ++r) {
                y[static_cast<size_t>(r)] = omni::vec_dot_q4_0(
                    w4.data() + r * nb, x.data(), cols);
            }
            const double t1 = now_ms();
            omni::matmul_q4_0_q8(w4.data(), rows, cols, xq.data(), xs.data(), y.data());
            const double t2 = now_ms();
            best_f = std::min(best_f, t1 - t0);
            best_i = std::min(best_i, t2 - t1);
        }
        std::printf("| %lld×%lld | Q4_0 | %.2f ms | %.2f ms | %+.0f%% |\n",
                    (long long)rows, (long long)cols, best_f, best_i,
                    (best_i / best_f - 1.0) * 100.0);

        // ---- Q8_0 权重（tied embedding 的输出层就是这种；暂时只有浮点路径）----
        std::vector<omni::block_q8_0> w8(static_cast<size_t>(rows * nb));
        for (auto& b : w8) {
            b.d = omni::fp32_to_fp16(0.0071f);
            for (int j = 0; j < omni::kQK; ++j) {
                st = st * 1103515245u + 12345u;
                b.qs[j] = static_cast<int8_t>((static_cast<int>((st >> 17) & 0xFF)) - 128);
            }
        }
        double best_q8 = 1e18;
        for (int rep = 0; rep < reps; ++rep) {
            const double t0 = now_ms();
            for (int64_t r = 0; r < rows; ++r) {
                y[static_cast<size_t>(r)] = omni::vec_dot_q8_0(
                    w8.data() + r * nb, x.data(), cols);
            }
            best_q8 = std::min(best_q8, now_ms() - t0);
        }
        std::printf("| %lld×%lld | Q8_0 | %.2f ms | — | — |\n",
                    (long long)rows, (long long)cols, best_q8);
    }

    if (vocab > kRowCap) {
        std::printf("\n提示：lm_head 只量了前 %lld 行（线性投影到 %lld 行大约 ×%.1f）。\n",
                    (long long)kRowCap, (long long)vocab,
                    static_cast<double>(vocab) / static_cast<double>(kRowCap));
    }
    std::printf("\n怎么读：整数/浮点 为负才是整数路径更快。x86 上通常是正的（实测不划算），"
                "ARM+dotprod 上应该是负的 —— 这两句都得在目标机器上重新量，别抄。\n");
    return 0;
}
int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc >= 2 && std::string(argv[1]) == "kernel-bench") {
        return cmd_kernel_bench(argc, argv);
    }
    // 帮助与参数检查。
    //
    // 这里原先有两个问题，都是"从干净克隆构建之后才发现"的（自查记录见
    // docs/RELEASE_STATE.md）：
    //
    //   1. `lmhead-bench` 和 `gen` 在下面的分发里**已实现**，但 usage 里没列。
    //      陌生人拿到二进制，`omni_cli` 敲一下看不出这两个命令存在，
    //      等于实现了但没人知道。
    //   2. `kernel-bench` 不加载模型，可它也被 `argc < 3` 的门挡住了 ——
    //      任何人想不带参数先看看能干什么，都会在读到 usage 之前被 return 2。
    //
    // 现在改成：没有参数、或第一个参数是 help/-h/--help 时，打印完整 usage。
    if (argc < 2) {
        std::printf(
            "usage:\n"
            "  omni_cli info    MODEL.omniex                        # 打印模型结构/量化/张量清单\n"
            "  omni_cli run     MODEL.omniex \"text\" [max_tokens]     # 贪心生成\n"
            "  omni_cli gen     MODEL.omniex [max_tokens] [top_k]    # 只走 top-k 采样路径\n"
            "  omni_cli bench   MODEL.omniex [prefill] [decode]      # 单次计时\n"
            "  omni_cli bench-median MODEL [pre] [dec] [n]           # 多次取中位数（推荐）\n"
            "  omni_cli logits   MODEL.omniex [token_id ...]         # 打印 logits / top-k\n"
            "  omni_cli session MODEL [new] [p1,p2,...]              # 验证 KV 前缀复用（TTFT 不随历史增长）\n"
            "  omni_cli lmhead-bench MODEL [pre][dec][rep][chunk]    # 交替 A/B：全量 logits vs 分块 top-k\n"
            "  omni_cli kernel-bench [hidden] [ffn] [vocab] [reps]   # 不加载模型，直接量内核\n"
            "\n"
            "  环境变量：\n"
            "    OMNI_THREADS=8    线程数（默认按大核数）\n"
            "    OMNI_INT_DOT=1    强制开整数点积（x86 缺省关，ARM+dotprod 缺省开）\n"
            "    OMNI_VK=1|mock    开 Vulkan 混合执行（mock 用于无 GPU 环境跑通逻辑）\n");
        return 2;
    }
    {
        const std::string c0 = argv[1];
        if (c0 == "help" || c0 == "-h" || c0 == "--help") {
            std::printf(
                "usage:\n"
                "  omni_cli info    MODEL.omniex                        # 打印模型结构/量化/张量清单\n"
                "  omni_cli run     MODEL.omniex \"text\" [max_tokens]     # 贪心生成\n"
                "  omni_cli gen     MODEL.omniex [max_tokens] [top_k]    # 只走 top-k 采样路径\n"
                "  omni_cli bench   MODEL.omniex [prefill] [decode]      # 单次计时\n"
                "  omni_cli bench-median MODEL [pre] [dec] [n]           # 多次取中位数（推荐）\n"
                "  omni_cli logits   MODEL.omniex [token_id ...]         # 打印 logits / top-k\n"
                "  omni_cli session MODEL [new] [p1,p2,...]              # 验证 KV 前缀复用（TTFT 不随历史增长）\n"
                "  omni_cli lmhead-bench MODEL [pre][dec][rep][chunk]    # 交替 A/B：全量 logits vs 分块 top-k\n"
                "  omni_cli kernel-bench [hidden] [ffn] [vocab] [reps]   # 不加载模型，直接量内核\n"
                "\n"
                "  环境变量：\n"
                "    OMNI_THREADS=8    线程数（默认按大核数）\n"
                "    OMNI_INT_DOT=1    强制开整数点积（x86 缺省关，ARM+dotprod 缺省开）\n"
                "    OMNI_VK=1|mock    开 Vulkan 混合执行（mock 用于无 GPU 环境跑通逻辑）\n");
            return 0;
        }
    }
    if (argc < 3) {
        std::printf("usage:\n  omni_cli info   MODEL.omniex\n"
                    "  omni_cli run    MODEL.omniex \"text\" [max_tokens]\n"
                    "  omni_cli bench  MODEL.omniex [prefill] [decode]\n"
                    "  omni_cli logits  MODEL.omniex [token_id ...]\n"
                    "  omni_cli session MODEL [new] [p1,p2,...]       # 验证 KV 前缀复用（TTFT 不随历史增长）\n"
                    "  omni_cli bench-median MODEL [pre] [dec] [n]    # 多次取中位数（推荐）\n"
                    "  omni_cli kernel-bench [hidden] [ffn] [vocab] [reps]  # 不加载模型，直接量内核\n"
                    "  omni_cli help                                  # 完整帮助\n");
        return 2;
    }
    const std::string cmd = argv[1];
    const std::string path = argv[2];

    omni::Qwen2Runner runner;
    std::string err;
    // 默认线程数：**启动时自标定**，不是写死一个数。
    //
    // ---- 为什么不再写死 ----
    //
    // 这个默认值被改错过两次，两次都"有据可依"，但都只对了一半：
    //
    //   v0.11.0-dev.13 及之前：min(8, 硬件线程数)。
    //       依据是「8 线程 15.0~15.3 tok/s 比 4 线程快 12%」。
    //   v0.11.0-dev.14：改成 1。
    //       依据是 6 轮交替测出 4T/1T = 0.971x、8T/1T = 0.929x（8T 快于 1T 的轮次 0/6）。
    //
    // ---- 真相：结论随机器状态翻转 ----
    //
    // 这台机器有两个吞吐状态（约 3.9 tok/s 的 slow 和约 8.5 tok/s 的 fast，
    // 见 docs/benchmark.md §9.22），两种状态下最优线程数**相反**：
    //
    //   slow 状态（6 轮交替）：4T/1T = 0.971x（2/6 快于 1T）
    //                          8T/1T = 0.929x（0/6）        → 单线程更好
    //   fast 状态（6 轮交替）：4T/1T = 1.109x（6/6 快于 1T）
    //                          8T/1T = 1.060x（6/6）        → 4 线程更好
    //
    // 直接连测也一致：fast 下 4T 稳定 9.34~9.56，1T 稳定 7.93~8.20，
    // 12 次测量无任何交叠，**4T 快约 17%**。
    //
    // 所以"选一个固定默认值"这件事本身是错的 —— 任何一种选择都会在
    // 另一种状态下损失 7~17%。唯一正确的做法是**开跑之前实测一下**。
    //
    // ---- 标定怎么做 ----
    //
    // 用真实权重（第一个含 ffn 的层，最接近 decode 的真实形状）分别跑
    // 1 线程和 4 线程各若干轮，取中位数比较。代价是一次几十毫秒的测量，
    // 相对整轮生成可以忽略。测得的结果可以被 OMNI_THREADS 覆盖。
    //
    // 8 线程永远不选：两种状态下都不如 4 线程（slow 0.929 vs 0.971，
    // fast 1.060 vs 1.109）。它只作为上限保留给手动指定。
    // 默认线程数：**固定 4**。
    //
    // ---- 这个默认值被改错过两次，两次都"有据可依"但都只对了一半 ----
    //
    //   dev.13 及之前：min(8, 硬件线程数)。依据「8 线程比 4 线程快 12%」。
    //   dev.14       ：1。依据 6 轮交替测出 4T/1T=0.971x、8T/1T=0.929x（8T 0/6 更快）—— 但那只在 slow 状态下成立。
    //
    // ---- 真相：结论随机器状态翻转 ----
    //
    // 这台机器有两个吞吐状态（slow ≈3.9 tok/s / fast ≈8.5，见 §9.22），
    // 最优线程数**相反**：
    //
    //   slow（6 轮交替）：4T/1T = 0.971x（2/6 快于 1T）  8T/1T = 0.929x（0/6）→ 1T 好
    //   fast（6 轮交替）：4T/1T = 1.109x（6/6 快于 1T）  8T/1T = 1.060x（6/6）→ 4T 好
    //   fast 直接连测：4T 9.34~9.56，1T 7.93~8.20，12 次无交叠，4T 快约 17%
    //
    // ---- 为什么最后是"固定 4"而不是自标定 ----
    //
    // 试过启动时自标定（真跑一段内核，谁快用谁），**失败了两次**：
    //   版本 A：只测单个 4864x896 GEMV（2.45 MB，全在缓存里）→ fast 下 8 次全选错。
    //   版本 B：放大到 24 层 × 9 张量（≈530 MB，和真实 forward 同量级）→ 仍 7/8 选错。
    //
    // 两次都稳定地偏向单线程，而端到端明确是 4 线程快 10~17%。
    // 说明**合成内核无法可靠预测端到端偏好** —— 真实的每 token 路径里
    // 还有 lm_head（Q8_0，147 MB）、KV cache、norm、采样，
    // 它们的缓存行为合成不出来。继续调标定参数只是在错的方向上打转。
    //
    // 所以回到"固定一个值"，并选**两种状态下的最优折中**：
    //   固定 1T：slow 下 +2.9%，fast 下 -10.9%   → 净亏
    //   固定 4T：slow 下 -2.9%，fast 下 +10.9%   → 净赚（且 fast 是常态）
    //   固定 8T：slow -7.1%，fast -5.2%          → 两头都亏
    // 4T 是唯一在两种状态下都不算最差的选项，且 fast 状态下收益远大于 slow 下的损失。
    //
    // 如果将来在别的机器上发现 1T 更优，或者能做出**端到端**的自标定
    // （而不是合成内核），再改这里。OMNI_THREADS 始终可以手动覆盖。
#if defined(__ANDROID__)
    int threads = 4;   // SM8550 实测 4 线程最优，5 线程反而更慢（另一台机器）
#else
    // x86 桌面：本机（8 vCPU）实测 4T 19.77 / 6T 23.01（+16.4%）/ 8T 22.18（回落）。
    // 手机侧的 4T 结论来自完全不同的机器（slow/fast 状态），不能搬到 x86 上。
    int threads = 6;
#endif
    if (const char* env = std::getenv("OMNI_THREADS")) {
        const int v = std::atoi(env);
        if (v > 0) threads = v;
    }
    // OMNI_BATCH 可覆盖 prefill 批大小（默认 64）：用来量"批更大是否还划算"
    int batch = runner.batch_cap();
    if (const char* env = std::getenv("OMNI_BATCH")) {
        const int v = std::atoi(env);
        if (v > 0) batch = v;
    }
    if (!runner.load(path, threads, 4096, &err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    runner.set_batch_cap(batch);

    // OMNI_VK=1     -> 真实 Vulkan（没有 loader/设备就自动退回 CPU）
    // OMNI_VK=mock  -> 用 mock 后端走完整混合调度（无 GPU 也能验证调度正确性）
    if (const char* vk = std::getenv("OMNI_VK"); vk && *vk && std::strcmp(vk,"0") != 0) {
        std::unique_ptr<omni::AccelBackend> backend;
        if (std::strcmp(vk, "mock") == 0) {
            backend = omni::make_mock_backend();
        } else if (std::strcmp(vk,"1") != 0) {
            std::fprintf(stderr,"OMNI_VK expects 0, 1 or mock\n"); return 2;
        } else {
            backend = omni::make_vulkan_backend();
        }
        if (backend && backend->init(&err)) {
            std::fprintf(stderr, "[omni] accel: %s (%s) uma=%d hostmem=%d align=%llu\n",
                         backend->info().device.c_str(), backend->info().api.c_str(),
                         int(backend->info().uma), int(backend->info().external_host_memory),
                         (unsigned long long)backend->info().min_host_align);
            if (!runner.enable_gpu(backend.get(), &err)) {
                std::fprintf(stderr, "[omni] GPU 未启用：%s（继续纯 CPU）\n", err.c_str());
            }
            g_backend = std::move(backend);
        } else {
            std::fprintf(stderr, "[omni] 无可用加速后端：%s（继续纯 CPU）\n",
                         err.empty() ? "backend init failed" : err.c_str());
        }
    }
    if (cmd == "info") return cmd_info(runner);
    if (cmd == "run") {
        const std::string prompt = argc > 3 ? argv[3] : "hello";
        const int max_tokens = argc > 4 ? std::atoi(argv[4]) : 32;
        return cmd_run(runner, prompt, max_tokens);
    }
    if (cmd == "logits") {
        std::vector<int32_t> toks;
        for (int i = 3; i < argc; ++i) toks.push_back(static_cast<int32_t>(std::atoi(argv[i])));
        if (toks.empty()) toks = {1, 2, 3};
        return cmd_logits(runner, toks);
    }
    if (cmd == "gen") {
        const std::string csv = argc > 3 ? argv[3] : "1,2,3";
        const int max_tokens = argc > 4 ? std::atoi(argv[4]) : 16;
        const float temp = argc > 5 ? static_cast<float>(std::atof(argv[5])) : 0.0f;
        return cmd_gen(runner, csv, max_tokens, temp);
    }
    if (cmd == "session") {
        // omni_cli session MODEL [new_len] [prefix1,prefix2,...]
        const int new_len = argc > 3 ? std::atoi(argv[3]) : 32;
        std::vector<int> prefixes;
        if (argc > 4) {
            std::string spec = argv[4];
            size_t pos = 0;
            while (pos <= spec.size()) {
                const size_t comma = spec.find(',', pos);
                const std::string tok = spec.substr(pos, comma == std::string::npos ? std::string::npos
                                                                                  : comma - pos);
                if (!tok.empty()) {
                    const int v = std::atoi(tok.c_str());
                    if (v > 0) prefixes.push_back(v);
                }
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
        if (prefixes.empty()) prefixes = {64, 256, 512, 1024};
        return cmd_session(runner, prefixes, new_len < 1 ? 1 : new_len);
    }
    if (cmd == "lmhead-bench") {
        // omni_cli lmhead-bench MODEL [prefill] [decode] [repeat] [chunk]
        // 交替 A/B：每轮先跑"全量 logits + 外部 argmax"再跑"分块 top-k"，避开时段漂移。
        const int pre = argc > 3 ? std::atoi(argv[3]) : 16;
        const int dec = argc > 4 ? std::atoi(argv[4]) : 24;
        const int rep = argc > 5 ? std::atoi(argv[5]) : 5;
        const int chunk = argc > 6 ? std::atoi(argv[6]) : 2048;
        for (int round = 0; round < 3; ++round) {
            run_bench_variant(runner, pre, dec, rep, 0, "full_logits");
            run_bench_variant(runner, pre, dec, rep, chunk, "chunked_topk");
        }
        return 0;
    }
    if (cmd == "bench" || cmd == "bench-median") {
        const int pre = argc > 3 ? std::atoi(argv[3]) : 32;
        const int dec = argc > 4 ? std::atoi(argv[4]) : 64;
        if (cmd == "bench-median") {
            const int rep = argc > 5 ? std::atoi(argv[5]) : 5;
            return cmd_bench_repeat(runner, pre, dec, rep < 1 ? 1 : rep);
        }
        int rc=cmd_bench(runner,pre,dec); if(auto st=runner.hybrid_stats()) std::fprintf(stderr,"hybrid calls=%llu failures=%llu rows=%lld\n",(unsigned long long)st->gpu_calls,(unsigned long long)st->gpu_failures,(long long)st->gpu_rows); return rc;
    }
    std::fprintf(stderr, "unknown command: %s\n", cmd.c_str());
    return 2;
}
