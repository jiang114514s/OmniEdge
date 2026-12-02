// android_app/app/src/main/cpp/omni_jni.cpp
// -----------------------------------------------------------------------------
// JNI 胶水层：把 core_engine（C++17）暴露给 Kotlin。
//
// 这一层刻意很薄，因为它必须"零额外开销"：
//   * 不拷贝 logits（native 内部持有 std::vector）
//   * 不逐 token 调 JNI 建对象（回调只传 int）
//   * 不在热路径上 malloc（Qwen2Runner 的缓冲全部预分配）
//
// 与 Kotlin 的对应关系见 OmniEngine.kt 末尾的 external 声明。
// -----------------------------------------------------------------------------
#include <android/log.h>

#include "omni/omni_proc.h"
#include <jni.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "omni/omni_affinity.h"
#include "omni/omni_graph.h"
#include "omni/omni_types.h"

namespace {

struct Session {
    omni::Qwen2Runner runner;
    int max_ctx = 2048;
    int vocab = 0;
    int pos = 0;                       // 下一个要写入的绝对位置
    int eos_id = -1;                   // 从 META 里解析出来的 eos（不同模型不同，不能写死）
    std::vector<float> logits;
    std::mt19937 rng{20250101u};
};

// 极简 JSON 取值：只找 "eos_token_id": 12345 这种数字字段。
// 不引第三方 JSON 库是刻意的：JNI 层多一个依赖就多一份崩溃面。
int parse_eos_from_meta(const char* meta, size_t n) {
    if (!meta || n == 0) return -1;
    const std::string s(meta, meta + n);
    const std::string key = "\"eos_token_id\"";
    size_t p = s.find(key);
    while (p != std::string::npos) {
        size_t q = s.find_first_of("0123456789", p);
        if (q == std::string::npos) return -1;
        // 只接受紧跟在冒号后的数字（避免误抓别的字段）
        const size_t colon = s.find(':', p);
        if (colon != std::string::npos && q > colon && q - colon < 8) {
            return std::atoi(s.c_str() + q);
        }
        p = s.find(key, p + 1);
    }
    return -1;
}

Session* as_session(jlong handle) { return reinterpret_cast<Session*>(handle); }

std::string jstr(JNIEnv* env, jstring s) {
    if (!s) return {};
    const char* raw = env->GetStringUTFChars(s, nullptr);
    std::string out = raw ? raw : "";
    env->ReleaseStringUTFChars(s, raw);
    return out;
}

// ---------------------------------------------------------------------------
// 采样：temperature -> top-k -> top-p -> 轮盘赌
// 固定 rng 种子，同 prompt 同参数可复现（benchmark 需要）。
// ---------------------------------------------------------------------------
int sample_token(const float* logits, int n, float temperature, int top_k, float top_p,
                 std::mt19937& rng) {
    if (temperature <= 0.0f) {
        return static_cast<int>(std::max_element(logits, logits + n) - logits);   // greedy
    }
    float mx = logits[0];
    for (int i = 1; i < n; ++i) mx = std::max(mx, logits[i]);

    std::vector<std::pair<float, int>> probs(static_cast<size_t>(n));
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const float p = std::exp((logits[i] - mx) / temperature);
        probs[static_cast<size_t>(i)] = {p, i};
        sum += p;
    }
    if (top_k > 0 && top_k < n) {
        std::partial_sort(probs.begin(), probs.begin() + top_k, probs.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        probs.resize(static_cast<size_t>(top_k));
        sum = 0.0;
        for (auto& p : probs) sum += p.first;
    }
    // top-p（nucleus）：按概率降序累加，超过阈值就截断
    std::sort(probs.begin(), probs.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    if (top_p > 0.0f && top_p < 1.0f) {
        double acc = 0.0;
        size_t keep = 0;
        for (; keep < probs.size(); ++keep) {
            acc += probs[keep].first / sum;
            if (acc >= top_p) { ++keep; break; }
        }
        probs.resize(std::max<size_t>(1, keep));
        sum = 0.0;
        for (auto& p : probs) sum += p.first;
    }
    std::uniform_real_distribution<double> dist(0.0, sum);
    double r = dist(rng);
    for (const auto& p : probs) {
        r -= p.first;
        if (r <= 0.0) return p.second;
    }
    return probs.back().second;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_omniedge_demo_OmniEngine_nativeLoad(JNIEnv* env, jobject /*thiz*/,
                                            jstring path, jint n_threads, jint max_context) {
    auto* s = new Session();
    s->max_ctx = max_context;
    std::string err;
    if (!s->runner.load(jstr(env, path), n_threads, max_context, &err)) {
        __android_log_print(ANDROID_LOG_ERROR, "Omni", "load failed: %s", err.c_str());
        delete s;
        return 0;
    }
    s->vocab = s->runner.vocab_size();
    s->logits.resize(static_cast<size_t>(s->vocab));
    s->eos_id = parse_eos_from_meta(s->runner.file().meta_json(),
                                    static_cast<size_t>(s->runner.file().meta_size()));
    // 这一行以前把 pool().size()（线程数）打印在 kv_pages_peak_alloc 标签后面，
    // 日志和 README 引用的格式也对不上。现在逐项打真数据：
    //   rss=  加载后进程 VmRSS（验证 mmap 没有 copy 成 2 倍）
    //   cpus= 每个 worker 实际落核（sched_getcpu 采样，-1=取不到）
    const omni::RunStats& ls = s->runner.stats();
    std::string cpu_list;
    for (int c : s->runner.sampled_cpus()) {
        if (!cpu_list.empty()) cpu_list += ",";
        cpu_list += (c < 0 ? std::string("?") : std::to_string(c));
    }
    __android_log_print(ANDROID_LOG_INFO, "Omni",
                        "loaded: threads=%d big_cores=%zu mmap=%zu MB rss=%llu KB cpus=[%s]",
                        s->runner.n_threads(), s->runner.pool().topology().big_cores.size(),
                        s->runner.file().file_size() / (1024 * 1024),
                        (unsigned long long)(ls.rss_after_kb ? ls.rss_after_kb : omni::proc_rss_kb()),
                        cpu_list.c_str());
    return reinterpret_cast<jlong>(s);
}

JNIEXPORT jboolean JNICALL
Java_com_omniedge_demo_OmniEngine_nativeGenerate(JNIEnv* env, jobject /*thiz*/, jlong handle,
                                                jintArray tokens, jint max_tokens,
                                                jfloat temperature, jint top_k, jfloat top_p,
                                                jobject sink) {
    Session* s = as_session(handle);
    if (!s || !tokens || !sink) return JNI_FALSE;

    jclass sink_cls = env->GetObjectClass(sink);
    jmethodID on_token = env->GetMethodID(sink_cls, "onToken", "(I)V");
    if (!on_token) return JNI_FALSE;

    const jsize n = env->GetArrayLength(tokens);
    std::vector<int32_t> ids(static_cast<size_t>(n));
    env->GetIntArrayRegion(tokens, 0, n, ids.data());

    // 上下文剩余空间不足时，保留尾部（最近对话），丢掉最老的前缀
    if (s->pos + n + max_tokens > s->max_ctx) {
        s->runner.reset(0);
        s->pos = 0;
    }

    if (!s->runner.prefill(ids.data(), static_cast<int>(n), &s->logits)) return JNI_FALSE;
    s->pos += static_cast<int>(n);

    for (int i = 0; i < max_tokens; ++i) {
        if (s->pos >= s->max_ctx) break;
        const int next = sample_token(s->logits.data(), s->vocab, temperature, top_k, top_p,
                                      s->rng);
        env->CallVoidMethod(sink, on_token, static_cast<jint>(next));
        if (env->ExceptionCheck()) { env->ExceptionClear(); break; }

        // 终止条件用 META 里的 eos（Qwen2.5 = 151645）；解析不到时退化为 Qwen 的默认值
        if (next == (s->eos_id >= 0 ? s->eos_id : 151645)) break;

        if (!s->runner.decode(next, s->pos, &s->logits)) break;
        s->pos += 1;
    }
    return JNI_TRUE;
}

JNIEXPORT jstring JNICALL
Java_com_omniedge_demo_OmniEngine_nativeBenchmark(JNIEnv* env, jobject /*thiz*/, jlong handle,
                                                 jint warmup, jint steps) {
    Session* s = as_session(handle);
    if (!s) return env->NewStringUTF("{}");

    s->runner.reset(0);
    std::vector<int32_t> warm(static_cast<size_t>(warmup), 100);
    s->runner.prefill(warm.data(), warmup, &s->logits);
    s->pos = warmup;

    const double before = s->runner.stats().decode_ms;
    const int before_tokens = s->runner.stats().decode_tokens;
    for (int i = 0; i < steps && s->pos < s->max_ctx; ++i) {
        const int next = sample_token(s->logits.data(), s->vocab, 0.0f, 1, 1.0f, s->rng);
        s->runner.decode(next, s->pos, &s->logits);
        s->pos += 1;
    }
    const double dt = s->runner.stats().decode_ms - before;
    const int dn = s->runner.stats().decode_tokens - before_tokens;

    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "{\"prefill_ms\": %.1f, \"decode_ms\": %.1f, \"decode_tokens\": %d, "
                  "\"tok_per_sec\": %.2f, \"threads\": %d, \"kv_pages_peak\": %d}",
                  s->runner.stats().prefill_ms, dt, dn,
                  dn > 0 ? dn * 1000.0 / dt : 0.0, s->runner.n_threads(),
                  s->runner.stats().kv_pages_peak);
    return env->NewStringUTF(buf);
}

JNIEXPORT void JNICALL
Java_com_omniedge_demo_OmniEngine_nativeReset(JNIEnv* /*env*/, jobject /*thiz*/, jlong handle,
                                             jint keep_prefix) {
    Session* s = as_session(handle);
    if (!s) return;
    s->runner.reset(keep_prefix);
    s->pos = keep_prefix;
}

JNIEXPORT jstring JNICALL
Java_com_omniedge_demo_OmniEngine_nativeStats(JNIEnv* env, jobject /*thiz*/, jlong handle) {
    Session* s = as_session(handle);
    if (!s) return env->NewStringUTF("{}");
    const auto& st = s->runner.stats();
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "{\"ttft_ms\": %.1f, \"decode_ms\": %.1f, \"decode_tokens\": %d, "
                  "\"tok_per_sec\": %.2f, \"pos\": %d, \"threads\": %d, "
                  "\"dispatch\": %llu}",
                  st.ttft_ms(), st.decode_ms, st.decode_tokens, st.tok_per_sec(),
                  s->pos, s->runner.n_threads(),
                  static_cast<unsigned long long>(s->runner.pool().dispatch_count()));
    return env->NewStringUTF(buf);
}

JNIEXPORT jstring JNICALL
Java_com_omniedge_demo_OmniEngine_nativeInfo(JNIEnv* env, jobject /*thiz*/, jlong handle) {
    Session* s = as_session(handle);
    if (!s) return env->NewStringUTF("");
    const auto& h = s->runner.file().header();
    const auto& topo = s->runner.pool().topology();
    std::ostringstream os;
    os << "layers=" << h.n_layer << " hidden=" << h.hidden
       << " heads=" << h.n_head << "/" << h.n_kv_head
       << " vocab=" << h.vocab_size
       << " threads=" << s->runner.n_threads()
       << " big_cores=" << topo.big_cores.size()
       << " mmap=" << (s->runner.file().file_size() / (1024 * 1024)) << "MB"
       << " kv=" << (s->runner.stats().kv_pages_peak) << "pages";
    return env->NewStringUTF(os.str().c_str());
}

JNIEXPORT jbyteArray JNICALL
Java_com_omniedge_demo_OmniEngine_nativeMeta(JNIEnv* env, jobject /*thiz*/, jlong handle) {
    Session* s = as_session(handle);
    if (!s) return nullptr;
    const char* meta = s->runner.file().meta_json();
    const jsize n = static_cast<jsize>(s->runner.file().meta_size());
    jbyteArray out = env->NewByteArray(n);
    env->SetByteArrayRegion(out, 0, n, reinterpret_cast<const jbyte*>(meta));
    return out;
}

JNIEXPORT void JNICALL
Java_com_omniedge_demo_OmniEngine_nativeFree(JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
    delete as_session(handle);
}

}  // extern "C"
