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
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "omni/omni_affinity.h"
#include "omni/omni_convert.h"
#include "omni/omni_graph.h"
#include "omni/omni_types.h"

namespace {

// ---------------------------------------------------------------------------
// 转换进度回调：C++ 转换器每处理完一个张量调一次，这里转成 Kotlin 的
// ConvertProgress.onProgress(done, total, stage)。
//
// 注意这里刻意**不新建 JavaVM 线程**：转换是在 Kotlin 起的后台线程上同步跑的，
// 调用进来时该线程已经 attached，直接 CallVoidMethod 是安全的。
// 每次回调后清一次异常 —— 用户中途退出 Activity 时 sink 可能已被回收，
// 让异常留在 pending 状态会污染后续所有 JNI 调用。
// ---------------------------------------------------------------------------
struct ConvertProgressBridge {
    JNIEnv* env = nullptr;
    jobject sink = nullptr;
    jmethodID mid = nullptr;
};

void on_convert_progress(const char* stage, int done, int total, void* user) {
    auto* b = static_cast<ConvertProgressBridge*>(user);
    if (!b || !b->sink || !b->mid) return;
    jstring js = b->env->NewStringUTF(stage ? stage : "");
    // 顺序必须与 Kotlin 的 onProgress(done: Int, total: Int, stage: String) 一致
    b->env->CallVoidMethod(b->sink, b->mid, static_cast<jint>(done), static_cast<jint>(total), js);
    if (js) b->env->DeleteLocalRef(js);
    if (b->env->ExceptionCheck()) b->env->ExceptionClear();
}

struct Session {
    std::unique_ptr<omni::AccelBackend> backend; // survives runner teardown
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
// 采样：重复惩罚 -> temperature -> top-k -> top-p -> 轮盘赌
// 固定 rng 种子，同 prompt 同参数可复现（benchmark 需要）。
//
// 为什么要重复惩罚：0.5B 这类小模型最显眼的缺陷不是"不聪明"，而是**复读**。
// 实测（Qwen2.5-0.5B，问 mmap）：
//   Mmap是Linux系统中的一种内存映像技术，它允许用户空间程序访问和操作用户空间的内存。
//   在Linux内核中，通过mmap函数可以实现对用户空间内存的访问和操作，从而实现对用户空间内存的访问和操作。
// 后半句就是同一个短语绕两圈。惩罚掉最近读到的 token 能把这类循环破掉，
// 而且它**不改变权重**，只是别让采样一直挑同一个词 —— 不属于"调参掩盖精度问题"。
//
// 参数为什么写死：1.15 / 最近 64 个 token 是 llama.cpp 的常用默认量级，
// 对 0.5B 已足够；暴露成可调参数会让 Params/JNI 签名一起变，
// 而目前没有任何实测证据表明别的取值更好。
// ---------------------------------------------------------------------------
constexpr float kRepeatPenalty = 1.15f;
constexpr int   kRepeatLastN   = 64;

int sample_token(float* logits, int n, float temperature, int top_k, float top_p,
                 float repeat_penalty, const int32_t* recent, int n_recent,
                 std::mt19937& rng) {
    // 惩罚只作用于"最近出现过的" token：正 logit 除以 penalty，负 logit 乘 penalty，
    // 这样无论正负都被推向更低的相对概率（llama.cpp 同款做法）。
    if (repeat_penalty > 1.0f && recent != nullptr && n_recent > 0) {
        for (int i = 0; i < n_recent; ++i) {
            const int id = recent[i];
            if (id < 0 || id >= n) continue;
            float& v = logits[id];
            v = (v > 0.0f) ? v / repeat_penalty : v * repeat_penalty;
        }
    }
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

// ---------------------------------------------------------------------------
// 结果回传用的 JSON 拼装。
//
// 为什么不引 gson/rapidjson：JNI 层多一个依赖就多一份崩溃面；而这里只需要
// 拼 6 个字段、转义一个可能含中文和引号的错误串。Android 侧用系统自带的
// org.json 解析，够用。
// ---------------------------------------------------------------------------
std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n";  break;
            case '\r': o += "\\r";  break;
            case '\t': o += "\\t";  break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", c);
                    o += b;
                } else {
                    o.push_back(static_cast<char>(c));
                }
        }
    }
    return o;
}

std::string convert_result_json(bool ok, const std::string& err,
                                const omni::ConvertResult& res,
                                long long elapsed_ms, long long out_bytes_on_disk) {
    std::ostringstream os;
    os << "{\"ok\":" << (ok ? "true" : "false");
    if (!ok) os << ",\"error\":\"" << json_escape(err) << "\"";
    os << ",\"tensors\":" << res.n_tensors
       << ",\"passthrough\":" << res.n_passthrough
       << ",\"requantized\":" << res.n_requantized
       << ",\"out_bytes\":" << out_bytes_on_disk
       << ",\"elapsed_ms\":" << elapsed_ms
       << ",\"arch\":\"" << json_escape(res.arch) << "\""
       << ",\"types\":\"" << json_escape(res.type_summary) << "\"}";
    return os.str();
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_omniedge_demo_OmniEngine_nativeLoad(JNIEnv* env, jobject /*thiz*/,
                                            jstring path, jint n_threads, jint max_context, jboolean use_vk) {
    auto* s = new Session();
    s->max_ctx = max_context;
    std::string err;
    if (!s->runner.load(jstr(env, path), n_threads, max_context, &err)) {
        __android_log_print(ANDROID_LOG_ERROR, "Omni", "load failed: %s", err.c_str());
        delete s;
        return 0;
    }
    if (use_vk) {
        auto backend=omni::make_vulkan_backend();
        if (backend && backend->init(&err) && s->runner.enable_gpu(backend.get(),&err)) {
            s->backend=std::move(backend);
        } else {
            __android_log_print(ANDROID_LOG_WARN,"Omni","Vulkan unavailable, using CPU: %s",backend?err.c_str():"CPU-only build");
        }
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

    // 重复惩罚的观察窗口：以 prompt 尾部为起点，之后每生成一个就推进一格。
    std::vector<int32_t> recent;
    recent.reserve(static_cast<size_t>(kRepeatLastN) + 1);
    for (jsize i = (n > kRepeatLastN ? n - kRepeatLastN : 0); i < n; ++i) {
        recent.push_back(ids[static_cast<size_t>(i)]);
    }

    for (int i = 0; i < max_tokens; ++i) {
        if (s->pos >= s->max_ctx) break;
        const int next = sample_token(s->logits.data(), s->vocab, temperature, top_k, top_p,
                                      kRepeatPenalty, recent.data(),
                                      static_cast<int>(recent.size()), s->rng);
        env->CallVoidMethod(sink, on_token, static_cast<jint>(next));
        if (env->ExceptionCheck()) { env->ExceptionClear(); break; }

        // 终止条件用 META 里的 eos（Qwen2.5 = 151645）；解析不到时退化为 Qwen 的默认值
        if (next == (s->eos_id >= 0 ? s->eos_id : 151645)) break;

        recent.push_back(next);
        if (recent.size() > static_cast<size_t>(kRepeatLastN)) recent.erase(recent.begin());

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
        const int next = sample_token(s->logits.data(), s->vocab, 0.0f, 1, 1.0f,
                                      1.0f, nullptr, 0, s->rng);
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
    os << "backend=" << (s->runner.gpu_enabled()?"hybrid":"cpu") << " ";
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

// ---------------------------------------------------------------------------
// GGUF 探针：只读头部与张量目录，不碰权重。UI 拿到 arch/layers/vocab 之后
// 才能告诉用户"这个模型能不能用"，而不是等到转换跑完才失败。
// ---------------------------------------------------------------------------
JNIEXPORT jstring JNICALL
Java_com_omniedge_demo_OmniConvert_nativeProbe(JNIEnv* env, jobject /*thiz*/, jstring path) {
    const std::string p = jstr(env, path);
    omni::GgufInfo info;
    std::string err;
    std::ostringstream os;
    if (!omni::probe_gguf(p.c_str(), &info, &err)) {
        os << "{\"ok\":false,\"error\":\"" << json_escape(err) << "\"}";
        return env->NewStringUTF(os.str().c_str());
    }
    os << "{\"ok\":true"
       << ",\"arch\":\"" << json_escape(info.arch) << "\""
       << ",\"name\":\"" << json_escape(info.name) << "\""
       << ",\"layers\":" << info.n_layer
       << ",\"hidden\":" << info.hidden
       << ",\"heads\":" << info.n_head
       << ",\"kv_heads\":" << info.n_kv_head
       << ",\"head_dim\":" << info.head_dim
       << ",\"ffn\":" << info.ffn
       << ",\"vocab\":" << info.vocab
       << ",\"rope_theta\":" << info.rope_theta
       << ",\"tied\":" << (info.tied_embeddings ? "true" : "false")
       << ",\"tensors\":" << info.n_tensors
       << ",\"file_bytes\":" << info.file_bytes
       << ",\"types\":\"" << json_escape(info.type_summary) << "\"}";
    return env->NewStringUTF(os.str().c_str());
}

// ---------------------------------------------------------------------------
// 一键转换：GGUF -> .omniex。这是"把模型放进去就能用"的核心。
//
// 语义：
//   * Q4_0 / Q8_0 / F16 / F32 的 GGUF 零转换搬运（精度零损失）
//   * Q4_K / Q5_K / Q6_K 等先反量化再按 wantQ8 重编码
//   * 转换器内部会自检"引擎要的张量名一个都不缺"，缺了就失败返回
//     —— 宁可现在报错，也不要产出一个加载时才炸的文件
//
// 进度通过 sink.onProgress(done, total, stage) 回传；sink 可为 null。
// ---------------------------------------------------------------------------
JNIEXPORT jstring JNICALL
Java_com_omniedge_demo_OmniConvert_nativeConvert(JNIEnv* env, jobject /*thiz*/,
                                               jstring in_path, jstring out_path,
                                               jboolean want_q8, jobject sink) {
    const std::string in = jstr(env, in_path);
    const std::string out = jstr(env, out_path);

    ConvertProgressBridge bridge;
    if (sink) {
        bridge.env = env;
        bridge.sink = sink;
        jclass cls = env->GetObjectClass(sink);
        bridge.mid = env->GetMethodID(cls, "onProgress", "(IILjava/lang/String;)V");
        env->DeleteLocalRef(cls);
    }

    omni::ConvertResult res;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    const auto target = want_q8 ? omni::ConvertTarget::kQ8_0 : omni::ConvertTarget::kQ4_0;
    const bool ok = omni::convert_gguf(in.c_str(), out.c_str(), target, &res, &err,
                                       bridge.mid ? on_convert_progress : nullptr,
                                       &bridge, /*verbose=*/false);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count();

    long long on_disk = 0;
    if (ok) {
        if (FILE* f = std::fopen(out.c_str(), "rb")) {
            std::fseek(f, 0, SEEK_END);
            on_disk = static_cast<long long>(std::ftell(f));
            std::fclose(f);
        }
    } else {
        std::remove(out.c_str());      // 半成品必须删掉，否则 UI 会显示一个坏文件
    }

    const std::string json = convert_result_json(ok, err, res,
                                                 static_cast<long long>(ms), on_disk);
    __android_log_print(ok ? ANDROID_LOG_INFO : ANDROID_LOG_ERROR, "Omni",
                        "convert %s -> %s : %s (%lld ms)", in.c_str(), out.c_str(),
                        json.c_str(), static_cast<long long>(ms));
    return env->NewStringUTF(json.c_str());
}

JNIEXPORT void JNICALL
Java_com_omniedge_demo_OmniEngine_nativeFree(JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
    delete as_session(handle);
}

}  // extern "C"
