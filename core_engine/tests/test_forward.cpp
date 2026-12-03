// core_engine/tests/test_forward.cpp
// -----------------------------------------------------------------------------
// 跨语言数值对齐测试：加载 .omniex（可传 --tiny 用 models/tiny.omniex），
// 跑固定 token 序列，打印 logits。由 tests/run_all.py 与 converter/omni_ref.py 比对。
//
// 构建（无 cmake 时也可以直接编）：
//   g++ -std=c++17 -O2 -Iinclude tests/test_forward.cpp src/*.cpp -o test_forward -lpthread
// 运行：
//   ./test_forward ../models/tiny.omniex 1 2 3
// -----------------------------------------------------------------------------
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "omni/omni_graph.h"

// ---------------------------------------------------------------------------
// record_check：**记录型**断言，不是装饰性打印。
//
// 为什么每个测试都要这一套（v0.11.1 的闸门整改）：
//   ci_cpp 以前对 test_forward 打印的是 "运行 PASS [OK]x0" —— PASS 的唯一来源是
//   进程退出码 0，而这份测试里一条 check() 都没有。断言被删光、或者某个失败分支
//   只 printf 不 return 1，CI 照样是绿的。而"AVX2 构建 vs 标量构建 logits 是否一致"
//   这个唯一的 SIMD 正确性证据，此前只是 ci_cpp 里的一行 printf，不是断言。
//
// 三个计数都在**运行时**累计，退出时打印 [CHECK-SITES] <调用次数>：
//   ci_cpp 拿它跟 [OK]+[FAIL]+[SKIP] 的条数比 —— 两边来自同一个运行时，
//   才叫自检。若用"另一个脚本正则数源码"去校验，等于用一个可能错的量校验另一个量。
// ---------------------------------------------------------------------------
namespace {
int g_ok = 0, g_fail = 0, g_skip = 0, g_sites = 0;

void report(bool cond, const char* what, const char* detail = nullptr) {
    ++g_sites;
    if (cond) { ++g_ok; std::printf("  [ OK ] %s\n", what); }
    else {
        ++g_fail;
        std::printf("  [FAIL] %s%s%s\n", what, detail ? "  " : "", detail ? detail : "");
    }
}

void skip(const char* what, const char* why) {
    ++g_sites;
    ++g_skip;
    std::printf("  [SKIP] %s：%s\n", what, why);
}

int finish() {
    std::printf("\n[CHECK-SITES] %d  ([OK] %d / [FAIL] %d / [SKIP] %d)\n",
                g_sites, g_ok, g_fail, g_skip);
    if (g_skip > 0) {
        std::printf("\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
                    "!! 警告：本次有 %d 条 SKIP —— 闸门不完整，不能当作通过。        !!\n"
                    "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n", g_skip);
    }
    std::printf("\n%s（%d 个失败，%d 条跳过）\n", g_fail == 0 && g_skip == 0 ? "全部通过" : "存在失败或跳过",
                g_fail, g_skip);
    std::fflush(stdout);
    return (g_fail == 0 && g_skip == 0) ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_forward MODEL.omniex [token_id ...]\n");
        return 2;
    }
    const std::string path = argv[1];
    std::vector<int32_t> tokens;
    for (int i = 2; i < argc; ++i) tokens.push_back(static_cast<int32_t>(std::atoi(argv[i])));
    if (tokens.empty()) tokens = {1, 2, 3};

    omni::Qwen2Runner runner;
    std::string err;
    if (!runner.load(path, 2, 512, &err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        std::printf("  [FAIL] 加载模型 %s\n", path.c_str());
        ++g_sites;
        ++g_fail;
        return finish();
    }
    report(true, "加载 .omniex 模型");

    std::vector<float> logits;
    if (!runner.prefill(tokens.data(), static_cast<int>(tokens.size()), &logits)) {
        std::fprintf(stderr, "prefill failed\n");
        ++g_sites;
        ++g_fail;
        std::printf("  [FAIL] prefill 返回 false\n");
        return finish();
    }
    report(true, "prefill 返回 true");
    report(logits.size() == static_cast<size_t>(runner.vocab_size()),
           "logits 长度 == vocab_size");

    // 有限性：NaN/Inf 会让"max|diff|"这种判据永远为假（NaN 比较恒假），必须先挡住。
    bool finite = true;
    double maxabs = 0.0;
    for (float v : logits) {
        if (!std::isfinite(v)) { finite = false; break; }
        maxabs = std::fmax(maxabs, std::fabs(double(v)));
    }
    report(finite, "所有 logits 都是有限值（无 NaN/Inf）");
    // 上界 1e4：0.5B 模型的 logits 实测在 ±30 量级，1e4 是"数值炸了"的粗网。
    char buf[128];
    std::snprintf(buf, sizeof(buf), "max|logit|=%.3e", maxabs);
    report(maxabs < 1e4, "logits 量级正常（< 1e4）", buf);

    // argmax：与"逐 token 解码"无关，这里只保证能算出一个确定的下标，
    // 供 ci_cpp 的 avx2-vs-标量对比当稳定指纹用。
    int arg = 0;
    for (size_t i = 1; i < logits.size(); ++i) if (logits[i] > logits[static_cast<size_t>(arg)]) arg = static_cast<int>(i);
    report(arg >= 0 && arg < static_cast<int>(logits.size()), "argmax 落在 [0, vocab)");

    std::printf("LOGITS %zu\n", logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        std::printf("%.6f", logits[i]);
        std::printf(i + 1 == logits.size() ? "\n" : " ");
    }
    return finish();
}
