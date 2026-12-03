// core_engine/tests/test_prefill_parity.cpp
// -----------------------------------------------------------------------------
// 回归测试：批量 prefill 与逐 token 解码必须给出相同的 logits。
//
// 为什么必须单独测：批量化把"每一行权重只解包一次、服务 T 个 token"，
// 一旦某处（RoPE 位置、KV 页写入顺序、bias 加法）写错，症状是"输出变差但不崩"，
// 靠肉眼读代码几乎发现不了。
//
//   ./test_prefill_parity ../models/tiny.omniex
// -----------------------------------------------------------------------------
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "omni/omni_graph.h"

// record_check / skip / finish 的说明见 test_forward.cpp 顶部（同一套约定）：
// 三条计数在运行时累计，退出时打印 [CHECK-SITES]，ci_cpp 用它与 [OK]+[FAIL]+[SKIP] 对账。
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
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) {
        std::printf("usage: test_prefill_parity MODEL.omniex [token ...]\n");
        return 2;
    }
    std::vector<int32_t> tokens;
    for (int i = 2; i < argc; ++i) tokens.push_back(static_cast<int32_t>(std::atoi(argv[i])));
    if (tokens.empty()) tokens = {1, 2, 3};

    std::string err;
    omni::Qwen2Runner runner;
    if (!runner.load(argv[1], 2, 512, &err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        ++g_sites; ++g_fail;
        std::printf("  [FAIL] 加载模型 %s\n", argv[1]);
        return finish();
    }
    report(true, "加载 .omniex 模型");

    std::vector<float> batched;
    if (!runner.prefill(tokens.data(), static_cast<int>(tokens.size()), &batched)) {
        ++g_sites; ++g_fail;
        std::printf("  [FAIL] prefill 返回 false\n");
        return finish();
    }

    // 逐 token 路径：reset 后自己喂
    runner.reset(0);
    std::vector<float> step;
    bool step_ok = true;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (!runner.decode(tokens[i], static_cast<int>(i), &step)) { step_ok = false; break; }
    }
    report(step_ok, "逐 token 解码全部返回 true");

    double max_diff = 0.0;
    int arg_b = 0, arg_s = 0;
    for (size_t i = 0; i < batched.size(); ++i) {
        max_diff = std::fmax(max_diff, std::fabs(double(batched[i]) - double(step[i])));
        if (batched[i] > batched[arg_b]) arg_b = static_cast<int>(i);
        if (step[i] > step[arg_s]) arg_s = static_cast<int>(i);
    }
    std::printf("logits=%zu  max|diff|=%.3e  argmax batch=%d step=%d\n",
                batched.size(), max_diff, arg_b, arg_s);
    // 上界写死在断言里，失败时打印实际值（不是留在注释里）。
    //
    // 判据取 1e-3 而不是 1e-5：批量 prefill 与逐 token 在 KV 写入顺序、RoPE 位置
    // 的归约顺序上不同，本机实测差异在 1e-6 量级，1e-3 是"语义相同"的宽松上界；
    // 真正严格的那条（AVX2 vs 标量的 1.000e-06）在 ci_cpp 里由两份构建对拍。
    char buf[160];
    std::snprintf(buf, sizeof(buf), "max|diff|=%.3e  上界=1.0e-03  argmax batch=%d step=%d",
                  max_diff, arg_b, arg_s);
    report(batched.size() == step.size(), "批量与逐 token 的 logits 长度相同");
    report(max_diff < 1e-3, "批量 prefill 与逐 token 的 logits 差 < 1e-3", buf);
    report(arg_b == arg_s, "两条路径 argmax 相同", buf);
    return finish();
}
