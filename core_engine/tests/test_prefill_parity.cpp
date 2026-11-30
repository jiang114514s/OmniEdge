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
        return 1;
    }

    std::vector<float> batched;
    if (!runner.prefill(tokens.data(), static_cast<int>(tokens.size()), &batched)) return 1;

    // 逐 token 路径：reset 后自己喂
    runner.reset(0);
    std::vector<float> step;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (!runner.decode(tokens[i], static_cast<int>(i), &step)) return 1;
    }

    double max_diff = 0.0;
    int arg_b = 0, arg_s = 0;
    for (size_t i = 0; i < batched.size(); ++i) {
        max_diff = std::fmax(max_diff, std::fabs(double(batched[i]) - double(step[i])));
        if (batched[i] > batched[arg_b]) arg_b = static_cast<int>(i);
        if (step[i] > step[arg_s]) arg_s = static_cast<int>(i);
    }
    std::printf("logits=%zu  max|diff|=%.3e  argmax batch=%d step=%d\n",
                batched.size(), max_diff, arg_b, arg_s);
    const bool ok = (max_diff < 1e-3) && (arg_b == arg_s);
    std::printf("%s\n", ok ? "PASS: 批量 prefill 与逐 token 一致" : "FAIL: 两条路径不一致");
    return ok ? 0 : 1;
}
