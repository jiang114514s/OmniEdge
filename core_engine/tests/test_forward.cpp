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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "omni/omni_graph.h"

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
        return 1;
    }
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
