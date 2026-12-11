// tools/omni_convert.cpp
// -----------------------------------------------------------------------------
// GGUF -> .omniex 的命令行工具（走 core_engine 的纯 C++ 转换器）。
//
// 与 converter/gguf_import.py 的分工：
//   * 本工具 **不需要 Python**，可在 Android 上通过 JNI 直接调用同一份代码
//   * Python 版留着做交叉验证的参考实现（tests/run_all.py 会对比两者产出）
//
// 编译（Windows / zig c++）：
//   zig c++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math \
//       -Icore_engine/include tools/omni_convert.cpp core_engine/src/omni_ops.cpp \
//       core_engine/src/omni_types.cpp core_engine/src/omni_convert.cpp \
//       core_engine/src/omni_thread_pool.cpp ... -o build/omni_convert.exe
//
// 用法：
//   omni_convert INPUT.gguf OUTPUT.omniex [--q8|--q4] [--quiet]
//   omni_convert INPUT.gguf --probe
// -----------------------------------------------------------------------------
#include <cstdio>
#include <cstring>
#include <string>

#include "omni/omni_convert.h"

static void on_progress(const char* stage, int done, int total, void* user) {
    bool* quiet = static_cast<bool*>(user);
    if (*quiet) return;
    if (std::strcmp(stage, "完成") == 0) return;
    std::printf("\r[convert] %s %d/%d", stage, done, total);
    std::fflush(stdout);
    if (done == total) std::printf("\n");
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "用法:\n"
                     "  %s INPUT.gguf OUTPUT.omniex [--q8|--q4] [--quiet]\n"
                     "  %s INPUT.gguf --probe\n", argv[0], argv[0]);
        return 2;
    }
    const std::string in = argv[1];
    bool want_q8 = false, quiet = false, probe = false;
    std::string out;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--q8") want_q8 = true;
        else if (a == "--q4") want_q8 = false;
        else if (a == "--quiet") quiet = true;
        else if (a == "--probe") probe = true;
        else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "未知参数: %s\n", a.c_str());
            return 2;
        } else {
            out = a;
        }
    }

    std::string err;
    if (probe) {
        omni::GgufInfo info;
        if (!omni::probe_gguf(in.c_str(), &info, &err)) {
            std::fprintf(stderr, "probe 失败: %s\n", err.c_str());
            return 1;
        }
        std::printf("file       : %s (%.1f MB)\n", in.c_str(),
                    double(info.file_bytes) / 1e6);
        std::printf("arch       : %s   name=%s\n", info.arch.c_str(), info.name.c_str());
        std::printf("structure  : layers=%d hidden=%d heads=%d/%d head_dim=%d ffn=%d vocab=%d\n",
                    info.n_layer, info.hidden, info.n_head, info.n_kv_head,
                    info.head_dim, info.ffn, info.vocab);
        std::printf("rope_theta : %g   tied=%d\n", double(info.rope_theta),
                    info.tied_embeddings ? 1 : 0);
        std::printf("tensors    : %d   types: %s\n", info.n_tensors,
                    info.type_summary.c_str());
        return 0;
    }

    if (out.empty()) {
        std::fprintf(stderr, "缺少输出路径\n");
        return 2;
    }

    omni::GgufInfo info;
    if (omni::probe_gguf(in.c_str(), &info, &err)) {
        if (!quiet) {
            std::printf("输入 %s (%.1f MB)\n", in.c_str(), double(info.file_bytes) / 1e6);
            std::printf("  arch=%s layers=%d hidden=%d heads=%d/%d vocab=%d\n",
                        info.arch.c_str(), info.n_layer, info.hidden, info.n_head,
                        info.n_kv_head, info.vocab);
            std::printf("  types: %s\n", info.type_summary.c_str());
        }
    }

    omni::ConvertResult res;
    const auto target = want_q8 ? omni::ConvertTarget::kQ8_0 : omni::ConvertTarget::kQ4_0;
    if (!omni::convert_gguf(in.c_str(), out.c_str(), target, &res, &err,
                            quiet ? nullptr : on_progress, &quiet, !quiet)) {
        std::fprintf(stderr, "转换失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("完成: %s\n", out.c_str());
    std::printf("  张量 %d（原样搬运 %d，重编码 %d）  架构 %s\n",
                res.n_tensors, res.n_passthrough, res.n_requantized, res.arch.c_str());
    std::printf("  输出 %.1f MB\n", double(res.out_bytes) / 1e6);
    return 0;
}
