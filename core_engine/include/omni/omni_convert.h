// core_engine/include/omni/omni_convert.h
// -----------------------------------------------------------------------------
// GGUF -> .omniex 转换（纯 C++17，无第三方依赖）。
//
// 为什么要有这一层：
//   converter/gguf_import.py 只能在有 Python 的机器上跑。Android 上没有 Python，
//   所以手机上"把模型放进去就能用"这件事必须在 C++ 里完成。
//   这里刻意只依赖 omni_ops.h 的量化内核（quantize_row_q4_0 / quantize_row_q8_0），
//   保证转出来的 .omniex 与引擎自洽 —— 用引擎自己的量化器写、引擎自己读，
//   不存在"Python 写出来的块 C++ 读不懂"这类跨语言分歧。
//
// 支持的 GGML 张量类型：
//   F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q8_1 Q2_K Q3_K Q4_K Q5_K Q6_K
//   * F32/F16/Q4_0/Q8_0 原样搬运（零精度损失）
//   * 其余类型反量化成 f32 后重新量化为目标类型（默认 Q4_0）
//
// 流式：整个文件从不解进内存，每张量 read -> 转换 -> write -> 释放。
// 内存峰值 = 单个最大张量（7B 模型的 ffn_down ≈ 100~200 MB）。
// -----------------------------------------------------------------------------
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace omni {

// GGUF 里读到的模型结构（用于写 .omniex 的 header）
struct GgufInfo {
    std::string arch = "qwen2";      // general.architecture
    std::string name;                // general.name
    int n_layer = 0;
    int n_head = 0;
    int n_kv_head = 0;
    int head_dim = 0;
    int hidden = 0;
    int ffn = 0;
    int vocab = 0;
    float rope_theta = 1000000.0f;
    bool tied_embeddings = false;
    int n_tensors = 0;
    int64_t file_bytes = 0;
    // 例如 "Q4_K=168, F32=49"：给人看的类型分布
    std::string type_summary;

    // ---- 分词器 ----
    //
    // 为什么必须把词表带进 .omniex：
    //   App 侧（Tokenizer.kt）读的是 META 里的 "tokenizer.json"，按
    //   model.vocab / model.merges / added_tokens 构造 BPE。META 里没有这些，
    //   它会退化成"每个字节一个 token"的占位分词器 —— 模型照样能加载、
    //   照样吐 token，但输出是乱码。以前只写了一个 vocab 数字，就是这个后果。
    //
    // GGUF 里对应的是 tokenizer.ggml.tokens / .merges / .token_type。
    std::vector<std::string> tokens;
    std::vector<std::string> merges;
    std::vector<int32_t> token_types;      // 0=normal 1=unknown 2=control 3=user_defined
    std::string tokenizer_model;           // "gpt2" / "llama" / "bert" ...
    int bos_id = -1;
    int eos_id = -1;
    int pad_id = -1;

    // ---- 通用性所需的三个字段（不写进 .omniex 就会"换个模型就说梦话"）----
    //
    // 1) rms_eps：不同家族取值不同（qwen2 = 1e-6、llama-2/3 = 1e-5、gemma = 1e-6）。
    //    引擎以前把它写死成 1e-6f，等于只对 qwen 系成立。
    // 2) tokenizer_pre：llama.cpp 的"预切分方言"标识（qwen2 / llama3 / gpt2 / ...）。
    //    不同方言的切分正则不同，比如 llama3 把数字切成最多 3 位一组、
    //    qwen2 是单个数字一组。用错正则 → token id 与训练时不一致 → 输出跑偏。
    // 3) chat_template：GGUF 里带着的 Jinja 原文，是"这个模型到底怎么对话"的权威答案。
    //    按家族写死模板，换个版本就说不对话（Qwen3 还要处理 thinking）。
    float rms_eps = 1e-6f;
    std::string tokenizer_pre;
    std::string chat_template;
    // qwen3 每层多出 attn_q_norm / attn_k_norm（QK-RMSNorm），引擎必须真的应用它
    bool has_qk_norm = false;
};

struct ConvertResult {
    int n_tensors = 0;
    int n_passthrough = 0;      // 原样搬运
    int n_requantized = 0;      // 反量化后重编码
    int64_t out_bytes = 0;
    std::string arch;
    std::string type_summary;
};

// 进度回调：stage 是可读阶段名，done/total 是张量计数。
// 允许为 nullptr。回调里不要做耗时操作（每张量调用一次）。
using ConvertProgress = void (*)(const char* stage, int done, int total, void* user);

// 只解析 GGUF 头与张量目录，不读权重。成功返回 true。
bool probe_gguf(const char* gguf_path, GgufInfo* out, std::string* err);

// 目标量化类型
enum class ConvertTarget {
    kQ4_0 = 0,   // 默认：K 系列张量重编码为 Q4_0
    kQ8_0 = 1,   // 更高精度，体积约为 Q4_0 的 1.9 倍
};

// 把 gguf_path 转成 omniex_path。
//
// 语义与 converter/gguf_import.py 保持一致：
//   * F32 / F16 / Q4_0 / Q8_0 原样搬运
//   * 其余类型反量化后重编码为 target
//   * 张量名做 GGUF -> 引擎 的映射（token_embd -> tok_embeddings 等）
//   * 写出前自检：引擎会找的张量名一个都不能缺，缺了就返回 false
bool convert_gguf(const char* gguf_path, const char* omniex_path,
                  ConvertTarget target, ConvertResult* out, std::string* err,
                  ConvertProgress cb = nullptr, void* user = nullptr,
                  bool verbose = false);

// 引擎在 .omniex 里会找的全部张量名（用于转换后自检）。
void expected_tensor_names(int n_layer, std::string* out_names);

// 引擎能不能**算对**这个架构。不支持时 why 里是给人看的原因。
//
// 与"缺少张量"的自检是两件事：gemma 的张量名能凑齐，但数学不同；
// 靠名字检查拦不住，只能靠白名单。
bool arch_supported(const GgufInfo& info, std::string* why);

// GGUF 张量名 -> 引擎张量名。导出给测试用。
std::string map_tensor_name(const std::string& gguf_name);

}  // namespace omni
