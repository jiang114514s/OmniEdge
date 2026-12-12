// core_engine/include/omni/omni_graph.h
// -----------------------------------------------------------------------------
// Qwen2 单 token 解码执行器（v0.1：固定拓扑，不做通用 IR）。
//
// 为什么先固定拓扑：0.5B 的图非常稳定，写死拓扑可以让所有临时张量都来自 arena，
// 热路径零分配；通用 IR 放到 v0.2（见 ARCHITECTURE.md 第 4 节）。
//
// 线程策略：
//   * matmul 按输出行切分给线程池（隐藏维串行，保证累加顺序确定）；
//   * attention 的 head 之间并行（每个 head 独立算 softmax + 加权和）。
// -----------------------------------------------------------------------------
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "omni/omni_accel.h"
#include "omni/omni_hybrid.h"
#include "omni/omni_kv_cache.h"
#include "omni/omni_loader.h"
#include "omni/omni_thread_pool.h"

namespace omni {

struct RunStats {
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int prefill_tokens = 0;
    int decode_tokens = 0;
    int kv_pages_peak = 0;

    // ---- 批路径计数器（docs/ci-gates.md 原则 3）----
    // 为什么要有这个：prefill 的"批路径"和"循环 decode"在**输出上可能完全相等**，
    // 所以只比 logits 是抓不到"批路径根本没跑"这种退化的。这里把"这一次乘法
    // 到底是按 T 行一起算的、还是逐行算的"记下来，测试才能断言走的是哪条路。
    //
    //   batch_gemv_calls : 走批路径（一次处理 >=2 行的融合 kernel）的调用次数
    //   serial_gemv_calls: 退化成逐行处理的调用次数
    //
    // 判据用法（test_prefill_parity.cpp）：一次 T=4 的 prefill，
    // 必须满足 batch_gemv_calls > 0 且 serial_gemv_calls == 0。
    // 只有前者不够 —— 也可能"批路径跑了一部分、其余逐行"，所以两个都要看。
    //
    // 计数是进程内单调累加，不随 reset() 清零（reset 只清 KV），
    // 测试在使用前后各取一次快照做差。
    int64_t batch_gemv_calls = 0;
    int64_t serial_gemv_calls = 0;

    // ---- 真 TTFT ----
    // 定义：从"调用 prefill() 喂 prompt"到"第一个 token 的 logits 算完"的总时间，
    // 也就是 prefill 时间 + 第一次 decode 的时间（用户感知的"第一口气"）。
    //
    // 这个字段以前写成 `double ttft_ms() const { return prefill_ms; }` —— 那只是 prefill 的
    // 耗时，少算了第一次 decode，和 docs/benchmark.md §1 给的定义对不上。现在由 Runner
    // 内部打点：prefill() 记起点，第一次 decode() 记终点。
    double first_token_ms = 0.0;
    bool ttft_measured = false;

    // ---- 进程级测量（只有 Linux/Android 有值，其它平台为 0）----
    uint64_t rss_before_kb = 0;      // load() 之前
    uint64_t rss_after_kb = 0;       // load() 之后（验证 mmap 没有 copy 成 2 倍）
    uint64_t minflt_delta = 0;       // 第一次 prefill 期间的次缺页增量（验证 madvise 预取）

    double ttft_ms() const { return ttft_measured ? first_token_ms : prefill_ms; }
    double tok_per_sec() const {
        return decode_ms > 0 ? decode_tokens * 1000.0 / decode_ms : 0.0;
    }
};

class Qwen2Runner {
public:
    Qwen2Runner() = default;
    ~Qwen2Runner() = default;

    bool load(const std::string& path, int n_threads, int max_tokens, std::string* err);

    // 一次性喂入 prompt 的 token，返回最后一个位置的 logits。
    // start_pos > 0 表示"前 start_pos 个位置的 KV 页已经在缓存里"，只算新增部分 ——
    // 这是多轮对话 TTFT 不随历史增长的关键（真机报告 §3.3 指出必须能测到这一点）。
    bool prefill(const int32_t* tokens, int n_tokens, std::vector<float>* logits,
                 int start_pos = 0);

    // 增量解码一个 token（pos 为绝对位置），返回该位置 logits。
    bool decode(int32_t token, int pos, std::vector<float>* logits);

    void reset(int keep_prefix = 0) { kv_.reset(keep_prefix); }

    // 启用 GPU 加速（Vulkan）：只把输出层这种大 GEMV 交给 GPU，其余留在 CPU。
    // 零拷贝导入失败 / 设备不支持时返回 false，并且不影响后续 CPU 推理。
    bool enable_gpu(AccelBackend* backend, std::string* err);
    bool gpu_enabled() const { return hybrid_ && hybrid_->gpu_enabled(); }
    const HybridExecutor::Stats* hybrid_stats() const { return hybrid_ ? &hybrid_->stats() : nullptr; }

    // prefill 的批大小：一次算多少个 token（权重读一遍服务它们）。
    // 越大越省带宽，但激活缓冲内存也越大（O(batch × ffn_dim)）。
    // 注意：缓冲区在 load() 时按 kBatchAlloc 一次性分配，set_batch_cap 只能在此范围内调，
    // 否则会写出界（v0.8 开发时真踩过：把 batch 设成 128 直接跑飞）。
    static constexpr int kBatchAlloc = 128;
    void set_batch_cap(int cap) {
        if (cap < 1) cap = 1;
        if (cap > kBatchAlloc) cap = kBatchAlloc;
        batch_cap_ = cap;
    }
    int batch_cap() const { return batch_cap_; }

    int vocab_size() const { return vocab_size_; }

    // ---- lm_head 分块 top-k（v0.11 roadmap 第 3 条）----
    // 返回最后一个位置的 top-k，**不**物化整行 logits：
    //   * 每块只算 chunk_rows 行，块内取 top-k 后与全局 k 路归并；
    //   * 全量路径每 token 要写 vocab*4 = 608 KB，这条路径写回 0；
    //   * 语义与 decode() 的完整 logits 上的 top-k 一致（见 matmul_topk 的说明与限制）。
    // 与 decode()/prefill() 的关系：那两个必须返回完整 logits（parity / CLI / 训练对拍
    // 都靠它），所以分块版是**另一条入口**，不是把原路径换掉。
    bool decode_topk(int32_t token, int pos, int k, float* values, int32_t* indices);
    int topk_chunk_rows() const { return topk_chunk_rows_; }
    void set_topk_chunk_rows(int rows) { topk_chunk_rows_ = rows < 1 ? 1 : rows; }
    int n_threads() const { return pool_ ? pool_->size() : 1; }
    const RunStats& stats() const { return stats_; }
    // 实际落核（sched_getcpu 采样，-1 = 该平台取不到）。用来验证大核绑定没被调度器改回去。
    const std::vector<int>& sampled_cpus() const {
        static const std::vector<int> kEmpty;
        return pool_ ? pool_->sampled_cpus() : kEmpty;
    }
    const OmniFile& file() const { return file_; }
    const ThreadPool& pool() const { return *pool_; }

private:
    bool ensure_tensor(const char* name, TensorView* out, std::string* err);
    // forward 的公共骨架：只差最后一步"算 logits"（全量 / 分块 top-k）。
    // logits 非空 = 要全量；k>0 = 要 top-k。GPU 混合路径两者可以同时要（只算一次）。
    bool forward_impl(int32_t token, int pos, std::vector<float>* logits, int k,
                      float* top_values, int32_t* top_indices);
    bool forward(int32_t token, int pos, std::vector<float>* logits);

    float dot_row(const TensorView& w, int64_t row, int64_t cols, const float* x) const;
    void matmul(const TensorView& w, const float* x, float* y, int64_t rows, int64_t cols) const;

    // 把多个共享同一个 x 的 GEMV 合成**一次**并行派发（q/k/v、gate/up）。
    // 为什么值得：每次 parallel_for 都要唤醒+屏障（几十 us），decode 每层有 6 次这样的派发，
    // 合成 2 次能省掉 4 次屏障 —— 24 层下来是毫秒级。
    void matmul_group(const TensorView* const* ws, const int64_t* rows_each, int n,
                      const float* x, float* const* ys, int64_t cols) const;
    void layer_forward(int layer, int pos);

    // ---- 批量 prefill（v0.6）：一次算 T 个 token，权重只读一遍 ----
    // 逐 token 的 forward 每步都要把 0.36 GB 权重读一遍；批量后同一份权重服务 T 个 token，
    // 这是 prefill 慢 30 倍的根因，也是唯一能真正提速的方向。
    void matmul_batch(const TensorView& w, const float* X, float* Y,
                      int64_t T, int64_t rows, int64_t cols) const;
    void layer_forward_batch(int layer, int base_pos, int T);
    std::unique_ptr<HybridExecutor> hybrid_;
    int out_w_handle_ = -1;
    bool verbose_ = true;
    // 批大小默认值按架构分开（两边都实测过，结论相反）：
    //   x86/AVX2：融合 kernel 只覆盖 T<=8，桌面 128 token prefill 中位数 batch8=4219ms < batch32=4822ms；
    //   ARM/NEON：没有融合 kernel，大 batch 摊薄权重读取更划算，真机（SM8550）batch64=14054ms < batch8=14994ms。
#if defined(__aarch64__) || defined(__ARM_NEON) || defined(__ARM_NEON__)
    int batch_cap_ = 64;
#else
    int batch_cap_ = 8;
#endif
    std::vector<float> bx_, bxn_, bq_, bk_, bv_, battn_, bproj_, bg_, bu_, bffn_;

    OmniFile file_;
    // 用 unique_ptr 而不是成员对象：ThreadPool 含 mutex/condvar，不可拷贝/移动，
    // 成员对象无法在 load() 里"按参数重建"。
    std::unique_ptr<ThreadPool> pool_;
    KvCache kv_;
    std::vector<std::unique_ptr<float[]>> buffers_;

    int n_layer_ = 0, n_head_ = 0, n_kv_head_ = 0, head_dim_ = 0, hidden_ = 0;
    int ffn_dim_ = 0, vocab_size_ = 0, max_tokens_ = 0;
    float rope_theta_ = 1000000.0f;
    // RMSNorm 的 eps。不同家族不同：qwen2 是 1e-6、llama-2/3 是 1e-5、gemma 是 1e-6。
    // 以前写死 1e-6f 等于只对 qwen 系成立；现在从 META 的 "rms_eps" 读，
    // 老产物没有该字段时退回 1e-6（与旧行为一致，不会让已有模型变差）。
    float rms_eps_ = 1e-6f;

    std::vector<TensorView> layer_w_;      // 每层 kLayerTensors 个张量，顺序见 layer_forward
    std::vector<TensorView> layer_b_;      // 可选的 q/k/v bias（Qwen2 有，Llama 没有）
    TensorView emb_, out_norm_, out_w_;

    // 激活缓冲（全部在 init 时一次性分配，热路径零 malloc）
    float* x_ = nullptr;
    float* xn_ = nullptr;
    float* q_ = nullptr;
    float* k_ = nullptr;
    float* v_ = nullptr;
    float* attn_ = nullptr;
    float* proj_ = nullptr;
    float* gate_ = nullptr;
    float* up_ = nullptr;
    float* ffn_ = nullptr;
    float* logits_ = nullptr;
    float* scores_ = nullptr;

    // lm_head 分块大小（行）。块内候选表只有 k 个槽位、与行数无关，
    // 所以这个值权衡的是"归并次数 vs 循环/指令缓存开销"，2048 是个中间值。
    // 分块 top-k 每块的候选数（= 每次内核调用算多少行）。
    //
    // 为什么是 8192 而不是原来的 2048：块数和线程数要匹配。
    // 实测（4 线程，vocab=151936，`omni_cli lmhead-bench` 交替 A/B，各 5 轮）：
    //
    //   chunk   块数   增益中位数   全正
    //    1024   149      -7.7%       否    <- 块太多，归并+调度把收益吃光
    //    2048    75      +1.4%       否    <- 原默认值
    //    4096    38      +0.5%       否    <- 方差极大（12.1% ~ -4.4%）
    //    8192    19      +5.7%       是    <- 选它
    //   12288    13      +2.3%       是
    //   16384    10      +4.7%       是
    //   32768     5      -6.6%       否    <- 块太少，8 线程只有 5 块可分，3 个线程闲着
    //   65536     3      -6.0%       否
    //
    // 所以这是个**非单调**问题：块太多则归并开销占主导，块太少则线程负载不均衡。
    // 19 块 = 约 2.4× 线程数，是实测的最优点。
    //
    // ⚠ **+5.7% 仍然低于 docs/benchmark.md §9.22 定的 ±7% 分辨下限。**
    // 也就是说：这个改动的方向有证据（5/5 全正、且和相邻档位单调可比），
    // 但幅度**不足以在任何单轮测量里被单独看见**。不要把它当"提速 5.7%"去宣传。
    // 换机器（尤其换核数）时必须重测 —— 最优值由"块数 vs 线程数"决定，不是常数。
    int topk_chunk_rows_ = 8192;

    // mutable：批路径计数器要在 const 方法 matmul_batch() 里累加
    // （它逻辑上不改推理状态，只是记账，所以不该为了它把整个方法去 const）。
    mutable RunStats stats_;
    double ttft_start_ms_ = 0.0;
    uint64_t minflt_at_prefill_ = 0;   // 第一次 prefill 之前的 minflt 基线
};

}  // namespace omni
