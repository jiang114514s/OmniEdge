// core_engine/include/omni/omni_hybrid.h
// -----------------------------------------------------------------------------
// CPU + Vulkan 混合执行器。
//
// 分工：
//   * GPU（Vulkan）：只接大 GEMV（输出层 151936×896、FFN 4864×896 这类）。
//   * CPU（线程池）：其余全部算子，以及 GPU 那部分之外的行。
//   * 两边**同时跑**：GPU 异步提交后不等待，CPU 立刻算自己那段，最后 join。
//
// 为什么必须"同时"：一次队列提交 + fence 大约几十到几百 us，如果串行（先 GPU 再 CPU），
// 小矩阵会赔钱；并行之后 GPU 的启动延迟被 CPU 的计算掩盖。
// -----------------------------------------------------------------------------
#pragma once

#include <cstdint>
#include <string>

#include "omni/omni_accel.h"
#include "omni/omni_thread_pool.h"

namespace omni {

class HybridExecutor {
public:
    struct Stats {
        uint64_t calls = 0;
        uint64_t gpu_calls = 0;
        uint64_t gpu_failures = 0;
        int64_t cpu_rows = 0;
        int64_t gpu_rows = 0;
        double gpu_ms_total = 0.0;
    };

    // accel 可以为 nullptr（纯 CPU）。gpu_share ∈ [0,1] 表示按行数分给 GPU 的比例。
    HybridExecutor(ThreadPool* pool, AccelBackend* accel, double gpu_share = 0.75);

    // 尝试把权重交给 GPU（零拷贝导入，设备不支持时后端自动走一次性上传）。
    // 成功时 *handle 是后续 gemv() 要用的 key；失败返回 false（该权重永久走 CPU）。
    //
    // 注意签名：handle 是**出参**。早先写成 bool bind(int key, ...) 并在内部
    // import_weights(host_ptr, bytes, &key, ...) 里写进那个按值传参的副本，
    // 调用方永远拿不到 handle —— 因为当时没有调用方，这个 bug 一直没被发现。
    bool bind(const void* host_ptr, size_t bytes, int* handle, std::string* err);

    // y[rows] = W[rows, cols] · x[cols]
    void gemv(int key, const void* w, DType dtype, const float* x, float* y,
              int64_t rows, int64_t cols);

    const Stats& stats() const { return stats_; }
    bool gpu_enabled() const { return accel_ != nullptr && !disabled_; }
    double gpu_share() const { return gpu_share_; }
    void set_gpu_share(double s) { gpu_share_ = (s < 0 ? 0 : (s > 0.95 ? 0.95 : s)); }

    // 自动标定：分别用 GPU/CPU 各跑一小段，按实测吞吐算最优切分比例。
    // 为什么必须标定：手机 GPU 与 CPU 的吞吐比从 0.3 到 5 都有（取决于内存带宽与驱动），
    // 固定 0.75 在弱 GPU 上会让 GPU 段成为瓶颈（mock 实测 12.6 → 9.9 tok/s 就是这么来的）。
    void calibrate(int key, const void* w, DType dtype, const float* x, float* y,
                   int64_t rows, int64_t cols, int64_t sample_rows = 8192);
    bool calibrated() const { return calibrated_; }

private:
    ThreadPool* pool_ = nullptr;
    AccelBackend* accel_ = nullptr;
    double gpu_share_ = 0.75;
    bool disabled_ = false;
    bool calibrated_ = false;
    Stats stats_;
};

}  // namespace omni
