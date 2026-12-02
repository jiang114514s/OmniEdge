// core_engine/src/omni_hybrid.cpp
#include "omni/omni_hybrid.h"

#include <algorithm>
#include <chrono>
#include <cstdio>

#include "omni/omni_ops.h"

namespace omni {
namespace {

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

// CPU 参考实现：按行做 Q4_0/Q8_0/f32 点积（与 omni::matmul_q4_0 同语义）
void cpu_rows(const void* w, DType dtype, const float* x, float* y,
              int64_t row_begin, int64_t row_end, int64_t cols) {
    for (int64_t r = row_begin; r < row_end; ++r) {
        switch (dtype) {
            case DType::Q4_0:
                y[r] = vec_dot_q4_0(static_cast<const block_q4_0*>(w) + r * (cols / kQK), x, cols);
                break;
            case DType::Q8_0:
                y[r] = vec_dot_q8_0(static_cast<const block_q8_0*>(w) + r * (cols / kQK), x, cols);
                break;
            case DType::F16: {
                const auto* p = static_cast<const uint16_t*>(w) + r * cols;
                float acc = 0.0f;
                for (int64_t i = 0; i < cols; ++i) acc += fp16_to_fp32(p[i]) * x[i];
                y[r] = acc;
                break;
            }
            default:
                y[r] = dot_f32(static_cast<const float*>(w) + r * cols, x, cols);
                break;
        }
    }
}

}  // namespace

HybridExecutor::HybridExecutor(ThreadPool* pool, AccelBackend* accel, double gpu_share)
    : pool_(pool), accel_(accel), gpu_share_(gpu_share) {
    // 没有 VK_EXT_external_memory_host 的设备（例如 Adreno 740）会走"权重一次性上传"，
    // 那时不是零拷贝，但 GPU 计算仍然有效 —— 所以这里**不再**因此禁用。
    // 是否零拷贝记录在 accel_->info().zero_copy_capable 里，由调用方决定要不要提示。
}

bool HybridExecutor::bind(const void* host_ptr, size_t bytes, int* handle, std::string* err) {
    if (!gpu_enabled()) {
        if (err) *err = "GPU 未启用";
        return false;
    }
    if (!handle) {
        if (err) *err = "handle 为空";
        return false;
    }
    return accel_->import_weights(host_ptr, bytes, handle, err);
}

void HybridExecutor::calibrate(int key, const void* w, DType dtype, const float* x, float* y,
                              int64_t rows, int64_t cols, int64_t sample_rows) {
    if (!gpu_enabled() || rows <= 0) return;
    const int64_t n = std::min<int64_t>({sample_rows, rows, 512});
    if (n < 8) return;

    // GPU 样本（同步跑完再计时）
    const double g0 = now_ms();
    std::string err;
    if (!accel_->matvec_async(key, dtype, x, y, n, cols, &err)) return;
    if (!accel_->finish(&err)) return;
    const double gpu_ms = now_ms() - g0;

    // CPU 样本（单线程计时，代表"每 ms 能算多少行"；并行度误差由上限 0.95 兜住）
    const double c0 = now_ms();
    cpu_rows(w, dtype, x, y, 0, n, cols);
    const double cpu_ms = now_ms() - c0;

    if (gpu_ms <= 0.0 || cpu_ms <= 0.0) return;
    const double r_gpu = static_cast<double>(n) / gpu_ms;    // 行/ms
    const double r_cpu = static_cast<double>(n) / cpu_ms;
    double share = r_gpu / (r_gpu + r_cpu);
    if (share < 0.05) share = 0.05;
    if (share > 0.95) share = 0.95;
    gpu_share_ = share;
    calibrated_ = true;
}

void HybridExecutor::gemv(int key, const void* w, DType dtype, const float* x, float* y,
                          int64_t rows, int64_t cols) {
    stats_.calls++;
    if (gpu_enabled() && !calibrated_) {
        calibrate(key, w, dtype, x, y, rows, cols);
    }
    // 选一段给 GPU：阈值以内的矩阵不值得过一次队列提交
    SplitPlan plan = plan_split(rows, cols, gpu_share_, 256);
    if (!gpu_enabled() || plan.gpu_rows == 0) {
        if (pool_) {
            pool_->parallel_for(rows, [&](int64_t b, int64_t e) {
                cpu_rows(w, dtype, x, y, b, e, cols);
            });
        } else {
            cpu_rows(w, dtype, x, y, 0, rows, cols);
        }
        stats_.cpu_rows += rows;
        return;
    }

    // 1) 先提交 GPU（异步，不等待）
    const double t0 = now_ms();
    std::string err;
    const bool submitted = accel_->matvec_async(key, dtype, x, y, plan.gpu_rows, cols, &err);

    // 2) CPU 立刻算自己那段（与 GPU 并行）
    if (plan.cpu_rows > 0) {
        const int64_t begin = plan.gpu_rows;
        if (pool_) {
            pool_->parallel_for(plan.cpu_rows, [&](int64_t b, int64_t e) {
                cpu_rows(w, dtype, x, y, begin + b, begin + e, cols);
            });
        } else {
            cpu_rows(w, dtype, x, y, begin, rows, cols);
        }
    }

    // 3) 等 GPU 完成并把结果并回 y
    if (submitted) {
        if (!accel_->finish(&err)) {
            // GPU 半路失败：用 CPU 补齐这一段，保证结果正确（宁可慢，不可错）
            stats_.gpu_failures++;
            cpu_rows(w, dtype, x, y, 0, plan.gpu_rows, cols);
            disabled_ = true;
        } else {
            stats_.gpu_calls++;
            stats_.gpu_rows += plan.gpu_rows;
            stats_.gpu_ms_total += now_ms() - t0;
        }
    } else {
        stats_.gpu_failures++;
        cpu_rows(w, dtype, x, y, 0, plan.gpu_rows, cols);
        disabled_ = true;      // 一次失败就永久退化，避免每层都试错
    }
    stats_.cpu_rows += plan.cpu_rows;
}

}  // namespace omni
