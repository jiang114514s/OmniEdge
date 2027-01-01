#include <cstdio>
// core_engine/src/omni_hybrid.cpp
#include "omni/omni_hybrid.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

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


// 与 cpu_rows 逐行完全相同的内核，但作用在**临时缓冲**上：
// 标定只需要一个"每毫秒能算多少行"的数字，不该有副作用。
// 上一版直接拿调用方的 y 做采样，把 y 写成了标定用的那 n 行结果 ——
// 于是"上传字节数 == 权重字节数（且仅一次）"和"结果 == 纯 CPU"两条断言必然崩
// （实测 max|diff| 从 2.86e-06 变成 8.32）。同步到 GPU 的只是前 n 行，
// 后面那 3584 行就一直是标定留下的残值。
void cpu_rows_scratch(const void* w, DType dtype, const float* x, float* scratch,
                      int64_t row_begin, int64_t row_end, int64_t cols) {
    for (int64_t r = row_begin; r < row_end; ++r) {
        switch (dtype) {
            case DType::Q4_0:
                scratch[r] = vec_dot_q4_0(static_cast<const block_q4_0*>(w) + r * (cols / kQK), x, cols);
                break;
            case DType::Q8_0:
                scratch[r] = vec_dot_q8_0(static_cast<const block_q8_0*>(w) + r * (cols / kQK), x, cols);
                break;
            case DType::F16: {
                const auto* pp = static_cast<const uint16_t*>(w) + r * cols;
                float acc = 0.0f;
                for (int64_t i = 0; i < cols; ++i) acc += fp16_to_fp32(pp[i]) * x[i];
                scratch[r] = acc;
                break;
            }
            default:
                scratch[r] = dot_f32(static_cast<const float*>(w) + r * cols, x, cols);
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
    const int64_t n = std::min<int64_t>({sample_rows, rows, 8192});
    if (n < 8) return;

    // 采样缓冲：GPU 与 CPU 各用一份，**绝不碰调用方的 y**。
    // 早期版本直接拿 y 做采样，把 y[0..n) 写成了标定结果 —— 于是
    // "上传字节数 == 权重字节数（且仅一次）"和"结果 == 纯 CPU"必然崩。
    // n <= 8192，只在第一次 gemv 分配一次。
    static thread_local std::vector<float> gpu_scratch;
    std::vector<float> cpu_scratch;
    if (static_cast<int64_t>(gpu_scratch.size()) < n) gpu_scratch.resize(static_cast<size_t>(n));
    if (static_cast<int64_t>(cpu_scratch.size()) < n) cpu_scratch.resize(static_cast<size_t>(n));

    // 采样：GPU 与 CPU 各跑 kCalibReps 遍取**最小**耗时。
    //   * 只写临时缓冲，绝不碰调用方的 y（上一版直接拿 y 采样，把 y 写成了标定结果，
    //     于是"结果 == 纯 CPU"必然崩：实测 max|diff| 8.32、2631 行不一致）。
    //   * 取最小值而不是平均：被抢占只会让时间变长，不会变短，所以最小值最接近真实速度。
    //     单次采样在高负载机器上会把 share 推到 0.05/0.95 的端点（12 次连跑偶发 1 次）。
    //   * 复采样必须放在临时缓冲上才是安全的 —— 这也是"副作用"那条限制的正解。
    constexpr int kCalibReps = 5;
    double min_gpu_ms = 1e30, min_cpu_ms = 1e30;
    std::string err;
    for (int rep = 0; rep < kCalibReps; ++rep) {
        const double g0 = now_ms();
        if (!accel_->matvec_async(key, dtype, x, gpu_scratch.data(), n, cols, &err)) return;
        if (!accel_->finish(&err)) return;
        min_gpu_ms = std::min(min_gpu_ms, now_ms() - g0);
    }
    for (int rep = 0; rep < kCalibReps; ++rep) {
        const double c0 = now_ms();
        if (pool_) pool_->parallel_for(n, [&](int64_t b,int64_t e){cpu_rows_scratch(w,dtype,x,cpu_scratch.data(),b,e,cols);}); else cpu_rows_scratch(w,dtype,x,cpu_scratch.data(),0,n,cols);
        min_cpu_ms = std::min(min_cpu_ms, now_ms() - c0);
    }

    // 计时粒度不够时会是 0：这时不置 calibrated_，下一次 gemv 会再试。
    // 调用方必须容忍"没标定"这个状态（test_hybrid 的断言已按此改）。
    if (min_gpu_ms <= 0.0 || min_cpu_ms <= 0.0) return;
    const double r_gpu = static_cast<double>(n) / min_gpu_ms;    // 行/ms
    const double r_cpu = static_cast<double>(n) / min_cpu_ms;
    double share = r_gpu / (r_gpu + r_cpu);
    // 夹到 [0.05, 0.95]：这是"至少留一点给另一侧"的工程下限/上限，
    // 不是测量值本身。测试断言的 [0.05, 0.95] 与这里保持一致。
    if (!(share > 0.0)) share = 0.05;          // NaN 也走这条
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
            stats_.gpu_failures++; std::fprintf(stderr, "GPU fallback: %s\n", err.c_str());
            cpu_rows(w, dtype, x, y, 0, plan.gpu_rows, cols);
            disabled_ = true;
        } else {
            stats_.gpu_calls++;
            stats_.gpu_rows += plan.gpu_rows;
            stats_.gpu_ms_total += now_ms() - t0;
        }
    } else {
        stats_.gpu_failures++; std::fprintf(stderr, "GPU fallback: %s\n", err.c_str());
        cpu_rows(w, dtype, x, y, 0, plan.gpu_rows, cols);
        disabled_ = true;      // 一次失败就永久退化，避免每层都试错
    }
    stats_.cpu_rows += plan.cpu_rows;
}

}  // namespace omni
