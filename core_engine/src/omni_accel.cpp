// core_engine/src/omni_accel.cpp
// -----------------------------------------------------------------------------
// 加速后端：Vulkan 实现（OMNI_HAVE_VULKAN）+ 无 Vulkan 时的退化实现 + 测试用 Mock。
//
// 关于 Vulkan 的实现在本文件下半部分，只有定义了 OMNI_HAVE_VULKAN 才会编译进去
// （CMake 里 find_package(Vulkan) 成功才定义）。这样：
//   * 没有 Vulkan SDK 的机器照样能编 core_engine；
//   * 有 SDK 的机器（含 Android NDK）直接得到真实 GPU 路径。
// -----------------------------------------------------------------------------
#include "omni/omni_accel.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "omni/omni_ops.h"

namespace omni {

SplitPlan plan_split(int64_t rows, int64_t cols, double gpu_share, int64_t min_gpu_rows) {
    SplitPlan p;
    if (rows <= 0) return p;
    // 小于阈值不拆：一次队列提交的开销（几十到几百 us）比算这点行还贵。
    const int64_t trivial_rows = std::max<int64_t>(min_gpu_rows, 16);
    if (rows < trivial_rows || cols < 32 || gpu_share <= 0.0) {
        p.cpu_rows = rows;
        return p;
    }
    double share = std::min(0.95, std::max(0.0, gpu_share));
    int64_t gpu = static_cast<int64_t>(std::llround(static_cast<double>(rows) * share));
    gpu = std::max<int64_t>(gpu, trivial_rows);
    gpu = std::min<int64_t>(gpu, rows);
    // 留至少 1 行给 CPU，避免 GPU 独占时单点故障
    if (gpu >= rows) gpu = rows - 1;
    p.gpu_rows = gpu;
    p.cpu_rows = rows - gpu;
    return p;
}

namespace {

// 把一段 Q4_0 / Q8_0 / f32 权重与 x 做 GEMV（CPU 参考实现，mock 与退化路径共用）
void cpu_gemv(const void* w, DType dtype, const float* x, float* y,
              int64_t row_begin, int64_t row_end, int64_t cols) {
    for (int64_t r = row_begin; r < row_end; ++r) {
        switch (dtype) {
            case DType::Q4_0: {
                const auto* p = static_cast<const block_q4_0*>(w) + r * (cols / kQK);
                y[r] = vec_dot_q4_0(p, x, cols);
                break;
            }
            case DType::Q8_0: {
                const auto* p = static_cast<const block_q8_0*>(w) + r * (cols / kQK);
                y[r] = vec_dot_q8_0(p, x, cols);
                break;
            }
            case DType::F16: {
                const auto* p = static_cast<const uint16_t*>(w) + r * cols;
                float acc = 0.0f;
                for (int64_t i = 0; i < cols; ++i) acc += fp16_to_fp32(p[i]) * x[i];
                y[r] = acc;
                break;
            }
            default: {
                const auto* p = static_cast<const float*>(w) + r * cols;
                y[r] = dot_f32(p, x, cols);
                break;
            }
        }
    }
}

class MockBackend final : public AccelBackend {
public:
    bool init(std::string* err) override {
        (void)err;
        info_.device = "mock (CPU 执行，保留调度语义)";
        info_.api = "mock";
        info_.uma = true;
        info_.external_host_memory = true;
        info_.min_host_align = 64;
        return true;
    }
    const AccelInfo& info() const override { return info_; }

    bool import_weights(const void* host_ptr, size_t bytes, int* handle,
                        std::string* err) override {
        if (!host_ptr || bytes == 0) {
            if (err) *err = "empty weights";
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        weights_[next_handle_] = {host_ptr, bytes};
        *handle = next_handle_++;
        return true;
    }
    void release_weights(int handle) override {
        std::lock_guard<std::mutex> lk(mu_);
        weights_.erase(handle);
    }
    // 关键：mock 也要"异步"，否则测不出真实调度器的重叠效果。
    // 这里起一个线程模拟 GPU 执行，finish() 里 join —— 调用方（HybridExecutor）
    // 会在等待期间用 CPU 线程池算自己那段，和真机上 GPU/CPU 并行是同一个结构。
    bool matvec_async(int handle, DType dtype, const float* x, float* y,
                      int64_t rows, int64_t cols, std::string* err) override {
        (void)err;
        const void* w = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = weights_.find(handle);
            if (it == weights_.end()) return false;
            w = it->second.first;
        }
        if (worker_.joinable()) worker_.join();
        const auto t0 = std::chrono::steady_clock::now();
        worker_ = std::thread([this, w, dtype, x, y, rows, cols, t0]() {
            cpu_gemv(w, dtype, x, y, 0, rows, cols);
            last_ms_ = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t0).count();
        });
        return true;
    }
    bool finish(std::string*) override {
        if (worker_.joinable()) worker_.join();
        return true;
    }
    double last_op_ms() const override { return last_ms_; }

private:
    AccelInfo info_;
    std::mutex mu_;
    std::map<int, std::pair<const void*, size_t>> weights_;
    std::thread worker_;
    int next_handle_ = 1;
    double last_ms_ = 0.0;
};

}  // namespace

std::unique_ptr<AccelBackend> make_mock_backend() {
    auto b = std::make_unique<MockBackend>();
    return b;
}

#if defined(OMNI_HAVE_VULKAN)
// ---------------------------------------------------------------------------
// 真实 Vulkan 后端：只做一件事 —— 把导入的 .omniex 权重做 GEMV。
// 说明见 include/omni/omni_accel.h 的注释；shader 在 core_engine/shaders/。
// ---------------------------------------------------------------------------
std::unique_ptr<AccelBackend> make_vulkan_backend();   // 定义在 omni_vk.cpp
#else
std::unique_ptr<AccelBackend> make_vulkan_backend() { return nullptr; }
#endif

}  // namespace omni
