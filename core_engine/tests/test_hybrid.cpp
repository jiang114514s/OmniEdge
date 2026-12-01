// core_engine/tests/test_hybrid.cpp
// -----------------------------------------------------------------------------
// 混合调度测试（不需要 GPU）：
//   1. plan_split() 的边界：行数太小不拆、gpu_share 极端值、CPU 至少留 1 行；
//   2. MockBackend 走完整调度路径，结果必须和纯 CPU 参考实现逐元素一致；
//   3. GPU 段失败时必须自动用 CPU 补齐（宁可慢不可错）。
//
//   ./test_hybrid
// -----------------------------------------------------------------------------
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "omni/omni_accel.h"
#include "omni/omni_hybrid.h"
#include "omni/omni_ops.h"
#include "omni/omni_thread_pool.h"

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? " OK " : "FAIL", what);
    std::fflush(stdout);
    if (!ok) ++g_fail;
}

// 故意在 GPU 段失败的后端：验证"失败即回退 CPU 且结果正确"
class FailingBackend : public omni::AccelBackend {
public:
    bool init(std::string*) override {
        info_.device = "failing";
        info_.api = "test";
        info_.external_host_memory = true;
        info_.uma = true;
        return true;
    }
    const omni::AccelInfo& info() const override { return info_; }
    bool import_weights(const void* p, size_t n, int* h, std::string*) override {
        (void)p; (void)n; *h = 1; return true;
    }
    void release_weights(int) override {}
    bool matvec_async(int, omni::DType, const float*, float*, int64_t, int64_t,
                      std::string*) override {
        return false;                  // 永远提交失败
    }
    bool finish(std::string*) override { return true; }
    double last_op_ms() const override { return 0.0; }

private:
    omni::AccelInfo info_;
};
}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("== 混合调度测试 ==\n");

    // ---- 1. plan_split 边界
    {
        auto p0 = omni::plan_split(8, 896, 0.75, 256);
        check(p0.gpu_rows == 0 && p0.cpu_rows == 8, "行数不足阈值 -> 全 CPU");
        auto p1 = omni::plan_split(1000, 896, 0.75, 256);
        check(p1.gpu_rows + p1.cpu_rows == 1000, "拆分后行数守恒");
        check(p1.gpu_rows >= 256 && p1.cpu_rows >= 1, "GPU 段 >= 阈值且 CPU 至少 1 行");
        auto p2 = omni::plan_split(1000, 896, 1.0, 256);
        check(p2.cpu_rows >= 1, "gpu_share=1.0 时仍给 CPU 留 1 行（防单点）");
        auto p3 = omni::plan_split(1000, 896, 0.0, 256);
        check(p3.gpu_rows == 0 && p3.cpu_rows == 1000, "gpu_share=0 -> 全 CPU");
        auto p4 = omni::plan_split(0, 896, 0.75, 256);
        check(p4.gpu_rows == 0 && p4.cpu_rows == 0, "rows=0 安全");
    }

    // ---- 2. Mock 后端：结果与纯 CPU 一致
    const int64_t rows = 4096, cols = 896;
    std::vector<float> wf(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < wf.size(); ++i) wf[i] = std::sin(0.001f * static_cast<float>(i)) * 0.2f;
    std::vector<omni::block_q4_0> w(static_cast<size_t>(rows) * cols / omni::kQK);
    omni::quantize_row_q4_0(wf.data(), w.data(), rows * cols);

    std::vector<float> x(cols), y_ref(rows), y_hy(rows);
    for (int64_t i = 0; i < cols; ++i) x[i] = std::cos(0.01f * static_cast<float>(i));

    omni::matmul_q4_0(w.data(), rows, cols, x.data(), y_ref.data());

    {
        omni::ThreadPool pool(4, false);
        auto mock = omni::make_mock_backend();
        std::string err;
        check(mock->init(&err), "mock 后端初始化");
        omni::HybridExecutor hy(&pool, mock.get(), 0.75);
        int handle = -1;
        check(mock->import_weights(w.data(), w.size() * sizeof(omni::block_q4_0), &handle, &err),
              "mock 零拷贝导入（模拟）");
        hy.gemv(handle, w.data(), omni::DType::Q4_0, x.data(), y_hy.data(), rows, cols);
        double maxdiff = 0.0;
        for (int64_t r = 0; r < rows; ++r) {
            maxdiff = std::fmax(maxdiff, std::fabs(double(y_hy[r]) - double(y_ref[r])));
        }
        std::printf("     max|diff|=%.3e  gpu_rows=%lld cpu_rows=%lld\n", maxdiff,
                    (long long)hy.stats().gpu_rows, (long long)hy.stats().cpu_rows);
        check(maxdiff < 1e-3, "混合结果与纯 CPU 一致");
        check(hy.stats().gpu_calls >= 1, "确实走了 GPU 段");
        check(hy.stats().cpu_rows > 0, "CPU 段也参与了");
    }

    // ---- 3. GPU 失败 -> 自动回退，结果仍正确
    {
        omni::ThreadPool pool(4, false);
        auto bad = std::make_unique<FailingBackend>();
        std::string err;
        bad->init(&err);
        omni::HybridExecutor hy(&pool, bad.get(), 0.75);
        hy.gemv(1, w.data(), omni::DType::Q4_0, x.data(), y_hy.data(), rows, cols);
        double maxdiff = 0.0;
        for (int64_t r = 0; r < rows; ++r) {
            maxdiff = std::fmax(maxdiff, std::fabs(double(y_hy[r]) - double(y_ref[r])));
        }
        check(maxdiff < 1e-3, "GPU 失败后 CPU 补齐，结果不变");
        check(!hy.gpu_enabled(), "一次失败后永久退化（不反复试错）");
    }

    std::printf("\n%s（%d 个失败）\n", g_fail == 0 ? "全部通过" : "存在失败", g_fail);
    return g_fail == 0 ? 0 : 1;
}
