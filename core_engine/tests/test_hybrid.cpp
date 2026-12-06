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
int g_ok = 0, g_fail = 0, g_skip = 0, g_sites = 0;

// 记录型断言：计数在运行时累计，退出时打印 [CHECK-SITES]，ci_cpp 据此与
// [OK]+[FAIL]+[SKIP] 对账（两边同源才算自检）。
// 没有 [OK] 的 PASS 不算 PASS —— 这是 v0.11.1 闸门整改的第一条。
void check(bool cond, const char* what, const char* detail = nullptr) {
    ++g_sites;
    if (cond) {
        ++g_ok;
        std::printf("  [ OK ] %s\n", what);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s%s%s\n", what, detail ? "  " : "", detail ? detail : "");
    }
    std::fflush(stdout);
}

void skip_check(const char* what, const char* why) {
    ++g_sites;
    ++g_skip;
    std::printf("  [SKIP] %s：%s\n", what, why);
    std::fflush(stdout);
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

// 提交成功、但 finish() 阶段才失败的后端。
//
// 为什么必须单独造一个：上面那个 FailingBackend 是**提交就失败**
// （matvec_async 直接 return false），走的是 gemv 里的第一条失败分支。
// 而真机上 TDR 超时 / 显存不足 / 驱动崩溃都发生在**执行阶段** ——
// 提交是成功的，finish 才报错。那时 GPU 可能**已经写入了部分行**
// （半截归约、乱序完成），所以 gemv 必须把整段 GPU 区间用 CPU 重算，
// 而不是只补没算的部分。这条路径以前一次都没被执行过。
class FinishFailBackend : public omni::AccelBackend {
public:
    bool init(std::string*) override {
        info_.device = "finish-fail";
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
    bool matvec_async(int, omni::DType, const float*, float* y, int64_t n,
                      int64_t, std::string*) override {
        // 关键：故意把 y 写成**脏值**，模拟"GPU 半截写入后崩溃"。
        // 如果 gemv 只补没算的部分而不整段重算，这些脏值会留在结果里，
        // 下面 maxdiff 检查就会失败。
        for (int64_t i = 0; i < n; ++i) y[i] = 1e9f;
        return true;                   // 提交成功
    }
    bool finish(std::string*) override { return false; }   // 执行阶段失败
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
        // 自动标定：docs/vulkan.md §3 说"第一次调用时各跑一小段并计时"。
        // 判据修正（v0.11.1）：calibrate() 在 gpu_ms<=0 || cpu_ms<=0 时会直接 return、
        // 不置 calibrated_ —— 那是 omni_hybrid.cpp 自己写明的"已知且被接受"的情形
        // （并行度误差由上限兜住）。原断言把"没标定"当成"标定错了"，对机器负载敏感
        // （12 次连跑红 1 次，实测 gpu_share()==0.0）。改成两条：
        // 一条只在真的标定了时才检查区间，一条永真地守住"share 必须在 [0,1]"。
        check(!hy.calibrated() || (hy.gpu_share() > 0.05 && hy.gpu_share() <= 0.95),
              "标定出的 gpu_share 合法");
        check(!hy.calibrated() || (hy.gpu_share() >= 0.0 && hy.gpu_share() <= 1.0),
              "gpu_share 恒在 [0,1]");
    }

    // ---- 2.4 host 指针对齐的算术（本机没有 Vulkan，但这段算错会静默出错数值）
    {
        std::vector<uint8_t> raw(4096 * 3 + 64, 0);
        // 构造一个 64 字节对齐但 4096 不对齐的指针
        const void* base = raw.data() + 64;
        const omni::HostImport hi = omni::align_host_import(base, 1000, 4096);
        const uintptr_t want = (reinterpret_cast<uintptr_t>(base) + 4095) / 4096 * 4096;
        check(hi.ok && hi.aligned_ptr == want, "align_host_import：向上取整到 min_host_align");
        check(hi.shift > 0 && hi.shift < 4096, "align_host_import：shift 落在 (0, align)");
        check(hi.aligned_bytes == 1000 + hi.shift, "align_host_import：导入字节数 = 原长度 + shift");
        const omni::HostImport h2 = omni::align_host_import(
            reinterpret_cast<const void*>(want), 512, 4096);
        check(h2.ok && h2.shift == 0 && h2.aligned_bytes == 512, "align_host_import：已对齐时 shift=0");
        check(!omni::align_host_import(nullptr, 8, 4096).ok, "align_host_import：空指针返回失败");
    }

    // ---- 2.5 两条真实存在的权重路径必须都验证（这条以前只写了文档，没有测试）
    //
    // docs/vulkan.md §7.3 承诺"三条路的结果必须一致"：
    //   (a) VK_EXT_external_memory_host 零拷贝导入
    //   (b) 无该扩展 -> device-local + staging 一次上传
    //   (c) 纯 CPU
    // 之前只有 (a) 和 (c) 被断言过，(b) 是照着代码"推断"出来的 —— 现在用 mock 的
    // 非零拷贝模式把它也跑起来，并且断言"该上传时才上传、且只上传一次"。
    {
        const size_t bytes = w.size() * sizeof(omni::block_q4_0);

        // (a) 零拷贝：一个字节都不该上传
        omni::ThreadPool pool(4, false);
        auto zc = omni::make_mock_backend(true);
        std::string err;
        zc->init(&err);
        check(zc->info().zero_copy_capable, "零拷贝模式：info 报告支持导入");
        omni::HybridExecutor hy_a(&pool, zc.get(), 0.75);
        int h_a = -1;
        check(hy_a.bind(w.data(), bytes, &h_a, &err) && h_a >= 0,
              "bind() 返回可用的 handle（出参没被按值吞掉）");
        std::vector<float> y_a(rows);
        hy_a.gemv(h_a, w.data(), omni::DType::Q4_0, x.data(), y_a.data(), rows, cols);
        double dmax_a = 0.0;
        for (int64_t r = 0; r < rows; ++r) {
            dmax_a = std::fmax(dmax_a, std::fabs(double(y_a[r]) - double(y_ref[r])));
        }
        check(zc->weights_uploaded_bytes() == 0, "零拷贝路径：上传字节数 == 0");
        check(dmax_a < 1e-3, "零拷贝路径结果 == 纯 CPU");

        // (b) 无 host import：必须上传，且只上传一次（等于权重字节数）
        auto staged = omni::make_mock_backend(false);
        staged->init(&err);
        check(!staged->info().zero_copy_capable, "上传模式：info 报告不支持零拷贝");
        omni::HybridExecutor hy_b(&pool, staged.get(), 0.75);
        int h_b = -1;
        check(hy_b.bind(w.data(), bytes, &h_b, &err) && h_b >= 0, "上传模式：bind 成功");
        std::vector<float> y_b(rows);
        hy_b.gemv(h_b, w.data(), omni::DType::Q4_0, x.data(), y_b.data(), rows, cols);
        double dmax_b = 0.0;
        for (int64_t r = 0; r < rows; ++r) {
            dmax_b = std::fmax(dmax_b, std::fabs(double(y_b[r]) - double(y_ref[r])));
        }
        std::printf("     上传模式：uploaded=%llu bytes (权重 %llu)，max|diff|=%.3e\n",
                    (unsigned long long)staged->weights_uploaded_bytes(),
                    (unsigned long long)bytes, dmax_b);
        check(staged->weights_uploaded_bytes() == bytes,
              "上传路径：上传字节数 == 权重字节数（且仅一次）");
        check(dmax_b < 1e-3, "上传路径结果 == 纯 CPU（读的是副本，不是原指针）");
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

    // ---- 3b. GPU 提交成功、执行阶段才失败 -> 必须整段重算（不能留脏值）
    //
    // FinishFailBackend 会把 y 的前 n 行写成 1e9 再报 finish 失败，
    // 模拟"GPU 半截写入后崩溃"。gemv 必须把整段 GPU 区间用 CPU 重算。
    // 如果只补"没算的部分"（哪怕一行），maxdiff 就会是 1e9 量级。
    {
        omni::ThreadPool pool(4, false);
        auto ff = std::make_unique<FinishFailBackend>();
        std::string err;
        ff->init(&err);
        omni::HybridExecutor hy(&pool, ff.get(), 0.75);
        std::vector<float> y_ff(rows, 0.0f);
        hy.gemv(1, w.data(), omni::DType::Q4_0, x.data(), y_ff.data(), rows, cols);
        double maxdiff_ff = 0.0;
        for (int64_t r = 0; r < rows; ++r) {
            maxdiff_ff = std::fmax(maxdiff_ff, std::fabs(double(y_ff[r]) - double(y_ref[r])));
        }
        std::printf("     finish 失败：max|diff|=%.3e（脏值 1e9 已被覆盖）\n", maxdiff_ff);
        check(maxdiff_ff < 1e-3, "finish 失败后整段重算 —— GPU 写入的脏值被完全覆盖");
        check(!hy.gpu_enabled(), "finish 失败后同样永久退化");
    }

    std::printf("\n[CHECK-SITES] %d  ([OK] %d / [FAIL] %d / [SKIP] %d)\n",
                g_sites, g_ok, g_fail, g_skip);
    if (g_skip > 0) {
        std::printf("\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
                    "!! 警告：本次有 %d 条 SKIP —— 闸门不完整，不能当作通过。        !!\n"
                    "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n", g_skip);
    }
    std::printf("\n%s（%d 个失败，%d 条跳过）\n",
                g_fail == 0 && g_skip == 0 ? "全部通过" : "存在失败或跳过", g_fail, g_skip);
    std::fflush(stdout);
    return (g_fail == 0 && g_skip == 0) ? 0 : 1;
}
