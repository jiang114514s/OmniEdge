// core_engine/tests/test_ops.cpp
// -----------------------------------------------------------------------------
// 零依赖单元测试（不引 gtest，方便在 CI / 手机上直接跑）。
//   g++ -std=c++17 -O2 -Iinclude tests/test_ops.cpp src/*.cpp -o test_ops -lpthread
// -----------------------------------------------------------------------------
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "omni/omni_kv_cache.h"
#include "omni/omni_ops.h"
#include "omni/omni_thread_pool.h"
#include "omni/omni_types.h"

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    std::printf("  [%s] %s\n", cond ? " OK " : "FAIL", what);
    std::fflush(stdout);          // 卡住时也要能看到走到了哪一步（CI 日志同理）
    if (!cond) ++g_fail;
}

bool close_enough(float a, float b, float tol) { return std::fabs(a - b) <= tol; }

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // 无缓冲：进程被 kill 也能留下最后一行
    std::printf("== omni_engine 单元测试 ==\n");

    // ---- 1. fp16 往返
    const float vals[] = {0.0f, 1.0f, -2.5f, 0.1f, 1e-4f, 3.25f};
    bool ok = true;
    for (float v : vals) {
        const float back = omni::fp16_to_fp32(omni::fp32_to_fp16(v));
        if (std::fabs(back - v) > 1e-3f * std::fabs(v) + 1e-5f) ok = false;
    }
    check(ok, "fp16 往返");

    // ---- 2. Q4_0 量化/反量化：误差界是 |d|（非对称量化，最负的极值会被裁到 q=7）
    const int n = 1024;
    std::vector<float> src(n), deq(n);
    for (int i = 0; i < n; ++i) src[i] = std::sin(i * 0.01f) * 0.7f;
    std::vector<omni::block_q4_0> q4(n / omni::kQK);
    omni::quantize_row_q4_0(src.data(), q4.data(), n);
    omni::dequantize_row_q4_0(q4.data(), deq.data(), n);
    float max_err = 0.0f;
    int beyond_half = 0;
    const float d_step = 0.7f / 8.0f;      // |d| = amax/8
    for (int i = 0; i < n; ++i) {
        const float e = std::fabs(src[i] - deq[i]);
        max_err = std::max(max_err, e);
        if (e > d_step * 0.5f) ++beyond_half;
    }
    // 单个元素最坏误差 = |d|（极值被裁）；绝大多数应落在半步以内
    std::printf("     max_err=%.6f |d|=%.6f beyond_half=%d/%d\n", max_err, d_step, beyond_half, n);
    // 语义提醒：q ∈ [-8,7]，正半轴只能表达到 0.875*amax，比 -0.875*amax 更负的值会被裁到同一格。
    // 所以"误差 > 半步"的元素比例不是 0，而是由负尾分布决定（正弦数据实测 ~11%）。
    check(max_err <= d_step * 1.02f, "Q4_0 最大误差 <= |d|");
    check(beyond_half <= n / 6, "Q4_0 负尾裁剪元素 < 17%");

    // ---- 3. 点积与 dequant 后点积一致（验证累加顺序）
    std::vector<float> x(n, 0.5f);
    const float d1 = omni::vec_dot_q4_0(q4.data(), x.data(), n);
    const float d2 = omni::dot_f32(deq.data(), x.data(), n);
    check(close_enough(d1, d2, 1e-3f), "vec_dot_q4_0 == dot(dequant)");

    // ---- 4. matmul 多线程结果 == 单线程结果
    const int rows = 64, cols = 128;
    std::vector<omni::block_q4_0> w(rows * cols / omni::kQK);
    std::vector<float> wf(rows * cols);
    for (size_t i = 0; i < wf.size(); ++i) wf[i] = std::cos(static_cast<float>(i) * 0.001f) * 0.3f;
    omni::quantize_row_q4_0(wf.data(), w.data(), rows * cols);
    std::vector<float> xv(cols, 0.25f), y1(rows, 0.0f), y2(rows, 0.0f);
    omni::matmul_q4_0(w.data(), rows, cols, xv.data(), y1.data());
    for (int r = 0; r < rows; ++r) {
        y2[r] = omni::vec_dot_q4_0(w.data() + r * (cols / omni::kQK), xv.data(), cols);
    }
    bool same = true;
    for (int r = 0; r < rows; ++r) if (!close_enough(y1[r], y2[r], 1e-5f)) same = false;
    check(same, "matmul 行切分 == 单行点积");

    // ---- 5. 线程池并行 for 覆盖完整区间
    {
        omni::ThreadPool pool(4, false);
        std::vector<int> hits(1000, 0);
        pool.parallel_for(1000, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) hits[i] += 1;
        });
        bool all_once = true;
        for (int h : hits) if (h != 1) all_once = false;
        check(all_once, "parallel_for 无遗漏无重复");
    }

    // ---- 6. KV Cache 分页 + 前缀复用
    omni::KvCache kv;
    kv.init(2, 2, 8, 512);
    std::vector<float> kbuf(16, 0.5f), vbuf(16, 0.25f);
    for (int p = 0; p < 300; ++p) kv.write(0, p, kbuf.data(), vbuf.data());
    const int peak = kv.pages_peak();
    check(peak >= 3, "KV 分页按 128 token/页 分配");
    check(kv.k_ptr(0, 299) != nullptr && close_enough(*kv.k_ptr(0, 299), 0.5f, 1e-6f),
          "KV 读取命中");
    kv.reset(128);
    check(kv.k_ptr(0, 200) == nullptr && kv.k_ptr(0, 10) != nullptr, "reset 保留前缀页");
    check(kv.k_ptr(1, 10) == nullptr, "未写入的层返回 nullptr（不野指针）");

    // ---- 7. Arena
    {
        omni::Arena arena(4096);
        void* a = arena.alloc(100);
        void* b = arena.alloc(200, 128);
        check(a != nullptr && b != nullptr && (reinterpret_cast<uintptr_t>(b) % 128 == 0),
              "Arena 对齐分配");
    }

    std::printf("\n%s（%d 个失败）\n", g_fail == 0 ? "全部通过" : "存在失败", g_fail);
    std::fflush(stdout);
    return g_fail == 0 ? 0 : 1;
}
