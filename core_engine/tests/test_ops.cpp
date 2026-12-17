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

#include "omni/omni_affinity.h"
#include "omni/omni_kv_cache.h"
#include "omni/omni_ops.h"
#include "omni/omni_thread_pool.h"
#include "omni/omni_types.h"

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

    // ---- 6.5 连续页池（v0.11.0-dev.53）：单块分配后的语义不变
    //
    // 改动的动机是 decode 热路径：k_ptr()/v_ptr() 从"查 table_ 取 Page* 再解引用"
    // 变成"查 table_ 取页 index 再指针加法"。数值契约必须原样保持，这里逐条守住：
    //   a) 两个层写同一位置，各自读回自己的值（页池是共享的，若 index 映射写错会串）
    //   b) reset 后页还回池子、可被重新分配（不是 "slot = -1 就永远丢了"）
    //   c) pages_allocated()/pages_peak() 口径不变（页池按层共享）
    {
        omni::KvCache kv2;
        kv2.init(2, 2, 8, 512);
        std::vector<float> ka(16), va(16);
        for (int p = 0; p < 300; ++p) {
            for (int i = 0; i < 16; ++i) {
                ka[static_cast<size_t>(i)] = static_cast<float>(p * 16 + i);
                va[static_cast<size_t>(i)] = -static_cast<float>(p * 16 + i);
            }
            kv2.write(0, p, ka.data(), va.data());
            // 第 1 层写不同的值：如果页映射串了，这两层会互相覆盖
            for (int i = 0; i < 16; ++i) {
                ka[static_cast<size_t>(i)] = 1000000.0f + static_cast<float>(p * 16 + i);
                va[static_cast<size_t>(i)] = -1000000.0f - static_cast<float>(p * 16 + i);
            }
            kv2.write(1, p, ka.data(), va.data());
        }
        bool layer0_ok = true, layer1_ok = true;
        for (int p = 0; p < 300; ++p) {
            const float* k0 = kv2.k_ptr(0, p);
            const float* k1 = kv2.k_ptr(1, p);
            if (!k0 || !k1) { layer0_ok = false; layer1_ok = false; continue; }
            for (int i = 0; i < 16; ++i) {
                if (k0[i] != static_cast<float>(p * 16 + i)) layer0_ok = false;
                if (k1[i] != 1000000.0f + static_cast<float>(p * 16 + i)) layer1_ok = false;
            }
        }
        check(layer0_ok, "连续页池：第 0 层逐值读回");
        check(layer1_ok, "连续页池：第 1 层逐值读回（与第 0 层不串）");

        const int before = kv2.pages_allocated();
        const int peak_before = kv2.pages_peak();
        kv2.reset(0);
        check(kv2.pages_allocated() == 0, "连续页池：reset(0) 归还全部页");
        // 再写满一遍，页池应能复用归还的页，峰值不涨
        for (int p = 0; p < 300; ++p) {
            for (int i = 0; i < 16; ++i) ka[static_cast<size_t>(i)] = static_cast<float>(p * 16 + i);
            kv2.write(0, p, ka.data(), ka.data());
        }
        check(kv2.pages_peak() <= peak_before,
              "连续页池：reset 后复用页，峰值不超首轮");
        check(before > 0, "连续页池：未 reset 前确实分配过页（前置条件自检）");
    }

    // ---- 6.4 向量内核自检（x86=AVX2, ARM=NEON；对不上会自动退回标量）
    {
        std::string detail;
        const bool ok = omni::omni_simd_selfcheck(&detail);
        std::printf("     %s\n", detail.c_str());
        check(ok, "向量内核与标量内核数值一致（自检）");
    }

    // ---- 6.4b 整数点积（Q4_0 × Q8_0）
    // 这条路径不与浮点逐位一致（激活多了一次 Q8 量化），所以断言分两层：
    //   1) SIMD 整数内核 == 标量整数内核（同一算术，只换分块顺序）—— 必须严格一致
    //   2) 与浮点参考的相对误差在 1% 以内 —— 量化误差的边界，超过就是实现写错了
    {
        const int nb = 16;
        const int64_t n = nb * omni::kQK;
        std::vector<omni::block_q4_0> w4(static_cast<size_t>(nb));
        std::vector<float> x(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) x[static_cast<size_t>(i)] = std::sin(0.11f * i) * 1.7f;
        uint32_t st = 12345u;
        for (int b = 0; b < nb; ++b) {
            w4[static_cast<size_t>(b)].d = omni::fp32_to_fp16(0.01f + 0.001f * b);
            for (int j = 0; j < 16; ++j) {
                st = st * 1103515245u + 12345u;
                const int lo = static_cast<int>((st >> 16) & 0x0F);
                st = st * 1103515245u + 12345u;
                const int hi = static_cast<int>((st >> 16) & 0x0F);
                w4[static_cast<size_t>(b)].qs[j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
        std::vector<omni::block_q8_0> xq(static_cast<size_t>(nb));
        std::vector<int32_t> xs(static_cast<size_t>(nb));
        omni::quantize_row_q8_0_sums(x.data(), xq.data(), xs.data(), n);

        const float asimd = omni::vec_dot_q4_0_q8_0(w4.data(), xq.data(), xs.data(), n);
        const float ref = omni::vec_dot_q4_0(w4.data(), x.data(), n);
        const float rel = std::fabs(asimd - ref) / (1e-6f + std::fabs(ref));
        check(rel < 0.01f, "整数点积与浮点参考相对误差 < 1%");

        // 整行矩阵乘必须等于逐行点积
        const int rows = 9;   // 故意不是 4 的倍数，覆盖 4 行 kernel 的尾巴
        std::vector<omni::block_q4_0> wm(static_cast<size_t>(rows * nb));
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                wm[static_cast<size_t>(r * nb + b)] = w4[static_cast<size_t>((r + b) % nb)];
            }
        }
        std::vector<float> ym(static_cast<size_t>(rows), 0.0f);
        omni::matmul_q4_0_q8(wm.data(), rows, n, xq.data(), xs.data(), ym.data());
        float maxd = 0.0f;
        for (int r = 0; r < rows; ++r) {
            const float expect = omni::vec_dot_q4_0_q8_0(
                wm.data() + static_cast<int64_t>(r) * nb, xq.data(), xs.data(), n);
            maxd = std::max(maxd, std::fabs(ym[static_cast<size_t>(r)] - expect));
        }
        check(maxd < 1e-4f, "整数矩阵乘 4 行 kernel == 单行点积");

        // 开关必须真的生效（关闭后回到浮点语义）
        omni::set_int_dot(false);
        const bool off = !omni::int_dot_enabled();
        omni::set_int_dot(true);
        check(off && omni::int_dot_enabled(), "OMNI_INT_DOT 开关生效");
    }

    // ---- 6.5 大核选择：真机踩坑的回归（SM8550 三档频率）
    {
        // OnePlus PKG110 / SM8550：cpu0-2=2016MHz, cpu3-6=2803MHz, cpu7=3187MHz
        const std::vector<int> sm8550 = {2016000, 2016000, 2016000, 2803200,
                                         2803200, 2803200, 2803200, 3187200};
        const std::vector<int> picked = omni::select_performance_cores(sm8550);
        // 旧实现（90% 硬阈值）只会留下 cpu7；正确结果是 3、4、5、6、7 五颗
        bool has_all = picked.size() == 5;
        for (int want : {3, 4, 5, 6, 7}) {
            if (std::find(picked.begin(), picked.end(), want) == picked.end()) has_all = false;
        }
        check(has_all, "大核选择：SM8550 三档频率 -> [7,3,4,5,6]");
        check(!picked.empty() && picked.front() == 7, "大核按频率降序（最高频在最前）");

        // 单一频率（例如桌面/模拟器）：全部核都算大核
        const std::vector<int> flat = {2000000, 2000000, 2000000, 2000000};
        check(omni::select_performance_cores(flat).size() == 4, "同频机器：全部核入选");

        // 频率全读不到：返回空，由 detect_topology 走"全部核参与"的兜底
        check(omni::select_performance_cores({0, 0, 0}).empty(), "频率全未知：返回空交给兜底");
    }

    // ---- 7. Arena
    {
        omni::Arena arena(4096);
        void* a = arena.alloc(100);
        void* b = arena.alloc(200, 128);
        check(a != nullptr && b != nullptr && (reinterpret_cast<uintptr_t>(b) % 128 == 0),
              "Arena 对齐分配");
    }

    // ---- 8. RoPE 查表 vs 现算：必须逐位相同
    //
    // 这条不是"误差够小"就算过 —— 查表版把 pow/cos/sin 提到循环外，
    // 目的是省掉重复计算。如果它连数值都变了，那它就不是优化而是改语义。
    // 所以这里比的是 ::memcmp 意义的逐位相等，容差 0。
    {
        const int64_t head_dim = 64;
        const int64_t max_pos = 64;
        const int64_t half = head_dim / 2;
        const float theta = 1000000.0f;

        std::vector<float> ct(static_cast<size_t>(max_pos * half));
        std::vector<float> st(static_cast<size_t>(max_pos * half));
        omni::rope_precompute(head_dim, max_pos, theta, ct.data(), st.data());

        // 先确认表本身与直接算的值一致（单点校验，防止表整体错位）
        bool tab_ok = true;
        for (int64_t p : {int64_t(0), int64_t(1), int64_t(7), int64_t(63)}) {
            for (int64_t i : {int64_t(0), int64_t(1), int64_t(15), int64_t(31)}) {
                const float freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
                const float ang = static_cast<float>(p) * freq;
                if (ct[(size_t)(p * half + i)] != std::cos(ang)) tab_ok = false;
                if (st[(size_t)(p * half + i)] != std::sin(ang)) tab_ok = false;
            }
        }
        check(tab_ok, "rope_precompute 表与现算逐位相同");

        // 再确认 rope_apply_table 与 rope_apply 输出逐位相同
        const int64_t n_head = 14, n_kv_head = 2;
        std::vector<float> q_ref(static_cast<size_t>(n_head * head_dim));
        std::vector<float> k_ref(static_cast<size_t>(n_kv_head * head_dim));
        std::vector<float> q_tab = q_ref, k_tab = k_ref;
        for (size_t i = 0; i < q_ref.size(); ++i) q_ref[i] = std::sin(0.11f * static_cast<float>(i)) * 1.7f;
        for (size_t i = 0; i < k_ref.size(); ++i) k_ref[i] = std::cos(0.07f * static_cast<float>(i)) * 0.9f;
        q_tab = q_ref;
        k_tab = k_ref;

        bool bitwise_ok = true;
        int64_t mismatch_pos = -1;
        for (int64_t pos = 0; pos < max_pos; ++pos) {
            q_ref = q_tab; k_ref = k_tab;
            std::vector<float> qa = q_tab, ka = k_tab;
            omni::rope_apply(qa.data(), ka.data(), n_head, n_kv_head, head_dim,
                             static_cast<int>(pos), theta);

            std::vector<float> qb = q_tab, kb = k_tab;
            omni::rope_apply_table(qb.data(), kb.data(), n_head, n_kv_head, head_dim,
                                   static_cast<int>(pos), ct.data(), st.data());

            if (std::memcmp(qa.data(), qb.data(), qa.size() * sizeof(float)) != 0 ||
                std::memcmp(ka.data(), kb.data(), ka.size() * sizeof(float)) != 0) {
                bitwise_ok = false;
                mismatch_pos = pos;
                break;
            }
        }
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%s", bitwise_ok ? "64 个位置全一致" : "首个不一致位置已记录");
        check(bitwise_ok, "rope_apply_table == rope_apply（逐位）", buf);
        if (!bitwise_ok) std::printf("         首个不一致 pos=%lld\n",
                                     static_cast<long long>(mismatch_pos));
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
