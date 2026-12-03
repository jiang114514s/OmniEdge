// core_engine/tests/test_exp_accuracy.cpp
// -----------------------------------------------------------------------------
// 近似函数本身的正确性：omni_exp_approx(x) vs std::exp(x)。
//
// 为什么需要它（这条是被真事逼出来的）：
//   v0.11 把 swiglu 换成向量化的 Cephes 式 exp，其中一个常数写反了，
//   结果 exp_approx(x) ≡ exp(x)+1（相对误差 73%~135%）。当时的测试全绿：
//     * test_ops 19/19 —— 它不碰 swiglu；
//     * test_hybrid 28/28 —— 只在 mock 后端上和纯 CPU 比，两边错得一样就"一致"；
//     * simd selfcheck PASS —— 它只比 q4/q8 点积；
//     * test_forward 在迷你模型上逐位一致 —— hidden=64 的随机权重模型，
//       logits 对 silu 的误差根本不敏感。
//   也就是：**跨语言 logits 对比会被量化噪声和模型尺寸掩盖，函数级对比不会。**
//
// 判据（相对误差 < 1e-6）：
//   单精度 exp 的 ulp 约 6e-8（在 1.0 附近）。一个正确的多项式近似，相对误差应在
//   1e-7 量级；留一个数量级余量到 1e-6，既能容忍不同 libm/poly 实现，又能抓住
//   "常数符号写反""少乘一次""范围归约错一个 2π" 这一类数量级错误。
//
// 编译：与其它测试一样走 scripts/ci_cpp.py（zig c++ / g++），无需 cmake。
// -----------------------------------------------------------------------------
#include <cmath>
#include <cstdio>
#include <vector>

#include "omni/omni_ops.h"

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

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("== exp 近似函数精度 ==\n");

    // 覆盖 [-20, 20]，4001 个点（步长 0.01）：既覆盖溢出前的最后一段（20 → 4.85e8），
    // 也覆盖逐位下溢区（-20 → 2.06e-9，相对误差仍然有意义）。
    const int N = 4001;
    double worst_rel = 0.0;
    double worst_x = 0.0;
    int bad = 0;
    double worst_at_1 = 0.0;
    for (int i = 0; i < N; ++i) {
        const double x = -20.0 + 40.0 * static_cast<double>(i) / static_cast<double>(N - 1);
        const double want = std::exp(x);
        const double got = static_cast<double>(omni::omni_exp_approx(static_cast<float>(x)));
        const double rel = std::fabs(got - want) / want;
        if (rel > worst_rel) {
            worst_rel = rel;
            worst_x = x;
        }
        if (std::fabs(x) < 1e-6) worst_at_1 = rel;
        if (!(rel < 1e-6)) {
            ++bad;
            if (bad <= 5) {
                std::printf("     x=% .3f  got=%.9e  want=%.9e  相对误差 %.3e\n", x, got, want, rel);
            }
        }
    }
    std::printf("     %d 个采样点：最坏相对误差 %.3e（x=%.2f），共 %d 点超 1e-6\n",
                N, worst_rel, worst_x, bad);
    check(bad == 0, "omni_exp_approx 在 [-20,20] 上相对误差 < 1e-6");

    // 单独钉住 0 附近：exp(0) 必须精确是 1（符号写反的 bug 在这里是 +1 → 2）
    {
        const double at0 = static_cast<double>(omni::omni_exp_approx(0.0f));
        std::printf("     exp_approx(0) = %.9f（std::exp(0) = 1.0）\n", at0);
        check(std::fabs(at0 - 1.0) < 1e-6, "exp_approx(0) == 1（符号写反的最短曝光点）");
    }

    // 单调性：exp 在实数上严格单调增，近似实现若把尾数高位搞错会在某处回折
    {
        bool mono = true;
        float prev = omni::omni_exp_approx(-20.0f);
        for (int i = 1; i < 1200; ++i) {
            const float x = -20.0f + 0.02f * static_cast<float>(i);
            const float cur = omni::omni_exp_approx(x);
            if (!(cur >= prev)) {
                mono = false;
                std::printf("     非单调：x=%.3f 时 %.9e < 上一个 %.9e\n", x, cur, prev);
                break;
            }
            prev = cur;
        }
        check(mono, "exp_approx 在 [-20, 4] 上严格单调不降");
    }

    // 几条硬边界：溢出保护（x 很大时不能产生 NaN）与深负区（不能变成 inf/NaN）
    {
        const float big = omni::omni_exp_approx(80.0f);
        const float neg = omni::omni_exp_approx(-60.0f);
        std::printf("     exp_approx(80) = %.6e, exp_approx(-60) = %.6e\n", big, neg);
        check(std::isfinite(big) && big > 1e30f, "exp_approx(80) 有限且量级正确（无 NaN）");
        check(neg >= 0.0f && neg < 1e-20f, "exp_approx(-60) 落在 (0, 1e-20)，不产生负数或 NaN");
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
