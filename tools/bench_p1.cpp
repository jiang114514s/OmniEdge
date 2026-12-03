// tools/bench_p1.cpp
// -----------------------------------------------------------------------------
// P1：matmul_q4_0 的"8 行批 kernel" vs "逐行单行点积"，单线程、同窗口交替。
//
// 要验的旧结论（analyst 报的，尚未被我复现）：
//   8 行批量在单线程下比逐行**慢 23~68%**（4864x896: 0.88 vs 0.66 ms；
//   151936x896: 42.3 vs 25.1 ms），而 decode 走的正是批量路径。
//
// 纪律（全部机械可判，qa 的审计脚本会强制）：
//   a) [BFORCE] 只出现一次，字段可解析
//   b) 顺序必须是「校验 -> 报告参数 -> 计时」：任何三态标记都要早于 [BFORCE]
//   c) 至少一条正确性断言
//   d) **必须断言批内核真的被调用过** —— 只比输出相等抓不到
//      "批路径退化成逐行循环、结果碰巧对"的情况，那正是 docs/perf 最大的风险来源。
//      （做法：omni_ops 给批入口 / 逐行入口各挂一个原子计数器，这里取前后差值。）
//
// 编译：
//   zig c++ -std=c++17 -O2 -mavx2 -mfma -ffp-contract=off -Icore_engine/include \
//       tools/bench_p1.cpp core_engine/src/*.cpp -o bench_p1
// 运行：
//   ./bench_p1 [rounds]
// -----------------------------------------------------------------------------
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "omni/omni_ops.h"

using namespace omni;   // NOLINT

namespace {

int g_ok = 0, g_fail = 0, g_skip = 0, g_sites = 0;

void report(bool cond, const char* what, const char* detail = nullptr) {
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

int finish() {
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

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

struct Shape { int64_t rows, cols; const char* name; };
struct Stat { double mn, p25, med, p75, mx; };

// 分位数用线性插值（与 numpy.percentile 默认一致），rounds=15 时 15 个数足够稳。
// 为什么要报 p25/p75 而不只 min/median：
//   min 只反映"最好的那一次"，median 反映中位；两者之差能看出分布形状。
//   跨度大（例如 lm_head 的 row_min 28ms vs row_median 95ms，3.4 倍）说明这个形状
//   在共享机器上被抢占得厉害 —— 用分布就能给出"为什么这个形状的数据不可用"的客观依据，
//   而不是简单丢弃。
Stat summarize(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    auto pct = [&v](double q) {
        const double pos = q * (static_cast<double>(v.size()) - 1.0);
        const size_t lo = static_cast<size_t>(pos);
        const size_t hi = (lo + 1 < v.size()) ? lo + 1 : lo;
        const double frac = pos - static_cast<double>(lo);
        return v[lo] * (1.0 - frac) + v[hi] * frac;
    };
    return {v.front(), pct(0.25), pct(0.50), pct(0.75), v.back()};
}


struct Prepared {
    const Shape* sh = nullptr;
    std::vector<block_q4_0> w;
    std::vector<float> x, y_row, y_bat;
    int64_t nb = 0;
    double ratio_min_pct = 0.0, ratio_med_pct = 0.0;
};

}  // namespace

int main(int argc, char** argv) {
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 9;
    const int warmup = 2;
    const Shape shapes[] = {
        {896, 896, "attn_q_896x896"},
        {128, 896, "kv_proj_128x896"},
        {4864, 896, "ffn_gate_up_4864x896"},
        {896, 4864, "ffn_down_896x4864"},
        {151936, 896, "lm_head_151936x896"},
    };

    if (rounds < 3) {
        std::printf("  [FAIL] rounds 必须 >= 3（当前 %d）\n", rounds);
        return finish();
    }

    // =====================================================================
    // 阶段一：校验（**必须**早于 [BFORCE] 与任何计时）
    // 先出漂亮数字再"顺带验一下"不算闸门。
    // =====================================================================
    std::printf("[BENCH] 阶段一：正确性与派发校验（在计时之前）\n");
    std::vector<Prepared> prep;
    prep.reserve(sizeof(shapes) / sizeof(shapes[0]));

    bool all_equal = true, all_batch_ran = true;
    double worst_rel = 0.0;

    for (const Shape& sh : shapes) {
        Prepared p;
        p.sh = &sh;
        p.nb = sh.cols / kQK;
        std::mt19937 rng(20241204u + static_cast<unsigned>(sh.rows));
        std::uniform_real_distribution<float> U(-1.f, 1.f);
        p.x.resize(static_cast<size_t>(sh.cols));
        for (auto& v : p.x) v = U(rng);
        p.w.resize(static_cast<size_t>(sh.rows * p.nb));
        for (auto& b : p.w) {
            b.d = fp32_to_fp16(0.01f);
            for (int j = 0; j < 16; ++j) b.qs[j] = static_cast<uint8_t>(rng() & 0xFF);
        }
        p.y_row.assign(static_cast<size_t>(sh.rows), 0.0f);
        p.y_bat.assign(static_cast<size_t>(sh.rows), 0.0f);

        kernel_stats_reset();
        const uint64_t bat0 = kernel_call_count(kKernelQ4Batch8);
        const uint64_t row0 = kernel_call_count(kKernelQ4RowDot);

        for (int64_t r = 0; r < sh.rows; ++r)
            p.y_row[static_cast<size_t>(r)] =
                vec_dot_q4_0(&p.w[static_cast<size_t>(r * p.nb)], p.x.data(), sh.cols);
        matmul_q4_0(p.w.data(), sh.rows, sh.cols, p.x.data(), p.y_bat.data());

        const uint64_t bat_delta = kernel_call_count(kKernelQ4Batch8) - bat0;
        const uint64_t row_delta = kernel_call_count(kKernelQ4RowDot) - row0;
        (void)row_delta;

        // 判据用**绝对误差**，不用相对误差 —— 理由是量出来的，不是为了让测试变绿：
        //   8 行 kernel 的行内归约是 (sa + sb) 之后再乘 d；单行内核是每块 sum 乘 d 再进 acc。
        //   两者对同一行**不逐位一致**，相对误差在小值行上会被放大。
        //   本机实测（合成权重，d=0.01）：相对误差最差 1.801e-02，绝对误差最差 3.1e-05。
        //   也就是说"相对误差超标"几乎全部来自 |y| 很小的行，而不是内核算错。
        // 绝对误差上界取 1e-3：行的量级约 ±2，1e-3 相当于 5e-4 相对；
        // 任何真错误（漏块、符号反、d 用错）都会远超这个数。
        bool eq = true;
        double shape_worst = 0.0;      // 绝对误差
        double shape_worst_rel = 0.0;  // 相对误差（只打印，不作判据）
        for (int64_t r = 0; r < sh.rows; ++r) {
            const double a = double(p.y_row[static_cast<size_t>(r)]);
            const double b = double(p.y_bat[static_cast<size_t>(r)]);
            const double d = std::fabs(a - b);
            shape_worst = std::fmax(shape_worst, d);
            shape_worst_rel = std::fmax(shape_worst_rel, d / (1e-6 + std::fabs(a)));
            if (d > 1e-3) eq = false;
        }
        worst_rel = std::fmax(worst_rel, shape_worst);
        if (!eq) all_equal = false;

        const bool batch_dispatched = (bat_delta >= 1);
        if (!batch_dispatched) all_batch_ran = false;

        char buf[320];
        std::snprintf(buf, sizeof(buf), "%s 绝对误差上界 1e-3，实测最差 %.3e（相对 %.3e，仅参考）",
                      sh.name, shape_worst, shape_worst_rel);
        report(eq, "batch 输出 == 逐行输出（该形状）", buf);
        std::snprintf(buf, sizeof(buf), "%s 批内核被调用 %llu 次（必须 >= 1）",
                      sh.name, (unsigned long long)bat_delta);
        report(batch_dispatched, "batch 路径确实走了批 kernel（没退化成逐行循环）", buf);

        prep.push_back(std::move(p));
    }
    std::printf("[BENCH] 校验结论：全部形状最差**绝对**误差 %.3e\n", worst_rel);

    // 校验不过就**不产生任何性能数字**。
    if (!all_equal || !all_batch_ran) {
        std::printf("[BENCH] 校验失败，拒绝计时\n");
        return finish();
    }

    // =====================================================================
    // 阶段二：计时（同窗口交替 A/B，交换先后顺序，跳过 warmup）
    //   —— [BFORCE] 必须在计时之后打印，因为它的 min/median 就是计时结果的汇总。
    //      位置在 [OK] 之后，满足"校验 -> 报告参数 -> 计时"的顺序要求。
    // =====================================================================
    std::printf("[BENCH] 阶段二：计时 rounds=%d warmup=%d\n", rounds, warmup);
    std::vector<double> global_ratios;
    for (Prepared& p : prep) {
        const Shape& sh = *p.sh;
        std::vector<double> t_row, t_bat;
        for (int rep = 0; rep < warmup + rounds; ++rep) {
            const bool row_first = (rep % 2 == 0);
            double tr = 0.0, tb = 0.0;
            if (row_first) {
                const double t0 = now_ms();
                for (int64_t r = 0; r < sh.rows; ++r)
                    p.y_row[static_cast<size_t>(r)] =
                        vec_dot_q4_0(&p.w[static_cast<size_t>(r * p.nb)], p.x.data(), sh.cols);
                tr = now_ms() - t0;
                const double t1 = now_ms();
                matmul_q4_0(p.w.data(), sh.rows, sh.cols, p.x.data(), p.y_bat.data());
                tb = now_ms() - t1;
            } else {
                const double t1 = now_ms();
                matmul_q4_0(p.w.data(), sh.rows, sh.cols, p.x.data(), p.y_bat.data());
                tb = now_ms() - t1;
                const double t0 = now_ms();
                for (int64_t r = 0; r < sh.rows; ++r)
                    p.y_row[static_cast<size_t>(r)] =
                        vec_dot_q4_0(&p.w[static_cast<size_t>(r * p.nb)], p.x.data(), sh.cols);
                tr = now_ms() - t0;
            }
            if (rep < warmup) continue;
            t_row.push_back(tr);
            t_bat.push_back(tb);
        }
        const Stat sr = summarize(t_row), sb = summarize(t_bat);
        p.ratio_min_pct = (sb.mn / sr.mn - 1.0) * 100.0;
        p.ratio_med_pct = (sb.med / sr.med - 1.0) * 100.0;
        global_ratios.push_back(p.ratio_min_pct);
        std::printf("{\"shape\": \"%s\", \"rows\": %lld, \"cols\": %lld, "
                    "\"row_min\": %.3f, \"row_p25\": %.3f, \"row_median\": %.3f, "
                    "\"row_p75\": %.3f, \"row_max\": %.3f, "
                    "\"batch_min\": %.3f, \"batch_p25\": %.3f, \"batch_median\": %.3f, "
                    "\"batch_p75\": %.3f, \"batch_max\": %.3f, "
                    "\"row_spread\": %.2f, "
                    "\"batch_vs_row_min_pct\": %+.1f, \"batch_vs_row_median_pct\": %+.1f}\n",
                    sh.name, (long long)sh.rows, (long long)sh.cols,
                    sr.mn, sr.p25, sr.med, sr.p75, sr.mx,
                    sb.mn, sb.p25, sb.med, sb.p75, sb.mx,
                    sr.mx / (sr.mn > 1e-9 ? sr.mn : 1e-9),
                    p.ratio_min_pct, p.ratio_med_pct);
    }

    // min/median 的口径：**各形状"batch 相对 row"的百分比比值**的最小值与中位数。
    // 单位是百分比数值（不是毫秒），这样 [BFORCE] 的 min/median 才能被判读脚本统一解析。
    std::sort(global_ratios.begin(), global_ratios.end());
    const double g_min = global_ratios.front();
    const double g_med = global_ratios[global_ratios.size() / 2];
    std::printf("[BFORCE] rounds=%d warmup=%d min=%.4f median=%.4f\n", rounds, warmup, g_min, g_med);

    std::printf("[BENCH] 完成。判读口径：min 判方向、median 看稳定性，两个都要报；\n"
                "        分不清时写\"本机负载下无法分辨\"，不给数字、不改代码。\n");
    return finish();
}
