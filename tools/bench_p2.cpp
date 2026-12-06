// tools/bench_p2.cpp
// -----------------------------------------------------------------------------
// P2：线程池**派发开销**与**并行粒度**的实测。
//
// 这一版是 INC-007 之后的修正版。上一版全部数字作废，原因见文件末尾注释。
//
// 纪律（与 bench_p1 同一套）：
//   a) [BFORCE] 只出现一次、字段可解析
//   b) 顺序：校验 -> 报告参数 -> 计时（任何三态标记都早于 [BFORCE]）
//   c) 至少一条正确性断言
//   d) **必须证明这次测的是并行，不是串行短路**
//      —— 上一版栽在这里：serial_mode_ 被前一轮大派发置位后没复位，
//         后面所有小派发都走主线程，于是"派发开销"测出 0.1 us（物理上不可能）。
//
// 断言写法（本轮新增的通用规则）：
//   **优先写"== 期望值"，其次才是"< 上界"。**
//   上界型判据天生抓不到"该等于 0 却不等于 0"的错误 ——
//   上一版的 report(hits <= 1000000) 就是恒真条件：串行全命中时 hits 才 15，照样通过。
//
// 编译：
//   zig c++ -std=c++17 -O3 -mavx2 -mfma -ffp-contract=off -Icore_engine/include \
//       tools/bench_p2.cpp core_engine/src/*.cpp -o bench_p2
// 运行：
//   ./bench_p2 [rounds]
// -----------------------------------------------------------------------------
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

#include "omni/omni_thread_pool.h"

using namespace omni;   // NOLINT

namespace {

int g_ok = 0, g_fail = 0, g_skip = 0, g_sites = 0;

void report(bool cond, const char* what, const char* detail = nullptr) {
    ++g_sites;
    if (cond) { ++g_ok; std::printf("  [ OK ] %s\n", what); }
    else {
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

double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

struct Stat { double mn, p25, med, p75, mx; };

Stat summarize(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    auto pct = [&v](double q) {
        const double pos = q * (static_cast<double>(v.size()) - 1.0);
        const size_t lo = static_cast<size_t>(pos);
        const size_t hi = (lo + 1 < v.size()) ? lo + 1 : lo;
        const double f = pos - static_cast<double>(lo);
        return v[lo] * (1.0 - f) + v[hi] * f;
    };
    return {v.front(), pct(0.25), pct(0.50), pct(0.75), v.back()};
}

}  // namespace

int main(int argc, char** argv) {
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 15;
    const int warmup = 3;
    if (rounds < 5) {
        std::printf("  [FAIL] rounds 必须 >= 5（当前 %d）\n", rounds);
        return finish();
    }

    ThreadPool pool(8, false);
    const int64_t nt = pool.size();

    // =====================================================================
    // 阶段一：校验（必须早于 [BFORCE] 与计时）
    // =====================================================================
    std::printf("[BENCH] 阶段一：并行性校验（在计时之前）\n");

    // --- 判据 1（等式）：全覆盖、不漏不重 ---
    {
        const int64_t total = 100000;
        std::atomic<int64_t> seen{0}, calls{0};
        pool.parallel_for(total, [&](int64_t b, int64_t e) {
            calls.fetch_add(1, std::memory_order_relaxed);
            seen.fetch_add(e - b, std::memory_order_relaxed);
        });
        char buf[192];
        std::snprintf(buf, sizeof(buf), "total=%lld 覆盖=%lld 块数=%lld 期望覆盖=%lld",
                      (long long)total, (long long)seen.load(),
                      (long long)calls.load(), (long long)total);
        report(seen.load() == total, "parallel_for 覆盖每一行（== total）", buf);
    }

    // --- 判据 2（等式）：串行短路在"本应并行"的派发上必须一次都不命中 ---
    // 这是上一版失效的直接原因：只有把增量钉成 0，才能证明测的是并行。
    {
        const uint64_t before = pool.serial_hits();
        const int64_t total = 100000;      // 远大于 2*nt，必须走并行
        pool.parallel_for(total, [](int64_t, int64_t) {});
        const uint64_t delta = pool.serial_hits() - before;
        char buf[192];
        std::snprintf(buf, sizeof(buf), "total=%lld 时 serial_hits 增量 = %llu（期望 0）",
                      (long long)total, (unsigned long long)delta);
        report(delta == 0, "本应并行的派发没有走串行短路", buf);
        if (delta != 0) {
            std::printf("[BENCH] 走的是串行短路，测的不是并行 —— 拒绝计时\n");
            return finish();
        }
    }

    // --- 判据 3（正面事实）：确实有多个线程参与 ---
    {
        std::vector<std::atomic<int>> slot(64);
        for (auto& s : slot) s.store(0, std::memory_order_relaxed);
        std::atomic<int> distinct{0};
        pool.parallel_for(200000, [&](int64_t, int64_t) {
            const size_t h = std::hash<std::thread::id>{}(std::this_thread::get_id()) % 48;
            if (slot[h].fetch_add(1, std::memory_order_relaxed) == 0) {
                distinct.fetch_add(1, std::memory_order_relaxed);
            }
        });
        char buf[160];
        std::snprintf(buf, sizeof(buf), "不同参与线程数 = %d（期望 == 8）", distinct.load());
        report(distinct.load() == 8, "parallel_for 有 8 个线程参与", buf);
    }

    // --- 判据 4：**两个独立机制，必须分开断言** ---
    //
    // 本判据的历史（重要，别再犯）：上一版用「8 块 vs 128 块」的比值判"亚线性"，
    // 实测 15.45x，判为"串行指纹"并拒绝计时。**那个判断是错的。**
    // probe_dispatch 实测证明：total < 2*nt(=16) 走**串行直通**（0.1 us），
    // 一旦跨过 16 就是**真派发**，此后耗时与块数**完全无关**（16..1024 块恒定 23~37 us）。
    // 即 8->128 的 15x 是"跨过直通阈值"的**阶跃**，不是"耗时随块数线性增长"。
    // 把两个机制塞进一个比值里，就得到 15.45x 这种"看着像串行、其实不是"的数。
    auto measure_blocks = [&](int64_t blocks, int reps) {
        std::vector<double> t;
        for (int rep = 0; rep < reps; ++rep) {
            const double t0 = now_us();
            pool.parallel_for(blocks, [](int64_t b, int64_t e) {
                volatile double acc = 0.0;
                for (int64_t i = b; i < e; ++i)
                    for (int k = 0; k < 64; ++k) acc += static_cast<double>(k) * 1e-9;
                (void)acc;
            });
            t.push_back(now_us() - t0);
        }
        return summarize(t);
    };
    const Stat s4 = measure_blocks(nt / 2, 9);    // 4 块  < 2*nt -> 串行直通
    const Stat s16 = measure_blocks(nt * 2, 9);   // 16 块 = 2*nt -> 真派发边界
    const Stat s64 = measure_blocks(nt * 8, 9);   // 64 块 -> 真派发内部

    // 4a) 直通阈值：小块不派发，成本是大块的 1/100 量级
    {
        char buf[224];
        const double r = s16.med / (s4.med > 1e-9 ? s4.med : 1e-9);
        std::snprintf(buf, sizeof(buf),
                      "4 块 %.2f us / 16 块 %.2f us = %.1fx（直通阈值在 total=2*nt=16）",
                      s4.med, s16.med, r);
        report(r > 20.0, "小块（total < 2*nt）走串行直通，成本远低于真派发", buf);
    }

    // 4b) 真派发内部：耗时与块数**无关**（这是并行的指纹，不是"亚线性"）
    {
        char buf[224];
        const double r = s64.med / (s16.med > 1e-9 ? s16.med : 1e-9);
        std::snprintf(buf, sizeof(buf),
                      "16 块 %.2f us / 64 块 %.2f us = %.2fx（应约 1x：固定开销，与块数无关）",
                      s16.med, s64.med, r);
        report(r < 3.0, "真派发区间内耗时与块数无关（固定开销主导）", buf);
    }

    // =====================================================================
    // 阶段二：关闭串行短路后计时（诊断开关；生产路径不使用）
    // =====================================================================
    pool.set_serial_shortcut(true);   // true = 关掉短路（诊断用）
    report(pool.serial_shortcut_enabled(), "诊断开关已生效（串行短路关闭）");

    std::printf("[BENCH] P2 计时 rounds=%d warmup=%d threads=%lld serial_shortcut=%s\n",
                rounds, warmup, (long long)nt,
                pool.serial_shortcut_enabled() ? "OFF(诊断)" : "ON(生产默认)");

    // Q1：空派发的固定开销（total 必须 >= 2*nt，否则会命中第一处小派发直通）
    std::vector<double> t_empty;
    for (int rep = 0; rep < warmup + rounds; ++rep) {
        const double t0 = now_us();
        pool.parallel_for(nt * 4, [](int64_t, int64_t) {});
        const double dt = now_us() - t0;
        if (rep >= warmup) t_empty.push_back(dt);
    }
    const Stat se = summarize(t_empty);
    std::printf("{\"probe\": \"empty_dispatch_us\", \"min\": %.3f, \"p25\": %.3f, "
                "\"median\": %.3f, \"p75\": %.3f, \"max\": %.3f}\n",
                se.mn, se.p25, se.med, se.p75, se.mx);

    // Q2：粒度扫描
    std::printf("[BENCH] 粒度扫描（同样总工作量，切不同块数）\n");
    const int bpt[] = {1, 2, 4, 8, 16};
    for (int g : bpt) {
        const Stat s = measure_blocks(nt * g, rounds);
        std::printf("{\"probe\": \"granularity\", \"blocks\": %lld, \"min\": %.2f, "
                    "\"p25\": %.2f, \"median\": %.2f, \"p75\": %.2f, \"max\": %.2f}\n",
                    (long long)(nt * g), s.mn, s.p25, s.med, s.p75, s.mx);
    }

    std::printf("[BFORCE] rounds=%d warmup=%d min=%.4f median=%.4f\n",
                rounds, warmup, se.mn, se.med);
    std::printf("[BENCH] [BFORCE] 的 min/median = **关闭串行短路后**空派发的微秒数。\n");

    // 收尾：把开关还原，避免以后有人复制这段代码时忘记
    pool.set_serial_shortcut(false);
    return finish();
}

// -----------------------------------------------------------------------------
// INC-007 记录（本文件上一版为何作废）
//
// 现象：empty_dispatch_us median=0.100us / min=0.000us；
//       粒度扫描 8->2.10us、16->4.20、32->8.40、64->16.8、128->33.6，
//       倍率精确 2.0 —— 随块数**严格线性**。
// 根因：ThreadPool::parallel_for 的串行短路（serial_mode_ && total <= serial_rows_）
//       被前一轮大派发置位后没有复位，后续所有小派发都走主线程；
//       而校验里写的是 report(serial_hits() <= 1000000) —— 一个恒真条件
//       （串行全命中时 hits 才 15），所以整个测量失效却不报错。
// 定性：第三类假门 —— 有断言，但条件恒真。
// 通用规则：闸门里的断言优先写「== 期望值」，其次才是「< 上界」；
//           写成上界时必须能说出"超过多少就一定是 bug"，否则这个上界没有信息量。
// 机械判据：耗时随块数严格线性 = 串行指纹；并行时必然是亚线性。
// 另一条：数字小到物理上不可能（100ns 唤醒 8 线程）时，那不是精度问题，是测错了对象。
// -----------------------------------------------------------------------------