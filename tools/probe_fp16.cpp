// tools/probe_fp16.cpp —— 量 fp16_to_fp32 在 Q4_0 内核里到底占多少
//
// 背景（docs/benchmark.md §9.16）：4864x896 的 Q4_0 GEMV 只要 0.678 ms，
// 4 线程只有 1.16x —— 卡在指令发射上限。当前内核每个 block 调一次标量
// fp16_to_fp32(w[i].d)，而 4864x896 有 4864*28 = 136192 次调用。
//
// 本探针回答：把这 13.6 万次转换单独拿出来量，占 0.678 ms 的几成？
// 如果占比可观，就值得改成批量转换/查表；如果微不足道，就明确放弃这条路。
#include <cstdio>
#include <chrono>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cstdlib>

#include "omni/omni_types.h"

using namespace omni;

static double now_ms() {
    using namespace std::chrono;
    return duration_cast<duration<double, std::milli>>(
               steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    const int64_t rows = argc > 1 ? std::atoll(argv[1]) : 4864;
    const int64_t cols = argc > 2 ? std::atoll(argv[2]) : 896;
    const int reps     = argc > 3 ? std::atoi(argv[3]) : 200;
    const int64_t nb = cols / kQK;
    const int64_t nd = rows * nb;          // 需要的 fp16 转换次数

    std::vector<uint16_t> d(static_cast<size_t>(nd));
    for (auto& v : d) v = static_cast<uint16_t>(0x3000 + ((&v - d.data()) & 0x7f));

    // (a) 逐次标量转换
    double best_scalar = 1e18;
    volatile float sink = 0.0f;
    for (int i = 0; i < reps; ++i) {
        const double t0 = now_ms();
        float acc = 0.0f;
        for (int64_t k = 0; k < nd; ++k) acc += fp16_to_fp32(d[static_cast<size_t>(k)]);
        const double dt = now_ms() - t0;
        if (dt < best_scalar) best_scalar = dt;
        sink = acc;
    }

    // (b) 查表：65536 项 float 表，一次建好
    static float tab[65536];
    for (int i = 0; i < 65536; ++i) tab[i] = fp16_to_fp32(static_cast<uint16_t>(i));
    double best_table = 1e18;
    for (int i = 0; i < reps; ++i) {
        const double t0 = now_ms();
        float acc = 0.0f;
        for (int64_t k = 0; k < nd; ++k) acc += tab[d[static_cast<size_t>(k)]];
        const double dt = now_ms() - t0;
        if (dt < best_table) best_table = dt;
        sink = acc;
    }

    std::printf("# conversions = %lld  (rows=%lld * nb=%lld), reps=%d\n",
                (long long)nd, (long long)rows, (long long)nb, reps);
    std::printf("  scalar fp16_to_fp32 : %8.3f ms   -> %6.1f ns/call\n",
                best_scalar, best_scalar * 1e6 / (double)nd);
    std::printf("  64K lookup table    : %8.3f ms   -> %6.1f ns/call\n",
                best_table, best_table * 1e6 / (double)nd);
    std::printf("  table speedup       : %.2fx\n",
                best_table > 0 ? best_scalar / best_table : 0.0);
    std::printf("\n  ffn_gate/up kernel total = 0.678 ms (measured, perf_probe)\n");
    std::printf("  -> scalar fp16 share = %.1f%% of the kernel\n",
                100.0 * best_scalar / 0.678);
    std::printf("  -> saving if table   = %.1f%% of the kernel\n",
                100.0 * (best_scalar - best_table) / 0.678);
    return 0;
}
