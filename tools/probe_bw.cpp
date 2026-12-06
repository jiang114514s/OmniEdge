// 纯流式带宽对照：这个负载是典型的 memory-bandwidth bound，
// 用它来判断"这台机器上多线程读内存到底能不能加速"。
// 如果连这个都扩不动，说明 OmniEdge 的 decode 扩不动不是代码问题。
#include <cstdio>
#include <chrono>
#include <vector>
#include <thread>
#include <algorithm>

static double now_ms() {
    using namespace std::chrono;
    return duration_cast<duration<double, std::milli>>(
               steady_clock::now().time_since_epoch()).count();
}

int main() {
    const size_t N = 64u * 1024u * 1024u;  // 64M floats = 256 MB per array
    std::vector<float> a(N, 1.0f), b(N, 2.0f);

    std::printf("# pure streaming (2 x 256MB), memory-bandwidth bound\n");
    std::printf("%-8s %12s %12s %10s\n", "threads", "min(ms)", "GB/s", "speedup");
    double base = 0.0;

    for (int nt : {1, 2, 4, 8}) {
        double best = 1e18;
        for (int rep = 0; rep < 3; ++rep) {
            std::vector<std::thread> th;
            auto work = [&](int idx) {
                const size_t per = (N + static_cast<size_t>(nt) - 1) / static_cast<size_t>(nt);
                const size_t b0 = per * static_cast<size_t>(idx);
                const size_t b1 = std::min(N, b0 + per);
                float s = 0.0f;
                for (size_t i = b0; i < b1; ++i) s += a[i] * b[i];
                if (s == -1.0f) std::printf("never\n");
            };
            const double t0 = now_ms();
            for (int i = 1; i < nt; ++i) th.emplace_back(work, i);
            work(0);
            for (auto& t : th) t.join();
            const double dt = now_ms() - t0;
            if (dt < best) best = dt;
        }
        const double bytes = static_cast<double>(N) * 4.0 * 2.0;
        if (nt == 1) base = best;
        std::printf("%-8d %12.2f %12.2f %9.2fx\n",
                    nt, best, bytes / (best * 1e6), base / best);
    }
    return 0;
}
