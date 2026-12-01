// core_engine/src/omni_affinity.cpp
// -----------------------------------------------------------------------------
// 大核探测：把"哪些核该跑矩阵乘"这件事做对。
//
// 真机教训（OnePlus PKG110 / SM8550 / Android 15，见 docs/device-report/）：
//   1) 固定 90% 阈值会把 3.187 GHz 与 2.803 GHz（差 13.7%）切开，big_cores 只剩 [7]，
//      于是所有 worker 都被绑到同一颗核上 —— 多线程完全失效（1/2/4/6 线程都是 2.2 tok/s）。
//   2) 去重不能用单一 core_id：cpu3 是 pkg=1/core=0，cpu7 是 pkg=2/core=0，分属不同簇，
//      是两颗独立物理核。用 (physical_package_id, core_id) 复合键才对。
//
// 所以这里改成两级逻辑：
//   select_performance_cores()  —— 纯函数，按"与已纳入最低频落差 <=15%"做频档聚类（可单测）
//   detect_topology()           —— 读 sysfs，再用复合键去重
// -----------------------------------------------------------------------------
#include "omni/omni_affinity.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#include <unistd.h>
#endif

namespace omni {

std::vector<int> select_performance_cores(const std::vector<int>& freqs_khz) {
    std::vector<std::pair<int, int>> known;          // (freq, cpu)
    for (int cpu = 0; cpu < static_cast<int>(freqs_khz.size()); ++cpu) {
        if (freqs_khz[cpu] > 0) known.emplace_back(freqs_khz[cpu], cpu);
    }
    if (known.empty()) return {};

    std::sort(known.begin(), known.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;                  // 同频按 cpu 编号，保证结果可复现
    });

    // 频档聚类：只要与"当前档的最低频"相差 <=15% 就并入同一档。
    std::vector<std::pair<int, int>> tier;
    tier.push_back(known.front());
    int tier_min = known.front().first;
    for (size_t i = 1; i < known.size(); ++i) {
        if (static_cast<long long>(known[i].first) * 100 >= static_cast<long long>(tier_min) * 85) {
            tier.push_back(known[i]);
            tier_min = known[i].first;
        } else {
            break;
        }
    }
    // 兜底：如果聚类只留下 1 个核、而机器上还有别的核，则把所有"比最低频更高"的核都算进来，
    // 宁可多绑一个核，也不要退化成单线程。
    if (tier.size() == 1 && known.size() > 1) {
        const int lowest = known.back().first;
        for (const auto& fc : known) {
            if (fc.first > lowest) tier.push_back(fc);
        }
    }

    std::vector<int> out;
    out.reserve(tier.size());
    for (const auto& fc : tier) out.push_back(fc.second);
    return out;
}

CoreTopology detect_topology() {
    CoreTopology topo;
#if defined(__linux__) || defined(__ANDROID__)
    const long n = sysconf(_SC_NPROCESSORS_ONLN);
    topo.n_cores = static_cast<int>(n > 0 ? n : 1);

    std::vector<int> freqs(static_cast<size_t>(topo.n_cores), 0);
    for (int i = 0; i < topo.n_cores; ++i) {
        const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(i) +
                                 "/cpufreq/cpuinfo_max_freq";
        std::ifstream f(path);
        int khz = 0;
        if (f >> khz && khz > 0) freqs[static_cast<size_t>(i)] = khz;
    }
    const std::vector<int> tier = select_performance_cores(freqs);
    if (tier.empty()) {
        // 读不到频率（部分内核屏蔽 cpufreq）：退化为"全部核参与"，由线程池自己限流
        for (int i = 0; i < topo.n_cores; ++i) topo.big_cores.push_back(i);
        return topo;
    }
    for (int cpu : tier) topo.max_freq_khz = std::max(topo.max_freq_khz, freqs[static_cast<size_t>(cpu)]);

    // 复合键去重：(physical_package_id, core_id)。读不到任一项时保守保留该核。
    auto read_int = [](const std::string& p, int* out) -> bool {
        std::ifstream f(p);
        return static_cast<bool>(f >> *out);
    };
    std::vector<std::pair<int, int>> seen;
    std::vector<int> dedup;
    for (int cpu : tier) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
        int pkg = 0, cid = 0;
        if (!read_int(base + "physical_package_id", &pkg) ||
            !read_int(base + "core_id", &cid)) {
            dedup.push_back(cpu);
            continue;
        }
        const std::pair<int, int> key{pkg, cid};
        if (std::find(seen.begin(), seen.end(), key) == seen.end()) {
            seen.push_back(key);
            dedup.push_back(cpu);
        }
    }
    topo.big_cores = (dedup.size() >= 2) ? dedup : tier;
#else
    const unsigned n = 4;
    topo.n_cores = static_cast<int>(n);
    for (unsigned i = 0; i < n; ++i) topo.big_cores.push_back(static_cast<int>(i));
#endif
    return topo;
}

bool bind_current_thread(int core_id) {
#if defined(__linux__) || defined(__ANDROID__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_id, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0;
#else
    (void)core_id;
    return false;   // Windows/macOS 上不做绑定（API 不同、收益也小）
#endif
}

int recommend_threads(const CoreTopology& topo) {
    const int k = static_cast<int>(topo.big_cores.size());
    return std::max(1, std::min(k, 4));
}

}  // namespace omni
