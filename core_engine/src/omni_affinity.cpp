// core_engine/src/omni_affinity.cpp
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

CoreTopology detect_topology() {
    CoreTopology topo;
#if defined(__linux__) || defined(__ANDROID__)
    const long n = sysconf(_SC_NPROCESSORS_ONLN);
    topo.n_cores = static_cast<int>(n > 0 ? n : 1);
    std::vector<std::pair<int, int>> freq_core;         // (freq_khz, core)
    for (int i = 0; i < topo.n_cores; ++i) {
        const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(i) +
                                 "/cpufreq/cpuinfo_max_freq";
        std::ifstream f(path);
        int khz = 0;
        if (f >> khz && khz > 0) freq_core.emplace_back(khz, i);
    }
    if (freq_core.empty()) {
        // 读不到频率（部分内核限制）：退化为"除 0 号核外全部参与"
        for (int i = 0; i < topo.n_cores; ++i) topo.big_cores.push_back(i);
    } else {
        std::sort(freq_core.begin(), freq_core.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        topo.max_freq_khz = freq_core.front().first;
        for (const auto& fc : freq_core) {
            // 取最高频那一档（同档视为大核）
            if (fc.first * 10 >= topo.max_freq_khz * 9) topo.big_cores.push_back(fc.second);
        }
    }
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
    return false;   // Windows/macOS 上不做绑定（对应的 API 需要额外头文件，收益也小）
#endif
}

int recommend_threads(const CoreTopology& topo) {
    const int k = static_cast<int>(topo.big_cores.size());
    return std::max(1, std::min(k, 4));
}

}  // namespace omni
