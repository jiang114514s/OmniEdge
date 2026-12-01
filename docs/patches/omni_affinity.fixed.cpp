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

// 修复版 detect_topology v3：
//   1) 按频档聚类（解决 3.19G/2.80G 差 13.7% 被固定 90% 阈值切开、big_cores 只剩 [7] 的问题）
//   2) 按 (physical_package_id, core_id) 复合键去重
//      —— 真机上实测：SM8550 的 cpu3 是 pkg=1/core_id=0，cpu7 是 pkg=2/core_id=0。
//         只比较 core_id 会把两个不同簇里的独立物理核误判成同一颗，从而错误丢弃 cpu3。
//         复合键才是跨簇安全的去重依据。
//   3) 兜底：去重后不足 2 个核则放弃去重，保证并行度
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
        for (int i = 0; i < topo.n_cores; ++i) topo.big_cores.push_back(i);
        return topo;
    }

    std::sort(freq_core.begin(), freq_core.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    topo.max_freq_khz = freq_core.front().first;

    // (1) 频档聚类：与"已纳入的最低频"落差 <=15% 就并入同一性能档
    std::vector<std::pair<int, int>> tier;
    int prev = freq_core.front().first;
    for (const auto& fc : freq_core) {
        if (static_cast<long long>(fc.first) * 100 >= static_cast<long long>(prev) * 85) {
            tier.push_back(fc);
            prev = fc.first;
        } else {
            break;
        }
    }
    if (tier.size() == 1 && freq_core.size() > 1) {
        const int lowest = freq_core.back().first;
        for (const auto& fc : freq_core)
            if (fc.first > lowest) tier.push_back(fc);
        if (tier.empty()) tier.push_back(freq_core.front());
    }

    // (2) 复合键去重：(physical_package_id, core_id)。
    //     读不到任何一个字段时退化为"不做去重，保守保留"。
    auto read_int = [](const std::string& p, int* out) -> bool {
        std::ifstream f(p);
        return static_cast<bool>(f >> *out);
    };
    auto key_of = [&](int cpu, std::pair<int, int>* key) -> bool {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
        int pkg = 0, cid = 0;
        if (!read_int(base + "physical_package_id", &pkg)) return false;
        if (!read_int(base + "core_id", &cid)) return false;
        *key = {pkg, cid};
        return true;
    };
    std::vector<std::pair<int, int>> seen;
    std::vector<int> dedup;
    for (const auto& fc : tier) {
        std::pair<int, int> key{};
        if (!key_of(fc.second, &key)) {
            dedup.push_back(fc.second);     // 内核不暴露拓扑，保守保留
            continue;
        }
        bool dup = false;
        for (const auto& s : seen)
            if (s == key) { dup = true; break; }
        if (!dup) {
            seen.push_back(key);
            dedup.push_back(fc.second);
        }
    }
    // (3) 去重后不足 2 个核就放弃去重
    topo.big_cores = (dedup.size() >= 2) ? dedup : std::vector<int>();
    if (topo.big_cores.empty())
        for (const auto& fc : tier) topo.big_cores.push_back(fc.second);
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
