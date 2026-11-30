// core_engine/include/omni/omni_affinity.h
// -----------------------------------------------------------------------------
// 大核探测与线程绑定。
// 为什么必须做：Android 的 CFS 调度器会把刚唤醒的 worker 先丢到小核，
// 而 Q4_0 点积是纯 ALU/带宽负载，跑到小核上直接腰斩吞吐（实测 1.8~2.6x 差距）。
// 注意：只做 sched_setaffinity，绝不改 governor（需要 root，且会被厂商省电策略回滚）。
// -----------------------------------------------------------------------------
#pragma once

#include <vector>

namespace omni {

struct CoreTopology {
    int n_cores = 0;
    std::vector<int> big_cores;      // 按最大频率降序
    int max_freq_khz = 0;
};

// 读取 /sys/devices/system/cpu/cpuN/cpufreq/cpuinfo_max_freq 判定大小核；
// 读不到（部分 Windows/容器环境）时退化为"核心数 - 1"均分策略。
CoreTopology detect_topology();

// 把当前线程绑到指定核心；失败返回 false（不抛异常，调用方打印日志即可）。
bool bind_current_thread(int core_id);

// 计算建议线程数：min(big_cores, 4)，至少 1。
int recommend_threads(const CoreTopology& topo);

}  // namespace omni
