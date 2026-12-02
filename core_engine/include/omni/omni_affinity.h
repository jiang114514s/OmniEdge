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
// 读不到频率时依次退化：① /proc/cpuinfo 的 "CPU part" 兜底 → ② 全部核参与。
CoreTopology detect_topology();

// 兜底：按 /proc/cpuinfo 的 "CPU part" 号（Cortex-A7xx / X 系列 / Neoverse）挑大核。
// 返回空表示这项不可用（非 ARM、或 cpuinfo 格式不认识）。
std::vector<int> select_big_by_cpu_part();

// 纯函数：给每个 CPU 的 max_freq(kHz)（0 表示未知），返回"性能核"下标（按频率降序）。
// 单独拎出来是为了能在没有真机的情况下单测 —— 真机上踩过的坑（3.187 vs 2.803 GHz
// 被固定 90% 阈值切开，big_cores 只剩 1 个）就是靠这个函数复现并锁住的。
std::vector<int> select_performance_cores(const std::vector<int>& freqs_khz);

// 把当前线程绑到指定核心；失败返回 false（不抛异常，调用方打印日志即可）。
bool bind_current_thread(int core_id);

// 计算建议线程数：min(big_cores, 4)，至少 1。
int recommend_threads(const CoreTopology& topo);

}  // namespace omni
