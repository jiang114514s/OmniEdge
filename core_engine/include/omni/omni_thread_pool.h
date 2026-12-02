// core_engine/include/omni/omni_thread_pool.h
// -----------------------------------------------------------------------------
// 固定大小线程池 + 大核绑定 + 分块并行 for。
//
// 设计取舍：
//   * 不用 std::async（每次创建线程 ≈ 50us，decode 一步要几百次并行调用）。
//   * 任务按"行"切分：Q4_0 matmul 的行之间无依赖，天然并行。
//   * 屏障用 generation 计数 + condition_variable，不 busy-wait（省电，手机重要）。
//   * 调用线程本身也干活（少一次唤醒延迟，且总比等工人快）。
// -----------------------------------------------------------------------------
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "omni/omni_affinity.h"

namespace omni {

class ThreadPool {
public:
    // n_threads <= 0 时按拓扑自动推荐；pin_big_cores 控制是否绑定大核。
    explicit ThreadPool(int n_threads = 0, bool pin_big_cores = true);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // 把 [0, total) 切成 n 段，每段调用 fn(begin, end)。
    void parallel_for(int64_t total, const std::function<void(int64_t, int64_t)>& fn);

    int size() const { return n_threads_; }
    const CoreTopology& topology() const { return topo_; }
    const std::vector<int>& affinities() const { return affinities_; }

    // 每个 worker **实际**跑在哪个 CPU 上，由 `current_cpu()`（sched_getcpu）在干活时采样。
    // 与 affinities() 的区别很关键：affinities 是"我们想绑到哪"，这个是"内核真的把我们放哪"，
    // docs/benchmark.md §1 的"线程落核"验的就是后者（绑定被调度器改回去时只有它能看出来）。
    // 取不到 CPU 号的平台（Windows）里全是 -1。
    const std::vector<int>& sampled_cpus() const { return sampled_cpus_; }
    uint64_t dispatch_count() const { return dispatch_.load(std::memory_order_relaxed); }

private:
    void worker_loop(int index);
    void run_segment(int index);

    std::vector<std::thread> workers_;
    std::vector<int> affinities_;          // 每个 worker 绑定的核心（-1 = 不绑）
    std::vector<int> sampled_cpus_;        // 实际采样到的 CPU（-1 = 还没采到）
    CoreTopology topo_;
    int n_threads_ = 1;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::function<void(int64_t, int64_t)> job_;
    int64_t job_total_ = 0;
    int pending_ = 0;
    uint32_t generation_ = 0;
    // 注意：不要把"已看到的代号"做成共享成员 —— 每个 worker 必须各自记住自己处理到哪一代，
    // 否则第二个 worker 醒来时看到"别人已经更新过 seen"，就会误判无事可做而回去睡觉，
    // 导致 pending_ 永远减不到 0（第一次交叉编译后就是被这个 bug 挂死的）。
    bool stop_ = false;
    std::atomic<uint64_t> dispatch_{0};
};

}  // namespace omni
