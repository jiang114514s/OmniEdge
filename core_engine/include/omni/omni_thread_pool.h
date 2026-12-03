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

    // 把 [0, total) 交给线程池执行：fn(begin, end) 处理一个块。
    //
    // v0.11.1 的三处改动（都是为了 decode 这种"每步几十次小派发"的场景）：
    //   1. **块级认领**：块大小自适应（目标 ~4 块/线程），谁空谁用原子 fetch_add 领
    //      下一块 —— 某个 worker 被调度器拖慢时，其他 worker 会自己补上它的活，
    //      而不是全队等它那块（固定等分的"木桶效应"）。
    //   2. **调用线程帮忙**：调用线程等待 pending_ 归零期间不是干睡，而是继续领块。
    //      实测把"一个 worker 被抢占就拖慢整步"的断崖（26.8 → 14.7 tok/s）救回来了。
    //   3. **串行短路**：一次派发整体耗时低于 kSerialMs 时，记下这个规模，
    //      以后 <= 它的派发直接在主线程做完（不再唤醒工人）。0.5B 的 qkv/attn_o
    //      这种几百 us 的小 GEMV 全靠这条省掉屏障。
    void parallel_for(int64_t total, const std::function<void(int64_t, int64_t)>& fn);

    // 串行短路命中次数（诊断用：恒为 0 说明派发都够大，短路没生效）
    uint64_t serial_hits() const { return serial_hits_.load(std::memory_order_relaxed); }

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
    void worker_loop_impl(int index, std::unique_lock<std::mutex>& lk);
    void run_segment(int index);
    // 领一块活并执行；没有剩余块时返回 false。
    bool claim_work(int64_t chunk, int64_t total, const std::function<void(int64_t, int64_t)>& fn);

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

    // ---- v0.11.1：块级认领 + 调用线程帮忙 + 串行短路 ----
    int64_t job_chunk_ = 0;                 // 当前派发的块大小
    std::atomic<int64_t> claim_next_{0};    // 下一个待领的块号（原子领号）
    // 真正算完的行数。判断"还有没有活"必须用它，不能用 claim_next_：
    // 越界的 fetch_add 会把 claim_next_ 推过 total，用它判定会误以为活干完了
    // （那会让 [某一段, total) 永远没人算 —— test_hybrid 里 1931~2475 行恒为 0）。
    std::atomic<int64_t> blocks_done_{0};
    std::atomic<uint32_t> busy_mask_{0};    // 位图：哪些 worker 正在自己干活
    std::mutex help_mu_;                    // 保护"调用线程帮忙"（try_lock，抢不到就直接等）
    bool help_allowed_ = true;

    // 串行短路门限 60us 是量出来的：一次 8 线程派发的唤醒+屏障在这台机器上约 50~90us，
    // 派发本身比这还便宜时并行纯亏。
    static constexpr double kSerialMs = 0.06;
    bool serial_mode_ = false;
    int serial_rows_ = 0;
    std::atomic<uint64_t> serial_hits_{0};
};

}  // namespace omni
