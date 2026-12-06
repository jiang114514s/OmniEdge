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

    // ---- 自旋窗口（v0.11.2）----
    //
    // **默认 0 = 关闭**（纯 condvar，即原有行为）。
    //
    // 实现：worker 等新任务时先在这段时间里自旋（原子读 + pause），超过才睡到 condvar。
    // 直觉上这能省掉每次派发 20~88us 的唤醒往返，decode 每 token 上百次派发似乎稳赚。
    //
    // **但本机实测是亏的**，而且是大幅亏：
    //
    //   spin=0（默认）   decode 3.38 / 3.71 tok/s
    //   spin=50          decode 2.07 / 2.27 tok/s   (-39%)
    //   spin=200         decode 1.67 / 1.66 tok/s   (-55%)
    //
    // 原因：这台机器是 8 vCPU 的虚拟机（`Win32_Processor` 报 8 核 8 逻辑处理器，
    // 没有超线程兄弟）。8 个 worker 全部自旋时，每个 vCPU 都在烧 pause 循环，
    // 真正该干活的核拿不到发射槽 —— 自旋在这里不是"省唤醒"，是"抢算力"。
    //
    // 在"核数明显多于线程数"的真机上（例如 8 核跑 4 线程、或大小核调度器会把自旋
    // 线程降频/挪到小核），结论可能相反。所以保留这个开关和 OMNI_SPIN_US 环境变量，
    // **但默认必须关** —— 不能用一个在目标平台上没测过的假设当默认值。
    //
    // 要重新评估：换一台核数富裕的机器，跑
    //   OMNI_SPIN_US=0 / 50 / 200 各 3 轮取中位数，交错执行。
    // 只有当 50 稳定快于 0 时才改默认。
    void set_spin_us(int us) { spin_us_ = us < 0 ? 0 : us; }
    int spin_us() const { return spin_us_; }

    // ---- 诊断专用开关：关闭串行短路 ----
    //
    // **生产路径不得调用**。serial_mode_ 是 decode 上的真实优化（0.5B 的 qkv/attn_o
    // 那种几百 us 的小 GEMV 全靠它省掉屏障）；一旦在生产路径关掉，小 batch 会退化成
    // 并行派发，可能整步变慢。
    //
    // 它存在的唯一理由：bench 要测「一次真实并行派发的固定开销」时，必须先把短路关掉。
    // 否则 serial_mode_ 一旦被前一轮大派发置位，后面所有小派发都会走主线程 ——
    // 测出来的"派发开销"其实是几次函数调用（实测 0.1 us，物理上不可能），
    // 而整个测量已经失效却不会报错（INC-007）。
    //
    // 默认 false = 默认行为完全不变。
    void set_serial_shortcut(bool enabled) { serial_shortcut_enabled_ = enabled; }
    bool serial_shortcut_enabled() const { return serial_shortcut_enabled_; }

    // 记录型诊断：每次进入串行短路时把规模记下来，bench 用它判断"这次到底并行没并行"。
    int64_t serial_rows() const { return serial_rows_; }
    bool serial_mode() const { return serial_mode_; }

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
    // generation_ 必须是原子的：worker 自旋时要在**不持锁**的情况下反复读它。
    // 写端在持 mu_ 时 ++（release），读端用 acquire，保证读到新代号时也能看到
    // 同一次派发写入的 job_ / job_total_ / job_chunk_（它们在同一个临界区里）。
    std::atomic<uint32_t> generation_{0};
    // 自旋窗口（us）。**默认 0 = 关闭**，理由见 public 区 set_spin_us 的实测记录：
    // 在 8 vCPU 虚拟机上自旋会把 decode 拖慢 39%~55%，因为 8 个 worker 抢同一批 vCPU。
    // OMNI_SPIN_US 可覆盖（改了要重新测，别照抄别处的结论）。
    int spin_us_ = 0;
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

    // 一次 8 线程派发的**固定开销**（唤醒 + 屏障），单位 us。
    //
    // 实测（tools/probe_dispatch2.cpp，41 轮，8 线程）：
    //   连续派发不睡：      min 17.5  med 32.4  max 505.6
    //   每次之间睡 2ms：    min 49.5  med 78.7  max 310.9   <- worker 入睡后重唤醒更贵
    //   睡 50ms 后再测：    min 23.0  med 33.5  max 503.7
    //   median 被 Windows 调度抢占污染到 15 倍，**只有 min 是干净成本**。
    //
    // 原注释写的 60us 是旧机器/旧实现的量；这台机器实测 min 17.5~23us。
    // 取 20us 作为保守估计（偏高一点只会让短路更保守，不会误伤大任务）。
    static constexpr double kDispatchUs = 20.0;
    bool serial_mode_ = false;
    // 诊断开关：false = 默认（短路生效，生产行为）。只有 bench 会把它设为 true。
    // 见 public 区 set_serial_shortcut 的注释。
    bool serial_shortcut_enabled_ = false;
    int serial_rows_ = 0;
    std::atomic<uint64_t> serial_hits_{0};
};

}  // namespace omni