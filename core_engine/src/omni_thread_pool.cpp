// core_engine/src/omni_thread_pool.cpp
#include "omni/omni_thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "omni/omni_proc.h"

// 用 -DOMNI_TP_DEBUG 编译可看到每次派发/唤醒的时序（排查死锁用，默认不输出）
#ifdef OMNI_TP_DEBUG
#define TP_LOG(...) do { std::fprintf(stderr, "[tp] " __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#else
#define TP_LOG(...) do { } while (0)
#endif

namespace omni {

namespace {

inline uint64_t now_us() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

// 自旋占位：只是让出流水线，不改变内存序。
inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield");
#endif
}

}  // namespace

ThreadPool::ThreadPool(int n_threads, bool pin_big_cores) {
    topo_ = detect_topology();
    if (n_threads <= 0) n_threads = recommend_threads(topo_);
    n_threads_ = std::max(1, n_threads);
    sampled_cpus_.assign(static_cast<size_t>(n_threads_), -1);

    // OMNI_SPIN_US 覆盖自旋窗口（默认 0 = 关闭，即纯 condvar）。
    // 本机实测自旋是负收益（decode 慢 39%~55%），原因见头文件 set_spin_us 的注释。
    // 放在起线程之前：worker 一启动就会读 spin_us_，之后再改就是数据竞争。
    if (const char* e = std::getenv("OMNI_SPIN_US")) {
        const int v = std::atoi(e);
        spin_us_ = v < 0 ? 0 : v;
    }

    // worker 0 = 调用线程；这里只创建 n_threads_ - 1 个后台线程。
    // 注意：先把 affinity 算好再起线程，避免线程读到尚未写入的 vector（数据竞争）。
    for (int i = 1; i < n_threads_; ++i) {
        int core = -1;
        if (pin_big_cores && !topo_.big_cores.empty()) {
            core = topo_.big_cores[static_cast<size_t>(i) % topo_.big_cores.size()];
        }
        affinities_.push_back(core);
        workers_.emplace_back([this, i, core]() {
            if (core >= 0) bind_current_thread(core);
            worker_loop(i);
        });
    }
    if (pin_big_cores && !topo_.big_cores.empty()) {
        bind_current_thread(topo_.big_cores[0]);
        affinities_.insert(affinities_.begin(), topo_.big_cores[0]);
    } else {
        affinities_.insert(affinities_.begin(), -1);
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_start_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
}

void ThreadPool::run_segment(int index) {
    // 采样"我这一趟实际在哪个核上跑"。只由 index 号对应的线程写自己那一格，
    // 所以不需要锁；读端在 parallel_for 返回之后（有 mutex 的 happens-before）。
    if (index >= 0 && index < static_cast<int>(sampled_cpus_.size())) {
        sampled_cpus_[static_cast<size_t>(index)] = current_cpu();
    }
    const int64_t per = (job_total_ + n_threads_ - 1) / n_threads_;
    const int64_t begin = std::min(job_total_, per * index);
    const int64_t end = std::min(job_total_, begin + per);
    if (begin < end) job_(begin, end);
}

void ThreadPool::worker_loop(int index) {
    std::unique_lock<std::mutex> lk(mu_);
    // 兜底 catch：worker 里抛异常会 std::terminate 整个进程（一次 OOM 就是这样把 CLI
    // 直接打死的）。这里至少让 pending_ 归零，别把调用方一起挂死。
    try {
        worker_loop_impl(index, lk);
    } catch (...) {
        if (busy_mask_.load(std::memory_order_relaxed) & (1u << index)) {
            busy_mask_.fetch_and(~(1u << index), std::memory_order_relaxed);
        }
        if (--pending_ <= 0) cv_done_.notify_one();
    }
}

void ThreadPool::worker_loop_impl(int index, std::unique_lock<std::mutex>& lk) {
    uint32_t seen = 0;                 // per-worker：这一代是不是已经跑过
    while (true) {
        // ---- v0.11.2 自旋窗口 ----
        //
        // 先在不持锁的情况下自旋等新代号，超过 spin_us_ 才真正睡到 condvar 上。
        //
        // 为什么这样安全：generation_ 是 atomic，写端（parallel_for）在持 mu_ 时
        // 先准备好 job_/job_total_/job_chunk_/pending_，再 ++generation_（release）。
        // 这边用 acquire 读到新代号，就**一定**能看到那次派发写入的全部字段。
        //
        // 为什么需要它：decode 每个 token 要派发上百次，一次 condvar 唤醒往返
        // 20~88us，累计就是主要开销。自旋命中时只剩几 us。
        //
        // 注意 seen 仍然是 per-worker 的局部变量（不能共享，见头文件的警告）。
        bool spun = false;
        if (spin_us_ > 0) {
            const uint64_t deadline = now_us() + static_cast<uint64_t>(spin_us_);
            while (!stop_ && generation_.load(std::memory_order_acquire) == seen) {
                if (now_us() >= deadline) break;
                cpu_relax();
                spun = true;
            }
        }
        (void)spun;
        if (stop_) return;
        if (generation_.load(std::memory_order_acquire) == seen) {
            // 自旋没等到：这才睡。谓词里必须重新检查一次，避免 notify 落在
            // "自旋超时" 与 "进入 wait" 之间而丢唤醒。
            cv_start_.wait(lk, [this, &seen]() {
                return stop_ || generation_.load(std::memory_order_acquire) != seen;
            });
            if (stop_) return;
        }
        const uint32_t my_gen = generation_.load(std::memory_order_acquire);
        seen = my_gen;
        TP_LOG("worker %d woke for gen %u", index, my_gen);
        lk.unlock();

        // 先把"我在忙"标上再领活：调用线程帮忙时靠这个位判断谁可能还占着块。
        busy_mask_.fetch_or(1u << index, std::memory_order_relaxed);
        claim_work(job_chunk_, job_total_, job_);
        busy_mask_.fetch_and(~(1u << index), std::memory_order_relaxed);

        lk.lock();
        // 只有"当前代"的完成才计数。
        // 反例（曾经把测试挂死的 bug）：worker 算完第 g 代时，主线程已经派发了第 g+1 代。
        // 如果这时仍无条件 --pending_，一次计算会被记两次完成，主线程提前返回，
        // 下一次 parallel_for 就会和还在跑的 segment 撞上，最终死等。
        TP_LOG("worker %d finished gen %u (current %u, pending before dec %d)",
               index, my_gen, generation_.load(std::memory_order_relaxed), pending_);
        if (my_gen == generation_.load(std::memory_order_relaxed)) {
            if (--pending_ <= 0) cv_done_.notify_one();
        }
    }
}

bool ThreadPool::claim_work(int64_t chunk, int64_t total,
                            const std::function<void(int64_t, int64_t)>& fn) {
    if (chunk <= 0) return false;
    // 原子领号：谁先拿到谁干。这就是"块级认领"，也是让被抢占的 worker
    // 不再拖累全队的关键。
    //
    // **领号失败时必须把号"还回去"**：fetch_add 已经推进了 claim_next_，
    // 越界的线程直接返回会让计数一路涨到 total+chunk*N。而"还有没有活"的判定
    // 写的是 claim_next_ >= total，于是排队的线程误以为活干完了，提前把 pending_
    // 减掉 —— 结果 [某一段, total) 从没被任何人算过。
    // 真实症状：test_hybrid 里 4096 行有 1931 行是 0.0，且第一个错行的位置
    // 随机器负载漂移（2165 / 1798 / 1468 都见过）。
    const int64_t b = claim_next_.fetch_add(chunk, std::memory_order_relaxed);
    if (b >= total) {
        claim_next_.fetch_sub(chunk, std::memory_order_relaxed);
        return false;
    }
    const int64_t e = std::min(total, b + chunk);
    fn(b, e);
    // 只有"真的算完了"才累计 —— 这个计数是调用方判断"还有没有活"的唯一依据。
    blocks_done_.fetch_add(e - b, std::memory_order_relaxed);
    return true;
}

void ThreadPool::parallel_for(int64_t total,
                             const std::function<void(int64_t, int64_t)>& fn) {
    if (total <= 0) return;
    // 工作量太小时并行只会更慢（唤醒 + 屏障 ≈ 50~90us，单行点积才几 us）
    if (n_threads_ == 1 || total < static_cast<int64_t>(n_threads_) * 2) {
        serial_hits_.fetch_add(1, std::memory_order_relaxed);
        fn(0, total);
        return;
    }

    // ---- 串行短路：上一次同类派发整体耗时低于 kSerialMs，就在主线程做完 ----
    // serial_shortcut_enabled_ 是诊断开关（默认 false = 短路生效）。
    if (!serial_shortcut_enabled_ && serial_mode_ && total <= serial_rows_) {
        serial_hits_.fetch_add(1, std::memory_order_relaxed);
        fn(0, total);
        return;
    }

    // 块大小自适应：目标 ~4 块/线程（太少木桶效应明显，太多领号开销占比上升）。
    int64_t chunk = (total + static_cast<int64_t>(n_threads_) * 4 - 1) /
                    (static_cast<int64_t>(n_threads_) * 4);
    if (chunk < 1) chunk = 1;

    const uint64_t t0 = now_us();
    {
        std::lock_guard<std::mutex> lk(mu_);
        job_ = fn;
        job_total_ = total;
        job_chunk_ = chunk;
        claim_next_.store(0, std::memory_order_relaxed);
        blocks_done_.store(0, std::memory_order_relaxed);
        pending_ = static_cast<int>(workers_.size());
        // release：与 worker 侧的 acquire 配对。保证自旋的 worker 看到新代号时，
        // 上面这几个字段的写入一定已经可见。
        generation_.fetch_add(1, std::memory_order_release);
    }
    dispatch_.fetch_add(1, std::memory_order_relaxed);
    help_allowed_ = true;
    cv_start_.notify_all();
    TP_LOG("dispatch total=%lld chunk=%lld pending=%d gen=%u workers=%zu", (long long)total,
           (long long)chunk, pending_, generation_.load(std::memory_order_relaxed), workers_.size());

    // 调用线程也领活（从第 0 块起）
    claim_work(chunk, total, fn);

    // 等剩余 worker：等待期间继续领块，而不是干睡。
    // 只用 try_lock 抢 help_mu_ —— 抢不到说明别的线程正在帮忙，直接去 cv 等更省 CPU。
    //
    // **最后一道保险**：退出等待的唯一判据是"全部行都算完了"，而不是"没有 worker 了"。
    // pending_ 归零只说明每个 worker 都跑完过自己那一趟，与"每一行都被算过"不是一回事
    // （某个 worker 被 long-sleep 错过这一次派发时，pending_ 照样会归零）。
    // 所以这里在 pending_ 归零之后，把剩下的行**由调用线程串行算完**。
    // 这是唯一可靠的收口：走完这一步 y 一定完整，不会出现"某段恒为 0"。
    {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            // 1) 先把能领的活领完（不持锁）
            lk.unlock();
            std::unique_lock<std::mutex> hlk(help_mu_, std::try_to_lock);
            if (hlk.owns_lock()) {
                claim_work(chunk, total, fn);
            } else {
                cpu_relax();
            }
            hlk.unlock();
            lk.lock();

            // 2) 已全部完成 -> 走人
            if (blocks_done_.load(std::memory_order_relaxed) >= total) break;

            // 3) worker 都收工了但还差行 -> 兜底把剩余的算完
            if (pending_ <= 0) break;

            // 4) 还有 worker 在跑：短暂让出，等 cv_done_ 或下一轮再领
            cv_done_.wait_for(lk, std::chrono::microseconds(50));
        }
        // pending_ 可能仍 > 0（提前 break 的情形）：等它们真正退出这一代，
        // 否则下一次派发会和还在跑的 worker 撞上。
        cv_done_.wait(lk, [this]() { return pending_ <= 0; });
    }
    // 逐块补齐（串行、在锁外）：不漏行是硬要求，慢一点可以接受。
    for (;;) {
        const int64_t b = claim_next_.fetch_add(chunk, std::memory_order_relaxed);
        if (b >= total) {
            claim_next_.fetch_sub(chunk, std::memory_order_relaxed);
            break;
        }
        const int64_t e = std::min(total, b + chunk);
        job_(b, e);
        blocks_done_.fetch_add(e - b, std::memory_order_relaxed);
    }
    // 断言式收口：blocks_done_ 必须正好等于 total。
    // 不等就是有行被算了两遍（那会破坏"每行写一次"的语义），直接打印出来。
    {
        const int64_t done = blocks_done_.load(std::memory_order_relaxed);
        if (done != total) {
            std::fprintf(stderr, "[tp] 内部错误：派发 %lld 行只完成 %lld 行\n",
                         (long long)total, (long long)done);
        }
    }

    // ---- 串行短路的判定 ----
    //
    // v0.11.1 修正：原判据是「本次派发**总耗时** < kSerialMs 就把这个规模记为串行」。
    // 这有两个错：
    //   1) 总耗时 = 派发固定开销 + 真实工作。拿总耗时当门限，会把
    //      「工作几乎为 0、时间全花在派发上」和「工作很大、派发占比很小」
    //      这两类完全不同的派发混在一个阈值里。
    //   2) 它用**这次**的耗时去判**下次**要不要并行。一次被抢占的慢测量
    //      会把 serial_mode_ 打成 false，下次一个 30us 的活也会走并行 —— 纯亏。
    //
    // 现在的判据：只有「**净工作耗时** < 派发开销」才值得串行。
    // 净工作耗时 = 总耗时 - kDispatchUs（实测一次 8 线程派发的固定成本）。
    // probe_dispatch2 实测：min 17.5~23us，median 32~34us（median 被调度噪声污染，
    // 所以门槛用 min 那一端，再留一点余量）。
    //
    // 判据写成「总耗时 < 派发开销 x 2」是等价的、更稳的形式：
    // 总耗时 - 派发开销 < 派发开销  <=>  总耗时 < 2 x 派发开销。
    // 含义：真实工作比派发成本还便宜时，并行没意义。
    const double us = static_cast<double>(now_us() - t0);
    const double net = us - kDispatchUs;
    if (net < kDispatchUs) {
        serial_rows_ = static_cast<int>(total);
        serial_mode_ = true;
    } else {
        serial_mode_ = false;
        serial_rows_ = 0;
    }
    TP_LOG("job %u complete in %.3f ms", generation_, ms);
}

}  // namespace omni