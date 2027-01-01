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
    worker_loop_impl(index, lk);
}
void ThreadPool::worker_loop_impl(int index, std::unique_lock<std::mutex>& lk) {
    uint32_t seen = 0;
    for (;;) {
        const int spin = spin_us_.load(std::memory_order_relaxed);
        if (spin > 0) {
            lk.unlock(); // Never block publication while waiting for it.
            const auto deadline = now_us() + spin;
            while (!stop_ && generation_.load(std::memory_order_acquire)==seen && now_us()<deadline) cpu_relax();
            lk.lock();
        }
        cv_start_.wait(lk,[&]{return stop_ || generation_.load()!=seen;});
        if (stop_) return;
        seen = generation_.load();
        lk.unlock();
        std::exception_ptr error;
        try {
            if (sampled_cpus_[index]<0) sampled_cpus_[index]=current_cpu();
            while (claim_work(job_chunk_,job_total_,job_)) {}
        } catch (...) { error=std::current_exception(); }
        lk.lock();
        if (error && !failure_) failure_=error;
        if (--pending_==0) cv_done_.notify_one();
    }
}
bool ThreadPool::claim_work(int64_t chunk,int64_t total,
                            const std::function<void(int64_t,int64_t)>& fn) {
    const auto b=claim_next_.fetch_add(chunk,std::memory_order_relaxed);
    if (b>=total) return false;
    fn(b,std::min(total,b+chunk));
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
        failure_=nullptr;
        pending_ = static_cast<int>(workers_.size());
        // release：与 worker 侧的 acquire 配对。保证自旋的 worker 看到新代号时，
        // 上面这几个字段的写入一定已经可见。
        generation_.fetch_add(1, std::memory_order_release);
    }
    dispatch_.fetch_add(1, std::memory_order_relaxed);
    cv_start_.notify_all();
    std::exception_ptr error;
    try {
        if (sampled_cpus_[0]<0) sampled_cpus_[0]=current_cpu();
        while (claim_work(chunk,total,fn)) {}
    } catch (...) { error=std::current_exception(); }
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk,[this]{return pending_==0;});
        job_={};
        if (!error) error=failure_;
    }
    if (error) std::rethrow_exception(error);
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

}

}  // namespace omni