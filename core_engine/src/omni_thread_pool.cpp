// core_engine/src/omni_thread_pool.cpp
#include "omni/omni_thread_pool.h"

#include <algorithm>
#include <cstdio>

#include "omni/omni_proc.h"

// 用 -DOMNI_TP_DEBUG 编译可看到每次派发/唤醒的时序（排查死锁用，默认不输出）
#ifdef OMNI_TP_DEBUG
#define TP_LOG(...) do { std::fprintf(stderr, "[tp] " __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#else
#define TP_LOG(...) do { } while (0)
#endif

namespace omni {

ThreadPool::ThreadPool(int n_threads, bool pin_big_cores) {
    topo_ = detect_topology();
    if (n_threads <= 0) n_threads = recommend_threads(topo_);
    n_threads_ = std::max(1, n_threads);
    sampled_cpus_.assign(static_cast<size_t>(n_threads_), -1);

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
    uint32_t seen = 0;                 // per-worker：这一代是不是已经跑过
    while (true) {
        // 必须按引用捕获 seen：按值捕获会在 lambda 构造时就定格，谓词永远看旧值（那就退化成永远唤醒/永不唤醒）
        cv_start_.wait(lk, [this, &seen]() { return stop_ || generation_ != seen; });
        if (stop_) return;
        const uint32_t my_gen = generation_;
        seen = my_gen;
        TP_LOG("worker %d woke for gen %u", index, my_gen);
        lk.unlock();
        run_segment(index);
        lk.lock();
        // 只有"当前代"的完成才计数。
        // 反例（曾经把测试挂死的 bug）：worker 算完第 g 代时，主线程已经派发了第 g+1 代。
        // 如果这时仍无条件 --pending_，一次计算会被记两次完成，主线程提前返回，
        // 下一次 parallel_for 就会和还在跑的 segment 撞上，最终死等。
        TP_LOG("worker %d finished gen %u (current %u, pending before dec %d)",
               index, my_gen, generation_, pending_);
        if (my_gen == generation_) {
            if (--pending_ <= 0) cv_done_.notify_one();
        }
    }
}

void ThreadPool::parallel_for(int64_t total,
                             const std::function<void(int64_t, int64_t)>& fn) {
    if (total <= 0) return;
    // 工作量太小时并行只会更慢（唤醒 + 屏障 ≈ 5~20us，单行点积才几 us）
    if (n_threads_ == 1 || total < static_cast<int64_t>(n_threads_) * 4) {
        fn(0, total);
        return;
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        job_ = fn;
        job_total_ = total;
        pending_ = static_cast<int>(workers_.size());
        ++generation_;
    }
    dispatch_.fetch_add(1, std::memory_order_relaxed);
    cv_start_.notify_all();
    TP_LOG("dispatch total=%lld pending=%d gen=%u workers=%zu", (long long)total, pending_,
           generation_, workers_.size());

    run_segment(0);                       // 调用线程处理第 0 段
    TP_LOG("caller segment done, waiting pending=%d", pending_);

    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [this]() { return pending_ <= 0; });
    TP_LOG("job %u complete", generation_);
}

}  // namespace omni
