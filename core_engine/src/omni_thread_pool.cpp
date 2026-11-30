// core_engine/src/omni_thread_pool.cpp
#include "omni/omni_thread_pool.h"

#include <algorithm>

namespace omni {

ThreadPool::ThreadPool(int n_threads, bool pin_big_cores) {
    topo_ = detect_topology();
    if (n_threads <= 0) n_threads = recommend_threads(topo_);
    n_threads_ = std::max(1, n_threads);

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
    const int64_t per = (job_total_ + n_threads_ - 1) / n_threads_;
    const int64_t begin = std::min(job_total_, per * index);
    const int64_t end = std::min(job_total_, begin + per);
    if (begin < end) job_(begin, end);
}

void ThreadPool::worker_loop(int index) {
    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
        cv_start_.wait(lk, [this]() { return stop_ || generation_ != seen_generation_; });
        if (stop_) return;
        seen_generation_ = generation_;
        lk.unlock();
        run_segment(index);
        lk.lock();
        if (--pending_ <= 0) cv_done_.notify_one();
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

    run_segment(0);                       // 调用线程处理第 0 段

    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [this]() { return pending_ <= 0; });
}

}  // namespace omni
