// core_engine/include/omni/omni_proc.h
// -----------------------------------------------------------------------------
// 进程级测量工具：RSS、缺页、当前 CPU。
//
// 为什么单独一个文件：docs/benchmark.md §1 把这三项列为"量什么"的必测项
// （验证 mmap 零拷贝 / 验证 madvise 预取 / 验证大核绑定没被调度器改回去），
// 但这三项以前**没有实现**，只是文档里的名词。这里补上实现，测不到的平台返回 0，
// 调用方据此打印 "n/a" 而不是假装有数字。
//
// 平台支持：Linux / Android（读 /proc）；其它平台全部返回 0。
// -----------------------------------------------------------------------------
#pragma once

#include <cstdint>

namespace omni {

// 当前进程的 VmRSS（KB）。读不到返回 0。
uint64_t proc_rss_kb();

// 当前进程累计次缺页（minflt，来自 /proc/self/stat 第 10 个字段）。读不到返回 0。
uint64_t proc_minflt();

// 当前线程正在跑的 CPU 号（sched_getcpu）。取不到返回 -1。
int current_cpu();

}  // namespace omni
