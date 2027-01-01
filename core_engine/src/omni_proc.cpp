// core_engine/src/omni_proc.cpp
#include "omni/omni_proc.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#endif

namespace omni {

uint64_t proc_rss_kb() {
#if defined(__linux__) || defined(__ANDROID__)
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "VmRSS:", 6) == 0) {
            unsigned long long v = 0;
            if (std::sscanf(line + 6, "%llu", &v) == 1) kb = v;
            break;
        }
    }
    std::fclose(f);
    return kb;
#else
    return 0;                       // Windows / macOS：不假装有数据
#endif
}

uint64_t proc_minflt() {
#if defined(__linux__) || defined(__ANDROID__)
    FILE* f = std::fopen("/proc/self/stat", "r");
    if (!f) return 0;
    // 第 2 个字段是 comm，可能含空格和括号，所以从最后一个 ')' 之后开始数
    char buf[1024];
    size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    if (n == 0) return 0;
    buf[n] = 0;
    char* p = std::strrchr(buf, ')');
    if (!p) return 0;
    p += 2;                                   // 跳过 ") "
    // 之后依次是 state(3) ppid(4) ... minflt 是第 10 个字段 → 从 state 起数第 8 个
    int field = 3;
    char* save=nullptr; char* tok = strtok_r(p, " ", &save);
    while (tok) {
        if (field == 10) return std::strtoull(tok, nullptr, 10);
        ++field;
        tok = strtok_r(nullptr, " ", &save);
    }
    return 0;
#else
    return 0;
#endif
}

int current_cpu() {
#if defined(__linux__) || defined(__ANDROID__)
    const int c = sched_getcpu();
    return c < 0 ? -1 : c;
#else
    return -1;
#endif
}

}  // namespace omni
