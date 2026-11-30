// tools/hostcheck/android/log.h —— 主机端日志桩（只用于语法检查）
#pragma once

#include <cstdio>

typedef enum android_LogPriority {
    ANDROID_LOG_UNKNOWN = 0,
    ANDROID_LOG_DEFAULT,
    ANDROID_LOG_VERBOSE,
    ANDROID_LOG_DEBUG,
    ANDROID_LOG_INFO,
    ANDROID_LOG_WARN,
    ANDROID_LOG_ERROR,
} android_LogPriority;

inline int __android_log_print(int, const char* tag, const char* fmt, ...) {
    std::printf("[%s] ", tag);
    std::printf("%s", fmt);
    std::printf("\n");
    return 0;
}
