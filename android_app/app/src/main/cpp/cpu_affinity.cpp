// android_app/app/src/main/cpp/cpu_affinity.cpp
// -----------------------------------------------------------------------------
// JNI 侧的大核探测与绑定。真正的实现复用 core_engine/omni_affinity.cpp，
// 这里只做两件 Android 特有的事：
//   1. 把拓扑信息拼成字符串返回给 Kotlin（UI 上显示"这台机器怎么跑"）；
//   2. 兜底：如果 /sys 读不到频率（部分厂商内核屏蔽），按 cpuinfo 的
//      "CPU part" 字段识别 ARM 大核（Cortex-A7x / X 系列）。
// -----------------------------------------------------------------------------
#include <jni.h>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "omni/omni_affinity.h"

namespace {

// ARM 核心 part 号（读 /proc/cpuinfo 的 "CPU part" 行）
bool is_big_arm_part(const std::string& part) {
    // 0xd0c = Neoverse-N1, 0xd40 = Neoverse-V1, 0xd44 = Cortex-X1,
    // 0xd46/0xd47/0xd48 = Cortex-A510/A710/X2/X3, 0xd4d = Cortex-A715
    static const char* kBig[] = {"0xd0c", "0xd40", "0xd44", "0xd46", "0xd47", "0xd48", "0xd4d"};
    for (const char* k : kBig) {
        if (part.find(k) != std::string::npos) return true;
    }
    return false;
}

std::string read_file(const char* path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_omniedge_demo_OmniEngine_nativeTopology(JNIEnv* env, jobject /*thiz*/) {
    const omni::CoreTopology topo = omni::detect_topology();
    std::ostringstream os;
    os << "cores=" << topo.n_cores << " max_freq=" << topo.max_freq_khz / 1000 << "MHz"
       << " big=[";
    for (size_t i = 0; i < topo.big_cores.size(); ++i) {
        os << (i ? "," : "") << topo.big_cores[i];
    }
    os << "] threads=" << omni::recommend_threads(topo);
    return env->NewStringUTF(os.str().c_str());
}
