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

// 说明：这里原来有一份 is_big_arm_part()，但**从没被调用过**（死代码），
// 而文档却写着"按 CPU part 兜底已实现"。现在兜底逻辑落到真正做决策的地方
// （core_engine/src/omni_affinity.cpp: select_big_by_cpu_part），
// JNI 只负责把拓扑展示给 UI，不再重复一份实现。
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
    // 频率读不到时，展示真正生效的 cpuinfo 兜底结果（空 = 兜底也不可用）
    if (topo.max_freq_khz == 0) {
        const std::vector<int> by_part = omni::select_big_by_cpu_part();
        os << " max_freq=unknown fallback_part=[";
        for (size_t i = 0; i < by_part.size(); ++i) os << (i ? "," : "") << by_part[i];
        os << "]";
    }
    return env->NewStringUTF(os.str().c_str());
}
