# android_app — 纯 CPU 极速 Demo

## 这个模块在干什么

一个 Activity + 一个 JNI 库，做到：**加载 .omniex → 输入 prompt → 出 token**，并把三项性能优化写死在代码里。

| 优化 | 位置 | 说明 |
|---|---|---|
| 强制多线程 + 大核绑定 | `app/src/main/cpp/cpu_affinity.cpp` + `core_engine/src/omni_thread_pool.cpp` | 读 cpufreq 找大核，`sched_setaffinity` 钉住 worker |
| mmap 零拷贝 | `core_engine/src/omni_loader.cpp` | 整个 .omniex 映射成只读页，按层 `madvise(MADV_WILLNEED)` 预取 |
| KV Cache 分页 + 前缀复用 | `core_engine/src/omni_kv_cache.cpp` | 128 token/页，reset 保留前缀，TTFT 只与新增 token 相关 |

## 构建

```bash
# 需要：Android Studio Hedgehog+ / NDK 26.1 / CMake 3.22
cd android_app
# 首次如果没有 wrapper：
gradle wrapper --gradle-version 8.7
./gradlew :app:assembleDebug
```

可选（有 llama.cpp 时做对照）：

```bash
./gradlew :app:assembleDebug -PomniLlamaDir=/path/to/llama.cpp
```

## 部署模型

```bash
adb push ../models/qwen2.5-0.5b-int4.omniex /sdcard/Android/data/com.omniedge.demo/files/
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

打开 App，日志过滤器 `Omni` 能看到：

```
loaded: threads=4 big_cores=4 mmap=372MB ...
[Omni] layers=24 hidden=896 heads=14/2 vocab=151936 threads=4 big_cores=4 mmap=372MB kv=2pages
```

## 为什么 UI 是代码写的而不是 XML

少一个 View 树、少一个渲染线程抢大核。这个 App 的用途是**测引擎**，不是给设计师看的。
