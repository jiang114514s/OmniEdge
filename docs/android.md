# 真机测试手册（Android）

> 你手上没有安卓设备时，这一页可以先跳过；等有设备了，按这里一步步来，出问题直接对照末尾的排查表。

## 0. 需要什么

| 项 | 版本 | 说明 |
|---|---|---|
| 手机 | arm64-v8a，Android 8.0+ | 本项目只编 `arm64-v8a` / `armeabi-v7a` |
| ADB | 任意新版 | `adb devices` 能看到设备 |
| Android Studio | Hedgehog+ | 或者只装命令行 SDK + NDK 26.1 |
| NDK | 26.1.10909125 | `app/build.gradle.kts` 里写死的版本 |
| 模型文件 | `qwen2.5-0.5b-int4.omniex` | 用 `converter/convert.py` 生成，**实测 350,983,040 字节 = 351.0 MB**（原文写 380 MB 是估算值，改实测） |

## 1. 转模型（在 PC 上做一次）

```bash
python converter/convert.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --out ./models/qwen2.5-0.5b-int4.omniex \
  --qtype q4_0 --embed-dtype q8_0 --backend reference

python converter/verify_omniex.py ./models/qwen2.5-0.5b-int4.omniex --check-sha
```

期望输出：`layers 24 / hidden 896 / heads 14/2 / vocab 151936`，`[OK] 文件结构合法`。

## 2. 构建 APK

```bash
cd android_app
# 首次没有 wrapper 时：
gradle wrapper --gradle-version 8.7
./gradlew :app:assembleDebug
ls -lh app/build/outputs/apk/debug/app-debug.apk
```

> 想顺便接入 llama.cpp 做对照：`./gradlew :app:assembleDebug -PomniLlamaDir=/path/to/llama.cpp`

## 3. 装到手机

```bash
adb push models/qwen2.5-0.5b-int4.omniex \
  /sdcard/Android/data/com.omniedge.demo/files/
adb install -r app/build/outputs/apk/debug/app-debug.apk

# 打开 App 后看日志：
adb logcat -s Omni:V
```

首次启动期望看到（数字随机型变化）：

```
I/Omni: loaded: threads=4 big_cores=5 mmap=334 MB rss=345612 KB cpus=[7,4,5,6]
```

字段含义（v0.11 起就是这一行，之前文档里的 `mmap=372MB / kv=2pages` 与实际格式对不上）：
`big_cores` = 聚类出的大核**个数**，`mmap` = 文件大小，
`rss` = 加载后进程 VmRSS（应≈文件大小；接近 2× 说明权重被 copy 了），
`cpus` = 每个 worker 用 `sched_getcpu()` 采样到的**实际**落核。

点 **BENCH** 会打印：

```json
{"prefill_ms": 412.0, "decode_ms": 8192.0, "decode_tokens": 32,
 "tok_per_sec": 3.9, "threads": 4, "kv_pages_peak": 2}
```

## 4. 这些数字怎么读

| 指标 | 期望量级（0.5B Q4_0，4 大核） | 偏低时看哪里 |
|---|---|---|
| TTFT（32 token prompt） | **实测 3533 ms（纯标量时代）**；原文写的 300~600 ms 是**目标值，未达成** | `big_cores` 是否为 0、是否热降频；`omni_cli info` 看实际落核 |
| decode | **12.12 tok/s**（4 线程中位数，NEON 后；**历史值，无底稿，未重测**）；纯标量时代 3~5 | 线程数是否 = 4；实际落核是否都在大核 |
| RSS 增量 | ≈ 文件大小（**351 MB**） | 接近 2× 说明有 memcpy；用 `omni_cli info` 的 `rss before/after` 看 |
| 首步缺页 | `bench-median` 输出里的 `minflt_delta` | 偏大说明 `madvise(MADV_WILLNEED)` 预取没生效 |
| kv_pages_peak | 随历史线性增长（**128 token/页**），增量 prefill 只算新页 | 页复用是否命中（`nativeReset(keepPrefix)`） |

## 5. 排查表

| 现象 | 原因 | 处理 |
|---|---|---|
| `加载失败：模型不存在` | 路径不对（Android 11+ 只能读写 app-specific 目录） | 用 `/sdcard/Android/data/com.omniedge.demo/files/` |
| 日志没有 `big_cores` 或 `max_freq=unknown` | 厂商内核没暴露 cpufreq | 走 `/proc/cpuinfo` 的 `CPU part` 兜底 —— **v0.11 才真正实现**（`core_engine/src/omni_affinity.cpp: select_big_by_cpu_part()`；此前它只存在于 `cpu_affinity.cpp` 且**从未被调用**，是死代码）。JNI 的 `nativeTopology()` 会打印 `fallback_part=[...]` 供核对 |
| 输出全是乱码 | 走了字节级占位分词器 | 确认 META 里的 `tokenizer.json` 存在（`verify_omniex.py` 会检查 `json` 字段） |
| 一跑就闪退 | JNI 方法签名与 Kotlin 不一致 | 先在 PC 上跑 `make jni-check`（桩头文件能抓签名错误） |
| 第 2 轮对话变慢 | KV 页没复用 | 检查 `nativeReset` 的 `keepPrefix` 是否传了 prompt 长度 |
| 长上下文 OOM | `maxContext` 设太大 | `OmniEngine.Params(maxContext = 2048)` 先跑通再往上加 |

## 6. 跑完请回填

把 `docs/benchmark.md` 三张表填掉（设备信息 / 三档线程 / 上下文长度对 TTFT 的影响），
并在 PR 里贴原始 `adb logcat` —— 没有原始日志的 benchmark 不算数。
