# Benchmark：怎么量，量什么，量完写哪里

> 这个文件里的**表格默认是空的**。空着的数字比编的数字诚实。

## 1. 量什么

| 指标 | 定义 | 为什么重要 |
|---|---|---|
| TTFT | 从 nativeGenerate 进入，到第一个 token 回调的时间 | 用户感知的"卡不卡"主要由它决定 |
| decode tok/s | 稳态解码速度（跳过前 3 个 token） | 吞吐，也是"能不能用"的分水岭 |
| RSS 增量 | 加载前后 `/proc/self/status` 的 VmRSS 差 | 验证 mmap 真的零拷贝（应 ≈ 模型大小，而不是 2×） |
| 首步缺页 | `/proc/self/stat` 的 minflt 增量 | 验证 madvise 预取生效 |
| 线程落核 | 每线程 `sched_getcpu()` | 验证大核绑定没被调度器改回去 |

## 2. 怎么量（Android）

```bash
# 冷启动（先清 page cache：需要 root，没有 root 就重启手机）
adb shell "sync; echo 3 > /proc/sys/vm/drop_caches" 2>/dev/null || true

# 抓日志（App 内 BENCH 按钮会打印这些）
adb logcat -s Omni:V | grep -E "loaded|benchmark|ttft|tok_per_sec"

# 更细的热点（需要 debuggable 包）
adb shell simpleperf record -p $(adb shell pidof com.omniedge.demo) --duration 10
adb shell simpleperf report --sort dso,symbol | head -40
```

Windows 桌面端（用 core_engine 的 CLI 或 tests）：

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release core_engine && cmake --build build -j
./build/test_ops
```

## 3. 结果表（跑完请填，PR 里贴原始 log）

### 3.1 设备信息

| 字段 | 值 |
|---|---|
| 机型 / SoC | TODO |
| 大核数量与频率 | TODO（App 里 topology() 会打印） |
| Android 版本 / NDK | TODO |
| 模型 | Qwen2.5-0.5B-Instruct → int4.omniex |

### 3.2 三档线程

| threads | TTFT (ms) | decode tok/s | RSS (MB) | 备注 |
|---:|---:|---:|---:|---|
| 1 | | | | 单核基线（= 内存带宽上限的下界） |
| 2 | | | | |
| 4 | | | | 推荐档 |
| 6 | | | | 超过 4 通常收益递减 |

### 3.3 上下文长度对 TTFT 的影响（验证 KV 页复用）

| 已有上下文 (tok) | 新增 32 tok 的 TTFT (ms) | 说明 |
|---:|---:|---|
| 0 | | 冷启动 |
| 512 | | 命中前缀页 |
| 2048 | | 应基本持平；若线性增长说明页没复用 |

## 4. 结论怎么写

只写三句话：
1. 在 `<机型>` 上用 `<threads>` 线程，TTFT `<x>ms`，decode `<y>tok/s`；
2. 与"不加绑定/不加 mmap/线性 KV"的对照分别是 `<a>%` / `<b>%` / `<c>%`；
3. 与 llama.cpp（同量化、同线程）的差距是 `<d>%`，差距来源一句话。
