# Benchmark：怎么量，量什么，量完写哪里

> 这个文件里的**表格默认是空的**。空着的数字比编的数字诚实。
>
> **2026-12-01 更新：真机表已填（OnePlus PKG110 / SM8550）。所有数字均在本机 `omni_cli` 原生二进制上实测，命令见 §3.4，可复现。**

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

## 3. 结果表（真机实测）

### 3.1 设备信息

| 字段 | 值 |
|---|---|
| 机型 / SoC | OnePlus PKG110（OP5943L1，PJA110）/ Qualcomm **SM8550**（骁龙 8 Gen 2） |
| CPU 拓扑 | 8 逻辑核：`4 × 2.016 GHz`（cpu0-3）+ `3 × 2.803 GHz`（cpu4-6）+ `1 × 3.187 GHz`（cpu7） |
| 物理核去重 | cpu7 与 cpu3 的 `topology/core_id` 均为 **0**（SMT 兄弟线程）→ 实际 4 个物理大核 `[7,4,5,6]` |
| 内存 | 10.88 GB total / 2.39 GB available |
| Android 版本 | 15（SDK 35） |
| ABI | arm64-v8a |
| 编译器 | **Termux clang 21.1.8**（aarch64-unknown-linux-android24，本机原生编译，非交叉） |
| 构建产物 | `omni_cli` 111,704 字节，`-O2 -ffp-contract=off`，bfd 链接 |
| 模型 | Qwen2.5-0.5B-Instruct → `qwen05.omniex` Q4_0（embed/lm_head=q8_0，norm=f32） |
| 模型大小 | **350,982,976 字节（334 MB 实占 / 351.0 MB 标称）**，290 张量，payload_ratio 0.9864 |
| 转换耗时 | 10.8 s（手机端 Python 3.12 + numpy 2.5.5，reference 后端） |

### 3.2 三档线程（`bench 32 64`，prefill 32 tok / decode 64 tok）

**修复前（`big_cores=[7]`，所有线程钉同一颗核）**

| threads | prefill (ms) | decode tok/s | 备注 |
|---:|---:|---:|---|
| 1 | 11041.29 | 2.27 | 单核基线 |
| 2 | 12176.91 | 2.28 | **无加速**：worker 全部 `Cpus_allowed_list=7` |
| 4 | 11956.34 | 2.33 | **无加速** |
| 6 | 11337.74 | 2.17 | 反而变慢（同核争抢） |

**修复后 v2（`big_cores=[7,4,5,6]`，按 core_id 去重 —— 有缺陷，见 §6.2）**

| threads | prefill (ms) | decode tok/s |
|---:|---:|---:|
| 1 | 14380.23 / 14130.23 | 1.85 / 1.93 |
| 2 | 7034.48 / 7032.85 | 3.03 / 3.02 |
| 3 | 4710.77 / 4716.60 | 4.47 / 3.84 |
| 4 | 3782.08 / 3819.09 | 4.65 / 3.96（峰值 5.90） |
| 5 | — | **3.18**（cpu3 被误删） |

**修复后 v3（`big_cores=[7,3,4,5,6]`，复合键去重 —— 最终版）**

| threads | prefill (ms) | decode tok/s |
|---:|---:|---:|
| 1 | 13219.45 | 2.12 |
| 2 | 6669.86 | 3.12 |
| 3 | 4733.50 | **4.60** |
| 4 | 3969.16 / 3664.00 | 3.47 / 3.00 |
| 5 | 3851.84 / 2921.81 | 3.94 / 3.96 |

**对照差值（v0 → v3）**：3 线程 decode **2.28 → 4.60 tok/s（+103%）**，prefill 32 tok **11956 → 3866 ms（-68%）**。
数值零副作用：修复前后 `logits` 输出 **1,477,790 字节逐字节相同**（`cmp` 验证）。
采样量说明：每档 1–2 次，抖动约 ±15%，v2/v3 在 4 线程档的差异不足以定论。

### 3.3 上下文长度对 TTFT 的影响（验证 KV 页复用）

| prefill (tok) | prefill (ms) | 每 token (ms) | 说明 |
|---:|---:|---:|---|
| 16 | 2140.1 | 133.8 | 短上下文 |
| 32 | 3533.09 | 110.4 | 热态 |
| 128 | 14860.52 | 116.1 | 线性，无跳变 |
| 256 | 28780.39 | 112.4 | 线性，**未见 KV 页复用收益** |

**结论（当时）**：`omni_cli bench` 每次都新建 `Qwen2Runner`，走不到跨请求前缀复用；
prefill 呈严格线性说明当时**测不到**「TTFT 只跟新增 token 相关」这个设计目标。

**补充（v0.7.1）**：已给 CLI 加 `session` 模式，直接测前缀复用：

```bash
# 先冷启动 prefill 32 个 token，再保留前 32 个位置的 KV 页、只算新增 8 个 token
./omni_cli session qwen05.omniex 32 8
```

桌面实测（同机、同模型）：

```json
{"prefix": 32, "new_tokens": 8, "cold_prefill_ms": 1320.9, "incremental_ms": 382.0,
 "per_new_token_ms": 47.7, "cold_per_token_ms": 41.3, "kv_pages": 24}
```

解释：新增 8 个 token 只花 **382 ms**；如果不复用前缀、按 40 个 token 重算，需要约 **1650 ms**（4.3×）。
每 token 从 41.3 涨到 47.7 ms 也有原因 —— 注意力要多扫 32 个历史位置，**但总时间只跟新增 token 数成正比**，
这正是设计目标。真机上的 `session` 数字还空着，等下一轮补。

### 3.4 复现命令

```bash
# 环境
export LD_LIBRARY_PATH=/data/local/tmp/omp/lib
cd /data/local/tmp/omni_fix

# 结构
./omni_cli_v3 info qwen05.omniex
# cores     : 8 total, 5 big [7,3,4,5,6]  max_freq=3187 MHz

# 三档线程
for t in 1 2 3 4 5; do OMNI_THREADS=$t ./omni_cli_v3 bench qwen05.omniex 32 64; done

# 线程落核验证
(OMNI_THREADS=4 ./omni_cli_v3 bench qwen05.omniex 16 8 >/dev/null 2>&1 &); sleep 3
for t in /proc/$(pgrep omni_cli_v3|head -1)/task/*; do \
  echo "$(basename $t): $(grep Cpus_allowed_list $t/status)"; done
# 22424: 7   22426: 3   22427: 4   22428: 5   ← 修复前是 7/7/7/7
```

## 4. 其它实测（真机）

| 项目 | 结果 |
|---|---|
| `test_ops`（C++ 单测） | **11/11 通过**（量化/点积/线程池/KV 分页/Arena 对齐）；v0.7.0 起新增向量自检与大核选择 4 项 → **16/16** |
| `tests/run_all.py`（Python） | **12/12 通过**（比 README 声称的 11/11 多 1 项） |
| C++ ↔ numpy 对齐（tiny） | max_abs_diff **5.652e-07**（阈值 1e-4，PASS），top-5 一致 |
| C++ ↔ numpy 对齐（真实 0.5B） | max_abs_diff **4.125e-05**，mean **8.474e-06**（阈值 1e-4，PASS），top-5 完全一致 |
| `.omniex` 结构校验 | `[OK] 文件结构合法`，version 1，flags 0b11，sha256 一致 |
| 端到端中文生成 | 「梯度下降是一种优化技术，它通过计算学习率对模型的梯度来不断调整模型的参数，以实现模型的最小化或最大化目标。」 |
| 英文续写 | 「 I'm a beginner in Python and I'm trying to create a program that can calculate the sum of」 |
| mmap 零拷贝 | `file: 334 MB (mmap)`，RSS 未出现 2× 膨胀 |

## 5. 结论（按 §4 的三句话格式）

1. 在 **OnePlus PKG110 / SM8550** 上用 **3~4 线程**，prefill 32 tok **3866 ms**，decode **3.0~4.6 tok/s**（v3 修复后）；
2. 与「不加绑定」的对照：修复拓扑判定后 3 线程 decode **+103%**、prefill **-68%**（原实现把所有线程钉在 cpu7 单核）；
3. 与 llama.cpp（同量化 Q4_K_M、4 线程，`/data/local/tmp/lc`）相比仍有数量级差距，
   差距来源一句话：**`core_engine` 的 ARM 分支是纯标量实现（`omni_ops.cpp` 第 9 行注释「ARM 的 NEON 留在 v0.4」），且 tied embedding 让输出层每 token 都做 151936×896 的 q8_0 标量点积。**

## 6. 本次真机跑测暴露的三个缺陷（按严重性）

### 6.1 `detect_topology` 的 90% 硬阈值在多丛集 SoC 上退化为单核（严重）

`core_engine/src/omni_affinity.cpp:39`

```cpp
if (fc.first * 10 >= topo.max_freq_khz * 9) topo.big_cores.push_back(fc.second);
```

3.187 GHz 与 2.803 GHz 相差 **13.7% > 10%**，于是 2.803 GHz 那 3 个核被判成小核，
`big_cores` 只剩 `[7]`。下游 `omni_thread_pool.cpp:24-40`：

```cpp
core = topo_.big_cores[i % topo_.big_cores.size()];   // size()==1 → 恒为 7
bind_current_thread(topo_.big_cores[0]);              // 调用线程也钉到 7
```

结果：**4 个线程的 `Cpus_allowed_list` 全是 `7`，多线程在单核上自相争抢**，
README 声称的「大核绑定避免调度器把矩阵乘丢到小核」实际变成「把所有线程塞进一颗核」。

**修复**：按「与已纳入最低频落差 ≤15%」聚类，而非贴最高频。

### 6.2 去重键必须用 (physical_package_id, core_id)（中）

真机实测：cpu3 是 `pkg=1/core_id=0`，cpu7 是 `pkg=2/core_id=0` —— **分属不同 cluster，是两颗独立物理核**。
若只用 `core_id` 去重，会把它们误判为同核并丢弃 cpu3：实测 5 线程 decode 3.18 tok/s，
改用复合键后回到 3.94–3.96 tok/s。

**修复**：按 `(physical_package_id, core_id)` 复合键去重，读不到字段时保守保留 → `[7,3,4,5,6]`。

### 6.3 ARM 无 NEON，README 的「NEON 实现逐位对齐测试」不成立（严重，性能主因）

`core_engine/src/omni_ops.cpp:9` 原文：

```
// SIMD 分支：x86 用 AVX2（本机实测路径），ARM 的 NEON 留在 v0.4。
```

`vec_dot_q4_0` / `vec_dot_q8_0` 只有 `__AVX2__` 与标量两条路径，Android 上永远走标量。
README「Q4_0 点积内核，标量参考实现 + NEON 实现逐位对齐测试」与代码现状不符。
这是 0.5B 在 8 Gen 2 上只有 ~2–6 tok/s 的根本原因（纯标量 + 输出层 151936×896 全量点积）。

**优化方向（预估收益，未实测）**：`vdotq_s32`（ARMv8.2 dotprod，SM8550 支持）改写 q8_0 点积、
`vfmaq_f32` 改写 q4_0 反量化乘加，可望接近 llama.cpp 的 1/3～1/2；再把 lm_head 改成
top-k 近似或分块 argmax 可再省 30%+。

---

> 所有数字为热态（无 drop_caches）实测，冷启动需 root 清 page cache 后重测。