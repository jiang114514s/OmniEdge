# Benchmark：怎么量，量什么，量完写哪里

> 这个文件里的**表格默认是空的**。空着的数字比编的数字诚实。
>
> **2026-12-01 更新：真机表已填（OnePlus PKG110 / SM8550）。所有数字均在本机 `omni_cli` 原生二进制上实测，命令见 §3.4，可复现。**

## 1. 量什么

| 指标 | 定义 | 怎么采 | 为什么重要 |
|---|---|---|---|
| TTFT | 从开始喂 prompt 到**第一个 token 的 logits 算完**（= prefill + 第一次 decode） | `RunStats::ttft_ms()`，由 Runner 内部打点（`prefill()` 记起点、第一次 `decode()` 记终点） | 用户感知的"卡不卡"主要由它决定 |
| decode tok/s | 稳态解码速度（跳过前 3 个 token） | 吞吐，也是"能不能用"的分水岭 |
| RSS 增量 | 加载前后 `/proc/self/status` 的 VmRSS 差 | `omni::proc_rss_kb()`，`omni_cli info` 打印 | 验证 mmap 真的零拷贝（应 ≈ 模型大小，而不是 2×） |
| 首步缺页 | `/proc/self/stat` 的 minflt 增量 | `omni::proc_minflt()`，`bench-median` 的 JSON 里带 `minflt_delta` | 验证 madvise 预取生效 |
| 线程落核 | 每线程 `sched_getcpu()` | `ThreadPool::sampled_cpus()`，`omni_cli info` 打印 | 验证大核绑定没被调度器改回去 |

> **这三项以前只有"名词"没有实现**（文档列了指标，代码里既没有采集也没有打印，
> 真机报告里也明确写着"未采集"）。v0.11 起补齐：`core_engine/src/omni_proc.cpp` 提供
> `proc_rss_kb()` / `proc_minflt()` / `current_cpu()`，非 Linux 平台返回 0 并打印 `n/a`，
> 不假装有数据。Windows 上跑 `omni_cli info` 会看到 `rss: n/a（本平台没有 /proc）`。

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
| 物理核去重 | cpu3 = `pkg=1/core_id=0`、cpu7 = `pkg=2/core_id=0` —— **分属不同 cluster，是两颗独立物理核**（不是 SMT 兄弟线程）。只用 `core_id` 去重会误删 cpu3，所以用 `(physical_package_id, core_id)` 复合键 → 大核 `[7,3,4,5,6]` |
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
| 6 | 11337.74 | 2.17 | 反而更慢（同一颗核上互相抢） |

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

### 3.2b 补上 NEON + 融合 prefill 之后（v0.7 起，同一台机）

上表的 4.60 tok/s 是**纯标量内核**的成绩。v0.7 补上 NEON、v0.8 补上融合多 token prefill 之后：

| 项 | 修复拓扑后（纯标量） | **v0.7 起（NEON）** |
|---|---:|---:|
| decode 中位数（4 线程） | 4.60 tok/s（3 线程） | **12.12 tok/s** |
| decode 峰值 | 5.90（单次） | **15.87**（单次） |

> 数据来源：设备实测记录（见 `CHANGELOG.md` 的 `[0.10.0]` 段与 `docs/device-report/`）。
> 注意两条口径：**12.12 是 4 线程中位数**、**15.87 是单次峰值**，不要把峰值当中位数引用；
> 5 线程实测更慢（多出来的是同频核），所以手机端默认 4 线程。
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

> **上面那句"总时间只跟新增 token 数成正比"是错的，这里保留原文并改正。**
> v0.11 把 `session` 改成一次跑多个历史长度（`omni_cli session MODEL [new] [p1,p2,...]`），
> 桌面实测（真实 0.5B，8 线程，每次新增 32 token）：
>
> ```json
> {"prefix": 64,   "new_tokens": 32, "cold_prefill_ms": 2153.0,  "incremental_ms": 1081.1, "per_new_token_ms": 33.8, "cold_per_token_ms": 33.6, "kv_pages": 24}
> {"prefix": 256,  "new_tokens": 32, "cold_prefill_ms": 8656.1,  "incremental_ms": 1275.0, "per_new_token_ms": 39.8, "cold_per_token_ms": 33.8, "kv_pages": 72}
> {"prefix": 512,  "new_tokens": 32, "cold_prefill_ms": 19580.4, "incremental_ms": 1528.6, "per_new_token_ms": 47.8, "cold_per_token_ms": 38.2, "kv_pages": 120}
> {"prefix": 1024, "new_tokens": 32, "cold_prefill_ms": 48325.4, "incremental_ms": 2145.7, "per_new_token_ms": 67.1, "cold_per_token_ms": 47.2, "kv_pages": 216}
> {"reuse_verdict": "存在随历史增长的开销，前缀复用没吃满", "per_new_token_max_over_min": 1.98}
> ```
>
> 两条结论：
> 1. **页复用确实生效**：1024 历史时增量只要 2146 ms，冷跑要 48325 ms —— **22.5×**。
> 2. **但"每新 token 耗时恒定"不成立**：64 → 1024 历史，每新 token 从 33.8 涨到 67.1 ms（1.98×）。
>    全注意力本身就是 O(历史长度)，页面分配省掉的那部分只是其中一项。
>    命令里那行 `reuse_verdict` 就是按 `max/min < 1.5` 自动判定并打印的（现在是 `1.98`，判负）。
> 真机上的 `session` 数字仍空着，等设备复测（命令同上，把模型换成 `qwen05.omniex`）。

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
| `test_ops`（C++ 单测） | **19/19 通过**（量化/点积/线程池/KV 分页/Arena/向量自检/大核选择/整数点积 3 项）；`test_hybrid` **29/29**（分片/零拷贝/上传兜底/标定/回退/对齐算术） |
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
3. （**历史结论，已在 v0.7 失效，见下方注记**）与 llama.cpp（同量化 Q4_K_M、4 线程，`/data/local/tmp/lc`）相比仍有数量级差距，
   差距来源一句话：**当时的 `core_engine` ARM 分支是纯标量实现**，且 tied embedding 让输出层每 token 都做
   151936×896 的 q8_0 标量点积。

   > **这段是历史记录，结论已在 v0.7 失效**：NEON 内核从 v0.7 起就有（`omni_ops.cpp` 里
   > `vec_dot_q4_0_neon` / `vec_dot_q8_0_neon` 都在，并带运行时对拍），
   > 同一台 SM8550 上 decode 中位数已达 **12.12 tok/s**（峰值 15.87）。
   > 原文保留是为了留下"为什么当初慢"的证据，别当成现状引用。
   >
   > 另外：**"与 llama.cpp 的数量级差距"这句也没有重新量过**。NEON 之后差距肯定缩小了，
   > 但缩小到多少没有数据 —— 所以要下"还差多少"的结论，必须在同一台机上重新跑一遍
   > `llama.cpp` 的对照，不能凭旧印象说。这是本文件里唯一一条"结论过期且未重测"的项，
   > 标在这里而不是删掉，是为了让下一个人知道该补什么。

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

### 6.3 ARM 无 NEON，README 的「NEON 实现逐位对齐测试」不成立（严重，性能主因）—— **v0.7 已修复**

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

## 7. 整数点积（Q4_0 × Q8_0）：x86 上不划算，所以默认按架构分档

dev.6 埋了整数点积内核（`vec_dot_q4_0_q8_0` + `matmul_q4_0_q8`），本来是奔着
「少 2/3 的指令」去的。**在 x86 上实测是倒退的**，这一节把过程和数据原样记下来。

### 7.1 端到端（真实 0.5B，桌面 4 线程，3 次中位数）

| 模式 | decode tok/s | prefill 24 tok |
|---|---:|---:|
| 浮点（默认） | **13.87** | 883 ms |
| 整数（`OMNI_INT_DOT=1`） | 11.39 | 906 ms |

单线程更明显：**6.68 → 5.45 tok/s（-18%）**。

### 7.2 逐形状（单线程，单位 ms，`tools/bench_shapes.cpp`）

| rows × cols | 浮点单行 | 整数 4 行 | 浮点 8 行 | 整数 vs 浮点单行 |
|---|---:|---:|---:|---:|
| 896 × 896（q/o 投影） | 0.19 | 0.20 | 0.25 | **+6%** |
| 128 × 896（k/v 投影） | 0.04 | 0.04 | 0.05 | **+5%** |
| 4864 × 896（gate/up） | 0.64 | 0.73 | 0.82 | **+14%** |
| 896 × 4864（down） | 0.82 | 0.96 | 0.96 | **+17%** |
| 896 × 151936（超宽行，**数字不稳定**） | 30.1 ~ 92.4 | 34.5 ~ 92.9 | 82.6 ~ 114.8 | **+5% ~ +181%** |

> **关于最后一行必须说清楚**：同一份二进制连跑三次，float1row 量到 30.1 / 36.1 / 92.4 ms，
> int4row 量到 34.5 / 37.8 / 84.6 ms —— 波动 3 倍，**这一行不能作为结论**。
> 原因是该形状的权重 76 MB + 输入 608 KB 远超 L2/L3 舒适区，测量对同机其它负载极度敏感。
> 早先有一版记录写"超宽行整数快 20%"，那是把某一次的低谷值当成了稳定值，已删除。
>
> 稳定的结论只有 cols=896 的三行：整数在 x86 上**略亏 5~17%**，这也是 x86 默认关整数路径的依据。
> 想要自己复核：`tools/bench_shapes.cpp`（`-O2 -mavx2 -mfma` 编一份，跑三遍看波动）。

### 7.3 为什么 x86 不划算（机理，不是玄学）

AVX2 的 `vfmaddps` 吞吐是 **8 MAC/指令**；`vpmaddubsw` 是 **16 MAC/指令**，但后面
还要 `vpmaddwd` + `vcvtdq2ps` + `vfmaddps` 三步，实际约 **3.5 指令/16 MAC**，
折算下来和浮点路径基本持平。再加上每块两次 `fp16→f32`（`d_w`、`d_x`）的标量转换，
净结果是**略亏**。

我最初还踩了一个更基础的坑：单累加器版本的整数内核每块都是
`acc = fmadd(cvt(madd(...)), dwx, acc)`，`vfmadd` 的 4 周期延迟把流水线卡死，
0.82 ms（比浮点 0.71 ms 还慢）。拆成 4 条独立累加链后才回到 0.72 ms。
**整数内核指令数少 ≠ 更快，吞吐型和延迟型是两件事。**

### 7.4 那为什么还要留着这条路径

因为 ARM 的账完全不同：

| 架构 | 浮点点积 | 整数点积 | 理论倍数 |
|---|---|---|---|
| AVX2 | `vfmaddps` + 解包 ≈ 8 MAC/指令 | `maddubs` 系列 ≈ 16 MAC/3.5 指令 | **≈1×** |
| ARMv8.2 + dotprod | `vmlaq_f32` + 解包 ≈ 4 MAC/指令 | `vdotq_s32` = **16 MAC/1 指令** | **≈4×** |

所以 `int_dot_enabled()` 的缺省值是**按架构定的**：

- 编译期有 `__ARM_FEATURE_DOTPROD` → 默认开（`-mcpu=cortex_a78` 或
  `-march=armv8.2-a+dotprod` 会自动定义它，见 `docs/build.md`）；
- 其它（含 x86、无 dotprod 的 aarch64）→ 默认关，想要就 `OMNI_INT_DOT=1`。

### 7.5 精度：真模型上 24 个 token 逐位相同

| 项 | 结果 |
|---|---|
| 单个点积相对误差（随机权重，n=512） | **0.28%**（`test_ops` 断言 < 1%） |
| 4 行 kernel vs 单行点积 | 逐元素一致（< 1e-4） |
| 真实 0.5B，贪心生成 24 token（「中国的首都是」） | **整数与浮点输出 token 序列完全相同** |

也就是说激活多一次 Q8_0 量化在这个模型上没有改变贪心结果 —— 但这是**实测结论，
不是保证**；需要严格复现 Python 参考实现时用 `OMNI_INT_DOT=0`。

### 7.6 还没做的那一半（写清楚免得当成已完成）

- **真机没有跑过**。上面全是 x86 数字，SM8550 上 `vdotq_s32` 到底能不能拿到
  3~4×，必须用 `-mcpu=cortex_a78` 重新编 `omni_cli` 在手机上量：

      OMNI_INT_DOT=1 omni_cli bench-median qwen05.omniex 32 64 5
      OMNI_INT_DOT=0 omni_cli bench-median qwen05.omniex 32 64 5

- Q8_0 权重（tied embedding 的 lm_head）还没有整数路径。它每 token 要做
  151936×896，是 decode 的大头。原本打算给它写 q8×q8 整数内核，
  量完发现它是**字节带宽受限**（Q8_0 1.21 ms vs Q4_0 0.79 ms / 4864×896，时间几乎正比于字节数），
  换算术一个字节都不会少读 —— **收益为零，不做**。要提速只能从"少读字节"下手。
## 8. 桌面端线程扩展（x86 AVX2，真实 0.5B，24 tok prefill / 48 tok decode）

| threads | decode tok/s | prefill 24 tok | 备注 |
|---:|---:|---:|---|
| 4 | 13.30 / 13.67 | 977 ms | 原来 CLI 的默认值（按手机实测调的最优值） |
| 8 | **14.36 / 14.77 / 15.04** | 778 ms | 桌面逻辑核用满，**+12%** |

结论：**手机上的最优线程数不能照搬到桌面**。SM8550 上 4 线程最优、5 线程反而更慢
（多出来的是同频核与兄弟线程），而桌面 8 个逻辑核用满更快。
所以 `omni_cli` 的默认值是分平台的：`__ANDROID__` 固定 4，其它取 `min(8, hardware_concurrency)`，
两边都能用 `OMNI_THREADS` 覆盖。

> 一次测量事故值得记下来：某次连续扫 1/2/4/6/8 线程时，1~4 线程量出 3.4/3.8/4.9 tok/s，
> 6/8 线程却跳到 14.7 —— 同一台机器、同一个二进制，前后差 3 倍。复查两轮后 4 线程稳定回到
> 13.3~13.7。原因就是**扫描期间有别的负载在抢核**。教训：跨配置比较必须在同一段安静窗口里
> 交替复测，且只信多次中位数；单次 min 更容易骗人。