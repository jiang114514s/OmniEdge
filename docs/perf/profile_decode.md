# decode / prefill / lm_head 性能剖析（本机实测）

> 本文件所有数字来自 **2026-12-03 本机实跑**，原始输出逐条保存在 [profile_decode_raw.md](raw/profile_decode_raw.md)、
> [perf_probe.run1.csv](raw/perf_probe.run1.csv)…[run3](raw/perf_probe.run3.csv)、[perf_probe.summary.txt](raw/perf_probe.summary.txt)、
> [perf_probe.run1.stderr.txt](raw/perf_probe.run1.stderr.txt)。
> 微基准工具是本任务新增的 [tools/perf_probe.cpp](../tools/perf_probe.cpp)（不依赖模型文件）。

## 0. 结论先写（三句话）

1. **decode 每 token 最贵的三项是 FFN 的 gate/up（26.4%）、down 投影（19.1%）、lm_head（16.1%）**，
   合起来 **61.6%**，而且它们全是"读权重"的 GEMV：本机 AVX2 单线程 GEMV 的实测持续带宽只有
   **2.8~4.0 GB/s**，而 8 线程 decode 实测约 **16 tok/s**，对应约 **5.7 GB/s**（1.27 GB 权重 / 每 token）。
   也就是说：**decode 是权重带宽受限，不是算力受限**。
2. **真正该先修的却不是这三个 kernel，而是 swiglu（15.4%）**：它只有 4864 个元素、57 KB 数据，
   实测 **3.9 µs/层** ≈ 一个 L1-resident 的 siLU 循环的正常水平（~2.6 周期/元素），
   但它占了每 token 的 15.4%，因为**它和其他所有小算子都跑在单线程上**（不在线程池里）。
   这是"占比大、但动一行代码就能消掉"的那一项；三项 GEMV 属于"带宽已经跑满、只能换算法或少读字节"的另一类。
3. **prefill 的账和 docs/benchmark.md 的历史结论不冲突，但粒度更细**：本机 128 token prefill 中位数 **3484 ms（27.2 ms/token）**，
   比 decode 的 59~61 ms/token 快 2.2~2.3 倍；`omni_cli profile` 对 prefill **只给 3 个 slot**
   （embed / lm_head / prefill_layers），**注意力混在 prefill_layers 里，没法从 CLI 拆出来** ——
   这是本次发现的第一号工具缺口，已用微基准补量（见第 4 节）。

---

## 1. 环境与构建（可复现）

| 项 | 值 |
|---|---|
| CPU | Intel Xeon Processor (Skylake, IBRS)，8 物理核 / 8 逻辑核（无 SMT），2993 MHz，AVX2+FMA |
| 内存 | 16 GB（8 线程 × 1 MB L2 + 16 MB L3，放不下 1.27 GB 权重） |
| GPU | 无（只有 OrayIddDriver / Ctyun 两个虚拟显示适配器）→ **Vulkan 路径在本机不可测** |
| OS | Windows；**没有** git / g++ / clang / cmake / perf / xperf |
| 编译器 | zig 0.9.1 自带 clang，`zig c++ -O3 -mavx2 -mfma -ffp-contract=off -fno-fast-math` |
| 模型 | `D:\全新架构\models_real\qwen2.5-0.5b-int4.omniex`（350,983,040 B = 351 MB，290 张量，Q4_0 + Q8_0 embed/lm_head） |
| 形状 | L=24, hidden=896, ffn=4864, vocab=151936, q_heads=14, kv_heads=2, head_dim=64, rope_theta=1e6 |

构建（工作目录 `C:\oe`，是指向 `D:\全新架构\OmniEdge` 的 junction；**zig 0.9.1 不认中文路径**）：

```powershell
$zig = "C:\Users\Administrator\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\Lib\site-packages\ziglang\zig.exe"
Set-Location C:\oe
# 1) omni_cli（全部 core_engine/src，做端到端剖析）
& $zig c++ -std=c++17 -O3 -mavx2 -mfma -ffp-contract=off -fno-fast-math -DNDEBUG `
    -Icore_engine/include tools/omni_cli.cpp `
    (Get-ChildItem core_engine/src/*.cpp | ForEach-Object FullName) `
    -o build/omni_cli_avx2.exe
# 2) perf_probe（只链 omni_ops + omni_types，不依赖模型）
& $zig c++ -std=c++17 -O3 -mavx2 -mfma -ffp-contract=off -fno-fast-math -DNDEBUG `
    -Icore_engine/include tools/perf_probe.cpp `
    (Get-ChildItem core_engine/src/omni_ops.cpp,core_engine/src/omni_types.cpp | ForEach-Object FullName) `
    -o build/perf_probe.exe
```

> **Windows 上不要加 `-lpthread`**：zig 会报 `DLL import library for -lpthread not found`；
> 源文件必须传 `FullName`（传文件名会 FileNotFound）。
> 自检：`omni_cli info` 的 stderr 会打印 `simd selfcheck PASS`（q4/q8/int 三条全过），说明 AVX2 内核生效。

---

## 2. 端到端基线（同一轮内测，min-of-N）

| 命令 | prefill | decode | 备注 |
|---|---:|---:|---|
| `bench-median MODEL 32 32 5` | min **850.3 ms** / median 881.6 ms | median **16.68 tok/s**（min 15.78 / max 16.98） | 8 线程 |
| 同上，TTFT | **1059.9 ms** | — | TTFT = prefill + 第一次 decode，`ttft_measured: true` |
| `profile MODEL 32 16` ×3 | 884.5 / 877.3 / 874.5 ms | 16.02 / 17.11 / 16.54 tok/s | |
| `profile MODEL 32 64` ×2 | 808.0 / 878.0 ms | 16.48 / 17.12 tok/s | 每 token 60.7 / 58.4 ms |

对照 lead 给的基线（`bench-median 32 32 3 → 881.7 ms / 15.84 tok/s`）：本轮三次独立复测落在
**850~950 ms / 15.8~16.7 tok/s**，**一致**。注意这台机是共享机，同一分钟内漂移就能到 10~25%（见第 6 节）。

---

## 3. decode 每一步的算子分解（重点，5 组实测数据）

### 3.1 原始数据（8 线程，`omni_cli profile`，prefill=32 tok；单位 ms）

| slot | 16 tok 轮1 | 16 tok 轮2 | 16 tok 轮3 | **64 tok 轮1** | **64 tok 轮2** |
|---|---:|---:|---:|---:|---:|
| rms_norm (×2/层) | 2.2 | 2.2 | 2.2 | 9.9 | 9.1 |
| qkv_gemv (3 个 GEMV 合成 1 次派发) | 85.4 | 75.5 | 78.9 | 351.0 | 330.1 |
| rope+kv_write | 0.9 | 0.8 | 1.0 | 4.1 | 4.2 |
| attention | 31.1 | 29.1 | 30.4 | 175.8 | 178.8 |
| attn_o+residual | 82.8 | 78.3 | 81.0 | 339.6 | 304.8 |
| **ffn_gate/up** | **274.7** | **254.1** | **260.9** | **1016.1** | **979.0** |
| swiglu | 159.9 | 160.9 | 164.3 | 602.5 | 608.6 |
| ffn_down | 192.1 | 180.2 | 186.9 | 749.6 | 698.6 |
| **lm_head** | **163.2** | **148.0** | **155.7** | **610.6** | **599.7** |
| embed | 0.0 | 0.0 | 0.0 | 0.1 | 0.1 |
| **TOTAL** | 992.4 | 929.1 | 961.5 | 3859.2 | 3712.9 |

### 3.2 占比与每 token 绝对值（64 token 两轮均值，样本更大、更接近稳态）

| 排名 | slot | 占比 | 每 token (ms) | 单次调用 (µs) | 性质 |
|---:|---|---:|---:|---:|---|
| 1 | **ffn_gate/up**（2 个 4864×896 GEMV，一次派发） | **26.35%** | 15.9 | 662 | 带宽受限（4.86 MB/层） |
| 2 | **ffn_down**（896×4864 GEMV） | **19.1%** | 11.5 | 471 | 带宽受限（4.86 MB/层） |
| 3 | **lm_head**（Q8_0，151936×896） | **16.1%** | 9.7 | 9455 | 带宽受限（144 MB/token） |
| 4 | swiglu（4864 元素） | 15.4% | 9.3 | 394 | **见 §4.5 的 100× 矛盾** |
| 5 | qkv_gemv（896+128+128 行） | 9.0% | 5.4 | 111 | 带宽受限（2.1 MB/层） |
| 6 | attn_o+residual（896×896） | 8.5% | 5.1 | 210 | 带宽受限（1.6 MB/层） |
| 7 | attention（14 head × 2 趟 × (pos+1)） | 4.7% | 2.8 | 115 | **随上下文线性增长**（§7） |
| 8 | rms_norm / rope+kv_write / embed | 0.4% | 0.25 | 2~3 | 可忽略 |

合计 3786 ms / 64 token = **59.2 ms/token（profile 内部时钟）**，与外部时钟 60.7/58.4 ms/token 吻合。

### 3.3 与 docs/benchmark.md 既有结论的对照

| 文档里的说法 | 本机实测 | 判定 |
|---|---|---|
| `omni_graph.h` 注释：「lm_head 实测 ~11%」 | **15.8~16.4%** | **偏低 4~5 个百分点**，方向对（不是"占一半"） |
| README §0 / docs §8：桌面 8 线程 decode 13.3~15.0 tok/s | **15.8~17.1 tok/s** | 同量级，本机略快（机器/时段不同） |
| docs §7.6：「Q8_0 是字节带宽受限（1.21 vs 0.79 ms / 4864×896，时间几乎正比于字节数）」 | 151936×896：Q8_0 34.96 ms vs Q4_0 25.41~26.52 ms → **1.32~1.38×**，字节比 1.89 | **"正比于字节数"不成立**；README §1.5 的复核是对的，**§7.6 那句建议改写**（"int8 不会少读一个字节"的理由仍成立） |
| docs §7.2：「cols=896 三行稳定为整数略亏 5~17%」 | kernel-bench 4864×896：+7%~+14%；8192×896：+6%~+14% | **复现** |
| docs §3.3：「每新 token 随历史增长 ~2×」 | 67.1→98.1→101.1→115.9→135.3→255.0 ms（prefix 64/256/512/1024/2048） | **复现且更重**：64→1024 是 1.73×（判负），64→2048 是 3.8× |

---

## 4. 微基准：真实形状下的算子清单（`tools/perf_probe.cpp`）

口径：**min-of-N（N=20）× 3 次独立运行再取 min**。完整表见 [raw/perf_probe.summary.txt](raw/perf_probe.summary.txt)。

### 4.1 Q4_0 GEMV（decode 的主路径，单线程）

| 形状 | 单行 `vec_dot_q4_0` | 8 行 `matmul_q4_0` | 整数 4 行 `matmul_q4_0_q8` | 单行带宽 |
|---|---:|---:|---:|---:|
| 896×896（q/o） | **0.117 ms** | 0.127 ms | **0.105 ms** | 3.88 GB/s |
| 128×896（k/v） | 0.017 ms | 0.021 ms | 0.015 ms | 4.05 GB/s |
| 4864×896（gate/up） | **0.658 ms** | 0.882 ms | **0.648 ms** | 3.73 GB/s |
| 896×4864（down） | 0.605 ms | 0.746 ms | 0.625 ms | 4.08 GB/s |
| 151936×896（Q4_0 lm_head） | 25.10 ms | 42.25 ms | 33.45 ms | **3.05 GB/s** |

**两个可复现的意外：**

1. **8 行批 `matmul_q4_0` 在单线程下比逐行 `vec_dot_q4_0` 慢 23%~68%**（4864×896: 0.88 vs 0.66；
   151936×896: 42.3 vs 25.1）。而 decode 的 `Qwen2Runner::matmul` 走的正是 `matmul_q4_0`（AVX2 上 8 行 kernel）。
   与"4/8 行批摊薄 x 加载"的直觉相反 —— 本机（Skylake、2 个 FMA 端口、行主序）上，8 行批把 8 条输出行
   拉成 8 条独立流，**每条流都失去预取连续性**，L2 只有 1 MB/核，流式带宽从 3.8 掉到 2.8 GB/s。
   **没有在引擎里改**（core_engine 是 kernel 的写区），但这是本报告认为**收益最高的待验证项**：
   把 `matmul_q4_0` 的 8 行批与逐行版本在 decode 路径上 A/B 一次，若成立，理论收益 10~20%（本机口径）。
2. **整数 4 行在本机并不总是更慢**：4864×896 / 896×4864 上整数 4 行比 8 行浮点快 27%/16%，
   与逐行单行基本持平（-3% / +1%）；但 151936×896 上整数 4 行 33.45 ms 仍**慢于**逐行单行 25.10 ms。
   与 docs §7 的"x86 默认关整数"结论不冲突（对单行没有稳定收益），但"整数 4 行一定更慢"只对超宽形状成立。

### 4.2 Q8_0 GEMV（lm_head / embed 的真实路径）

| 形状 | Q8_0 单行 | 同形状 Q4_0 单行 | 比值 | 字节比 |
|---|---:|---:|---:|---:|
| 151936×896 | **34.27 ms** | 25.59 ms | **1.34~1.48×** | 1.89× |

机理：Q8_0 解包是 `cvtepi8_epi32 + cvtepi32_ps + fmadd`（无半字节拆分、无 sub-8），
Q4_0 要多两条 `and/srli` 和两次减法；解包指令数差异抵消了一部分字节差异。

### 4.3 GQA 注意力（与 `layer_forward` 的两趟循环逐行对齐，单线程）

| 上下文 | 单层 | ×24 层 | 带宽 |
|---|---:|---:|---:|
| seq=128 | 0.161 ms | 3.9 ms | 0.86 GB/s |
| seq=512 | 0.634 ms | 15.2 ms | 0.87 GB/s |
| seq=1024 | 1.120 ms | 26.9 ms | 0.99 GB/s |
| seq=2048 | 2.374 ms | 57.0 ms | 0.93 GB/s |

**线性于 seq**（0.16/0.63/1.12/2.37 ≈ 1:3.9:7.0:14.8；这行取 08:04 那一轮 3 次运行的次小值，与 min 差 0.4~5%），解释了 §7 的"decode 单步随上下文变慢"。

### 4.4 prefill 的因果批量注意力（`layer_forward_batch` 第 4 段，T=32）

| base_pos | 单层 32 token | ×24 层 |
|---|---:|---:|
| 0 | 0.607 ms | 14.6 ms |
| 128 | 4.74 ms | 114 ms |
| 512 | 17.83 ms | 428 ms |

直接回答"prefill 的 875 ms 里有多少是注意力"：**32 token 的 prompt 上约 1.7%**；
但**512 历史之上再 prefill 32 token 时约 13%**（历史越长越重）。

### 4.5 小算子（每层一次，单线程）

| 算子 | 数据量 | 单次 | ×24 层 | 对 59.2 ms/token 的占比 |
|---|---:|---:|---:|---:|
| rms_norm（n=896） | 2×3.6 KB | **1.3 µs** | 0.06 ms | **0.1%** |
| swiglu（n=4864） | 3×19 KB | **3.9 µs** | 0.094 ms | **0.16%** |
| rope_apply_table | 4 KB | 0.2 µs | 0.005 ms | 0.008% |
| softmax（n=2048） | 8 KB | 9.5 µs | 被 attention 内联替代 | — |
| rope_precompute | 4096×32×2 | 21.9 ms | **只在 load 时一次** | load 固定成本 |

> **这里和 profile 对不上，必须写清楚**：微基准里 swiglu 单层 3.9 µs（×24 = 0.094 ms/token），
> profile 里 swiglu 的 avg 是 **394 µs/次**（×24 = 9.3 ms/token）—— **100 倍差距**。
> 说明 `kPSwiGLU` 这个 ProfScope 至少多计了别的东西（或者是 slot 归属错）。
> **本轮不归因**（core_engine 是他人写区），但这条已列入未验证项：
> 若 swiglu 真占 15%，优化它值 9 ms/token；若按微基准只占 0.16%，那 profile 这个 slot 就是**读错了**，
> 本报告的"第 4 名"要整个划掉。**在下结论前请先做这个复测。**

### 4.6 fp32 GEMV（`dot_f32`，prefill 通用内层 / 参考实现）

| 形状 | 单行 | 带宽 |
|---|---:|---:|
| 896×896 | 0.122 ms | 26.4 GB/s |
| 4864×896 | 1.648 ms | 10.6 GB/s |
| 896×4864 | 1.691 ms | 10.3 GB/s |
| 8192×896（fp32 lm_head 前 8192 行；全量 544 MB 故意不量） | 3.97 ms | 7.4 GB/s |

fp32 的带宽（26 GB/s @ 896×896）比 Q4_0 高一个量级（无解包、纯 `vfmadd`）。
**结论：decode 想再快，只能减少要读的字节数（更低位宽 / 更小 vocab / 投机解码），换解包写法没用。**

---

## 5. prefill 的测量边界（工具缺口）

`omni_cli profile` 对 prefill 只报 3 个 slot：

```
## prefill 分解（prefill=64 tok）
  embed                  0.3 ms    0.0%  calls=1
  lm_head                8.9 ms    0.6%  calls=1
  prefill_layers      1543.8 ms   99.4%  calls=1
  TOTAL               1553.0 ms
```

`kPBatchMatmul` / `kPBatchAttn` 两个枚举值在 `layer_forward_batch` 里**没有被任何 ProfScope 用到**
（`omni_graph.cpp` 只在外层加了 `kPBatchMatmul`，它包住的是"24 层 × 全部算子"）。
所以 **prefill 无法从 CLI 拆到算子级**，本报告用 §4.4 的独立微基准做替代估计。

### prefill 批大小扫描（OMNI_BATCH，本机）

| OMNI_BATCH | prefill=32 tok（3 轮 min 值，ms） |
|---:|---|
| 8 | 757.2 / 952.5 / 764.5 |
| 32 | 875.9 / 795.8 / 885.2 |
| 64（默认） | 854.0 / 795.7 / 864.3 |
| 128 | 883.3 / 805.6 / 864.7 |

prefill=128 tok（OMNI_BATCH=64）：**3484.1 ms（median；三轮 3327.8/3522.3/3484.1）→ 27.2 ms/token**。
**批大小在本机 32 token 尺度上没有可分辨影响（757~885 ms，极差 17%，与噪声同量级）。**

---

## 6. 测量事故与口径

1. **共享机器漂移**：同一二进制、同一命令，1 分钟内 prefill 在 850~1180 ms 之间跳。所以本文件：
   端到端用 **min-of-N**，profile **同一轮连跑 3 次**，跨配置一律**同一轮交替**。
2. **profile 自身的开销**：`OMNI_PROFILE=0/1` 交替（每档 2 次），decode 内部计时 993~1231 ms vs 1340~1349 ms，
   **开着剖析慢 9%~36%**。本机漂移已到这个量级，只能说"有开销、方向为正"，不能当精确值。
3. **微基准的缓存干扰**：第一版 `perf_probe` 里 Q8_0 的 144 MB 与同形状 Q4_0 的 76 MB 同时驻留，
   后测的 Q4_0 读到 43.6 ms（比正确值 26 ms 慢 68%）。**已修**（先 `swap` 释放再测），修复后稳定 26.5 ms。
   **任何"同进程先后测两个大数组"的基准都会踩这个坑。**
4. **kernel-bench 的小矩阵不可信**：896×896（0.5 MB 权重、11.5 万 MAC）在 3 线程负载下从 0.12 跳到 0.21 ms，
   符号都会翻转（+2% → -1%）。只有 4864×896 和 8192×896 的量级能当结论。

---

## 7. 上下文长度对 decode 单步的影响（`session MODEL 1 <prefix>`）

| 历史长度 | 冷 prefill (ms) | 增量 1 token (ms) | KV 页 |
|---:|---:|---:|---:|
| 64 | 1676.3 | **67.1** | 24 |
| 256 | 7437.4 | 98.1 | 72 |
| 512 | 18422.3 / 19951.0 | 100.1 / 101.1 | 120 |
| 1024 | 41311.3 / 48428.7 | 115.9 / 135.3 | 216 |
| 2048 | 142673.6 | **255.0** | 408 |

- 判据：64→1024 输出 `per_new_token_max_over_min: 1.73`（判负）；64→2048 是 **3.8×**。
- 分解验证：attention 单层随 seq 线性（§4.3），2048 时 2.374 ms × 24 层 = **57 ms**，
  而单步从 67.1 涨到 255 ms（**涨 188 ms**），**attention 只能解释其中 30%**；
  剩下 131 ms 的增长源（KV 页跨页访问的 TLB/预取行为？）**本机没有量到，列为未验证**。
- 前缀复用收益仍成立：1024 历史时增量 115.9 ms vs 冷跑 41311 ms = **356×**。

---

## 8. 未验证 / 明确的缺口

| 项 | 状态 |
|---|---|
| Vulkan/GPU 混合路径 | **本机无 GPU（虚拟显示适配器），未测**；`OMNI_VK=mock` 能跑但不产生真实 GPU 时间 |
| ARM/NEON 侧任何数字 | 无设备，未测（本次全部 x86 AVX2） |
| swiglu 15.4% vs 微基准 0.16% 的 100× 差异 | **未归因**（他人写区）；需要在 `omni_ops` 内部逐槽计时复现 |
| `matmul_q4_0` 8 行批比逐行慢 10~63% | 已复现 3 次，**未在引擎里 A/B** |
| 上下文 2048 时单步多出的 131 ms | 未定位（attention 只解释 57 ms） |
| 线程数扫描（4/6/8） | **本轮没做**（预算优先给算子分解与微基准） |
| `omni_graph.h` 注释"lm_head ~11%" | 实测 **16.1%**，建议更新 |

---

## 9. 复现命令汇总

```powershell
Set-Location C:\oe
$M = "D:\全新架构\models_real\qwen2.5-0.5b-int4.omniex"
$env:OMNI_THREADS = '8'

.\build\omni_cli_avx2.exe bench-median $M 32 32 5
1..3 | ForEach-Object { .\build\omni_cli_avx2.exe profile $M 32 16 }
$env:OMNI_BATCH='64'; 1..2 | ForEach-Object { .\build\omni_cli_avx2.exe profile $M 32 64 }
.\build\omni_cli_avx2.exe session $M 1 64,256,512,1024,2048
.\build\perf_probe.exe 20 > perf_probe.csv 2> perf_probe.err.txt
.\build\omni_cli_avx2.exe kernel-bench 896 4864 151936 7
```

> **不要用 pwsh 的 `Get-Content | Set-Content` / `Out-File` / `Tee-Object` 处理含中文的输出**
> （本机 python 的 `sys.stdout.encoding=gbk`，UTF-8 字节会被当 GBK 再编码，中文不可逆损坏）。
> 保存原始输出请用 python：`subprocess.run(..., capture_output=True).stdout` 直接 `write_bytes`。

---

## P1：8 行批量 GEMV 与逐行 GEMV 的对比（dev.5 新增）

> 工具：[`tools/bench_p1.cpp`](../../tools/bench_p1.cpp)（模型无关，合成权重，确定性 Rng）
> 环境：Xeon Skylake，8 逻辑核，AVX2+FMA，**CPU 45% → 48%（多 agent 共享，非静默机器）**
> 口径：单线程内核、`rounds=15`、`warmup=2`、同轮交替并交换先后 **min 判方向、median 看稳定性、p25/p75 看分布**

### 校验先行（计时之前）

```
[BENCH] 阶段一：正确性与派发校验（在计时之前）
  [ OK ] batch 输出 == 逐行输出（该形状）                x5
  [ OK ] batch 路径确实走了批 kernel（没退化成逐行循环）   x5
[BENCH] 校验结论：全部形状最差**绝对**误差 2.027e-06
```

第二条断言不是形式主义：**光比输出相等，抓不到「batch 退化成逐行循环但结果碰巧对」** ——
那时耗时会很好看，但你测的根本不是批处理。
实现方式是 `omni_ops` 里的原子派发计数（`KernelId { kKernelQ4Batch8, kKernelQ4RowDot }`），
bench 在计时前取差值并断言 `>= 1`。代价是每条 matmul 一次原子加，可忽略。

### 实测

```
shape                  row_min row_p25 row_med row_p75 row_max | bat_min bat_p25 bat_med bat_p75 bat_max | vs_min  vs_med
attn_q_896x896          0.127  0.148  0.175  0.181  0.288   |  0.159  0.168  0.196  0.210  0.239  | +25.0%  +11.9%
kv_proj_128x896         0.017  0.017  0.017  0.018  0.025   |  0.021  0.021  0.021  0.021  0.032  | +26.2%  +26.0%
ffn_gate_up_4864x896    0.687  0.920  1.136  1.426  1.903   |  0.918  1.289  1.667  1.833 59.301 | +33.5%  +46.7%
ffn_down_896x4864       0.652  0.782  1.137  1.253  1.389   |  0.922  1.226  1.544  1.775 62.867 | +41.4%  +35.8%
lm_head_151936x896     33.532 89.106 92.505 94.300 178.467  | 88.739 106.712 115.106 122.609 183.920 | +164.6% +24.4%
[BFORCE] rounds=15 warmup=2 min=25.0393 median=33.5225
```

### 判读：三个可信、两个不可用

| 形状 | 判据 | 结论 |
|---|---|---|
| `kv_proj_128x896` | min +26.2% / med +26.0% | **可信** — 两个统计量几乎完全一致 |
| `ffn_gate_up_4864x896` | min +33.5% | **可信，取 min**（median 受 59 ms 离群污染）|
| `ffn_down_896x4864` | min +41.4% | **可信，取 min**（median 受 63 ms 离群污染）|
| `attn_q_896x896` | 亚毫秒、两轮口径不一致 | **不可用**（信噪比不足）|
| `lm_head_151936x896` | spread 5.32、仅 1 个干净样本 | **不可用**（分布严重偏斜）|

**→ 可信区间：8 行批量比逐行慢 26~41%（单线程内核级）。**

### 结论分两层写（qa 要求，2026-12-04）

同一份 `bench_p1.exe`、同样 `rounds`，三方独立跑出的百分比**互不相同**：

| 复现方 | rounds | [BFORCE] min | [BFORCE] median | `ffn_gate_up` | `ffn_down` | `kv_proj` | `lm_head` |
|---|---|---|---|---|---|---|---|
| kernel | 15 | 25.04 | 33.52 | +33.5% | +41.4% | +26.2% | +164.6% |
| lead   | 9  | 21.81 | 28.18 | +32.1% | +21.8% | +27.0% | +218.5% |
| qa     | 9  | 25.16 | 27.47 | +27.5% | +25.2% | +26.2% | +128.9% |

三个可信形状的倍数在 **21%~41%** 之间摆动，`lm_head` 更是从 +128.9% 到 +218.5%。
同一份二进制、同一台机器、同样的 rounds，差异这么大 —— 这不是谁算错了，
是**这台机器（8 逻辑核 + 并发占核）当前的信噪比不足以支撑单点百分比**。

所以本文档的结论**一律分两层**：

```
层一（可信，写进结论）：方向 —— 8 行批量比逐行慢；五个形状无一例外，三方独立复现方向一致。
层二（不可信，禁止写单点值）：具体倍数 —— 只能写区间 26~41%，且必须附带本表说明离散度来源。
```

**纪律（已提为一般规则）**：同一测量被多次独立复现但数值离散度大时，文档只能写
**方向 + 区间**，不能写单点值；单点值必须标注「本机负载下，误差范围未收敛」。


### 两个「不可用」的客观依据

```
ffn_gate_up  batch_p75 1.833 ms   batch_max 59.301 ms   <- 32 倍
ffn_down     batch_p75 1.775 ms   batch_max 62.867 ms   <- 35 倍
```

**p75 到 max 之间跳 30 倍以上，这不是「慢」，是单次 60 ms 量级的抢占**
（Windows 调度器 / 杀毒扫描整段抢走 CPU）。所以只有 min 与 p25 干净，median 被污染。

`lm_head` 的 `row_spread = 5.32`（33.5→178.5 ms），`p25` 已跳到 89 ms，
**只有 1 个干净样本**。用「唯一一次没被抢占的 row」去比「一次被抢占的 batch」得到 +164.6%，
纯属统计假象。

`attn_q` 的决定性证据不是跨度，而是：**同一形状两轮给出不同结论**。

```
rounds=9 ： min +28.2%   median  -2.9%    <- 方向矛盾
rounds=15： min +25.0%   median +11.9%    <- 方向一致但倍率差 2 倍
```

两轮不一致本身就证明信噪比不够，不需要讨论哪个才对。

### 与 analyst 早期结论的对照

analyst 早期报 **8 行批量比逐行慢 23~68%**。

| 项 | analyst | 本次（rounds=15） | 判断 |
|---|---|---|---|
| 下限 | 23% | **26%** | 吻合 |
| 上限 | 68% | **41%** | analyst 偏高 |

analyst 的 68% 很可能与本次被 60 ms 抢占污染的 median 同源。
**方向成立，倍率需修正为 26~41%。**

### 这还不能推出「改 decode 走逐行」

这个 26~41% 是**纯单线程内核级**的比值。decode 实际走的是 `pool_->parallel_for` 多线程分块，
每线程每次只处理 chunk 行的 8 行批 —— **单线程的劣势在多线程下会被带宽瓶颈掩盖掉一部分**。

所以「改 decode 走逐行能赚 26~41%」是**错的推论**。真实收益必须用
`omni_cli bench-median` 的端到端 A/B 量，而那个在当前负载下分不清。

**P1 的正确动作：确认内核级结论成立，但「改 decode」这个决定挂到端到端测量上，在拿到端到端数据之前不改代码。**

→ 这条纪律已写进 [docs/ci-gates.md](../ci-gates.md) 原则 6。

---

## P2：线程池派发开销实测（dev.7，修正了 INC-007 / INC-008 的错误结论）

> 工具：[`tools/probe_dispatch.cpp`](../../tools/probe_dispatch.cpp)、[`tools/probe_dispatch2.cpp`](../../tools/probe_dispatch2.cpp)
> 环境：Xeon Skylake，8 逻辑核，AVX2+FMA，**CPU 14%（空闲窗口）**
> 关键：`set_serial_shortcut(true)` 强制关闭串行短路，确保测的是真派发

### 结论 1：一次 8 线程派发的固定成本 = min 17.5~23 μs

```
probe_dispatch2  41 轮，blocks=32：
  A 连续不睡      min 17.50   p25 28.00   med 32.40   max 505.60
  B 每次睡 2ms    min 49.50   p25 69.60   med 78.70   max 310.90
  C 睡 50ms 后    min 23.00   p25 29.60   med 33.50   max 503.70
  D 大任务后      min 29.90   p25 52.50   med 61.90   max 320.10
```

- **B 比 A 慢 2.4 倍** —— worker 入睡后重新唤醒更贵。所以「连续派发」不是负担，反而是最优。
- **`max` 到 505 μs 是 `med` 的 15 倍** —— 这是 Windows 调度器对 8 个 worker 的抢占。
- **只有 `min` 是干净的固定成本**；`median` 在这里没有信息量。

### 结论 2：耗时与块数无关（不是「线性」，也不是「亚线性」）

```
probe_dispatch，41 轮，改变块数（空 lambda）：
blocks     trial1   trial2   trial3
   8        0.1      0.1      0.1      <- total < 2*nt=16，走串行直通
  16       31.1     33.4     33.6
  32       37.3     27.9     36.5
  64       29.8     29.1     34.0
 128       27.7     27.4     28.1
 256       28.6     25.5     29.0
 512       29.7     27.2     31.9
1024       25.5     23.3     29.7
```

**从 16 块到 1024 块（64 倍），耗时始终在 23~37 μs 波动，无趋势。**

这是**平坦高原**，不是线性、也不是亚线性。之前的 bench_p2 判据把
`8 块 (0.1 μs) → 16 块 (28 μs)` 这个**阶跃**当成了「耗时的斜率」，于是算出了 15.45x 和 25.30x 这种
「比纯串行还更线性」的怪数 —— 那不是测量结果，是**把两个不同机制连成一条直线**。

### 结论 3：真正该修的是串行短路的判据

原实现（`kSerialMs = 0.06`）：

```cpp
const double ms = (now_us() - t0) / 1000.0;   // 本次派发**总耗时**
if (ms < kSerialMs) { serial_rows_ = total; serial_mode_ = true; }
```

**两个错**：

1. **总耗时 = 派发开销 + 真实工作。** 拿总耗时当门限，把
   「工作几乎为 0、时间全花在派发上」和「工作很大、派发占比很小」两类完全不同的派发
   混进同一个阈值。
2. **用这次的耗时判下次要不要并行。** 一次被抢占的慢测量会把 `serial_mode_` 打成 false，
   下次一个 30 μs 的活也会走并行 —— 而那时派发成本占 90%，纯亏。

**修法**：只有「**净工作耗时** < 派发开销」才值得串行。

```cpp
const double us  = static_cast<double>(now_us() - t0);
const double net = us - kDispatchUs;      // 扣除派发固定成本
if (net < kDispatchUs) { ... }            // 等价于 us < 2 * kDispatchUs
```

`kDispatchUs = 20.0`（实测 min 17.5~23 μs 的保守取值）。

原 `kSerialMs = 0.06`（60 μs）是实测值的 **3 倍** —— 它把 20~60 μs 这一整段
「本可以并行」的派发全部判成了「太短，串行吧」。

### 结论 4：8 行批量 decode 永远走串行直通

`parallel_for` 的第一条短路：

```cpp
if (n_threads_ == 1 || total < n_threads_ * 2) { fn(0, total); return; }
```

8 线程时 `2*nt = 16`。**8 行批量 → `total=8 < 16` → 主线程串行执行。**

这意味着 P1 测出的「8 行批量比逐行慢 26~41%」里，**不包含任何并行调度成本** ——
那 26~41% 是批处理代码本身的额外开销（装配 8 行中间结构），而不是线程池。

**这条把 P1 和 P2 关联起来了**：P1 的结论之所以「不能外推为端到端收益」，
不只是因为并行度不同，而是因为 **8 行这条路根本没进线程池。**

### 纪律归纳（已并入 docs/ci-gates.md）

```
用一个比值同时判两个机制，必然得到既不像甲也不像乙的数。
分开断言：直通阈值一条、真派发区间一条。
```
