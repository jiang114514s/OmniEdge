# 真实模型跑通记录（Qwen2.5-0.5B-Instruct → .omniex → 桌面 CPU 生成）

> 这是本项目第一次**用真实权重**完整跑通：HuggingFace 权重 → INT4 `.omniex` → 我们自己的 C++ 引擎 → 说人话。
> 所有数字都是本机实测（Windows x64 / 4 线程 / 无 GPU / 无 Android 设备）。

## 0. 环境

| 项 | 值 |
|---|---|
| 机器 | Windows x64，4 核可用，无独显 |
| Python | 3.12.14（`safetensors` / `hf_hub` 都装不上，走的是仓库内置的零依赖读取路径） |
| C++ 编译器 | `ziglang` PyPI 包里的 zig 0.9.1（见 `docs/build.md`） |
| 权重来源 | `hf-mirror.com`（huggingface.co 直连超时） |
| 模型 | Qwen/Qwen2.5-0.5B-Instruct（988 MB safetensors） |

## 1. 转换

```bash
python converter/convert.py --model <本地目录> \
    --out models_real/qwen2.5-0.5b-int4.omniex \
    --qtype q4_0 --embed-dtype q8_0 --backend reference
```

```
[convert] 模型：hidden=896 layers=24 heads=14/2 vocab=151936 tie=True
[convert] 完成：models_real/qwen2.5-0.5b-int4.omniex  (351.0 MB, 290 张量)  总耗时 31.8s
```

| 指标 | 值 |
|---|---|
| 文件大小 | 351.0 MB |
| 张量数 | 290（24 层 × 12 + embed + output_norm） |
| 其中 embed（q8_0） | 144.6 MB（151936 × 896，与 lm_head 共享） |
| payload 占比 | 98.6%（其余是 header + META(tokenizer) + 目录） |

校验：`payload_bytes=346206720`、`[OK] 文件结构合法`、290 张量。

张量账要能对上，否则说明清单里漏了东西（这三个数以前是互相矛盾的）：

| 项 | 数 |
|---|---|
| 24 层 × 9 个矩阵/向量张量（q/k/v/o、2 个 norm、gate/up/down） | 216 |
| 24 层 × 3 个 q/k/v bias | 72 |
| `tok_embeddings.weight` + `output_norm.weight` | 2 |
| **合计** | **290** ✅ |

## 2. 生成（真文本，不是 logits）

```bash
python tools/chat_demo.py --model .../real.omniex --tokenizer tokenizer.json \
    --prompt "用一句话解释什么是 mmap" --max-tokens 24
```

```
[1] prompt tokens: 34  [151644, 8948, 198, 2610, 525, 1207, 16948, 11]...
[2] [cli] prefill=21684.5 ms  gen=24 tok
[3] 回答:
    Mmap是一种内存映射技术，它允许程序在程序的执行过程中，将一个程序的内存空间与
```

这是 4-bit 量化 + 纯 CPU + 自研引擎的输出。语法通顺、语义正确，说明整条链路（格式、量化、
RoPE、注意力、GQA、SwiGLU、tied embedding）都对上了。

## 3. 性能（桌面 CPU 标量内核，4 线程）

`omni_cli bench real.omniex 8 8`：

```json
{"prefill_tokens": 8, "prefill_ms": 5299.76, "decode_tokens": 8, "decode_ms": 4992.94,
 "tok_per_sec": 1.60, "threads": 4}
```

换算：**≈ 640 ms/token**，即 1.6 tok/s。这个数字**很慢**，而且原因是明确的：

| 原因 | 数字 |
|---|---|
| 每 token 需要读完全部权重 | 0.36 GB（Q4 + 8-bit embed） |
| 当前算子是纯标量（无 NEON / AVX2） | 每权重 1 次解包 + 1 次 FMA |
| 输出层 lmul 占大头 | 151936 × 896 = 136M MAC/token |

所以 v0.3 的第一优先级不是"再压模型"，而是**把 Q4 点积换成 SIMD**（预期 3~5×）。
在那之前，手机端的数字会同样难看 —— 这不是格式的问题，是内核的问题。

### 3.1 SIMD 优化过程（这是本项目最有信息量的一段）

按顺序做了四次尝试，每次都实测，不猜：

| # | 改动 | 1 线程 | 4 线程 | 结论 |
|---|---|---:|---:|---|
| 0 | 纯标量 | — | 1.60 tok/s | 基线 |
| 1 | Q4_0 点积 AVX2（半字节解包 + FMA） | 1.78 | 3.54 | 2.2×，但没到预期 |
| 2 | 4 行一批的 Q4 kernel（共享 x 加载） | — | 3.33 | **更慢**：瓶颈不在每行簿记 |
| 3 | 解包改成 `cvtepu8_epi32`（少两条 shuffle） | 1.90 | 3.82 | 小幅 +7% |
| 4 | **Q8_0 点积也上 AVX2** | 3.75 | **5.43** | 关键一步 |

第 4 步为什么是拐点：`tie_word_embeddings=true` 时输出层就是 embed，而 embed 是 **q8_0**
—— 每 token 都要做 151936×896 的 q8 点积，之前它一直是标量。把它向量化，等于把最大的一块
矩阵乘从标量换成 8 路并行。

最终（真实 0.5B，4 线程）：

```json
{"prefill_tokens": 1, "prefill_ms": 305.76, "decode_tokens": 8, "decode_ms": 1471.99,
 "tok_per_sec": 5.43, "threads": 4}
```

**1.60 → 5.43 tok/s（3.4×）**，同一条命令、同一份权重，只改了内核。

线程扩展性（decode，8 token）：

| 线程 | tok/s |
|---:|---:|
| 1 | 3.75 |
| 2 | 2.76（旧版标量，仅作参考） |
| 4 | 5.43 |

4 线程只有 1.45× 加速，说明已经接近内存带宽上限（每 token 要读 0.36 GB 权重）。

### 3.0 测量纪律（踩过）

本页早期的数字里有几个是**在后台跑着发布脚本/下载任务时测的**，偏慢 2~3 倍：

| 场景 | decode |
|---|---:|
| 空载 | **12.8 tok/s** |
| 同时跑 GitCode 推送 + 下载 | 4.9 tok/s |

所以下面所有对比数据都是**同一台机器、连续测量、同一份权重、同一条命令**得到的。
如果你的数字和这里差很多，先确认机器是不是在干别的活。

### 3.2 批量 prefill（v0.6）：32 token 从 20.8 s 降到 3.3 s

原来 prefill 是一个 token 一个 token 过：**每个 token 都把 0.36 GB 权重读一遍**。
改成一次算 T 个 token（权重按行解包一次，服务 T 个 token）：

```json
{"prefill_tokens": 32, "prefill_ms": 3315.08, "decode_tokens": 16, "decode_ms": 3273.53,
 "tok_per_sec": 4.89, "threads": 4}
```

| 版本 | prefill 32 token | 折合 |
|---|---:|---:|
| 逐 token + AVX2 | 20784 ms | 650 ms/token |
| 逐 token（v6 bench） | 20784 ms | 650 ms/token |
| 批量（T=32，**但 dot 还是标量**） | 14198 ms | 444 ms/token |
| 批量 + AVX2 的 `dot_f32` | **3315 ms** | **104 ms/token** |
| 批量 + 融合 kernel（v0.8） | **1245 ms** | **39 ms/token** |

注意中间那行：只做批量化、内层仍用标量点积时，只快了 1.5×；
直到把 `dot_f32` 也换成 AVX2，才拿到 6.3×。**批量化省的是权重带宽，SIMD 省的是算力，两者缺一不可。**

### 3.2.1 融合 kernel（v0.8）：再把 3.3 s 砍到 1.25 s

v0.6 的批量实现是"先把整行 896 个权重 dequant 成 float 存进 rowbuf，再对 T 个 token 各做一次
`dot_f32`"。v0.8 改成**每个 32 权重 block 解包一次就直接服务 T 个 token，中间不落内存**：

```
for each weight row:
  for each block of 32 weights:
      w0..w3 = 从 16 字节半字节解包成 4×float8（寄存器里）
      for t in 0..T-1:  acc[t] = fma(w·, x[t], acc[t]) * d
```

| 版本 | prefill 32 token | 折合 |
|---|---:|---:|
| 顺序 + AVX2（v0.6 前） | 2701 ms | 84 ms/token |
| rowbuf 批量（v0.6） | 3315 ms* | 104 ms/token* |
| **融合批量（v0.8）** | **1245 ms** | **39 ms/token** |

\* v0.6 那个数是在有后台负载时测的；同条件重测约 2700 ms。这也是为什么 §3.0 要单独讲测量纪律。

数值一致性：融合 kernel vs 顺序实现 `max|diff| = 6.5e-05`，argmax 一致。

### 3.2.1b 再抠 11%：8 行 kernel + 合并派发（v0.9.1）

两处改动，都不改数值语义：

1. **单 token GEMV 从 4 行一批改成 8 行一批**：x 的 4 个向量被 8 个输出行共享，寄存器压力仍然可控。
2. **合并并行派发**：q/k/v 三次 GEMV 合成一次 `parallel_for`，gate/up 也合成一次。
   decode 每层原本 6 次派发（每次都有唤醒 + 屏障，几十 us），现在 2 次 —— 24 层省下的就是毫秒级。

| 版本 | decode |
|---|---:|
| v0.8（批量 + 融合 kernel） | 12.6 tok/s |
| **v0.9.1（8 行 + 合并派发）** | **14.0~14.1 tok/s** |

prefill 基本不变（1206~1335 ms，噪声内）—— 因为 prefill 走的是批量路径，本来就只有 2 次派发。

### 3.2.2 单次测量不可信：改用中位数（v0.10 dev.2）

同一份二进制、同一台机器，连续 5 次的 decode 是 **13.09 / 13.47 / 13.63** tok/s（min/median/max），
而之前贴的是"某一次跑到 14.1"。差 5% —— 这就是为什么现在 CLI 提供：

```bash
./omni_cli bench-median qwen05.omniex 32 32 5
{"prefill_tokens": 32, "decode_tokens": 32, "repeat": 5,
 "prefill_ms_min": 1170.3, "prefill_ms_median": 1205.0,
 "tok_per_sec_min": 13.09, "tok_per_sec_median": 13.47, "tok_per_sec_max": 13.63, "threads": 4}
```

**以后所有对外数字都取中位数**，单次最优值不再出现在文档里。

再补两个"做了但没采纳"的负结果，免得后人重踩：

| 尝试 | 实测 | 结论 |
|---|---|---|
| 8 行 kernel 内 `_mm_prefetch` 提前 4 个 block | 13.5~14.1（对照 14.0~14.1） | 无收益，回滚 |
| 算第 l 层时预取第 l+1 层 `ffn_gate` | **13.0~13.2**（变慢） | `madvise(WILLNEED)` 挤掉当前层缓存，回滚 |
| embed 改 q4_0（351 → 283 MB） | 13.8~14.1（无提升），且答错"量化"定义 | 不采纳：解包开销吃掉带宽收益 |

### 3.2.3 批大小扫（32 token prefill，OMNI_BATCH）

128 token prefill，**3 次中位数**（v0.10 dev.5 重测，空载）：

| batch | prefill 中位数 | 每 token | 走的路径 |
|---:|---:|---:|---|
| 4 | 5265 ms | 41.1 ms | 融合 kernel（T≤8） |
| **8** | **4219 ms** | **33.0 ms** | 融合 kernel |
| 16 | 5270 ms | 41.2 ms | 通用路径（rowbuf + dot_f32） |
| 32 | 4822 ms | 37.7 ms | 通用路径 |

**结论：默认值从 32 改成 8。** 融合 kernel 只覆盖 T≤8，超过就掉到通用路径；
batch=8 比 batch=32 快 **12%**（33.0 vs 37.7 ms/token）。这个结论是量出来的，不是拍脑袋。

在 8~64 之间差异都在 ±15%（内存带宽已经饱和）。**默认值有三处不同的数，必须说清楚谁是谁**：
引擎 `batch_cap_` 默认按架构分（`__aarch64__` 64 / x86 **8**），`omni_cli` 会用
`OMNI_BATCH` 把默认覆盖成 **64**，上面那张表量的是 **8 vs 16 vs 32**。
原文写的"默认取 32"是当时的临时值，早就不成立了。批大小真正的约束是内存：
激活缓冲按 `kBatchAlloc=128` 一次性分配，`set_batch_cap()` 只能在这个上限内调 ——
**v0.8 开发时把 batch 设成 128 直接跑飞过**（缓冲按 64 分配、却按 128 写），所以现在有硬上限。

数值一致性（同一份权重、token = 1,2,3，逐 token vs 批量）：

```
$ ./build/test_prefill_parity real.omniex 1 2 3
logits=151936  max|diff|=2.384e-05  argmax batch=2 step=2
PASS: 批量 prefill 与逐 token 一致
```

差 2.4e-05 来自累加顺序（批量版在 `dot_f32` 里按 8 路并行归约），属于预期；
判定是 `max|diff| < 1e-3` 且两侧 argmax 相同。

> 2026-12-03 重跑。原文档写的是 `max|diff| = 7.600e-05  mean = 1.142e-05` +
> `top-5 完全一致 [2, 4, 45899, 16, 31]` —— **该工具只打印 max、不打印 mean/top-5**，
> 所以这两项无法用这条命令复现（top-5 那份是 §4 的 numpy 对比里来的，见下）。
> 现在只留工具真会打印的三个值。`real.omniex` 也重转过（payload 346,206,720 B）。

## 4. 跨语言对齐（修完之后重测）

```
$ python tests/run_all.py
== test_real_model_parity_numpy_vs_cpp
    tokens=[1, 2] max|diff|=2.644e-05 top5=[16, 17, 18, 576, 2585]（期望 [16, 17, 18, 576, 2585]）
    tokens=[1, 2, 3] max|diff|=2.616e-05 top5=[2, 4, 45899, 16, 31]（期望 [2, 4, 45899, 16, 31]）
```

（`converter/omni_ref.py` 的 numpy 前向 vs C++ 引擎，同一份 350,983,040 字节文件；
`omni_cli logits` 也能给出同一批 logits，量级一致）

> 2026-12-03 复测。原文档写 `cpp n=151936 in 11.1s / max|diff| = 9.5e-05 / mean = 1.7e-05`。
> **top-5 与 argmax 一字不变，差值却小了 3.6 倍** —— 这只能是文件变了：现在这份
> `real.omniex` 的 payload 是 346,206,720 B，不是文档里的 346,096,128 B。
> 结论（top-k 一致、argmax 一致）不变，但 `9.5e-05` 已过期，不要再引用。

注意量级：**2.6e-05 比迷你模型上的 5.2e-07 大一个半数量级**，原因是 24 层的注意力累加路径更长、
并且 bias 是 fp32 直接相加。两边的 top-5 token 完全一致，argmax 一致，这才是真正决定输出等价的指标。
所以 `tests/run_all.py` 的阈值设成 1e-4，并在文档里说明"看 top-k 一致性，而不是只看绝对差"。

## 5. 这一轮抓到的两个"只有真跑才暴露"的 bug

1. **RoPE 风格写错**：用的是 GPT-J 的"相邻两维配对"，而 Qwen2/Llama 要的是 rotate_half
   （第 i 维配 i+d/2）。症状：logits 看起来正常、C++ 与 numpy 的 parity 也通过（两边错得一样），
   但整句输出是乱码。→ 修完后加了 `test_rope_matches_hf_rotate_half` 用第三方公式当裁判。
2. **漏掉 q/k/v 的 bias**：Qwen2 的 q/k/v 投影带 bias（Llama 不带），转换器早期把它当"未映射张量"跳过。
   症状：模型能跑、输出是"另一种语言的乱码"，比上一个更隐蔽。→ `convert.py` 现在把 bias 映射成
   `blk.N.attn_{q,k,v}.bias`（fp32），引擎在投影后相加。

**教训**：parity 测试只能证明"两边一致"，不能证明"语义正确"。必须有一条**真文本输出**的验收线。

## 6. 当时还没做、现在已完成的（保留原文，标注状态）

- ~~SIMD 内核（NEON / AVX2）→ 目标 5 tok/s @ 4 线程~~ ✅ **已完成**：
  AVX2 在 v0.4、NEON 在 v0.7 补上，手机（SM8550）**12.12 tok/s** 中位数（峰值 15.87；**真机历史值，无原始底稿，未重测**，
  **真机历史值，本次无设备未重测**）—— 目标是 5 tok/s，实际超出 2.4 倍。
  桌面 8 线程 **2026-12-03 实测 21.8~22.0 tok/s / prefill 21.7~22.8 ms/token**
  （原文档写 14.4~15.0 tok/s，已按实测替换）。
  与真标量构建（不带 `-mavx2`，单线程 **1.61 tok/s / 534 ms/token**）相比是 **13.5×**
  —— 这个倍数是**线程 × SIMD 的合计**（1→8 线程 + 标量→AVX2），**不是纯 SIMD 加速比**，
  原文档的 "4.1× / 5.1×" 用的是另一条测不出来的标量基线（3.63 tok/s / 165 ms/token）。
- ~~prefill 批量化~~ ✅ **已完成**：融合多 token kernel（T≤8），
  32 token prefill 从 1205 ms 降到 778~806 ms（v0.8 当时的对照值）。
- ~~手机端数字~~ ✅ **已有**：见 `docs/benchmark.md` §3 / §3.2b。

仍然没做的：

- iOS / 桌面 GUI（只有 CLI）
- 通用 IR（现在是固定拓扑 Qwen2 执行器）
- Vulkan 真实 GPU 吞吐（本机无 GPU，路径已实现并有单测，缺口是"真机数字"）
