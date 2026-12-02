# OmniEdge 架构设计

本文回答一个问题：**如何让“手机纯 CPU 推理”和“云端续训”使用同一份权重、同一套算子、同一套数值语义。**

> 阅读顺序：第 1 节（目标）→ 第 3 节（格式）→ 第 4 节（共享图）→ 第 7 节（Loss 调度）。
> 只想跑代码的话直接看附录 A 的模块-文件对照表。

---

## 1. 设计目标（以及明确不做的事）

### 目标

| # | 目标 | 验收方式 |
|---|---|---|
| G1 | 0.5B 模型在 4~8 核 ARM 手机上，纯 CPU 解码 ≥ 3 tok/s，TTFT ≤ 600 ms（32 token prompt） | `android_app` 内建 Benchmark，日志打印 |
| **G1 现状** | decode **达标**（SM8550 上 3~4 线程 **12.12 tok/s** 中位数，峰值 15.87）；**TTFT 未达标**：32 token prompt 的 prefill 实测 **3533 ms**（v0.7 时代，NEON 之前）。桌面 8 线程现为 778~806 ms/24 tok，手机上要用同一份新代码重量才能更新这个数 —— 旧数字不改，标清楚状态 | `docs/benchmark.md` §3.2 / §3.3 |
| G2 | 冷启动不“加载模型”：`mmap` 直接映射，RSS 增量 ≈ 模型文件大小（无 copy） | `/proc/self/status` 的 VmRSS 对比 |
| G3 | 同一份 `.omniex` 被 Android 与 Colab 同时加载，同一输入 token 得到同一 logits（误差 < 1e-4） | `core_engine/tests/test_forward.cpp` + `tests/run_all.py -k parity`（见 `docs/parity.md`） |
| G4 | 续训不经过“反量化整模型再存回”的往返：量化算子参与前向，反传走 STE | `desktop_train/train_omni.py` 的 `QuantLinear` |
| G5 | 训练 loss 曲线平滑，可视化接近直线 | `loss_scheduler.assert_smoothness`：`monotone_ratio ≥ 0.90`、`spike_count == 0`、`relative_step ≤ 5e-2`、`r2 ≥ 0.90`（**阈值是 5%，不是 3%** —— 原表写 3% 与代码不符） |

### 非目标（第一版故意不做）

- 不做 GPU/CUDA 内核 —— 目标设备是“没有独显”的开发机和手机。
- 不做完整的图编译器（v0.1 用固定拓扑的 Qwen2 执行器，v0.2 再上 IR）。
- 不追求 1-bit / 2-bit 极限压缩 —— 4-bit 是“体积-质量”的当前甜点，先把这个甜点做到极致。

---

## 2. 三层职责划分

```
┌──────────────────────────────────────────────────────────────────────┐
│  L3 应用层   android_app (Kotlin)          desktop_train (Python)     │
│              输入框 + RUN 按钮              手写循环 + Loss 调度器      │
├──────────────────────────────────────────────────────────────────────┤
│  L2 运行时   OmniEngine (JNI)              OmniTrainer (PyTorch)      │
│              会话 / KV 页管理 / 采样        梯度 / STE / EMA / 裁剪    │
├──────────────────────────────────────────────────────────────────────┤
│  L1 引擎     core_engine (C++17)                                      │
│              Q4_0 点积内核 · 大核线程池 · KV Cache 分页 · 张量视图       │
├──────────────────────────────────────────────────────────────────────┤
│  L0 格式     .omniex 权重容器（header + tensor directory + payload）    │
└──────────────────────────────────────────────────────────────────────┘
```

关键点：**L1 是唯一实现数值语义的地方**。Python 侧的 `QuantLinear` 不是“另写一遍”，它是对 L1 行为的镜像实现（注释里标了对应的 C++ 函数名，例如 `omni_ops.cpp: quantize_row_q4_0`；**没有写行号** —— 行号会随改动失效），并由 `test_forward` + `converter/omni_ref.py` 做跨语言比对（详见 `docs/parity.md`）。

---

## 3. `.omniex` 格式：描述计算图，而不是描述某个 runtime 的内存布局

### 3.1 三段式布局

```
offset 0
┌───────────────────────────────────────────┐
│ HEADER (256 B, 小端, 64 B 对齐)            │  magic "OMNIEX\0\1"
│  - version / flags / n_tensors            │
│  - arch_id (1 = qwen2)                    │
│  - hidden / n_layer / n_head / n_kv_head  │
├───────────────────────────────────────────┤
│ META (UTF-8 JSON, 长度在 header 里)        │  tokenizer.json / chat_template
│                                           │  量化策略 / rope theta / 词表
├───────────────────────────────────────────┤
│ TENSOR DIRECTORY (n_tensors × 64 B)       │  name[28] dtype n_elem offset nbytes
│                                           │  group_size / role（**没有 scale_dtype 字段**）
├───────────────────────────────────────────┤
│ PAYLOAD (只读, 每张量 64 B 对齐)           │  Q4_0 block: {fp16 d, uint8 qs[16]}
└───────────────────────────────────────────┘
```

**为什么张量目录是独立段？** 因为移动端只想 mmap payload，不想解析 JSON；目录里已有 `offset/nbytes`。

> 原文还写了"运行时可以只把需要的张量页映射进来" —— **这项没实现**：
> `OmniFile::open` 就是对整个文件一次 `mmap`，然后按 tensor 做
> `madvise(MADV_WILLNEED)` 提示预读。按张量映射需要拆成多个 mapping，
> 没做就是没做，不写在卖点里。

**为什么 tokenizer 放进 META 而不是单独文件？** 分发时只需要一个文件；但 META 不参与 mmap 热路径，运行时解析一次即丢弃。

### 3.2 量化视图（quantized view）

每个权重张量在目录里有 `role` 字段：

| role | 含义 | 默认精度 |
|---|---|---|
| `attn.qkv` / `attn.o` | 注意力投影 | Q4_0, group=32 |
| `ffn.gate` / `ffn.up` / `ffn.down` | FFN | Q4_0, group=32 |
| `embed` / `lm_head` | 词嵌入 / 输出头 | **Q8_0**（0.5B 里这两块对质量最敏感；`DType` 只有 F32/F16/Q4_0/Q8_0，**没有 Q6_K**） |
| `norm` | RMSNorm 权重 | fp32（体积极小，别省） |

> 早先这张表里写过 `Q6_K` 和 `rope`（预计算 cos/sin 表）两行 —— 代码里都不存在：
> `enum class DType { F32, F16, Q4_0, Q8_0 }` 没有 Q6_K，RoPE 是运行时按 fp32 现算、不落表。
> 写成"支持"就是假的，已删。

这张表就是“降智”与“体积”之间的唯一旋钮，写在 `converter/OMNIEX_SPEC.md` 里可以按模型覆盖。

### 3.3 训练侧怎么用同一份文件

`.omniex` 是**只读推理视图**。训练需要可写参数，所以：

```
.omniex (Q4, 只读, mmap)
   │  dequant_block()  ← 与 C++ 逐位一致
   ▼
fp32 shadow weights (可写, 训练用)  ── optimizer states (sidecar, 不进 .omniex)
   │  quantize_block() ← 显式调用, 记录 STE 的 rounding error
   ▼
Q4 forward (数值等同推理端)
```

v0.1 采用 shadow fp32（0.5B ≈ 2 GB，Colab CPU 也扛得住）。
v0.4 目标是 **in-place 训练**：直接对 Q4 block 的 `d`（scale）做可学习参数，量化点本身作为参数更新 —— 那时才真正“打破推理与训练的壁垒”。

---

## 4. 打破推理/训练壁垒：共享计算图

```
                    ┌──────────────────────────────┐
                    │      OmniGraph (逻辑拓扑)      │
                    │  embed → [RMSNorm → Attn →    │
                    │           +res → RMSNorm →    │
                    │           SwiGLU → +res] × N  │
                    │        → RMSNorm → lm_head    │
                    └───────────┬──────────────────┘
                                │
        ┌───────────────────────┴────────────────────────┐
        │                                                │
┌───────▼─────────┐                            ┌─────────▼──────────┐
│  C++ 执行器      │                            │  PyTorch 执行器     │
│  omni_graph.cpp │                            │  train_omni.py     │
│                 │                            │                    │
│ · 静态内存池     │  ← 同一套 block 布局/量化器 →  │ · autograd         │
│ · 大核线程池     │                            │ · LoRA / STE       │
│ · KV 页表        │                            │ · 自定义 Loss       │
│ · 无分配热路径   │                            │ · EMA teacher      │
└─────────────────┘                            └────────────────────┘
        │                                                │
        └────────────► 同一份 .omniex 权重 ◄──────────────┘
```

**共享的四样东西**（这是“壁垒”的真正含义）：

1. **block 布局**：`{fp16 d; uint8 qs[16]}`，32 个权重一个 block，`q = round(w/d) + 8`，反量化 `w = (q-8)*d`。
2. **reduce 顺序**：点积按 32 元素分块累加到 `float` 累加器，禁止编译器重排（`-ffp-contract=off`，禁 `-ffast-math`）。
   注意 v0.10 起**块内不再是严格顺序**：为了拆掉 `vfmadd` 的延迟链，块内拆成两条部分和、外层 4 条独立链
   （详见 `docs/parity.md` 第 4 条）。同一二进制内仍然逐位可复现，跨微架构差 ~1 ulp。
3. **rope 表生成**：同一份 `theta=1e6`、同一份 `inv_freq` 计算，避免“训练用 fp32、推理用 fp16 表”导致的长度外推崩坏。
4. **special token 处理**：BOS/EOS/pad 的 id 与 mask 语义完全一致。

---

## 5. 极速推理的四条硬优化

### 5.1 大核绑定（`cpu_affinity.cpp`）

```
读取 /sys/devices/system/cpu/cpuN/cpufreq/cpuinfo_max_freq
        │
        ├─ 按"与已纳入最低频落差 ≤15%"聚类得到大核集合（不是"贴最高频的 90% 阈值"，
        │  那会把 SM8550 的 2.803 GHz 三个核判成小核，只剩 cpu7 —— 真机踩过）
        ├─ recommend_threads() = max(1, min(big_cores, 4))：手机上 4 线程最优，5 线程更慢
        └─ pthread_setaffinity_np(worker_i, {big_core[i % N]})

实现位置：`core_engine/src/omni_affinity.cpp`（`detect_topology` / `select_performance_cores` /
`select_big_by_cpu_part` / `bind_current_thread`，**真正做决策和绑定的地方**）、
`core_engine/src/omni_thread_pool.cpp`（worker 绑定 + `sched_getcpu` 采样）、
`android_app/app/src/main/cpp/cpu_affinity.cpp`（**只把拓扑拼成字符串给 UI**，不做决策）。
```

`sched_setaffinity` **不需要 root**（这是内核允许的普通权限），但**不要动 governor** —— 那需要 root，
且会被厂商省电策略回滚。

> 诚实标注：本项目唯一的真机（OnePlus PKG110 / SM8550）当时是 **KernelSU root** 环境，
> 所以"无 root 的普通 App 上绑定同样生效"这句**没有在无 root 设备上验证过**。
> 代码本身只用 `sched_setaffinity`（不写 sysfs），因此不需要额外权限；但结论仍属"应当成立"，未实测。

### 5.2 mmap 零拷贝（`omni_jni.cpp: omni_load`）

- `open(O_RDONLY)` + `mmap(NULL, size, PROT_READ, MAP_SHARED, fd, 0)`
- **不用 `MAP_POPULATE`**：它会在 mmap 时同步预取整份权重，把冷启动主线程直接卡住几秒；
  实际做法是映射后按 tensor 调 `madvise(MADV_WILLNEED)`，让内核异步预读。
- 张量指针 = `base + entry.offset`，**没有任何 memcpy**。RSS 增长取决于实际触碰的页（分层按需）。

### 5.3 KV Cache 分页（`omni_kv_cache.cpp`）

```
逻辑:   pos P → page_idx = P / kPageTokens(128), slot = P % kPageTokens
物理:   table_[layer][page_idx] -> Page*，页池 = 每层页数 × 层数（一次分配好，decode 时不 malloc）
        页内容 = k/v 各 128 token × (n_kv_head × head_dim) 个 float
                 0.5B 上是 128 × 128 × 4 B × 2(k,v) = 128 KB/页
复用:   reset(keep_tokens) 直接保留 keep_tokens/128 页，只对新 token 分配/写入
```

**页管理那部分是 `O(新增 token)`，但整体 TTFT 不是。** `omni_cli session` 实测（真实 0.5B，8 线程，每次新增 32 token）：

| 历史长度 | 增量 prefill | 每新 token |
|---:|---:|---:|
| 64 | 1081 ms | 33.8 ms |
| 256 | 1275 ms | 39.8 ms |
| 512 | 1529 ms | 47.8 ms |
| 1024 | 2146 ms | **67.1 ms** |

前缀复用确实省了 22×（1024 历史冷跑 48325 ms vs 增量 2146 ms），但**每新 token 耗时仍随历史增长**
（全注意力本身是 `O(历史)`）。原来这里写"降到 O(新增 token)"是把"页分配"的性质套到了整条路径上，已改正。

### 5.4 无分配热路径（`omni_graph.cpp`）

decode 一步的所有临时张量都来自 `load()` 时**预分配的 `std::vector` 缓冲**（`xn_`/`ys`/`bx_`/…，
按 hidden 与 ffn 一次算够），热路径里不 `new`。

> 原文写的是"来自预分配的 arena" —— `Arena` 这个类只在单测里用，引擎热路径用的是
> 预分配的 vector 缓冲。效果一样（零分配），但说"arena"不准确，改正。
> 注意 v0.10 的整数点积路径用了 `thread_local` 缓冲，**首次调用会 resize 一次**，
> 之后不再分配 —— 这是"第一次 prefill 略慢、后续稳定"的一个已知原因。

---

## 6. 数据流：一次完整请求

```
[Kotlin] OmniEngine.generate(prompt, maxTokens = 128)
   │  ① 编码 prompt（tokenizer 在 META 里，首次解析后缓存）
   ▼
[JNI]    nativeGenerate(handle, ids[], n, params)
   │  ② 重置/复用 KV 页 → ③ prefill（按 batch_cap 分块：x86=8 / ARM=64，多线程）
   ▼
[C++]    for each block: embed → (norm → qkv → rope → attn → o → +res
   │                      → norm → gate/up → silu*mul → down → +res) × 24
   │  ④ logits → sampler(top-k/top-p/temperature, 固定种子可复现)
   ▼
[JNI]    callback(token_id) → Kotlin StringBuilder
   │  ⑤ 增量 decode：只算新 token，只写一页 KV
   ▼
[UI]     appendText()
```

---

## 7. Loss 平滑收敛：机制、代码、以及它的边界

### 7.1 组合损失

```
L = w_ce  · CE(logits, labels)
  + w_kl  · KL( softmax(logits/T) ‖ softmax(teacher_logits/T) ) · T²
  + w_mse · MSE(logits, teacher_logits)
```

- `teacher` = 学生权重的 **EMA**（`θ_t = β·θ_t + (1-β)·θ`，默认值有两条**不同**的配置，别混：
  **CLI 默认** `--teacher-beta 0.999`、`--ema-beta 0.98`；`--selftest` 内部用
  `teacher_beta=0.99 / ema_beta=0.95`（玩具任务收敛快，滞后再大就看不出差别）。
  EMA 权重天然低方差，作为锚点可以压制单 batch 的标签噪声。
- `w_kl` 从 0 线性升到目标值（`kl_ramp` 步）：前期让模型先学任务，后期再对齐平滑目标。
- `MSE` 项在 logits 空间做正则，等价于对“过度自信”施加惩罚 —— softmax 的 logit 尺度越小，单样本梯度越温和，spike 越难发生。

### 7.2 三件套：调度、裁剪、上报

| 环节 | 实现 | 位置 |
|---|---|---|
| LR：Warmup(linear) → Cosine(退到 `base_lr × min_lr_ratio`) | 手写 lambda，`step` 取 **optimizer step** 而非 micro-batch；默认 `--warmup 100`、`--min-lr-ratio 0.05` | `loss_scheduler.py: WarmupCosineSchedule` |
| 梯度裁剪：global norm，逐参数 scale | `torch.nn.utils.clip_grad_norm_`，但**记录裁剪前后范数**用于诊断 | `train_omni.py: clip_and_log` |
| Loss 上报：EMA(0.98) + 原始值双曲线 | 图上画两条，EMA 那条用来判断趋势 | `loss_scheduler.py: LossEMA` |

### 7.3 “直线下降”到底是什么

严格单调的 loss 曲线在随机优化里不存在（mini-batch 采样就有方差）。所以这里的定义是可测量的：

```
smoothness = mean(|Δema|) / mean(ema)      # 相对下降速率
monotone_ratio = fraction(Δema <= 0)       # EMA 单调步占比
spike_count = count(Δema > +5% * ema)      # 尖峰次数
```

验收阈值（写死在 `assert_smoothness` 里）：`monotone_ratio ≥ 0.9`、`spike_count == 0`、
`relative_step ≤ 5e-2`、`r2 ≥ 0.9`。达不到就说明调度器参数不对（通常是 lr 太大或 kl_ramp 太短），
而不是“算法不行”。

### 7.4 实测（CPU，torch 2.15，240 步玩具 LM）

**这一节的数字以前是"终端里的输出抄进文档"，没有任何留存产物，无法对账。**
v0.11 起 `--selftest` 会把三组消融的结果写进 `runs/selftest/report.json`，下面是其中一次真实记录
（`steps=240, lr=8e-3, warmup=40`；**每次跑有小幅波动**，以文件为准）：

| 组 | 终点 loss | 相对抖动 | 单调占比 | 尖峰 | R² |
|---|---:|---:|---:|---:|---:|
| A 裸 CE | 0.118 | 1.07e-02 | 94.1% | 0 | 0.9267 |
| B + 调度/裁剪 | 0.604 | 8.21e-03 | **89.1%** | 0 | 0.9394 |
| C + KL(EMA teacher) | 0.837 | **7.03e-03** | **89.5%** | 0 | **0.9505** |

三个必须说清楚的结论（都能从 report.json 直接核对）：

1. **B/C 的单调占比（89.1% / 89.5%）其实低于 `assert_smoothness` 的 0.90 门槛。**
   也就是说：这个 240 步 + 15% 噪声的玩具任务，**拿线上判据去卡会 fail**。
   所以 `--selftest` 不套那个阈值，只主张"相对抖动下降 + R² 上升"（`verdict.kl_flatter_than_bare_ce`）。
   谁要把这条判据当真理，先看清楚它是在什么任务上标定的。
2. **A 组终点 loss 最低（0.118）反而说明它过拟合了噪声**：固定 lr 一路冲下去。
   这正是为什么判据看"抖动 + 线性度"，不看"终点 loss 谁低"。
3. 早先文档里写的 `loss 4.9077 → 2.1892 / R² 0.9641 / gnorm 0.68~0.75` 是**另一套配置**（lr=1e-4）
   的终端输出，既没有产物也没有命令记录，已删除 —— 数字不能靠自己抄自己流传。

![实测曲线](docs/assets/selftest_loss.png)

可视化时同时画出：
1. raw loss（灰，点）
2. EMA loss（蓝，粗线）← 对外展示的那条
3. 线性拟合（红虚）← 用来判断“像不像直线”
4. 拟合残差（下方面板）← 残差越小越直

**这就是我们说的“直线下降”：不是篡改数据，而是把方差压到拟合残差肉眼不可见的程度。**

---

## 8. 内存与线程预算（Qwen2.5-0.5B, Q4_0）

| 项 | 估算 | 说明 |
|---|---|---|
| 权重 | **351 MB（实测文件大小）** | 290 张量：FFN/attn 走 Q4_0(18 B/32)，embed/lm_head 走 Q8_0(34 B/32)，norm 走 fp32 |
| KV (4k ctx, fp32, GQA 2 kv heads) | ≈ 100 MB | 24 层 × 2 head × 4096 pos × **64** dim × 4 B × 2(k,v) |
| 激活缓冲（预分配 vector） | ≈ 5 MB | 按 `kBatchAlloc=128` × max(hidden=896, ffn=4864) × 4 B 计（原表写"24 MB / max×4B"，算式本身只有 19 KB，算错了） |
| tokenizer + 杂项 | ≈ 8 MB | |
| **合计常驻** | **≈ 480 MB** | 8 GB 手机毫无压力。真机上 `vmRSS` 增量**当时没有采集**（设备报告里写明"未采集"），334 MB 那个数字是 `file: 334 MB (mmap)` 的文件大小输出，不是 RSS。v0.11 起 `omni_cli info` 会打印 `rss before/after`，等设备复测回填 |

线程：引擎默认 `recommend_threads() = max(1, min(big_cores, 4))`（**没有额外的"+1 采样线程"**，采样在调用线程里做）。
桌面实测 8 逻辑核用满比 4 线程快 12%，所以 `omni_cli` 的默认值改成按平台分（Android 固定 4，其它 `min(8, hardware_concurrency)`）。

---

## 9. 失败模式与应对（提前写下来，省得半夜 debug）

| 症状 | 根因 | 应对 |
|---|---|---|
| 首 token 输出乱码 | RoPE 用错风格（GPT-J vs rotate_half）/ chat template 没套 | `test_rope_matches_hf_rotate_half`（`tests/run_all.py -k rope`）；模板从 META 读，不硬编码 |
| 解码速度骤降 | 线程被调度到小核 / 热降频 | 日志打印每线程 CPU id；`cpu_affinity` 打印实际绑定结果 |
| 长上下文 OOM | KV 页没复用，每轮重新分配 | `kv_cache.reset(keep_tokens)`（保留前 keep_tokens/128 页） |
| 训练 loss 前期爆炸 | warmup 太短 / lr 太大 | `--warmup 200 --lr 2e-4`（注意参数名是 `--warmup`），看 `grad_norm` 曲线 |
| 训练 loss 后期不降 | kl_ramp 太长，学生在追一个还在动的老师 | 缩短 ramp，或先冻结 teacher |

---

## 附录 A：模块-文件对照

| 你在找什么 | 去哪看 |
|---|---|
| 格式二进制布局 | `converter/OMNIEX_SPEC.md` |
| HF → .omniex | `converter/convert.py` |
| Q4_0 点积参考实现 | `core_engine/src/omni_ops.cpp` |
| 大核绑定 | `android_app/app/src/main/cpp/cpu_affinity.cpp` |
| JNI 胶水 / mmap 加载 | `android_app/app/src/main/cpp/omni_jni.cpp` |
| Kotlin 调用与 Benchmark | `android_app/app/src/main/java/com/omniedge/demo/OmniEngine.kt` |
| 训练循环 | `desktop_train/train_omni.py` |
| Loss 调度 / EMA / 平滑判据 | `desktop_train/loss_scheduler.py` |
| 一键跑训练 | `desktop_train/colab_train.ipynb` |
