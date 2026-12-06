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
| **G1 现状** | decode **达标**（SM8550 上 3~4 线程 **12.12 tok/s** 中位数，峰值 15.87 —— 真机历史值，**本次审计无设备，未重测**）；**TTFT 未达标**：32 token prompt 的 prefill 实测 **3533 ms**（v0.7 时代，NEON 之前，同样**未重测**）。桌面 8 线程 **2026-12-03 实测 21.7~22.8 ms/token**（32 token 一次 prefill 693~731 ms，即 24 token 约 521~547 ms；原文档的 778~806 ms/24 tok 已偏慢约 45%，按实测替换）。手机上要用同一份新代码重量才能更新真机那两栏 | `docs/benchmark.md` §3.2 / §3.3 |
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
        └─ sched_setaffinity(0, {big_core[i % N]})   ← 绑"当前线程"，不是 pthread_setaffinity_np

实现位置：`core_engine/src/omni_affinity.cpp`（`detect_topology` / `select_performance_cores` /
`select_big_by_cpu_part` / `bind_current_thread`，**真正做决策和绑定的地方**）、
`core_engine/src/omni_thread_pool.cpp`（worker 绑定 + `sched_getcpu` 采样）、
`android_app/app/src/main/cpp/cpu_affinity.cpp`（**只把拓扑拼成字符串给 UI**，不做决策）。
```

> 上面最后一行原来写的是 `pthread_setaffinity_np(worker_i, {big_core[i % N]})`：**代码里没有这个调用**。
> worker 里调的是 `bind_current_thread(core)`，实现是 `sched_setaffinity(0, sizeof(set), &set)`
> （`core_engine/src/omni_affinity.cpp`，绑 pid 0 = 当前线程）。对"绑自己这个线程"两者等价，
> 但写成 pthread 版本会让人以为存在一个按 tid 远控别的线程的接口 —— 现实中**没有**那个接口，
> `README.md` §1 早就是这么写的，本节原来没跟上。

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

### 7.4 实测（CPU，torch 2.15.0+cpu，600 步留出集泛化消融）

**这一节最早的数字是"终端输出抄进文档"（无产物）；后来改成 240 步单训练集实验（有产物）；
当前 `--selftest` 跑的是留出集泛化消融** —— 下面只用当前代码实跑出来的数
（2026-12-03，`--selftest` 默认配置 seed=0；**每次跑有小幅波动**，以 `runs/selftest/report.json` 为准）：

任务：10 类高斯原型，dim=32 / hidden=64，训练 2048 / 干净留出 1536 样本，
**15% 翻转标签只加在训练集上**；600 步、batch 32、lr=2e-3、warmup 40、kl_ramp 40，每 10 步在全量上算 CE。
train 与 holdout 两套指标都列，因为"train 变平"和"泛化变好"不是同一件事：

| 组 | 训练 CE 终点 | 留出 CE 终点 | 留出降幅 | 留出尾段斜率 | 单步最大跌幅 | 判定 |
|---|---:|---:|---:|---:|---:|---|
| A 裸 CE | **0.8892**（低于噪声下界 1.1868，低 0.298） | 0.9701 | −59.1% | **+2.81e-05**（转正） | 21.3% | ❌ fail |
| B + 调度/裁剪 | 1.0353 | **0.9105** | **−61.6%** | −1.08e-04（R² 0.853） | 14.2% | ✅ pass |
| C + KL(EMA teacher)+MSE | 1.0575 | 0.9494 | −59.9% | **−2.23e-04**（R² 0.914） | 13.8% | ✅ pass |

三个必须说清楚的结论（都能从 report.json 直接核对）：

1. **A 的训练 CE 最低（0.8892），但这恰恰是它 fail 的原因**：训练标签被翻错 15%，
   该任务上训练集能达到的最低 CE 是 1.1868 nats，A 跑到 0.8892 = 把错标也背下来了；
   留出 CE 末段斜率**转正（+2.81e-05）**、单步最大跌幅占总降幅 21.3%（断崖），判 fail。
2. **B/C 都 pass，但赢的项不同**：留出终点最好的是 B（0.9105 < 0.9494），
   尾段最陡+最稳的是 C（−2.23e-04，R² 0.914）。所以"哪个组更好"取决于问"最后准不准"还是
   "末段还在不在降" —— 两个都写下来，不挑对自己有利的那个。
3. **单调占比只有 C 的留出曲线（96.7%）能过 `assert_smoothness` 的 0.90 门槛**
   （A 60.0% / B 86.7%）。所以 `--selftest` 不套线上阈值，只主张"整体略抬高、下降依然明显、
   不再是断崖"，阈值是给真实训练标定的。

> 历史痕迹（保留但已失效）：早先版本这一节是
> `A 0.118 / B 0.604 / C 0.837；抖动 1.07e-02 → 8.21e-03 → 7.03e-03；单调 94.1% / 89.1% / 89.5%；
> R² 0.9267 / 0.9394 / 0.9505`（240 步、单训练集、只报 train loss）。当前 `--selftest` **不再产出**
> 这些数 —— 换实验是因为旧表把 train loss 当成绩，而那个任务上 train loss 越低越说明在记噪声。
> 再往前那版 `loss 4.9077 → 2.1892 / R² 0.9641 / gnorm 0.68~0.75`（lr=1e-4）既无产物也无命令，早已删除。

![实测曲线](docs/assets/selftest_loss.png)

> 上面这张图是**旧版 240 步实验**的产物，与本节表格不同源。`tools/make_assets.py` 只生成
> `lr_schedule.png` / `smoothness_judge.png`，并把 `runs/selftest/selftest_loss.png` 拷进 `docs/assets/`；
> 当前 `--selftest` 画的是三联图（留出主曲线 / train+噪声下界 / 泛化间隙）。要更新只能重跑
> `--selftest` 再拷 —— **图待重生成（未完成项）**。

可视化时同时画出（当前版本）：
1. holdout CE（主曲线，对外展示的那条）
2. train CE（背景线）+ 训练标签噪声下界（虚线）
3. train − holdout 间隙（间隙变大 = train 多学的那部分没换来泛化）
4. holdout 末段放大 + 线性拟合（回答"最后还在不在降"）

---

## 8. 内存与线程预算（Qwen2.5-0.5B, Q4_0）

| 项 | 估算 | 说明 |
|---|---|---|
| 权重 | **351.0 MB（实测文件大小 350,983,040 B）** | 290 张量：FFN/attn 走 Q4_0(18 B/32，168 张量 / 201.3 MB)，embed+lm_head 走 Q8_0(34 B/32，1 张量 / 144.6 MB)，norm 与 q/k/v bias 走 fp32（121 张量 / 0.3 MB），payload 合计 346.2 MB（`verify_omniex.py` 实测 `payload_bytes 346206720`、`payload_ratio 0.9864`） |
| KV (4k ctx, fp32, GQA 2 kv heads) | ≈ **104 MB** | 页数 = (4096/128 + 1) × 24 层 = 792 页；每页 128 tok × (2 head × 64 dim) × 4 B × 2(k,v) = 131,072 B → **103.8 MB**（每层多留 1 页，所以比"24×2×4096×64×4×2 = 100.7 MB"略大） |
| 激活缓冲（预分配 vector） | ≈ **8.8 MB** | 批量缓冲按 `kBatchAlloc=128` 一次分配：6 条 896 宽（`bx_/bxn_/bq_/battn_/bproj_/bffn_`）+ 2 条 128 宽（`bk_/bv_`）+ 2 条 4864 宽（`bg_/bu_`）= 6×114,688 + 2×16,384 + 2×622,592 = **1,966,080 float = 7.86 MB**；再加 `logits_`(151,936) 0.61 MB、`scores_`(4096×14) 0.23 MB、其余单 token 缓冲 ≈0.05 MB。原表写"≈5 MB，按 kBatchAlloc=128 × max(hidden,ffn) × 4 B 计"—— 那个算式只有 2.5 MB，与结论也对不上；也不是 `Arena`（Arena 只在单测里用） |
| META + header + 张量目录 | ≈ **4.8 MB** | 非 payload 部分实测 350,983,040 − 346,206,720 = 4,776,320 B（含 tokenizer.json，运行时解析一次） |
| **合计常驻** | **≈ 468 MB** | 351.0 + 103.8 + 8.8 + 4.8 = 468.4 MB。原表写 480 MB，但它自己那四行加起来是 464、算式又算错；这里按上面四行的实测/实算值相加。真机上 `vmRSS` 增量**当时没有采集**（设备报告写明"未采集"），334 MB 那个数字是 `file: 334 MB (mmap)` 的文件大小输出（350,983,040 B ÷ 1 MiB = 334.7），不是 RSS。`omni_cli info` 在**有 /proc 的平台**（Linux/Android）打印 `rss before/after`，Windows 上打 `n/a（本平台没有 /proc）` —— **真机 RSS 未验证，等设备复测回填** |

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
