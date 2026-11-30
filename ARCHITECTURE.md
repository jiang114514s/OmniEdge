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
| G2 | 冷启动不“加载模型”：`mmap` 直接映射，RSS 增量 ≈ 模型文件大小（无 copy） | `/proc/self/status` 的 VmRSS 对比 |
| G3 | 同一份 `.omniex` 被 Android 与 Colab 同时加载，同一输入 token 得到同一 logits（误差 < 1e-4） | `core_engine/tests/test_forward.cpp` + `tests/run_all.py -k parity`（见 `docs/parity.md`） |
| G4 | 续训不经过“反量化整模型再存回”的往返：量化算子参与前向，反传走 STE | `desktop_train/train_omni.py` 的 `QuantLinear` |
| G5 | 训练 loss 曲线平滑（相邻步相对抖动 < 3%），可视化接近直线 | `loss_scheduler.assert_smoothness` |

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

关键点：**L1 是唯一实现数值语义的地方**。Python 侧的 `QuantLinear` 不是“另写一遍”，它是对 L1 行为的镜像实现（每行注释都标注了对应的 C++ 文件与行号），并由 `test_forward` + `converter/omni_ref.py` 做跨语言比对（详见 `docs/parity.md`）。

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
│ TENSOR DIRECTORY (n_tensors × 64 B)       │  name[48] dtype n_elem offset nbytes
│                                           │  group_size / scale_dtype / role
├───────────────────────────────────────────┤
│ PAYLOAD (只读, 每张量 64 B 对齐)           │  Q4_0 block: {fp16 d, uint8 qs[16]}
└───────────────────────────────────────────┘
```

**为什么张量目录是独立段？** 因为移动端只想 mmap payload，不想解析 JSON。目录里已有 `offset/nbytes`，运行时可以只把需要的张量页映射进来（配合 `madvise(MADV_WILLNEED)` 预取前几层）。

**为什么 tokenizer 放进 META 而不是单独文件？** 分发时只需要一个文件；但 META 不参与 mmap 热路径，运行时解析一次即丢弃。

### 3.2 量化视图（quantized view）

每个权重张量在目录里有 `role` 字段：

| role | 含义 | 默认精度 |
|---|---|---|
| `attn.qkv` / `attn.o` | 注意力投影 | Q4_0, group=32 |
| `ffn.gate` / `ffn.up` / `ffn.down` | FFN | Q4_0, group=32 |
| `embed` / `lm_head` | 词嵌入 / 输出头 | **Q6_K 或 fp16**（0.5B 里这两块对质量最敏感） |
| `norm` | RMSNorm 权重 | fp32（体积极小，别省） |
| `rope` | 预计算 cos/sin 表 | fp32 |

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
2. **reduce 顺序**：点积按 32 元素分块累加到 `float` 累加器，禁止编译器重排（`-ffp-contract=off`，NEON 用 `vaddvq_f32`）。顺序一致 = 结果一致 = 可复现。
3. **rope 表生成**：同一份 `theta=1e6`、同一份 `inv_freq` 计算，避免“训练用 fp32、推理用 fp16 表”导致的长度外推崩坏。
4. **special token 处理**：BOS/EOS/pad 的 id 与 mask 语义完全一致。

---

## 5. 极速推理的四条硬优化

### 5.1 大核绑定（`cpu_affinity.cpp`）

```
读取 /sys/devices/system/cpu/cpuN/cpufreq/cpuinfo_max_freq
        │
        ├─ 取频率最高的 K 个核心（K = min(4, 物理核数-1)）
        ├─ 保留 1 个小核给 UI/音频线程，避免抢占
        └─ pthread_setaffinity_np(worker_i, {big_core[i % K]})
```

Android 上 `sched_setaffinity` 对普通 App 可用（不需要 root），但**不要动 governor** —— 那需要 root，且会被厂商省电策略回滚。

### 5.2 mmap 零拷贝（`omni_jni.cpp: omni_load`）

- `open(O_RDONLY)` + `mmap(NULL, size, PROT_READ, MAP_SHARED | MAP_POPULATE)`
- `MAP_POPULATE` 只在“文件已在 page cache”时才快；冷启动用 `madvise(MADV_WILLNEED)` 分段预取，避免一次性卡住主线程。
- 张量指针 = `base + entry.offset`，**没有任何 memcpy**。RSS 增长取决于实际触碰的页（分层按需）。

### 5.3 KV Cache 分页（`omni_kv_cache.cpp`）

```
逻辑:   layer L, head H, pos P  →  page = P / PAGE_TOKENS (128), slot = P % 128
物理:   pages[layer][head] = vector<Page*>   // 按需分配, 8 KB 一页起
预填:   prefill 时一次性 reserve(ceil(prompt_len/PAGE_TOKENS) + 2)
复用:   多轮对话命中 prefix 的页直接保留, 只 append 新页
```

TTFT 的瓶颈从来不是矩阵乘，而是 **prefill 时的内存分配 + 首次触碰缺页**。预分配 + 页复用把这部分从 `O(上下文长度)` 降到 `O(新增 token)`。

### 5.4 无分配热路径（`omni_graph.cpp`）

decode 一步的所有临时张量都来自预分配的 arena（按最大 hidden 计算 + 对齐 padding）。`malloc` 在热路径里出现一次就是一次 3~15 µs 的抖动。

---

## 6. 数据流：一次完整请求

```
[Kotlin] OmniEngine.generate(prompt, maxTokens = 128)
   │  ① 编码 prompt（tokenizer 在 META 里，首次解析后缓存）
   ▼
[JNI]    nativeGenerate(handle, ids[], n, params)
   │  ② 重置/复用 KV 页 → ③ prefill（分块 256，多线程）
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

- `teacher` = 学生权重的 **EMA**（`θ_t = β·θ_t + (1-β)·θ`，β=0.999）。
  EMA 权重天然低方差，作为锚点可以压制单 batch 的标签噪声。
- `w_kl` 从 0 线性升到目标值（`kl_ramp` 步）：前期让模型先学任务，后期再对齐平滑目标。
- `MSE` 项在 logits 空间做正则，等价于对“过度自信”施加惩罚 —— softmax 的 logit 尺度越小，单样本梯度越温和，spike 越难发生。

### 7.2 三件套：调度、裁剪、上报

| 环节 | 实现 | 位置 |
|---|---|---|
| LR：Warmup(200 step, linear) → Cosine(到 5% 峰值) | 手写 lambda，`step` 取 **optimizer step** 而非 micro-batch | `loss_scheduler.py: WarmupCosineSchedule` |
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

```
step 240 loss 2.1427 ema 2.1892 gnorm 0.736 lr 1.00e-04
steps=240  loss 4.9077 -> 2.1892 | 单调占比 94.1% | 尖峰 0 | 斜率 -1.36e-02/step
R^2 0.9641 | 相对步长 3.46e-03
```

两个反直觉的实测结论，写下来省得后来人重踩：

1. **同样的配置跑 120 步会被判据打回**（单调占比 89.9%，差 0.1%）。不是判据太严，
   是 120 步里 EMA(0.9) 的滞后占比太大。加到 240 步后 94.1% —— 说明"曲线直不直"与步数有关，
   短程训练不该拿这条判据卡。
2. **梯度范数全程 0.68~0.75，从未触发 max_norm=1.0**。也就是说这个玩具任务上裁剪是"安全网"而非"手段"；
   真正需要裁剪的场景是长序列 + 稀疏标注，那时 gnorm 会出现 >10 的尖峰（届时看日志里的 pre-clip 值）。

![实测曲线](../docs/assets/selftest_loss.png)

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
| 权重 | ≈ 380 MB | 0.5B × 4.25 bit/权重（含 scale） |
| KV (4k ctx, fp16, GQA 2 kv heads) | ≈ 96 MB | 24 层 × 2 head × 4096 × 128 dim × 2 B |
| 激活 arena | ≈ 24 MB | max(hidden=896, ffn=4864) × 4 B × 对齐系数 |
| tokenizer + 杂项 | ≈ 8 MB | |
| **合计常驻** | **≈ 510 MB** | 8 GB 手机毫无压力 |

线程：`n_threads = min(4, big_cores)`（矩阵乘）+ 1（采样/IO）。核数超过 6 之后 Q4 点积是内存带宽瓶颈，再加线程收益递减（见 `docs/benchmark.md` 的扩展性表）。

---

## 9. 失败模式与应对（提前写下来，省得半夜 debug）

| 症状 | 根因 | 应对 |
|---|---|---|
| 首 token 输出乱码 | rope 表用 fp16 生成 / chat template 没套 | `verify_omniex.py --check-rope`；模板从 META 读，不硬编码 |
| 解码速度骤降 | 线程被调度到小核 / 热降频 | 日志打印每线程 CPU id；`cpu_affinity` 打印实际绑定结果 |
| 长上下文 OOM | KV 页没复用，每轮重新分配 | `kv_cache.reset(keep_prefix=True)` |
| 训练 loss 前期爆炸 | warmup 太短 / lr 太大 | `--warmup-steps 200 --lr 2e-4`，看 `grad_norm` 曲线 |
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
