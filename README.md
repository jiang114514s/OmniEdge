# OmniEdge

> **一个端云一体的推理/训练底座。** 手机纯 CPU 跑 0.5B，笔记本没显卡也能续训，同一份权重、同一套算子、同一条 Loss 曲线。
>
> 仓库镜像：[GitHub](https://github.com/jiang114514s/OmniEdge) · [GitCode](https://gitcode.com/jiang114/OmniEdge)（同一 commit，国内直连）
>
> **访问权限**：公开仓，**不登录也能看全部文件**；写权限只有所有者，外部改代码走 PR 且需合并；
> `main` 禁止强推与删除；仓库内零凭证。细则见 [`SECURITY.md`](SECURITY.md)。

---

## 先说人话：现在的底座到底烂在哪

打开任何一个“本地大模型”教程，你会看到同一套戏法：

```
4-bit 量化 → 权重塞进 mmap → 大模型激活值溢出到内存 → 每次生成重算
→ 首字 8 秒 → 输出 2 token/s → 你开始怀疑人生
```

然后有人告诉你：“8G 显存可以跑 36B。”
技术上没错——把 90% 的层丢到 CPU、把 KV Cache 压成 2-bit、把 experts 按页换入换出。
代价是：**首字延迟以分钟计、上下文一长就疯狂 swap、量化误差叠加到模型开始胡说八道。**
这不是“跑起来了”，这是**用降智换显存**。

更别提格式了：

| 现状 | 后果 |
|---|---|
| GGUF 把 tokenizer / 模板 / 张量全部揉进一个自描述文件 | 改一个 chat template 要重打包整份权重 |
| 量化类型按 tensor 硬编码，没有“算子级”视图 | 移动端 NEON / SVE 只能吃固定的几种 block，换芯片就得重编 |
| 推理格式与训练格式完全脱钩 | 想做增量训练 = 重新导出 = 权重漂移 + 量化误差再叠一层 |
| KV Cache 一维线性增长 | 32k 上下文在手机上直接 OOM，或者退化成逐 token 重算 |

**OmniEdge 的立场很简单：格式应该描述“计算图 + 量化视图”，而不是描述“某个 runtime 的内存布局”。**

---

## 我们干了什么

### 三大卖点

#### 0. CPU + Vulkan 混合（v0.9 新增）

> 这里原来贴了一张 `docs/assets/training_ablation.png`（训练消融图）—— 贴错位置，与 Vulkan 无关；
> 且该图不是任何脚本的产物（`tools/make_assets.py` 只生成 `lr_schedule.png` / `smoothness_judge.png`），
> 图里画的还是旧版 240 步实验。已从本节移除，训练曲线见 §3。

- **大矩阵给 GPU，编排留 CPU**：输出层 151936×896 这种 GEMV 交给 Vulkan，RoPE/softmax/KV 留在 CPU。
- **零拷贝**：`VK_EXT_external_memory_host` 把 mmap 的 `.omniex` 页直接导入 `VkBuffer`，权重一次都不搬。
- **自动标定**：手机 GPU/CPU 吞吐比从 0.3 到 5 都有，固定切分会让弱 GPU 成为瓶颈
  （mock 实测 12.6 → 9.9 tok/s —— **v0.9 历史值，本次未重测**：复核只验到"标定后 mock 与纯 CPU 持平"
  6.66 vs 6.96 tok/s，同窗口相邻两跑）；标定后按实测吞吐分配行数。
- **三级退化，全程不抛异常**：① 支持 `VK_EXT_external_memory_host` → mmap 页直接导入，零拷贝；
  ② 没有该扩展（如 Adreno 740）→ device-local + staging **一次性上传**，推理期仍零拷贝（dev.6 起）；
  ③ 没有 Vulkan / 初始化失败 → 纯 CPU。GPU 半路失败则一次回退并永久禁用。
  三种路径的结果都在 `test_hybrid` 里断言与纯 CPU 一致（`max|diff| < 1e-3`），
  零拷贝与上传两条各有独立断言 —— **不是"推断成立"，是跑过的**。

详见 [`docs/vulkan.md`](docs/vulkan.md)。

#### 1. 极致极速 —— 多核 + mmap + KV Cache 三件套同时开

- **大核绑定**：启动时读 `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq`，
  按"与已纳入最低频落差 ≤15%"聚类出大核，再用 `sched_setaffinity(0, …)` 把每个 worker 钉到对应核
  （**不是 `pthread_setaffinity_np`**；对"绑当前线程"两者等价，代码用的是前者）。
  频率读不到时退到 `/proc/cpuinfo` 的 `CPU part` 兜底；运行时用 `sched_getcpu()` 采样**实际落核**，
  `omni_cli info` 会把"想绑的核"和"实际跑在哪个核"一起打印出来。
- **零拷贝 mmap**：`.omniex` 里每个 tensor 都是 64 字节对齐、按 layer 连续排布，加载器用
  `mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0)` 映射（**不是 `MAP_POPULATE`** ——
  那会在冷启动时同步预取整份权重，手机上直接把首帧拖慢），随后按 tensor 做
  `madvise(MADV_WILLNEED)` 让内核异步预读。所以没有"加载模型"这一步：进程起来就能读。
- **KV Cache 分页 + 复用**：KV 按 **128 token/页**（`kPageTokens = 128`）分页、按需分配、带空闲页池；
  多轮对话 `reset(keep)` 保留前缀页，只对新 token 做 prefill。

  > **这里原来写的是"TTFT 只跟新增 token 数相关，不跟历史长度相关"，这句话是错的，已按实测改正。**
  > `omni_cli session` 实测（真实 0.5B，8 线程，每次新增 32 token）：
  >
  > | 历史长度 | 冷 prefill | 增量 prefill | 每新 token |
  > |---:|---:|---:|---:|
  > | 64 | 2153 ms | 1081 ms | 33.8 ms |
  > | 256 | 8656 ms | 1275 ms | 39.8 ms |
  > | 512 | 19580 ms | 1529 ms | 47.8 ms |
  > | 1024 | 48325 ms | 2146 ms | **67.1 ms** |
  >
  > 前缀复用确实生效（1024 历史时增量只要 2146 ms，冷跑要 48325 ms，**22×**），
  > 但"每新 token 耗时恒定"不成立：全注意力本身就是 O(历史长度)，
  > 1k 上下文时每个新 token 从 33.8 ms 涨到 67.1 ms（1.98×）。
  > 想让它真的平，得改注意力（滑窗/分块），那是 v0.11 的活，不是现在已完成的能力。
  > 复现命令：`omni_cli session MODEL 32 64,256,512,1024`

> 实测表格见 [`docs/benchmark.md`](docs/benchmark.md)，数字只有在本机跑出来才写进去，不写 PPT 数。

#### 1.5 内核可裁决 —— 一条命令在你自己的手机上决定开哪个内核

性能优化最容易变成口说无凭：我这台机器快的，你那台可能更慢。所以内核层面不靠嘴，
给一条**不加载模型、不依赖 Python、单线程跑完**的对比命令：

```bash
omni_cli kernel-bench                       # 默认按 0.5B 的形状：896 / 4864 / 151936
omni_cli kernel-bench 896 4864 151936 5     # hidden ffn vocab 重复次数
```

输出会先报 `arch=`（arm64 / x86+AVX2 / scalar，带不带 `+dotprod`）和整数点积的缺省开关，
再按形状给「浮点单行 / 整数 4 行 / 比值」三列。**比值是负的才说明整数路径更快。**

本机（x86 AVX2）实测，这也是为什么整数点积在 x86 上默认**关**：

| 形状 | 浮点单行 | 整数 4 行 | 整数/浮点 |
|---|---:|---:|---:|
| 896×896（q/o 投影） | 0.17 ms | 0.19 ms | **+12%** |
| 4864×896（gate/up） | 0.74 ms | 0.80 ms | **+8%** |
| 8192×896（lm_head 前 8192 行） | 1.22 ms | 1.39 ms | **+14%** |

> **原表 896×896 那行写的是 `-11%`（整数更快），符号是错的**：三轮复核
> （`omni_cli kernel-bench 896 4864 151936 10`）稳定落在 **+8%~+14%**，没有任何一轮为负。
> 一个负号会让这一行与同表另两行、以及"x86 默认关"的结论自相矛盾，已改正。
>
> 本表是**一次测量**（同机连跑三次会有 ±5% 波动，详见 `tools/bench_shapes.cpp`；
> 超宽行那种形状波动能到 3 倍，所以本表只列 cols=896 的稳定形状）。

机理和取舍全写在 [`docs/benchmark.md`](docs/benchmark.md) §7：AVX2 的 `vfmaddps` 已经是
8 MAC/指令，整数链路要 3.5 条指令才做完 16 MAC，换算下来持平；而 ARM 的 `vdotq_s32`
是 **16 MAC/1 指令**，对 NEON 浮点的 4 MAC 是 4×，所以 `__ARM_FEATURE_DOTPROD`
存在时整数点积**默认开**，其余情况默认关（`OMNI_INT_DOT=1` 可强制）。

另外记一笔**没做**的优化，免得被当成已完成：Q8_0 的 lm_head 本来也打算上 int8，
量完发现它是**字节带宽受限**（Q4_0 0.79 ms vs Q8_0 1.21 ms，时间几乎正比于权重字节数），
换 int8 算术一个字节都不会少读，收益为零 —— 所以不做，理由留在文档里。

#### 1.6 内核写快的前提：先看是延迟受限还是吞吐受限

这条是踩出来的。第一版整数点积比浮点还慢（0.82 ms vs 0.71 ms / 4864×896），
原因不是指令多，而是 `acc = fmadd(cvt(madd(...)), dwx, acc)` 只有**一个**累加器，
`vfmadd` 的 4 周期延迟把流水线卡死：实测 14 周期/块，而吞吐只要 4 周期。
拆成 4 条独立累加链后回到 0.72 ms；同样的毛病在浮点内核里也存在，一起修掉：

| 形状 | 改前 | 改后 |
|---|---:|---:|
| 896×896（1088 万 MAC，小矩阵） | 0.19 ms | **0.14 ms（-26%）** |
| 4864×896（2.4 MB 权重） | 0.64 ms | 0.65 ms（**没变化，本来就是带宽受限**） |

端到端因此看不出差别（13.5 tok/s 量级，噪声 ±3%）—— 这条优化是为小矩阵和后续展开留的余量，
不是为了今天的 tok/s。**改了就要说实话。**

#### 2. 全新架构 —— 推理与训练解耦，但共享同一张图

```
        ┌──────────────────────┐
        │  .omniex 权重容器     │  ← 唯一真源（quantized view + fp32 shadow）
        └──────────┬───────────┘
                   │
     ┌─────────────┴──────────────┐
     │                            │
┌────▼─────┐                 ┌────▼──────┐
│ runtime  │                 │  trainer  │
│ (手机/PC)│                 │ (Colab)   │
│ Q4 算子  │                 │ STE 反传  │
└──────────┘                 └───────────┘
```

量化不再是“导出后的损失”，而是**训练时就在图里的一个算子**（straight-through estimator）。
推理端和训练端看到的是同一组 `pack/dequant` 逻辑，所以：

- 续训不需要“反量化 → 训练 → 再量化”的往返漂移；
- 手机上的数值行为 ≈ Colab 上的数值行为（同一套 Q4_0 点积内核，标量参考实现 + AVX2/NEON 实现，
  加载时用确定性数据**运行时对拍**，对不上就永久退回标量并打日志）。
  量级要说清楚：实测 C++ ↔ numpy 差 **5.243e-07（迷你，mean 2.566e-07）/ 2.644e-05（真实 0.5B，mean 5.571e-06）**，argmax 一致；
  但 v0.10 为了拆 `vfmadd` 延迟链改了块内累加顺序，**跨微架构不再逐位相同**（差 ~1 ulp），
  详见 [`docs/parity.md`](docs/parity.md) 第 4 条。

#### 3. 卓越的训练效果 —— 自定义 Loss 调度器，让曲线接近直线

默认 `Trainer` 的曲线为什么像心电图？三个原因：学习率阶跃、梯度范数尖峰、批次噪声。

OmniEdge 的 `desktop_train` 里把这三点逐个按住：

| 机制 | 作用 |
|---|---|
| Warmup + Cosine Decay（手写，不用 `get_linear_schedule`） | 消除前 `--warmup` 步（默认 **100**）的爆炸与后期抖动 |
| 梯度裁剪（global norm，按 `max_norm` 逐参数缩放） | 掐掉 loss spike 的来源 |
| **组合损失** `CE + λ₁·KL(EMA teacher) + λ₂·MSE(logits)` | 给学生网络一个“平滑的老师”，压制单个 batch 的噪声 |
| EMA 权重 + EMA loss 上报 | 上报曲线本身不再抖，肉眼接近直线 |

> 诚实说明（写进 `ARCHITECTURE.md` 第 7 节）：**没有任何算法能保证 loss 数学上严格单调下降**。
> 我们能做的是：让**期望下降速率恒定、方差极小、可视化曲线单调**。这三件事在代码里都有对应实现，也有对应的失败判据（见 `loss_scheduler.py` 的 `assert_smoothness`）。

![真实训练曲线](docs/assets/selftest_loss.png)

上面这张图不是示意图，是 `train_omni.py --selftest` 在 CPU 上真梯度下降的产物。
**每次跑的数字都会略有不同**（随机初始化 + 15% 噪声标签），所以这里给出的是
`runs/selftest/report.json` 里的一次真实记录（该文件由 `--selftest` **自动写出**，可核对）。

**判据是留出集，不是训练集。** 训练集上有 15% 标签被翻转，按生成模型闭式算出的
训练集噪声下界是 **1.1868 nats** —— 训练 loss 掉到这以下，说明模型在背错标签，不是学得更好。

| 组 | 训练 CE | **留出 CE** | 尾段斜率/step | 单步最大跌幅 | 判定 |
|---|---:|---:|---:|---:|:--:|
| A 裸 CE（固定 lr，不裁剪） | 0.8892 | 0.9701 | **+2.81e-05** | 21.3% | ❌ fail |
| B + warmup/cosine + 裁剪 | 1.0353 | **0.9105** | −1.08e-04 | 14.2% | ✅ pass |
| C + KL(EMA teacher) + MSE | 1.0575 | 0.9494 | **−2.23e-04** | 13.8% | ✅ pass |

看这张表要抓三点：

1. **A 的训练 CE 最低（0.8892），但这正是它 fail 的原因** —— 它比噪声下界 1.1868 还低
   **0.298 nats**，把 15% 翻错的标签背下来了。留出 CE 在尾段已经不降反升（斜率 +2.81e-05）。
2. **B/C 的训练 CE 被抬到 1.035/1.058**，离噪声下界更近（更诚实），
   而留出 CE 仍在下降且尾段斜率为负。**整体略抬高、下降依然明显** —— 这才是要的形状。
3. **单步最大跌幅**量化了"断崖"：A 在 step 10 一步就掉掉总降幅的 **21.3%**，
   B/C 压到 **14.2%/13.8%** 并把最陡段推到 warmup 结束后（step 40–50），所以是平滑下降。

> 旧版这里贴的是 **240 步、只看训练集** 的表（A 0.118 / B 0.604 / C 0.837），
> 那张表已经作废：A 的 0.118 就是"掉得离谱"的来源，而且它把过拟合当成了收敛好。
> 完整说明与复现命令见 [`docs/training.md`](docs/training.md)。

---

## 目录结构

```
OmniEdge/
├── README.md                  ← 你正在看的这份
├── ARCHITECTURE.md            ← 核心设计：为什么推理和训练能共用一张图
├── converter/                 ← GGUF/HF → .omniex(INT4) 转换与格式校验
│   ├── convert.py             ← 统一入口（自动识别 .gguf）
│   ├── gguf_import.py         ← GGUF 一键导入（流式，支持 K 系列反量化）
│   ├── OMNIEX_SPEC.md
│   ├── verify_omniex.py
│   └── requirements.txt
├── core_engine/               ← 我们自己的算子层（C++17，无第三方依赖）
│   ├── include/omni/*.h
│   ├── src/*.cpp
│   └── CMakeLists.txt
├── android_app/               ← 纯 CPU 极速 Demo（Kotlin + JNI）
│   ├── app/src/main/cpp/      ← omni_jni.cpp / cpu_affinity.cpp / llama_shim.h
│   ├── app/src/main/java/...  ← MainActivity.kt / OmniEngine.kt
│   └── ...
├── desktop_train/             ← Colab 续训预案
│   ├── colab_train.ipynb
│   ├── train_omni.py
│   ├── loss_scheduler.py
│   └── requirements.txt
├── scripts/                   ← 一键下载/构建/发布
└── docs/                      ← benchmark / roadmap / 格式变更记录
```

---

## Quick Start（三条命令跑通链路）

### 0. 环境

```bash
# 转换 & 训练侧
pip install -r converter/requirements.txt
pip install -r desktop_train/requirements.txt
# Android 侧：Android Studio Hedgehog+ / NDK r26+ / CMake 3.22+
```

### 1. 转一个 INT4 的 Qwen2.5-0.5B 出来

**最省事的一条路：手上已经有 `.gguf` 就直接转**，不需要 HF 目录、不需要 llama.cpp：

```bash
python converter/convert.py \
  --model ./downloads/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
  --out ./models/qwen2.5-0.5b-int4.omniex
```

`convert.py` 识别到 `.gguf` 后缀会自动转给 `converter/gguf_import.py`。
也可以直接调它：

```bash
python converter/gguf_import.py model.gguf -o model.omniex --dry-run   # 先看会转什么
python converter/gguf_import.py model.gguf -o model.omniex --qtype q4_0
```

它自己从 GGUF 元数据里读架构 / 层数 / 头数 / 词表，支持这些 GGML 类型：

| 处理方式 | 类型 |
|---|---|
| **原样搬运**（零精度损失） | `F32` `F16` `Q4_0` `Q8_0` |
| **反量化后重编码** | `Q4_1` `Q5_0` `Q5_1` `Q8_1` `Q2_K` `Q3_K` `Q4_K` `Q5_K` `Q6_K` `BF16` |

`.omniex` 只支持 `f32/f16/q4_0/q8_0`，所以 K 系列（社区最常见的
`Q4_K_M` / `Q5_K_M` / `Q6_K`）必须先解回 f32 再重新量化 —— 有二次精度损失，
导入结束时会把有多少张量走了这条路报出来。**想要零损失就用 `Q4_0`/`Q8_0`/`F16` 的 GGUF。**

实测（本机 8 核 Xeon、24 层 / hidden=896 / vocab=32768 的同尺寸模型）：

| 输入 | 张量处理 | 导入耗时 | decode |
|---|---|---|---|
| `Q8_0` GGUF（442 MB） | 219 个全部原样搬运 | **4 s** | 15.75 tok/s |
| `Q4_K` GGUF（264 MB） | 168 个反量化重编码 | **21 s** | 16.63 tok/s |

读取是**流式**的（按张量 `seek+read`，内存峰值 = 单个最大张量），
所以 4 GB 的 7B GGUF 也不会把内存吃爆。

**另一条路：从 HF 目录转**（需要本地有完整 HF 模型目录）：

```bash
python converter/convert.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --out ./models/qwen2.5-0.5b-int4.omniex \
  --qtype q4_0 --group-size 32 \
  --backend auto            # auto | llama.cpp | mnn | reference
```

产物：一个 `.omniex`（**Qwen2.5-0.5B 实测 350,983,040 字节 = 351.0 MB**：
FFN/attn 走 Q4_0，`embed`/`lm_head` 走 **Q8_0**，norm 走 fp32；290 张量）
+ 一个 `.omniex.json` 元数据。
自检：

```bash
python converter/verify_omniex.py ./models/qwen2.5-0.5b-int4.omniex
```

### 2. Android 上跑起来（手机自己转模型，不需要电脑）

**这一节是给"急着用"的场景写的**：给一台手机一个 `.gguf`，它自己转成 `.omniex` 并加载。

```bash
# 构建（先 source 环境，或直接跑封装好的脚本）
. C:\android_sdk\env.ps1
gradle -p android_app :app:assembleDebug
# -> android_app/app/build/outputs/apk/debug/app-debug.apk   (约 3.65 MB)

adb install -r android_app/app/build/outputs/apk/debug/app-debug.apk
```

然后在手机上：

1. 点 **① 选模型 (.gguf)** → 系统文件选择器里挑一个 `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`
   （用 SAF，不需要存储权限）
2. 点 **② 转换并加载** → 界面实时显示 `转换中 37/219 blk.5.ffn_down.weight`
3. 转完自动加载，直接输入 prompt 点 **RUN**

模型也可以预先推进去，App 启动时会自动发现：

```bash
adb push Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
  /sdcard/Android/data/com.omniedge.demo/files/models/
```

想真正做到"打包进去就开箱可用"，把 GGUF 放进 `android_app/app/src/main/assets/models/`
再构建 —— 首次启动会自动导入→转换→加载，一个按钮都不用点。

转换在手机上是纯 C++（`core_engine/src/omni_convert.cpp`），**与桌面端
`tools/omni_convert.cpp` 是同一份代码**：

| GGUF 里的权重类型 | 转换动作 | 精度 |
|---|---|---|
| `Q4_0` / `Q8_0` / `F16` / `F32` | 字节原样搬运 | **零损失** |
| `Q4_K` / `Q5_K` / `Q6_K` / `Q2_K` / `Q3_K` / `Q8_K` / `Q4_1` / `Q5_0` / `Q5_1` / `Q8_1` / `BF16` | 反量化→重编码 | 二次量化，相对 RMS ≈ 0.12 |

重编码目标可选 **Q8_0（默认，更准）** 或 **Q4_0（更省内存）**，界面上有勾选框。
真实 Qwen2.5-0.5B 权重上的困惑度实测（208 token 中文文本，越低越好）：

| 转换路径 | 产物体积 | PPL ↓ |
|---|---|---|
| `Q4_K_M` → Q8_0 | 674.5 MB | **82.35** |
| `Q4_0` GGUF 原样搬运 | 427.8 MB | 87.03 |
| `Q4_K_M` → Q4_0 | 428.3 MB | 95.40 |

重编码成 Q4_0 等于量化两次，比 Q8_0 差 13.7% —— 所以默认给了 Q8_0。

**对话模板是硬要求**：Qwen2.5-Instruct 只有在 `<|im_start|>…<|im_end|>` 结构里才表现为助手，
裸文本喂进去会被当成待续写的语料。实测同一份权重：裸文本问「你是谁」→
「？我叫什么？ 请根据你自己的理解，用英语写一篇短文」；套上模板 →「我是来自阿里云的Qwen，一个AI助手……」。
细节见 [docs/android.md](docs/android.md) 的 0.1 节。
现在模板、预切分正则、RMSNorm eps **全部从 GGUF 元数据读**（`tokenizer.chat_template` /
`tokenizer.ggml.pre` / `<arch>.attention.layer_norm_rms_epsilon`），不再写死成 Qwen 的样子。

### 支持矩阵（dev.50 实测，不是"理论上支持"）

> APK 内置 8 个机型目录（`android_app/app/src/main/assets/catalog.json`，`scripts/gen_catalog.py`
> 从实测文件生成，见 [docs/model-catalog.md](docs/model-catalog.md)）；App 的「推荐模型」列表里
> 点一下「复制链接」即可拿到下载地址（modelscope 主镜像 / hf-mirror 备用），浏览器粘贴下载即可。

同一个引擎、同一份二进制，用各模型自己的 tokenizer 编码同一段文本量困惑度：

| 模型 | 架构 | 转换 | 质量（simple 段 PPL ↓） | 结论 |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | `qwen2` | ✅ | **11.90**（技术英文 90.32） | 可用，真机答对 |
| Llama-3.2-1B-Instruct（bartowski / unsloth） | `llama` | ✅ | 51.12（技术英文 540.78） | 能跑通，**质量未达标**，App 会提示 |
| Qwen3-0.6B | `qwen3` | ⛔ 转换即失败 | — | 需要 QK-RMSNorm，未实现 |
| Gemma-2 / Phi-3 / DeepSeek / GLM-4 / ChatGLM / InternLM2 / Baichuan | — | ⛔ 转换即失败 | — | 架构未适配，转换阶段给出中文原因 |

判定"会不会说梦话"用一条命令（阈值 20/40 来自上表的实测值，不是拍的）：

```bash
python scripts/verify_model.py MODEL.omniex TOKENIZER.json
# simple  tokens=31  perplexity=11.90  PASS 输出正常
# 结论：PASS（simple 段 11.90）—— 输出正常
```

`PPL ≤ 20` PASS、`20 < PPL ≤ 40` WARN、`> 40` FAIL。llama 那一行就是 FAIL —— 我们没把
"能跑" 写成 "能用"，原因与排查记录见 [CHANGELOG dev.50](CHANGELOG.md)。
顺带修掉的一个真实 bug：`converter/gguf_import.py` 的 Q6_K 反量化丢了 6 位中的 2 位，
解出来的元素 27% 是 0（发现方式是拿同一模型的 Q4_0 与 Q8_0 两份 GGUF 逐行取余弦，
只有 Q6_K 的 `token_embd` 是 0.0397，修好后 0.99982）。

实测（本机 8 vCPU，Q4_K，251.6 MB GGUF → 219 张量）：

```
C++  tools/omni_convert.exe   7.3 s
Py   converter/gguf_import.py 21 s      (同任务)
精度：两版产物相对 RMS 误差 0.120083 vs 0.120082 —— 等价
```

打开 App 后日志里会打出：

```
I/Omni: loaded: threads=4 big_cores=5 mmap=264 MB rss=345612 KB cpus=[7,4,5,6]
I/Omni: convert ... : {"ok":true,"tensors":219,"passthrough":51,"requantized":168,...}
```

> 上面是**示例格式**（数值取自真机报告的量级），实际每台机器不同。
> 字段含义：`big_cores` = 聚类出的大核个数，`rss` = 加载后进程 VmRSS（应≈文件大小，
> 接近 2× 说明权重被 copy 了），`cpus` = 每个 worker 用 `sched_getcpu()` 采样到的**实际**落核。

> 完整步骤、排查表、以及**"哪些验证过、哪些没设备所以没验证"**见 [`docs/android.md`](docs/android.md)。
> APK 已经构建并校验（ABI / 签名 / 11 个 JNI 符号），但**真机运行未验证** —— 这台构建机上没有安卓设备。

### 2.5 桌面端先验一遍（不需要 Android）

```bash
g++ -std=c++17 -O2 -ffp-contract=off -Icore_engine/include \
    tools/omni_cli.cpp core_engine/src/*.cpp -o build/omni_cli -lpthread
./build/omni_cli info  models/tiny.omniex
./build/omni_cli bench models/tiny.omniex 32 64
```

它会打印结构、线程绑定拓扑、prefill/decode 耗时。没有编译器时见 [`docs/build.md`](docs/build.md)
（用 `ziglang` 这个 pip 包当 C++ 编译器，本项目的 C++ 单测就是这么跑通的）。

### 3. Colab 续训骨架

上传 `desktop_train/` 到 Colab（或直接双击打开 `colab_train.ipynb`），Runtime 选 **CPU 即可**（0.5B + LoRA 在 T4 上更舒服）。
Notebook 会：加载同一份 `.omniex` → 反量化成 fp32 shadow → 注入 LoRA → 手写循环训练 → 输出平滑 loss 曲线 PNG。

---

## 实测（不是估算，都在本机跑出来的）

```bash
python tests/run_all.py            # Python 侧 12/12 通过
python desktop_train/loss_scheduler.py
# C++ 侧（任意 C++17 编译器，无 cmake 也行，见 docs/build.md）
g++ -std=c++17 -O2 -Icore_engine/include core_engine/tests/test_ops.cpp \
    core_engine/src/*.cpp -o test_ops -lpthread && ./test_ops
```

| 检查项 | 实测结果 |
|---|---|
| .omniex 往返（写 → 读 → 校验） | 21 张量 / 62.5 KB / 每个张量 64B 对齐 / payload sha256 一致 |
| Q4_0 量化器 vs C++ 语义 | 逐字节一致（6 组不同量级随机数据） |
| 坏文件拒绝 | magic / version / meta_len / nbytes / data_offset / 截断 6 种篡改全部被拒 |
| 分页 KV vs 稠密参考 | 700 步写读一致，页数 = ⌈700/128⌉，前缀回收正确 |
| Warmup+Cosine | 峰值 2.00e-04，末端 1.00e-05（5%），warmup 段严格单调升 |
| 真实训练（torch, CPU） | **600 步 + 1536 样本干净留出集**，产物落盘在 `runs/selftest/report.json`：A/B/C 三组的训练 CE、留出 CE、尾段斜率、单步最大跌幅、单调占比、R² 全在里面（见 [`docs/training.md` §2](docs/training.md)） |
| C++ 单元测试（zig 交叉编译） | `test_ops` **19/19**、`test_hybrid` **28/28**（量化/点积/线程池/KV 分页/Arena/零拷贝与上传两条路径/标定/回退/对齐算术） |
| C++ ↔ numpy 前向对齐 | 迷你 `5.243e-07`；**真实 0.5B `2.644e-05`，top-5 token 与 argmax 完全一致** |
| **真实 0.5B 端到端** | 351 MB 的 `qwen2.5-0.5b-int4.omniex`，桌面纯 CPU 输出通顺中文（见 [`docs/real-model.md`](docs/real-model.md)） |
| 真实模型桌面速度（x86 AVX2，4 线程） | **decode 9.2~9.6 tok/s（快态）/ 3.8~4.0 tok/s（慢态）**。fp16 查表的收益**已下调**：同源码严格对照实测 **+1.5%（7/8 轮为正）**，判定 WEAK —— 此前记的 +12.7% / +12.22% 混入了二进制版本差异，见 §9.31。8 线程受虚拟化负载影响更大，见 [`docs/benchmark.md`](docs/benchmark.md) §9.17。这是本机可复现的数字，详见 [`docs/benchmark.md`](docs/benchmark.md) §9.14。<br>**更正**：此前这里写的是 `decode 17.70~17.88 tok/s / prefill 655 ms`。核对发现那组数据来自 `build/omni_dev.exe` —— 一个**有 `profile` 子命令、而当前源码没有 `cmd_profile`** 的旧二进制，**不是从本仓库源码编出来的**，因此不能算作本项目的性能。已排除的七个原因见 §9.14。 |
| 为什么当前 decode 慢 | **实测线程扩展性 0.9× ~ 1.2×（跨状态区间，单点值不可靠）**（1T 120.7 ms/tok → 4T 108.1 ms/tok，8T 反而 111.7 ms 更慢）。每 token 权重流量 334.7 MB，折算有效带宽 1T 2.8 / 4T 3.1 / 8T 3.0 GB/s —— **加线程换不来带宽**，说明是访存延迟 + 并行度受限，不是算力瓶颈。另：int8 内核（`OMNI_INT_DOT`）在 x86 decode 上**反而更慢**（端到端实测 119.8 vs 107.7 ms/tok，**−11%**），默认关闭。数字见 [`docs/benchmark.md`](docs/benchmark.md) §9.31 / §9.32 |
| 相对标量基线 | 单线程真标量构建实测 **1.61 tok/s / 534 ms per token**。与 SIMD 版的比值是**线程 × SIMD 的合计**，不是纯 SIMD 加速比 —— 两个口径不能混着写。 |
| CPU+Vulkan 混合（mock，自动标定） | 本次实测 `OMNI_VK=mock`：**6.66 vs 纯 CPU 6.96 tok/s**（持平 → 调度零损耗）；`OMNI_VK=1` 无设备时干净回退纯 CPU。**GPU 真实吞吐未验证**（本机无 Vulkan 设备） |
| 训练平滑度消融（600 步，15% 噪声） | **A 是负对照**：训练 CE 0.8892 但**跌破噪声下界 0.298 nats**（把翻错标签背下来了），留出 CE 尾段斜率转正（+2.81e-05）、单步最大跌幅占总降幅 21.3% → 判 fail。<br>**B**：训练 CE 1.0353、留出 CE **0.9105**、尾段 −1.08e-04（R² 0.853）、最大单步 14.2% → pass。<br>**C（+KL）**：训练 CE 1.0575、留出 CE 0.9494、尾段 **−2.23e-04**（R² 0.914）、最大单步 13.8% → pass。<br>即：**整体略抬高、下降依然明显、不再是断崖**。数字全部取自 `runs/selftest/report.json` |
| **真机（OnePlus PKG110 / SM8550 / Android 15）** | 3 线程 decode **4.60 tok/s**、prefill 32 token **4733 ms**（拓扑修复后，多线程从"完全失效"变为有效）。补上 NEON 后同一台机 decode 记为 **12.12 tok/s**（峰值 15.87）（**真机历史值，仓库内无原始输出/log 底稿，本次审计无设备，未重测**）。详见 [`docs/benchmark.md`](docs/benchmark.md) 与 [`DEVICE_REPORT.md`](docs/device-report/DEVICE_REPORT.md) |

| 图 | 内容 |
|---|---|
| [`lr_schedule.png`](docs/assets/lr_schedule.png) | 手写 Warmup+Cosine 的真实形状与转折点 |
| [`smoothness_judge.png`](docs/assets/smoothness_judge.png) | 判据长什么样：什么曲线会被拒、什么会通过 |
| [`selftest_loss.png`](docs/assets/selftest_loss.png) | 真训练曲线 + 线性拟合 + 残差（600 步、当前 `report.json` 同源） |
| [`kl_vs_ce.png`](docs/assets/kl_vs_ce.png) | A/B/C 三线对比 + 相对抖动（上=EMA loss、下=jitter） |

## 当前状态

| 模块 | 状态 |
|---|---|
| 目录/文档/格式规范 | ✅ 完成（`converter/OMNIEX_SPEC.md` / `ARCHITECTURE.md` / `docs/parity.md`） |
| `convert.py`（HF → .omniex） | ✅ 本机跑通（reference 后端；llama.cpp 走 GGUF 往返导入；MNN 产出对照） |
| `verify_omniex.py` | ✅ 独立校验器 + 6 类篡改模糊测试 |
| `core_engine` | ✅ 编译通过 + **19 项单测**通过 + 跨语言 logits 对齐 5.243e-07（见 `docs/build.md`） |
| 内核对比（`omni_cli kernel-bench`） | ✅ x86 已量；**ARM + dotprod 待真机**（一条命令，见 §1.5） |
| Android JNI / Kotlin / Gradle | ✅ 骨架完成 ⏳ 待真机（需要你的设备） |
| `desktop_train` 手写循环 | ✅ 本机 CPU 实跑通过（torch 2.15 CPU） |
| 真机 benchmark 数字 | ✅ OnePlus PKG110 / SM8550 已填（`docs/benchmark.md` §3）；Vulkan 真实吞吐仍缺 |
| 版本策略 | ✅ [`docs/release-policy.md`](docs/release-policy.md)：每 10 个 dev + CI 全绿 → 0.1 递增正式版；失败 dev 自动删 |
| 通用 IR | ⬜ Roadmap v0.2 |

---

## Roadmap

- ~~**v0.1**：链路打通，Qwen2.5-0.5B 全流程可跑，Android 出 token。~~ ✅
- ~~**v0.2**：KV Cache 分页 + 前缀复用~~ ✅ ／ ~~**v0.3**：融合多 token prefill~~ ✅ ／ ~~**v0.7**：NEON 内核~~ ✅（注意：NEON 是 v0.7 补的，不是 v0.3 —— 原 Roadmap 的版本归属写错了）
- ~~**v0.9**：CPU + Vulkan 混合调度、自动标定、失败一次回退~~ ✅
- ~~**v0.10**：内核可裁决（`kernel-bench`）+ 整数点积 + 文档纠偏。~~ ✅ 已发正式版
  正式版条件按 `docs/release-policy.md`：10 个 dev + CI 全绿。
- **v0.11（下一步，按收益排序）**：
  1. **真机裁决整数点积**：ARM+dotprod 上 `kernel-bench` 拿到实数，负的就默认开；
  2. Vulkan 真机 bring-up 复测（dev.6 已修掉三个启动期 bug，等设备验证）；
  3. lm_head 只走"更低位宽"这条路。**分块 argmax 已经实现，但实测不加速**（12 轮中位数 −0.3%，见 benchmark §9.25）；
     它省的是写 151936 个 float 的带宽，而瓶颈在算那 27.4% 的 Q8_0 block。也**不是**换 int8 算术 ——
     它已经是字节带宽受限，换算术收益为零（证据见 `docs/benchmark.md` §7）。
- **v0.2x**：`.omniex` 支持 per-channel scale + 混合精度层选择（attention 保 8-bit，FFN 走 4-bit）。

---

## 为什么值得你 star

因为这个仓库里**没有一行“演示用”的假代码**：
JNI 里写的是真的 `sched_setaffinity`，KV Cache 里写的是真的分页表（128 token/页 + 空闲页池），
训练循环里写的是真的梯度裁剪和 EMA；文档里每个数字都能对上一条命令，对不上的地方明写"未验证"。
它今天还很粗糙，但每一个 TODO 都标了“为什么”和“怎么验”。

## License

Apache-2.0 © OmniEdge contributors
