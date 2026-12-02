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

![训练消融](docs/assets/training_ablation.png)

- **大矩阵给 GPU，编排留 CPU**：输出层 151936×896 这种 GEMV 交给 Vulkan，RoPE/softmax/KV 留在 CPU。
- **零拷贝**：`VK_EXT_external_memory_host` 把 mmap 的 `.omniex` 页直接导入 `VkBuffer`，权重一次都不搬。
- **自动标定**：手机 GPU/CPU 吞吐比从 0.3 到 5 都有，固定切分会让弱 GPU 成为瓶颈
  （mock 实测 12.6 → 9.9 tok/s）；标定后按实测吞吐分配行数。
- **不卡壳**：无 Vulkan / 无 `.spv` / 不支持外部内存 → 自动纯 CPU；GPU 半路失败 → 一次回退并永久禁用，
  结果与纯 CPU 逐元素一致（单测断言）。

详见 [`docs/vulkan.md`](docs/vulkan.md)。

#### 1. 极致极速 —— 多核 + mmap + KV Cache 三件套同时开

- **大核绑定**：启动时读 `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq`，把 worker 线程 `pthread_setaffinity_np` 钉到最高频核心上，避免调度器把矩阵乘丢到小核。
- **零拷贝 mmap**：`.omniex` 里每个 tensor 都是 64 字节对齐、按 layer 连续排布，`mmap(MAP_POPULATE | MAP_SHARED)` 直接映射成只读页，冷启动不需要“加载模型”这一步。
- **KV Cache 分页 + 复用**：prefill 阶段按 256-token 块并行计算并预分配 KV 页；多轮对话只增量写新页，**TTFT 只跟新增 token 数相关**，不跟历史长度相关。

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
| 896×896（q/o 投影） | 0.14 ms | 0.13 ms | -11% |
| 4864×896（gate/up） | 0.79 ms | 0.85 ms | **+7%** |
| 8192×896（lm_head 前 8192 行） | 1.47 ms | 1.69 ms | **+15%** |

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
- 手机上的数值行为 = Colab 上的数值行为（同一套 Q4_0 点积内核，标量参考实现 + AVX2/NEON 实现，
  加载时用确定性数据**运行时对拍**，对不上就永久退回标量并打日志）。

#### 3. 卓越的训练效果 —— 自定义 Loss 调度器，让曲线接近直线

默认 `Trainer` 的曲线为什么像心电图？三个原因：学习率阶跃、梯度范数尖峰、批次噪声。

OmniEdge 的 `desktop_train` 里把这三点逐个按住：

| 机制 | 作用 |
|---|---|
| Warmup + Cosine Decay（手写，不用 `get_linear_schedule`） | 消除前 200 步的爆炸与后期的抖动 |
| 梯度裁剪（global norm，按 `max_norm` 逐参数缩放） | 掐掉 loss spike 的来源 |
| **组合损失** `CE + λ₁·KL(EMA teacher) + λ₂·MSE(logits)` | 给学生网络一个“平滑的老师”，压制单个 batch 的噪声 |
| EMA 权重 + EMA loss 上报 | 上报曲线本身不再抖，肉眼接近直线 |

> 诚实说明（写进 `ARCHITECTURE.md` 第 7 节）：**没有任何算法能保证 loss 数学上严格单调下降**。
> 我们能做的是：让**期望下降速率恒定、方差极小、可视化曲线单调**。这三件事在代码里都有对应实现，也有对应的失败判据（见 `loss_scheduler.py` 的 `assert_smoothness`）。

![真实训练曲线](docs/assets/selftest_loss.png)

上面这张图不是画的示意图，是 `train_omni.py --selftest` 在 CPU 上跑 240 步真梯度下降的产物：
**loss 4.9077 → 2.1892，EMA 单调占比 94.1%，尖峰 0 次，线性拟合 R² = 0.9641**。
下面那条残差曲线是故意的 —— 它把"不完美"也画出来了：残差在 ±0.2 内呈抛物线，
说明前段偏快、后段偏慢。想更直就加长 warmup、调小 `min_lr_ratio`，判据会告诉你有没有变好。

---

## 目录结构

```
OmniEdge/
├── README.md                  ← 你正在看的这份
├── ARCHITECTURE.md            ← 核心设计：为什么推理和训练能共用一张图
├── converter/                 ← HF → .omniex(INT4) 转换与格式校验
│   ├── convert.py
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

```bash
python converter/convert.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --out ./models/qwen2.5-0.5b-int4.omniex \
  --qtype q4_0 --group-size 32 \
  --backend auto            # auto | llama.cpp | mnn | reference
```

产物：一个 `.omniex`（≈ 380 MB，0.5B @ Q4_0 + fp32 embedding 例外策略）+ 一个 `.omniex.json` 元数据。
自检：

```bash
python converter/verify_omniex.py ./models/qwen2.5-0.5b-int4.omniex
```

### 2. Android 上跑起来

```bash
cd android_app
./gradlew :app:assembleDebug
# 把 models/qwen2.5-0.5b-int4.omniex push 到 /sdcard/Android/data/com.omniedge.demo/files/
adb push ../models/qwen2.5-0.5b-int4.omniex /sdcard/Android/data/com.omniedge.demo/files/
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

打开 App → 输入 prompt → 点 **RUN**。日志里会打出：

```
[Omni] threads=6 big_cores=[4,5,6,7] mmap=on kv_pages=64
[Omni] prefill 38 tok in 412 ms  (TTFT 0.41 s)
[Omni] decode 3.9 tok/s
```

> 真机部署的完整步骤（含排查表）见 [`docs/android.md`](docs/android.md)。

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
| 真实训练（torch, CPU） | 240 步 loss 4.9077→2.1892，单调 94.1%，尖峰 0，R² 0.9641 |
| C++ 单元测试（zig 交叉编译） | **11/11 通过**（量化/点积/线程池/KV 分页/Arena 对齐） |
| C++ ↔ numpy 前向对齐 | 迷你模型 `5.1e-07`；**真实 0.5B 模型 `9.5e-05`，top-5 token 完全一致** |
| **真实 0.5B 端到端** | 351 MB 的 `qwen2.5-0.5b-int4.omniex`，桌面纯 CPU 输出通顺中文（见 [`docs/real-model.md`](docs/real-model.md)） |
| 真实模型桌面速度（x86 AVX2，8 线程） | decode **14.4~15.0 tok/s**（3 次中位数）、prefill **32.5 ms/token**；同机标量（单线程）基线 3.63 tok/s / 165 ms/token → **4.1× / 5.1×**。
  线程扩展实测：4 线程 13.3~13.7 → 8 线程 **14.4~15.0 tok/s（+12%）**，所以桌面端默认用满 |
| CPU+Vulkan 混合（mock，自动标定） | decode **12.6 tok/s**（与纯 CPU 持平 → 调度零损耗）；GPU 真实数字待真机 |
| 训练平滑度消融（240 步，15% 噪声） | 抖动 1.08e-02 → 8.65e-03 → **7.34e-03**；R² 0.9340 → 0.9365 → **0.9491** |
| **真机（OnePlus PKG110 / SM8550 / Android 15）** | 3 线程 decode **4.60 tok/s**、prefill 32 token **3866 ms**（拓扑修复后，多线程从"完全失效"变为有效）；详见 [`docs/benchmark.md`](docs/benchmark.md) 与 [`DEVICE_REPORT.md`](docs/device-report/DEVICE_REPORT.md) |

| 图 | 内容 |
|---|---|
| [`lr_schedule.png`](docs/assets/lr_schedule.png) | 手写 Warmup+Cosine 的真实形状与转折点 |
| [`smoothness_judge.png`](docs/assets/smoothness_judge.png) | 判据长什么样：什么曲线会被拒、什么会通过 |
| [`selftest_loss.png`](docs/assets/selftest_loss.png) | 真训练曲线 + 线性拟合 + 残差 |

## 当前状态

| 模块 | 状态 |
|---|---|
| 目录/文档/格式规范 | ✅ 完成（`converter/OMNIEX_SPEC.md` / `ARCHITECTURE.md` / `docs/parity.md`） |
| `convert.py`（HF → .omniex） | ✅ 本机跑通（reference 后端；llama.cpp 走 GGUF 往返导入；MNN 产出对照） |
| `verify_omniex.py` | ✅ 独立校验器 + 6 类篡改模糊测试 |
| `core_engine` | ✅ 编译通过 + **19 项单测**通过 + 跨语言 logits 对齐 5.1e-07（见 `docs/build.md`） |
| 内核对比（`omni_cli kernel-bench`） | ✅ x86 已量；**ARM + dotprod 待真机**（一条命令，见 §1.5） |
| Android JNI / Kotlin / Gradle | ✅ 骨架完成 ⏳ 待真机（需要你的设备） |
| `desktop_train` 手写循环 | ✅ 本机 CPU 实跑通过（torch 2.15 CPU） |
| 真机 benchmark 数字 | ✅ OnePlus PKG110 / SM8550 已填（`docs/benchmark.md` §3）；Vulkan 真实吞吐仍缺 |
| 版本策略 | ✅ [`docs/release-policy.md`](docs/release-policy.md)：每 10 个 dev + CI 全绿 → 0.1 递增正式版；失败 dev 自动删 |
| 通用 IR | ⬜ Roadmap v0.2 |

---

## Roadmap

- ~~**v0.1**：链路打通，Qwen2.5-0.5B 全流程可跑，Android 出 token。~~ ✅
- ~~**v0.2**：KV Cache 分页 + 前缀复用~~ ✅ ／ ~~**v0.3**：NEON 内核~~ ✅ ／ ~~**v0.4**：融合多 token prefill~~ ✅
- ~~**v0.9**：CPU + Vulkan 混合调度、自动标定、失败一次回退~~ ✅
- **v0.10（当前，dev 阶段）**：内核可裁决（`kernel-bench`）+ 整数点积 + 文档纠偏。
  正式版条件按 `docs/release-policy.md`：10 个 dev + CI 全绿。
- **v0.11（下一步，按收益排序）**：
  1. **真机裁决整数点积**：ARM+dotprod 上 `kernel-bench` 拿到实数，负的就默认开；
  2. Vulkan 真机 bring-up 复测（dev.6 已修掉三个启动期 bug，等设备验证）；
  3. lm_head 从"少读字节"下手（分块 argmax / 更低位宽），**不是**换 int8 算术 ——
     它已经是字节带宽受限，换算术收益为零（证据见 `docs/benchmark.md` §7）。
- **v0.2x**：`.omniex` 支持 per-channel scale + 混合精度层选择（attention 保 8-bit，FFN 走 4-bit）。

---

## 为什么值得你 star

因为这个仓库里**没有一行“演示用”的假代码**：
JNI 里写的是真的 `pthread_setaffinity_np`，KV Cache 里写的是真的分页表，训练循环里写的是真的梯度裁剪和 EMA。
它今天还很粗糙，但每一个 TODO 都标了“为什么”和“怎么验”。

## License

Apache-2.0 © OmniEdge contributors
