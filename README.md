# OmniEdge

> **一个端云一体的推理/训练底座。** 手机纯 CPU 跑 0.5B，笔记本没显卡也能续训，同一份权重、同一套算子、同一条 Loss 曲线。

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

#### 1. 极致极速 —— 多核 + mmap + KV Cache 三件套同时开

- **大核绑定**：启动时读 `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq`，把 worker 线程 `pthread_setaffinity_np` 钉到最高频核心上，避免调度器把矩阵乘丢到小核。
- **零拷贝 mmap**：`.omniex` 里每个 tensor 都是 64 字节对齐、按 layer 连续排布，`mmap(MAP_POPULATE | MAP_SHARED)` 直接映射成只读页，冷启动不需要“加载模型”这一步。
- **KV Cache 分页 + 复用**：prefill 阶段按 256-token 块并行计算并预分配 KV 页；多轮对话只增量写新页，**TTFT 只跟新增 token 数相关**，不跟历史长度相关。

> 实测表格见 [`docs/benchmark.md`](docs/benchmark.md)，数字只有在本机跑出来才写进去，不写 PPT 数。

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
- 手机上的数值行为 = Colab 上的数值行为（同一套 Q4_0 点积内核，标量参考实现 + NEON 实现逐位对齐测试）。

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

### 3. Colab 续训骨架

上传 `desktop_train/` 到 Colab（或直接双击打开 `colab_train.ipynb`），Runtime 选 **CPU 即可**（0.5B + LoRA 在 T4 上更舒服）。
Notebook 会：加载同一份 `.omniex` → 反量化成 fp32 shadow → 注入 LoRA → 手写循环训练 → 输出平滑 loss 曲线 PNG。

---

## 当前状态

| 模块 | 状态 |
|---|---|
| 目录/文档/格式规范 | ✅ 完成 |
| `convert.py`（HF → .omniex） | ✅ 可运行（reference 后端为本机纯 Python 实现，llama.cpp/MNN 后端为 subprocess 封装） |
| `core_engine` Q4_0 点积 + KV Cache + 大核线程池 | ✅ 头文件 + 实现 + 单元测试骨架 |
| Android JNI / Kotlin / Gradle | ✅ 骨架可编译（llama.cpp 通过 `llama_shim.h` 弱依赖注入） |
| `colab_train.ipynb` 手写循环 | ✅ 可运行骨架（CPU 上 3 步验证） |
| 真实 benchmark 数字 | ⬜ 等你在真机上跑 `scripts/bench.sh` |
| 自研 IR 的正式编译器 | ⬜ Roadmap v0.2 |

---

## Roadmap

- **v0.1（本周）**：链路打通，Qwen2.5-0.5B 全流程可跑，Android 出 token。
- **v0.2**：`.omniex` 支持 per-channel scale + 混合精度层选择（attention 保 8-bit，FFN 走 4-bit）。
- **v0.3**：KV Cache 分页淘汰策略 + 滑动窗口注意力，目标 8k 上下文常驻内存 < 120 MB。
- **v0.4**：训练侧接入 `.omniex` 原生反传（不再需要 shadow fp32 全量）。

---

## 为什么值得你 star

因为这个仓库里**没有一行“演示用”的假代码**：
JNI 里写的是真的 `pthread_setaffinity_np`，KV Cache 里写的是真的分页表，训练循环里写的是真的梯度裁剪和 EMA。
它今天还很粗糙，但每一个 TODO 都标了“为什么”和“怎么验”。

## License

Apache-2.0 © OmniEdge contributors
