# OmniEdge 真机实验报告 — OnePlus PKG110 / SM8550

生成时间：2026-12-01
实验对象：`jiang114514s/OmniEdge` main 分支（tar 快照，12 commits）
结论一句话：**仓库链路在 Android 真机上完整跑通；发现并修复了一个让多线程完全失效的拓扑判定缺陷（decode 最高 +103%）；ARM 无 NEON 是当前性能的主瓶颈。**

---

## 1. 硬件与系统（全部取自 /proc 与 getprop 实测）

| 字段 | 值 | 来源 |
|---|---|---|
| 制造商 / 型号 | OnePlus / PKG110 | `get_device_info` |
| 设备名 / 产品名 | OP5943L1 / PJA110 | `ro.product.*` |
| SoC | **SM8550**（骁龙 8 Gen 2），平台代号 `kalama` | `ro.soc.model`, `ro.board.platform` |
| Build 指纹 | `OnePlus/PJA110/OP5943L1:15/AP3A.240617.008/T.1d6db18-10466-10467:user/release-keys` | `ro.build.fingerprint` |
| Android | **15**（SDK 35） | `ro.build.version.release/sdk` |
| ABI | arm64-v8a, armeabi-v7a, armeabi | `ro.product.cpu.abilist` |
| 屏幕 | 1240×2577，density 3.5 | `get_device_info` |
| 内存 | MemTotal **11,412,752 kB (10.88 GB)** / MemAvailable 2,712,180 kB | `/proc/meminfo` |
| Swap | 14,680,056 kB (14 GB zram) | `/proc/meminfo` |
| 存储 | 218.59 GB 总 / 24.45 GB 可用 | `get_device_info` |
| 权限 | **root（KernelSU，context `u:r:ksu:s0`）** | `id` |

### 1.1 CPU 拓扑（含 physical_package_id，这是关键）

| CPU | max_freq (kHz) | GHz | physical_package_id | core_id |
|---|---:|---:|---:|---:|
| cpu0 | 2016000 | 2.016 | 0 | 0 |
| cpu1 | 2016000 | 2.016 | 0 | 1 |
| cpu2 | 2016000 | 2.016 | 0 | 2 |
| cpu3 | 2803200 | 2.803 | **1** | **0** |
| cpu4 | 2803200 | 2.803 | 1 | 1 |
| cpu5 | 2803200 | 2.803 | 1 | 2 |
| cpu6 | 2803200 | 2.803 | 1 | 3 |
| cpu7 | 3187200 | **3.187** | **2** | **0** |

**两个必须分开看的结论：**

1. **`core_id` 单独不可用作去重键**。cpu3 是 `pkg=1/core_id=0`，cpu7 是 `pkg=2/core_id=0` —— 分属不同 cluster，是**两颗独立物理核**。只看 `core_id` 会误判为同核并错误丢弃 cpu3（实测 5 线程因此从 3.96 掉到 3.18 tok/s）。
2. 8 个逻辑核分三层性能档：2.016 / 2.803 / 3.187 GHz。

---

## 2. 构建环境（本机原生编译，非交叉编译）

| 项 | 值 |
|---|---|
| 编译器 | Termux **clang 21.1.8**，target `aarch64-unknown-linux-android24` |
| 来源 | `mirrors.tuna.tsinghua.edu.cn/termux/apt/termux-main` 逐包拉 `.deb` 自建前缀 |
| 前缀路径 | `/data/local/tmp/omp`（502 MB，`/sdcard` 为 noexec 故必须移出） |
| 链接器 | `ld.bfd`（该 clang 包不含 `ld.lld`，必须 `-fuse-ld=bfd`） |
| 编译参数 | `-std=c++17 -O2 -ffp-contract=off -Icore_engine/include` |
| 运行时 | `-L.../lib -lpthread -lc++_shared`，`LD_LIBRARY_PATH=/data/local/tmp/omp/lib` |
| 产物 | `omni_cli` **111,704 字节** |

### 2.1 构建路径上踩到的坑（可复现）

| 症状 | 根因 | 处理 |
|---|---|---|
| 无 termux/python/编译器 | 设备无 Termux | 自建前缀 |
| `can't execute: Permission denied` | `/sdcard` 挂载为 noexec | 前缀搬到 `/data/local/tmp` |
| `ar: inaccessible` / `xz: NO` | toybox 无 ar，系统无 xz | Python `lzma.LZMADecompressor(format=FORMAT_XZ)` 解 ar+data.tar.xz |
| `library "libffi.so" not found` | libLLVM 依赖 | 补 libffi / zlib / libzstd / libiconv / libxml2 / libandroid-support |
| `fatal error: 'cstddef' file not found` | 无 C++ 头 | 装 `ndk-sysroot` + `libc++`，`-isystem .../include/c++/v1` |
| `fatal error: 'asm/types.h' not found` | 缺内核 uapi | 从 `include/aarch64-linux-android/asm` 补 |
| `cannot find crtbegin_dynamic.o` | 缺 crt | 装 `libcompiler-rt` |
| `cannot find libclang_rt.builtins.a` | 路径名不匹配 | 从 `lib/clang/21/lib/linux/` 复制到 `.../aarch64-unknown-linux-android24/` |
| clang 报 `unable to make temporary file` | TMPDIR 未设 | `export TMPDIR=...` |
| GitHub release 反复截断 | 链路不稳 | 改用清华镜像 + ModelScope |
| HF 直连 000 | 网络不通 | 改用 ModelScope API |

---

## 3. 模型转换实测

| 步骤 | 结果 |
|---|---|
| 迷你模型 `make_tiny_model.py` | hidden=64, 2 层, vocab=128，生成 4 文件 |
| tiny → `.omniex` | **62,528 字节**，21 张量，耗时 0.2 s |
| Qwen2.5-0.5B 下载 | ModelScope，**988,097,824 字节**（首次截断到 287 MB，`-C -` 断点续传补齐到声明值） |
| 0.5B → `.omniex` | **350,982,976 字节**，290 张量，耗时 **10.8 s** |
| 量化配置 | `{'default':'q4_0','embed':'q8_0','lm_head':'q8_0','norm':'f32'}` |
| payload_ratio | 0.9864 |
| `verify_omniex.py --check-sha` | `[OK] 文件结构合法`（两个模型均通过） |

---

## 4. 性能实测（三个版本对照）

`bench 32 64`，热态（未清 page cache），单位 tok/s。每档 1–2 次采样，抖动约 ±15%。

| threads | v0 原始 | v2 频档聚类 + core_id 去重 | **v3 频档聚类 + 复合键去重** |
|---:|---:|---:|---:|
| 1 | 2.27 | 1.85 / 1.93 | **2.12** |
| 2 | 2.28 | 3.03 / 3.02 | **3.12** |
| 3 | — | 4.47 / 3.84 | **4.60** |
| 4 | 2.33 | 4.65 / 3.96（峰值 5.90） | **3.47 / 3.00** |
| 5 | — | 3.18（错误丢弃 cpu3） | **3.94 / 3.96** |
| 6 | 2.17 | — | — |

`big_cores` 演进：

| 版本 | big_cores | 说明 |
|---|---|---|
| v0 | `[7]` | 90% 硬阈值，只剩 1 个 → 全线程钉单核 |
| v2 | `[7,4,5,6]` | core_id 去重**误删 cpu3** |
| v3 | `[7,3,4,5,6]` | 复合键去重，正确 |

**修复收益（v0 → v3）**：3 线程 4.60 tok/s（**+103%**）；prefill 32 tok 11956 → 3866 ms（**−68%**）。

> 诚实说明：v2 的 4 线程峰值 5.90 tok/s 是四次采样中的最高值，中位约 4.3；
> v3 的 4 线程中位约 3.2。两版差异主要来自运行间抖动与 cpu3 是否参与，
> 每档仅 2 次采样，**不足以定论 v2/v3 谁更快**；但 v3 在 5 线程档的修正（3.18 → 3.96）是明确的。

### 4.1 线程落核实测

修复前（v0）：

```
/proc/19380/task/19380: Cpus_allowed_list: 7
/proc/19382/task/19382: Cpus_allowed_list: 7
/proc/19383/task/19383: Cpus_allowed_list: 7
/proc/19384/task/19384: Cpus_allowed_list: 7
```

修复后（4 线程）：

```
22424: 7   22426: 3   22427: 4   22428: 5
```

### 4.2 上下文长度

| prefill (tok) | 耗时 (ms) | 每 token (ms) |
|---:|---:|---:|
| 16 | 2140.1 | 133.8 |
| 32 | 3533.09 | 110.4 |
| 128 | 14860.52 | 116.1 |
| 256 | 28780.39 | 112.4 |

严格线性，**未见 KV 页复用收益**（`bench` 每次新建 `Qwen2Runner`）。

---

## 5. 正确性验证

| 项目 | 结果 | 判定 |
|---|---|---|
| `test_ops`（C++ 单测） | **11/11 通过** | PASS |
| `tests/run_all.py`（Python） | **12/12 通过** | PASS |
| C++ ↔ numpy（tiny, `[1,2,3]`） | max_abs_diff **5.652e-07** | PASS（阈值 1e-4） |
| C++ ↔ numpy（真实 0.5B, `[9707,1879,0]`） | max **4.125e-05** / mean **8.474e-06** | PASS，top-5 完全一致 |
| 修复前后 logits | **1,477,790 字节逐字节相同**（`cmp`） | 零数值副作用 |
| `.omniex` 结构 | version 1 / flags 0b11 / 64B 对齐 / sha256 一致 | PASS |
| mmap 零拷贝 | `file: 334 MB (mmap)`，无 2× 膨胀 | PASS |

### 5.1 端到端生成（手机纯 CPU，4 线程）

Prompt（16 token）：`<|im_start|>user\n用一句话解释什么是梯度下降。<|im_end|>\n<|im_start|>assistant\n`

输出：

> **梯度下降是一种优化技术，它通过计算学习率对模型的梯度来不断调整模型的参数，以实现模型的最小化或最大化目标。**

英文续写（`[9707,1879,0]`）：
> ` I'm a beginner in Python and I'm trying to create a program that can calculate the sum of`

---

## 6. 缺陷清单（按严重性）

### 6.1 `detect_topology` 90% 硬阈值 → 多线程完全失效（严重，已修）

`core_engine/src/omni_affinity.cpp:39`

```cpp
if (fc.first * 10 >= topo.max_freq_khz * 9) topo.big_cores.push_back(fc.second);
```

SM8550 上 3.187 GHz 与 2.803 GHz 差 **13.7% > 10%**，3 个 2.8G 核被判成小核 → `big_cores=[7]`。
下游 `omni_thread_pool.cpp:24-40` 的 `big_cores[i % size()]` 恒为 7，连调用线程也 `bind_current_thread(7)`。

**修复（v3）**：改为"与已纳入最低频落差 ≤15%"聚类。

### 6.2 去重键必须用 (physical_package_id, core_id)（中，已修）

真机实测 cpu3 = `pkg1/core0`、cpu7 = `pkg2/core0`。只用 `core_id` 去重会把跨簇的独立物理核误判为同核：
v2 实测 5 线程 3.18 tok/s，v3 修正后 3.96 tok/s。

**修复（v3）**：复合键去重，读不到字段时保守保留。

### 6.3 ARM 分支无 NEON（严重，性能主因，未修）

`core_engine/src/omni_ops.cpp:9`

```
// SIMD 分支：x86 用 AVX2（本机实测路径），ARM 的 NEON 留在 v0.4。
```

`vec_dot_q4_0` / `vec_dot_q8_0` 只有 `__AVX2__` 和标量两条路径。README 的"标量参考实现 + NEON 实现逐位对齐测试"与代码现状不符。

tied embedding 使输出层每 token 都要做 **151936×896 的 q8_0 全量标量点积**，这是 8 Gen 2 上只有 2–6 tok/s 的根本原因。

**优化建议（未实测）**：`vdotq_s32`（ARMv8.2 dotprod，SM8550 支持）改写 q8_0；`vfmaq_f32` 改写 q4_0 反量化乘加；lm_head 改分块 argmax 或 top-k 近似。

### 6.4 文档与实现不符（低）

| 位置 | 文档写的 | 实测 |
|---|---|---|
| README 测试数 | Python 11/11 | **12/12** |
| README 对齐精度 | 真实 0.5B 9.5e-05 | **4.125e-05**（更好） |
| README 模型体积 | 380 MB / 351 MB 两处不一致 | **351.0 MB** |
| README NEON | "NEON 实现逐位对齐测试" | **ARM 无 NEON，纯标量** |
| docs/android.md | "约 380 MB" | **351.0 MB** |

---

## 7. 复现步骤

```bash
export LD_LIBRARY_PATH=/data/local/tmp/omp/lib
cd /data/local/tmp/omni

./omni_cli_v3 info qwen05.omniex
# cores     : 8 total, 5 big [7,3,4,5,6]  max_freq=3187 MHz

for t in 1 2 3 4 5; do OMNI_THREADS=$t ./omni_cli_v3 bench qwen05.omniex 32 64; done

(OMNI_THREADS=4 ./omni_cli_v3 bench qwen05.omniex 16 8 >/dev/null 2>&1 &); sleep 3
for t in /proc/$(pgrep omni_cli_v3|head -1)/task/*; do \
  echo "$(basename $t): $(grep Cpus_allowed_list $t/status)"; done

./test_ops
cd /sdcard/omnie && python3 tests/run_all.py
```

---

## 8. 文件清单

| 路径 | 说明 |
|---|---|
| `core_engine/src/omni_affinity.cpp` | **已应用 v3 修复（频档聚类 + 复合键去重）** |
| `docs/patches/omni_affinity.fixed.cpp` | v3 完整文件备份 |
| `docs/patches/topology-fix-notes.cpp` | 修复函数单独摘录 + 设计注释 |
| `docs/benchmark.md` | 原空表已填满真机数据 |
| `docs/device-report/DEVICE_REPORT.md` | 本文件 |
| `docs/device-report/cpu_topology_raw.txt` | `/sys` 原始拓扑 + meminfo + props |
| `docs/device-report/logits_cpp_tiny.txt` | C++ 侧 tiny 模型 logits 原始输出 |
| `docs/device-report/prompt_ids.txt` | 端到端生成用的 16 个 prompt token id |

---

## 9. 未验证项（诚实标注）

| 项 | 状态 |
|---|---|
| Android APK（Kotlin/JNI 壳） | **未构建**——`android_app` 需 Gradle + NDK，本机无 Android SDK |
| 冷启动 TTFT（清 page cache） | 未测，当前数字均为热态 |
| RSS 增量 / minflt | 未采集 |
| `simpleperf` 热点分布 | 未采集 |
| 128k / 32k 长上下文 | 未测（`load(..., 4096, ...)` 上限 4096） |
| NEON 优化收益 | 未实现、未测 |
| v2 vs v3 的性能定论 | 每档仅 2 次采样，抖动 ±15%，不足以区分 |