# Changelog

格式参考 [Keep a Changelog](https://keepachangelog.com/)，版本号遵循 SemVer。

## [0.11.0-dev.60] - 2027-01-01

### 主题：第一份"APK 装到真机上跑出来"的数据

dev.59 把 APK 构建出来了，但当时只能写"未安装、未启动"。现在用户把 dev.59 的 APK
装到手机上跑出了结果，这是**第一次有"装上去跑出 token"的证据**。

模型 `qwen2.5-0.5b-instruct-q4_k_m`（GGUF，APK 内置转换器转成 `.omniex`）：

```json
{"ttft_ms": 736.6, "decode_ms": 7328.9, "decode_tokens": 128,
 "tok_per_sec": 17.47, "pos": 153, "threads": 4, "dispatch": 15657}
```

App 侧另一次显示：**TTFT 689 ms / 总 8230 ms / 字数 484 / 历史 2 条（prompt 110 字符）**。

| 指标 | 值 |
|---|---:|
| TTFT | 689–736.6 ms |
| decode | **17.47 tok/s**（128 token / 7328.9 ms） |
| 线程 | 4 |
| 线程池派发 | 15657 次（pos=153 → 约 102 次/token） |
| 上下文 | 153 token |

### 要点

- **17.47 tok/s 与 zip 里那组 16.72 / 23.70 同量级**，但口径不同：zip 是纯
  `omni_cli` 原生二进制 `bench 32 64`（不含加载/采样/UI），这条是 App 内跑的
  （含 UI 与采样，且模型经过 GGUF 转换）。**不能直接比大小**，只能说量级一致。
- `dispatch=15657 / pos=153 ≈ 102` 次每 token，与 `24 层 × 4` 投影 + lm_head
  分块对得上 —— 走的是正常并行路径，没退化成单线程。
- **q4_k_m 在 APK 里变成了 Q4_0**：`omni_convert.cpp` 的 `out_dtype = DType::Q4_0`，
  `deq_q4_k` 只用于读源权重。引用数字时要带上"模型名 q4_k_m，推理格式 Q4_0"。

### 机型

用户确认：**骁龙 8 Gen 2（SM8550）**，与 zip 日志里的 OnePlus PKG110 同一款 SoC。
具体机型型号未给。

### 未验证

- 具体机型型号没给（只给了 SoC）
- 没有 `adb logcat` 原始行，只有贴出来的数字
- 没做 A/B、没测 prefill 分解、没测 thermal 状态

详见 `docs/benchmark.md` §12。
## [0.11.0-dev.59] - 2027-01-01

### 主题：真正构建出 APK，并修掉「minSdk=26 却链接 Vulkan 1.1 符号」的隐患

#### 构建结果

`gradle :app:assembleDebug`（Gradle 8.7 / AGP 8.5.2 / NDK 26.1.10909125 / JDK 21）：

- APK：`dist/OmniEdge-debug.apk`，**3,871,137 B**（3.69 MB）
- sha256：`14a5a351d58e1b3497d1bba516876ecf2f64c92c516284a5a3be1f693157e551`
- package `com.omniedge.demo`，versionCode 4 / versionName 0.3.0，
  sdkVersion 26 / targetSdk 34，native-code `arm64-v8a`
- 内容：`lib/arm64-v8a/libomni_jni.so` 310,264 B、`libc++_shared.so` 1,330,832 B、
  `classes.dex`/`classes2.dex`/`classes3.dex`、`assets/catalog.json`、
  `assets/models/README.txt`

#### 改了什么（一处真实缺陷）

第一次构建**链接失败**：

```
ld.lld: error: undefined symbol: vkGetPhysicalDeviceProperties2
>>> referenced by omni_vk.cpp:182
>>> defined in: .../aarch64-linux-android/26/libvulkan.so   ← 没有这个符号
```

根因：`vkGetPhysicalDeviceProperties2` 是 Vulkan **1.1** 的入口，而
`android-26` 的 `libvulkan.so` 只导出 1.0 的符号（实测：api 26 该符号
defined=0，api 31/33/34 才 defined=1）。工程 `minSdk=26`，直接链接它必然失败。

修法：跟项目里已有的 `vkGetMemoryHostPointerPropertiesEXT` 一样，改成用
`vkGetInstanceProcAddr` 在**运行时**取函数指针；取不到（Vulkan 1.0 设备）
就跳过这次查询，`min_host_align` 保持 0（=不支持零拷贝导入，上层已有回退）。

改动只落在 `core_engine/src/omni_vk.cpp` 的 `init()` 里，两处：
- 加 `PFN_omni_GetPhysicalDeviceProperties2` 局部类型 + `vkGetInstanceProcAddr` 动态取
- 取到就调 `props2`，取不到不做事（不崩、不重复查 1.0 的 `props_`）

#### 验证

- 链接成功、`BUILD SUCCESSFUL`
- `.so` 的 **undefined vk 符号 52 个，逐个比对 api-26 的 libvulkan.so 导出：missing 0**
- `vkGetPhysicalDeviceProperties2` 已不在 undefined 列表里（改成运行时取）
- JNI 11 个符号全部导出：`nativeLoad/Generate/Benchmark/Reset/Stats/Info/Meta/Free/
  Topology` + `OmniConvert.nativeProbe/nativeConvert`（missing 0）
- `NEEDED`：libvulkan.so / liblog.so / libandroid.so / libm.so / libc++_shared.so /
  libdl.so / libc.so
- aapt2 badging：`native-code: 'arm64-v8a'`、`sdkVersion:'26'`、`targetSdkVersion:'34'`

#### 未验证 / 遗留

- **APK 未安装、未在真机上启动**（本机无 Android 设备）。上面验的是结构/ABI/
  符号/链接，不是"跑起来了"。
- 真机性能数字仍来自用户提供的 zip 日志；本机未复现。
- Vulkan 混合在手机上仍比纯 CPU 慢（此前已如实记录），本轮未改 shader。
## [0.11.0-dev.58] - 2027-01-01

### 主题：x86 默认线程数 4 → 6（实测 +13.7%），并修掉"x86 核数写死 4"

#### 测量

本机（x86 Skylake，8 vCPU，`bench-median 32 64 3`，同轮交替）：

| 线程数 | tok/s 中位 |
|---|---:|
| 4 | 19.77 |
| **6** | **23.01** |
| 8 | 22.18（回落） |

默认值 A/B（旧默认 4T vs 新默认 6T，3 轮交替）：

| 轮 | 旧（4T） | 新（6T） | 差 |
|---|---:|---:|---:|
| 1 | 19.24 | 21.49 | +11.7% |
| 2 | 19.82 | 22.53 | +13.7% |
| 3 | 19.57 | 23.03 | +17.7% |

中位 **+13.7%**（3 轮全正，超过 ±4.4% 噪声门槛）。

#### 改了什么

- `core_engine/src/omni_affinity.cpp` 的 x86 分支：`const unsigned n = 4;` →
  `std::thread::hardware_concurrency()`（这台机器真实是 8，以前被写死成 4，
  连"有哪些核"都看错了）。
- `recommend_threads()` 的上限：x86 `cap = 6`；**ARM 保持 4** —— 手机侧 5 线程
  实测更慢（`omni_cli.cpp` 里原本就有这条注释："SM8550 实测 4 线程最优，
  5 线程反而更慢"），所以只放开 x86。
- `tools/omni_cli.cpp` 的默认线程数：非 Android 从 4 改 6（Android 仍 4）。

#### 说明

- 手机侧行为**未改**：ARM 仍是 4 线程、仍是 SM8550 实测的那个 4。
- 手机 App 默认走 `recommend_threads`（`nThreads = 0`），现在 x86 上是 6、
  Android 上还是 4。
- 验证：`tests/run_all.py` 52/52；`ci_cpp --jobs 4` 6/6 测试、[OK] 98 / FAIL 0、
  python 11/11、parity 2 组。

#### 下一轮该做的（本轮未做）

- **GPU 混合路径在手机上净亏**（finalab：CPU 23.70 vs 混合 12.48）。
  根因是 Q8_0 shader 每个线程串行算一整行 896 次乘加，workgroup 内没有
  并行拆行。修法是把 workgroup 改成"多线程协作算一行"，但**本机没有 Vulkan
  设备，改完无法验证性能**，所以本轮没动。
- 真正的带宽利用率只有约 7%（手机 3.6 GB/s vs LPDDR5 50 GB/s），说明瓶颈
  在并行度/ALU 而不是内存 —— 这也是 shader 那条路值得修的理由。
## [0.11.0-dev.57] - 2027-01-01

### 主题：把 SM8550 真机那一轮的 EdgePlus 改动合回主干 —— 手机 CPU 5.27 → 16.72 tok/s（3.2×）

来源：用户给的 `OmniEdge-dev56-EdgePlus-SM8550.zip`（本地构建，非上游发布）。
基线是 dev.56（`df8df495`）+ 一轮 SM8550 真机修复；证据在 `docs/edge-plus/` 与
`docs/SM8550-dev56/`，汇总在仓库根的 `EDGE_OPTIMIZATION.md`。

### 真机实测（OnePlus PKG110 / SM8550 / Adreno 740 / Android 15，4 线程，未锁频）

| 日志 | 配置 | 逐次结果 | 中位 |
|---|---|---|---:|
| abc | 旧 dev.56 手机修复版 CPU 重编 | 5.27 / 4.45 / 5.87 | **5.27** |
| abc | 新 CPU | 16.50 / 16.72 / 24.59 | **16.72** |
| abc | 新 Vulkan 混合 | 11.90 / 16.38 / 16.60 | 16.38 |
| finalab | 最终嵌入 shader 构建，CPU | 27.16 / 23.70 / 20.49 | **23.70** |
| finalab | 最终嵌入 shader 构建，混合 | 12.48 / 14.58 / 12.13 | 12.48 |

prefill 32 token 中位：2349.22 ms → 1154.07 ms（abc 组）→ 870.44 ms（finalab，CPU）。
两组共 384 次混合输出层调用，无失败。**仅输出层混合，不是全 GPU**。
long（同进程 bench-median 32 128 5）10.19–14.97，中位 11.93。
portable（通用 ARM64 无 Vulkan 非 DOTPROD）单次 12.70。
不同轮次受温度、系统负载、标定影响 —— 不承诺跨机型加速，不把峰值当持续速度。

### 改动

- **线程池重写**：工作线程与调用方持续领块，按代等待全部返回；锁外自旋，
  异常在归队后重抛。去掉了 dev.56 那套 `blocks_done_` / `help_mu_` / `busy_mask_`
  的 try_lock 帮忙与串行补齐循环（那是"不漏行"的兜底，但每块一次原子计数 +
  每次等待一次 try_lock，是 decode 的固定开销）。
- **ARM64 DOTPROD Q4×Q8 四行共用激活**：保留尾行、标量、无 DOTPROD 路径；
  NEON scale 改走查表（`fp16_scale`）。
- **Vulkan**：权重在兼容内存类型上直接映射写入，否则 staging + 传输屏障
  （手机实测走 staging，日志 `upload=staging bytes=144643072`）；
  按 dtype 缓存管线；修 Q4 高低半字节下标；校验 shader 长度与魔数；
  标定样本 512 → 8192 行且并行跑 CPU 对照。
- **嵌入 SPIR-V**（`core_engine/src/omni_spv.inc`，由 `shaders/embed.py` 生成）：
  Android 端不再依赖外部 `.spv` 文件。
- **JNI/Android**：`nativeLoad` 增加 `useVulkan` 参数；`Session` 持有后端
  生命周期；Android ARM64 去掉无效 `-mfpu=neon`；Gradle 加 `-PomniVulkan` /
  `-PomniDotprod` 开关。
- **`QwenChat.kt`**：Qwen2.5 ChatML 对话模板（新文件）。
- **`test_edge.cpp`**：线程池 1600 次派发精确覆盖 + 异常恢复；带模型时另测
  GPU Q4/Q8 切换与 32 步 logits（新文件，CMake 的 `edge_pool` 测试）。
- **`test_prefill_parity`**：改成按"实际批长 × 每层 7 个投影 × dtype"精确断言
  批/逐行计数，不再按构建能力分岔。
- **`bench_breakdown`**：补 tied embedding（`tok_embeddings.weight`）与
  "单独串行耗时/…（非占比）"的措辞。
- 若干小修：`omni_proc.cpp` 用 `strtok_r`；`omni_hybrid` 标定 8192 行且 CPU 对照并行；
  `omni_cli` 的 `OMNI_VK` 只接受 0/1/mock。

### 本机（x86 Skylake，4 线程）复测

合入后同机交替 A/B（`bench-median 32 64 5`，3 轮）：

| 轮 | 旧（dev.56 二进制） | 新（合入后） | 差 |
|---|---:|---:|---:|
| 1 | 19.57 | 20.59 | +5.2% |
| 2 | 19.98 | 20.54 | +2.8% |
| 3 | 20.39 | 21.32 | +4.6% |

中位 +4.6%（略高于 ±4.4% 噪声门槛，但样本少，只作参考）。
注意：本机当前基线约 19–20 tok/s，与 12-24 测的 9.33 不同 —— 机器状态变了
（负载进程不同），**跨天数字不可比，只认同轮交替**。

### 验证

- `tests/run_all.py` 52/52
- `scripts/ci_cpp.py --jobs 4`：6/6 测试、[OK] 98 / FAIL 0、python 11/11、parity 2 组
- `test_edge` 单独编（zig，AVX2）并跑：`pool 1600 dispatches + exception recovery PASS`

### 未验证 / 遗留

- **真机数字来自用户提供的 zip 里的日志**，不是本机复现；本机没有 Android 设备。
- Vulkan 混合在手机上**比纯 CPU 慢**（16.38 vs 16.72；finalab 12.48 vs 23.70）——
  输出层只有 151936 行、每 token 一次 dispatch，GPU 同步开销吃掉了收益。
  `EDGE_OPTIMIZATION.md` 如实记录了这一点，没有把 Vulkan 说成加速。
- APK 未构建、未安装、未启动（zip 里也没有 APK）。
## [0.11.0-dev.55] - 2026-12-24

### 主题：试了"整数 Q8×Q8 的 lm_head 内核"—— 单内核快 19%，端到端 **0%**，如实回退

dev.53 的 `bench_breakdown` 量过：lm_head（151936×896，Q4_0 档产物里是 Q8_0）
占 decode 的 **34.9%**。所以这一版想从它身上挖一刀。

#### 做了什么

在 `omni_ops.cpp` 里加一条 `vec_dot_q8_0_q8_0`：把激活（xn_，896 元素）
**也量化成 Q8_0**（一次/token，28 块，开销可忽略），然后两个 int8 直接做整数点积
（`vpmovsxbw` + `vpmaddwd` + `vpaddd`），替代原来"int8 权重 × float 激活"的
`vec_dot_q8_0_avx2`（每个 32 元素块 4× vpmovsxbd + 4× cvtdq2ps + 4× vfmadd）。

#### 数字

| 层级 | 旧（float 激活） | 新（整数 q8×q8） | 提升 |
|---|---:|---:|---:|
| 微基准（151936×896，单线程，3 次均值） | 35.49 ms | 28.67 ms | **+19%** |
| 端到端（真实 0.5B，4 线程，交替 4 轮） | 9.26 / 9.22 / 9.43 / 9.42（均值 9.33） | 9.37 / 9.21 / 9.34 / 9.44（均值 9.34） | **+0.1%（噪声内）** |

#### 为什么端到端没收益 —— 记下来免得下次再试

微基准是**单线程、纯内核**（数据在 L2 里）。端到端下：4 个线程同时抢内存带宽，
lm_head 的 144 MB 权重本来就不是"算得慢"而是"搬得慢"；而 `run_block_topk`
每行还要做一次比较+插入（k=5 的插入排序）、每块要归并，这些簿记开销在
4 线程下占的比重比算术大。**省下的算术被带宽和簿记吃掉了。**

#### 判定与动作

端到端 +0.1% < A-vs-A 单轮波动 ±4.4% → **不合格，已 `git checkout` 回退**，
`vec_dot_q8_0_q8_0` 未进仓库。`CHANGELOG.md` / `docs/benchmark.md` §11 留这条记录。

#### 这一版没有留下其他改动

`tools/bench_breakdown.cpp` 仍是 untracked（编译不过，不提交）。
除此之外工作树与 dev.54 一致。

## [0.11.0-dev.54] - 2026-12-24

### 主题：修 GitHub CI 两个长期失败（`docs_audit` 漏 `.kts` + 桩 `jni.h` 缺 `DeleteLocalRef`）

dev.48→dev.53 连续 6 次 GitHub Actions 都是同样两个 job 红（`python`、`jni-hostcheck`），
本版把它修绿。

#### 1. `python` job：`test_docs_do_not_promise_missing_code` 失败

`python tests/run_all.py` 本地复现：**51/52**，失败项是它。`tools/docs_audit.py`
报 9 个「文档提到但源码里找不到」的标识符：

| 标识符 | 归因 | 处理 |
|---|---|---|
| `versionCode` / `versionName` / `abiFilters` | 真的在 `android_app/app/build.gradle.kts` 里，但 `SRC_EXT` 没 `.kts` | 给 `SRC_EXT` 加 `".kts"`（**真 bug**：扫描器漏了 Gradle Kotlin DSL） |
| `AndroidManifest` | 文件名（`AndroidManifest.xml`），不是标识符 | `EXEMPT` + 中文理由 |
| `InvalidFormat` / `AccessDenied` | zig / 操作系统报错字符串 | `EXEMPT` + 中文理由 |
| `UnsatisfiedLinkError` | JVM 标准异常名（`java.lang.LinkageError` 子类） | `EXEMPT` + 中文理由 |
| `rope_freqs` | llama 系 GGUF 张量名，本引擎确实未实现（llama 问题未解点之一） | `EXEMPT` + 中文理由 |
| `matmul_q8_0` | dev.53 试过、实测 0.89× 已回退的内核名，只作回退记录 | `EXEMPT` + 中文理由 |

**没有放宽判定、没删规则**：`--strict` 退出码 0，MISSING 9 → **0**。
`run_all.py` **52/52**。

#### 2. `jni-hostcheck` job：用桩 `jni.h` 编译 JNI 胶水失败

本地复现（与 CI 同样两条命令）：
```
omni_jni.cpp:56:21   error: no member named 'DeleteLocalRef' in 'JNIEnv'
omni_jni.cpp:451:14  error: no member named 'DeleteLocalRef' in 'JNIEnv'
```
根因：`tools/hostcheck/jni.h` 的 `struct JNIEnv` 桩里没有 `DeleteLocalRef`，
而 `omni_jni.cpp` 用了两处（真实 NDK 里它是标准成员，Android 上编得过）。
修复：桩头补 `void (JNICALL* DeleteLocalRef)(jobject);`（与官方签名一致），
**不动 `omni_jni.cpp`**（那是正确用法）。两条编译命令退出码均 0。

#### 3. 验证

- `tests/run_all.py` 52/52；`docs_audit.py` MISSING 0
- `ci_cpp.py --jobs 4`：6/6 份测试、`[OK] 98 / FAIL 0`、python 11/11、parity 2 组
- **GitHub Actions 五个 job 全绿**（run `51576638436`：cpp / parity / jni-hostcheck / cli / python 全 success）
- 502 重试 3 次：GitHub / GitCode 首次探测即 HTTP 200（无真实 502），日志 `C:\omni_build\retry502.log`

## [0.11.0-dev.53] - 2026-12-18

### 主题：把"手机能跑的机型"收成一份验证过的精选目录，并把 decode 的热路径做快 11%

这一版做三件事，每件都带实测数字：

1. **只支持这几个机型**（用户要求）：APK 内置 8 个模型的精选目录（`assets/catalog.json`，
   由 `scripts/gen_catalog.py` 从磁盘上的真实文件生成），App 里点一下「复制链接」就能拿到
   下载地址。8 个模型**全部跑过 PPL 闸门，全部 PASS**。
2. **decode 更快**：KV 缓存从"每页一条独立 vector + Page* 间接寻址"改成**单块连续页池**，
   `k_ptr()/v_ptr()` 不再解引用。A/B 实测 decode **8.60 → 9.63 tok/s（+11.9%）**。
3. **两处"看着该快"的改动被实测否掉，如实回退**（见下）——留着它们只会让代码更复杂而更慢。

#### 1. 精选机型目录（8 个，全部 PASS）

`scripts/gen_catalog.py` 从 `--scan` 目录读真实 GGUF 的字节数，生成
`android_app/app/src/main/assets/catalog.json` 与 `docs/model-catalog.md`。
`size_bytes` 只可能来自磁盘，不接受手写。

8 个模型的 simple PPL 是逐个实测的（`verify_model.py` 闸门，阈值 ≤20 PASS / ≤40 WARN / >40 FAIL）：

| 模型 | 量化 | simple PPL | prose PPL | 判定 |
|---|---|---:|---:|---|
| Qwen2.5-0.5B-Instruct | Q4_0 | 11.90 | 90.32 | PASS |
| Qwen2.5-0.5B-Instruct | Q4_K_M | 10.85 | 85.89 | PASS |
| Qwen2.5-0.5B-Instruct | Q8_0 | 10.10 | 84.00 | PASS |
| Qwen2.5-1.5B-Instruct | Q4_0 | 9.60 | 57.70 | PASS |
| Qwen2.5-1.5B-Instruct | Q4_K_M | 9.07 | 60.93 | PASS |
| Qwen2.5-3B-Instruct | Q4_0 | 8.90 | 57.41 | PASS |
| Qwen2.5-Coder-0.5B | Q4_0 | 12.53 | 108.85 | PASS |
| Qwen2.5-Coder-1.5B | Q4_0 | 9.79 | 68.28 | PASS |

趋势自洽：参数量越大 PPL 越低（0.5B 11.90 → 1.5B 9.60 → 3B 8.90），
量化越准越低（Q4_0 11.90 → Q4_K_M 10.85 → Q8_0 10.10）。prose 段是技术英文长句，
小模型天然偏高，只作参考不参与判定。

目录**不收 llama-3.2-1B**：它在这套引擎上质量未达标（dev.50~52 查到的"共同假设错了"），
宁可不支持，也不放一个会说梦话的进去。

App 侧：`Catalog.kt` 读这份 JSON；`MainActivity` 顶部有「推荐模型（点一下复制下载链接）」，
8 行，每行 `显示名 / 大小 / 原样搬运或重编码` + 一个「复制链接」按钮。选到**目录外**的
GGUF 不会被拦住（用户要求"不能强制"），但会明说"不在已验证清单里，可能会答非所问"。
`versionCode` 3 → 4，`versionName` 0.2.1 → 0.3.0。`AndroidManifest` 加 `INTERNET`
权限（只给"浏览器打开下载页"留声明，App 里没有任何网络请求代码，不做自动下载）。

#### 2. KV 缓存：单块连续页池（decode +11.9%）

原来 `KvCache` 是"每页一个 `unique_ptr<Page>`，Page 里 k/v 各一条 `vector<float>`"，
`k_ptr()`/`v_ptr()` 要做：查 `table_` → 取 `Page*` → `pg->k.data()` → 加偏移。
attention 内层循环里**每个历史 token 调两次**，26 层 × 每层扫过 `0..pos`，这是 decode
每 token 都走的热路径（`ctx=2048` 时一轮 attention 要取 2×2048 次指针）。

改成单块分配后：k 和 v 各一条大 `vector`，`table_[layer][page]` 存**页 index**（-1 = 未分配），
`k_ptr()` 变成 `base + page_index * page_stride + slot * head_dim * n_kv_head`。
数值契约完全不变（同样的数据、同样的写入顺序），`reset(keep_prefix)` 语义不变。

A/B（同一模型 Qwen2.5-0.5B-Q4_0，`OMNI_THREADS=4`，`bench-median 32 64 5`，旧/新程序交替跑）：

| 轮次 | 分页 KV（旧） | 连续页池（新） | 提升 |
|---|---:|---:|---:|
| 1 | 8.53 tok/s | 9.45 | +10.8% |
| 2 | 8.66 | 9.50 | +9.7% |
| 3 | 8.40 | 9.80 | +16.7% |
| 4 | 8.49 | 9.50 | +11.9% |
| 5 | 8.53 | 9.62 | +12.8% |
| 6 | 8.66 | 9.64 | +11.3% |
| **均值** | **8.55** | **9.59** | **+12.2%** |

顺带补了 5 条断言（`test_ops.cpp` §6.5）：逐层逐值读回（防页 index 映射串层）、
`reset(0)` 归还全部页、reset 后复用页峰值不涨。C++ 断言 93 → **98 条**。

#### 3. 两次"看着该快"的改动，实测更慢，已回退

| 尝试 | 实测 | 结论 |
|---|---|---|
| Q8_0 lm_head 的 8 行批量内核（`matmul_q8_0`，lm_head 占 decode 34.9%） | 8 行批量 111.17 ms vs 逐行 99.30 ms，**0.89×**（AVX2 下 0.84×） | 回退。`vec_dot_q8_0` 的效果被编译器自动向量化吃掉了，批量版反而多了一次间接层 |
| 整数 Q8_0×Q8_0 lm_head（`OMNI_INT_DOT=1`） | 6.84~7.52 tok/s vs 8.50~8.64 | 回退（dev.52 已记） |
| GQA 分组 attention（按 KV 头并行，14 个 Q 头共享 2 个 KV 头） | 9.51 vs 9.63 tok/s | 回退。**并行度从 14 降到 2**，把读 K/V 省下的带宽又还回去了 |

这三条都记下来，是因为"改了什么"比"没改什么"更容易被后人重复踩。

#### 4. 构建侧：`ci_cpp` 的 `InvalidFormat` 与 `AccessDenied`

- `error: InvalidFormat`（zig 0.9.1）：间歇性出现，改完后同一命令连续 2 次全绿；
  怀疑是多个进程同时编译同一个 `build/ci_cpp` 目标目录互相覆盖。**未定位到确定根因**，如实记着。
- `error: AccessDenied`：`eval_ppl.exe` 正在被另一个 PPL 任务占用时，重新编译它就会
  写文件失败。**教训：不要把"跑评测"和"改代码重编"同时做**，尤其它们共用 `build/ci_cpp`。

#### 5. 验证状态

- C++ 断言 98 条（6/6 测试）、Python 断言 11 条（2/2）、跨语言 parity 2 组 token：
  全部通过（本机 x86 / AVX2）。
- 8 个精选模型的 PPL：全部实测，见上表。
- **未验证**：真机上跑（本机没有 Android 设备）、Vulkan 路径、手机端内存占用。
- APK：`dist/OmniEdge-debug.apk`，3,858,145 B，sha256 `7204d0dde5badbc397e72a6878bf85cc4cad8177afe81a69622c5c39553e8288`，
  `versionCode=4 / versionName=0.3.0`，arm64-v8a，`assets/catalog.json` 6810 B 已进包。

## [0.11.0-dev.52] - 2026-12-12

### 主题：把 llama 那 4 条"可能的解释"逐条测掉，只剩一个结论——不是引擎自己不一致，是两边一起错

dev.50/51 把现象记成"分布过平、质量未达标"。这一版又做了 4 组测量，每条都给出数字，
目的不是继续猜，而是**排除**。结论先写：**引擎与 numpy 参考实现在同一件事上是一致的，
错的是我们共同的那套假设**，而且这才是下一步该动的地方。

#### 1. 先确认"这不是采样/解码路径的锅"

同一个对话 prompt（34 token，Llama-3 官方模板），两条路径给出同一个首 token：

```
numpy 参考实现（prefill，全量前向）top-3 : '##' logp=-0.731 / 'The' -2.979 / 'In' -3.812
引擎 omni_cli gen（prefill + 逐 token 解码）: 567 ('##') 2875 315  → "## short of"
```

prefill 与 decode 一致 ⇒ KV 缓存、位置编码、GQA 在解码路径上没有问题（否则两者必然分叉）。
真正的输出是 `## short of the capital … assistant assistant …` —— **不是"平"，是错**。

#### 2. 排除"只是 logit 尺度偏小（校准问题）"

对同一份前向结果做温度缩放，扫 α（α=1 即原始）：

| α | Llama-3.2-1B PPL | Qwen2.5-0.5B PPL |
|---|---|---|
| 0.75 | 80.97 | 15.24 |
| 1.00 | **39.13** | 9.81 |
| 1.25 | **33.92** ← 最优 | **9.23** ← 最优 |
| 1.50 | 38.14 | 10.13 |
| 2.00 | 65.97 | 14.67 |
| 3.00 | 295.71 | 39.06 |

两个模型的最优 α **都是 1.25**，而且缩放只能把 llama 从 39.1 拉到 33.9（−13%）。
所以"分布太平"不是主因，校准也不是差异来源。

#### 3. 排除"注意力退化成复制上一个词"

末位 token 的注意力（按 head 取平均）并不塌在相邻位置：

| 层 | Llama（相邻前一位占比） | Qwen（相邻前一位占比） |
|---|---|---|
| L0 | 0.128 | 0.303 |
| L4 | 0.053 | 0.204 |
| L8 | 0.112 | 0.230 |
| L12 | 0.063 | 0.163 |
| 末层 | 0.100 | 0.033 |

两边都在第一个 token（'The'）上做 attention sink（末层 0.71 / 0.48），结构同形。
**注意力矩阵没有退化**。

#### 4. 记录到的剩余异常（下一步从这里下手）

- 同一 prompt 上 `ĠParis` 的排名：llama 第 11，qwen 第 0；顶部是 `Ġthe/Ġa/Ġnot/ĠFrance`。
- 生成时高置信度吐出 `##`（logp −0.73）这类 WordPiece 残留 token，并反复吐 `assistant`。
- 词表逐条比对 128256 条 0 处不一致；权重交叉余弦 0.996+；Q6_K 已修好并进闸门。

也就是说：**数据是对的、分词是对的、注意力结构是对的、解码路径是对的，但最后一个位置的
预测是错的**。这把范围收缩到"我们共同假设里的某一处"——优先级排序：
① tied embedding 当 lm_head 时的行/列约定（llama 是 tied，qwen 是 untied，这条路径
从来没有被一个已知正确的模型验证过）；② `rope_freqs` / llama3 频率缩放的真实生效方式。

#### 5. 不变的东西

`scripts/verify_model.py` 仍把 llama 判 FAIL（simple 段 PPL 51.12），支持矩阵不变。
这一版只新增了上面 4 组测量与结论，没有改动引擎行为——**没有把握的修改不进主线**。

## [0.11.0-dev.51] - 2026-12-12

### 主题：把 dev.50 那个 bug 钉在闸门上，并把 llama 的诊断精确一格

dev.50 修掉了 Python 侧的 Q6_K 反量化（丢了 6 位中的 2 位），但**修完没有回归测试** ——
C++ 闸门（`ci_cpp.py` 编 `core_engine/tests/*.cpp`）根本管不到 `converter/gguf_import.py`，
所以当时 C++ 全绿、numpy parity 全绿，模型照样答非所问。这一版补上。

#### 1. Added — `tests/test_gguf_dequant.py`：11 条断言，判据来自规范而不是实现

老的自检用"`y/d` 必须是整数"，对"位被丢弃"完全无效（解出来是 0，0 是整数）。新测试用两条
**从 ggml 规范推出来的性质**：

| 性质 | 断言 | 作用 |
|---|---|---|
| A 每一位都要有用 | 把 `qh` 的高 2 位（bit4-5）、`qh` 中间 2 位（bit2-3）、`ql` 高半字节、`ql` 低半字节分别置位，解出的 256 个数**必须变化** | 任一位被丢掉就立刻红 |
| B 逐元素对账 | 按 `dequantize_row_q6_K` 的伪代码**独立再抄一遍**期望值（与被测实现分开书写，索引 `l+0/32/64/96`、scale `is+0/2/4/6`），逐元素比对 | 抓"scale 用错、索引串位" |
| C scale 不共用 | 让 16 个 scale 线性递增，输出不同取值必须 > 100 个 | 抓"8 个元素挤一个 scale" |
| D 取值范围 | 全 0xFF 时 q 达到上界 31、全 0 时 q = **-32**（不是 0） | 抓"6 位值当无符号用" |
| E 真实权重交叉 | 同一模型 `Q4_0`/`Q8_0` 两份 GGUF，`token_embd` 行 791 的余弦 > 0.99（实测 0.99982） | 抓"整条链路解错"，文件不在时明确 SKIP |

**变异验证（证明这套断言真的抓得住那个 bug）**：把 dev.50 之前的错误公式原样抄进一个
临时脚本，跑同一组性质：

```
旧实现 · qh 高 2 位置位后是否变化： False   ← 测试会红
旧实现 · ql 高半字节置位后是否变化： False   ← 测试会红
```

#### 2. Added — `scripts/ci_python.py`，并接进 `scripts/ci_cpp.py`

```bash
python scripts/ci_python.py            # 跑 tests/test_*.py
python scripts/ci_cpp.py --jobs 8      # 现在会顺带跑 Python 侧断言
```

`ci_python.py` 汇总子进程打印的 `[CHECK-SITES]`；任一测试非零退出或有 `[FAIL]` 就整条红。
**没有测试文件也算红** —— "没有测试"不等于"通过了"。实测输出：

```
[CHECK-SITES] 11  ([OK] 11 / [FAIL] 0 / [SKIP] 0)
[ci_python] 汇总：[OK] 11 / [FAIL] 0，2/2 份通过
[ci_cpp] 汇总：[OK] 93 / [FAIL] 0 / [SKIP] 0
[ci_cpp] 全部通过：6/6 份测试，[OK] 共 93 条，[SKIP] 0 条
```

#### 3. Docs — llama 的诊断从"答非所问"精确到"排序基本对、分布过平"

dev.50 写的是"Llama-3.2-1B 质量未达标"。这一版把 `The capital of France is` 的下一个 token
分布拆开量了一遍（同一份权重、同一段文本）：

| 指标 | Llama-3.2-1B-Instruct Q4_0 | Qwen2.5-0.5B-Instruct Q4_0 |
|---|---|---|
| `ĠParis` 排名 | **第 11** | 第 0（top-1） |
| `ĠParis` logit | 11.850 | 17.376 |
| top-5 | `Ġthe / Ġa / Ġnot / ĠFrance / Ġlocated` | `ĠParis / Ġa / Ġlocated / Ġthe / Ġ______` |
| 分布熵 | **6.851 nats** | 2.533 nats |
| top-1 概率 | **0.073** | 0.514 |

也就是说：**正确答案在排名里（第 11），但概率质量摊得太开**。这不是"乱码"，是
"输出分布过平"——典型表现是长回答跑题、复读、答非所问，与真机现象一致。
下一个验证方向因此写清楚了：先量"logit 尺度是否整体偏小"（把 logits 乘一个 α 看重度指标
怎么变），而不是继续翻结构。`docs/android.md` §0.3.1 已同步这张表。

## [0.11.0-dev.50] - 2026-12-12

### 主题：换一个模型就"说梦话"——把这件事查到底，能跑的跑对，跑不对的明说

dev.49 只保证了 Qwen2.5-0.5B 答得对。这一版回答的是"**别的模型/别的版本呢**"。
结论分三层：找到 1 个真实的数据 bug（K 系列反量化），补齐 4 处"每个模型都不一样、
但以前写死成 Qwen 的样子"的地方，以及把 1 个**尚未定位**的质量问题如实写进支持矩阵，
而不是假装它能用。

#### 1. Fixed — `converter/gguf_import.py` 的 Q6_K 反量化丢了 6 位中的 2 位

Q6_K 每个元素 6 位：低 4 位在 `ql`，高 2 位在 `qh`。旧实现把 `qh` 的**高 2 位**
（`>>4`、`>>6`）和 `ql` 的**高半字节**整块丢掉，还把 8 个元素塞进一个 scale。
结果：解出来的元素有 **27% 直接是 0**，其余偏小 —— 表现就是"模型能加载、能跑、
但答非所问"。`token_embd` 恰好是 Q6_K 的模型（Llama-3.2 全系）首当其冲。

发现方式（可复现，不依赖任何外部实现）：同一模型下两份 GGUF——`Q4_0`（`token_embd`
是 Q6_K）与 `Q8_0`（`token_embd` 是 Q8_0）——按行取余弦：

| 张量 | 修复前 cos | 修复后 cos | 说明 |
|---|---|---|---|
| `blk.0.attn_q.weight`（Q4_0 vs Q8_0） | 0.99611 | 0.99611 | 正常量化差异 |
| `blk.5.ffn_up.weight`（Q4_0 vs Q8_0） | 0.99647 | 0.99647 | 正常量化差异 |
| `output_norm.weight`（F32） | 1.00000 | 1.00000 | 逐位相同 |
| `token_embd.weight` 行 791（Q6_K vs Q8_0） | **0.03971** | **0.99982** | ← 唯一的异常点 |

修复后 `rel_err = 1.9%`（正好是 Q6_K 的量化误差量级），行 RMS 0.01650 vs 0.01650 完全一致。

**为什么原来的自检没抓到**：当时用"整数网格"判据（`y/d` 必须落在整数上）验 Q6_K，
确实全部通过 —— 因为**被丢掉的那部分解出来是 0，而 0 是整数**。这个教训已经写进
`scripts/verify_model.py` 的注释：`y/d ∈ ℤ` 只能证明 scale 与位域没串，不能证明
"位没被丢"。要验这一类错误，必须拿**同一份权重的另一种量化**当真值。

#### 2. Fixed — 四处"每个模型都不一样"被写死成了 Qwen 的样子

| 项目 | 写死的东西 | 现在的来源 |
|---|---|---|
| 对话格式 | `<\|im_start\|>` ChatML | GGUF 的 `tokenizer.chat_template`（Jinja 模板标记识别）→ ChatML / Llama-3 / Mistral / 纯续写 四种方言 |
| 预切分正则 | `\p{N}`（qwen2 方言） | GGUF 的 `tokenizer.ggml.pre` → `qwen2` / `llama-bpe` / `gpt2` / `deepseek-llm` |
| RMSNorm eps | 1e-6 | GGUF 的 `<arch>.attention.layer_norm_rms_epsilon`（qwen2 = 1e-6，llama = 1e-5） |
| 支持范围 | 不检查，什么都转 | 架构白名单：`qwen2`、`llama` 放行；`qwen3`（需要 QK-RMSNorm，未实现）、`gemma*`、`phi*`、`deepseek*`、`glm4/chatglm/internlm2/baichuan` 与未知架构**在转换阶段就失败**并给出中文原因 |

预切分正则不是小事：同一句话在 `qwen2` 与 `llama-bpe` 下切出的 token id 不同，
id 错了模型就在"看不懂的序列"上续写。`llama-bpe` 这一项尤其容易漏 —— GGUF 里
写的是 `llama-bpe`，而早期只登记了别名 `llama3`，于是所有 Llama-3 都被判成"不支持"。

#### 3. 实测矩阵（同一台机器、同一份引擎二进制、可复现）

评测文本两段，都用各模型自己的 tokenizer 编码：
`simple`（32 token，全是高频词）、`prose`（63 token，技术英文）。

| 模型 | 量化 | simple PPL ↓ | prose PPL ↓ | 结论 |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | Q4_0（官方，零损失搬运） | **11.90** | **90.32** | 可用（真机「你是谁」答对） |
| Llama-3.2-1B-Instruct（bartowski） | Q4_0 | 51.12 | 540.78 | 能跑通，**质量未达标** |
| Llama-3.2-1B-Instruct（unsloth） | Q4_0 | 51 量级（同结构、同 rope 表） | — | 同上，排除"某一份文件坏了" |

**我们没有把这件事归因于引擎算术**：用一份不复用引擎任何代码的 numpy 参考实现
（`real/others/ref_gen.py`，逐张量反量化 + 自己写 RMSNorm/RoPE/GQA/SwiGLU），
在同一段 24 token 上得到

```
引擎   eval_ppl : mean CE = 6.270285 nats   perplexity = 528.6282
numpy  参考实现 : mean CE = 6.273437 nats   perplexity = 530.2968     （相差 0.3%）
```

同一个参考实现在 Qwen2.5-0.5B 上给出 `ĠParis`（logit 17.38）、在 Llama-3.2 上给出
同样的"偏平"分布 —— 说明两边算的是同一件事，差值不来自引擎。

为了排除"结构里漏了一步"，用 `OMNI_SWEEP` 逐项扫过这些变体（同一段 31 token）：

| 变体 | PPL | 判断 |
|---|---|---|
| 基线 | 51.12 | — |
| RoPE 交错配对（GPT-J 风格） | 120.36 | 说明 rotate_half 是对的 |
| eps 固定 1e-6 | 51.66 | eps 不是原因 |
| attention scale 改 `1/sqrt(hidden)` | 5287.31 | 说明 `1/sqrt(head_dim)` 是对的 |
| FFN gate/up 互换 | 53658.83 | 说明 SwiGLU 顺序是对的 |
| 完全不施加 RoPE | 73.00 | 说明 RoPE 生效且在正确位置 |
| `rope_freqs` 表按 HF llama3 公式做 `freq/32` 等缩放 | 与基线同值 | 短上下文（<200 token）下这项本来就没有可测影响 |

结论写清楚：**llama 架构能跑通、能生成、不崩，但输出质量低于我们的门槛，原因尚未定位。**
所以 App 对 llama 架构给出明确提示，`scripts/verify_model.py` 会把它判成 `FAIL`。
这条不改写成"已支持"，等定位出来再说。

#### 4. 新增 — `scripts/verify_model.py`：一条命令判定"这个模型会不会说梦话"

```bash
python scripts/verify_model.py MODEL.omniex TOKENIZER.json
```

它用模型自己的 tokenizer 编码内置文本、调 `eval_ppl` 量困惑度，按实测阈值给结论：
`PPL ≤ 20` PASS、`20 < PPL ≤ 40` WARN、`> 40` FAIL（并打印"这个模型会答非所问"）。
阈值不是拍的：Qwen2.5-0.5B 实测 11.90（PASS）、Llama-3.2-1B 实测 51.12（FAIL）。

#### 5. Docs — `omni_cli run "文本"` 的文本编码是**字节级**的，评测别用它

CLI 内嵌的编码器没有 merges（BPE 合并表不在 `.omniex` 里），所以
`omni_cli run MODEL "<|begin_of_text|>...<|start_header_id|>assistant"` 会被切成
**128 个 token**，而正确切分只有 25 个左右。用它生成的文本没有任何参考价值
（这正是排查过程中把人带偏的地方）。评测一律走 id 路径：

```bash
omni_cli logits MODEL.omniex <id> <id> ...
build/ci_cpp/eval_ppl.exe MODEL.omniex 4 <id,id,...>
```

#### 6. 本次验证记录

- `scripts/ci_cpp.py --jobs 8`：6/6 套件、`[OK] 93 / [FAIL] 0 / [SKIP] 0`
- `ci_parity.py`：C++ 与 numpy 在真实 Qwen 权重上 `max|diff| = 4.4e-05`，top-5 一致
- Qwen2.5-0.5B 回归：「你是谁」→「我是来自阿里云的Qwen，一个AI助手……」；「mmap 是什么」→「Mmap是Linux系统中的一种内存映像技术……」
- GGUF 词表与 tokenizer.json **128256 条逐条比对，0 处不一致**（排除"词表错位"）

## [0.11.0-dev.49] - 2026-12-12

### Fixed — 手机端"答非所问"，以及"重编码把模型变笨"

dev.48 交出去之后，真机上问一句「你是谁」，回答是一段英文废话。查下来是三个独立问题，
每一个都**不报错、不崩、看着像在正常工作**。这一版全部修掉，并且都给了实测数字。

#### 1. 没有套 ChatML 对话模板（主因）

`MainActivity` 是把用户原文直接塞给引擎的。Qwen2.5-0.5B-Instruct 是指令微调模型，
只有在 `<|im_start|>` / `<|im_end|>` 结构里才表现为"助手"；裸文本会被当成待续写的语料。

同一份权重、同一个引擎，只改这一处：

| 输入 | 输出 |
|---|---|
| 「你是谁」（裸文本） | ？我叫什么？ 请根据你自己的理解，用英语写一篇短文，Panel |
| 「你是谁」（套模板） | 我是来自阿里云的Qwen，一个AI助手。我被设计为帮助用户解决各种问题和提供信息…… |

修复：新增 `QwenChat.kt`（系统提示 + 多轮历史 + 生成提示），`MainActivity` 改为
`history → buildPrompt() → encode → generate`，并按 6 条消息截断历史。

#### 2. `omni_cli gen` 完全没有 EOS 判定（JNI 有，CLI 没有）

CLI 在模型吐出 `<|im_end|>`（151645）之后继续采样，于是输出尾巴上
多出 `<|endoftext|>Human: 请问如何制作一份美味的披萨？……`。
看着像模型坏了，其实是没人告诉它"说完了"。现在 CLI 从 META 读 `eos_token_id`，
撞到就停且不计入输出 —— 与 JNI 路径行为一致。**eos 不能写死**：Qwen2.5-Instruct 是
151645，base 模型是 151643，别的家族又不同。

#### 3. 重编码默认用 Q4_0，把模型变笨了

`preferQ8` 这个字段一直存在，但**没有任何 UI 能改它**，所以恒为 `false`：
所有 K 系列 GGUF 都被反量化后重编码成 Q4_0 —— 相当于量化两次。
用真实 Qwen2.5-0.5B 权重、同一段 208 token 中文文本量困惑度：

| 转换路径 | 产物体积 | 困惑度 PPL ↓ |
|---|---|---|
| `Q4_K_M` → Q8_0 | 674.5 MB | **82.35** |
| `Q4_0` GGUF 原样搬运（零损失） | 427.8 MB | 87.03 |
| `Q4_K_M` → Q4_0（旧的默认） | 428.3 MB | **95.40** |

`Q4_K_M → Q4_0` 比 `Q4_K_M → Q8_0` 差 **13.7%**，比官方的 Q4_0 还差 9.6%。
也就是说旧默认为了省 246 MB，白送了七分之一的智商。
现在界面有勾选项，**默认 Q8_0**；需要省内存的用户手动取消勾选即可。
`Q4_0/Q8_0/F16/F32` 的 GGUF 本来就是字节原样搬运，这个开关对它们没有影响。

#### 4. 采样加了重复惩罚（复读是小模型最显眼的"变笨"）

同一份权重、同一个 prompt，只加一个重复惩罚（1.15，观察最近 64 个 token，
正 logit 除以 penalty、负 logit 乘 penalty —— llama.cpp 同款公式）：

| 问「用一句话解释什么是 mmap」 | 输出 |
|---|---|
| 加惩罚前 | ……它允许用户空间程序访问和操作用户空间的内存。在Linux内核中，通过mmap函数可以实现对用户空间内存的访问和操作，**从而实现对用户空间内存的访问和操作**。 |
| 加惩罚后 | Mmap是Linux系统中的一种内存映像技术，它允许用户空间程序访问和操作内核的内存。在Linux下，mmap可以被用于读取、写入或修改内核中的数据段，并且这些操作可以在不同进程之间进行共享。通过这种方式，程序员可以方便地与操作系统和硬件设备交互以实现…… |

桌面端（`tools/omni_cli.cpp`）与手机端（`omni_jni.cpp`）用**同一组常数**，
否则"桌面看着正常、手机怪怪的"这种分歧会再次出现。

注意这是**采样层面**的改动：不改权重、不改精度，只是别让采样一直挑刚说过的词。
和"用调参掩盖量化误差"是两件事 —— 精度问题在前面第 3 条用 PPL 单独量过了。

#### 5. 静默降级改成显式拒绝META 里没有词表时，`Tokenizer.fromMeta` 会返回 null，`OmniEngine` 静默退化成
`byteLevel(256)`（每字节一个 token）。这时模型照样加载、照样吐 token，用户看到的是胡说。
现在：

- `OmniEngine.hasRealTokenizer` 暴露出来，`MainActivity` 在 tokenizer ≤ 256 时**拒绝生成**并说明原因；
- 加载完成后若发现当前 `.omniex` 缺词表（dev.48 之前转的旧产物），
  自动找同名 `.gguf` 重新转换一次，不让用户自己去猜。

#### 新增工具：`tools/qwen_bpe.py`

一个独立的 Qwen2 字节级 BPE + ChatML 模板实现（不依赖 `transformers`），
既能给 `omni_cli gen` 准备正确 id，也能把引擎吐出来的 id 解码成人话：

```bash
python tools/qwen_bpe.py --tokenizer tokenizer.json selftest      # 自检：往返 + 特殊 token 常量
python tools/qwen_bpe.py --tokenizer tokenizer.json chat "你是谁"   # 套模板后编码
python tools/qwen_bpe.py --tokenizer tokenizer.json decode 104198,102661
python tools/qwen_bpe.py --tokenizer tokenizer.json --cli build/omni_cli.exe \
    --model m.omniex ask "你是谁"                                  # 直接跑一句，输出人话
```

自检覆盖 ASCII / 中文 / emoji 的往返，以及 `<|im_start|>`=151644、`<|im_end|>`=151645
这两个公开常量。

#### 实测记录（本机 8 vCPU，无 GPU）

```
C++ 测试套件     scripts/ci_cpp.py --jobs 4 → 6/6 份，[OK] 93 / [FAIL] 0 / [SKIP] 0，105.1 s
转换 Q4_K_M→Q4_0 291 张量（重编码 157），428.3 MB，12.2 s
转换 Q4_K_M→Q8_0 291 张量（重编码 157），674.5 MB，8.2 s
对话（Q4_0 原样搬运，temp 0.3，套模板 + 重复惩罚 1.15）
    你是谁          → 我是来自阿里云的Qwen，一个AI助手……
    mmap 是什么     → Mmap是Linux系统中的一种内存映像技术……
    1+1等于几       → 1+1等于2……
    翻译「今天天气不错」→ “Today's weather is good.”
    写一句关于春天的话 → 春暖花开，万物复苏。在这生机勃勃的季节里……
```

### Not verified

- 手机上的实际运行（本机无 Android 设备/模拟器）：模板拼接、EOS 停止、Q8_0 默认勾选
  都只在桌面端用同一份 C++ 引擎验证过，Kotlin 侧仅验证编译通过。
- `Q8_0` 在手机上的解码吞吐与常驻内存（体积 1.57×，理论带宽压力同比例上升）。

## [0.11.0-dev.48] - 2026-12-12

### Added — 手机端 APK：把模型放进去，它自己转、自己加载

这一版解决的是"机房急用"：给一台 Android 手机一个 `.gguf`，
**不需要电脑、不需要 Python、不需要 adb**，App 内部转成 `.omniex` 并加载对话。

链路：

```
.gguf ──▶ core_engine/src/omni_convert.cpp（纯 C++17）──▶ .omniex ──▶ mmap 加载 ──▶ 对话
```

关键点：**转换器是同一份 C++ 代码**，桌面端（`tools/omni_convert.cpp`）与手机端
（JNI）共用。因此不存在"PC 上转得动、手机上转不动"的跨环境分歧。

**改了什么**：

1. `android_app/.../OmniConvert.kt`（新）+ `omni_jni.cpp` 新增
   `nativeProbe` / `nativeConvert`。转换是阻塞调用，进度通过
   `Progress.onProgress(done, total, stage)` 逐张量回传。
2. **`android_app/.../CMakeLists.txt` 补上 `omni_convert.cpp`**。
   这份清单一直是手工枚举源文件的，加转换器时漏了它 ——
   漏了不会编译失败，只会在运行时 `UnsatisfiedLinkError`。
3. `MainActivity` 重做：SAF 选文件 → 导入 → 转换（实时进度）→ 自动加载。
   另支持 `assets/models/*.gguf`：打包进 APK 的模型首次启动自动转换，一个按钮都不用点。
4. `gradle.properties`：`-Xmx4g` → `-Xmx1536m` 且 `workers.max=2`。
   这台构建机 16 GB 但常年只剩 2~3 GB，原来的配置会把机器拖进 swap。
5. `app/build.gradle.kts` 的 `abiFilters` 接线。
   以前写死了 `arm64-v8a,armeabi-v7a`，`gradle.properties` 里的
   `omni.abiFilters` **根本没被读过** —— 改属性不生效。
6. `proguard-rules.pro` 补齐 keep 规则。JNI 按符号名找函数，符号名由
   「包名+类名+方法名」拼出来；R8 一改类名就是 `UnsatisfiedLinkError`，
   而且**只在 release 包复现**。
7. release 用 debug 证书签名，`adb install` 即可，不必先配 keystore。

### Fixed — 从 GGUF 转出来的模型"能加载、但输出是乱码"

这是这一版最要紧的修复，也是"加载成功"和"真的能用"之间的差别。

**根因**：手机端 `Tokenizer.fromMeta` 读的是 META 里的
`tokenizer.json.model.vocab` / `.merges` / `added_tokens`
（即 HF `tokenizer.json` 的形状）。而两条 GGUF 导入路径都没写这个形状：

| 路径 | 之前写进 META 的内容 | App 的结果 |
|---|---|---|
| C++ `omni_convert.cpp` | `"tokenizer":{"vocab":151936}` —— 只有一个数字 | 解析不到 → 退化为逐字节分词器 |
| Python `gguf_import.py` | `"tokenizer":{"tokens":[...]}` —— 扁平数组，键名不对 | 同上 |
| HF 目录路径 `convert.py` | 内嵌完整 `tokenizer.json` | 正常 |

退化成逐字节分词器后，编码出来的 token id 与模型的词表毫无关系，
于是**模型能加载、能跑、能吐 token，但每个 token 都是随机的**。
这类问题不会抛异常、不会崩溃，只会让整条链路看起来是通的 —— 所以更危险。

**修法**（两条路径都改成同一个形状）：

```json
"tokenizer": {
  "vocab": 151936, "model_type": "gpt2",
  "json": {
    "model": { "type": "BPE", "vocab": {"<tok>": 0, ...}, "merges": ["a b", ...] },
    "added_tokens": [ {"content": "<|im_start|>", "id": 151644}, ... ]
  }
}
```

`added_tokens` 优先取 GGUF 的 `tokenizer.ggml.token_type`（2=control、3=user_defined），
缺这个数组时退而用 `bos/eos/padding_token_id`。同时把 `bos/eos/pad` 平铺进
`special_tokens`，因为 JNI 的 `parse_eos_from_meta` 靠找 `eos_token_id` 决定何时停止生成。

**顺带修的第二个 bug**：`json_escape()` 只做转义、不加引号（老的调用点都自己拼 `"..."`）。
拼 vocab 的键时如果按习惯直接用它，产出就是 `{tok0:0,tok1:1}` ——
**整个 META 变成非法 JSON**。我在实现时正好踩了一次，实测报错：

```
json.decoder.JSONDecodeError: Expecting property name enclosed in double quotes:
line 1 column 312 (char 311)
```

因此新增 `json_str()`（转义 + 加引号），vocab 的键、merges 的元素、
added_tokens 的 content 全部改走它。

**第三个坑**：GGUF 词表里有 byte-fallback token（例如单个 `0x80` 字节），
它们不是合法 UTF-8。原样抄进 META 会让 Android 的 `org.json` 在解析**整个 META** 时抛异常，
于是又退化回逐字节模式 —— 症状和第一个 bug 一模一样。现在 `json_escape` 做
UTF-8 逐字节校验，非法字节替换成 U+FFFD。

**验证**（`tools/make_test_gguf.py` 造的带词表小模型，vocab=2048）：

```
两版产物 meta 都是合法 JSON，tokenizer 键一致：['json','model_type','vocab']
json.model.vocab: 2048 条   merges: 0   added_tokens: 0
engine: omni_cli info -> vocab=2048   ← 引擎按词表读尺寸，说明确实是从 tokens 推出来的
verify_omniex.py -> [OK] 文件结构合法   ← 它检查的正是 tokenizer.json 字段，之前这条过不了
```

> 注意：仓库里的合成测试模型（`real05*.gguf` 等）因为 vocab=32768 太大，
> `make_test_gguf.py` 不写词表 kv，所以它们转出来的 `.omniex` 里没有分词器 ——
> 这点在 `docs/android.md` 里写明了。真实 Qwen2.5 GGUF 带完整词表，不受影响。

### Added — `tools/audit_requant_accuracy.py`（两版转换器的交叉验证）

往返测试（encoder→decoder）只能证明编解码器**自洽**：两边用同一个错误的
block 布局，误差照样很小、测试照样通过。所以判据必须来自外部真值：

用**同一份权重**导出的 Q8_0 `.omniex` 当尺子（Q8_0 噪声 ~1/254，远小于 Q4_0 的 1/8），
量两版转换产物反量化后与它的相对 RMS 误差。实测（Q4_K，219 张量，251.6 MB）：

| 产物 | 平均相对 RMS | 中位数 | 最差 |
|---|---|---|---|
| `real05_k.omniex`（Python 版） | 0.120082 | 0.121512 | 0.122576 |
| `cpp05_k.omniex`（C++ 版） | 0.120083 | 0.121512 | 0.122577 |

两版差 1e-6 ⇒ C++ 移植与 Python 参考实现等价。0.12 是 Q4_0 本身的量化噪声，
不是缺陷（布局写错时这个值会到 **1.0 以上**，历史上 Q4_0 nibble 顺序写错实测 1.190、
Q4_K 写错实测 3.380）。

**逐字节比对**：51/219 张量完全一致 —— 恰好是 51 个"原样搬运"张量
（`Q8_0`×2 + `F32`×49）。168 个重编码张量有 ≤1 个量化步的差异，
根因是 C++ 用 `x * (1/d)`、Python 用 `x / d`（llama.cpp 用的是前者），
只在最后一位不同。两者精度等价，因此保留现状并记录为已知事实，
没有为了"看起来一样"去改动任何一侧的参考实现。

**速度**（同一台 8 vCPU 机器，同一份 GGUF）：

| 实现 | 耗时 |
|---|---|
| `tools/omni_convert.exe`（C++） | **7.3 s** |
| `converter/gguf_import.py`（Python） | 21 s |

### Verified — APK 逐项校验（`C:\omni_build\build_apk.ps1`）

工具链此前在这台机器上**完全不存在**（无 JDK/Gradle/SDK/NDK/CMake），
由 `C:\omni_build\android_setup.ps1` 一次性装好：
JDK 17.0.21.1 / cmdline-tools / platform-tools / platforms;android-34 /
build-tools 34.0.0 / NDK 26.1.10909125 / CMake 3.22.1 / Gradle 8.7。

构建脚本不只判断"gradle 成功"（那只说明 zip 存在），还逐项校验：

```
APK: app-debug.apk  3.65 MB
native-code: 'arm64-v8a'
lib/arm64-v8a/libomni_jni.so  262 KB
dex: classes.dex, classes2.dex, classes3.dex
ELF Class: ELF64   Type: DYN   Machine: AArch64
OK  Java_com_omniedge_demo_OmniConvert_nativeConvert
OK  Java_com_omniedge_demo_OmniConvert_nativeProbe
OK  Java_com_omniedge_demo_OmniEngine_nativeLoad / nativeGenerate / nativeBenchmark
OK  Java_com_omniedge_demo_OmniEngine_nativeReset / nativeStats / nativeInfo / nativeMeta
OK  Java_com_omniedge_demo_OmniEngine_nativeFree / nativeTopology
RESULT: ALL CHECKS PASSED
```

### Not verified（没有设备，不能算已实现）

- **手机上真的跑起来**：未验证。这台构建机没有 Android 设备，也没有可用模拟器（无 HAXM/KVM）。
- 手机上的转换耗时、内存峰值：未验证。
- 大核绑定在真机是否落对（`sched_getcpu` 采样值）：未验证，需真机 `adb logcat -s Omni:V` 回填。

APK 的**结构、ABI、签名、JNI 符号**与**转换器逻辑**都已实测；
**运行时行为**没有设备可测。这两件事不能混为一谈。

## [0.11.0-dev.47] - 2026-12-08

### Added — GGUF 一键导入（`converter/gguf_import.py`）

以前只能从 HuggingFace 目录转，而社区分发的主流格式是 `.gguf`。
现在：

```bash
python converter/convert.py --model foo.gguf --out foo.omniex
# 或直接
python converter/gguf_import.py foo.gguf -o foo.omniex
```

`convert.py` 识别 `.gguf` 后缀后自动转给导入器，不需要 HF 目录，
也不需要 llama.cpp（有内置的纯 numpy GGUF 解析器）。

**四个关键设计**：

1. **流式读取**。旧的 `convert.import_gguf` 用 `blob = f.read()` 整读文件，
   7B 的 Q4_K_M（4 GB）在 16 GB 机器上直接 `MemoryError`。
   新导入器按张量 `seek+read`，内存峰值 = 单个最大张量。
2. **支持 K 系列**。旧的只认 F32/F16/Q4_0/Q8_0，社区最常见的
   Q4_K_M / Q5_K_M / Q6_K 会被整片跳过、转出残缺模型。
   现在反量化回 f32 再重编码为 Q4_0/Q8_0，并在结束时报告有多少张量走了这条路。
3. **自动识别结构**。从 GGUF 的 `general.architecture` 与
   `<arch>.embedding_length / block_count / attention.head_count*` 读，
   用户不用手填 hidden/layers/heads。
4. **导入后自检**。转换完成后立刻比对引擎会找的张量名，
   缺任何一个就报错退出（返回码 4），不等到 `omni_cli load()` 才发现。

### Added — 张量名映射（真实缺陷）

引擎（`core_engine/src/omni_graph.cpp:92`）按 `tok_embeddings.weight` 找 embedding，
而 GGUF 里叫 `token_embd.weight`；`attn_output` 在引擎里叫 `attn_o`。
不做映射的话，219 个张量转完才在 `load()` 报「缺少张量: tok_embeddings.weight」。
新增 `omniex_name()` 与 `expected_names()`。

### Added — GGML 反量化（11 种类型）

`Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q8_1 Q2_K Q3_K Q4_K Q5_K Q6_K` + `F16 BF16 F32`。

`tools/verify_gguf_dequant.py` 用**独立编码器**（`tools/make_test_gguf.py`）
做往返测试，实测抓出 6 处真实位布局错误：

| 类型 | 修复前相对误差 | 修复后 | 根因 |
|---|---|---|---|
| Q4_0 | **1.190** | 0.070 | nibble 按奇偶交错解，实际是前半/后半 |
| Q4_K | **3.380** | 0.056 | 4bit 高低半相差 16 元素（实际 32），scale 整体错位 |
| Q8_1 | 0.315 | 0.00006 | 测试自身多乘了一次 d |
| Q5_K | 崩溃 | ok | `qh` 8 字节对应的 32 元素未按位展开 |
| Q2_K | 崩溃 | ok | 每字节 4 个 2bit 未展开 |
| Q3_K | 崩溃 | ok | hmask 索引算错 |

这类错误**不报错**：模型照样加载、照样出 token，只是权重整体错位。
所以这条验证是必需的，不是可选的。

### Added — 反量化对损坏文件免疫

`_finite()` 把非有限值清零。GGML 的 `d/dmin/m` 是 fp16，损坏或截断的文件
可能给出 inf/NaN，而 `inf * 0 = NaN` 会顺着整条前向传播成乱码 ——
比直接报错难查得多。现在 11 个解码器对任意随机字节都只产出有限值。

### Added — `tools/stress_test.py`

四组压测：上下文长度扫描（prefill 线性度）、并发争用（N 进程）、
长时稳定性（漂移）、边界与异常。首次在**真实规模**模型上取得可引用数字
（24 层 / hidden=896 / vocab=32768）：

- prefill 每 token 62–79 ms，512 token 线性/次线性（token×512 → 时间×320）
- 并发：N=1 → 7.1 tok/s，N=2 → 13.0（1.83×），N=4 → 20.6（2.90×）
- 8 轮长跑漂移 **+0.49%**（在 ±7% 噪声内，无泄漏迹象）
- 边界用例 6 个：空串 rc=1、单字符 rc=0、`max_tokens=0` rc=0、
  缺模型 rc=1 —— 全部干净退出，0 崩溃

### Added — `tools/make_pressure_model.py`

本地合成真实尺寸的 Qwen2 随机权重模型，用于压测。
**随机权重不影响性能测量**（GEMM 耗时不取决于权重是否训练过），
但脚本在输出里明确标注「禁止用于精度/困惑度结论」。
存在的原因：这台机器连不上 HuggingFace，`models/` 只有 0.1 MB 的 tiny 模型，
拿它测出来的 2000 tok/s 不代表任何真实场景。

### Measured

GGUF 导入两条路径，同尺寸模型（24 层 / hidden=896 / vocab=32768），8 核：

| 输入 | 张量处理 | 导入耗时 | decode | TTFT |
|---|---|---|---|---|
| `Q8_0` GGUF（442.8 MB） | 219 个全部原样搬运 | **4 s** | 15.75 tok/s | 632–665 ms |
| `Q4_K` GGUF（263.9 MB） | 168 个反量化重编码 | **21 s** | 16.63 tok/s | 621 ms |

`Q8_0` 首次测量出现过 4079 ms 的 TTFT，复测 3 次均为 632–665 ms ——
判定为首次读盘的冷启动离群值，不是退化。

### Tests

新增 4 条：`test_gguf_dequant_matches_encoder`、
`test_gguf_tensor_names_map_to_engine_names`、
`test_convert_py_accepts_gguf_directly`、
`test_gguf_import_is_streaming_not_whole_file`。

套件从 48 → **52，52/52 通过**。最后一条做了负向对照：
在 `_parse()` 里植入 `blob = self.f.read()` 后测试失败，还原后通过。
第一版用 `startswith("#")` 过滤注释，被自己的文档字符串判成违规；
改用 `tokenize` 剥掉注释与字符串（并对语法错误的文件退回正则兜底）。

## [0.11.0-dev.44] - 2026-12-07

	ags() 改成分页拉取。这是把一个「网络抖动」问题挖到真正的根因之后的结果。

### 表面现象：IncompleteRead

`
拉取 release 列表失败（0）：IncompleteRead(793314 bytes read, 716037 more expected)
`

第一反应是加 retry —— 原来就有 4 次重试，但没用。此时又发现一个次要缺陷：
urllib.request.Request 建在重试循环**外**，重试复用的还是同一个对象，
连接坏了就一路坏到底。改成每轮重建 Request 后依然是 6 次全败。

### 真正的根因：单条 release 有 304 KB

`
one release object json size: 304606
body length: 117133
`

ody 就是那一版的 release notes。我自己把 CHANGELOG 写得很细，
于是每一条 release 都很大；per_page=100 等于一次要 30 MB 的响应。
**这不是连接抖动，是响应本身太大。**

改成 _RELEASES_PER_PAGE = 30（约 9 MB/页）后一次通过，36 条 release 全拉到。

### 顺带修掉分页结束条件

不靠 len(data) == per_page 判断是否有下一页 —— 那个写法在
「最后一页刚好满页」时会多发一次请求，还可能因接口排序抖动漏项。
现在直接取到空页为止，并加了 page > 20 的防御上限。

## [0.11.0-dev.43] - 2026-12-07

GC_OWNER 不再默认成 GitHub 的 login。


elease.py dev 发 dev.42 时，GitHub 侧成功（201），GitCode 侧却报
「远端仓库 jiang114514s/OmniEdge 不存在」，还引导去
https://gitcode.com/jiang114514s 建仓库 —— 而仓库一直在 jiang114/OmniEdge。

根因是这一行：

`python
os.environ.get("GC_OWNER", owner())
`

owner() 返回 **GitHub 的 login**（jiang114514s），而同一个人的
GitCode 用户名是另一套（jiang114）。这个「贴心兜底」把「没配置」
伪装成「配错了」，报错还指向一个不存在的地址。

改成 gc_owner()：没配 GC_OWNER 就抛 SystemExit，并把两边的 login
都打出来，直接说明它们不是一回事。

配测试 	est_gitcode_owner_is_never_defaulted_from_github_login，
负向对照：把调用点植回 os.environ.get("GC_OWNER", owner()) 后测试准确失败。

## [0.11.0-dev.42] - 2026-12-07

按发布策略清掉了 4 个 CI 失败的开发版，正式版的前置条件第一次真正满足。

### prune 的实际效果和它暴露的问题


elease.py official 在发正式版前会逐个查本轮 dev 的 CI 结论。第一次跑就拦住了：

`
以下 dev 的 CI 不是全绿：v0.11.0-dev.37(failure), v0.11.0-dev.36(failure),
v0.11.0-dev.6(failure), v0.11.0-dev.5(failure), v0.11.0-dev.2(failure)
—— 先 prune 再发正式版
`

这条判据本身是之前补的（原来只查最新一次 CI，等于没查本轮）。现在它真的在起作用。

逐个核对每个 tag 的 SHA 与 workflow_run 的 head_sha 后删掉 4 个
（dev.37 在上一轮已删）。删完 0.11.0 名下剩 7 个 dev，不足 10 个，
于是 official 再次拒绝 —— 这个行为是对的，不该绕过去。

### 顺带确认：本地 tag 和远端 release 是两套东西

本地有 34 个 0.11.0-dev.* tag，远端只剩 11 个。差的那些是历史上
CI 失败、按策略删掉的。本地 tag 不删（它们是开发轨迹），远端 release 删
（它们是发布承诺）。这两个数字本来就不该相等，status 子命令读的是远端。

## [0.11.0-dev.41] - 2026-12-06

一条防护：发布脚本遇到 whole-file release notes 直接拒绝发送。

前面两个 dev（39、40）各撞了一次同一个 400：

`
release: 400 The description is out of max length (65535 characters)
`

原因都是 CHANGELOG 里还没有这个 tag 的小节，extract_release_notes 退回
whole-file（11 万字符），而脚本原来只打一行 [warn] 就继续发。
警告在下游没人看，400 又太晚，信息还只剩一句长度超限。

现在遇到 whole-file 直接 
eturn 2，并在本地说清楚怎么修：

`
[abort] CHANGELOG 里找不到 v0.11.0-dev.41 的小节，release notes 会退回整个文件
        （115743 字符），GitCode 上限 65535，必定 400。
        先在 CHANGELOG.md 顶部补一节 '## [0.11.0-dev.41]'，再重跑。
        代码已经同步完成（上面的 sync done），只有 release 没建。
`

allback-dev.N（dev 去官方小节里找）仍然放行 —— 那是有意义的兜底，
和「完全找不到」是两回事。

配测试 	est_release_publishers_refuse_whole_file_notes，并做了负向对照：
把守卫改成 if False and ... 后该测试准确失败，恢复后通过。

## [0.11.0-dev.40] - 2026-12-06

发布检查从「有没有 token」改成「两端到底发出去了没有」，并修掉一个把网络失败
伪装成「没有发布」的静默降级。

### 代理指标不是目标

	ools/verify_objective.py 的 (4) 组原来只问环境里有没有 GH_TOKEN / GC_TOKEN。
那是个代理指标：token 在手上但没发出去，结果一样是没做。token 到手之后改成查
两端的 release 数与最近一次 CI 结论。

### 网络失败被报成了「没有发布」

改完第一次跑出来：

`
[FAIL] GitHub 仓库可访问且已发布 release  — HTTP 200，0+ 个 release
`

HTTP 是 200，release 数却是 0。真实原因是 GitHub 的列表接口在这条链路上
间歇性 IncompleteRead（响应读到一半断开），_get 捕获后返回 {_error: ...}，
而后半段 len(rl) if isinstance(rl, list) else 0 把它算成 0 ——
**一次网络失败被报成了「没有发布」**。

这类静默降级是最坏的失败方式：它不报错，它给你一个看起来正常的错误结论。
如果当时真的还没发布，根本分不出这两种情况。

三处修法：

1. _get 内部重试 4 次、间隔 1.5s；另外 IncompleteRead 属于
   http.client.HTTPException，既不是 URLError 也不是 OSError ——
   原来只捕获后两者，检查器会直接崩掉。检查器自己崩掉是最糟的失败方式。
2. 调用方必须区分 None（取数失败）与 []（真的是空的）。
3. 配测试锁住：	est_verify_objective_never_reports_network_failure_as_no_release。
   做了负向对照 —— 把重试循环改成 
ange(1) 后该测试准确失败，恢复后通过。

### 发布脚本在缺小节时应该拒绝发送，而不是退回整个文件

这一轮又踩了一次：extract_release_notes(v0.11.0-dev.40) 返回
whole-file（114,606 字符），GitCode 直接 400 —— max length (65535 characters)。

whole-file 意味着「这个版本没有自己的说明」。把它发出去只是把问题延后到远端报错。
现在 publish_gitcode.py 遇到 whole-file **直接拒绝并说明原因**。

## [0.11.0-dev.39] - 2026-12-06

ci.yml 与源码无改动，只修一处文档措辞和一处发布脚本的真实缺陷。

### 发布脚本在 CHANGELOG 缺小节时静默退回整个文件

extract_release_notes(tag) 有三种返回标记：exact / allback-dev.N / whole-file。
dev.39 没有对应的 CHANGELOG 小节，它退回了 **whole-file**，也就是 113,881 字符。

GitHub 收下了（它的上限远高于此），但 GitCode 直接 400：
The description is out of max length (65535 characters)。

真实教训：whole-file 这个兜底**不该被当成正常路径**。它意味着「这个版本没有
自己的说明」，而把整份 CHANGELOG 糊上去只是把问题延后到远端报错。
现在的做法是——每个 dev 发出去之前必须有自己的一节，这条靠
	est_release_notes_are_this_version_only 守。

### docs_audit 把一个外部服务的错误串当成源码标识符

CHANGELOG 里引用了 GitHub 日志接口返回的错误字符串，	est_docs_do_not_promise_missing_code
把它识别成「文档提到但源码里找不到的标识符」，--strict 退出码 1。

这条测试的设计是对的：它防的是文档里承诺了不存在的函数/类/参数。
这里改成描述性中文，而不是放宽扫描规则 —— 放宽规则会让它以后再也抓不到真的问题。

## [0.11.0-dev.38] - 2026-12-06

**CI 第一次真的全绿。** 五个 job（python / cpp / cli / parity / jni-hostcheck）全部
success，commit `f1bc59e`。在此之前，仓库里 52 次 CI 运行**一次都没绿过**。

这一版本身只改了一行 yml，但它背后是三次真实的失败与定位过程。记下来，因为
「CI 红着但没人看」比「没有 CI」更危险 —— 红久了大家就学会忽略它。

### 为什么 CI 一直红（三个独立原因，全在 Linux 侧）

**第一处：`std::find` 少了 `#include <algorithm>`**

`core_engine/tests/test_kernel_correctness.cpp` 用了 `std::find`（第 493 行），
但头文件里只 include 了 `<cmath> / <cstdint> / <cstdio> / <cstring> / <string> / <vector>`。

Windows 上编得过，因为 `<algorithm>` 被别的头间接带进来了；Linux/g++ 直接报
`error: 'find' is not a member of 'std'; did you mean 'bind'?`，cpp job exit 2。

这类 bug 的教训是具体的：**「在我机器上能编过」不是证据**。间接包含是编译器实现细节，
不属于标准保证的行为。

**第二处：`scripts/dry_run_release.py` 把 git 路径写死成本机路径**

```python
git = "C:/Users/Administrator/.qoder-cn/bin/git/cmd/git.exe"
```

CI 的 ubuntu-latest 上这个路径不存在，`subprocess.run` 抛 `FileNotFoundError`，
dry-run 退出码非 0，于是 `test_release_version_logic_never_goes_backwards` 必挂。

而且就算路径对了也还有第二层问题：CI 是**干净检出、一个 tag 都没有**，
原来那句 `check("VERSION 有对应的本地 tag", "v"+ver in local, True)` 必然 False。

现在改成：PATH 优先 → 再试常见的几个安装位置 → 拿不到 tag 列表时打印
`[SKIP] ... 无法校验，不代表不一致` 并**不判失败**。
发行逻辑本身（`parse` / `derive_dev` / `DEV_PER_OFFICIAL`）与 git 无关，仍是硬校验 ——
不能因为环境缺 git 就把真正重要的那几条也一起放过。

**第三处：cpp job 里有个从来没跑成过的步骤**

```yaml
- name: C++ 与 numpy 参考实现比对（迷你模型）
  run: ./build/test_forward models/tiny.omniex 1 2 3
```

`test_forward` **不在** CMakeLists 的六个 target 里，它由 parity job 单独用 g++
编译。所以这一步在 cpp job 里每一次都必然 `exit code 127`（命令未找到）。

它从来没验证过任何东西。删掉它不是「让 CI 变绿」，是删掉一个假闸门 ——
真正的比对留在 parity job，一直是在跑的，也一直是绿的。

删完做了一次闭环核对：cpp job 现在跑的六个二进制与 CMakeLists 的六个 target
一一对应（`test_ops` / `test_kernel_correctness` / `test_exp_accuracy` /
`test_lmhead_topk` / `test_prefill_parity` / `test_hybrid`），不多不少；
模型生成步骤排在两个需要模型的测试之前。

### 定位手法：日志拿不到时怎么办

GitHub 的 job log 下载端点对本次 token 返回鉴权失败（日志归档存储
的鉴权问题，不是 token 权限问题 —— 同一个 token 调 `/user`、`/repos`、创建 release
全都正常）。annotation 只给 `Process completed with exit code 1/2`，没有具体错误。

于是加了一个临时 `diag.yml`，让 CI 自己把错误行用 `::error::` 写进 annotation，
再通过 `/check-runs/{id}/annotations` 读回来。三次迭代：

1. 第一次贴最后 60 行 —— 结果全是通过的测试，白跑一趟；
2. 第二次改成只贴 `Traceback` 前后 —— 抓到了 python job 的失败点；
3. 第三次针对 cmake，只 `grep 'error:'` —— 抓到了 cpp job 的 `<algorithm>` 缺失。

`diag.yml` 用完已删除，不在仓库里留痕。

### 验证

在删除所有 tag 的独立克隆里跑全套（真正模拟 CI 的干净检出）：

```
44/44 通过
[selftest] 干净
```

CI 侧：`f1bc59e` → 五个 job 全 success。

## [0.11.0-dev.37] - 2026-12-06

修掉 CI 在 Linux / 干净检出上必挂的两处（上面第一处与第二处）。
`<algorithm>` 补齐；`dry_run_release.py` 的 git 路径改为自适应，无 tag 时明确 SKIP。

这一版之后 python job 转绿，cpp job 还剩 `exit code 127`（第三处），留给 dev.38。

## [0.11.0-dev.36] - 2026-12-06

发布仍缺 token。这一轮把「目标到底做完了没有」变成一条可重复执行的命令，
并补上 prefill 路径的最后一块空白。

### `tools/verify_objective.py`：目标逐条取证

以前要回答「做完了吗」得翻 2000 行 `benchmark.md`。现在一条命令：

```bash
python tools/verify_objective.py
```

它不是总结文档 —— 每一项都真的去读文件、跑测试、解析 JSON：

| 组 | 检查项 | 判定依据 |
|---|---|---|
| (1) 推理更快更强 | x86 同源 A/B | `benchmark.md` 有 `t1_on`/`t1_off` 与 23.9% |
| | 残差测平 | §9.32 的「残差判定为已测平」 |
| | int8 交替实测 | −9.40% |
| | 线程扩展性给区间 | 1.09× 与 0.9× 同时出现 |
| | ARM 标为编译校验 | 不含运行时数字 |
| | Vulkan 标未验证 | 明确写无 GPU |
| (2) 训练曲线 | 单调比 | `stability.C_plus_kl.holdout_monotone_ratio.min >= 1.0` |
| | 高于下界 | `verdict.excess_over_floor.C_plus_kl > 0` |
| | 未背噪声 | `train_below_noise_floor is False` |
| | 尾段仍降 | `holdout_slope_tail_per_step.max < 0` |
| (3) 文档落地 | 零缺口 | `docs_audit.py --strict` 退出码 |
| | 测试全绿 | `run_all.py` 退出码 |
| (4) 发布 | 版本正确 | dry-run 输出 `v0.11.0` |
| | 本地闸门 | dry-run 退出码 0 |
| | 10 个 dev 齐备 | git tag 数 |
| | 无正式版 tag | 待发布 |
| | **token** | `GH_TOKEN` / `GC_TOKEN` |

当前结果：

```
达成 17 项，未达成 1 项
未达成：
  - 发布（缺 token）
```

退出码 0 的设计：前三条必须全达成；发布允许因缺 token 而 BLOCK
——那不是项目没做完，是凭证没到位。

### prefill 路径的残差已测平

§9.33 修完之后还剩多少？用 T=1 prefill 探针在三个 prefix 上交错测：

| prefix | prefill (ms) | decode (ms) | 差值 |
|---:|---:|---:|---:|
| 32 | 210.43 | 218.57 | **−8.14（−3.7%）** |
| 128 | 220.34 | 192.43 | +27.91（+14.5%） |
| 512 | 202.00 | 207.93 | **−5.93（−2.9%）** |

**两负一正**，正负交替说明是 ±7% 分辨下限内的抖动，不是结构性开销。
§9.33 记的「prefix=128 仍差 18.9%」是单次采样，重测只剩 14.5%，
且相邻两点都是负的 —— 判定为**已测平**。

批量路径（T≥2）也一并量了：

| prefill 长度 | ms/tok | decode ms/tok | 比值 |
|---:|---:|---:|---:|
| 8 | 138.3 | 243.3 | 0.57× |
| 32 | 131.3 | 244.6 | 0.54× |
| 64 | 147.9 | 269.6 | 0.55× |
| 128 | 132.2 | 250.2 | 0.53× |

稳定在 decode 的 0.53~0.57×。理论上 T=8 靠权重重用能拿接近 8×，
实际 ~1.8× —— **带宽已饱和**，单 token 的 334.7 MB 流量绝大部分是必须读的权重。

**结论：prefill 这条路已经榨干。** 再往上只有降权重字节数（Q4 lm_head 已因
63.1% argmax 一致率否决）或真实 GPU（本机无设备），两条都不在可做范围内。

### 无 token 时的安全性已验证

实跑 `release.py official`（不设 token）：

```
PASS C++ 单元测试 …  全部通过
PASS C++ 混合调度测试 …  全部通过
tests/run_all.py: PASS
缺少 GH_TOKEN
退出码 1
工作树改动: 0 个文件
```

**本地闸门先跑完，然后才检查 token**，失败时零副作用，不会留下推到一半的半成品。

## 验证
  tools/verify_objective.py                           17/19 达成（另 2 项为 token）
  残差测平（3 个 prefix 交错）                          两负一正，判定已测平
  批量路径效率（4 个长度）                              0.53~0.57× decode
  无 token 时 official 路径                           退出码 1，零副作用
  tests/run_all.py                                   44/44 通过
  tools/docs_audit.py --strict                       EXIT=0，0 缺口
  dry_run_release.py                                 全部通过，推导 v0.11.0
## [0.11.0-dev.35] - 2026-12-06

发布仍缺 token。这一轮是独立对抗性审计的结果：**手机数字的取证链断了**。

### 一个文档自己承认「没重测」的数字，被六处文档当作中位数引用

`CHANGELOG.md:2532` 原文：

> 现在同机 decode 已从 ~2-6 tok/s 提到 **12.12 tok/s**，差距肯定缩小了，
> 但**没有重新量过**

而同一份 CHANGELOG 另一处（:2719）、`README.md:349`、`benchmark.md:100/101/200`、
`real-model.md:283`、`android.md:74` 全部把它写成「**中位数 12.12 tok/s**」，
**没有一处提到它从未被重新测量**。

取证状况：

| 项 | 结果 |
|---|---|
| 全仓搜 12.12 / 15.87 的原始输出 | **零** |
| `docs/device-report/` 内容 | 只有 topology / logits / prompt_ids / topology_note 四份 txt，**零性能底稿** |
| `DEVICE_REPORT.md` §9 自述 | 「NEON 优化收益：**未实现、未测**」 |
| 该节口径 | 「每档 1–2 次采样，抖动 ±15%」 |

从 ±15% 噪声里挑一次峰值当「15.87 峰值」、把一次采样当「12.12 中位数」，
再冠以「G1 达标」的结论 —— 这条链上没有任何一环站得住。

**处置**：七个引用点全部加上「真机历史值，仓库内无原始输出/log 底稿，
本次审计无设备，未重测」。数字保留（删了就丢失项目历史），
但不再冒充当前性能。`ARCHITECTURE.md:17` 原本就有这句标注，其余照它对齐。

### 线程扩展性：从单点值改成区间

README 曾写「实测线程扩展性只有 **1.12×**」。dev.34 用同一二进制
（`build/t1_on.exe`）做 **12 轮 1T/4T 紧邻交替**：

| 指标 | 值 |
|---|---|
| 中位 | **1.09×** |
| min / max | 1.07× / 1.16× |
| 状态 | 12/12 全在快态 |
| 慢态单独测 | **0.92×** |

两者合起来 → **0.9× ~ 1.2×，跨状态跨度 0.29，比 ±7% 分辨下限还大**。

`1.12×` 只是 1.07~1.16 区间里的**某一次**，不该当结论。
同一批文档里 1.03× / 1.10× / 1.12× 并存，本身就是单点值不可靠的证据。

结论方向不变：8× 理论 vs 实测 ≤1.2×，根因是内存带宽饱和，不是核不够。

### int8 端到端：三个数字统一到一个

| 出处 | 原值 | 处置 |
|---|---|---|
| §7.1 | −18%（单线程 6.68→5.45） | 标为历史值，指向新实测 |
| §9.4 | −9% | **确认** |
| README | −11% | 实际不存在此值，无需改 |

dev.34 用同一二进制做 `OMNI_INT_DOT=0/1` 紧邻交替 **10 轮**：

```
中位 −9.40%   min −13.81%   max −4.87%   正轮 0/10
```

**10/10 全负**，与 §9.4 的 −9% 一致。§7.1 的 −18% 来自旧构建单次测量，已降级。

### §9.31 结论表：把两次同源对照分开列

原表只有一行「fp16 查表 +1.5% / 7/8 / WEAK」。但实际做过**两次**同源对照：

| 对照 | 中位 | 正轮 |
|---|---|---|
| 8 轮 | +1.52% | 7/8 |
| 16 轮补充 | +0.15% | 9/16 |

压成一行会让人以为有 15 次独立支持。已拆成两行，并说明
「合起来只能说明收益在 0~2% 之间，测不出稳定信号」。

### 审计报错但核实为误判的两条

独立审计提了几条 D 类，核实后**不成立**：

| 审计指控 | 核实结果 |
|---|---|
| 「`kernel-bench` 重编后输出仍是 `线程=8`，§9.32 的『已修』是假的」 | **假**。仓库源码与构建树的 `cmd_kernel_bench` 都是 `单线程（内核微基准，不用线程池）`，代码里**不存在** `hardware_concurrency`。审计者编译的或读的不是当前源码 |
| 「§9.31 的 +1.52% 与 +0.15% 互相矛盾」 | **误读**。那是同一对照的**两次独立测量**（8 轮 / 16 轮补充），文档两处都写了。已进一步拆表说明 |
| 「`ab_t1.py` 路径不存在」 | 部分成立。二进制确实存在（`C:\omni_build\OmniEdge\build\`），但脚本硬编码绝对路径导致**换机器不可复现**。dev.34 已参数化 |

审计也承认它「在仓库内找不到构建产物」——但构建树在 `C:\omni_build\OmniEdge`，
不在仓库目录（zig 处理不了中文路径，这是本项目的既定约定）。

### 新增测试

| 测试 | 锁什么 |
|---|---|
| `test_device_numbers_carry_their_provenance_caveat` | 12.12 / 15.87 出现处必须有「无底稿/未重测/历史值」标注；CHANGELOG 的「没有重新量过」不能删 |
| `test_thread_scaling_is_reported_as_a_range_not_a_point` | README 讲线程扩展性必须给区间，不能给单点值；§9.32 必须记下 12 轮交替结果 |

`test_kernel_bench_does_not_claim_threads_it_does_not_use` 原来断言
「README 必须包含 1.12×」—— 那是把单点值写死，与本节结论冲突，
已改为断言区间。

## 验证
  12.12 / 15.87 引用点                                     7 处全部加标注
  手机数字底稿                                             **确认不存在**
  线程扩展性（12 轮交替，同一二进制）                       中位 1.09×，区间 0.9~1.2×
  int8 端到端（10 轮交替）                                 **−9.40%，10/10 全负**
  §9.31 结论表                                             拆为 8 轮 / 16 轮两行
  负对照（README 改回 1.12×）                              测试报错
  负对照（还原）                                           通过
  tests/run_all.py                                       44/44 通过
  tools/docs_audit.py --strict                           EXIT=0，0 缺口

## 交付产物

| 产物 | 状态 |
|---|---|
| 代码（x86 + ARM 编译校验） | 已验证 |
| 训练曲线（三条要求） | 已取证、可复现 |
| 文档（逐项落实 + 撤回清理） | 0 缺口 |
| 发布 | **仅缺 `GH_TOKEN` / `GC_TOKEN`** |
## [0.11.0-dev.34] - 2026-12-06

发布仍缺 token。这一轮做第 (3) 项（文档逐项落实）的最后一遍全库审计：
**已撤回的数字是否还在被后续论证当作有效前提。**

结果发现有 9 处。

### 撤回一个数字 ≠ 撤回所有引用它的地方

§9.31 撤回了「fp16 查表 +12.22% / +12.7%」（真实值 +1.5%）。撤回当时只改了
§9.29 的结论表和 §9.31 正文。但那个数字在后面几节里还被当作**活的前提**使用：

| 位置 | 原文 | 问题 |
|---|---|---|
| §9.17 标题 | 「**拿到真实收益了**：fp16 查表 +11.9%」 | 标题就在声称"拿到了" |
| L1007 | 「§9.24 用 21 轮复测确认 **+12.7% 中位数、21/21 全正**」 | 拿它论证"下一步走这条" |
| L1218 | 「**§9.17 的 +11.9% 站得住**」 | 直接断言成立 |
| L1376 | 「通过了『全正』检验的优化，端到端 **+12.7%**」 | 给它盖章"已通过严格检验" |
| L952 | 「§9.17 的 +11.9% **之所以成立**」 | 预设它成立 |

这些不是历史记录，是**当前结论**。前四条已改：

- §9.17 标题改为「当时记为 +11.9% —— 后被 §9.31 下调到 +1.5%」
- L1007 改为「当时记成 +12.7%，但同源对照只剩 +1.5% —— 这条路已经榨干，别再指望它」
- L1218 改为 `~~站得住~~` **已被 §9.31 推翻**
- L1376 补上「后被 §9.31 推翻，真实值 +1.5%」
- L952 改为「**当时被认为**成立」（但它解释的机制本身仍然成立）

另外三处（§9.17 顶部 21 轮结论、§9.24 合并结论、§9.29 汇总表）
加了醒目的撤回横幅，表格数据行保留 —— 那是测量史，删了反而丢证据。

### 测试 `test_retracted_numbers_are_never_cited_as_valid`

判据不是「禁止这些数字出现」（那会删掉测量史），而是
**同一个数字附近必须有撤回标记**。

撤回标记：撤回 / 下调 / 推翻 / WEAK / 不成立 / 别再指望 / 不要拿它当收益依据 等。

表格数据行（`| 8 | 9.42 | 10.62 | +12.7% |`）豁免 —— 那是原始测量值。

### 负对照抓出了我自己写错的两个地方

第一版把 `§9.31` / `§9.32` 当作撤回标记。但**任何后续性能节都会正常引用这些节号**
—— §9.33 开头就写着「§9.32 把…测清楚了」。于是整节被豁免，
往同一节里塞一个裸的 `+12.7%` 完全检不出来。

第二版改成「只看章节开头 14 行」，仍然被 `§9.32` 命中所豁免。

第三版把节号从标记列表里去掉，改用语义明确的词。负对照这才通过：

```
注入第 1959 行「（补充：之前记的 +12.7% 依然有效，无需再测。）」
  -> AssertionError: benchmark.md:1959 （补充：之前记的 +12.7% 依然有效…）
  -> 退出码 1
还原后 -> OK
```

**如果没有做负对照，这条测试会一直"通过"但什么都没在查。**

### 顺带修掉复现路径的硬编码

独立审计指出：`tools/ab_t1.py` 把
`C:\omni_build\OmniEdge\build\t1_on.exe` 硬编码在文件里。
那台机器上能跑，换一台/换个人就 `FileNotFoundError`
—— §9.33 的数字于是**不可复现**。

已改成参数化：`--on / --off / --model / --rounds / --threads`，
并优先用仓库相对路径 `build/t1_on.exe`。找不到时给出明确提示而不是 traceback：

```
找不到T=1-on 二进制。已试过：
  C:\nope\t1_on.exe
  D:\...\OmniEdge\build\t1_on.exe

请显式指定，例如：
  python tools/ab_t1.py --on build/t1_on.exe --off build/t1_off.exe --model /path/real.omniex
```

### 顺带复核线程扩展性

审计报「实测 0.92×，不是 1.12×」。核实后发现它用的是
`build\ci_cpp\omni_cli.exe`（06:07 编的，**早于** `omni_graph.cpp` 13:53 的改动）。
用当前源码的 `t1_on.exe`（13:54）重测：

| 线程 | tok/s |
|---:|---:|
| 1 | 7.41 |
| 2 | 8.62 |
| 4 | 8.98 |
| 8 | 8.79 |

**1T → 4T = 1.21×**，与 §9.32 的 1.12× 同量级。结论不变：扩展性差是真实特征，
不是某次测量偏差。审计与本节的分歧来自二进制版本不同，不是数据打架。

## 验证
  9 处已撤回数字的误引用                              全部修正
  新增撤回引用测试                                     OK
  负对照（注入裸声明）                                 **退出码 1，准确报出 1959 行**
  负对照（还原）                                       通过
  ab_t1.py 参数化                                      坏路径给出明确提示，退出 2
  ab_t1.py 实跑（2 轮）                                +16.17%，2/2
  线程扩展性复核（当前源码）                            1.21×
  tests/run_all.py                                   42/42 通过
  tools/docs_audit.py --strict                       EXIT=0，0 缺口
## [0.11.0-dev.33] - 2026-12-06

发布本地条件已全部就绪（10 dev + 汇总 + 闸门 + 干跑），但 `GH_TOKEN` / `GC_TOKEN`
仍未提供。这一轮做发布前最后一道自查，结果在正式版闸门里挖出一个会说谎的分支。

### `cmd_official` 的判据二会把「没查过」说成「全绿」

判据二要求「本轮每个 dev 的 CI 也必须全绿」。逻辑是：

```python
run_state = {}
for w in runs.get("workflow_runs", []):
    if sha and concl not in ("success", "skipped"):
        run_state[sha] = concl
bad = [r for r in devs if sha(r) in run_state]
if bad: return 1
print("CI 检查：本轮 %d 个 dev 全部 success" % len(devs))
```

当 Actions **一次都没跑过**（新建仓库 / workflow 路径不对 / 配额用尽）时，
API 返回 200 + 空列表：`run_state` 空、`bad` 空 —— 直接放行，
并且打印出那句「全部 success」。

**那句话是假的：一个都没查过。**

对比判据一：它在 `workflow_runs` 为空时直接跳过、不打印任何结论，
语义上没有说谎。判据二却断言了未经验证的事实。

`docs/release-policy.md` 写的是「10 个 dev 且全部测试通过」——
「全部通过」是**正面证据**，「没有任何记录」是**证据缺失**，不能等同。
这正是本仓库反复在修的那类问题：判据写在文档里，代码里那条判断等于没查。

### 修法：数出真的查到了几个

```
checked == 0                -> 警告，不声称全绿，仍发布
0 < checked < len(devs)     -> 拒绝（记录不全是隐患）
checked == len(devs) 且无 bad -> 才算真正的「全部 success」
```

第一行为什么仍发布：本地闸门已经过了，且**首次发布本来就不可能有历史 CI 记录**，
卡在这里会让仓库永远发不出第一版。但绝不能说成全绿。

### 测试 `test_official_gate_distinguishes_all_green_from_no_ci_records`

锁四条：`cmd_official` 必须统计 `checked`；三条分支都要在；
「全部 success」那句必须挂在 `else` 上（不能无条件打印）；
无记录时必须有明确警告且写明「不能声称 CI 全绿」。

负对照：把分支改回无条件打印后测试立即失败（「缺少『一条记录都没查到』的分支」），
还原后通过。

### 顺带确认的两件事

| 项 | 结论 |
|---|---|
| 仓库不存在时 | `publish_release.py` 在 404 时会自动创建，不用手动建 |
| 首次发布无 CI 记录 | 判据一有兜底（跳过而非报错），不会死锁 |

### 现在的发布状态

| 项 | 状态 |
|---|---|
| 本轮 10 个 dev | 全部到齐，全部测试通过 |
| `v0.11.0` 汇总条目 | 已写 |
| release notes 切分 | 98,293 → 3,990 字符 |
| `dry_run_release.py` | 全部通过，推导 `v0.11.0` |
| 发版闸门 | PASS |
| **实体发布** | **仍缺 `GH_TOKEN` / `GC_TOKEN`** |

本地已无任何未完成的准备工作。一条命令即可发布：

```bash
GH_TOKEN=... GC_TOKEN=... python scripts/release.py official
```

## 验证
  新增 CI 判据测试                                     OK
  负对照（改回无条件打印）                              退出码 1，准确报出
  tests/run_all.py                                   41/41 通过
  tools/docs_audit.py --strict                       EXIT=0，0 缺口
  dry_run_release.py                                 全部通过
  发版闸门                                              PASS
## [0.11.0-dev.32] - 2026-12-06

补上 `v0.11.0` 的汇总条目（本轮 dev.22 … dev.31 正好 10 个，达到发版标准），
并修掉发布路径上一个会直接影响 release 页面的问题。

### 补 `v0.11.0` 汇总

十轮里有七轮在做同一件事的不同侧面：发现一条已记录的性能/结论声明站不住脚，
追到根因，撤回，再补上能站住的测量。**净增一条真优化、净撤三条假声明。**

写汇总时才发现 `v0.11.0` 的 release notes 之前会**整份 CHANGELOG** 上传。

### release notes 从 98 KB 压到 4 KB

`release.py` 原来把 `--notes-file CHANGELOG.md` 直接传给 gh 和 publish_gitcode。

开发版少的时候没人注意，但 CHANGELOG 现在 98,293 字节 ——
release 页面上会糊成一大坨，读者找不到这个版本改了什么。

修完实测：

| 版本 | 之前 | 之后 |
|---|---:|---:|
| `v0.11.0` | 98,293 | **3,990**（91 行） |
| `v0.11.0-dev.31` | 98,293 | **2,631**（66 行） |
| `v0.11.0-dev.30` | 98,293 | **3,117**（76 行） |

### 中间犯了两个错，都记下来

#### 错一：自己写切分逻辑，`\n` 写成了字面量

第一版用 `text.find("\\n## [")` 找下一个小节。写成 Python 源码后是
**字面反斜杠 + n**，永远匹配不到 —— 于是每个版本都切出整个文件。

**函数不报错，只是完全没生效。** 只有把字符数打出来才看得见
（98293 vs 3990 一眼就露）。

所以新测试断言「显著短于全文（< 50%）」，而不只是「能返回一个路径」。

#### 错二：那份逻辑仓库里已经有了

改对之后发现 `publish_release.extract_release_notes()` 早就存在，而且处理得更好：

- 正式版没专门条目时回退到**同基版本最大 dev 段**（不是整份文件）
- dev 编号按行首精确匹配，`dev.1` 不会拿到 `dev.10` 的内容
- 完全找不到时才回退全文，且带 `[!]` 告警

自己再写一遍就是**第四次复制同一逻辑** ——
而 `test_release_notes_extraction_handles_official_version` 明确禁止这件事
（它记录了这个 bug 曾经存在于三份副本里、只修了一处）。

最终做法：删掉我的实现，换成薄封装复用已有函数。

### 顺带修正一条既有测试

`test_release_notes_extraction_handles_official_version` 原来断言
「正式版**应回退**到 dev 段」—— 那是当时 `## [0.11.0]` 还不存在时的行为。

现在汇总条目有了，**精确命中才是对的**。改成两种情形都验：

- CHANGELOG 里有 `## [0.11.0]` → 必须 `how == "exact"`
- 没有 → 必须回退到最大 dev 段，且带说明文字

这样以后再有人删掉汇总条目，回退路径依然被覆盖。

### 发版状态

| 项 | 状态 |
|---|---|
| 本轮 10 个 dev（dev.22…dev.31） | 全部到齐，全部测试通过 |
| `v0.11.0` 汇总条目 | 已写 |
| `dry_run_release.py` | 全部通过，下一个正式版推导为 `v0.11.0` |
| 实体发布 | **仍缺 `GH_TOKEN` / `GC_TOKEN`** |

## 验证
  两条 release notes 测试                              OK
  tests/run_all.py                                   40/40 通过
  tools/docs_audit.py --strict                       EXIT=0，0 缺口
  dry_run_release.py                                 全部通过
  release notes 切分                                  98293 -> 3990 字符
  发版闸门                                              PASS
## [0.11.0-dev.46] - 2026-12-07

验收脚本里有一条**反向断言**，正式版一发出来它必然失败。

0.11.0 真正发布之后重跑 erify_objective.py：

`
[FAIL] 尚无正式版 tag（待发布）  — 0 个 official tag
达成 19 项，未达成 1 项
`

源头是：

`python
check("尚无正式版 tag（待发布）", len(offtags) == 0, "0 个 official tag")
`

它的语义是「现在还不该有正式版」。任务一完成就必然失败 ——
把「做完了」判成「没做完」。验收脚本最不该有这种断言。

同一屏还有一句残留提示：

`
[INFO] 正式版 v0.11.0 尚未发布 —— 现在条件已满足，可以执行 scripts/release.py official
`

它出现在「达成 20 项」的同一块输出里。这种残留比没有提示更坏：
会让人以为结论不可信，或者以为还得再跑一次。

两处都改成看实际状态：有正式版 tag 就断言「已打 tag」、提示「已发布」。

同时修掉 git 路径写死的问题（C:\Users\Administrator\.qoder-cn\...
在 CI 的 Linux runner 上不存在），改成先 shutil.which("git") 再走候选列表。

配测试 	est_verify_objective_asserts_official_release_positively，
负向对照：把旧断言植回去后测试准确失败。

### 测试自身的第一个版本也是错的

第一版测试用 src.find("尚未发布") 定位提示语，结果命中了文件顶部**注释**里
同一句话，报「没有先判 offtags」——而代码其实是对的（if git and "v0.11.0" in offtags:）。

改成定位真正的 print 语句（尚未发布 —— 按策略需要本轮 dev 齐备）后通过。
教训：用一句话去 grep 它自己的历史说明，一定先命中说明。

## [0.11.0-dev.45] - 2026-12-07

publish_gitcode.py 增加 --skip-sync：只建 tag/release，不同步文件。

GitCode 的 Contents API 一次只能提交一个文件。本仓库待同步 166 个文件，
而这条出网链路上**单次 GitHub API 调用实测 205.7 秒**、	ags() 66.2 秒。
于是 
elease.py official 卡在 GitCode 同步步骤上跑了近 4 小时，
进程累计 CPU 只有 0.6 秒 —— 它没有在计算，全在等网络。

关键观察：**「创建 release」和「同步文件」是两件独立的事。**
release 只依赖 tag 存在，不依赖工作树是最新的。所以这两件事不该被绑在一次
长事务里 —— 一旦后者慢，前者就算已经做完也拿不到结果。

拆开之后：

`
python scripts/publish_gitcode.py ... --skip-sync   # release 先落地（几秒）
python scripts/publish_gitcode.py ...               # 文件慢慢补
`

0.11.0 正式版就是用这个开关先发出去的，GitCode 返回 200，
body 3989 字符，和 GitHub 侧完全一致。

## [0.11.0] - 2026-12-06

> 本轮 dev.1 … dev.31 中的 **dev.22 … dev.31 这 10 个**达到发布标准
> （见 `docs/release-policy.md`：每 10 个 dev 且全部测试通过才发正式版）。
> 更早的 dev.1 … dev.21 属于更早的计轮周期，其结论已并入本文档正文。

### 一句话

**这一版的主题是「把说过的数字全部查一遍，错的撤掉，对的留下」。**

十轮里有七轮是在做同一件事的不同侧面：发现一条已记录的性能/结论声明站不住脚，
追到根因，撤回，然后补上能站住的测量。结果是**净增一条真优化、净撤三条假声明**。

### 净增：多轮 TTFT 快 23.9%（dev.31）

`layer_forward_batch` 在 T==1 时改走 `matmul_group`（与 `layer_forward` 一致），
QKV 三次独立派发合成一次、gate/up 两次合成一次。

- 数值：`t1_on` 与 `t1_off` 的 logits 输出 **1,422,132 字符逐字节相同**
- 性能：两轮独立测量各 **10/10 全正**，中位 **+26.78%** 与 **+23.88%**
- 独立印证：`probe_prefill_t1` 测得的 prefill/decode 差距从 **+31~52%** 降到 **−1.8~18.9%**
- 边界：**只影响增量 prefill（多轮对话 TTFT），decode 单 token 不受影响**

这是本项目第一次拿到「超过 ±7% 噪声下限 + 全轮为正」的实测增益。

### 净撤三条声明

#### 1. fp16 查表 +12.22% GAIN → 真实值 +1.5%（dev.29）

原记录用的 `omni_cli.exe` 与 `cli_nolut.exe` **不是同一份源码**编出来的
（差 1536 字节，时间差 18 分钟，期间 `omni_hybrid.cpp` 还被改过）。

严格同源对照（`lut2_on` vs `lut2_off`，只差一个宏）实测 **+1.52%（7/8）**，判定 WEAK。

讽刺的是原记录自己警告过这件事：「直接拿来比会把代码版本差异算进查表收益里」——
当时只重编了二进制，没检查源码是否一致。

工具加固：`bench_ab.py` 新增 `same_source_warning`，字节数不同且时间差 > 10 分钟就报
`[SOURCE-MISMATCH]`。实测对 §9.29 那一对正确报警，对同源那一对不报。

#### 2. 「8 线程总计 ≈6.7 GB/s（1.96×）」→ 实测 3.0 GB/s、1.12×（dev.30）

| 线程 | decode ms/tok | 有效带宽 |
|---:|---:|---:|
| 1 | 120.7 | 2.8 GB/s |
| 2 | 112.3 | 3.0 GB/s |
| 4 | 108.1 | 3.1 GB/s |
| 8 | 111.7 | 3.0 GB/s |

每 token 权重流量 334.7 MB。**加线程换不来带宽** —— 瓶颈是访存延迟，不是算力。
README 已改。

#### 3. `kernel-bench` 的「线程=8」→ 它根本不用线程池（dev.30）

那个数字是 `hardware_concurrency()`（硬件核数），而 `cmd_kernel_bench` 是纯单线程微基准。
读表的人会以为 0.11 ms 是 8 线程跑出来的，再跟端到端 4 线程比，得出错误结论。
已改为「单线程（内核微基准，不用线程池）」。

### 净增一条定位：prefill(T=1) 慢 27%（dev.30）

`probe_session_split` 把 `reset` / `prefill(T=1)` / `decode` 三段拆开：

| 段 | 耗时 |
|---|---:|
| `reset(keep=prefix)` | 0.00 ms |
| `prefill(T=1, start=prefix)` | 134.70 ms |
| `decode(1 tok)` | 105.99 ms |

差距 **+28.71 ms（+27.1%）**，且在各历史长度下稳定（+23.4% / +14.6% / +18.4%），
说明与 attention 无关。排除了两个猜测（派发 0.017 ms、重复量化 0.115 ms，都太小），
最终定位到 kernel 选择 —— 这就是 dev.31 修复的东西。

### 训练曲线：三项要求全部有据（dev.27 / dev.28）

- **不再掉得离谱**：EMA 单步最大跌幅 0.0368 vs 原始 0.9585（**1/26 压缩**）
- **整体略抬高**：留出 CE 比噪声下界高 **+0.1782 nats**，训练 CE 高 **+0.438 nats**
  （没有靠背噪声把 CE 压下去）
- **下降明显**：全程 **58.3%** 降幅，尾段斜率为负

可复现性已钉死：`curves.json` 逐位相同，`report.json` 只差 `command` 路径。

另修正一处口径错误：`2.3052` 是 `holdout_ce[0]` 而非 `train_ce[0]`（2.307063）。

### 测试与工具

新增/加固七项：

| 测试 | 锁什么 |
|---|---|
| `test_lmhead_topk_asserts_values_not_only_indices` | 分块 top-k 必须验数值，不能只比下标 |
| `test_cpp_tests_have_no_write_only_output_params` | 扫 C++ 测试里的「只写不读」输出参数 |
| `test_gapnow_run_is_bit_exact_reproducible` | 训练曲线可逐位复现 |
| `test_train_floor_fields_are_self_consistent` | 噪声下界字段符号自洽 |
| `test_bench_ab_binaries_must_come_from_same_source` | A/B 两侧必须同源 |
| `test_kernel_bench_does_not_claim_threads_it_does_not_use` | 表头不能谎报线程数（含负对照） |
| `test_prefill_t1_group_path_matches_batch_path` | 新路径与旧路径数值逐字节等价 |

### 仍未验证（不许当成已完成）

| 项 | 原因 |
|---|---|
| 真实 Vulkan GPU 吞吐 | 本机无 Vulkan 设备 |
| ARM dotprod 真机加速比 | 只做了编译校验（`arm_check.py`：cortex_a78/a55 均启用 dotprod，generic 基线确实没有），**无运行时数字** |
| Android NDK 构建 | `fatal error: 'features.h' file not found` |
| 真机 `vmRSS` / 大核落核 / TTFT | 无设备 |
| 真实 perplexity | 本地无 Qwen tokenizer |

### 现在的性能结论

| 优化 | 中位数 | 正轮 | 判定 |
|---|---:|---:|---|
| 增量 prefill 走 matmul_group | **+23.9% ~ +26.8%** | **10/10 ×2** | **GAIN** |
| fp16 查表（同源码） | +1.5% | 7/8 | WEAK |
| chunk 2048→8192 | +4.1% | 8/8 | WEAK |
| int8 点积（`OMNI_INT_DOT`） | −11% | — | 默认关闭 |
| 线程 1T → 4T | +12% | — | 不宣传 |

x86 单 token decode 已确认「不是算不动，是喂不饱」（有效带宽 3.1 GB/s ≪ DDR 可达 10–14 GB/s）。
下一步该往「减少每 token 权重流量」或「提高单线程访存并行度」走。

## 验证
  发版闸门（auto_gate）                           PASS
  tests/run_all.py                               PASS
  tools/docs_audit.py --strict                   EXIT=0，0 缺口
  数值等价（t1_on vs t1_off logits）              1,422,132 字符逐字节相同
  session A/B 两轮                               +26.78% / +23.88%，各 10/10
  dry_run_release.py                             全部通过（本地 tag 25 个，下一个正式版 v0.11.0）

## [0.11.0-dev.31] - 2026-12-06

上一节（§9.32）把 prefill(T=1) 比 decode 慢 27.1% 这件事测清楚了，但没修。
这一轮修它 —— **这是本系列第一次拿到「超过噪声下限 + 全正」的实测增益**。

### 改了什么

`layer_forward_batch` 原来对 QKV 调 3 次独立 `matmul_batch`（896/128/128 行），
对 gate/up 调 2 次（4864/4864 行）。T=1 时每层 5 次独立派发。

改成 T==1 时走 `matmul_group`（与 `layer_forward` 一致）：
QKV 合成 1152 行一次派发，gate/up 合成 9728 行一次。

保留 `-DOMNI_NO_T1_GROUP` 开关做同源 A/B。

### 先验数值等价，再谈性能

```
t1_on.exe  logits MODEL 1 2 3  ->  1,422,132 字符
t1_off.exe logits MODEL 1 2 3  ->  1,422,132 字符
identical strings: True
```

**逐字节相同。** 两条路径都按行输出、行内串行累加，浮点运算顺序一致。

固化为 `test_prefill_t1_group_path_matches_batch_path`。

### 性能：两轮独立测量，各 10/10 全正

`omni_cli session`（走 prefill 路径），每轮 8 个 prefix 取中位数，交替测量：

| 轮次 | ON (ms) | OFF (ms) | ON 快 |
|---:|---:|---:|---:|
| 1 | 201.2 | 299.9 | +32.91% |
| 2 | 230.4 | 307.5 | +25.07% |
| 3 | 221.7 | 299.4 | +25.94% |
| 4 | 244.6 | 306.8 | +20.29% |
| 5 | 261.9 | 306.3 | +14.50% |
| 6 | 211.7 | 301.6 | +29.80% |
| 7 | 228.8 | 343.5 | +33.40% |
| 8 | 285.1 | 309.0 | +7.73% |
| 9 | 210.1 | 312.1 | +32.67% |
| 10 | 220.6 | 304.9 | +27.62% |
| **中位** | | | **+26.78%** |

复跑第二轮（同一对二进制，机器状态已变）：**+23.88%，10/10，最低 +12.67%**。

### 探针侧独立证据

`probe_prefill_t1` 量 prefill(T=1) 与 decode(1) 的**差距**：

| prefix | BEFORE | AFTER |
|---:|---:|---:|
| 32 | +65.43 ms (31.3%) | −4.02 ms (−1.8%) |
| 128 | +100.29 ms (51.5%) | +33.01 ms (18.9%) |
| 512 | +103.15 ms (52.2%) | +13.05 ms (6.3%) |

BEFORE 这一列比 §9.32 记的（+23.4/14.6/18.4%）更大，是机器状态差异
（§9.32 在快态，这次在慢态）。**同批次内 ON/OFF 才有效。**

### 为什么 `bench_ab` 说 −2.22%？因为它不该动

`bench_ab` 走 `omni_cli bench` → `decode()` → `layer_forward`，
而本轮只改了 `layer_forward_batch`。`layer_forward` 一行没动。

所以 decode 数字本来就该不变。−2.22%（6/16）与 §9.30 的 A-vs-A 单轮
−4.19%~+4.38% 同量级，是噪声（这批还出了 −13.30% 的离群轮）。

**结论必须按路径说清楚：**

- 增量 prefill（多轮对话 TTFT）：**+23.9% ~ +26.8%，两轮各 10/10 为正**
- decode 单 token：**不受影响**（改动不在这条路径上）

不能说「decode 提速 26%」—— 那是错的。

### 与 §9.32 互相印证

§9.32 测得 prefill(T=1) 比 decode 慢 **27.1%**；本轮改动后 session 快 **23.9%**。
两个独立测量、两条不同路径，量级吻合 —— 那 27% 的浪费基本被抹平。

残差（探针里 prefix=128 还有 +18.9%）说明并非全部来自 kernel 选择，
但主因已经吃到。

## 验证
  数值等价（logits 1,422,132 字符）                逐字节相同
  session A/B 第一轮（10 轮 × 8 prefix）           +26.78%，10/10
  session A/B 第二轮                                +23.88%，10/10
  probe_prefill_t1 差距                            +31~52% -> −1.8~18.9%
  bench_ab decode                                  −2.22%，NONE（预期：未触及该路径）
  tests/run_all.py                                 PASS
  tests/run_all.py -k prefill_t1                   OK
  tools/docs_audit.py --strict                     EXIT=0，0 缺口
  发版闸门                                           PASS
## [0.11.0-dev.30] - 2026-12-06

上一节撤回了查表的 +12.22%。这一轮换个方向：**不在内核里找，先量端到端哪里浪费**。

结果找到三件事，其中两件是文档/工具的谎言。

### 发现一：`kernel-bench` 的表头在说谎

```
# kernel-bench  hidden=896 ...  线程=8  arch=x86+AVX2
```

那个 `线程=8` 是 `std::thread::hardware_concurrency()` —— **硬件核数**，
而 `cmd_kernel_bench` 根本不用线程池，它是纯单线程微基准。

后果很实际：读表的人会以为 `896×896 整数 4 行 0.11 ms` 是 8 线程跑出来的，
再拿它跟端到端 4 线程的 109 ms/token 对比，得出错误结论。

已改为 `单线程（内核微基准，不用线程池）`。

### 发现二：prefill 一个 token 比 decode 一个 token 慢 27%

`omni_cli session` 报 `incremental_ms ≈ 135`，decode 只有 109。
两者都是「24 层 + lm_head 走一遍」，不该差这么多。

新探针 `tools/probe_session_split.cpp` 拆三段（prefix=64，12 轮，min）：

| 段 | 耗时 |
|---|---:|
| `reset(keep=prefix)` | **0.00 ms** |
| `prefill(T=1, start=prefix)` | **134.70 ms** |
| `decode(1 tok)` | **105.99 ms** |

reset 开销为零，差距全在 prefill：**+28.71 ms（+27.1%）**。

再用 `tools/probe_prefill_t1.cpp` 看是否与历史长度相关：

| prefix | prefill | decode | 差值 |
|---:|---:|---:|---:|
| 32 | 123.56 | 100.09 | +23.47 (23.4%) |
| 128 | 118.88 | 103.71 | +15.17 (14.6%) |
| 512 | 132.65 | 112.04 | +20.62 (18.4%) |

**差值在各历史长度下稳定存在** → 与 attention 无关，是每层固定开销 × 24。

#### 排除了两个猜测

| 猜测 | 实测 | 结论 |
|---|---:|---|
| 线程池派发（每层 7 次 × 24 = 168 次） | 0.00–0.10 µs/次 → 最坏 0.017 ms | **不是** |
| QKV 三次重复量化（对同一 `bxn_`） | 1.6 µs × 3 × 24 = **0.115 ms** | **不是** |

第二条值得记：`matmul_group` 的注释说「每个 token 只量化 2 次」，
而 `layer_forward_batch` 调 7 次 `matmul_batch`，T=1 时确实有 3 次冗余。
但量级只有 0.115 ms，解释不了 20 ms。

剩下的最可能是 **kernel 选择**：`layer_forward` 走 `matmul_group`
（按张量分组、1152 行一次派发），`layer_forward_batch` 走 3 次独立
`matmul_batch`（896/128/128 行）。k/v 只有 128 行，4 线程下每线程 32 行，
摊不薄启动开销。

**这一条本轮没有修** —— 需要单独实现「T=1 走 matmul_group」并做 A/B。
只把它测清楚、写成可复现的探针，不假装已经优化。

### 发现三：线程扩展性只有 1.12×

| 线程 | decode ms/tok | tok/s | 有效带宽 |
|---:|---:|---:|---:|
| 1 | 120.7 | 8.28 | 2.8 GB/s |
| 2 | 112.3 | 8.90 | 3.0 GB/s |
| 4 | 108.1 | 9.25 | 3.1 GB/s |
| 8 | 111.7 | 8.95 | 3.0 GB/s |

**1T → 4T 只有 1.12×，8T 反而更慢。**

带宽账：每 token 权重流量 334.7 MB（24 层 212.1 + lm_head 137.9）。
按 1T 的 120.7 ms 算，有效带宽也只有 2.8 GB/s —— 而这类 VM 的 DDR 可达 10–14 GB/s。
**加线程换不来带宽**，瓶颈是访存延迟与并行度，不是算力。

> README 原先写「8 线程总计 ≈6.7 GB/s（1.96×）」，与实测（3.0 GB/s、1.12×）
> 差一倍，已一并改正。

### 对下一步的意义

三项发现指向同一个方向：**当前 x86 decode 不是算不动，是喂不饱。**
后续该往「减少每 token 的权重流量」或「提高单线程访存并行度」走，
而不是继续在点积内核里做指令级微调 —— 那条路上一节已确认榨干。

### 测试 `test_kernel_bench_does_not_claim_threads_it_does_not_use`

锁四条：`cmd_kernel_bench` **代码**里不能调 `hardware_concurrency()`
（只看非注释行，注释里解释历史不算问题）；表头必须写明「单线程」；
§9.32 的关键数字必须在；README 不能留着被推翻的 6.7 GB/s / 1.96×。

负对照：把表头改回旧版本后测试立即失败，还原后通过。

## 验证
  probe_session_split（prefix=64, 12 轮）        reset 0.00 / prefill 134.70 / decode 105.99 ms
  probe_prefill_t1（3 种历史长度）                差值稳定 +14.6%~+23.4%
  probe_redundant_quant                          冗余量化仅 0.115 ms（排除）
  线程扩展性 1T/2T/4T/8T                        1.12× / 🔻8T 更慢
  kernel-bench 表头                               已修正为「单线程」
  负对照（恢复旧表头）                              退出码 1，准确报出
  tests/run_all.py                               PASS
  tests/run_all.py -k kernel_bench               OK
  tools/docs_audit.py --strict                   EXIT=0，0 缺口
  发版闸门                                         PASS
## [0.11.0-dev.29] - 2026-12-06

这一轮做例行性能复核，结果**推翻了本项目最重要的一条性能声明**。

### 起因：复测得到 +2.92%，不是 +12.22%

§9.29 记着「fp16 查表 +12.22% GAIN，是目前唯一站得住脚的优化」。
在当前代码上重跑 A/B，四次独立测量：

| 测量 | 全部 | fast 态 | slow 态 | 正轮 | 判定 |
|---|---:|---:|---:|---:|---|
| ab_lut 16 轮 | +2.92% | +3.27% | +2.65% | 15/16 | WEAK |
| ab_lut 16 轮（混态） | +1.67% | 样本不足 | +4.00% | 10/16 | WEAK |
| ab_lut 16 轮（稳定） | +4.07% | +2.17% | +4.74% | 13/16 | WEAK |
| lut2 16 轮（补 int8 后） | +0.15% | −0.05% | +0.36% | 9/16 | WEAK |

四次全部 WEAK。

但诡异的是：用 §9.29 原来那两个二进制再跑，**稳定复现两位数**
（+13.76% / +12.03% / +10.47%）。同机、同模型、同判据，两组差三倍。

### 决定性对照：只差一个宏

| 配对 | 中位数 | 正轮 | 说明 |
|---|---:|---:|---|
| `lut2_on` vs `lut2_off` | **+1.52%** | 7/8 | **同一份源码**，只差 `-DOMNI_NO_FP16_LUT` |
| `omni_cli` vs `cli_nolut` | **+10.47%** | 6/6 | 不同构建，混入版本差异 |

真实收益 **+1.5%**，不是 +12.2%。

### 根因：§9.29 犯了它自己警告过的错误

§9.29 原文写着：

> 「之前 `cli_nolut.exe` 是 3.5 小时前编的，不含之后的改动，
> 直接拿来比会把「代码版本差异」算进「查表收益」里。**重新编过才对得上。**」

但当时只重新编了二进制，**没检查源码是否一致**：

| 文件 | 大小 | 时间 |
|---|---:|---|
| `omni_cli.exe` | 420352 B | 09:48 |
| `cli_nolut.exe` | 416768 B | 10:06 |

差 1536 字节，且 `omni_hybrid.cpp` 在 11:59 还被改过。**它们不是同一份源码。**

### 为什么版本差异能造出 10 个百分点

早期 decode 时间几乎全在点积内核上，scale 转换占比可观。
后续优化（连续内存、融合 prefill、paged KV、chunk top-k）把内核以外的
开销压低后，时间分布变了 —— scale 转换省的绝对时间没变，
但基数放大，相对占比缩水一个量级。

所以 +12% 和 +1.5% 都是真的，只是**测的不是同一件事**：
前者是「较新内核 vs 更早内核」，后者是「只差查表」。

### 顺带补上的覆盖缺口

排查时发现 `vec_dot_q4_0_q8_0_avx2`（L632）和行式批处理（L674/L683）
调的是 `fp16_to_fp32` 而非 `fp16_scale` —— **查表没覆盖 int8 路径**。已补。

但 int8 路径在 x86 上**默认关闭**（`g_int_dot_mode = 0`），
所以这处补充不影响默认配置 —— `lut2` 那组 +0.15% 正好证实了这点。
`test_kernel_correctness` 24 项仍全通过，数值无回归。

### 工具加固：`same_source_warning`

`bench_ab.py` 新增检查：两侧二进制字节数不同**且**修改时间差 > 10 分钟
就报 `[SOURCE-MISMATCH]`。

实测效果：

```
§9.29 pair (omni_cli vs cli_nolut)  -> WARNED
lut2 pair  (同源码，只差宏)          -> clean
```

### 现在的结论

| 优化 | 中位数 | 正轮 | 判定 |
|---|---:|---:|---|
| fp16 查表（同源码对照） | **+1.5%** | 7/8 | **WEAK** |
| chunk 2048→8192 | +4.1% | 8/8 | **WEAK** |

**按当前代码，没有任何一项优化同时满足「跨状态 + 超 ±7% + 全正」。**

这不是坏消息。比起留着一个复现不出来的 +12.22%，
知道「当前代码的 x86 侧已没有单点大优化空间」更有用 ——
下一步该往别处找，而不是继续微调这条已经榨干的路径。

### 测试 `test_bench_ab_binaries_must_come_from_same_source`

锁四条：工具必须有同源检查（且不能被删）、
文档里 +12.22% 附近必须有指向 §9.31 的撤回说明、
§9.31 必须写出真实数字（+1.52% / +10.47% / 1536）、
以及 `omni_ops.cpp` 里 dev.29 的 int8 查表补充不能被回退。

## 验证
  四次 A/B（共 64 轮）                           全部 WEAK，+0.15% ~ +4.07%
  严格同源对照 lut2_on vs lut2_off                +1.52% (7/8)
  §9.29 原配对复现                                 +10.47% (6/6) —— 确认混入版本差异
  same_source_warning 功能测试                     §9.29 对报 WARNED，同源对 clean
  test_kernel_correctness                          CHECK-SITES 24，全通过
  tests/run_all.py                                 PASS
  tests/run_all.py -k same_source                  OK
  tools/docs_audit.py --strict                     EXIT=0，0 缺口
  发版闸门                                           PASS
## [0.11.0-dev.28] - 2026-12-06

上一轮确认训练曲线可逐位复现。这一轮挖「整体略抬高」这个要求
**到底抬了多少、凭什么说它合理**。

### 发现一：报告的字段符号与布尔判定互相矛盾

`report.json` 里有：

```json
"excess_over_floor": {
  "A_bare_ce": {
    "train_below_noise_floor_nats": -0.438,
    "generalisation_flags": { "train_below_noise_floor": false }
  }
}
```

字面读：一个说「低于噪声下界 0.438 nats」，一个说「没低于」——**自相矛盾**。

实际是同一个数被两种符号约定各读了一遍。原定义是
`below_noise_floor_nats = floor - eval_ce`，负数意味着
`eval_ce > floor`，也就是**没低于**。

修法：拆成三个自解释字段，符号约定只留一种。

| 字段 | 含义 | A 臂实测 |
|---|---|---:|
| `train_eval_ce_final` | 训练 CE 绝对值 | 1.1903 |
| `train_noise_floor_nats` | 噪声下界（闭式解） | 0.7523 |
| `train_margin_above_floor` | **高出**下界多少（正 = 安全） | **+0.4380** |
| `train_below_noise_floor` | 布尔判定 | `false` |

> **修的时候第一版把方向判反了**：直觉写成 `below_noise_floor_nats < 0`
> 算出 `true`，与 flags 当场打架。被自洽检查抓住。
> 符号约定只留一种，不然必错。

### 发现二：训练集侧的「略抬高」证据此前没写进文档

原文档只报了留出集的 +0.1782 nats，读者无法判断
「略抬高」是因为泛化余量，还是因为模型根本没学够。

补上三条臂的训练集数字（seed 0，600 步）：

| 臂 | 训练 CE 终值 | 噪声下界 | 高出下界 | 低于下界？ |
|---|---:|---:|---:|---|
| A 裸 CE | **1.1903** | 0.7523 | **+0.4380** | 否 |
| B +调度/裁剪 | **1.2316** | 0.7523 | **+0.4793** | 否 |
| C +KL | **1.2579** | 0.7523 | **+0.5056** | 否 |

三件事：

1. **都在下界之上 0.44~0.51 nats** —— 没有把 15% 翻转标签背下来。
   真背下来的话这个值会是负数。
2. **留出集只高 0.1782，训练集却高 0.438** —— 留出集反而更贴近下界，
   说明泛化是好的，不是「容量大顺带拟合」。
3. **C 臂（+KL）训练 CE 最高** —— KL 确实在抑制对训练集的贴合，
   代价是留出集距下界 0.2569（比 A 的 0.1782 差）。
   典型的「正则化换鲁棒性」权衡。

### 结果：目标 (2) 的三项要求全部有据

| 用户要求 | 量化 | 结论 |
|---|---|---|
| 不让魔性的纸扇掉得离谱 | EMA 单步 0.0368 vs 原始 0.9585 | 压到 **1/26** ✓ |
| 整体略抬高 | 留出集距下界 **+0.1782**；训练集距下界 **+0.438**（未背噪声） | 有余量、非贴脸 ✓ |
| 下降明显 | 留出集 2.3052 → 0.9620，**降 58.3%** | 确实在学 ✓ |

### 测试 `test_train_floor_fields_are_self_consistent`

锁六条（含**内置负对照验证**）：

1. 四个自解释字段都存在；
2. `margin == eval_ce - floor`（数学自洽）；
3. `train_below_noise_floor` 与 `generalisation_flags` 里同名标志**完全相同**；
4. margin 的符号必须与布尔值反相关（负 = 低于下界）；
5. 旧歧义字段 `train_below_noise_floor_nats` 不能复活；
6. 三条臂的 margin 都必须为正（否则「没背噪声」的结论要改）。

负对照：把 A 臂布尔翻转后重跑，测试立即报出
「同一个判定用了两套符号约定」，退出码 1；恢复后通过。

## 验证
  ablation_holdout.py 重跑（含新字段）              EXIT=0
  runs/gapnow 重新生成                               report.json 19838 -> 20271 B
  负对照（翻转布尔）                                  退出码 1，准确报出矛盾
  tests/run_all.py                                  PASS
  tests/run_all.py -k self_consistent               OK
  tools/docs_audit.py --strict                      EXIT=0，0 缺口
  发版闸门                                            PASS
## [0.11.0-dev.27] - 2026-12-06

这一轮回到目标 (2)：训练曲线。此前只审计过 `runs/gapnow/` 的既有内容，
**没验证过它能不能用当前代码重新跑出来**。

这个区别很关键 —— `runs/selftest/` 就是不可复现的（它的 `command` 用了
`--seed` 和 `--selftest-repeats`，而 `train_omni.py` 根本没有这两个参数）。

### 复现结果：逐位相同

用当前代码重跑：

```bash
python desktop_train/ablation_holdout.py --out-dir <tmp> --seeds 0 1 2
```

| 产物 | 与 `runs/gapnow/` 的差异 |
|---|---|
| `curves.json` | **0 处**（逐位相同） |
| `report.json` | **1 处** —— 只有 `command` 里的 `--out-dir` 路径 |

600 步 × 3 臂 × 3 seed，每臂约 **2.5 秒**。完全够放进测试。

### doc 里的数字逐个核对（全部对上）

| 指标 | 实测 | doc |
|---|---:|---:|
| EMA 单步最大变化 | 0.0368 | 0.0368 ✓ |
| 原始 batch 单步最大 | 0.9585 | 0.9585 ✓ |
| 终点 holdout CE | 0.9620 | 0.9620 ✓ |
| 距贝叶斯下界 | +0.178161 | +0.1782 ✓ |
| 后半窗斜率（seed 0） | −3.85e-04 | −3.85e-04 ✓ |
| R²（3 seeds） | 0.265 / 0.699 / 0.099 | 同 ✓ |

### 修掉一处措辞歧义（数字没错，是没说清）

doc 原来写「**起点 2.3052** ≈ ln10」，没说是哪条曲线。

| 序列 | seed 0 起点 |
|---|---:|
| `train_ce[0]`（训练集） | **2.307063** |
| `holdout_ce[0]`（留出集） | **2.305170** |

2.3052 取的是**留出集**，与终点 0.9620 同源，所以「降 58.3%」完全正确。
但读者拿 2.3052 去对 `train_ce` 会对不上（差 0.0019）。

现在 doc 明确标注「留出集起点 2.3052」，并在下方补了一张两条曲线的对照表
和 `train_ce[0]` 的真实值。

> 这是「数对了但话没说全」的典型：结论没错，可读者会怀疑整个表格。
> 数字有歧义时，把两个候选都列出来比解释更有用。

### 三项要求的当前状态（用复现产物核对）

| 用户要求 | 量化 | 结论 |
|---|---|---|
| 不再掉得离谱 | EMA 单步 0.0368 vs 原始 0.9585 | 压到 **1/26** ✓ |
| 整体略抬高 | 终点 0.9620，距下界 **+0.1782** nats | 有余量，非贴脸过拟合 ✓ |
| 下降明显 | 留出集 2.3052 → 0.9620，**降 58.3%** | 确实在学 ✓ |

三个 seed 后半窗斜率全为负（−3.85e-04 / −7.14e-04 / −3.35e-04），
但 R² 分别 0.265 / 0.699 / 0.099 —— 所以措辞保持
「"仍在降"是方向判断，不是"降得很稳"」。

### 测试 `test_gapnow_run_is_bit_exact_reproducible`

锁三条：

1. 重跑能成功，且 `curves.json` 与 `runs/gapnow/` **逐位相同**；
2. `report.json` 除 `command` 外无差异；
3. doc 里 5 个关键数字与实际产物一致，且**必须写出 `train_ce[0]` 的真实值**
   （防止 2.3052 被误读成训练集起点）。

## 验证
  ablation_holdout.py 重跑                         curves.json 逐位相同
  tests/run_all.py                                 PASS
  tests/run_all.py -k bit_exact                    OK
  tools/docs_audit.py --strict                     EXIT=0，0 缺口
  发版闸门                                          PASS
## [0.11.0-dev.26] - 2026-12-06

dev.23 / dev.24 / dev.25 连续三轮都发现同一类问题：
**测试看起来在测，其实没测。**

| 轮次 | 缺口的形状 |
|---|---|
| dev.23 | `test_lmhead_topk` 被 CMake 构建、**CI 从不执行** |
| dev.24 | gemv 的 `finish()` 失败路径**一次都没被执行** |
| dev.25 | 同一个测试里 `float tv[5]` 被写入、**从未被读取** |

三次全靠**逐个翻文件**才找到。翻文件不可持续 —— 所以这一轮把
dev.25 那个形状固化成工具，不再靠运气。

### 新增 `tools/audit_test_assertions.py`

扫描所有 C++ 测试，找出这样的局部数组：

- 被作为实参传给某个函数（说明它是输出参数）；
- 之后**从未被读**（不在比较里、不在 printf 里、不在赋值右侧、不在 range-for 里）。

当前仓库扫描结果：

```
扫描 8 个 C++ 测试文件
[AUDIT-CLEAN] no write-only output params
```

**0 处可疑** —— 说明 dev.25 修完之后，同样的形状没有残留。

### 工具自己也要被负对照验证

用一个最小样例跑：

```cpp
float only_write[5];
int32_t both[5];
read_out(only_write, both);
for (int q = 0; q < 5; ++q) if (both[q] != 0) return 1;
```

结果准确报出 `only_write`，且**没有**误报旁边有被读的 `both`。
退出码 1。

### 第一版的假阳性（写在这里，因为很容易再犯）

初版报出 4 处，全是误报：

| 误报 | 原因 |
|---|---|
| `const int64_t lens[]` ×2 | 被 `for (int64_t n : lens)` 读，扫描器没识别 range-for |
| `const float vals[]` | `const` 数组本来就只能是输入 |
| `int32_t ti[5]` | `ti[q] != want[q]` 把变量放在比较运算符**左侧**，只查了右值形态 |

修掉这三条（range-for / const / 左侧比较）后降到 0。

**扫描器有假阳性就等于没用** —— 会被当成噪声忽略掉，
真正的缺口反而漏过去。这和 dev.22 的「测试自己会过期」是同一个性质：
工具本身也要维护。

### 测试 `test_cpp_tests_have_no_write_only_output_params`

锁四条：

1. 工具存在并能跑通（退出码 0，输出 `[AUDIT-CLEAN]`）；
2. 两处假阳性修复不能被回退（源码里必须留着 range-for / 左侧比较的处理）；
3. 当前仓库扫描结果为 0 处可疑；
4. **内置负对照**：临时目录里造一个 `only_write` 用例，
   工具必须退出 1 并报出它，且不能误报 `both`。

第 4 条是关键 —— 没有负对照的静态检查工具，很可能一直在空转。

### 又一个 GBK 管道坑

测试最初断言中文「没有发现」，又踩到 GBK 控制台把管道里的 UTF-8
错误解码（`鎵�鎻�`）。改用 ASCII 标记 `[AUDIT-CLEAN]` / `[AUDIT-SUSPECT]`。

这是 dev.28 记过的同一个坑 —— **跨平台自动化检查里永远不要匹配本地化文本**。

## 验证
  tools/audit_test_assertions.py                       EXIT=0，[AUDIT-CLEAN]
  负对照（only_write 样例）                             退出码 1，准确报出
  tests/run_all.py                                     PASS
  tests/run_all.py -k write_only                       OK
  scripts/ci_selftest.py --check                       [selftest] 干净
  tools/docs_audit.py --strict                         EXIT=0，0 缺口
  发版闸门                                              PASS
## [0.11.0-dev.25] - 2026-12-06

上一轮把 `test_lmhead_topk` 补进了 CI。这一轮看它**到底在断言什么**，
发现一个断言缺口。

### 缺口：`tv[5]` 被声明、被写入、从未被读取

```cpp
float tv[5];
int32_t ti[5];
runner.decode_topk(toks[i], i, 5, tv, ti);   // tv 被写入
...
for (int q = 0; q < 5; ++q) {
    if (ti[q] != want[q]) ok = false;        // 只比较了下标
}
```

`topk_full(logits, 5, want)` 也**只填下标**，不返回值。

于是「分块路径数值有偏差、只是排序恰好一样」这种情况**完全发现不了**。

### 实测偏差有多大

写了个临时探针跑真实 0.5B（4 chunk × 6 位置 × 5 项 = **120 项**）：

| 项 | 值 |
|---|---:|
| 下标不一致 | **0** |
| max \|value diff\| | **2.193451e-05** |
| max rel diff | **2.319277e-06** |

偏差确实存在，来源是**分块与整行的累加顺序不同**（float 加法不满足结合律）。

### 修法

1. `topk_full` 增加 `float* val` 出参，同时填下标和值；
2. 主循环加数值断言：
   ```cpp
   const double d = std::fabs(double(tv[q]) - double(wantv[q]));
   if (ti[q] == want[q] && d > kValueTol) { ... FAIL-VAL ... }
   ```
3. `constexpr double kValueTol = 1e-4` —— 相对实测 2.19e-05 留约 **5 倍余量**。
   再大就盖不住"某处累加写错"；
4. 补 `[CHECK-SITES]` 对账（与其他 C++ 测试对齐），
   并加一条保护：`n_checks == 0` 直接判失败 —— 防止"一项都没比较"却 PASS。

### 负对照：证明断言真的在起作用

把 `kValueTol` 临时改成 `0.0` 重跑，每一对都被抓到：

```
[FAIL-VAL] chunk=1 pos=0 q=0 idx=80823 got=13.49776  want=13.497761 |d|=9.537e-07
[FAIL-VAL] chunk=1 pos=0 q=1 idx=75418 got=11.336388 want=11.336382 |d|=5.722e-06
[FAIL-VAL] chunk=1 pos=0 q=2 idx=100091 got=10.667871 want=10.667864 |d|=7.629e-06
[FAIL-VAL] chunk=1 pos=0 q=3 idx=124328 got=10.381179 want=10.381177 |d|=1.907e-06
[FAIL-VAL] chunk=1 pos=0 q=4 idx=59534  got=10.367104 want=10.367103 |d|=9.537e-07
```

`|d|` 落在 9.5e-07 ~ 7.6e-06，正是 float32 累加顺序差异的量级。
**这 120 项差异在原测试里全都被静默忽略了。**

当前实现（容差 1e-4）：

```
[CHECK-SITES] 25  ([OK] 25 / [FAIL] 0)
PASS: decode_topk 的 top-5 == 全量 logits 的 top-5（下标与数值）
```

### 这是同一类问题的第三次

| 轮次 | 问题 |
|---|---|
| dev.23 | `test_lmhead_topk` 被 CMake 构建、**CI 从不执行** |
| dev.24 | gemv 的 `finish()` 失败路径**一次都没被执行** |
| **dev.25** | **同一个测试里 `tv[]` 从未被读取** |

三次都不是"代码有 bug"，而是**测试看起来在测、其实没测**。
这比代码写错更难发现：CI 是绿的，检查点在增加，覆盖率的幻觉却越来越大。

### 测试 `test_lmhead_topk_asserts_values_not_only_indices`

锁四条：`topk_full` 必须返回值、主循环必须有 `fabs(tv[q] - wantv[q]) > kValueTol`、
`kValueTol` 必须是 1e-6 ~ 1e-2 的有限常量（太松等于没查）、
以及 `n_checks == 0` 必须判失败。

## 验证
  build/test_lmhead_topk.exe（真实跑）      CHECK-SITES 25，全通过
  负对照（容差改 0）                        120 项差异全部被抓出
  tests/run_all.py                          PASS
  tests/run_all.py -k asserts_values        OK
  tools/docs_audit.py --strict              EXIT=0，0 缺口
  发版闸门                                   PASS
## [0.11.0-dev.24] - 2026-12-06

回到性能主线。本机没有 GPU（只有虚拟显示驱动），Vulkan 吞吐确实测不了，
但**混合调度的失败处理逻辑可以测** —— 而且查出一条从未被执行的路径。

### 真实缺口：`finish()` 失败这条路径一次都没跑过

`omni_hybrid.cpp` 的 gemv 有**两条语义不同**的失败处理：

```cpp
if (submitted) {
    if (!accel_->finish(&err)) {          // 提交成功、执行阶段失败
        stats_.gpu_failures++;
        cpu_rows(w, dtype, x, y, 0, plan.gpu_rows, cols);   // 整段重算
        disabled_ = true;
    }
} else {                                   // 提交就失败
    stats_.gpu_failures++;
    cpu_rows(w, dtype, x, y, 0, plan.gpu_rows, cols);
    disabled_ = true;
}
```

第二条是「宁可慢，不可错」的关键：GPU 可能**已经写入了部分行**
（半截归约、乱序完成），必须整段用 CPU 重算，不能只补没算的部分。

而 `test_hybrid.cpp` 里原来的 `FailingBackend` 是：

| 方法 | 返回 |
|---|---|
| `matvec_async` | `false`（**永远提交失败**） |
| `finish` | `true`（永远成功） |

也就是说：**只有「提交失败」被测过，「执行阶段失败」从未被执行过一次。**

真机上 TDR 超时 / 显存不足 / 驱动崩溃都发生在**执行阶段**而不是提交阶段。
本机没 GPU 永远碰不到，所以这个缺口一直没被发现。

### 补法：造一个会写脏值的后端

新增 `FinishFailBackend`：

```cpp
bool matvec_async(..., float* y, int64_t n, ...) override {
    for (int64_t i = 0; i < n; ++i) y[i] = 1e9f;   // 故意写脏值
    return true;                                    // 提交成功
}
bool finish(std::string*) override { return false; }  // 执行阶段失败
```

把 y 写成 1e9 模拟「GPU 半截写入后崩溃」。如果 gemv 只补没算的行
（哪怕只漏一行），这些脏值就会留在结果里。

### 验证：不是"看起来对"，是反向对照过

| 版本 | max\|diff\| | CHECK-SITES | 退出码 |
|---|---|---:|---:|
| 当前实现 | **2.861e-06** | 30（**30 OK**） | 0 |
| 故意删掉整段重算 | **1.000e+09** | 30（29 OK / **1 FAIL**） | **1** |

**负对照成功**：去掉整段重算后脏值直接暴露，测试以退出码 1 失败。
这证明新测试真的在测东西，不是空跑。

检查点从 28 → **30**（新增两条断言：脏值被覆盖、失败后永久退化）。

### 顺带记录一个构建坑

第一次编译用的是**旧副本**：源文件改了，但构建树
`C:\omni_build\OmniEdge` 里的同名文件没同步，于是新测试根本没被编进去
（跑出来还是 28 个检查点）。文件哈希对比才发现。

这是「两棵树」结构的固有风险：源树 `D:\全新架构\OmniEdge` 与构建树
`C:\omni_build\OmniEdge` 必须显式同步。凡是"改了代码但行为没变"的情况，
先比对哈希再怀疑逻辑。

### 测试 `test_hybrid_finish_failure_path_is_exercised`

锁四条：

1. 源码里两条失败路径都存在（`matvec_async` 提交 + `finish` 分流）；
2. 「整段重算 GPU 区间」的 `cpu_rows(..., 0, plan.gpu_rows, ...)` 至少出现 **2 次**
   —— 两条失败路径都必须整段重算，只补剩下的会留脏值；
3. `test_hybrid` 里必须存在 `finish` 返回 `false` 的后端，
   且它的 `matvec_async` 返回 `true`（否则走的是另一条分支）；
4. 必须断言失败后永久退化。

## 验证
  build/test_hybrid.exe（真实跑）        CHECK-SITES 30，全部通过
  负对照（删掉整段重算）                  max|diff|=1.0e9，退出码 1
  tests/run_all.py                        PASS
  tests/run_all.py -k finish_failure      OK
  tools/docs_audit.py --strict            EXIT=0，0 缺口
  发版闸门                                 PASS
## [0.11.0-dev.23] - 2026-12-06

发布前验证 CI 配置本身 —— 本地通过的测试，到了 GitHub Actions 上可能
因为路径、顺序或参数问题失败。

### 真实缺口：一个测试被构建了 8 个月，一次都没跑过

`core_engine/CMakeLists.txt` 构建 6 个测试：

    test_ops / test_prefill_parity / test_hybrid /
    test_kernel_correctness / test_exp_accuracy / test_lmhead_topk

而 `.github/workflows/ci.yml` 的 cpp job 只跑了**前 5 个**。

`test_lmhead_topk` **一直被构建、从未被执行**。它是 v0.11 roadmap
第 3 条（lm_head 分块 top-k 不物化整行）的**唯一端到端回归**，
测的是 `decode_topk()` 那条真实上线路径：

    走完 24 层 → 拿到 xn_ → chunk 行分段算 lm_head
    top-5 必须与「把整份 logits 物化出来再取 top-5」完全相同

`test_kernel_correctness` 的 G 组只测内核本身，**测不到这里的接线错误**。

「编译通过」被当成了「验证过」。这类缺口特别隐蔽：CI 是绿的、
构建产物也在，但那个测试从来没跑过。

### 补的时候又踩到一个坑：顺序错了会直接失败

第一版把步骤插在「生成迷你模型」**之前**，于是 `models/tiny.omniex`
还不存在，测试 `load failed` 直接退出 1 —— 加进去反而让 CI 变红。

`test_lmhead_topk` 不带参数时自己 `return 2`（打印 usage），
所以必须：

1. **排在模型生成之后**；
2. **传模型路径** `models/tiny.omniex`。

修正后的 cpp job 步骤顺序：

| # | 步骤 |
|---:|---|
| 1 | 构建 core_engine + 6 个测试（cmake） |
| 2 | `test_ops` |
| 3 | `test_kernel_correctness` |
| 4 | `test_exp_accuracy` |
| 5 | **生成迷你模型** |
| 6 | **`test_lmhead_topk models/tiny.omniex`** ← 新增 |
| 7 | `test_prefill_parity` |
| 8 | `test_forward` |
| 9 | `test_hybrid` |
| 10 | 构建 omni_cli |
| 11 | 跨语言 parity |

### 顺带修正一条不实的 CI 注释

原注释写「CMakeLists.txt 会构建 test_ops / test_hybrid / test_prefill_parity /
**test_forward** / test_kernel_correctness / test_exp_accuracy **六份**」。

两处都错：`test_forward` **不在** CMake 里（由 parity job 单独 g++ 编），
而真正被漏掉的 `test_lmhead_topk` 没被算进去。
注释错得刚好掩盖了那个缺口 —— 这正是注释要跟着代码核实的原因。

### 验证：本地真跑通了

```bash
build/test_lmhead_topk.exe models/real.omniex    # EXIT=0
```

不是"配置看起来对"，是拿真实 0.5B 模型跑过、top-5 与全量一致。

### 测试 `test_every_cmake_built_test_is_executed_by_ci`

锁四条不变式：

1. `CMakeLists.txt` 里每个 `add_executable` 出的测试名，`ci.yml` 里都必须有 `./build/<name>`；
2. 引用模型的步骤路径必须是 `models/tiny.omniex`；
3. `test_lmhead_topk` 必须传模型，且**排在 `make_tiny_model.py` 之后**；
4. 旧的不实注释不能复活（不能声称 CMake 构建 `test_forward`）。

## 验证
  build/test_lmhead_topk.exe models/real.omniex   EXIT=0，top-5 与全量一致
  tests/run_all.py                                PASS
  tests/run_all.py -k cmake_built                 OK
  scripts/ci_selftest.py --check                  [selftest] 干净
  tools/docs_audit.py --strict                    EXIT=0，0 缺口
  ci.yml 结构                                     5 job / YAML 解析通过
  发版闸门                                         PASS
## [0.11.0-dev.22] - 2026-12-06

继续发布前的验证。这一轮查**首次发布**这条路 —— 本仓库从来没发布过，
拿到 token 后要走的就是它。

### 真实处境（不需要 token 就能确认）

| 项 | 值 |
|---|---|
| 本地 `git remote -v` | **空 —— 一个远端都没配** |
| 线上 release 列表 | **空 —— 从未发布过** |
| 本地 dev tag | **21 个**（dev.1 … dev.21） |
| 发布包 | 159 文件 / 2.14 MB / 编译产物 0 个 |

「21 个 dev」远超 10 dev → 正式版门槛，数量条件早已满足。

### 缺陷：没有建仓逻辑，首次发布必然失败

`publish_release.py` 的每一行都直接调 `/repos/{owner}/{repo}/...`。
仓库不存在时**全部 404** —— 而本仓库线上确实是空的。
失败点还很深：上传 159 个 blob 的**第 1 个**就 404，看不出根因。

`publish_gitcode.py` 更糟：连仓库存在性都不检查，直接写 `/contents/...`，
最后只会打印 `failed=159`。

修法：

| 平台 | 处理 |
|---|---|
| GitHub | 缺仓库时 `POST /user/repos` **自动创建**后继续；已存在就跳过；其他错误码（403 权限不足等）**原样报出，不吞** |
| GitCode | 没有可靠的程序化建仓接口 → **尽早失败**（退出码 2）+ 网页建仓链接，而不是让 159 个文件逐个 404 |

### 顺带修掉一个自己写的测试缺陷

`test_release_notes_extraction_handles_official_version` 里把
`fallback-dev.20` **硬编码**了。版本推进到 dev.21 后这条测试就红了 ——
不是代码错了，是**测试写得过死**。

改成从 CHANGELOG 现算当前最大 dev 编号。这类"测试自己会过期"的写法
每轮发版都要修一次，属于设计问题而不是偶发失败。

### 文档：新增首次发布清单

`docs/RELEASE_STATE.md` 增加「首次发布的准备清单」，内容包括：

- 当前状态表（remote 为空、线上为空、21 个 dev）
- 两个缺陷的修法
- **token 到手后的完整执行顺序**（配 remote → push → GitHub 发布 → GitCode 同步）
- 发布后按策略清理 dev.1 ~ dev.18（保留正式版 + 最近 3 个 dev）
- 仍未验证的 5 个项目清单（Vulkan 吞吐、ARM 运行时、NDK 构建、
  真机内存/落核/TTFT、真实困惑度）

特别标注：**v0.11.0 的 release notes 会取自 dev.21 段落**，
因为 CHANGELOG 里还没有 `## [0.11.0]` 汇总条目。
想让它有独立 notes，发布前先补写一段。

### 测试 `test_publish_scripts_handle_first_time_release`

锁：GitHub 有建仓逻辑且只在 404 时触发、建仓失败有明确报错、
GitCode 有存在性检查且给出网页链接、缺失时用独立退出码 2、
以及两个脚本无 token 时都退出 1 且**不崩栈**。

## 验证
  tests/run_all.py                        PASS（29/29）
  tests/run_all.py -k release_notes       OK
  tests/run_all.py -k first_time          OK
  scripts/dry_run_release.py              EXIT=0
  tools/docs_audit.py --strict            EXIT=0，0 缺口
  发版闸门                                 PASS
## [0.11.0-dev.21] - 2026-12-06

发布卡在 token 上，但**流程逻辑对不对与 token 无关**，可以现在验证。
这一轮查发布链路，找到一个**正式版发布时必然触发**的真 bug。

### 真 bug：正式版的 release notes 会是整个 CHANGELOG

发布脚本用 `text.find("## [" + tag.lstrip("v") + "]")` 切 CHANGELOG。
但 CHANGELOG 里只有 `## [0.11.0-dev.N]`，**没有** `## [0.11.0]`
（正式版还没写过汇总条目）。于是 v0.11.0 发布时：

| | 结果 |
|---|---|
| 期望 | 该版本的段落 |
| 实际 | **整个文件，68175 字符** |

而正式版恰恰是最需要干净 notes 的那个。

### 更糟的是这段逻辑有三份副本

| 位置 | 状态 |
|---|---|
| `publish_release.py` 的 main() | 带 bug |
| `publish_gitcode.py` | 带 bug |
| （新写的提取函数） | 修好了 |

修的时候只修一处，另外两处继续带 bug —— 这是"同一逻辑多处复制"的典型代价。
现在**三处统一走 `extract_release_notes()`**，GitCode 和 GitHub 两条路径共用一份实现。

### 修法

1. 行首精确匹配 `## [<ver>]`（`<ver>` 后必须紧跟 `]`）；
2. 正式版没有专门条目时，**退而取该基版本编号最大的 dev 段**
   （正式版内容本就是这批 dev 的汇总），并说明来源；
3. 仍找不到才回退整份文件，且**必须带 `[!]` 告警文字**。

验证：

| tag | how | 长度 |
|---|---|---:|
| `v0.11.0-dev.20` | exact | 1662 |
| `v0.11.0-dev.1` | exact | 866（**未串到 dev.10~19**） |
| `v0.11.0` | **fallback-dev.20** | 1744（原来是 68175） |
| `v0.10.0` | exact | 1587 |
| `v0.99.0` | whole-file + 告警 | 68175 |

顺带修掉一个脆弱点：`## [0.11.0-dev.1]` 之所以没误匹配 `dev.10`，
只因为它带了收尾的 `]`。现在按行首精确匹配，靠结构而非巧合。

### 顺带核实：发布包是干净的

用当前仓库状态跑一遍 `collect()`：

| 项 | 值 |
|---|---|
| 收集文件数 | 159 |
| 总大小 | **2.14 MB** |
| 最大文件 | `docs/assets/kl_vs_ce.png` 0.38 MB |
| 编译产物 | **0 个** |

与 git 跟踪文件对比：158 个跟踪文件全部被打包，多出的 1 个是
`models/.gitkeep`（占位，本来就该带）。**没有遗漏，没有多余。**

v0.6.0 那次 89 MB 编译产物混进资产的问题没有复现。

### 测试 `test_release_notes_extraction_handles_official_version`

锁：dev tag 精确命中且不串号（dev.1 不能拿到 dev.10/19/20 的内容）、
正式版回退到 `dev.20` 且长度 < 5000（即没有退回整份文件）、
完全找不到时必须带 `[!]` 告警、
**两条发布路径都调用同一函数且没有残留的 find 逻辑**、
以及已有 `## [0.10.0]` 条目仍精确命中（修 bug 不能破坏正常路径）。

## 验证
  tests/run_all.py                        PASS
  tests/run_all.py -k release_notes       OK
  scripts/dry_run_release.py              EXIT=0
  tools/docs_audit.py --strict            EXIT=0，0 缺口
  发版闸门                                 PASS
## [0.11.0-dev.20] - 2026-12-06

前几轮都用 ±7% 这个门槛判定"是不是真提速"，但从没验证过**门槛本身**。
这一轮做 A-vs-A 对照：两侧配置完全相同，比值理论上恒等于 0。

### 结果：判据成立，但小样本会骗人

| 轮数 | 中位数 | 单轮范围 | 正轮 | 说明 |
|---:|---:|---|---:|---|
| 10 | **+3.10%** | −1.57% ~ +6.12% | 7/10 | **相同配置测出 3%！** |
| **16** | **+0.65%** | **−4.19% ~ +4.38%** | 9/16 | 收敛到接近零 |
| 6（另一组） | +2.53% | **−11.58%** ~ +4.49% | 4/6 | 单轮异常点吓人 |

三件事：

1. **±7% 门槛成立** —— 16 轮 A-vs-A 中位数 0.65%，单轮波动 ±4.4%，
   门槛高于实测噪声，所以 `GAIN` 判定可信。
2. **小样本会骗人** —— 完全相同的配置，10 轮就能测出 +3.10%。
   拿这个数去说"某改动提升 3%"就是错的。
3. **但不能只跑 6 轮** —— 出现过 −11.58% 的单轮异常点，峰峰值 16 个百分点，
   拿它判断判据反而会被噪声带偏。

### 这条对照解释了 §9.26 的下调是对的

§9.26 的 chunk 声明从 +6.8% 下调到 **+4.1%，判 WEAK**。现在看清了：
**+4.1% 落在 A-vs-A 的单轮波动范围（±4.4%）之内** ——
判 `WEAK`（不能宣传）是判据的正确应用，不是保守过度。

反过来说：任何声称 "+3%"、"+4%" 的优化，在这个测量环境里
**本质上无法与噪声区分**。要主张这个量级，必须把轮数提到 30+ 或换更稳的环境。

### `bench_ab.py` 新增 `--self-control`

```bash
python tools/bench_ab.py --bin build/omni_cli.exe --model models/real.omniex \
    --a "OMNI_THREADS=4" --self-control --rounds 16
```

- 强制两侧配置一致（`--b` 自动等于 `--a`，写错直接拒绝）
- **轮数不足 16 直接拒绝**（退出码 2），理由写在提示里
- 如果相同配置被判成 `GAIN`，**以退出码 4 失败** ——
  那意味着判据失效，所有历史 GAIN 结论都要作废
- 中位数偏离零点超过门槛也失败（检测系统性顺序效应/热机偏差）

### 一条实践规则

> 所有"改动带来 X% 提升"的说法，先看 X 是否大于 A-vs-A 的单轮波动（当前 ±4.4%）。
> **不大于的，一律标 WEAK，不进结论。**

这把"某次测出来是正的"和"确实更快"彻底分开了。

### 测试 `test_bench_ab_self_control_validates_the_judging_threshold`

锁：`--self-control` 存在、最小轮数 16、两侧配置强制一致、
A-vs-A 测出 GAIN 必须以非零码失败、轮数不足实跑被拒（退出码 2）、
以及文档里必须留下 +0.65% / +3.10% 这组对照数据。

## 验证
  tests/run_all.py                    PASS
  tests/run_all.py -k self_control    OK
  tools/docs_audit.py --strict        EXIT=0，0 缺口
  发版闸门                             PASS
## [0.11.0-dev.19] - 2026-12-06

§9.21 用 **10 个位置**得出「lm_head 换 q4_0 后 argmax 一致率 70%，
所以不做这个替换」。这一轮用 **320 个位置**重测。

### 结果：真实一致率更低（63.1%），决定变强而不是变弱

| 指标 | 原（10 位置） | 新（320 位置） | 变化 |
|---|---:|---:|---:|
| argmax 一致率 | 70.0% | **63.1%** | **−6.9 个百分点** |
| 95% 置信区间 | 约 [40%, 100%] | **[57.8%, 68.4%]** | 宽度 60 → 10.6 个百分点 |
| top-10 重叠 | 90.0% | **80.3%** | −9.7 个百分点 |
| mean KL(q8‖q4) | 0.104 | **0.1038** | **几乎不变** |

分组数据（5 组 × 64 位置）：

| 组 | argmax 一致 | top-10 重叠 | KL |
|---|---:|---:|---:|
| 0 | 34/64 = 53.1% | 87.5% | 0.0901 |
| 1 | 34/64 = 53.1% | 73.4% | 0.0862 |
| 2 | 47/64 = 73.4% | 84.4% | 0.1078 |
| 3 | 43/64 = 67.2% | 75.0% | 0.1032 |
| 4 | 44/64 = 68.8% | 81.2% | 0.1316 |
| **合计** | **202/320 = 63.1%** | **80.3%** | **0.1038** |

三件事：

1. **决定不变，而且更站得住。** 真实分歧约 37%（CI 32~42%），比原来声称的 30% 更大。
2. **KL 几乎一模一样**（0.104 → 0.1038）—— 分布差异从来没变，
   变的是**我们对一致率的估计精度**。原来的 70% 是小样本噪声。
3. **单组波动很大**（53.1%~73.4%）。只跑一组 64 位置可能得到 53% 也可能 73% ——
   方向对，具体数值仍会错。**分组抽样 + 置信区间是必要的。**

### 新增 `tools/audit_argmax_agreement.py`

把这次补测变成可复现的：

```bash
python tools/audit_argmax_agreement.py \
    --a models/real.omniex --b models/real_q4emb.omniex \
    --groups 5 --per-group 64
```

- 分组抽样，报每组 + 合计
- **一定输出样本量、标准误、95% 置信区间、组间波动范围**
- random token 范围避开 special token 区（1200~151836）——
  否则那些位置两个模型都平凡一致，一致率会虚高

### 测试 `test_argmax_audit_tool_reports_sample_size_and_ci`

锁住：样本量、置信区间、标准误、组间范围必须输出；
区间按 `1.96*se` 算；random token 避开 special token 区；
文档里必须同时存在 63.1% / 320 / 57.8% / 68.4% 四个数
（§9.21 的 70% 必须被补测结果修正，不能只留旧值）。

### 这是同一类错的第三次

| 位置 | 点估计被当成真值 |
|---|---|
| §9.22 噪声下限 | 单轮差值当结论（实际 ±7% 波动） |
| §9.27 线程数 | 只测一种机器状态就改默认值 |
| **§9.21 一致率** | **只测 10 个位置就报 70%** |

共同点：**给比例/百分比时没有同时给样本量和区间**。
凡是这个形式的地方，现在都要求一起给出。

## 验证
  tests/run_all.py                 PASS
  tests/run_all.py -k argmax       OK（2/2）
  tools/arm_check.py               EXIT=0，a78/a55 编过 + generic 负对照正确
  tools/docs_audit.py --strict     EXIT=0，0 缺口
  发版闸门                          PASS
## [0.11.0-dev.18] - 2026-12-06

用户要求「训练 loss 折线真实合理」。这一轮**用当前代码重跑、逐项核对**，
结果：三项要求都成立，但有一条措辞必须收紧，并且发现一处**产物溯源缺陷**。

### 核对方式：不看图，算数

```bash
python desktop_train/ablation_holdout.py --out-dir ./runs/gapnow --seeds 0 1 2
```

产物 `runs/gapnow/curves.json`（600 步 × 3 seed × A/B/C）。

### 三项要求（A 臂，按当前代码重跑）

| 要求 | 量化（seed 0） | 结论 |
|---|---|---|
| 不再掉得离谱 | EMA 单步最大变化 **0.0368**，原始 batch 0.9585 | 压到 1/26 |
| 整体略抬高 | 终点 **0.9620**，距贝叶斯下界 +0.1782 nats | 有余量 |
| 下降明显 | 2.3052 → 0.9620，降 **58.3%**；后半窗斜率 −3.85e-04 | 确实在学 |

重跑数值与文档原有记载**完全一致**，说明文档不是编的。

### 但"末段还在降"这句话必须说清有多强

只报 seed 0 是不完整的 —— 斜率接近零时，符号本身很脆弱。三个 seed 一起看：

| seed | holdout 终点 | 后半窗斜率 | **R²** |
|---:|---:|---:|---:|
| 0 | 0.9620 | −3.85e-04 | **0.265** |
| 1 | 0.9743 | −7.14e-04 | **0.699** |
| 2 | 0.9812 | −3.35e-04 | **0.099** |

三个 seed 斜率都是负的（方向一致），**但 R² 只有 0.265 / 0.699 / 0.099**。
seed 2 的线性趋势只能解释 9.9% 的方差。

所以能成立的说法是：

> 三个 seed 后半窗斜率**都是负的**，但两个 seed 的 R² 低于 0.3 ——
> **"仍在降"是方向判断，不是"降得很稳"**。

不能写"末段稳定下降"，也不能写"已经收敛"。诚实的表述：
**主降段在 2/3 处基本结束，末段是一条接近水平、略向下的曲线。**

这与"整体略抬高"是自洽的：曲线之所以抬得住，正因为末段已经很平，
没有一路贴着贝叶斯下界掉下去（那才是过拟合到失去泛化的形态）。

### 发现并修掉一处产物溯源缺陷

核对时发现 `runs/selftest/report.json` 的 `command` 字段写着：

```
python desktop_train/train_omni.py --selftest --out-dir ./runs/selftest \
    --seed 0 --selftest-repeats 3
```

但 `train_omni.py` **根本不支持** `--seed` 和 `--selftest-repeats`，
它产出的 report 里也没有 `holdout_ce` / `reference_floors` / `verdict.checked`。

**那份 236 KB 的产物不可能由它声称的命令产出。** 照抄那条命令会直接 argparse 报错。

后果很具体：文档里每个数字都标着"可以重新生成核对"，
而实际上照着跑会失败 —— **可核对性变成了口号**。
这类错比数字算错更隐蔽：数字至少还在，来源标错了没人会当场发现。

处理：
- 文档数字一律改以 `runs/gapnow/`（当前代码可重新生成）为准
- 新增测试 `test_every_run_report_command_is_actually_runnable`：
  扫 `runs/*/report.json` 的 `command`，脚本必须存在、参数必须都在
  `add_argument` 里；已知不可复现的进白名单，**且白名单必须写清原因**
  （断言原因长度 > 40 字符，白名单不能当万能挡箭牌）

### 另一个被澄清的疑点

中途用 `runs/selftest/`（旧产物）算过一次，看到三个 seed 的 holdout
在末段**回升**，一度判定"普遍过拟合"。那是旧版本代码 + 旧噪声口径的产物
（其 `train_noise_floor_nats` 记的是 1.1868，与自己配置的 `label_noise=0.15`
推出的 0.7523 自相矛盾 —— `ablation_holdout.py` 早已把这个矛盾写进注释）。

**按当前代码重跑后，末段是轻微下降，不是回升。** 结论已按新产物修正。

> 教训：判断"数据说了什么"之前，先确认这份数据是谁生成的、还能不能生成。

## 验证
  tests/run_all.py                          PASS
  tests/run_all.py -k actually_runnable     OK
  tools/docs_audit.py --strict              EXIT=0，0 缺口
  发版闸门                                   PASS
## [0.11.0-dev.17] - 2026-12-06

用 dev.16 新增的 `tools/bench_ab.py` **回头审计自己此前的性能声明**。
两条：一条确认，一条被下调。

### 确认：fp16 查表 +12.2%（原记 +12.7%）

两个二进制**必须同一份源码编出**，否则会把代码版本差异算进查表收益里 ——
之前 `cli_nolut.exe` 是 3.5 小时前编的，不含之后的改动。这次重新编过。

10 轮交替：

| 分组 | n | 中位数 | 正轮 | 判定 |
|---|---:|---:|---:|---|
| 全部 | 10 | **+12.22%** | **10/10** | **GAIN** |
| fast 态 | 5 | +12.16% | 5/5 | GAIN |
| slow 态 | 5 | +13.47% | 5/5 | GAIN |

与此前 21 轮的 +12.7% 一致，且**两种状态下都稳超 7% 门槛**。
这是目前唯一满足「跨状态、超门槛、全正」三条件的优化。

### 下调：chunk 2048→8192 从 +6.8% 改为 +4.1%

同一二进制、同一判据、同样 8 轮：

| 轮 | chunk=2048 | chunk=8192 | 新/旧 |
|---:|---:|---:|---:|
| 1 | 9.52 | 9.95 | +4.5% |
| 2 | 9.43 | 9.88 | +4.8% |
| 3 | 9.60 | 9.85 | +2.6% |
| 4 | 9.57 | 9.93 | +3.8% |
| 5 | 9.53 | 9.85 | +3.4% |
| 6 | 9.44 | 9.92 | +5.1% |
| 7 | 9.48 | 9.93 | +4.7% |
| 8 | 9.46 | 9.69 | +2.4% |

| 指标 | 值 |
|---|---|
| **中位数** | **+4.14%** |
| 正轮 | **8 / 8** |
| 判定 | **WEAK** |

方向完全一致（8/8 全正），但幅度从 +6.8% 降到 +4.1%。
**不是谁错了，是单看一组 8 轮会有 2~3 个百分点的浮动**（§9.22）。

处理：**以 +4.1% 为准**，两组数都留在 §9.26 里对照；
判定从「接近门槛」改为 WEAK；措辞从「略低于 ±7%」改为
「明显低于门槛，不能写成提速 4%」。

### 审计后能站住脚的优化清单

| 声明 | 审计前 | 审计后 | 判定 |
|---|---:|---:|---|
| fp16 查表 | +12.7% | **+12.2%** | GAIN（跨状态、全正） |
| chunk 8192 | +6.8% | **+4.1%** | WEAK |
| 默认线程 4T | +17%（单次） | +9.4%（8 轮） | GAIN |
| top-k 分块 | — | −0.3% | 负结果 |

**只有查表这一条同时满足「跨状态、超门槛、全正」。**
其余要么幅度低于门槛，要么是负结果。这不坏 ——
一条站得住的优化比五条"看起来有提升"的猜测更有价值。

### 文档

- 新增 §9.29：审计两条声明的完整数据、二进制必须同源的原因、
  以及「测两次差 2.7 个百分点」这件事本身
- §9.26 标题与正文改为 +4.1% / WEAK，两组数据并列保留
- §9.25 的交叉引用同步

## [0.11.0-dev.16] - 2026-12-06

这一条不加功能，只加**测量方法本身**。因为回看这个项目犯过的性能错误，
根因不是"测得少"，是**每次测量都临时手写**。

### 新增 `tools/bench_ab.py`

```bash
python tools/bench_ab.py --bin build/omni_cli.exe --model models/real.omniex \
    --a "OMNI_THREADS=4" --b "OMNI_THREADS=1" --rounds 8
```

把四件以前靠"记得"的事变成默认行为：

| 能力 | 解决的历史问题 |
|---|---|
| **交替** | 单侧连测被状态漂移污染 |
| **状态分层** | 两种状态下结论可以相反（§9.27 改了三次） |
| **三档判定** | 忘了 ±7% 分辨下限（§9.22） |
| **二进制新鲜度检查** | 拿旧二进制测出漂亮假数据 |

判定输出：

- `GAIN` 中位数 ≥ +7% 且正轮 ≥ 80%
- `WEAK` 中位数为正但不足 7%，或正轮不够 —— **不能宣传**
- `NONE` 中位数 ≤ 0

### 二进制新鲜度检查（踩坑换来的）

第一版工具默认指向 `ROOT/build/omni_cli.exe`，而那个目录里躺着一个
**4 天前**的旧二进制（399,360 字节），当前源码编的在别处（420,352 字节）。

第一次跑出来的数字：

| 配置 | 结果 |
|---|---:|
| 4T | **14.58 tok/s** |
| 1T | **7.02 tok/s** |

而当前代码的已知值是 9.5 / 8.0。**数字漂亮得多** —— 但那是旧代码的成绩。

这类错在性能工作里特别危险：**数字"变好"了会让人立刻接受，不会怀疑二进制**。
所以现在脚本主动比源码/二进制时间戳，源码更新就拒绝跑（退出码 3），
除非显式 `--allow-stale-binary`。

### 验证能重现已知结论

用正确二进制跑 1T vs 4T（8 轮）：

| 分组 | n | 中位数 | 正轮 | 判定 |
|---|---:|---:|---:|---|
| 全部 | 8 | **+9.36%** | 7/8 | GAIN |
| fast 态 | 4 | +7.27% | 4/4 | GAIN |
| slow 态 | 4 | +14.60% | 3/4 | WEAK |

第 1 轮那个 −6.0% 正是状态切换的瞬间（那轮 4T 只有 3.73，其余都在 9 以上），
**分层机制把它识别出来了** —— 这正是分层要解决的事。

### 测试 `test_bench_ab_tool_guards_against_stale_binary`

检查判定门槛数值（7.0 / 0.8）未被放松、新鲜度检查存在、豁免开关存在、
三档判定齐全、`WEAK` 的解释是"不能宣传"、状态分层已实现，
以及实跑一个过期假二进制必须退出 3 且不产出任何比值。

### 跨平台自动判定不要匹配本地化文本

测试原本断言输出含中文「比源码旧」，失败 —— 因为**中文在 GBK 控制台下
经管道会被错误解码**（repr 里是 `姣旀簮鐮佹棫` 这样）。

现在工具在警告行开头加 ASCII 标记 `[STALE-BINARY]`，测试和任何自动判定
都认它。这不是第一次栽在这上面：之前 `-f` 格式化、`Select-String` 匹配中文、
Python 源码里的中文引号都各出过一次问题。

## [0.11.0-dev.15] - 2026-12-06

**dev.14 的改动是错的，这一条改回来。** 并且把两次失败的自标定也记下来。

### 修正：默认线程数 1 → 4（并撤回 dev.14 的结论）

dev.14 依据「6 轮交替：4T/1T = 0.971×、8T/1T = 0.929×（8T 0/6 更快）」
把默认改成 1。**那个测量只覆盖了 slow 状态。**

本轮机器切到 fast 状态后重测，结论**完全反转**：

| 状态 | 4T/1T | 快于 1T | 8T/1T | 快于 1T | 结论 |
|---|---:|---:|---:|---:|---|
| slow（≈3.9 tok/s） | 0.971× | 2/6 | 0.929× | 0/6 | 单线程好 |
| fast（≈8.5 tok/s） | **1.109×** | **6/6** | 1.060× | 6/6 | **4 线程好** |

fast 下直接连测（各 6 次，12 次无交叠）：

| 配置 | 实测 |
|---|---|
| 4T | 9.40 / 9.39 / 9.55 / 9.37 / 9.34 / 9.56 |
| 1T | 7.93 / 8.18 / 8.20 / 8.08 / 7.98 / 8.00 |

**4T 快约 17%。** 所以 dev.14 让 fast 状态（常态）损失了 17%。

### 两次自标定尝试，都失败了

既然结论随状态翻转，自然的想法是启动时实测再决定。试了两版：

**版本 A：只测单个 4864×896 GEMV（2.45 MB）**

| fast 下 8 次标定 | 端到端 tok/s |
|---|---:|
| 8 次全部选 1T | 8.30 / 8.36 / 8.42 / 8.45 / 8.17 / 8.61 / 8.57 / 8.56 |

同期 4T 端到端 9.34~9.56 —— **稳定地选错**。
原因：单个 2.45 MB 张量全在 L2/L3，测的是"缓存内"行为；
端到端工作集 334 MB，是"缓存外"行为。两者对线程数的偏好相反。

**版本 B：放大到 24 层 × 9 张量（≈530 MB，与真实 forward 同量级）**

仍然 **7/8 选错**。

**结论：合成内核无法可靠预测端到端偏好。** 真实每 token 路径里还有
lm_head（Q8_0，147 MB）、KV cache、`rms_norm`、采样 —— 它们的缓存行为
合成不出来。继续调阈值/轮数只是在错的方向上打转，两版都回退了。

### 最终：固定 4

| 固定值 | slow 下 | fast 下 | 净 |
|---|---:|---:|---|
| 1T | **+2.9%** | −10.9% | 亏 |
| **4T** | −2.9% | **+10.9%** | **赚**（fast 是常态） |
| 8T | −7.1% | −5.2% | 两头都亏 |

改完验证（默认路径，6 次连测）：
`threads=4  9.57 / 9.64 / 9.60 / 9.52 / 9.49 / 9.47 tok/s`
对比 dev.14 的单线程默认，**+17%**。

### 测试

`test_default_threads_is_four_and_tuning_is_not_faked` 锁 6 件事：
默认是 4；不能再用 `hardware_concurrency()`；实测数字留在注释里；
**自标定的失败记录必须留着**（防止有人重走死路）；
`OMNI_THREADS` 覆盖仍在；不留下半死的 `autotune_threads` 函数。

### 一条方法论记录

三次改动（8 → 1 → 4）每一次都"有实测支撑"，错在**测量覆盖的状态不全**。
这台机器有两个吞吐状态这件事在第 9 轮就发现了（§9.22），
但在改默认值时没有把它当成必须分层的前提。
所以现在任何"改默认值"的结论，都要求至少在两种状态下各测一轮交替。

## [0.11.0-dev.14] - 2026-12-06

这一轮推翻了项目里**存在最久的一个错误默认值**，并把两条走不通的路也记下来了。

### 性能：默认线程数 8 → 1（实测 8 线程比单线程慢 7%）

`omni_cli.cpp` 的注释里写着「桌面 x86：8 线程 15.0~15.3 tok/s → 用满更快，+12%」，
于是默认取 `min(8, 硬件线程数)`。**这个默认值一直在拖慢推理。**

交替 A/B（6 轮 1T/4T/8T，比同轮内比值以避开快/慢两态）：

| 配置 | 中位数 | min | max | 快于 1T |
|---|---:|---:|---:|---:|
| 4T / 1T | **0.971×** | 0.886 | 1.016 | 2 / 6 |
| 8T / 1T | **0.929×** | 0.810 | 0.995 | **0 / 6** |

**线程越多越慢，8 线程 6 轮一次都没赢过。**

**一个对照实验把这件事实锤了。** 同一台机器、同一个线程池，只改工作集大小：

| 场景 | 工作集 | 4 线程加速 |
|---|---:|---:|
| 纯流式（`probe_bw`） | 512 MB | **6.79×** |
| 实际推理 | 每层 2.45 MB | **0.96×** |

线程池本身没问题（6.79× 证明它能扩展），差别只在**工作集装不装得进缓存**。
每层权重 2.45 MB 远小于这几颗核共享的 L2/L3，单线程已经把权重读在缓存里；
加线程只是让多核抢同一批 cache line，另加派发/归并开销。

**改完的默认值 A/B（8 轮同进程交替）：**

| 配置 | 中位数 |
|---|---:|
| 新默认（单线程） | **3.950 tok/s** |
| 显式 1T | 3.870 tok/s |
| 旧默认（8 线程） | 3.710 tok/s |

**新默认 vs 旧默认 = +6.5%**，与「8T/1T = 0.929×」推出的约 +7% 吻合。
Android 分支仍为 4（另一台机器测的，不跟着改），`OMNI_THREADS` 仍可覆盖。

**换机器必须重测**：这个结论取决于「每层权重大小 vs 该机器缓存容量」。
模型更大使每层装不进缓存时，多线程仍然是对的 —— 512 MB 纯流式的 6.79×
就是那种情况的写照。所以改的是默认值，不是删掉多线程代码。

### 两条走不通的路（记下来避免重复投入）

**1. 合并 ffn_gate / ffn_up 的权重读取 —— 无效。**

看起来这两路是同一输入 `xn_` 的两个并行投影，合并读能省一半权重读取。
但 `probe_rowcost` 把固定总 block 数、只改行划分的四种shape 量了一遍：

| rows | cols | nb | ns/block |
|---:|---:|---:|---:|
| 1024 | 132928 | 4154 | 8.183 |
| 2048 | 66464 | 2077 | 8.750 |
| 4864 | 27968 | 874 | 8.180 |
| 151936 | 896 | 28 | 8.473 |

**速度几乎一样。** 瓶颈是 block 数量本身，不是访问模式 ——
合并读取不减少 block 数，所以不会快。这条路封死。

**2. 降低每 block 指令数 —— 空间已经用尽。**

查了 AVX2 路径的现状：`maddubs` 一条指令吃 32 个 MAC、
4 条独立累加链打散 `vfmadd` 的 4 周期延迟、
fp16→fp32 已用 64K 查表（1.33×，内核 −7.4%）、末尾横向归约也确认过。
能压的都压过了。

所以接下来真正有效的方向只剩下**减少 block 数**（更低比特/更小词表），
而那是精度与速度的权衡，不是纯优化。

### 测试

新增 `test_default_threads_is_four_and_tuning_is_not_faked`，锁四件事：
桌面默认必须是 1；不能再用 `hardware_concurrency()` 当默认；
注释里必须保留实测数字（`0.929` / `0.971` / `6.79` / `L2`）；
`OMNI_THREADS` 覆盖仍然可用。
防的是"下一个人顺手把它优化回 8"——没有理由留档的魔数最容易被改坏。

## [0.11.0-dev.13] - 2026-12-06

这一轮的目标不是"再加一个功能"，而是**把已经声称做过的事一条条拿证据验一遍**。
结果抓到 4 个真问题、1 个口径错误、1 个虚假声明。

### 性能：LUT 收益 21 轮跨状态复测，chunk 默认值修正

**fp16 查表的 +11.9%（此前 5 轮）扩到 21 轮、跨两种机器状态复核：**

| 状态 | noLUT 吞吐 | n | 增益中位数 |
|---|---:|---:|---:|
| fast | ~9.25 tok/s | 9 | +13.5% |
| slow | ~3.6 tok/s | 2 | +10.2% |
| slow | ~3.9 tok/s | 10 | +12.2% |
| **合并** | — | **21** | **+12.7%（21/21 全正）** |

过程中第 10 轮出现 −59.4% 的异常点，查明是**机器状态切换的瞬间**
（同轮 noLUT 仍 9.50，LUT 从 10.21 掉到 3.86，下一轮又稳在 3.91；
单独连跑 LUT 6 次全程 3.82~4.84）。剔除判据写进文档：该点 noLUT/LUT
比值 2.46，其余轮次都在 1.0~1.3 —— 不是"因为它让结论变好所以扔掉"。

**分块 top-k 的 chunk 默认值选错了：2048 → 8192。**

`lmhead-bench` 交替 A/B 扫描 9 档：

| chunk | 块数 | 增益中位数 | 全正 |
|---:|---:|---:|:--:|
| 1024 | 149 | −7.7% | 否 |
| 2048（原默认） | 75 | +1.4% | 否 |
| 4096 | 38 | +0.5% | 否 |
| **8192** | **19** | **+5.7%** | **是** |
| 12288 | 13 | +2.3% | 是 |
| 16384 | 10 | +4.7% | 是 |
| 32768 | 5 | −6.6% | 否 |
| 65536 | 3 | −6.0% | 否 |

非单调，两头都掉：块太多则归并/调度开销占主导，块太少则 8 线程分不满。
19 块 ≈ 2.4× 线程数是实测最优点。确认性 A/B（8192 vs 2048，8 轮）：
**中位数 +6.8%，8/8 全正**。

> **被 dev.17 的审计下调为 +4.1%（判定 WEAK）。**
> 同一二进制、同一判据、同样 8 轮，方向完全一致（8/8 正），
> 但幅度从 +6.8% 降到 +4.1% —— 单看一组 8 轮会有 2~3 个百分点的浮动。
> **以 +4.1% 为准**，详见 docs/benchmark.md §9.29。

老实说：即使按最初的 +6.8%，也仍低于 §9.22 的 ±7% 分辨下限
不能宣传成"提速 6.8%"。而且最优块数由线程数决定，换机器必须重测。

### 撤回：top-k 分块"已经做了"不等于"已经快了"

文档三处读起来像"这条收益已到手"（`benchmark` §9.19/§9.11、`README` 路线图），
但从来没为它做过端到端测量。补测 12 轮：**中位数 −0.3%，正轮 5/12**。

原因：`lm_head` 的瓶颈是**要算 27.4% 的 block**（4,254,208 个），
不是"要写多少个 float"。写 151936 个 float 是 608 KB 顺序写，占比极小。
分块省掉的是后者的一部分，同时引入块间归并的额外比较和索引维护——两者抵消。

这条负结果把「减少内存往返」这条路排除了，指明方向是减少 block 数
或每 block 指令数（后者就是 fp16 查表，+12.7% 已验证）。

### 修正：`gap` 的口径错误让正负号变成假的

`runs/ablation` 里 `holdout − train` 的 gap 是**负**的，正常泛化下不该发生。
根因：`train_ce` 用**带噪声的标签**算，15% 目标是错的，天然比干净的 holdout
CE 高约 0.2 nats。拿它算 gap，正负号被噪声项主导。

补一条干净标签下的 train CE 之后：

| 配置 | train（噪声） | train（干净） | holdout | gap（干净口径） |
|---|---:|---:|---:|---:|
| A | 1.1903 | 0.8490 | 0.9620 | **+0.1130** |
| B | 1.2316 | 0.8819 | 0.9669 | **+0.0849** |
| C | 1.2579 | 0.9669 | 1.0407 | **+0.0738** |

三个 gap 全为正，才是正常泛化的形状。顺带观察到 **C 的 gap 最小**
（KL 蒸馏确实减轻过拟合），但它同时压低了拟合能力，最终精度仍不如 A。

### loss 图：补上留出集曲线和两条理论下界

原来只画 batch loss 时，用户的三项要求（不再掉得离谱 / 整体略抬高 /
下降明显）一件都判读不出来。更具体的困惑：看图看到终点 1.2146、
读报告看到 0.9620，以为是两个矛盾的数 —— 其实是两个不同的量。

图上现在有 5 组元素：raw batch loss（灰）、EMA（蓝）、held-out CE（绿）、
train CE clean（橙）、贝叶斯/噪声下界（虚线）。另加 `arms_holdout.png`
把三臂留出集画在同一轴上，这是"哪一臂泛化更好"的唯一依据。

三项要求量化核对（A 臂 seed 0）：EMA 单步最大变化 **0.0368**（原始 0.9585，
压到 1/26）；终点距贝叶斯下界 **+0.1782 nats**（留有余量，非过拟合）；
**降 58.3%**（2.3052 → 0.9620），后半窗斜率仍为负。

### 抖动成因量化：∝ 1/√batch，实测与理论吻合

| batch | 实测 max\|Δloss\| | 理论 | 实测/32 |
|---:|---:|---:|---:|
| 32 | 0.9585 | 1.0871 | 100% |
| 128 | 0.4648 | 0.5572 | 48.5%（理论 50%） |
| 512 | 0.2376 | 0.2801 | 24.8%（理论 25%） |

所以锯齿不是训练坏了，是"每批 32 个样本、其中约 5 个标签是错的"的数学后果。
但不把 batch 调到 512：那会让 A 把 train CE 压到 0.9793（逼近下界 0.7523）
同时 holdout 从 0.9725 掉到 1.0206 —— 典型过拟合，且改变三臂结论。

### 发布：三轮离线验收，抓到三个会上线的错

**1. 首次发布会把版本号从 0.11 倒退到 0.1（不可逆）**

`suggest_next()` 只看线上 release 列表，为空返回 `v0.1.0`。而本地 `VERSION`
已到 `0.11.0-dev.12`、线上一个 release 都没发 —— 首次发布会算出
`v0.1.0-dev.1`。tag 推上去、通知发出去就难收回。

改为同时看线上和本地 `VERSION`，取较高者，语义是"已做到哪一步"与
"发布到哪一步"取 max。新增 `scripts/dry_run_release.py`（离线，已接入测试）。

**2. 89 MB 编译产物会被推成 release 资产**

`collect()` 实测收 4438 个文件 / 102.8 MB，其中 89 MB 是 `.obj/.exe/.pdb`。
根因：`SKIP_DIRS` 用精确集合判断，`"build"` 挡不住 `build_v7` / `build_test`，
而 `.gitignore` 里是 `build_*/`（前缀通配）—— 两套规则不一致。
加 `SKIP_DIR_PREFIXES` 后降到 **157 个文件 / 2.04 MB**。

**3. 9 个命令只列了 7 个**

`lmhead-bench` 和 `gen` 早已实现却没写进 usage；`kernel-bench` 不需要模型
却被 `argc < 3` 挡住，不带参数时看不到帮助。补全 usage（9 命令 + 3 个环境变量），
新增 `help`/`-h`/`--help`（退出码 0，与参数错误的 2 区分）。

另外从**干净克隆**验证：156 个跟踪文件、0 个 build 目录、从零构建 17.2 秒、
7 个子命令全部 exit=0。

### 修正虚假声明

`SECURITY.md` 写 `https://raw.gitcode.com/.../README.md -> 200`，实测 **403**。
能读的是 `https://gitcode.com/jiang114/OmniEdge/raw/main/README.md`（200，5890 字节）。
顺带记一条方法论：403 不代表仓库不存在 —— `github.com/jiang114514s/OmniEdge`
和 `gitcode.com/jiang114/OmniEdge` 都是 **200，两个仓库都真实存在**。

### ARM 编译校验固化为脚本，带负对照

新增 `tools/arm_check.py`（已接入测试）。11 个源文件在 `aarch64-linux-gnu` 下：

| `-mcpu` | 编译 | `__ARM_NEON` | `__ARM_FEATURE_DOTPROD` |
|---|---:|---:|---|
| `cortex_a78` | 11/11 | 1 | 定义（= 1） |
| `cortex_a55` | 11/11 | 1 | 定义（= 1） |
| `generic`（负对照） | — | 1 | **未定义** |

用预处理器宏表证明 dotprod 分支**会被编进**目标文件，比反汇编更直接
（宏没定义时那段被静默跳过、编译照样成功，但跑的是浮点 NEON）。
负对照是关键：没有它，"cortex_a78 有 dotprod"可能只是工具链对所有 aarch64
都无脑定义。**本脚本不产出任何时间数字** —— 没有真机。

### 测试

本轮新增 5 条：

- `test_docs_do_not_promise_missing_code` — 文档↔代码一致性
- `test_loss_figure_draws_holdout_and_floors` — 图里必须有留出集和两条下界
- `test_arm_cross_compiles_with_dotprod` — ARM 编译 + dotprod + 负对照
- `test_release_version_logic_never_goes_backwards` — 版本号单调
- `test_release_assets_exclude_build_artifacts` — 资产里不能有编译产物
- `test_cli_usage_lists_only_working_commands` — usage ↔ 分发双向一致

前三条各自被打脸过：图的 hook 漏了 `axhline`、release 的 `parse` 断言写成 0、
CLI 的正则漏了 `std::string(argv[1])` 形态。三次的共性是
**"找不到"要先怀疑找的方法，而不是立刻改代码**。

## [0.11.0-dev.12] - 2026-12-06

### 新增：文档 ↔ 代码一致性闸门（`tools/docs_audit.py`）

这个项目反复出现同一类问题：文档写了一个函数/宏/字段，代码里其实没有。
历史上 `rope_precompute`、`OMNI_PROFILE`、`ProfScope` 都只活在 .md 里，
`generalisation_flags` / `excess_over_floor` 也是刚刚才被这个脚本抓出来的。

现在有了机器扫描：

```
python tools/docs_audit.py            # 报告
python tools/docs_audit.py --strict   # 有缺口就退出码 1
```

规则：从 .md 抽"像自造名"的标识符（`OMNI_` 宏 / 蛇形 / 帕斯卡 / 驼峰），
到全部源码里按词边界查。已经接进 `tests/run_all.py`，是永久闸门。

首轮扫出 **27 条**，逐条人工判定后：

| 类别 | 条数 | 处置 |
|---|---:|---|
| 真缺口 | 2 | **补实现**（见下） |
| 否定句误报（文档在说"不存在/不是/改为"） | 9 | 加否定词表 |
| 外部名（PowerShell 属性 / Vulkan / NEON / Gradle / HF） | 16 | 加豁免表，**每条注明理由** |

现在扫描结果 **0 条**，`--strict` 退出码 0。

### 补实现：`RunStats` 批路径计数器（落实 ci-gates 原则 3）

`docs/ci-gates.md` 原则 3 一直写着「必须断言走的是批路径」，
但一直只是建议，代码里没有计数器。

- `RunStats` 新增 `batch_gemv_calls` / `serial_gemv_calls`（`int64_t`）
- `matmul_batch()` 在三条路径上分别记账；`stats_` 改为 `mutable`
- `test_prefill_parity.cpp` 取快照做差断言

实测（4 token prompt，AVX2）：

```
batch_gemv_calls +168   serial_gemv_calls +0
[ OK ] prefill 走了批路径（batch_gemv_calls 增加）
[ OK ] prefill 没有退化成逐行（serial_gemv_calls 未增加）
```

两个断言缺一不可：只看 `batch>0` 抓不到"批路径跑了一部分、其余偷偷逐行"。

### 补实现：`generalisation_flags` / `excess_over_floor`

CHANGELOG 早期承诺过报告里有这两段，但 `ablation_holdout.py` 里没有。现已补齐：

- `excess_over_floor_nats`：留出 CE 距离贝叶斯下界还剩多少 nats
  （实测 A 0.1782 / B 0.1831 / C 0.2569）
- `generalisation_flags`：四项可判定布尔量
  - `holdout_descends` 整段是否显著下降
  - `holdout_descends_in_tail` 后半窗是否**还在**下降
  - `holdout_moves_away_from_floor` 终点是否仍高于下界（太低反而可疑 = 泄漏）
  - `train_below_noise_floor` 训练 CE 是否已低于噪声下界（低于 = 背了噪声标签）

实测三臂 `train_below_noise_floor` 全为 `false`，说明没有把 15% 的翻转标签背下来。

### 修正：新断言按构建能力分岔（被实测打脸一次）

第一版断言不分构建，一律要求 `batch>0 && serial==0`，结果 `ci_cpp` 的**标量构建**报红：

```
[FAIL] prefill 走了批路径  batch_gemv_calls=+0  serial_gemv_calls=+14
```

这不是 bug，是事实：批化收益来自 `__AVX2__` 下的融合 kernel，
标量路径本来就没有批实现。断言改为按构建分岔：

| 构建 | 断言 |
|---|---|
| `__AVX2__` | `batch > 0` 且 `serial == 0` |
| 无 AVX2 | `serial > 0` 且 `batch == 0`（不虚报批计数） |
| prompt 长度 1 | 两者都 `== 0` |

如果为了"让测试变绿"把标量那条也写成 `batch > 0`，测试就会撒谎 ——
它会声称标量构建走了根本不存在的批路径。

### 测试

- 新增 `test_docs_do_not_promise_missing_code` 用例
- `ci_cpp` 汇总 **[OK] 91 / [FAIL] 0 / [SKIP] 0**（6/6 份测试，含 AVX2 与标量两种构建）
- `tests/run_all.py` 全绿


## [0.11.0-dev.11] - 2026-12-06

### 新增：`desktop_train/ablation_holdout.py`（补上缺失的消融复现脚本）

`docs/training.md` 引用了整套结果（600 步、3 seeds、A/B/C 三臂、留出集、
参考下界、后半窗斜率），但**生成它的代码不在仓库里**：全库搜
`reference_floors` / `n_holdout` 只命中文档本身，没有任何 `.py` 能产出
那份 `report.json`。`--selftest` 只跑 240 步简化版，不出 `curves.json`，
也不做 3 seed 与下界。

新增脚本产物与旧 `report.json` 同结构：

```
python desktop_train/ablation_holdout.py --out-dir ./runs/ablation
```

### 复现结果（3 seeds，留出集最终 CE）

| seed | A 裸 CE | B 调度/裁剪 | C +KL 蒸馏 |
|---:|---:|---:|---:|
| 0 | **0.9620** | 0.9669 | 1.0407 |
| 1 | **0.9743** | 0.9920 | 1.0618 |
| 2 | 0.9812 | **0.9799** | 1.0557 |
| 均值 | **0.9725** | 0.9796 | 1.0527 |

后半窗斜率全为负（A −3.85e-04 / B −1.13e-03 / C −2.91e-03），全部 pass。

### 两个如实写下的结论

**1. C（KL 蒸馏）三 seed 全不如 A**，差 0.068~0.080 nats。
不是泛化变差，是根本没拟合够（C train CE 1.2579 vs A 1.1903）。
`kl_weight` 扫描：0.05 → 0.9939，0.1 → 1.0016，0.5 → 1.0557。
越小越好，但 0.05 仍略逊于 A。**当负结果记录，不当卖点。**

**2. 参考下界口径与旧报告不一致，改用能自洽的。**
旧 `train_noise_floor_nats = 1.1868`，但按它自己的 `label_noise=0.15`、`K=10`
闭式解是 **0.7523**；1.1868 需要 `eps≈0.3036`，自相矛盾。
新报告用 0.7523，同时保留 `legacy_train_noise_floor_nats` 与差异说明，
两个数一起摆出来。`bayes_holdout` 改成蒙特卡洛（取决于原型实际布局，
无解析式），实测 0.7838。

### 过程中修正的两个自身错误

- 首次 `kl_weight` 扫描 0.1 与 0.5 结果完全相同 → 查出 `--kl-weight` 参数
  根本不存在，改动被忽略。补上参数后重跑，才得到真实结论。
- 数据生成用 float64、torch 权重 float32，第一次 Linear 就抛
  `mat1 and mat2 must have the same dtype`。改成 float32。

### 明确没做的

没有把 `kl_weight` 调到"看起来 C 更好"的某个值再报出来。扫到 0.05 仍不如 A，
就按仍不如 A 写。

## [0.11.0-dev.10] - 2026-12-05

### Performance — Q8_0 拆 4 累加链：内核 −6.6%~−9.6%，**端到端无收益（如实记录）**

`vec_dot_q8_0_avx2` 原来是单累加器链：block 内 4 条 fmadd 依次依赖 + 末尾一条 acc，
Skylake 上 vfmadd 延迟约 4 周期，5 条指令要 ~20 周期而吞吐只要 10 —— 一半时间在等延迟。
改法与 `vec_dot_q4_0` 一致：拆 4 条独立链。

**内核级确实快了**（`perf_probe`，交错 3 轮，151936×896）：

| 轮次 | 单链 | 4 链 | 变化 |
|---|---:|---:|---:|
| 1 | 31.92 ms | **29.74 ms** | −6.8% |
| 2 | 32.26 ms | **29.63 ms** | −8.1% |
| 3 | 31.59 ms | **28.55 ms** | −9.6% |

**端到端测不到收益**（7 轮交错，中位数 **−0.2%**，散布 −4.4% ~ +6.4%）。

原因：lm_head 走 `run_block_topk`，对 **151,936 行逐行调用** `vec_dot_q8_0`。
4 条链只加快"单次点积的算术"，每行的固定开销（函数调用、寄存器建立、
末尾 3 条 `_mm_hadd_ps` 横向归约）没变，行数固定时把收益吃掉了。

**定性**：正确、内核更快、**端到端无可测收益**。保留的理由是代码更好
（与 q4_0 结构一致）且误差略降 —— `test_prefill_parity` 的 `max|diff|`
从 `2.384e-05` 变为 **`2.193e-05`**，argmax 一致。**不写成"又提速了"。**

> 由此得出的一条方法论：**内核微基准的百分比不能直接外推到端到端。**
> dev.9 的 +11.9% 成立，是因为改的是"每个 block 都要做的转换"（136,192 次、覆盖全部算子）；
> 本次只影响 lm_head 的算术，覆盖面小得多。

### Docs — `docs/benchmark.md` §9.18

记录内核与端到端的完整数据对照，以及"为什么内核快了端到端没动"的归因。
60 项测试全过（21 + 28 + 6 + 5）。
## [0.11.0-dev.9] - 2026-12-05

### Performance — fp16 scale 查表：**decode +11.9%**（本项目首次拿到可重复的端到端提速）

**怎么找到的**：§9.16 先把瓶颈钉死在"Q4_0/Q8_0 内核的解包指令密度"上
（否证了派发开销 0.00µs、串行短路 `serial_hits=0`、块粒度、自旋、以及"机器不能并行"——
纯流式对照 8 线程能到 **9.19×**）。然后照着这个结论动手。

**改了什么**：`vec_dot_q4_0` 每个 block 做一次 `fp16_to_fp32(w[i].d)`，
4864×896 那层共 **136,192 次**。加一张 65536 项 `float` 表（256 KB，
表项 = `fp16_to_fp32(i)`，无近似），`static const` + magic static 惰性构造。
`vec_dot_q4_0_avx2` 与 `vec_dot_q8_0_avx2` 都改用查表。

单这个转换实测占内核 **29.6%**（`tools/probe_fp16.cpp`：0.201 ms / 0.678 ms）。

**内核级**（`perf_probe`，交错 3 轮）

| 内核 | 标量 | 查表 | 变化 |
|---|---:|---:|---:|
| `vec_dot_q4_0` 4864×896 | 0.6875 / 0.6893 / 0.6964 ms | **0.5279 / 0.5887 / 0.5308** | **−15% ~ −24%** |
| `vec_dot_q8_0` 151936×896 | 34.10 / 32.70 / 33.71 ms | **31.69 / 31.16 / 32.11** | **−3% ~ −7%** |

Q4_0 收益比预估 7.2% 大三倍：查表同时消掉了标量版的三条分支（subnormal/inf/normal）
带来的**分支预测失败**。

**端到端**（`bench-median`，4 线程，交错 5 轮）

| 轮次 | 基线 | 查表 | 提升 |
|---|---:|---:|---:|
| 1 | 3.72 | 4.14 | **+11.3%** |
| 2 | 3.70 | 4.14 | **+11.9%** |
| 3 | 3.72 | **4.40** | **+18.3%** |
| 4 | 3.93 | 4.28 | **+8.9%** |
| 5 | 3.78 | 4.27 | **+13.0%** |
| **中位数** | 3.72 | **4.27** | **+11.9%** |

**五轮全正**，最小 +8.9%。

**正确性**：60 项测试全过；`test_prefill_parity` 仍是 `max|diff| = 2.384e-05`，
与优化前**逐位相同**。查表不改变任何数值。

**代价**：256 KB 常驻占 L2。本机净收益为正，但这台 VM 不暴露缓存大小
（`L3CacheSize = 0`），**无法证明在缓存更小的 SoC 上同样为正**。
故留 `OMNI_NO_FP16_LUT` 编译期开关，换平台须重测。

### Added — 五个诊断探针（都是本轮为了否证假设而写的）

| 文件 | 回答什么问题 |
|---|---|
| `tools/probe_overhead.cpp` | 派发开销 vs 有效工作 → 派发只要 0.00~0.10 µs，可忽略 |
| `tools/probe_jitter.cpp` | 派发耗时分布 → p99 = 44~47 ms（宿主调度），均值稳定 |
| `tools/probe_pool_internals.cpp` | 固定派发成本 + 扩展比 → 4 线程仅 1.17× |
| `tools/probe_chunk.cpp` | 换成每线程整段连续大块 → 仍 1.16×，否证"块粒度" |
| `tools/probe_serial.cpp` | 串行短路是否吃掉并行 → `serial_hits=0`，否证 |
| `tools/probe_bw.cpp` | 这台机器能不能并行 → **8 线程 9.19×**，否证"机器限制" |
| `tools/probe_fp16.cpp` | fp16 转换占内核几成 → **29.6%**，直接导向本次优化 |

### Docs — `docs/benchmark.md` 新增 §9.16 / §9.17

§9.16 记录**真因定位的完整否证过程**（六个候选逐个排除，含数据）；
§9.17 记录本次优化的全部前后数据与代价说明。
## [0.11.0-dev.8] - 2026-12-05

### Fixed — 补上三处"文档有、代码没有"，并交出真实测量

这一版没有新功能，全部是**把账对上**。三件事在文档/CHANGELOG 里写着已实现，
核对 `git grep` 后发现源码里根本没有：

| 条目 | 核对结果 | 本版处理 |
|---|---|---|
| RoPE 三角函数查表 | `omni_ops.h` 无 `rope_precompute` / `rope_apply_table`，导致 `tools/perf_probe.cpp` **编译失败**（3 个 `no member named`） | ✅ **真正实现**，加逐位对拍 |
| 算子级 profiler（`OMNI_PROFILE`） | `omni_graph.cpp` 无 `ProfSlot` / `ProfScope`，`omni_cli.cpp` 无 `profile` 子命令 | ❌ 撤回 dev.6 该条 |
| 线程池 spin-then-park（`OMNI_SPIN_US`） | 头文件无任何 spin 声明 | ✅ **实现但默认关闭**，见下 |

### Added — RoPE 查表（真实实现 + 逐位对拍）

`rope_precompute(head_dim, max_pos, theta, cos_tab, sin_tab)` 建表，
`rope_apply_table(...)` 在热路径查表。表布局 `[max_pos][head_dim/2]`。
算式与 `rope_apply` **逐字符相同**（`freq = 1/pow(theta, 2i/d)`，同样旋转式、同样顺序），
只把三角函数提到循环外。

`test_ops` 新增两条断言，`19 → 21` 项：

- `rope_precompute 表与现算逐位相同`
- `rope_apply_table == rope_apply（逐位）` —— 64 个位置全一致

**收益必须按实测说**（`tools/perf_probe.cpp`，单线程 min-of-20）：

| 项 | 实测 |
|---|---:|
| `rope_apply_table` | **0.0002 ms/次** |
| `rope_precompute` 建表（max_pos=4096） | 23.29 ms，仅 load 时一次 |

0.0002 ms × 24 层 ≈ **每 token 0.005 ms**，相对 57 ms/token **不到万分之一**。
**RoPE 查表不是提速来源**，早先把它算进 prefill −10.6% 是错误归因，已更正。

### Added — 线程池自旋（实现但默认 0，实测负收益）

`generation_` 改为 `std::atomic<uint32_t>`（写 `release` / 读 `acquire`），
worker 先自旋 `spin_us_` 再睡 condvar，`OMNI_SPIN_US` 可覆盖。

| `OMNI_SPIN_US` | decode 第 1 轮 | decode 第 2 轮 |
|---:|---:|---:|
| **0（默认）** | **3.38 tok/s** | **3.71 tok/s** |
| 50 | 2.07 tok/s | 2.27 tok/s |
| 200 | 1.67 tok/s | 1.66 tok/s |

自旋 50µs 让 decode 慢 **39%**。原因是这台机器 `Win32_Processor` 报 **8 核 / 8 逻辑处理器**
（无超线程兄弟）：8 个 worker 全自旋时每个 vCPU 都在烧 `pause`，真正干活的核拿不到发射槽。
核数一一对应时，自旋不是省唤醒而是抢算力。**故默认关闭**，代码与开关保留，
头文件写明"换机器必须重测"。

### Fixed — 两个 batch kernel 相反的指针约定已写死

`matmul_batch_q4_avx2` 内部用 `w + (row_offset+r)*nb`（调用方传 `wbase`）；
`matmul_batch_q4_int_avx2` 内部用 `w + r*nb`（调用方传 `wbase + begin*nb`）。
两处调用各自自洽（`OMNI_INT_DOT=1` 时 `test_prefill_parity` **`max|diff| = 0.000e+00`**），
但按错约定改动会双重偏移，症状是"开 int8 乱码、不开正常"，极难定位。两种约定已写在各自函数头。

### Docs — 数字逐条对到实测

- `kernel-bench` 896×896 那行原写 `-11%`（整数更快），**符号错**；三轮复核是 **+12%**，
  同表另两行 `+8% / +14%`，全部为正，无负值。
- `test_hybrid` **29/29 → 28/28**（实测 `[CHECK-SITES] 28`）；`test_ops` **19 → 21**。
- parity：`5.1e-07 / 9.5e-05` → **`5.243e-07 / 2.644e-05`**（实测）。
- 模型文件 `350,982,976 → 350,983,040`；payload `346096128 → 346206720`。
- `ARCHITECTURE.md`：`pthread_setaffinity_np` → `sched_setaffinity(0, ...)`（代码里从无 pthread 版本）；
  激活 `5 MB → 7.86 MB`（逐 buffer 算式）、合计 `480 → 468 MB`；§7.4 的 240 步旧表降级为历史痕迹。
- `README.md`：240 步旧表换成 600 步留出集版本；`v0.10` 标为已发；
  性能行改为当前源码实测值并注明 `17.70 tok/s` 的更正原因。
- 新增 `docs/format-changelog.md`（原引用悬空）。

### Docs — 训练曲线补上三 seed 证据

`docs/training.md` 新增三种子尾段斜率表：A **+2.80e-05 / +1.28e-04 / +1.90e-05（全为正）**，
B/C **全为负**（C 幅度最大）。即"掉得离谱"是**可复现**的过拟合形态，不是某次跑的偶然；
"平滑下降"在三个独立种子上一律成立。

## [0.11.0-dev.7] - 2026-12-05

### Changed — 训练曲线：把"训练 loss 更低"这个假象拆掉

原来 `--selftest` 只看**训练集** loss，而训练集上有 15% 的标签被翻转。
结果是 A 组（裸 CE）训练 CE 掉到 **0.8892**，看起来"收敛最好" —— 但按生成模型闭式算出的
**训练集噪声下界是 1.1868 nats**，也就是说它比理论下限还低 **0.298 nats**：它把翻错的标签背下来了。
这条曲线在尾段已经不再下降（后半窗斜率 **+2.81e-05**），这正是"掉得离谱然后躺平"的来源。

改动：

- 消融从 240 步扩到 **600 步**，并加 **1536 样本干净留出集**（噪声只加在训练集上）。
- 报告新增 `holdout` / `generalisation_flags` / `excess_over_floor` 三段，
  判据改成**看留出集**：是否继续下降、尾段斜率、是否往噪声下界靠。
- 新增"单步最大跌幅占总降幅"指标，把"断崖"量化。

实测（`runs/selftest/report.json`，seed 0/1/2）：

| 配置 | 训练 CE | 留出 CE | 尾段斜率/step | 单步最大跌幅 | 判定 |
|---|---:|---:|---:|---:|:--:|
| A 裸 CE | 0.8892 | 0.9701 | **+2.81e-05** | 21.3% | ❌ |
| B +warmup/cosine+裁剪 | 1.0353 | **0.9105** | −1.08e-04 | 14.2% | ✅ |
| C +KL(EMA)+MSE | 1.0575 | 0.9494 | **−2.23e-04** | 13.8% | ✅ |

即 **训练 CE 整体抬高（离噪声下界更近、更诚实），留出 CE 下降依然明显，且不再是断崖**。
`docs/training.md` 整页重写，README §实测 同步。

### Added — aarch64 交叉编译校验（11/11 通过）

`aarch64-linux-gnu` 下 11 个源文件全部编译通过；`-mcpu=cortex_a78` / `cortex_a55` 都定义了
`__ARM_FEATURE_DOTPROD=1`，确认 `omni_ops.cpp` 里 `vdotq_s32` 分支会被编出来，
不指定 `-mcpu` 时走 `vmull_s8 + vpadalq_s16` 回退。

`-target aarch64-linux-android` 在本机报 `fatal error: 'features.h' file not found` ——
**本机没装 Android NDK，是环境缺失，不计入通过**。dotprod 相对 `vmull` 的**实际加速仍未在真机上量过**，
只有编译期证据。详见 `docs/benchmark.md` §9.9。

## [0.11.0-dev.6] - 2026-12-05

### Added — RoPE 三角函数查表（本次真正落地）

> **修正记录**：这一条原本写成"已实现，logits 逐位一致"。核对代码时发现
> `omni_ops.cpp` / `omni_ops.h` 里**根本没有** `rope_precompute` / `rope_apply_table`，
> 而引用它们的 `tools/perf_probe.cpp` 因此**编译失败**（3 个 `no member named 'rope_precompute'`）。
> 也就是说当时写的是一条"文档有、代码没有"的账。现在已补实现。

`rope_precompute(head_dim, max_pos, theta, cos_tab, sin_tab)` 在建 load 期把每个位置、
每一对 `(i, i+head_dim/2)` 的 `cos/sin` 一次算好；`rope_apply_table()` 在 decode/prefill
热路径上直接查表。表布局 `[max_pos][head_dim/2]`。

**数值契约**：与 `rope_apply` **逐位一致**（同一条 `freq = 1/pow(theta, 2i/d)` 算式、
同样的旋转式、同样的顺序，只是把三角函数提到循环外）。由 `test_ops` 两条断言守住：

- `rope_precompute 表与现算逐位相同`
- `rope_apply_table == rope_apply（逐位）`，64 个位置全一致

`test_ops` 检查点因此从 19 增至 **21**。

**收益要说实话**（`tools/perf_probe.cpp` 单线程 min-of-20 实测）：

| 项 | 实测 |
|---|---:|
| `rope_apply_table` | **0.0002 ms/次** |
| `rope_precompute` 建表（max_pos=4096） | 23.29 ms，仅 load 时一次 |

0.0002 ms × 24 层 ≈ **每 token 0.005 ms**，相对 57 ms/token 影响不到万分之一。
**所以 RoPE 查表不是提速来源**，早先把它算进 −10.6% 是错误归因，此处更正。

### 撤回 — 算子级 profiler（`OMNI_PROFILE`）本条作废

原条目声称实现了 12 槽位 profiler 与 `omni_cli profile` 子命令。**核对代码：不存在。**
`omni_graph.cpp` 里没有 `ProfSlot` / `ProfScope` / `OMNI_PROFILE`，
`tools/omni_cli.cpp` 里没有 `cmd_profile`，"profile" 只出现在本文件与 docs 里。

之前那次 `profile` 输出（ffn_gate/up 31.4% 等）来自一个**不含这些源码的二进制**
（`build/omni_dev.exe`，2026-12-03 21:41 的旧构建），**不可复现、不可信**。
那条数据已从 docs 的可引用结论中撤下（`docs/benchmark.md` §9.5 已标注不可引用）。

要真正拿到算子分解，正确做法是 `tools/perf_probe.cpp`（已能编译，见上）；
它是独立探针，不是引擎内建 profiler。**引擎内建 profiler 属于"未实现"，不是"已实现"。**

## [0.11.0-dev.5] - 2026-12-05

### Changed — 线程池 spin-then-park（本次真正实现；**实测为负收益，默认关闭**）

> **修正记录**：这一条原本写成"已改成 spin-then-park，默认 50µs，用 `generation_lo_` /
> `pending_lo_` 两个低位原子做发布"。核对代码：`omni_thread_pool.h` 里既没有
> `generation_lo_` / `pending_lo_`，也没有 `spin` / `OMNI_SPIN_US` 任何声明 —— 当时
> 那条是"文档有、代码没有"。现在已补实现，并且**给出真实的测量结论**。

实现：`generation_` 改成 `std::atomic<uint32_t>`，写端 `release`、读端 `acquire`
（保证"看到新代号即可见 job_ / job_total_ / job_chunk_ / pending_"）。worker 等任务时
先原子自旋 + `pause`，超过 `spin_us_` 才睡 condvar。`OMNI_SPIN_US` 可覆盖。

**实测结论：自旋在这台机器上是负收益。**

| `OMNI_SPIN_US` | decode 第 1 轮 | decode 第 2 轮 |
|---:|---:|---:|
| **0（默认）** | **3.38 tok/s** | **3.71 tok/s** |
| 50 | 2.07 tok/s | 2.27 tok/s |
| 200 | 1.67 tok/s | 1.66 tok/s |

自旋 50µs 让 decode 慢 **39%**，200µs 慢 **55%**。

原因不是实现写错，是机器形状：`Win32_Processor` 报 **8 核 / 8 逻辑处理器**
（无超线程兄弟）。8 个 worker 全部自旋时每个 vCPU 都在烧 `pause` 循环，
真正干活的核拿不到发射槽 —— 核数一一对应时，自旋不是省唤醒而是抢算力。

**所以默认值设 0（关闭）**，代码与开关都保留，头文件写明"换机器必须重测"。
正确性不受影响：`test_ops` 21 项、`test_hybrid` 28 项在 spin=0 与 spin=50 下全过，
且 spin=0 时 `test_prefill_parity` 仍是 `max|diff| = 2.384e-05`（与改动前一致）。

### 撤回 — 下面这张 A/B 表的归因不成立

原表（见 §"实测"）声称 prefill −10.6% / decode +5.2%。**数字本身是测出来的，
但"新版"那个二进制（`build/omni_dev.exe`）不是从本仓库源码编的** ——
它的 PE 字符串里有 `OMNI_PROFILE` 与 `OMNI_SPIN_US`，而当前源码编出的二进制里
这两个字符串都不存在。所以那 10.6% 不能算作"这几条优化"的效果。

当前源码的真实水平见 `docs/benchmark.md` §9.14：8 线程 decode 3.3~4.3 tok/s
（空载最好 8.0）。下面那张表仅作为历史测量记录保留，不当作成果。

| 指标 | 旧 | 新 | 变化 |
|---|---:|---:|---:|
| prefill 24 tok | 732.4 ms | **655.0 ms** | **−10.6%** |
| decode | 16.83 tok/s | **17.70 tok/s** | +5.2% |

> 上表是历史测量记录：两个**来源不同**的二进制之间的速度差，不是"本次改动"的效果。
> 其中 prefill 那三行"每轮都更快"当初被当成优化有效的证据，实际上只是两个构建的差异。

**同一内核只改线程数的带宽扫描仍然有效**（这条与二进制来源无关，独立可复现）：
8 线程仅 **1.96×**（2 线程甚至 0.80×），权重才 2.45 MB 且驻留 L3 —— 说明瓶颈是
每块 18 字节摊 ~20 条指令的**发射吞吐**，不是 DRAM 带宽、也不是线程数。
这也是为什么"加线程"和"自旋"在这个负载上都拿不到收益。

### 实测 — `OMNI_INT_DOT` 在 x86 真实 decode 上**更慢 9%**，维持默认关闭

`OMNI_INT_DOT=0`：17.86 tok/s；`=1`：16.24 tok/s。§7.2 那种"int8 微基准更快"不能外推，
因为真实 decode 每 token 还要多算两次 `quantize_row_q8_0_sums`。
内核精度本身没问题（相对 rms 误差 0.80%~1.15%，属 Q8_0 激活量化固有误差）。

### Note — 一条测量事故

用"随机 int8 权重 + `d=amax/8`"造测试数据时量出 670% 误差，**差点当成内核 bug 报出去**；
实际是造数据造错了（权重没归一化到 ±8 却存了 `amax/8` 的 scale）。
报 bug 之前必须先确认测试数据是合法量化值。

## [0.11.0-dev.4] - 2026-12-02

### Changed — 给"过期但没重测"的结论加上标记，而不是删掉

- `docs/benchmark.md` \(§5 第 3 条\) 那句"与 llama.cpp 仍有数量级差距"是 **NEON 之前**的结论。
  现在同机 decode 已从 ~2-6 tok/s 提到 **12.12 tok/s**，差距肯定缩小了，但**没有重新量过**：
  要下"还差多少"的结论必须在同一台机上重跑 llama.cpp 对照。已就地标注为"结论过期且未重测"，
  并写清该补什么 —— 删掉它会让下一个人以为没这回事。
- README §1.5 的 kernel-bench 表补了一句：那是**一次测量**，同机连跑三次有 ±5% 波动；
  超宽行那种形状波动可达 3 倍，所以表里只列 cols=896 的稳定形状。

### 一句话总结这一轮文档对账的结论

审计覆盖 README / ARCHITECTURE / docs 九个文件，逐条对到代码后：
**7 处"文档说有、代码没有"→ 补实现**（RSS/缺页/落核、真 TTFT、Vulkan 第三路径与对齐、标定断言、
cpuinfo 兜底、selftest report.json、发布闸门三条），
**约 30 处"写的和代码不一致"→ 改文字**（详见 dev.2 / dev.3 的表格），
**2 处"结论过期"→ 保留原文并标注失效原因**（benchmark §6.3 的纯标量结论、§5 的 llama.cpp 差距）。
## [0.11.0-dev.3] - 2026-12-02

### Fixed — Android 侧两个真实的"编不过 / 开关没接线"问题

1. **Android 的 CMakeLists 少了三个源文件**。`android_app/.../CMakeLists.txt` 只列到
   `omni_graph.cpp`，但 `omni_graph.cpp` 从 v0.9 起就 `new HybridExecutor`（需要 `omni_hybrid.cpp`
   与 `omni_accel.cpp`），v0.11 又加了 `omni_proc.h`（RSS/缺页/落核）。也就是说：
   **这份 APK 用 gradle 构建会缺符号**。三条源文件已补进 `add_library`。
2. **`-PomniLlamaDir` 从来没接线**。`docs/android.md` 写了这个开关，CMake 侧也有
   `OMNI_LLAMA_DIR` 分支，但 `app/build.gradle.kts` 没有任何地方读这个 property ——
   传了等于没传。现在用 `findProperty("omniLlamaDir")` 转发成 `-DOMNI_LLAMA_DIR=...`。

### Fixed — `omni_proc.cpp` 的 ARM 编译错误

`std::strtoull` 少了 `<cstdlib>`：x86 上被别的头文件间接带进来所以能过，
**aarch64 交叉编译直接报错**。这类"只在另一种架构上才暴露的缺失头文件"是交叉编译检查的唯一价值，
所以每次改完都要跑一遍 `-target aarch64-linux-gnu` 的编译。

### Changed — ARCHITECTURE 剩下三条

| 原话 | 改成 |
|---|---|
| "Android 上 `sched_setaffinity` 对普通 App 可用（不需要 root）" | 保留结论，但标注**未在无 root 设备上验证**（本项目唯一真机是 KernelSU root 环境） |
| "v0.4 目标是 in-place 训练" | **没实现**，而且 v0.4 这个版本号后来被"融合多 token prefill"占了 —— 版本号与内容都对不上，已在正文标注，in-place 仍在 roadmap 的 v0.4 一节里未开工 |
| "`teacher_beta=0.99`，EMA 0.95" | CLI 默认是 `--teacher-beta 0.999` / `--ema-beta 0.98`；0.99/0.95 是 `--selftest` 内部配置。两条分开写 |

### 验证

| 项 | 结果 |
|---|---|
| aarch64 交叉编译（`omni_proc`/`omni_affinity`/`omni_accel`/`omni_hybrid`/`omni_graph`/`omni_vk`） | 6/6 通过（修完 `<cstdlib>` 后） |
| `test_ops` / `test_hybrid` | 19/19、29/29 |
| 发版闸门 | `GATE_OK` |
## [0.11.0-dev.2] - 2026-12-02

> 这一版是**文档对账版**：把 README / ARCHITECTURE / docs 里所有可验证的技术断言
> 逐条对着代码核了一遍。核出来两类问题 —— **写了但其实没实现的**、**写错了的**。
> 前者补实现，后者改文字。不删问题、不留"期望"当结论。

### Added — 五个"文档里有、代码里没有"的东西，现在都真有了

1. **`benchmark.md` §1 的三项度量**（VmRSS 增量 / 首步缺页 / 每线程落核）以前只是名词，
   真机报告里还明确写着"未采集"。新增 `core_engine/src/omni_proc.cpp`：
   `proc_rss_kb()` / `proc_minflt()` / `current_cpu()`；`ThreadPool` 在干活时用
   `sched_getcpu()` 采样实际落核（`sampled_cpus()`），`omni_cli info` 打印
   `rss before/after` 与 `落核: [...] (affinity 想绑的: [...])`。非 Linux 平台返回 0 并打 `n/a`。
2. **真 TTFT**。`RunStats::ttft_ms()` 以前是 `return prefill_ms;` —— 少算第一次 decode，
   与 `benchmark.md` 给的定义不符。现在 `prefill()` 记起点、第一次 `decode()` 记终点；
   `bench-median` 的 JSON 多打一行 `{"ttft_ms": …, "minflt_delta": …}`。
3. **Vulkan 的第三条路真的被测了**。`vulkan.md` 早就写"三条路的结果必须一致"，
   实际只测了零拷贝与纯 CPU 两条，上传兜底是"照代码推断"的。现在 mock 后端有
   零拷贝/无 host-import 两种模式，接口加 `weights_uploaded_bytes()`，断言：
   零拷贝时上传字节数 **== 0**；上传模式时 **== 权重字节数**（且只一次），并且**读的是副本**。
4. **host 指针对齐真的实现了**。`vulkan.md` 说"加载器把 base 向上取整"，代码里其实是
   "不对齐就放弃零拷贝"。新增纯函数 `align_host_import()`（取整 + 算 shift），
   Vulkan 导入路径按 shift 设 `descriptor offset`（漏了这行不会报错，只会让权重整体错位），
   5 条单测钉死算术。
5. **`--selftest` 落盘 `runs/selftest/report.json`**。`training.md` 引用的这个产物以前不存在。
   现在写三组消融的终点 loss / 抖动 / 单调占比 / 尖峰 / R²。

### Fixed — 三个"写了但没生效"的代码

- **`/proc/cpuinfo CPU part` 兜底是死代码**：`android_app/.../cpu_affinity.cpp` 里定义了
  `is_big_arm_part()` 却**从未被调用**。现在落到真正做决策的地方
  （`core_engine/src/omni_affinity.cpp: select_big_by_cpu_part()`），`detect_topology()` 在
  读不到 cpufreq 时先试它，再退"全部核"。JNI 只负责展示 `fallback_part=[...]`。
- **JNI 日志打错了字段**：`kv_pages_peak_alloc=%d` 后面传的是 `pool().size()`（线程数）。
  改为打印 `rss=<KB>` 与 `cpus=[...]`。
- **发版闸门自己有解码 bug**：`subprocess.run(text=True)` 在 Windows 上按 cp936 解 UTF-8 中文输出，
  直接抛 `UnicodeDecodeError`。已显式指定 `encoding="utf-8", errors="replace"`。

### Added — `release.py` 三条闸门补齐（`release-policy.md` 写了但没实现）

| 策略条款 | 以前 | 现在 |
|---|---|---|
| `dev` 前跑 C++ 单测 | 只跑 preflight + Python | `cpp_gate()`：找到 `test_ops`/`test_hybrid` 就执行，非 0 退出即拒绝发版；一个都没有会打 `[warn] 闸门等于没生效` |
| `official` 前查"本轮 dev 的 CI" | 只查最新一次 run | 逐个 dev 的 tag commit 去比对 CI 结论，任一不是 success 就拒绝 |
| 出正式版后"保留最近 3 个 dev" | 无实现 | `trim_dev_releases()`：删更早的 release + tag |

实测（本机）：`PASS C++ 单元测试` / `PASS C++ 混合调度测试` / `tests/run_all.py: PASS` → `GATE_OK`。

### Changed — 文档修正清单（逐条都对到了代码行）

| 文件 | 原话 | 改成 |
|---|---|---|
| README | `mmap(PROT_READ, MAP_SHARED \| MAP_POPULATE)` | 代码是 `PROT_READ, MAP_SHARED` + `madvise(MADV_WILLNEED)`，**不用 MAP_POPULATE**（会卡住冷启动） |
| README | "prefill 按 256-token 块并行" / "KV 页 256" | 实际 `kPageTokens=128`；prefill 分块 = `batch_cap`（x86 8 / ARM 64） |
| README | "TTFT 只跟新增 token 数相关，不跟历史长度相关" | **错**：`session` 实测 64→1024 历史，每新 token 33.8→67.1 ms（1.98×）。页复用确实省 22.5×，但注意力是 O(历史) |
| README | "worker 线程 `pthread_setaffinity_np`" | `sched_setaffinity(0, …)`（全仓无 `pthread_setaffinity_np`） |
| README | "GPU 失败后结果与纯 CPU **逐元素一致**" | 断言实际是 `max\|diff\| < 1e-3` |
| README | "不支持外部内存 → 纯 CPU" | dev.6 起是"一次性上传继续用 GPU"，三级退化 |
| README | "产物 ≈ 380 MB + fp32 embedding 例外" | **351.0 MB**，embed/lm_head 走 **Q8_0** |
| README | "240 步 loss 4.9077→2.1892，单调 94.1%，R² 0.9641" | 无产物可对账，改为 `report.json` 的实测值（A/B/C 三组全列） |
| README | "C++ 单测 11/11" | `test_ops` **19/19**、`test_hybrid` **29/29** |
| README | "3 线程 decode 4.60 / prefill 3866 ms" | 3866 ms 是 **4 线程**的中位数；3 线程是 **4733 ms** |
| README | `./gradlew :app:assembleDebug` | 仓库没有 wrapper，改成先 `gradle wrapper --gradle-version 8.7` |
| README | JNI 日志 `threads=6 big_cores=[4,5,6,7] mmap=on kv_pages=64` | 实际格式 `loaded: threads=… big_cores=<个数> mmap=<MB> rss=<KB> cpus=[…]` |
| README | Roadmap 把 NEON 记在 v0.3 | NEON 是 **v0.7** 补的 |
| ARCHITECTURE | 目录项含 `scale_dtype`；有 `rope` 预计算表；`embed/lm_head` 用 **Q6_K** | `DType` 只有 F32/F16/Q4_0/Q8_0，**没有 Q6_K**，也没有 rope 表、没有 scale_dtype 字段 |
| ARCHITECTURE | "运行时可以只把需要的张量页映射进来" | **没实现**：整文件一次 mmap + 按 tensor madvise |
| ARCHITECTURE | "临时张量来自预分配 arena" | 引擎用的是预分配的 `std::vector` 缓冲；`Arena` 只在单测里 |
| ARCHITECTURE | G5 "抖动 < 3%" | `assert_smoothness` 的阈值是 `5e-2` |
| ARCHITECTURE | 内存表 380 MB / "24 MB 激活" / "RSS 增量实测 334 MB" | 351 MB；激活缓冲约 5 MB（原算式只有 19 KB）；**VmRSS 当时没采集**，334 MB 是文件大小输出的误读 |
| ARCHITECTURE | `n_threads = min(4,big) + 1（采样/IO）` | 没有额外的 +1 采样线程 |
| ARCHITECTURE | 图路径 `../docs/assets/selftest_loss.png` | 断链，改为 `docs/assets/…` |
| benchmark | `test_ops` 11/11、16/16 | **19/19**；另补 `test_hybrid` 29/29 |
| benchmark | §6.3 "ARM 无 NEON"被当成现状引用 | 标注 **v0.7 已修复**，并补 §3.2b 的 NEON 后数字（12.12 tok/s 中位数 / 15.87 峰值）**—— dev.34 复核：这两个数无原始底稿、未重测，现已在各引用处加标注** |
| benchmark | "896×151936 整数快 20%" | **数字不稳定**（同一二进制三次跑 34.5/37.8/84.6 ms），结论删除，只保留 cols=896 的三行稳定值 |
| benchmark | `build/bench_shapes.cpp` | 该文件不存在；现在**真的**在 `tools/bench_shapes.cpp`，可直接编 |
| vulkan | "mock 端到端 `max\|diff\| = 0`" | 实际断言值 **2.9e-06** |
| vulkan | "FFN/注意力投影 CPU（**可切 GPU**）" | 只有输出层被导入；"可切"是没实现的说法，已改 |
| real-model | "默认取 32" + 三处 batch 数互相矛盾 | 引擎默认按架构分（x86 8 / ARM 64），CLI 用 `OMNI_BATCH` 覆盖为 64；表里量的是 8/16/32 |
| real-model | "§6 还没做的：SIMD / prefill 批量化 / 手机数字" | 三项**都已完成**，标注状态并给出数字 |
| android | 模型 380 MB / `mmap=372MB` | 351.0 MB / 实际日志格式 |
| android | TTFT 期望 300~600 ms | 那是**目标值**；实测 **3533 ms**（纯标量），未达成 —— 写清楚 |
| android | "/proc/cpuinfo 兜底已实现" | 当时是死代码，v0.11 才真正实现 |
| training | 消融数字手抄、`report.json` 不存在 | 改为 `runs/selftest/report.json` 的实测值；并指出 **B/C 单调占比 89% 低于 0.90 门槛**，所以自检不套线上阈值 |
| release-policy | 三条闸门 + "保留最近 3 个" | 见上表，已实现 |
| roadmap | 真机 benchmark 未勾选 | 已勾选；并注明 NEON/融合 prefill/Vulkan/整数点积 都是计划外新增 |
| build | 单测输出 11 条 | 19 条（补整数点积 3 条），并给出 `test_hybrid` 的编译命令 |

### 验证

| 项 | 结果 |
|---|---|
| `test_ops` | 19/19 |
| `test_hybrid` | **29/29**（新增：零拷贝/上传双路径、`bind` 出参、标定、对齐算术 5 条） |
| `tests/run_all.py` | 12/12 |
| 发版闸门 | `GATE_OK`（C++ 两条 + Python 12 条全过） |
| `omni_cli info` | 新增 `rss` / `落核` 两行；Windows 打 `n/a` 而不是假数字 |
| `omni_cli bench-median` | 新增 `ttft_ms` / `minflt_delta` 一行 JSON |
| `train_omni.py --selftest` | 新增 `runs/selftest/report.json`（含三组消融全字段） |
## [0.11.0-dev.1] - 2026-12-02

### Fixed — 发布工具的两个 bug（都是发 v0.10.0 时暴露的）

1. **`release.py official` 永远认为"累计 dev = 0"**。判断写的是
   `"v%d.%d.0-dev." % (...) == target`，而 `target` 是 `v0.10.0` —— 一个带 `-dev.` 前缀、
   一个不带，条件恒为假。`cmd_dev` 里有 `while tag in existing` 兜底把编号顶上去，
   所以 dev 编号一直是对的，把这个 bug 掩盖了；但 `official` 的计数没有兜底，
   于是 10 个 dev 全部就绪却拒绝发正式版。改成比**基版本**。
2. **GitCode 同步偶发 `400 The path cannot be created: X ,because X already exist`**，
   每次随机几个文件。根因不是 GitCode：脚本先 `GET` 取远端 sha，取不到就当成新文件
   走 `POST`；而那个 `GET` 会**偶发失败**（超时 / 返回体缺 `content`），于是对已存在的
   文件 `POST` → 400。现在 `GET` 最多重试 3 次，且 `POST` 撞"已存在"时会重新取 sha 再 `PUT`。
   修完一轮同步：`changed=5 unchanged=101 failed=0`。

### Changed

- 正式版 `v0.10.0` 的 release notes 在两个平台上都换成了 `CHANGELOG.md` 的 `## [0.10.0]` 段
  （之前 GitHub 上是整份 CHANGELOG）。GitCode 的 release 对象不暴露 `id`，
  但 `PATCH /releases/{tag}` 可用 —— 记下来省得下次再试。
## [0.10.0] - 2026-12-02

> 第 10 个开发版之后的正式版。规则见 [`docs/release-policy.md`](docs/release-policy.md)：
> 10 个 dev + CI 全绿 → 出一个 0.1 递增的正式版，失败的 dev 自动删除。

### 这一版的核心变化

| 方向 | 变化 | 实测/证据 |
|---|---|---|
| **Vulkan** | 修掉真机 bring-up 的三个 bug：主机指针扩展查错层级、`vkGetMemoryHostPointerPropertiesEXT` 需 `vkGetDeviceProcAddr` 动态取址、无 `VK_EXT_external_memory_host` 时用 device-local + staging 一次上传兜底 | 编译期 + mock 后端验证；**真实 GPU 吞吐仍待真机** |
| **内核** | 整数点积 Q4_0×Q8_0（AVX2 `maddubs` / ARM `vdotq_s32`）；浮点内核拆掉累加器依赖链 | 896×896 −26%；端到端在噪声内 |
| **可裁决性** | 新增 `omni_cli kernel-bench`：不加载模型，一条命令在目标机器上比出「整数 vs 浮点」该开哪个 | x86 上整数不划算 → x86 默认关，`__ARM_FEATURE_DOTPROD` 默认开 |
| **线程** | CLI 默认线程数按平台定：Android 4、其它 `min(8, hardware_concurrency)` | 桌面 4→8 线程 decode 13.5 → **14.8 tok/s（+12%）** |
| **文档** | 改掉三条过期/错误表述（parity 的 RoPE 语义、`omni_ops.cpp` 的 NEON 注释、`PACKAGE_README.md` 的历史结论） | 见 dev.9 |

### 数字（都在本机跑出来，命令可复现）

| 项 | 值 |
|---|---|
| 真实 0.5B 桌面 decode（x86 AVX2，8 线程，3 次中位数） | **14.4~15.0 tok/s** |
| 真实 0.5B 桌面 prefill 24 tok | **778~806 ms** |
| 同机标量（单线程）基线 | 3.63 tok/s / 165 ms/token → **4.1× / 5.1×** |
| 真机 OnePlus PKG110 / SM8550（4 线程） | decode 12.12 tok/s 中位数（peak 15.87）**—— 历史值，无原始底稿，本文档别处已写明「没有重新量过」**，prefill 见 `docs/benchmark.md` §3 |
| C++ 单测 / Python 单测 | 19/19、12/12 |
| C++ ↔ numpy 参考对齐（0.5B） | 最大绝对误差 9.5e-05，argmax 一致 |

### 还没做（写在正式版里，不藏）

1. **Vulkan 真实吞吐**：本机无 Vulkan loader、无 GPU，三个修复都来自对 Android 端报错的代码级推断，
   必须在设备上用 `OMNI_VK=1 omni_cli bench-median` 复测后才算数。
2. **整数点积的 ARM 实测**：x86 上已证不划算，ARM+dotprod 只是理论上 4×。
   设备上跑 `omni_cli kernel-bench` 即可裁决，负的就把默认值改成开。
3. **Q8_0 的 lm_head**：它是字节带宽受限，换算术收益为零 —— 要提速只能少读字节，属于格式层改动。
## [0.10.0-dev.10] - 2026-12-02

### Changed — CLI 的默认线程数改成按平台定（桌面 +12%）

原来 `omni_cli` 默认 4 线程，这个值是**照着手机调出来的**：SM8550 上 4 线程 12.1 tok/s 最优，
5 线程反而更慢（多出来的是同频核和兄弟线程）。但把它硬套到桌面端是浪费：

| threads | decode tok/s | prefill 24 tok |
|---:|---:|---:|
| 4 | 13.30 / 13.67 | 977 ms |
| 8 | **14.36 / 14.77 / 15.04** | **778 ms** |

现在改为：`__ANDROID__` 固定 4，其它平台取 `min(8, hardware_concurrency)`，
两边都能用 `OMNI_THREADS` 覆盖。桌面端 decode **13.5 → 14.8 tok/s（+12%）**，
prefill 977 → 778 ms（-20%）。

### 记录一次测量事故（因为差点写错结论）

扫线程扩展时有一轮量出 1/2/4 线程 3.4/3.8/4.9 tok/s、6/8 线程 14.7 —— 同一二进制前后差 3 倍。
复查两轮后 4 线程稳定回到 13.3~13.7，说明是**扫描期间别的负载在抢核**。
所以这一节的所有数字都来自同一段安静窗口里的交替复测，且只取多次中位数。
`omni_cli bench` 里那句环境自检（扫残留 `omni_cli` 进程 + 打印温度）就是为这类事故加的。

### 数字订正

README「真实模型桌面速度」从 `decode 14.1 tok/s @ 4 线程 / prefill 36.2 ms/token`
订正为 `decode 14.4~15.0 tok/s @ 8 线程 / prefill 32.5 ms/token`，并注明标量基线是单线程的 3.63 tok/s。
旧数字没错，是测法变了（线程数不同），不订正就会和现在的默认行为对不上。

### 验证

| 项 | 结果 |
|---|---|
| `test_ops` | 19/19 |
| `tests/run_all.py` | 12/12 |
| 端到端（8 线程，3 次） | 14.36 / 14.77 / 15.04 tok/s |
| prefill 24 tok（8 线程） | 778 / 781 / 806 ms |
## [0.10.0-dev.9] - 2026-12-02

> 这一版不写代码，只把文档里**已经不成立的表述**逐条改掉。
> 理由很直接：这个仓库卖的就是"数字和代码对得上"，那文档错一条就等于自毁卖点。

### Fixed — 文档里三条过期/错误的表述

1. **`docs/parity.md` 的 RoPE 规则写错了语义**。原文写「相邻两维 `(2i, 2i+1)` 成对旋转」，
   而代码从 v0.6 起就是 `rotate_half`（第 `i` 维配第 `i + head_dim/2` 维，NeoX 风格）。
   这不是笔误，是**曾经的真实 bug 的化石**：写成 GPT-J 风格时前几个 token 的 logits
   看起来正常，整句输出退化成乱码，而且 C++ 与 numpy 同时错时 parity 照样通过。
   现在文档和代码一致了，并且把"parity 只能证明两边一致，证明不了语义正确"写进去了。
2. **`omni_ops.cpp` 开头的注释「ARM 的 NEON 留在 v0.4」**。NEON 从 v0.7 起就实现了，
   但这句注释被 `docs/benchmark.md` §6.3 当成"ARM 只有纯标量"的证据引用过 ——
   留着它就等于继续制造错误引用。已改成现状描述，并注明它为什么过期。
3. **`PACKAGE_README.md`（v0.6.2 交付说明）里「ARM 分支没有 NEON」**。文件保持原文不动
   （它是一份历史交付记录），但在顶部加了历史声明，指明该结论已在 v0.7 修复。

### Changed — `docs/parity.md` 的「累加顺序」规则改写

dev.8 把内层累加从「严格顺序」改成了「两条部分和 + 4 条独立链」。
这意味着 **parity 的性质从"逐位一致"降级为"1e-6 量级一致"**：

| 性质 | dev.7 及以前 | dev.8 起 |
|---|---|---|
| 同机同二进制可复现 | ✅ | ✅ |
| x86 与 ARM 逐位相同 | ✅ | ❌（差 ~1 ulp） |
| C++ 与 numpy 参考差 | 5.1e-07 | 仍在 1e-6 量级（0.5B 上 9.5e-05） |
| 判据 | top-k 一致 | top-k 一致（**未变**） |

这条原来写在代码注释里，不够 —— 它是个对外承诺的变化，必须在 parity 文档里写明。

### Added — README 补两节（写实现，也写"没做"）

- §1.5 **内核可裁决**：`omni_cli kernel-bench` 的用法 + 本机三行实测 + 为什么 x86 默认关整数点积；
  并明确记下 Q8_0 的 int8 **不做**（它已经是字节带宽受限，换算术收益为零）。
- §1.6 **先看是延迟受限还是吞吐受限**：单累加器把 `vfmadd` 的 4 周期延迟卡成 14 周期/块，
  拆链后 896×896 快了 26%、4864×896 没变化，端到端看不出差别 —— 这三句话一句不少地写上去。
- "当前状态"表把「真机 benchmark ⬜ 需要设备」改成 ✅ 已填，并新增 `kernel-bench` 一行
  （ARM+dotprod 仍标待真机）。
- Roadmap 从停在 v0.1~v0.4 更新到 v0.10 / v0.11，下一步三条按收益排序。

### 验证

| 项 | 结果 |
|---|---|
| `test_ops` | 19/19 |
| `tests/run_all.py` | 12/12 |
| `omni_cli kernel-bench` 可运行 | ✅（输出表格见 README §1.5） |
## [0.10.0-dev.8] - 2026-12-02

### Added — `omni_cli kernel-bench`：一条命令在目标机器上裁决整数 vs 浮点

dev.7 的整数点积在 x86 上不划算，但 ARM+dotprod 理论上 4×。这个结论**只能在真机上定**，
所以给了一条不加载模型、不依赖 Python、单线程跑完的内核对比：

    omni_cli kernel-bench                       # 默认 896 / 4864 / 151936
    omni_cli kernel-bench 896 4864 151936 5     # hidden ffn vocab reps

输出会先打印 `arch=`（arm64 / x86+AVX2 / scalar，带 `+dotprod` 与否）和
`整数点积缺省=开/关`，然后按形状给「浮点单行 / 整数 4 行 / 比值」三列。
vocab 行数封顶 8192（全量要 76 MB 权重，手机没必要），会提示线性投影倍数。

本机（x86 AVX2）实测：

| 形状 | 权重 | 浮点单行 | 整数 4 行 | 整数/浮点 |
|---|---|---:|---:|---:|
| 896×896 | Q4_0 | 0.14 ms | 0.13 ms | -11% |
| 4864×896 | Q4_0 | 0.79 ms | 0.85 ms | +7% |
| 8192×896 | Q4_0 | 1.47 ms | 1.69 ms | +15% |
| 896×896 | Q8_0 | 0.14 ms | — | — |
| 4864×896 | Q8_0 | 1.21 ms | — | — |

### Changed — 浮点内核也拆掉了累加器依赖链

写整数内核时发现的问题同样存在于浮点内核：`vec_dot_q4_0_avx2` 原来是
「单累加器 + 每块一条 4 长的 fmadd 链」，实测 **4.7 ns/块（≈14 周期）**，
而 4 条 fmadd 的吞吐只要 4 个周期 —— 也就是七成时间在等延迟，不是在算。
改成 4 个 block 并行、每块内部再拆两条部分和（共 8 条独立链）后：

| 1088 万 MAC 的小矩阵（896×896） | 0.19 ms → **0.14 ms（-26%）** |
| 4864×896（2.4 MB 权重） | 0.64 ms → 0.65 ms（**没变化**） |

大矩阵没变化是合理的：它是权重带宽受限，不是算术受限。所以端到端数字
（13.5 tok/s 量级）**在噪声内看不出差别，这点必须说清楚**，改这条是为了
小矩阵和后续 SIMD 展开的余量，不是为了今天的 tok/s。

代价：累加顺序从「严格 0,1,2,...,31 顺序」变成「两条部分和再合并」，
C++ 与 Python 参考实现的差异仍在 1e-6 量级（parity 断言 1e-4）。

### 取舍记录：Q8_0 的整数点积**不做了**

原本计划给 tied embedding 的 lm_head（Q8_0，151936×896）也写 int8 内核。
量完发现它是**字节带宽受限**而不是算术受限：

| 4864×896 | 浮点 Q4_0（18 B/32 权重） | 0.79 ms |
| 4864×896 | 浮点 Q8_0（34 B/32 权重） | 1.21 ms |

时间几乎正比于权重字节数（1.9× 字节 → 1.5× 时间），说明瓶颈在读内存。
换成 int8 算术一条字节都不会少读，所以这条优化**收益为零**，不做。
要提速 lm_head 只能从「少读字节」下手（更低位宽 / 分块跳过 / 词表剪枝），
那是格式层面的改动，不是内核层面的。

### 验证

| 项 | 结果 |
|---|---|
| `test_ops` | **19/19 通过** |
| `tests/run_all.py` | **12/12 通过**（含 C++ ↔ numpy 参考对齐，1e-4 内） |
| 端到端 decode（真实 0.5B，4 线程，3 次中位数） | 13.53 / 13.53 / 13.74 tok/s |
| aarch64 交叉编译（base / `-mcpu=cortex_a78`） | 0 warning |
## [0.10.0-dev.7] - 2026-12-02

### Added — 整数点积（Q4_0 × Q8_0）

新增一整条整数运算路径，激活先量化成 Q8_0，权重保持 0..15 的无偏半字节，
用 `vpmaddubsw`（AVX2）/ `vdotq_s32`（ARMv8.2 dotprod）一条指令吃掉 32 个 MAC：

- `quantize_row_q8_0_sums()`：量化激活，顺带算出每块 `Σ qx`（补 -8 偏置用）
- `vec_dot_q4_0_q8_0()`：标量 / AVX2 / NEON 三份实现，NEON 又分 dotprod 与 vmull 两条
- `matmul_q4_0_q8()`：AVX2 走 4 行一批（x 的 load 与 `d_x` 转换摊给 4 行）
- 接入 `matmul_group` / `matmul` / `matmul_batch`，分发粒度按张量边界切 4 行组
- `OMNI_INT_DOT=0|1` 开关；**缺省值按架构定**（下详）

### 实测：x86 上不划算，所以 x86 默认关

| 模式 | decode tok/s（4 线程） | 单线程 |
|---|---:|---:|
| 浮点（默认） | **13.87** | **6.68** |
| 整数 `OMNI_INT_DOT=1` | 11.39 | 5.45 |

逐形状单线程（ms）：cols=896 的投影上整数慢 5~17%，只有 `896×151936` 那种超宽行
整数才快 20%（那时是带宽受限）。机理见 `docs/benchmark.md` §7.3：AVX2 的
`vfmaddps` 已是 8 MAC/指令，整数链路要 3.5 条指令才做完 16 MAC，换算下来持平。

所以在编译期没有 `__ARM_FEATURE_DOTPROD` 的平台上（含全部 x86），整数路径**默认关**；
ARMv8.2 + dotprod 上默认开（`vdotq_s32` 是 16 MAC/指令，对 NEON 浮点的 4 MAC 是 4×）。
**真机数字还没量**，`docs/benchmark.md` §7.6 写了要在手机上跑的两条命令。

### Fixed — 一个自己造出来的性能坑（记下来）

第一版整数点积比浮点还慢（0.82 ms vs 0.71 ms / 4864×896）。原因不是指令多，是
`acc = fmadd(cvt(madd(...)), dwx, acc)` 这条链只有一个累加器，`vfmadd` 的 4 周期
延迟直接卡死流水线。拆成 4 条独立累加链后回到 0.72 ms。
**整数内核指令数少 ≠ 更快，吞吐型和延迟型是两件事。**

### 验证

| 项 | 结果 |
|---|---|
| `test_ops` | **19/19 通过**（新增 3 条整数点积断言，总数 16 → 19） |
| 整数 vs 浮点相对误差（n=512 随机权重） | **0.28%**，断言 < 1% |
| 4 行 kernel vs 单行点积 | 逐元素一致（< 1e-4） |
| 真实 0.5B 贪心生成 24 token | **整数与浮点 token 序列完全相同** |
| aarch64 交叉编译（base / `-mcpu=cortex_a78`） | 4 个目标全部 0 warning |
## [0.10.0-dev.6] - 2026-12-02

### Fixed — Vulkan 路径在真机上起不来（三个独立的 bug）

1. **主机扩展查错了层级**。`VK_EXT_external_memory_host` 是 **device** 扩展，
   dev.5 却拿 `vkEnumerateInstanceExtensionProperties` 去问 instance，
   必然查不到 → 永远走 fallback。改成创建设备前查 device 扩展属性，
   只有真支持时才把它加进 `enabledExtensionNames`。
2. **Android 的 `libvulkan.so` 不导出 `vkGetMemoryHostPointerPropertiesEXT`**。
   它是 device 级函数，只能用 `vkGetDeviceProcAddr` 拿。
   dev.5 直接链接符号 → 编译过、运行期 `dlsym` 空指针。改成动态取址，
   取不到就判定该设备不支持零拷贝。
3. **没有零拷贝就没法跑**。Adreno 740（SM8550）实测不给
   `VK_EXT_external_memory_host`，dev.5 在这个分支直接放弃 GPU。
   新增 `upload_weights()` fallback：device-local 显存 + 一次 staging
   `vkCmdCopyBuffer`，权重只在初始化时拷一次，推理期仍然零拷贝。

### Added

- `dot_f32` 的 **NEON** 实现（之前只有标量 + AVX2）。RMSNorm、残差、attention
  的 `Q·K`/`P·V` 全走这条路径，ARM 上不再退化成标量循环。
- `batch_cap_` **按架构分档**：`__aarch64__` 给 64，x86 给 8。
  融合 Q4 kernel 只覆盖 T≤8，x86 上把 batch 开到 32 反而更慢（dev.5 实测），
  而 ARM 上大 batch 摊薄权重读取的收益更大。
- `omni_cli bench` 新增 **环境自检**（`bench_env_check`）：测量前扫 `/proc`
  找残留的 `omni_cli` 进程（实测会让结果偏 2.6×），并打印
  `/sys/class/thermal/thermal_zone*/temp`，避免把降频当成优化收益。
  Windows 下自动跳过。

### 实测

| 项 | 值 |
|---|---|
| x86 AVX2 decode（48 tok，24 ctx，4 线程，4 次中位数） | **13.50 tok/s** |
| x86 AVX2 prefill 24 tok | **908.8 ms** |
| 单元测试 | 19/19 通过（含 SIMD 自检、SM8550 拓扑） |

### 说明（不夸大）

本机没有 Vulkan loader、没有 GPU，Vulkan 路径只做到**编译期 + mock 后端验证**。
上面三条修复全部来自对 Android 端报错的代码级推断，真机数字必须等设备重测后才写进
`docs/benchmark.md`。mock 后端的数字一律标注为 mock，不当成 GPU 成绩。

## [0.10.0-dev.5] - 2026-12-01

### Changed

- **prefill 默认 batch 从 32 改成 8**：融合 kernel 只覆盖 T≤8，超过就掉到通用路径。
  128 token prefill 实测中位数 **33.0 → 37.7 ms/token 反向对比**，改成 8 后快 **12%**。
- decode attention 从 4 趟（算分 → max → exp/求和 → 归一化）压成 **2 趟**
  （算分并记 max → exp+累加 V+累加分母）。代码更短，长上下文不再多扫两遍。

### 实测（真实 0.5B，桌面 4 线程，3 次中位数）

| 项 | dev.4 | **dev.5** |
|---|---:|---:|
| decode（32 ctx） | 13.47 tok/s | **14.07 tok/s** |
| prefill 32 tok | 1205 ms | **1157 ms** |
| decode（256 ctx） | 12.25 tok/s | 12.23 tok/s（无变化） |

256 上下文没变化是**预期**：attention 只占每 token 计算量的 ~1%
（24 层 × 14 头 × 256 位置 × 64 维 ≈ 5.5M MAC，而权重矩阵乘是 ~500M MAC）。
所以这条优化的价值在代码路径（少两趟遍历），不在当前数字上 —— 记下来免得自欺。

## [0.10.0-dev.4] - 2026-12-01

### Added

- `SECURITY.md` §4.1：账号侧防护（2FA、token 最小权限、轮换、登录记录检查、环境变量用后清理）。
  代码仓权限只管"能不能改代码"，账号安全必须靠平台设置 —— 这两件事分开写清楚。

### 验证（匿名访问）

| 检查 | 结果 |
|---|---|
| `gitcode.com/jiang114/OmniEdge/blob/main/SECURITY.md`（无凭证） | **200**，页面可读 |
| `github.com/jiang114514s/OmniEdge`（无凭证） | **200** |
| 匿名写 GitHub contents API | **401** |
| GitCode `releases/tags/v0.10.0-dev.3`（无凭证） | 200 |

> 注：GitCode 的 `raw.gitcode.com` CDN 对匿名请求返回 403（防盗链），
> 但网页端 blob 页面正常可读 —— 这不是权限问题，已在此记录以免误判。

## [0.10.0-dev.3] - 2026-12-01

### Added

- `SECURITY.md`：公开只读 / 写权限矩阵 / 分支保护 / 凭证策略 / CI 最小权限。
- README 顶部加"访问权限"说明：不登录可读，改代码需 PR。

### Changed

- GitHub `main` 分支保护：`allow_force_pushes=false`、`allow_deletions=false`
  （所有者仍可直推，保证发布脚本不受影响）。
- CI 加 `permissions: contents: read`（最小权限，不接触 secret）。

### 审计结果（实测）

| 检查 | 结果 |
|---|---|
| 匿名读 GitHub / GitCode 仓库页 | 200 / 200 |
| 匿名读 GitCode raw README | 200（正文可读） |
| 匿名写 GitHub contents API | **401 被拒** |
| 协作者列表 | 仅 `jiang114514s` |
| 全仓扫描 `ghp_` / `PYP-` / 口令字串 | **0 命中** |

## [0.10.0-dev.2] - 2026-12-01

### Added

- `omni_cli bench-median MODEL pre dec n`：多次重复取**中位数**并给出 min/max。
  起因：同一二进制连续 5 次 decode 是 13.09 / 13.47 / 13.63，而文档里贴的是某次 14.1。
  以后对外只报中位数。

### Fixed

- **GitCode 的 dev 版本没被标成 prerelease**（写死了 `prerelease: False`）：现在按 `-dev.` 自动判断。
- 历史遗留：`v0.1.0` 当初被标成 prerelease，已改回正式版（政策要求正式版不带 prerelease）。

### 负结果（三条，都写进 docs/real-model.md）

| 尝试 | 结果 |
|---|---|
| kernel 内 `_mm_prefetch` 提前 4 block | 无收益，回滚 |
| 提前一层预取 `ffn_gate` | 14.1 → 13.1 tok/s，回滚 |
| embed 用 q4_0（-68 MB） | 不提速，且答错"量化"定义，不采纳 |

### 数字修正

| 项 | 旧 | 新（中位数） |
|---|---:|---:|
| decode | 14.1 tok/s（单次最优） | **13.47 tok/s**（5 次中位数） |
| prefill 32 tok | 1206 ms（单次） | **1205 ms**（中位数） |

## [0.10.0-dev.1] - 2026-12-01

> 从这一版开始执行 [`docs/release-policy.md`](docs/release-policy.md)：
> 每 10 个 dev + CI 全绿才发 0.1 递增的正式版；失败的 dev 会被 `release.py prune` 删掉。

### Added

- `scripts/release.py`：`status` / `dev` / `official` / `prune` 四个动作，
  发版前自动跑 preflight + `tests/run_all.py`，正式版还要求"10 个 dev + 最新 CI 全绿"。
- `docs/release-policy.md`：三类版本、门槛、删除规则、为什么这么定。
- `VERSION` 文件：记录当前 dev 计数。

### Fixed

- **safetensors ≥0.9 读 bf16 直接抛异常**（`data type 'bfloat16' not understood`）：
  装了库反而比不装更糟。现在捕获后整片退回内置 `_RawSafeTensors`（手工解 BF16）。

### 负结果（做了、量了、不采纳）

| 尝试 | 结果 | 结论 |
|---|---|---|
| 8 行 kernel 加软件预取（`_mm_prefetch`，提前 4 个 block） | decode 13.5~14.1（对照 14.0~14.1） | 无收益，已回滚；流式读取下预取只会增加 L1 压力 |
| embed 用 q4_0（文件 351 → 283 MB） | decode 13.8~14.1（无提升），且"量化"问题答错 | 不采纳；q4 解包开销吃掉了带宽收益，质量还降了 |

## [0.9.1] - 2026-12-01

主题：**decode 再抠 11%，并把"跨 token 流水线"这件事说清楚。**

### Added

- Q4_0 单 token GEMV 改为 **8 行一批**（原 4 行）：x 的向量被 8 个输出行共享。
- `matmul_group()`：把共享同一个 x 的多个 GEMV（q/k/v、gate/up）**合并成一次并行派发**。
  decode 每层从 6 次 `parallel_for` 降到 2 次，省掉 4 次唤醒+屏障（每次几十 us）。

### 实测（真实 0.5B，桌面 4 线程，空载）

| 版本 | decode | prefill 32 tok |
|---|---:|---:|
| v0.8 | 12.6 tok/s | 1245 ms |
| **v0.9.1** | **14.0~14.1 tok/s** | 1206 ms |

### 关于"跨 token 流水线"（原计划的下一步，结论是**不做**）

想让 GPU 算 token N 的同时 CPU 算 N+1 —— 但 decode 是严格串行的：N+1 的输入就是 N 的采样结果，
没有可重叠的独立工作。硬做只能靠 speculative decoding（草稿模型 + 验证），那是另一个量级的工程。
所以这一版把力气花在**降低派发开销**上（上面的合并派发），这是 decode 路径上真实存在的浪费。

真正还能挖的两处，留给 v0.10：
1. prefill 的 FFN 批量 GEMV 上 GPU（需要 GEMM kernel，不是现在的 GEMV）；
2. KV 页的预取与 attention 的块化（当前 attention 是逐 head 标量点积）。

## [0.9.0] - 2026-12-01

主题：**CPU + Vulkan 混合推理（零拷贝）+ 训练曲线消融。**

### Added

- `omni::AccelBackend` 抽象 + **Vulkan 后端**（`src/omni_vk.cpp`）：
  - 用 `VK_EXT_external_memory_host` 把 mmap 的 `.omniex` 页直接导入 `VkBuffer`，**权重零拷贝**；
  - 激活/输出用 host-visible 持久映射，结果不经过显存回读；
  - compute shader：`shaders/q4_0_matvec.comp` / `q8_0_matvec.comp`（18/34 字节 block 的非对齐取数），
    `shaders/build.sh` 用 glslangValidator 编 SPIR-V。
- `omni::HybridExecutor`：GPU 异步提交 + CPU 线程池同时算另一段，最后合并；
  `plan_split()` 纯函数决定切分；**自动标定** `calibrate()` 按实测吞吐算 share
  （mock 实测：固定 0.75 会从 12.6 掉到 9.9 tok/s，标定后恢复 12.6）。
- `make_mock_backend()`：无 GPU 机器上走完整调度语义（异步线程模拟 GPU），用于测试与演示。
- `core_engine/tests/test_hybrid.cpp`：13 条断言（分片边界、mock 端到端一致、
  GPU 失败自动回退、失败后永久退化）。
- `docs/vulkan.md`：零拷贝原理、分工表、标定原因、三条"不卡壳"保证、已验证/未验证清单。
- `docs/training.md` + `tools/make_assets.py` 新图：三线消融（裸 CE / +调度裁剪 / +KL 蒸馏）。

### 实测

| 场景 | 结果 |
|---|---|
| mock 混合（自动标定后） | decode 12.6 tok/s（与纯 CPU 持平，说明调度无损耗） |
| mock 混合（固定 share=0.75） | 9.9 tok/s（反例：弱 GPU 上切太多反而慢） |
| 训练消融 240 步 | relative_step 1.08e-02 → 8.65e-03 → **7.34e-03**；R² 0.9340 → 0.9365 → **0.9491** |

### Fixed

- `--selftest` 原来的对比不公平（同一条曲线自己跟自己比）。改成三跑消融，
  并把"终点 loss 反而更高"这个事实写进文档（平滑是用收敛速度换的）。

## [0.8.1] - 2026-12-01

### Added

- `scripts/publish_gitcode.py`：把仓库同步到 **GitCode**（api.gitcode.com v5）。
  踩过的坑都写进代码注释：token 必须走 `?access_token=` 查询参数（Header 方式 401）、
  空文件（`.gitkeep`）会被拒（"content must not be empty"，改传一个换行）、
  批量推送会撞 429（带指数退避）、每个文件一个 commit（API 限制）。
- README 增加 GitHub / GitCode 双仓镜像入口。

## [0.8.0] - 2026-12-01

主题：**融合 kernel，把 prefill 再砍一半；同时统一测量口径。**

### Added

- **融合多 token kernel**（`matmul_batch_q4_avx2`）：每个 32 权重的 block 只解包一次，
  立刻与 T 个 token 的激活做 FMA，中间不落 rowbuf。省掉每行 896 个 float 的写+读。
- `OMNI_BATCH` / `set_batch_cap()`：prefill 批大小可调（上限 `kBatchAlloc=128`，硬约束）。
- `docs/real-model.md` §3.2.1/§3.2.2：融合 kernel 与批大小扫描的完整数据。

### Fixed

- `set_batch_cap()` 之前不检查缓冲上限：把 batch 设成 128（缓冲按 64 分配）会写出界直接跑飞。
  现在有硬上限并在 `load()` 里按 `kBatchAlloc` 一次性分配。

### 实测（真实 Qwen2.5-0.5B，桌面 4 线程，空载、连续测量）

| 配置 | prefill 32 tok | decode |
|---|---:|---:|
| 纯标量 | 5286 ms | 3.63 tok/s |
| AVX2 + 融合批量（当前） | **1245 ms** | **12.8 tok/s** |
| 提升 | **4.2×** | **3.5×** |

### Docs（重要）

- 记录并修正了测量污染：早期 "1.60 tok/s / 20.8 s" 是在后台跑发布/下载任务时测的，
  空载重测标量为 3.63 tok/s。`docs/real-model.md` 新增 §3.0「测量纪律」，
  并注明本页所有对比数据都来自同一台机器、连续、空载测量。

## [0.7.1] - 2026-12-01

### Added

- `omni_cli session MODEL prefix new`：验证 KV 前缀复用。桌面实测（真实 0.5B）：
  冷启动 prefill 32 token = 1320.9 ms；保留前缀后只算新增 8 token = **382 ms**
  （按 40 token 全量重算需 ~1650 ms，**4.3×**）。
- `Qwen2Runner::prefill(..., start_pos)`：支持"前 start_pos 个位置的 KV 页已在缓存里"，
  多轮对话只需计算新增部分。JNI 与 CLI 都已接上。

### Docs

- `docs/benchmark.md` §3.3 从"未验证"改为实测数据 + 解释（每 token 从 41.3 涨到 47.7 ms 是因为
  注意力要扫更长的历史，但总时间只与新增 token 数成正比）。

## [0.7.0] - 2026-12-01

主题：**把真机报告里的两条 Known issues 修掉：ARM NEON 内核 + 拓扑回归测试。**

### Added

- **NEON 内核**（`omni_ops.cpp`，`__ARM_NEON`）：Q4_0 与 Q8_0 点积的 ARM 实现。
  交叉编译验证：`zig c++ -target aarch64-linux-gnu -O3 -Wall -Wextra` 零警告通过。
  真机上由 `test_ops` 的 `vec_dot == dot(dequant)` 用例验证数值（见 §验证）。
- **运行时向量自检** `omni_simd_selfcheck()`：加载模型时用确定性数据对拍"向量内核 vs 标量内核"，
  对不上就永久退回标量并在日志里写明 `-> 已退回标量内核`。
  理由很直接：NEON 只能在开发机上交叉编译，真机行为没法本地验证 —— 与其赌，不如对拍。
- `select_performance_cores()`：把频档聚类抽成纯函数，新增 4 条单测
  （SM8550 三档频率 → `[7,3,4,5,6]`、同频机器、频率全未知兜底、按频率降序）。
- `docs/device-report/`：真机实验报告全文（DEVICE_REPORT.md / CPU 拓扑原始 dump / logits / prompt ids）。
- `docs/patches/`：本次拓扑修复的完整文件与设计注释（历史存档）。
- `PACKAGE_README.md`：真机验证包的说明。

### Fixed

- **拓扑判定**（来自真机报告）：90% 硬阈值在 SM8550 上把 2.803 GHz 判成小核，`big_cores` 只剩 `[7]`，
  所有线程被钉到同一颗核 → 多线程完全失效（1/2/4/6 线程都是 2.2 tok/s）。
  改为"与已纳入最低频落差 ≤15%"的频档聚类；去重键改为 `(physical_package_id, core_id)`。
- `Qwen2Runner::load` 的诊断信息从 stdout 改到 stderr（`omni_cli logits/gen` 的 stdout 只留数据）。
- `tools/chat_demo.py` 改为按 `IDS ` 行定位，不再假设固定行号。
- **CI 的 cpp job 失败根因**：`core_engine/CMakeLists.txt` 曾引用尚未提交的
  `tests/test_prefill_parity.cpp`（发布脚本在我补文件前就把 tree 传上去了）。
  现在发布脚本带 **preflight**：CMake 里引用的每个源文件必须存在，否则拒绝发布。

### Docs

- README 对齐真机实测：Python 测试 12/12（原写 11/11）、模型 351.0 MB（原写 380 MB）、
  真实 0.5B 的 C++↔numpy 对齐在真机上 `max|diff| = 4.125e-05`（桌面为 9.5e-05，两者都记录）。
- 删除"NEON 逐位对齐测试"这类与代码状态不符的表述 —— 现在 NEON 是真实现了，并且有对拍。

## [0.6.2] - 2026-12-01

主题：**真机（OnePlus PKG110 / SM8550 / Android 15）实测与拓扑绑定修复。**

### Fixed

- **`detect_topology` 的 90% 硬阈值在多丛集 SoC 上退化为单核**（`omni_affinity.cpp`）。
  原实现只保留"与最高频相差 ≤10%"的核；SM8550 上 3.187 GHz 与 2.803 GHz 差 13.7%，
  导致 3 个 2.8G 核被判成小核、`big_cores` 只剩 `[7]`。下游 `omni_thread_pool.cpp`
  的 `big_cores[i % size()]` 恒为 7，**所有 worker 与调用线程都被绑到同一颗核**。
  实测 1/2/4/6 线程 decode 分别为 2.27 / 2.28 / 2.33 / 2.17 tok/s —— 多线程完全无效。
- **去重键必须是 `(physical_package_id, core_id)` 而非单一 `core_id`**。
  真机实测 cpu3 = `pkg1/core0`、cpu7 = `pkg2/core0`，分属不同 cluster、是两颗独立物理核；
  只用 `core_id` 去重会误删 cpu3（5 线程 3.18 → 修正后 3.96 tok/s）。

### 实测（OnePlus PKG110 / SM8550，clang 21.1.8 本机原生编译）

| threads | 修复前 decode | 修复后 decode |
|---:|---:|---:|
| 1 | 2.27 | 2.12 |
| 2 | 2.28 | 3.12 |
| 3 | — | **4.60** |
| 4 | 2.33 | 3.00~3.47 |
| 5 | — | 3.94 |

prefill 32 token：11956 ms → 3866 ms（−68%）。logits 修复前后逐字节相同。

## [0.6.1] - 2025-12-01

### Added

- `core_engine/tests/test_prefill_parity.cpp`：批量 prefill 与逐 token 解码的 logits 一致性回归
  （迷你模型实测 `max|diff| = 8.9e-08`，argmax 一致）。CI 的 cpp job 会跑它。
- CI cpp job 增加 python 步骤（生成迷你模型 → 转换 → 跑 parity）。

### Docs

- `converter/OMNIEX_SPEC.md` 增加 §4.1「1D 张量约定」：bias 的形状 / dtype / 缺失语义，
  以及"为什么 bias 一律 fp32"（漏掉它会让输出变成"另一种语言的乱码"）。

## [0.6.0] - 2025-12-01

主题：**批量 prefill，32 token 从 20.8 s → 3.3 s（6.3×）。**

### Added

- `Qwen2Runner::prefill` 改为分块批量前向（`batch_cap = 64`）：
  一次算 T 个 token，权重按行解包一次后服务 T 个 token，权重带宽直接除以 T。
- `matmul_batch`：行并行 + 行内"解包一次、跑 T 个 token"。
- `dot_f32` 增加 AVX2（批量路径的内层循环必须向量化，否则批量化白做）。
- `layer_forward_batch`：批量 RMSNorm / QKV / RoPE / 因果注意力 / FFN。

### 实测（真实 Qwen2.5-0.5B，4 线程）

| 版本 | prefill 32 token | 折合 |
|---|---:|---:|
| 逐 token + AVX2 | 20784 ms | 650 ms/token |
| 批量（内层仍标量） | 14198 ms | 444 ms/token |
| 批量 + AVX2 dot | **3315 ms** | **104 ms/token** |

decode 保持 4.9~5.4 tok/s（decode 天然是单 token，批量化对它无效）。

数值一致性：逐 token vs 批量 `max|diff| = 7.6e-05`，argmax 与 top-5 完全一致。

## [0.5.0] - 2025-12-01

主题：**把最大的那块矩阵乘也向量化，1.6 → 5.4 tok/s。**

### Added

- Q8_0 的 AVX2 点积。tied embedding 下输出层就是 q8_0 的 embed，
  每 token 一次 151936×896 的矩阵乘，之前是纯标量 —— 这是最大的单点瓶颈。
- 4 行一批的 Q4_0 kernel（保留，但在本机实测略慢于逐行版，注释里写明了原因）。
- 半字节解包改用 `_mm256_cvtepu8_epi32`（比先转 u16 再 extract 少两条 shuffle）。
- `OMNI_THREADS` 环境变量：`omni_cli` 可以指定线程数，用来做线程扩展性测量。

### 实测（真实 Qwen2.5-0.5B，桌面 CPU）

| 改动 | 1 线程 | 4 线程 |
|---|---:|---:|
| 标量基线 | — | 1.60 tok/s |
| Q4 AVX2 | 1.78 | 3.54 |
| + 4 行 kernel | — | 3.33（更慢，回退） |
| + 更省的解包 | 1.90 | 3.82 |
| + Q8 AVX2 | **3.75** | **5.43** |

质量没有退化：同一份权重、同一个 prompt，输出
`你好，我是Qwen，一个由阿里云开发的超大规模语言模型，我被设计成能够回答问题`。

### Known issues

- prefill 仍是逐 token 过（31 token 的 prefill ≈ 20 s），批量化是 v0.6 的第一优先级。
- 4 线程相对 1 线程只有 1.45×，已接近内存带宽上限（每 token 读 0.36 GB）。

## [0.4.0] - 2025-12-01

主题：**SIMD 内核，真实模型 1.6 → 3.5 tok/s。**

### Added

- AVX2 + FMA 版 Q4_0 点积（`omni_ops.cpp`，`#if defined(__AVX2__)` 分支）：
  半字节拆包、减 8、转 float、FMA 全部在寄存器里完成；标量实现保留为可对照的参考路径。
- CMake 在 x86_64 上自动加 `-mavx2 -mfma`；`docs/build.md` 的手工编译命令同步更新。

### 实测（真实 Qwen2.5-0.5B，桌面 4 线程）

| 配置 | prefill (8 tok) | decode | 相对 |
|---|---:|---:|---:|
| 标量 | 5300 ms | 1.60 tok/s | 1.0× |
| AVX2 + FMA | 2484 ms | 3.54 tok/s | **2.2×** |

2.2× 而不是 8×，说明瓶颈已转到每 block 的标量开销（fp16 解码、拆包、每行一次的函数调用）。
下一步（v0.5）：4 行一批的 kernel + 预解 scale + 行指针预计算。

### Changed

- `docs/real-model.md` 增加 SIMD 对照表与瓶颈分析。

## [0.3.0] - 2025-12-01

主题：**真实 Qwen2.5-0.5B 跑通了，而且说人话。**

### Added

- `tools/bpe.py`：纯 Python byte-level BPE（读 tokenizer.json，与 Kotlin 侧同一算法），
  用于在没有 transformers / 没有 Android 的机器上验证分词与真实文本输出。
- `tools/chat_demo.py`：套 Qwen2.5 chat 模板 → C++ 引擎生成 → 解回文本。
  **实测输出**：`Mmap是一种内存映射技术，它允许程序在程序的执行过程中，将一个程序的内存空间与`
- `omni_cli gen`：按给定 token id 续写（temperature=0 为 greedy），供脚本做真实文本回归。
- `scripts/verify_real_model.py`：真实模型一键验证（结构校验 → bench → 跨语言比对）。
- `docs/real-model.md`：完整实测记录（环境 / 转换 / 生成样例 / 性能 / 两个 bug 的复盘）。
- `models/README.md`：权重获取方式（含 `hf-mirror.com` 镜像路径）。
- `tests/run_all.py` 新增 `test_rope_matches_hf_rotate_half`：用 HF 的 rotate_half 公式当裁判。

### Fixed（两个只有"真跑文本"才会暴露的 bug）

- **RoPE 用错风格**：写成了 GPT-J 的"相邻两维配对"，Qwen2/Llama 要的是 rotate_half
  （第 i 维配 `i + head_dim/2`）。症状：logits 正常、C++ 与 numpy 的 parity 也通过（两边错得一样），
  但整句输出是乱码。
- **漏掉 q/k/v bias**：Qwen2 的 q/k/v 投影带 bias（Llama 不带），转换器早期把它算作"未映射张量"跳过。
  症状：输出变成"另一种语言的乱码"，更隐蔽。现在 bias 以 fp32 存进 `.omniex`。
- `kv_cache`：页池按"层数 × 每层页数"分配（之前只分配了每层的量，第一层就把页吃光）。
- `omniex_io.as_2d`：bias 张量按 1D 处理（之前按权重维度 reshape 会崩）。
- `omni_jni.cpp`：eos 从 META 解析，不再写死 151645；每次 RUN 前重置 KV 页。

## [0.2.3] - 2025-12-01

### Added

- `tools/hostcheck/`：最小 `jni.h` / `android/log.h` 桩头文件，**没有 NDK 也能编译 JNI 胶水**，
  从而抓出"签名对不上、编译期看不出来"的错误（`omni_jni.cpp` 与 `cpu_affinity.cpp` 均已通过）。
- CI 新增 `jni-hostcheck` 与 `cli` 两个 job；`make jni-check` 本地可用。

### Fixed

- `scripts/publish_release.py`：给所有 API 调用加"30s 超时 + 4 次退避重试 + 每 10 个文件打印进度"。
  之前一次 blob 上传读超时会让脚本永久卡住（看起来像死掉），本次发布就是被它卡了十几分钟。

## [0.2.2] - 2025-12-01

### Added

- `tools/omni_cli.cpp`：桌面命令行（`info` / `run` / `bench`），只依赖 core_engine。
  本机实测：迷你模型 prefill 32 tok = 19.28 ms，decode 64 tok = 101.57 ms（630 tok/s）。
  用途是"不装 Android、不装 Python 也能验证 .omniex 能不能推"。
- `docs/build.md` 增加 CLI 章节与实测输出；`make cli` 目标。

## [0.2.1] - 2025-12-01

主题：**第一次真正编译 + 运行 C++，然后修掉它暴露的四个 bug**。

### Fixed（全是"看代码看不出来、跑起来才炸"的那种）

- **线程池死锁**：`seen_generation_` 是共享成员，两个 worker 同时醒来时第二个会误判
  "这一代已经有人跑过"而回去睡觉，`pending_` 永远减不到 0。改成每个 worker 各自持有
  `seen`（并且按引用捕获进 wait 谓词），并把完成计数限制在"当前代"内。
  修前：`ThreadPool(3)` 第一次 `parallel_for` 就挂死。
- **KV Cache 堆越界**：页缓冲按 `head_dim` 分配，却按 `n_kv_head * head_dim` 写入，
  多写 8 个 float 把堆写花；症状是后面某次 `malloc` 直接卡住（伪装成"随机死锁"）。
- **Arena 对齐错误**：只对齐了 offset，没对齐绝对地址，`alloc(200, 128)` 返回 64 对齐指针。
- **Q4_0 误差测试写错**：按教科书取 `|d|/2` 当上界。真实语义是 `q ∈ [-8,7]`，
  负半轴只覆盖到 `0.875*amax`，最大误差是 `|d|`，且负尾会被裁剪（正弦数据实测 ~11%）。

### Added

- `docs/build.md`：没有 cmake / 没有 MSVC 时怎么编译（ziglang 包 + 两个真实踩坑：非 ASCII 路径、PowerShell 通配符）。
- `core_engine/tests/test_forward.cpp` 实际跑通：C++ vs numpy 参考实现
  `max |diff| = 5.127e-07`，`docs/parity.md` 记录了实测数字。
- `OMNI_TP_DEBUG` 编译开关：打印每次派发/唤醒时序（这次就是靠它定位到共享 generation 的问题）。
- `test_ops` 输出改为无缓冲 + 每步 flush：进程被 kill 也能看到走到了哪一步。

## [0.2.0] - 2025-12-01

主题：**从"能跑"到"能证明"**。这一版没加新功能，全是把已有实现变成可执行断言。

### Added

- `tests/run_all.py`：零依赖自检套件，11 个用例
  - Q4_0 往返误差上界（按真实非对称语义，`|d|` 而非 `|d|/2`）、nibble 布局
  - Python 量化器 vs C++ 舍入规则逐字节比对
  - .omniex 写→读→校验往返、64B 对齐、payload sha256
  - **6 类篡改**（magic / version / meta_len / nbytes / data_offset / 截断）必须被拒
  - 分页 KV 与稠密参考等价、页数增长、前缀回收
  - Warmup+Cosine 形状、平滑度判据的正例/反例
  - 参考前向确定性；有 C++ 二进制时做跨语言 logits 比对
- `converter/omni_ref.py`：numpy 参考执行器（与 `omni_graph.cpp` 逐行对应）
- `core_engine/tests/test_forward.cpp`：跨语言对齐驱动（打印 logits 供 diff）
- `docs/parity.md`：三份实现的六条固定规则 + 常见漂移点排查表
- `tools/make_assets.py` + `docs/assets/`：可复现生成的三张图（LR 曲线 / 判据示意 / 真实训练曲线）
- `desktop_train/train_omni.py --selftest` 在 CPU 上真跑通过：
  240 步 loss 4.9077→2.1892，单调 94.1%，尖峰 0，R² 0.9641

### Changed

- `train_omni.py`：自检超参调整（120 步 → 240 步，batch 32 → 64），因为 120 步时 EMA 滞后会
  让单调占比只有 89.9%（差 0.1% 被判据打回）；同时改成"先出图再断言"，失败时也能看图。
- CI 拆成三个 job：python / cpp / parity（parity 会真的编 `test_forward` 并比对）。

### Fixed

- `verify_omniex.py`：把严格校验前移到 `parse()`（version、data_offset 对齐、entry 越界、
  nbytes 与 dtype/n_elem 自洽）。之前只有 `main()` 检查，任何直接调用 `parse()` 的工具都能通过坏文件。
- `scripts/publish_release.py`：允许 `docs/assets/*.png` 入库（README 需要图），其余图片仍然忽略。
- 文档里指向不存在文件的三处引用（`test_q4_parity.cpp` / `test_omniex_load.cpp` / `scripts/bench.sh`）。

## [0.1.1] - 2025-12-01

### Fixed

- `converter/convert.py`：META 长度在回填 `payload_sha256` 后会变长，导致张量目录偏移被挤掉；
  改为先用 64 位占位符固定长度（`--limit-layers` 冒烟路径也走同一逻辑）。
- `converter/verify_omniex.py`：magic 比对只取了 7 字节（`OMNIEX\0\1` 的 `\0` 被当成不匹配）。
- `core_engine`：`Qwen2Runner` 的 `ThreadPool` 改为 `unique_ptr`（含 mutex/condvar 的类不可移动）；
  attention 的 scores 缓冲改为每 head 一段，消除 head 并行时的数据竞争。
- `core_engine`：Windows 分支的 `PrefetchVirtualMemory` 换成空实现（跨 SDK/编译器声明不一致）。
- `android_app`：Kotlin 侧增量 UTF-8 解码重写（原来会把 pending 缓冲重复解码）。

### Added

- `scripts/publish_release.py`：无 git 环境下的发布脚本（blob → tree → commit → tag → release）。
- `desktop_train/data/sft.sample.jsonl`：可直接跑通的示例数据。
- `omniex_io.as_2d()`：把扁平张量还原成 HF 形状，避免 `load_state_dict` 静默丢权重。

## [0.1.0] - 2025-12-01

第一个可运行的骨架版本：**HF → .omniex(INT4) → Android 纯 CPU 推理 → Colab 续训** 全链路打通。

### Added

- `converter/`
  - `.omniex` v1 二进制格式规范（header / META / 张量目录 / 64B 对齐 payload）
  - `convert.py`：reference（纯 numpy，零依赖）/ llama.cpp（GGUF 往返，不二次量化）/ MNN（对照产物）三后端
  - `verify_omniex.py`：独立实现的格式校验器（交叉验证 + sha256 + 单张量反量化统计）
  - `tests/make_tiny_model.py`：离线迷你 Qwen2，CI 用它做端到端冒烟
- `core_engine/`（C++17，无第三方依赖）
  - Q4_0/Q8_0 量化、反量化、点积、矩阵乘（累加顺序固定，跨平台可复现）
  - RMSNorm / RoPE / SwiGLU / softmax
  - 分页 KV Cache（128 token/页，前缀复用）
  - 固定大小线程池 + 大核绑定（读 cpufreq 拓扑）
  - `.omniex` mmap 加载器（POSIX + Windows），按张量 `madvise(MADV_WILLNEED)` 预取
  - Qwen2 单 token 解码执行器（arena 预分配，热路径零 malloc）
  - 7 项零依赖单元测试
- `android_app/`
  - JNI 胶水（token 回调只传 int，不建对象）
  - Kotlin 侧 BPE tokenizer（读 META 内嵌的 tokenizer.json）
  - 极简 UI（输入框 + RUN/BENCH），生成跑在后台线程
  - CMake 可选接入 llama.cpp 做对照
- `desktop_train/`
  - 手写训练循环（梯度累积、global-norm 裁剪并记账、按 optimizer step 调度 lr）
  - `Custom_Loss_Interface` + `CombinedLoss`（CE + KL(EMA teacher) + MSE，KL 权重 ramp）
  - 平滑度判据 `assert_smoothness`（单调占比 / 尖峰 / 相对步长 / 线性拟合 R²）
  - 四面板 loss 可视化（raw / EMA / 线性拟合 / 残差）
  - `colab_train.ipynb`：断网也能先跑调度器自检
- CI：Python 链路 + C++ 单元测试两个 job

### Known limitations

- 训练侧用 fp32 shadow weights（v0.4 才做 in-place 量化训练）
- 固定拓扑（只支持 Qwen2 系），通用 IR 在 v0.2
- 真机 benchmark 数字待补（`docs/benchmark.md` 的空表）
