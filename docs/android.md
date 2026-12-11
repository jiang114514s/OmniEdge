# Android：手机上直接转模型并跑起来

> 这一页的目标只有一个：**把 0.5B 这类手机能跑的模型放进 App，它自己转成 `.omniex`，然后就能对话。**
> 不需要电脑、不需要 Python、不需要 adb（adb 只是可选）。
>
> 页面末尾有「验证到什么程度」一节，写清了哪些是实测、哪些**没有设备所以未验证**。
> 没有实测的东西不会写成已实现。

## 0. 一句话流程

```
用户挑一个 .gguf  ──▶  内置 C++ 转换器（core_engine/src/omni_convert.cpp）
                        │
                        ├─ Q4_0 / Q8_0 / F16 / F32  → 字节原样搬运，精度零损失
                        └─ Q4_K / Q5_K / Q6_K / Q2_K / Q3_K / Q8_K / BF16 / Q4_1 / Q5_0 / Q5_1 / Q8_1
                                                   → 反量化成 f32，再用引擎自己的
                                                     quantize_row_q4_0 / q8_0 重编码
                        ▼
                    .omniex  ──▶  mmap 加载 ──▶ 对话
```

转换器是**同一份 C++ 代码**在 PC（`tools/omni_convert.cpp`）和手机（JNI）上跑，
所以"PC 上转得动、手机上转不动"这类问题不会出现。

## 1. 装 APK

```bash
adb install -r OmniEdge-debug.apk
```

或者把 APK 传到手机上点安装（需要允许"安装未知来源应用"）。

`minSdk 26`（Android 8.0），`targetSdk 34`，ABI `arm64-v8a`。
需要 32 位包时：

```bash
gradle -p android_app :app:assembleDebug -Pomni.abiFilters=arm64-v8a,armeabi-v7a
```

## 2. 放模型

三条路，任选其一：

**A. App 里直接选（最省事）**
点「① 选模型 (.gguf)」→ 系统文件选择器 → 挑一个 `.gguf`。
App 会把它复制到 `/sdcard/Android/data/com.omniedge.demo/files/models/`。
不需要任何存储权限（用的是 SAF，不是全盘读权限）。

**B. 预先推到手机上**

```bash
adb push Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
  /sdcard/Android/data/com.omniedge.demo/files/models/
```

App 启动时会发现它，直接显示"发现 GGUF，点②开始转换"。

**C. 打包进 APK（真正的"放进去就能用"）**

```powershell
# 把 GGUF 放到 assets/models/ 再构建
copy Qwen2.5-0.5B-Instruct-Q4_K_M.gguf android_app\app\src\main\assets\models\
gradle -p android_app :app:assembleDebug
```

首次启动会自动导入 → 转换 → 加载，全程不用点按钮。

> 仓库里**没有**预置模型。真实的 Qwen2.5-0.5B 权重不在这个仓库里；
> 塞一份随机初始化的假权重进去，App 确实能加载、能吐 token，但输出是乱码 ——
> 那是造假，所以不做。

## 3. 点「② 转换并加载」

界面上会实时显示 `转换中 37/219  blk.5.ffn_down.weight`，转完自动加载。
转换完的 `.omniex` 留在同目录，下次启动直接加载，不再重复转换。

**选哪些 GGUF 最省事：**

| GGUF 里的权重类型 | 转换动作 | 精度 | 建议 |
|---|---|---|---|
| `Q8_0` | 字节原样搬运 | **零损失** | 最准，体积最大 |
| `Q4_0` | 字节原样搬运 | **零损失** | 0.5B 首选 |
| `F16` | 字节原样搬运 | **零损失** | 体积约 Q8_0 的 1.9 倍 |
| `Q4_K_M` / `Q5_K_M` / `Q6_K` | 反量化→重编码 | 二次量化损失（相对 RMS ≈ 0.12，见下） | 社区最常见，能用 |
| `Q2_K` / `Q3_K` | 反量化→重编码 | 同上，且源本身就更糙 | 不推荐 |

`Q4_K_M` 那行的 0.12 是实测的：用同一份权重的 Q8_0 版当尺子，
分别量 Python 版与 C++ 版转换产物的相对 RMS 误差（`tools/audit_requant_accuracy.py`）：

```
C:\omni_build\real05_k.omniex  (Python)   平均 0.120082   中位数 0.121512   最差 0.122576
C:\omni_build\cpp05_k.omniex   (C++)      平均 0.120083   中位数 0.121512   最差 0.122577
```

两版差 1e-6，说明 C++ 移植与 Python 参考实现等价；0.12 这个量级是 Q4_0
本身的量化噪声（4 bit 每权重），不是 bug。作为对照，布局写错时这个值会到 1.0 以上。

**词表是硬要求**。`.omniex` 里必须内嵌词表（HF `tokenizer.json` 形状：
`tokenizer.json.model.vocab` / `.merges` / `added_tokens`）。GGUF 自带
`tokenizer.ggml.tokens` / `.merges` / `.token_type`，转换器会把它们改写成这个形状。
如果 GGUF 里压根没有词表 kv，App 会**静默**退化成"每字节一个 token"的占位分词器 ——
模型照样加载、照样吐 token，但内容全是乱的。所以：优先用官方发布的 GGUF；
用 `tools/make_test_gguf.py` 造的合成模型（vocab > 4096 时不写词表）只适合压测速度，
不适合看输出质量。

## 4. 构建（从零开始）

这台构建机原本什么都有没：没有 JDK、Gradle、SDK、NDK、CMake。
`C:\omni_build\android_setup.ps1` 一次性装好（纯 ASCII 脚本，避免 GBK 把中文注释解析炸）：

| 组件 | 版本 | 路径 |
|---|---|---|
| JDK | Temurin 17.0.21.1 | `C:\java\jdk17` |
| Android SDK | cmdline-tools + platform-tools + platforms;android-34 | `C:\android_sdk` |
| build-tools | 34.0.0 | `C:\android_sdk\build-tools\34.0.0` |
| NDK | 26.1.10909125 | `C:\android_sdk\ndk\26.1.10909125` |
| CMake | 3.22.1 | `C:\android_sdk\cmake\3.22.1` |
| Gradle | 8.7 | `C:\gradle\gradle-8.7` |

构建（`C:\omni_build\build_apk.ps1` 做了全部事情，含校验）：

```powershell
& C:\omni_build\build_apk.ps1 -Variant debug
```

**为什么必须在 ASCII 路径下构建**：源码树在 `D:\全新架构\OmniEdge`（中文目录）。
zig 对非 UTF-8 路径直接报 `InvalidUtf8`，NDK/CMake 对中文路径也时好时坏。
所以脚本先把源码镜像到 `C:\omni_build\OmniEdge` 再构建。
镜像用 robocopy `/MIR`，会同步删除，别在镜像里手改文件。

## 5. 校验（构建脚本每次自动跑）

`build_apk.ps1` 不只看"gradle 是否成功"（那只说明 zip 存在），还会：

1. `aapt2 dump badging` → 包名、minSdk、`native-code: 'arm64-v8a'`
2. 打开 APK 的 zip → 确认 `lib/arm64-v8a/libomni_jni.so` 与 `classes*.dex` 在
3. 把 `.so` 解出来 → `llvm-nm -D --defined-only` → **逐个核对 11 个 JNI 入口**
   是否按精确名字导出（`Java_com_omniedge_demo_OmniConvert_nativeConvert` 等）
4. `llvm-readelf -h/-d` → 确认 ELF64 / AArch64 / NEEDED 列表
5. `apksigner verify --print-certs` → 确认已签名

本次实测输出（`C:\omni_build\build_apk.log`）：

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

第 3 步为什么重要：JNI 是按**符号名**找函数的，而符号名由「包名+类名+方法名」拼出来。
R8 一改类名就变成 `UnsatisfiedLinkError`，而且只在 release 包里复现。
所以 `app/proguard-rules.pro` 把 `OmniEngine` / `OmniConvert` 及其嵌套类型全部 keep 住了。

## 6. 运行时期望（真机）

```bash
adb logcat -s Omni:V
```

加载成功后应有：

```
I/Omni: loaded: threads=4 big_cores=5 mmap=264 MB rss=345612 KB cpus=[7,4,5,6]
I/Omni: layers=24 hidden=896 heads=14/2 vocab=151936 threads=4 big_cores=4 mmap=264MB kv=2pages
```

转换时会打印：

```
I/Omni: convert /sdcard/.../model.gguf -> /sdcard/.../model.omniex : {"ok":true,"tensors":219,
        "passthrough":51,"requantized":168,"out_bytes":263900672,"elapsed_ms":...,"arch":"qwen2"}
```

字段含义：
`big_cores` = 聚类出的大核**个数**；`mmap` = 文件大小；
`rss` = 加载后进程 VmRSS（应 ≈ 文件大小，接近 2× 说明权重被 copy 了）；
`cpus` = 每个 worker 用 `sched_getcpu()` 采到的**实际**落核。

## 7. 排查表

| 现象 | 原因 | 处理 |
|---|---|---|
| 选完文件没反应 | 选中的是云盘占位文件（未下载） | 先把文件下载到本地再选 |
| `转换失败：GGUF 缺少必要的结构信息` | 不是标准 GGUF，或 arch 字段缺失 | `omni_convert.exe model.gguf --probe` 在 PC 上看一眼 |
| `转换失败：GGUF 里缺少引擎需要的张量` | 不是 Qwen2/Llama 结构（比如 MoE、或者专家层命名不同） | 换一个 dense 的 Qwen2/Llama 系模型 |
| `加载失败：缺少张量: xxx` | 转换自检漏了（正常不该出现；出现就是 bug） | 把 logcat 的 `[Omni]` 行贴出来 |
| 输出全是乱码 | META 里没有词表，退化成字节级分词器 | ①确认 GGUF 带 `tokenizer.ggml.tokens`（`omni_convert.exe x.gguf --probe` 看 `vocab=`，或转完看 META 有没有 `tokenizer.json`）；②用仓库的合成测试模型（`tools/make_test_gguf.py`，vocab>4096 时不写词表 kv）跑出来的就是这种效果——那不是模型坏了，是它本来就没有词表 |
| 一跑就闪退 | JNI 签名与 Kotlin 不一致 / release 混淆 | 先跑 `build_apk.ps1`（会核对符号），再看 `proguard-rules.pro` |
| 安装时报 `INSTALL_FAILED_NO_MATCHING_ABIS` | 手机是 32 位 | 用 `-Pomni.abiFilters=arm64-v8a,armeabi-v7a` 重编 |
| 转换很慢 | 手机 CPU 弱 + K 系列需要逐张量反量化 | 改用 `Q4_0`/`Q8_0` 的 GGUF（字节搬运，快一个数量级） |

## 8. 验证到什么程度（**必须读**）

| 项 | 状态 |
|---|---|
| APK 构建 | ✅ 实测通过（gradle 8.7 + AGP 8.5.2 + NDK 26.1） |
| APK 结构 / ABI / 签名 | ✅ 实测通过（`build_apk.ps1` 五项校验） |
| 11 个 JNI 符号导出 | ✅ 实测通过（`llvm-nm` 逐个核对） |
| C++ 转换器逻辑正确 | ✅ 实测：与 Python 参考实现精度等价（0.120082 vs 0.120083），51/219 直传张量逐字节一致 |
| C++ 转换速度 | ✅ 实测：Q4_K 251.6 MB → 7.3 s（本机 8 vCPU；Python 版同任务 21 s） |
| 转出来的 `.omniex` 能被引擎加载 | ✅ 实测（桌面 `omni_cli` 加载同一份转换产物跑通） |
| **手机上真的跑起来** | ❌ **未验证** —— 手上没有 Android 设备，也没有可用的模拟器（无 HAXM/KVM） |
| 手机上的转换耗时 / 内存峰值 | ❌ **未验证**，与 SoC、热降频、剩余内存强相关 |
| 大核绑定在真机是否落对 | ❌ **未验证**（`sched_getcpu` 采样值需要真机 logcat 回填） |

上表最后三行不是"应该没问题"，是**没有设备所以做不了**。有设备之后按第 6 节跑一遍，
把 `adb logcat -s Omni:V` 的原始输出贴进 `docs/benchmark.md` 才算数。
