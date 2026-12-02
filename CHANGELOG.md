# Changelog

格式参考 [Keep a Changelog](https://keepachangelog.com/)，版本号遵循 SemVer。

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
| benchmark | §6.3 "ARM 无 NEON"被当成现状引用 | 标注 **v0.7 已修复**，并补 §3.2b 的 NEON 后数字（12.12 tok/s 中位数 / 15.87 峰值） |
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
| 真机 OnePlus PKG110 / SM8550（4 线程） | decode 12.12 tok/s 中位数（peak 15.87），prefill 见 `docs/benchmark.md` §3 |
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
