# Changelog

格式参考 [Keep a Changelog](https://keepachangelog.com/)，版本号遵循 SemVer。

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
