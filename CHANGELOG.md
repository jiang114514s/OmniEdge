# Changelog

格式参考 [Keep a Changelog](https://keepachangelog.com/)，版本号遵循 SemVer。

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
