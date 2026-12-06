# Roadmap

> **状态说明（2026-12-05 更新）**：`v0.10.0` 是当前正式版（已发）；`v0.11` 仍在 dev 阶段，
> 当前 `VERSION` 文件写的是 **`0.11.0-dev.7`**（原文档写"发到 v0.10.0 + v0.11.0-dev.1"，
> 那个 dev 序号早过期了，发版状态一律以 `VERSION` + `CHANGELOG.md` 为准）。
> 下面按版本号排的是**当初的计划**，勾选状态已按实际代码核对过一遍；
> 别忘了还有这些已完成的"计划外"工作：NEON 内核（v0.7）、融合多 token prefill（v0.3 实为 v0.8）、
> CPU+Vulkan 混合调度（v0.9）、整数点积与 `kernel-bench`（v0.10）。
> 每一项的真实状态以 `CHANGELOG.md` 为准，本文件只是路线图。

## v0.1 — 链路打通（已完成）

- [x] `.omniex` v1 格式与规范文档
- [x] HF → INT4 转换（reference 后端零依赖；llama.cpp 后端走 GGUF 往返）
- [x] core_engine：Q4_0 算子、分页 KV Cache、大核线程池、mmap 加载器、Qwen2 解码器
- [x] Android：JNI + Kotlin BPE tokenizer + 极简 UI
- [x] desktop_train：手写循环 + 自定义 Loss + 平滑度判据 + Colab notebook
- [x] 真机 benchmark 数字（OnePlus PKG110 / SM8550，见 `docs/benchmark.md` §3、§3.2b）

## v0.2 — 精度与通用性

- [ ] IR：把固定拓扑换成可序列化的 OmniGraph（支持 Llama / Qwen2 / Phi）
- [ ] per-channel scale + 混合精度层选择（attention 8-bit，FFN 4-bit）
- [ ] tokenizer 移入 core_engine（C++ 侧 BPE，减少一次 JNI 跨界）
- [ ] `verify_omniex --compare`：与 HF 原模型逐层 logits 对齐报告

## v0.3 — 长上下文

- [ ] KV 页淘汰（LRU + 注意力质量启发式）
- [ ] 滑动窗口 / StreamingLLM sink tokens
- [ ] 目标：8k 上下文常驻内存 < 120 MB

## v0.4 — 训练/推理真正同构

- [ ] in-place 训练：直接对 Q4 block 的 `d` 做可学习参数
- [ ] `.omniex.train` sidecar（优化器状态 + LoRA）
- [ ] 手机端增量合并 LoRA（不重转模型）

## 待决定

- INT4 之外的格式（Q4_K / IQ4_XS）要不要在第一版就支持？
- 是否把 core_engine 做成可被其他语言 FFI 的 C ABI 库（cgo / dart:ffi）？
