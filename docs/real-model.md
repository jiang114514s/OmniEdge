# 真实模型跑通记录（Qwen2.5-0.5B-Instruct → .omniex → 桌面 CPU 生成）

> 这是本项目第一次**用真实权重**完整跑通：HuggingFace 权重 → INT4 `.omniex` → 我们自己的 C++ 引擎 → 说人话。
> 所有数字都是本机实测（Windows x64 / 4 线程 / 无 GPU / 无 Android 设备）。

## 0. 环境

| 项 | 值 |
|---|---|
| 机器 | Windows x64，4 核可用，无独显 |
| Python | 3.12.14（`safetensors` / `hf_hub` 都装不上，走的是仓库内置的零依赖读取路径） |
| C++ 编译器 | `ziglang` PyPI 包里的 zig 0.9.1（见 `docs/build.md`） |
| 权重来源 | `hf-mirror.com`（huggingface.co 直连超时） |
| 模型 | Qwen/Qwen2.5-0.5B-Instruct（988 MB safetensors） |

## 1. 转换

```bash
python converter/convert.py --model <本地目录> \
    --out models_real/qwen2.5-0.5b-int4.omniex \
    --qtype q4_0 --embed-dtype q8_0 --backend reference
```

```
[convert] 模型：hidden=896 layers=24 heads=14/2 vocab=151936 tie=True
[convert] 完成：models_real/qwen2.5-0.5b-int4.omniex  (351.0 MB, 290 张量)  总耗时 31.8s
```

| 指标 | 值 |
|---|---|
| 文件大小 | 351.0 MB |
| 张量数 | 290（24 层 × 12 + embed + output_norm） |
| 其中 embed（q8_0） | 144.6 MB（151936 × 896，与 lm_head 共享） |
| payload 占比 | 98.6%（其余是 header + META(tokenizer) + 目录） |

校验：`payload_bytes=346096128`、`[OK] 文件结构合法`、290 张量（含 24 层 × 3 个 q/k/v bias）。

## 2. 生成（真文本，不是 logits）

```bash
python tools/chat_demo.py --model .../real.omniex --tokenizer tokenizer.json \
    --prompt "用一句话解释什么是 mmap" --max-tokens 24
```

```
[1] prompt tokens: 34  [151644, 8948, 198, 2610, 525, 1207, 16948, 11]...
[2] [cli] prefill=21684.5 ms  gen=24 tok
[3] 回答:
    Mmap是一种内存映射技术，它允许程序在程序的执行过程中，将一个程序的内存空间与
```

这是 4-bit 量化 + 纯 CPU + 自研引擎的输出。语法通顺、语义正确，说明整条链路（格式、量化、
RoPE、注意力、GQA、SwiGLU、tied embedding）都对上了。

## 3. 性能（桌面 CPU 标量内核，4 线程）

`omni_cli bench real.omniex 8 8`：

```json
{"prefill_tokens": 8, "prefill_ms": 5299.76, "decode_tokens": 8, "decode_ms": 4992.94,
 "tok_per_sec": 1.60, "threads": 4}
```

换算：**≈ 640 ms/token**，即 1.6 tok/s。这个数字**很慢**，而且原因是明确的：

| 原因 | 数字 |
|---|---|
| 每 token 需要读完全部权重 | 0.36 GB（Q4 + 8-bit embed） |
| 当前算子是纯标量（无 NEON / AVX2） | 每权重 1 次解包 + 1 次 FMA |
| 输出层 lmul 占大头 | 151936 × 896 = 136M MAC/token |

所以 v0.3 的第一优先级不是"再压模型"，而是**把 Q4 点积换成 SIMD**（预期 3~5×）。
在那之前，手机端的数字会同样难看 —— 这不是格式的问题，是内核的问题。

### 3.1 AVX2 之后（v0.4）

同样的命令，编译时加 `-mavx2 -mfma`：

```json
{"prefill_tokens": 8, "prefill_ms": 2483.86, "decode_tokens": 16, "decode_ms": 4515.27,
 "tok_per_sec": 3.54, "threads": 4}
```

| 配置 | prefill (8 tok) | decode | 相对 |
|---|---:|---:|---:|
| 标量 | 5300 ms | 1.60 tok/s | 1.0× |
| AVX2 + FMA | 2484 ms | 3.54 tok/s | **2.2×** |

只有 2.2× 而不是 8×，说明瓶颈已经转移到**每 block 的标量开销**（fp16 解码、半字节拆包、
每行一次的函数调用）上。下一步优化方向明确：4 行一批的 kernel、把 `d` 提前解成 float、
避免每行重算指针。

## 4. 跨语言对齐（修完之后重测）

```
cpp n=151936 in 11.1s
max|diff| = 9.5e-05   mean = 1.7e-05
argmax cpp=16 ref=16
top5 cpp: [16, 17, 18, 576, 2585]
top5 ref: [16, 17, 18, 576, 2585]
```

（`omni_cli logits` vs `converter/omni_ref.py`，同一份 351 MB 文件，token = 1,2）

注意量级：**9.5e-05 比迷你模型上的 5e-06 大一个数量级**，原因是 24 层的注意力累加路径更长、
并且 bias 是 fp32 直接相加。两边的 top-5 token 完全一致，argmax 一致，这才是真正决定输出等价的指标。
所以 `tests/run_all.py` 的阈值设成 1e-4，并在文档里说明"看 top-k 一致性，而不是只看绝对差"。

## 5. 这一轮抓到的两个"只有真跑才暴露"的 bug

1. **RoPE 风格写错**：用的是 GPT-J 的"相邻两维配对"，而 Qwen2/Llama 要的是 rotate_half
   （第 i 维配 i+d/2）。症状：logits 看起来正常、C++ 与 numpy 的 parity 也通过（两边错得一样），
   但整句输出是乱码。→ 修完后加了 `test_rope_matches_hf_rotate_half` 用第三方公式当裁判。
2. **漏掉 q/k/v 的 bias**：Qwen2 的 q/k/v 投影带 bias（Llama 不带），转换器早期把它当"未映射张量"跳过。
   症状：模型能跑、输出是"另一种语言的乱码"，比上一个更隐蔽。→ `convert.py` 现在把 bias 映射成
   `blk.N.attn_{q,k,v}.bias`（fp32），引擎在投影后相加。

**教训**：parity 测试只能证明"两边一致"，不能证明"语义正确"。必须有一条**真文本输出**的验收线。

## 6. 还没做的

- SIMD 内核（NEON / AVX2）→ 目标 5 tok/s @ 4 线程
- prefill 批量化（现在是一个 token 一个 token 过，浪费了 32 token 的并行度）
- 手机端数字（需要真实设备，见 `docs/android.md`）
