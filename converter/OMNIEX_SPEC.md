# `.omniex` v1 二进制格式规范

> 状态：**稳定（v1）**。破坏性变更必须升 major，并在 [`docs/format-changelog.md`](../docs/format-changelog.md) 记录。
> 所有多字节整数为**小端**；所有偏移相对文件起点；所有 payload 张量起点 **64 字节对齐**。

## 1. 总体布局

```text
+-----------------------------+  offset 0
| HEADER          (256 B)     |
+-----------------------------+  256
| META            (meta_len)  |  UTF-8 JSON
+-----------------------------+  256 + meta_len
| TENSOR DIRECTORY (64 B * n) |
+-----------------------------+  dir_end
| PAD  -> 64 B align          |
+-----------------------------+  data_offset
| PAYLOAD                     |  每张量 64 B 对齐
+-----------------------------+  EOF
```

设计约束：

1. **运行时只需要 HEADER + DIRECTORY + PAYLOAD**。META 只在加载 tokenizer / chat template 时解析一次。
2. **每张量独立对齐**：允许 `mmap` 单个张量（`madvise` 预取指定层），也允许整块 `mmap`。
3. **不可变**：文件一旦写完不再原地修改；增量训练产物写到 sidecar（`.omniex.train`）。

## 2. HEADER（256 字节）

| 偏移 | 类型 | 字段 | 说明 |
|---:|---|---|---|
| 0 | char[8] | magic | `4F 4D 4E 49 45 58 00 01` = `"OMNIEX\0\1"` |
| 8 | u32 | version | 当前 `1` |
| 12 | u32 | flags | bit0: 有 META；bit1: 权重已量化；bit2: 词嵌入与输出层共享（tied） |
| 16 | u32 | arch_id | 1 = qwen2, 2 = llama, 3 = 自定义 |
| 20 | u32 | n_layer | 层数 |
| 24 | u32 | n_head | Q 头数 |
| 28 | u32 | n_kv_head | KV 头数（GQA） |
| 32 | u32 | head_dim | 每头维度 |
| 36 | u32 | hidden | 隐藏维度 |
| 40 | u32 | n_tensors | 张量个数 |
| 44 | u32 | reserved | 0 |
| 48 | u64 | meta_len | META 字节数 |
| 56 | u64 | meta_offset | 恒为 256 |
| 64 | u64 | data_offset | payload 起点（64 对齐） |
| 72 | f32 | rope_theta | RoPE 基频，Qwen2.5 = 1e6 |
| 76 | u32 | vocab_size | 词表大小 |
| 80..255 | - | reserved | 0 填充 |

## 3. TENSOR DIRECTORY 条目（64 字节，紧密排列）

```c
struct Entry {                 // 小端
    char   name[28];           // NUL 填充，最长 27 字符
    uint32 dtype;              // 0=F32 1=F16 2=Q4_0 3=Q8_0
    uint32 role;               // 见下表
    uint64 n_elem;             // 元素个数（逻辑，未量化前）
    uint64 offset;             // 相对文件起点
    uint64 nbytes;             // payload 字节数
    uint16 group_size;         // 量化分组，Q4_0/Q8_0 固定 32
    uint16 reserved;
};                             // sizeof == 64
```

role 取值（用于“per-role 精度策略”，运行时按 role 选择内核）：

| 值 | role | 值 | role |
|---:|---|---:|---|
| 0 | unknown | 5 | attn_v |
| 1 | embed | 6 | attn_o |
| 2 | lm_head | 7 | attn_norm |
| 3 | attn_q | 8 | ffn_norm |
| 4 | attn_k | 9 | ffn_gate |
| | | 10 | ffn_up |
| | | 11 | ffn_down |
| | | 12 | output_norm |

## 4. 量化 block 布局（与 llama.cpp 的 Q4_0 / Q8_0 二进制兼容）

```c
// Q4_0: 32 个权重 -> 18 字节
struct block_q4_0 {
    fp16  d;        // scale
    uint8 qs[16];   // 小端半字节对: 低 4 bit = i, 高 4 bit = i+16
};                  // 反量化: w[i] = ((qs 半字节) - 8) * d

// Q8_0: 32 个权重 -> 34 字节
struct block_q8_0 {
    fp16  d;
    int8  qs[32];   // w[i] = qs[i] * d
};
```

- **scale 语义**：`d = max(|w|) / -8`（Q4_0，负号来自 llama.cpp 约定），因此 `quant = round(w/d)` 落在 `[-8, 7]`。
- **累加顺序**：所有点积按 32 元素块顺序累加到 fp32 累加器，禁止 FMA 重排（`-ffp-contract=off`）。
  这是“训练与推理数值一致”的前提，见 `ARCHITECTURE.md` 第 4 节。

## 4.1 1D 张量（bias / norm）的约定

v1 的张量目录没有 rank 字段（见 §3），读方按 `n_elem` 与 `role` 推断形状：

| 名字模式 | 形状 | dtype | 说明 |
|---|---|---|---|
| `blk.N.attn_q.weight` | `(n_head*head_dim, hidden)` | q4_0/q8_0 | 行主序 |
| `blk.N.attn_q.bias` | `(n_head*head_dim,)` | **f32** | Qwen2 有、Llama 没有；缺失时按 0 处理 |
| `blk.N.attn_k.bias` / `attn_v.bias` | `(n_kv_head*head_dim,)` | **f32** | GQA 下比 q 短 |
| `blk.N.*_norm.weight` | `(hidden,)` | f32 | RMSNorm |
| `tok_embeddings.weight` | `(vocab, hidden)` | q8_0（默认） | tied 时同时充当输出层 |

**为什么 bias 一律 fp32**：每层只有 3×896 个 float（≈10 KB），量化收益可忽略，
但漏掉它会让注意力整体偏移 —— 实测表现是"输出变成另一种语言的乱码"，极难排查。

## 5. META JSON 字段（约定，非强制）

```json
{
  "arch": "qwen2",
  "source": "Qwen/Qwen2.5-0.5B-Instruct",
  "created": "2025-01-01T00:00:00Z",
  "quant": {"default": "q4_0", "embed": "q8_0", "lm_head": "q8_0", "norm": "f32"},
  "rope_theta": 1000000.0,
  "chat_template": "...",
  "tokenizer": {"model_type": "bpe", "vocab": 151936, "special_tokens": {"bos": 151643, "eos": 151645, "pad": 151643}},
  "payload_sha256": "…"
}
```

## 5.1 版本演进记录

| 版本 | 变更 | 兼容性 |
|---|---|---|
| v1 | 初始格式 | — |
| v1（同版本内补充） | 增加 `attn_{q,k,v}.bias` 作为**可选**张量 | 旧读取器忽略未知张量即可；加载器缺它按 0 处理 |

## 6. 向前兼容规则

- 读取方必须**忽略**未知 `role`、未知 `dtype`（跳过该张量并告警），不得崩溃。
- 新增 dtype 时沿用已分配的编号段：`16+` 留给将来（例如 `16=Q4_1`、`17=Q5_1`），当前一律拒绝。
- `flags` 未定义位必须为 0；读取方遇到未知置位位应只读不写。
