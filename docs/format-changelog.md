# `.omniex` 格式变更记录

> 规范正文在 [`converter/OMNIEX_SPEC.md`](../converter/OMNIEX_SPEC.md)。
> 本文件只记**破坏性变更**（老文件新代码读不了、或新文件老代码读不了）。
> 规则：破坏性变更必须升 major（`version` 字段 + 文件名不变但 `header.version` 递增），
> 并且**在下面开一条新记录**；非破坏性新增（加 role、加 dtype、加 META 字段）也要记一行，标 `兼容`。
>
> 此文件此前被 `OMNIEX_SPEC.md` 引用但**并不存在**（2026-12-03 文档审计发现的悬空引用），
> 现在补建。历史条目只记录**能从代码/规范里核对到的事实**，不补写没有依据的版本。

## v1（当前，稳定）

`header.version = 1`（`converter/convert.py` 的 `MAGIC = b"OMNIEX\x00\x01"`、
`core_engine/src/omni_loader.cpp` 校验 `version == 1`）。

布局固定：`HEADER 256 B` + `META (meta_len)` + `DIRECTORY 64 B × n_tensors` + 64 B 对齐 + `PAYLOAD`。

已存在的非破坏性扩展（都在 v1 内，**兼容**）：

| 项 | 说明 | 出处 |
|---|---|---|
| dtype `F16 = 1` | 枚举里有，转换器默认不产出 | `core_engine/include/omni/omni_types.h` |
| role 0..12 | `unknown/embed/lm_head/attn_{q,k,v,o}/attn_norm/ffn_norm/ffn_{gate,up,down}/output_norm` | 同上 |
| `group_size` 字段 | 目录项偏移 60 的 u16，Q4_0/Q8_0 固定 32 | `converter/OMNIEX_SPEC.md` §3、`omni_loader.cpp` 读目录项 |
| META 里的 tokenizer / chat template | 只在加载 tokenizer 时解析一次 | `android_app` 的 `Tokenizer.fromMeta` |

未实现的规划项（写清楚，别当成已有）：per-channel scale、混合精度层选择（见 `docs/roadmap.md` 的 v0.2x）。

## 记录格式（以后加条目照这个写）

```
## v2（YYYY-MM-DD）
- [破坏性] 改了什么 / 老文件会怎样失败 / 迁移命令
- [兼容] 加了什么 / 影响哪个字段
```
