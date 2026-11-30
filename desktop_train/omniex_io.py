#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
.omniex 读取器（训练侧）。

作用：把只读的量化权重解成 fp32 "shadow weights"，供 PyTorch 继续训练。
这是 v0.1 的做法（0.5B ≈ 2 GB fp32，Colab CPU 也放得下）；
v0.4 的目标是直接对量化 block 的 scale 做 in-place 更新（见 ARCHITECTURE.md §3.3）。

用法：
    from omniex_io import load_omniex, summary
    w, meta = load_omniex("../models/qwen2.5-0.5b-int4.omniex")
    print(summary(w))
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

HEADER_SIZE = 256
ENTRY_SIZE = 64
DT_F32, DT_F16, DT_Q4_0, DT_Q8_0 = 0, 1, 2, 3
DTYPE_NAME = {DT_F32: "f32", DT_F16: "f16", DT_Q4_0: "q4_0", DT_Q8_0: "q8_0"}
ROLE_NAME = {0: "unknown", 1: "embed", 2: "lm_head", 3: "attn_q", 4: "attn_k", 5: "attn_v",
             6: "attn_o", 7: "attn_norm", 8: "ffn_norm", 9: "ffn_gate", 10: "ffn_up",
             11: "ffn_down", 12: "output_norm"}
Q4_DT = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
Q8_DT = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])


def dequant_q4_0(raw: bytes, n_elem: int) -> np.ndarray:
    """与 core_engine/src/omni_ops.cpp:dequantize_row_q4_0 完全一致的向量化版本。"""
    b = np.frombuffer(raw, dtype=Q4_DT)
    d = b["d"].astype(np.float32)
    qs = b["qs"].astype(np.int16)
    w = np.concatenate([(qs & 0x0F) - 8, ((qs >> 4) & 0x0F) - 8], axis=1).astype(np.float32)
    return (w * d[:, None]).reshape(-1)[:n_elem]


def dequant_q8_0(raw: bytes, n_elem: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=Q8_DT)
    return (b["qs"].astype(np.float32) * b["d"].astype(np.float32)[:, None]).reshape(-1)[:n_elem]


def load_omniex(path: str) -> Tuple[Dict[str, np.ndarray], Dict]:
    """返回 (张量字典 {name: fp32 ndarray}, META 字典)。"""
    blob = Path(path).read_bytes()
    if blob[:6] != b"OMNIEX":
        raise ValueError("不是 .omniex 文件: %s" % path)
    version, flags, arch_id, n_layer = struct.unpack_from("<IIII", blob, 8)
    n_head, n_kv_head, head_dim, hidden = struct.unpack_from("<IIII", blob, 24)
    n_tensors, _ = struct.unpack_from("<II", blob, 40)
    meta_len, meta_off, data_off = struct.unpack_from("<QQQ", blob, 48)
    rope_theta, vocab = struct.unpack_from("<fI", blob, 72)

    import json
    meta = json.loads(blob[meta_off:meta_off + meta_len].decode("utf-8"))
    meta.update({"version": version, "n_layer": n_layer, "n_head": n_head,
                 "n_kv_head": n_kv_head, "head_dim": head_dim, "hidden": hidden,
                 "vocab_size": vocab, "rope_theta": rope_theta, "data_offset": data_off})

    dir_off = HEADER_SIZE + meta_len
    tensors: Dict[str, np.ndarray] = {}
    for i in range(n_tensors):
        raw = blob[dir_off + i * ENTRY_SIZE: dir_off + (i + 1) * ENTRY_SIZE]
        name, dtype, role, n_elem, off, nbytes, gsize, _r = struct.unpack("<28sIIQQQHH", raw)
        name = name.rstrip(b"\x00").decode("utf-8")
        payload = blob[off:off + nbytes]
        if dtype == DT_Q4_0:
            w = dequant_q4_0(payload, n_elem)
        elif dtype == DT_Q8_0:
            w = dequant_q8_0(payload, n_elem)
        elif dtype == DT_F16:
            w = np.frombuffer(payload, dtype="<f2").astype(np.float32)[:n_elem]
        else:
            w = np.frombuffer(payload, dtype="<f4").astype(np.float32)[:n_elem]
        tensors[name] = w
    return tensors, meta


# omni 名 -> HF 名（训练时加载进 transformers 模型需要）
def omni_to_hf(name: str, n_layer: int) -> str:
    if name == "tok_embeddings.weight":
        return "model.embed_tokens.weight"
    if name == "output_norm.weight":
        return "model.norm.weight"
    if name == "output.weight":
        return "lm_head.weight"
    if name.startswith("blk."):
        parts = name.split(".")
        layer, rest = parts[1], ".".join(parts[2:])
        table = {
            "attn_q.weight": "self_attn.q_proj.weight",
            "attn_k.weight": "self_attn.k_proj.weight",
            "attn_v.weight": "self_attn.v_proj.weight",
            "attn_o.weight": "self_attn.o_proj.weight",
            "attn_norm.weight": "input_layernorm.weight",
            "ffn_norm.weight": "post_attention_layernorm.weight",
            "ffn_gate.weight": "mlp.gate_proj.weight",
            "ffn_up.weight": "mlp.up_proj.weight",
            "ffn_down.weight": "mlp.down_proj.weight",
        }
        return "model.layers.%s.%s" % (layer, table.get(rest, rest))
    return name


def as_2d(tensors: Dict[str, np.ndarray], meta: Dict) -> Dict[str, np.ndarray]:
    """把扁平张量还原成 HF 的二维形状（.omniex 只存扁平 payload，形状来自 config）。

    这一步必须做在 load_state_dict 之前，否则 PyTorch 会因为 shape 不匹配报警告/丢权重。
    """
    hidden = int(meta["hidden"])
    n_head = int(meta["n_head"])
    n_kv = int(meta["n_kv_head"])
    hd = int(meta["head_dim"])
    vocab = int(meta["vocab_size"])
    out: Dict[str, np.ndarray] = {}
    ffn_dim = None
    for k, v in tensors.items():
        if k.endswith(".bias"):
            out[k] = v.reshape(-1)          # q/k/v bias 是 1D，不能按权重维度 reshape
        elif k == "tok_embeddings.weight":
            out[k] = v.reshape(vocab, hidden)
        elif k == "output.weight":
            out[k] = v.reshape(vocab, hidden)
        elif k.endswith("_norm.weight"):
            out[k] = v.reshape(hidden)
        elif "ffn_gate" in k or "ffn_up" in k:
            ffn_dim = v.size // hidden
            out[k] = v.reshape(ffn_dim, hidden)
        elif "ffn_down" in k:
            f = v.size // hidden
            out[k] = v.reshape(hidden, f)
        elif "attn_q" in k or "attn_o" in k:
            out[k] = v.reshape(n_head * hd, hidden) if "attn_q" in k else v.reshape(hidden, n_head * hd)
        elif "attn_k" in k or "attn_v" in k:
            out[k] = v.reshape(n_kv * hd, hidden)
        else:
            out[k] = v
    return out


def summary(tensors: Dict[str, np.ndarray], meta: Dict) -> str:
    n_param = sum(int(v.size) for v in tensors.values())
    return ("%d 张量 / %.1fM 参数 / 反量化后 %.2f GB | layers=%d hidden=%d vocab=%d"
            % (len(tensors), n_param / 1e6, n_param * 4 / 1e9,
               meta.get("n_layer", 0), meta.get("hidden", 0), meta.get("vocab_size", 0)))


if __name__ == "__main__":
    import sys
    w, m = load_omniex(sys.argv[1] if len(sys.argv) > 1 else "../models/tiny.omniex")
    print(summary(w, m))
    for k in list(w)[:8]:
        print("  %-28s %s" % (k, tuple(w[k].shape)))
