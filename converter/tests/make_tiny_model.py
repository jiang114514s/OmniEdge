#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成一个"迷你 Qwen2"用于转换器冒烟测试（不需要联网、不需要下载 1 GB 权重）。

形状：hidden=64, layers=2, heads=4, kv_heads=2, vocab=128, intermediate=128
产物：tests/tiny_qwen/{config.json,tokenizer.json,model.safetensors}
用法：python converter/tests/make_tiny_model.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def save_safetensors(path: Path, tensors: dict) -> None:
    """纯 numpy 版 safetensors 写入器（不依赖 safetensors 包，便于离线/CI 冒烟测试）。"""
    header, chunks, offset = {}, [], 0
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        chunks.append(arr.tobytes())
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + arr.nbytes],
        }
        offset += arr.nbytes
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob += b" " * ((8 - len(blob) % 8) % 8)   # 头部按 8 字节对齐
    with open(path, "wb") as f:
        f.write(len(blob).to_bytes(8, "little"))
        f.write(blob)
        for c in chunks:
            f.write(c)


def main() -> None:
    out = Path(__file__).parent / "tiny_qwen"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    H, L, NH, NKV, V, I = 64, 2, 4, 2, 128, 128
    hd = H // NH

    def r(*shape):
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)

    tensors = {"model.embed_tokens.weight": r(V, H)}
    for i in range(L):
        tensors["model.layers.%d.self_attn.q_proj.weight" % i] = r(NH * hd, H)
        tensors["model.layers.%d.self_attn.k_proj.weight" % i] = r(NKV * hd, H)
        tensors["model.layers.%d.self_attn.v_proj.weight" % i] = r(NKV * hd, H)
        tensors["model.layers.%d.self_attn.o_proj.weight" % i] = r(H, NH * hd)
        tensors["model.layers.%d.input_layernorm.weight" % i] = np.ones(H, dtype=np.float32)
        tensors["model.layers.%d.post_attention_layernorm.weight" % i] = np.ones(H, dtype=np.float32)
        tensors["model.layers.%d.mlp.gate_proj.weight" % i] = r(I, H)
        tensors["model.layers.%d.mlp.up_proj.weight" % i] = r(I, H)
        tensors["model.layers.%d.mlp.down_proj.weight" % i] = r(H, I)
    tensors["model.norm.weight"] = np.ones(H, dtype=np.float32)
    tensors["lm_head.weight"] = r(V, H)

    save_safetensors(out / "model.safetensors", tensors)
    (out / "config.json").write_text(json.dumps({
        "model_type": "qwen2", "hidden_size": H, "num_hidden_layers": L,
        "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": hd,
        "intermediate_size": I, "vocab_size": V, "rope_theta": 1000000.0,
        "tie_word_embeddings": False, "rms_norm_eps": 1e-6,
    }, indent=2), encoding="utf-8")
    # 极简 tokenizer.json：只为让 convert.py 的 META 解析路径被覆盖到
    (out / "tokenizer.json").write_text(json.dumps({
        "version": "1.0",
        "model": {"type": "BPE", "vocab": {chr(65 + i): i for i in range(26)},
                  "merges": []},
        "pre_tokenizer": {"type": "ByteLevel"},
        "added_tokens": [],
    }, indent=2), encoding="utf-8")
    (out / "chat_template.jinja").write_text(
        "{% for m in messages %}<|im_start|>{{ m.role }}{{ m.content }}<|im_end|>{% endfor %}\n",
        encoding="utf-8")
    print("已生成:", out)


if __name__ == "__main__":
    main()
