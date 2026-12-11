#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成一个**真实规模**的 Qwen2 结构模型（随机权重），用于压测。

为什么需要这个：

  `models/tiny.omniex` 是 hidden=64 / vocab=128 / 2 层，全部张量加起来
  不到 1 MB，完全活在 L1 缓存里 —— 测出来的 1800 tok/s 不代表任何真实
  场景。拿它去评价线程扩展、访存带宽、KV 增长，结论都不可迁移。

  而真实 Qwen2-0.5B 需要从 HuggingFace 下载，这台机器连不上。

所以这里直接用随机权重**搭一个尺寸相同**的模型：
  hidden=896, ffn=4864, vocab=151936, 24 层, 14 q / 2 kv heads, head_dim=64

  随机权重不影响**性能**测量 —— GEMM 的耗时不取决于权重是否训练过，
  只取决于形状、数据类型和内存布局。它只影响输出质量（生成的是乱码），
  而压测不看输出内容。

  ⚠️ 这个模型**不能**用于任何精度/困惑度结论。它只用于压力测试。
     脚本会在产出的 .json 里写明这一点。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def build_shapes(cfg):
    """按 Qwen2 的结构列出所有张量及形状。"""
    H = cfg["hidden_size"]
    L = cfg["num_hidden_layers"]
    NH = cfg["num_attention_heads"]
    NKV = cfg["num_key_value_heads"]
    HD = cfg["head_dim"]
    I = cfg["intermediate_size"]
    V = cfg["vocab_size"]

    out = {
        "model.embed_tokens.weight": (V, H),
        "lm_head.weight": (V, H),
        "model.norm.weight": (H,),
    }
    for i in range(L):
        p = "model.layers.%d." % i
        out[p + "input_layernorm.weight"] = (H,)
        out[p + "post_attention_layernorm.weight"] = (H,)
        out[p + "self_attn.q_proj.weight"] = (NH * HD, H)
        out[p + "self_attn.k_proj.weight"] = (NKV * HD, H)
        out[p + "self_attn.v_proj.weight"] = (NKV * HD, H)
        out[p + "self_attn.o_proj.weight"] = (H, NH * HD)
        out[p + "mlp.gate_proj.weight"] = (I, H)
        out[p + "mlp.up_proj.weight"] = (I, H)
        out[p + "mlp.down_proj.weight"] = (H, I)
    return out


def main():
    ap = argparse.ArgumentParser(description="生成真实规模 Qwen2 随机权重模型")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--hidden", type=int, default=896)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--heads", type=int, default=14)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--ffn", type=int, default=4864)
    ap.add_argument("--vocab", type=int, default=151936)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = {
        "model_type": "qwen2",
        "hidden_size": args.hidden,
        "num_hidden_layers": args.layers,
        "num_attention_heads": args.heads,
        "num_key_value_heads": args.kv_heads,
        "head_dim": args.head_dim,
        "intermediate_size": args.ffn,
        "vocab_size": args.vocab,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-06,
    }

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    shapes = build_shapes(cfg)
    total = sum(int(np.prod(s)) for s in shapes.values())
    print("张量 %d 个，参数 %.1fM（fp32 约 %.0f MB）"
          % (len(shapes), total / 1e6, total * 4 / 1e6))

    try:
        from safetensors.numpy import save_file
    except ImportError:
        print("需要 safetensors：pip install safetensors", file=sys.stderr)
        return 1

    rng = np.random.default_rng(args.seed)
    tensors = {}
    for name, shape in shapes.items():
        # norm 权重置 1（否则整条前向会变成 0，测出来的时间不真实）；
        # 其余用小幅随机数，避免 fp16 溢出到 inf。
        if name.endswith("norm.weight"):
            tensors[name] = np.ones(shape, dtype=np.float16)
        else:
            tensors[name] = (rng.standard_normal(shape) * 0.02).astype(np.float16)

    path = out / "model.safetensors"
    save_file(tensors, str(path))
    print("已写出 %s（%.0f MB）" % (path, path.stat().st_size / 1e6))

    # 明确标记：这不是训练过的权重
    (out / "README_PRESSURE_TEST_ONLY.txt").write_text(
        "本目录是 tools/make_pressure_model.py 生成的**随机权重**模型。\n"
        "用途：压测（形状与真实 Qwen2-0.5B 一致）。\n"
        "禁止用途：任何精度、困惑度、输出质量相关的结论。\n"
        "随机权重不影响 GEMM/访存的耗时，只影响输出内容。\n",
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
