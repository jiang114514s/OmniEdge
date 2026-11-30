#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纯 numpy 参考执行器：按 core_engine/src/omni_graph.cpp 的语义逐行实现一次前向。

它存在的唯一目的：**跨语言数值对齐**。
C++ 侧（core_engine/tests/test_forward.cpp）与这里跑同一份 .omniex、同一串 token，
logits 必须在 1e-4 内一致。对不上就说明有一边的算子写错了 —— 这种 bug 靠肉眼看代码是看不出来的。

不追求速度（numpy 逐层跑），只要"和 C++ 一样"。

用法：
    python converter/omni_ref.py models/tiny.omniex 1 5 9
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "desktop_train"))

from omniex_io import as_2d, load_omniex  # noqa: E402


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """与 omni_ops.cpp:rms_norm 一致：double 求平方和，再乘 1/sqrt(mean+eps)。"""
    ss = float(np.sum(x.astype(np.float64) ** 2))
    scale = 1.0 / np.sqrt(ss / x.size + eps)
    return (x * scale).astype(np.float32) * w


def rope(vec: np.ndarray, n_head: int, head_dim: int, pos: int, theta: float) -> np.ndarray:
    """与 omni_ops.cpp:rope_apply 一致：rotate_half（NeoX 风格），第 i 维与 i+half 配对。

    注意不是"相邻两维成对"（GPT-J 风格）。写错时 logits 看起来仍然合理，
    但整句输出是乱码 —— 只有真跑一段文本才能发现。
    """
    out = vec.reshape(n_head, head_dim).copy()
    half = head_dim // 2
    idx = np.arange(half, dtype=np.float64)
    freq = 1.0 / np.power(theta, (2.0 * idx) / head_dim)
    ang = pos * freq
    c, s = np.cos(ang), np.sin(ang)
    x0 = out[:, :half].copy()
    x1 = out[:, half:].copy()
    out[:, :half] = x0 * c - x1 * s
    out[:, half:] = x0 * s + x1 * c
    return out.reshape(-1)


def softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x)
    e = np.exp(x - m)
    return e / np.sum(e)


def forward(w: Dict[str, np.ndarray], meta: Dict, tokens: List[int]) -> np.ndarray:
    hidden = int(meta["hidden"])
    n_layer = int(meta["n_layer"])
    n_head = int(meta["n_head"])
    n_kv = int(meta["n_kv_head"])
    hd = int(meta["head_dim"])
    theta = float(meta["rope_theta"])

    emb = w["tok_embeddings.weight"]                  # (vocab, hidden)
    out_norm = w["output_norm.weight"]                 # (hidden,)
    out_w = w.get("output.weight", emb)                # tied 时复用

    k_cache = [np.zeros((0, n_kv * hd), dtype=np.float32) for _ in range(n_layer)]
    v_cache = [np.zeros((0, n_kv * hd), dtype=np.float32) for _ in range(n_layer)]

    logits = None
    for pos, tok in enumerate(tokens):
        x = emb[tok].astype(np.float32).copy()
        for l in range(n_layer):
            p = "blk.%d." % l
            xn = rms_norm(x, w[p + "attn_norm.weight"])
            q = (w[p + "attn_q.weight"] @ xn).astype(np.float32)
            k = (w[p + "attn_k.weight"] @ xn).astype(np.float32)
            v = (w[p + "attn_v.weight"] @ xn).astype(np.float32)
            # Qwen2 的 q/k/v 带 bias（Llama 不带）；缺了它输出会退化成乱码
            for tag, vec in (("attn_q.bias", q), ("attn_k.bias", k), ("attn_v.bias", v)):
                b = w.get(p + tag)
                if b is not None:
                    vec += b
            q = rope(q, n_head, hd, pos, theta)
            k = rope(k, n_kv, hd, pos, theta)

            k_cache[l] = np.vstack([k_cache[l], k[None, :]])
            v_cache[l] = np.vstack([v_cache[l], v[None, :]])

            ctx = np.zeros(n_head * hd, dtype=np.float32)
            scale = 1.0 / np.sqrt(float(hd))
            for h in range(n_head):
                kvh = (h * n_kv) // n_head
                qh = q[h * hd:(h + 1) * hd]
                keys = k_cache[l][:, kvh * hd:(kvh + 1) * hd]      # (pos+1, hd)
                scores = (keys @ qh) * scale
                probs = softmax(scores)
                vals = v_cache[l][:, kvh * hd:(kvh + 1) * hd]
                ctx[h * hd:(h + 1) * hd] = (probs[:, None] * vals).sum(axis=0)
            x = x + (w[p + "attn_o.weight"] @ ctx).astype(np.float32)

            xn = rms_norm(x, w[p + "ffn_norm.weight"])
            gate = (w[p + "ffn_gate.weight"] @ xn).astype(np.float32)
            up = (w[p + "ffn_up.weight"] @ xn).astype(np.float32)
            act = (gate / (1.0 + np.exp(-gate))) * up
            x = x + (w[p + "ffn_down.weight"] @ act).astype(np.float32)

        xn = rms_norm(x, out_norm)
        logits = (out_w @ xn).astype(np.float32)
    return logits if logits is not None else np.zeros(1, dtype=np.float32)


def main() -> int:
    if len(sys.argv) < 2:
        print("用法: python converter/omni_ref.py MODEL.omniex [token_id ...]")
        return 2
    tensors, meta = load_omniex(sys.argv[1])
    w = as_2d(tensors, meta)
    tokens = [int(t) for t in sys.argv[2:]] or [1, 2, 3]
    logits = forward(w, meta, tokens)
    # 输出格式与 core_engine/tests/test_forward.cpp 保持一致，便于 diff
    print("LOGITS %d" % logits.size)
    print(" ".join("%.6f" % v for v in logits))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
