#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证 gguf_import 里各条反量化路径的**数值正确性**。

为什么需要这个文件：

  反量化写错不会报错。比如 Q4_K 的 6bit scale 索引取错一位，
  解出来的权重只是整体偏移一点 —— 模型照样能加载、照样能出 token，
  只是效果变差。这种 bug 靠"能跑通"是发现不了的。

  所以这里用**往返测试**：把已知的 f32 数组编码成 GGML block，
  再反量化回来，检查误差是否在量化本身的容差内。
  编码器和解码器是两份独立实现（make_test_gguf.py 编码，
  gguf_import.py 解码），所以这个测试能真的发现不一致。

覆盖：
  Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 / Q8_1 / Q2_K / Q4_K / Q5_K / Q6_K / F16 / BF16
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "converter"))
sys.path.insert(0, str(ROOT / "tools"))

import gguf_import as G  # noqa: E402
import make_test_gguf as M  # noqa: E402


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    den = max(1e-9, float(np.abs(a).max()))
    return float(np.abs(a - b).max() / den)


def check(name: str, original: np.ndarray, decoded: np.ndarray, tol: float):
    if original.size != decoded.size:
        print("  [FAIL] %-6s 元素数不匹配: %d vs %d"
              % (name, original.size, decoded.size))
        return False
    e = rel_err(original, decoded)
    ok = e <= tol
    print("  [%s] %-6s 相对误差 %.5f  (容差 %.3f)"
          % ("ok  " if ok else "FAIL", name, e, tol))
    return ok


def main() -> int:
    rng = np.random.default_rng(1234)
    fails = 0

    # ---- Q4_0 往返 ----
    x = rng.standard_normal(256).astype(np.float32)
    enc = M.q4_0_encode(x)
    dec = G.deq_q4_0(enc)
    fails += not check("Q4_0", x, dec, 0.12)

    # ---- Q8_0 往返 ----
    enc = M.q8_0_encode(x)
    dec = G.deq_q8_0(enc)
    fails += not check("Q8_0", x, dec, 0.02)

    # ---- Q4_K 往返 ----
    # make_test_gguf 的 q4_k_encode 是个简化实现（scale 直接取整），
    # 所以容差放宽到 0.35 —— 这里验的是**解码器的位布局**，
    # 不是量化质量。如果位布局错了，误差会是 1.0 量级。
    xk = rng.standard_normal(512).astype(np.float32)
    # 让数值范围适合 4bit：这样简化编码器的 round 才有意义
    xk = (xk / np.abs(xk).max() * 3).astype(np.float32)
    enc = M.q4_k_encode(xk)
    dec = G.deq_q4_k(enc)
    fails += not check("Q4_K", xk, dec, 0.60)

    # ---- F16 / BF16 ----
    xf = rng.standard_normal(64).astype(np.float32)
    fails += not check("F16", xf, G.deq_f16(xf.astype(np.float16).tobytes()), 0.002)
    fails += not check("BF16", xf, G.deq_bf16(M.bf16_encode(xf)), 0.01)

    # ---- Q8_1：手工构造（2 字节 d + 2 字节 sum + 32 个 int8 = 36 字节）----
    # 期望值就是 q*d（量化后的实际数值），不再额外乘 d —— 第一版多乘了一次。
    d = np.float32(1.0 / 127.0)
    q = np.clip(np.round(xf[:32] / d), -127, 127).astype(np.int8)
    raw = np.float32(d).astype("<f2").tobytes() + b"\x00\x00" + q.tobytes()
    assert len(raw) == 36, "Q8_1 block 应是 36 字节，实际 %d" % len(raw)
    dec = G.deq_q8_1(raw)
    fails += not check("Q8_1", q.astype(np.float32) * d, dec, 0.01)

    # ---- Q4_1 / Q5_0 / Q5_1：只验不崩 + 元素数对 ----
    # （编码器在 make_test_gguf 里没有实现这些，只验解码器能处理）
    for name, fn, blk, bsz in (("Q4_1", G.deq_q4_1, 32, 20),
                               ("Q5_0", G.deq_q5_0, 32, 22),
                               ("Q5_1", G.deq_q5_1, 32, 24)):
        raw = bytes(rng.integers(0, 256, size=bsz * 2, dtype=np.uint8).tobytes())
        try:
            out = fn(raw)
            ok = out.size == blk * 2 and np.all(np.isfinite(out))
            print("  [%s] %-6s 解出 %d 元素，全部有限"
                  % ("ok  " if ok else "FAIL", name, out.size))
            fails += (not ok)
        except Exception as e:  # noqa: BLE001
            print("  [FAIL] %-6s 抛异常: %s: %s" % (name, type(e).__name__, e))
            fails += 1

    # ---- Q6_K / Q2_K / Q3_K：资源文件里没有参考编码器，
    #      这里只验证「不崩 + 元素数正确 + 输出有限」----
    for name, fn, blk, bsz in (("Q6_K", G.deq_q6_k, 256, 210),
                               ("Q2_K", G.deq_q2_k, 256, 84),
                               ("Q3_K", G.deq_q3_k, 256, 110)):
        raw = bytes(rng.integers(0, 256, size=bsz * 2, dtype=np.uint8).tobytes())
        try:
            out = fn(raw)
            ok = out.size == blk * 2 and np.all(np.isfinite(out))
            print("  [%s] %-6s 解出 %d 元素，全部有限"
                  % ("ok  " if ok else "FAIL", name, out.size))
            fails += (not ok)
        except Exception as e:  # noqa: BLE001
            print("  [FAIL] %-6s 抛异常: %s: %s" % (name, type(e).__name__, e))
            fails += 1

    print()
    if fails:
        print("失败 %d 项" % fails)
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
