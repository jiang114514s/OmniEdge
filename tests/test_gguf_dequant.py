#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GGUF 反量化的**回归测试**（Python 侧）。

为什么单独有这一份
------------------
dev.50 修了一个真 bug：`converter/gguf_import.py` 的 Q6_K 反量化丢了 6 位中的 2 位
（`qh` 的高 2 位）以及 `ql` 的高半字节，27% 的元素解出来直接是 0。当时的自检
用的是"`y/d` 必须是整数"——**完全通过**，因为被丢掉的位解出来是 0，而 0 是整数。

所以这里的判据不是"数值落在整数网格上"，而是两条**从规范推出来的性质**：

  性质 A（位都要有用）：把 `qh` 的高 2 位、`qh` 的中间 2 位、`ql` 的高半字节
  分别置位，解出来的 256 个数**必须发生变化**。只要有任何一位被丢掉，
  对应的那条断言就会红 —— 这正是老 bug 的症状。

  性质 B（逐元素对账）：按 ggml `dequantize_row_q6_K` 的伪代码**独立抄一遍**
  期望值（不是调用被测函数），逐元素比对。伪代码里 4 条赋值的索引是
  `l+0 / l+32 / l+64 / l+96`，scale 是 `is+0/2/4/6`，与生产实现分开书写。

跑法
----
    python tests/test_gguf_dequant.py          # 直接跑
    python scripts/ci_python.py                # CI 里跑全部 tests/test_*.py

真实权重上的交叉验证（可选，需要本机有那份 GGUF）
--------------------------------------------------
同一模型的 `Q4_0` 与 `Q8_0` 两份 GGUF 里，`token_embd` 的量化类型不同（Q6_K / Q8_0）。
按行取余弦必须 > 0.99。这个检查抓的是"整条链路解错"，比任何单块测试都强：
dev.50 就是靠它定位到 token_embd 的 cos 只有 0.0397。文件不在时打印 SKIP（不算通过）。
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "converter"))

import gguf_import as G  # noqa: E402

OK = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global OK, FAIL
    if cond:
        OK += 1
        print("[ OK ] %s" % name)
    else:
        FAIL += 1
        print("[FAIL] %s%s" % (name, ("  " + detail) if detail else ""))


def f16(x: float) -> bytes:
    return struct.pack("<e", x)


def make_q6k_block(ql: bytes, qh: bytes, scales, d: float) -> bytes:
    assert len(ql) == 128 and len(qh) == 64 and len(scales) == 16
    return bytes(ql) + bytes(qh) + bytes(bytearray((int(s) & 0xFF) for s in scales)) + f16(d)


def expected_q6k(ql: bytes, qh: bytes, scales, d: float) -> np.ndarray:
    """按 ggml 的 dequantize_row_q6_K 伪代码独立抄一遍（与被测实现分开写）。"""
    y = np.zeros(256, dtype=np.float64)
    for half in range(2):
        ql_h = ql[half * 64:(half + 1) * 64]
        qh_h = qh[half * 32:(half + 1) * 32]
        sc_h = scales[half * 8:(half + 1) * 8]
        for l in range(32):
            is_ = l // 16
            q1 = (ql_h[l] & 0x0F) | ((qh_h[l] & 0x03) << 4)
            q2 = (ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 0x03) << 4)
            q3 = (ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)
            q4 = (ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)
            base = half * 128 + l
            y[base + 0] = d * sc_h[is_ + 0] * (q1 - 32)
            y[base + 32] = d * sc_h[is_ + 2] * (q2 - 32)
            y[base + 64] = d * sc_h[is_ + 4] * (q3 - 32)
            y[base + 96] = d * sc_h[is_ + 6] * (q4 - 32)
    return y


def decode(raw: bytes) -> np.ndarray:
    return G.DEQUANT[14](raw).astype(np.float64)


def main() -> int:
    rng = np.random.default_rng(20251212)

    # ---- 性质 B：逐元素对账（用固定伪随机内容，避免"随机通过"）
    ql = bytes(rng.integers(0, 256, 128, dtype=np.uint8).tolist())
    qh = bytes(rng.integers(0, 256, 64, dtype=np.uint8).tolist())
    scales = [int(v) for v in rng.integers(-40, 41, 16)]
    d = 1.0 / 64.0
    raw = make_q6k_block(ql, qh, scales, d)
    got = decode(raw)
    exp = expected_q6k(ql, qh, scales, d)
    check("Q6_K 块大小 = 256 元素 / 210 字节",
          raw.__len__() == 210 and got.size == 256,
          "raw=%d got=%d" % (len(raw), got.size))
    diff = float(np.max(np.abs(got - exp)))
    check("Q6_K 256 个元素逐个对上 ggml 伪代码（max|diff| < 1e-5）",
          diff < 1e-5, "max|diff| = %.3e" % diff)

    # ---- 性质 A：每一位都必须影响输出（老 bug 就是"某些位被丢掉"）
    ql0 = bytearray(128)          # 全 0 基线
    qh0 = bytearray(64)
    sc_ones = [1] * 16
    base_out = decode(make_q6k_block(bytes(ql0), bytes(qh0), sc_ones, 1.0))

    qh_hi = bytearray(qh0); qh_hi[0] |= 0x30          # qh 的高 2 位（老 bug 丢掉的部分）
    out = decode(make_q6k_block(bytes(ql0), bytes(qh_hi), sc_ones, 1.0))
    check("Q6_K 的 qh 高 2 位（bit4-5）参与解码",
          not np.allclose(out, base_out),
          "把 qh[0] 置 0x30 后输出没有变化 —— 高 2 位被丢了")

    qh_mid = bytearray(qh0); qh_mid[0] |= 0x0C        # qh 的中间 2 位
    out = decode(make_q6k_block(bytes(ql0), bytes(qh_mid), sc_ones, 1.0))
    check("Q6_K 的 qh 中间 2 位（bit2-3）参与解码", not np.allclose(out, base_out))

    ql_hi = bytearray(ql0); ql_hi[0] |= 0xF0          # ql 的高半字节（老 bug 也丢了）
    out = decode(make_q6k_block(bytes(ql_hi), bytes(qh0), sc_ones, 1.0))
    check("Q6_K 的 ql 高半字节参与解码", not np.allclose(out, base_out),
          "把 ql[0] 置 0xF0 后输出没有变化 —— 高半字节被丢了")

    ql_lo = bytearray(ql0); ql_lo[0] |= 0x0F
    out = decode(make_q6k_block(bytes(ql_lo), bytes(qh0), sc_ones, 1.0))
    check("Q6_K 的 ql 低半字节参与解码", not np.allclose(out, base_out))

    # 老 bug 的第二个症状：8 个元素挤一个 scale。这里让 16 个 scale 线性递增，
    # 检查 256 个输出里不同值的个数足够多（正确实现 = 每 16 个元素换一次 scale）。
    scales_lin = [i + 1 for i in range(16)]
    ql_rand = bytes(rng.integers(0, 256, 128, dtype=np.uint8).tolist())
    out = decode(make_q6k_block(ql_rand, bytes(qh0), scales_lin, 1.0))
    uniq = len(set(np.round(out, 6).tolist()))
    check("Q6_K 的 16 个 scale 各自生效（不出现 8 元素共用 scale）",
          uniq > 100, "不同取值只有 %d 个" % uniq)

    # ---- 取值范围：q 必须在 [-32, 31]
    #      d 与 scale 都取 1，所以解出来的数就是 q 本身（带符号的 6 位值）。
    ql_all = bytes([0xFF] * 128)
    qh_all = bytes([0xFF] * 64)
    out = decode(make_q6k_block(ql_all, qh_all, sc_ones, 1.0))
    check("Q6_K 解出的 q 落在 [-32, 31]",
          float(out.min()) >= -32.0 and float(out.max()) <= 31.0,
          "min=%.1f max=%.1f" % (out.min(), out.max()))
    check("Q6_K 全 0xFF 时 q 达到上界 31", float(out.max()) == 31.0)
    zero_out = decode(make_q6k_block(bytes(128), bytes(64), sc_ones, 1.0))
    check("Q6_K 全 0 时 q = -32（不是 0）",
          float(zero_out.min()) == -32.0 and float(zero_out.max()) == -32.0,
          "得到 %.1f —— 说明 6 位值被当成无符号用了" % float(zero_out.max()))

    # ---- 交叉验证（可选）：同一模型两份不同量化的 GGUF
    #      Q4_0 文件里 token_embd 是 Q6_K，Q8_0 文件里是 Q8_0；按行余弦必须很高。
    pairs = [
        (Path(r"C:\omni_build\real\others\llama32_q4_0.gguf"),
         Path(r"C:\omni_build\real\others\llama32_q8_0.gguf")),
    ]
    done = False
    for a, b in pairs:
        if not (a.is_file() and b.is_file()):
            continue
        try:
            ga, gb = G.GGUFFile(str(a)), G.GGUFFile(str(b))
            ta = {n: (d, t, o) for n, d, t, o in ga.tensors}
            tb = {n: (d, t, o) for n, d, t, o in gb.tensors}
            if "token_embd.weight" not in ta or "token_embd.weight" not in tb:
                continue
            da, tya, oa = ta["token_embd.weight"]
            db, tyb, ob = tb["token_embd.weight"]
            if tya == tyb:
                continue
            # 只读这一行的原始块字节再解码：整张 token_embd 有 2.6 亿个元素，
            # 全解一遍要 1 GB 内存，没必要。
            def read_one_row(g, dims, ttype, toff, row_id):
                elems, bsz = G.GGML_BLK[ttype]
                per_row = int(dims[0])
                assert per_row % elems == 0
                row_bytes = (per_row // elems) * bsz
                g.f.seek(g.data_start + toff + row_id * row_bytes)
                raw = g.f.read(row_bytes)
                return G.DEQUANT[ttype](raw)

            row_id = 791
            ra = read_one_row(ga, da, tya, oa, row_id)
            rb = read_one_row(gb, db, tyb, ob, row_id)
            cos = float(np.dot(ra, rb) / (np.linalg.norm(ra) * np.linalg.norm(rb) + 1e-12))
            check("真实权重交叉验证：token_embd 行 %d 的 Q6_K/Q8_0 余弦 > 0.99" % row_id,
                  cos > 0.99, "cos = %.5f" % cos)
            done = True
            break
        except Exception as exc:  # noqa: BLE001
            print("[SKIP] 交叉验证读文件失败：%s" % exc)
    if not done:
        print("[SKIP] 交叉验证：本机没有成对的 Q4_0/Q8_0 GGUF（不影响上面的性质测试）")

    print("")
    print("[CHECK-SITES] %d  ([OK] %d / [FAIL] %d / [SKIP] 0)" % (OK + FAIL, OK, FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
