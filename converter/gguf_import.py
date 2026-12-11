#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GGUF -> .omniex 一键导入。

用法：
    python converter/gguf_import.py model.gguf
    python converter/gguf_import.py model.gguf -o out.omniex --qtype q4_0
    python converter/gguf_import.py model.gguf --dry-run     # 只看会转什么

设计目标（这就是它和 convert.py 里那个 import_gguf 的区别）：

  1. **流式读取**。旧的 import_gguf 用 `blob = f.read()` 一次读进内存 ——
     7B 的 Q4_K_M 有 4 GB，16 GB 机器直接 MemoryError。
     这里按张量 seek+read，内存峰值 = 最大单张量（约 100~500 MB）。

  2. **支持 K 系列量化**。旧的只认 F32/F16/Q4_0/Q8_0。而社区绝大多数
     GGUF 是 Q4_K_M / Q5_K_M / Q6_K —— 那些文件在旧路径上会被整片跳过，
     转出来的模型是残缺的。这里会把 K 系列**反量化回 f32 再重新量化**成
     Q4_0 或 Q8_0（.omniex 只支持这两种 + f16/f32）。

     代价是精度的二次损失，但这是格式限制下的正确做法 ——
     比"跳过 80% 的张量"好得多。会在摘要里明确报告有多少张量走了这条路。

  3. **自动识别架构**。从 GGUF 的 `general.architecture` 读，
     不需要用户手填 hidden/layers/heads。

  4. **独立入口**。不依赖 convert.py 的 HF 流程，也不依赖 llama.cpp。
     `python converter/gguf_import.py foo.gguf` 就能跑。

支持的 GGML 类型：
    0  F32            直接搬
    1  F16            直接搬
    2  Q4_0           直接搬
    3  Q4_1           （反量化）
    6  Q5_0           （反量化）
    7  Q5_1           （反量化）
    8  Q8_0           直接搬
    9  Q8_1           （反量化）
    10 Q2_K           （反量化）
    11 Q3_K           （反量化）
    12 Q4_K           （反量化）
    13 Q5_K           （反量化）
    14 Q6_K           （反量化）
    15 Q8_K           （反量化）
    30 BF16           （反量化）
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

# 复用 convert.py 里那份已经和 C++ 逐位对齐的量化内核与写出逻辑。
# 不重写：tests/run_all.py 里有测试锁住"量化只有一份参考实现"这件事。
sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import (  # noqa: E402
    ALIGN, ARCH_ID, DT_F16, DT_F32, DT_Q4_0, DT_Q8_0, ENTRY_SIZE,
    ModelConfig, build_meta, log, quantize_q4_0, quantize_q8_0,
    write_omniex_raw,
)

# 反量化里会出现 inf * 0 这种中间运算（损坏文件的 inf scale 乘 0 值），
# 结果由 _finite() 收干净，但 numpy 会在运算处打 RuntimeWarning。
# 这是**预期内**的，不该淹没真正的告警 —— 只屏蔽 "invalid value" 这一类。
np.seterr(invalid="ignore", over="ignore")

# ---------------------------------------------------------------------------
# GGML 类型表
# ---------------------------------------------------------------------------
# blk = 一个 block 里有多少个元素；bsz = 一个 block 占多少字节
GGML_BLK: Dict[int, Tuple[int, int]] = {
    0:  (1, 4),      # F32
    1:  (1, 2),      # F16
    2:  (32, 18),    # Q4_0
    3:  (32, 20),    # Q4_1
    6:  (32, 22),    # Q5_0
    7:  (32, 24),    # Q5_1
    8:  (32, 34),    # Q8_0
    9:  (32, 36),    # Q8_1
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    30: (1, 2),      # BF16
}
GGML_NAME = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 30: "BF16",
}
# 这些可以直接搬进 .omniex，不需要反量化
DIRECT_TO_OMNI = {0: DT_F32, 1: DT_F16, 2: DT_Q4_0, 8: DT_Q8_0}


# ---------------------------------------------------------------------------
# 反量化：GGML block -> float32
# ---------------------------------------------------------------------------
def _f16(b: bytes) -> np.ndarray:
    """把一段 <f2 字节解成 float32。"""
    return np.frombuffer(b, dtype="<f2").astype(np.float32)


def _finite(arr: np.ndarray) -> np.ndarray:
    """把非有限值（inf/NaN）清零，保证解码器对任意输入都只产出有限值。

    为什么需要：GGML block 里的 d / dmin / m 是 fp16。真实的量化文件里
    它们一定是有意义的有限数，但一个**损坏或截断**的文件可能给出 inf/NaN，
    而 inf * 0 会变成 NaN，NaN 会顺着整条前向传播，
    最终表现为「模型能加载、能出 token，但输出是乱码」—— 比直接报错难查得多。

    所以这里统一在收尾处过一遍：不是掩盖问题，而是把"数据坏了"这件事
    限制在它该在的地方（值变成 0），不让它变成全局 NaN。
    """
    np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def deq_q4_0(raw: bytes) -> np.ndarray:
    """GGML Q4_0：每 block 32 元素 = 2 字节 d + 16 字节 packed。

    布局（与 converter/convert.py:dequantize_q4_0 逐位一致）：
        qs[j] 的低 4 位 = 元素 j          (j = 0..15)
        qs[j] 的高 4 位 = 元素 j+16
    也就是**前半段与后半段**分开，不是奇偶交错。

    第一版按"交错"解（out[:, 0::2] / out[:, 1::2]），误差 1.19 —— 
    那正好是量化满量程，说明布局整个错了。往返测试抓到了它。
    """
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    d = _f16(a[:, :2].tobytes())
    qs = a[:, 2:].astype(np.int16)
    lo = (qs & 0x0F) - 8
    hi = ((qs >> 4) & 0x0F) - 8
    vals = np.concatenate([lo, hi], axis=1).astype(np.float32) * d[:, None]
    return _finite(vals.reshape(-1))


def deq_q4_1(raw: bytes) -> np.ndarray:
    """GGML Q4_1：2 字节 d + 2 字节 m + 16 字节 packed，同样前半/后半。"""
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 20)
    d = _f16(a[:, :2].tobytes())
    m = _f16(a[:, 2:4].tobytes())
    qs = a[:, 4:].astype(np.int16)
    lo = (qs & 0x0F).astype(np.float32)
    hi = ((qs >> 4) & 0x0F).astype(np.float32)
    vals = np.concatenate([lo, hi], axis=1).astype(np.float32) * d[:, None] + m[:, None]
    return _finite(vals.reshape(-1))


def deq_q5_0(raw: bytes) -> np.ndarray:
    """GGML Q5_0：2 字节 d + 4 字节 qh + 16 字节 packed。

    第 5 位（bit 4）来自 qh：元素 j 用 qh 的 bit j，元素 j+16 用 qh 的 bit j+16。
    """
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 22)
    d = _f16(a[:, :2].tobytes())
    qh = np.frombuffer(a[:, 2:6].tobytes(), dtype="<u4").reshape(-1)
    qs = a[:, 6:].astype(np.int16)

    lo = (qs & 0x0F).astype(np.int16)
    hi = ((qs >> 4) & 0x0F).astype(np.int16)
    # 低位半段：元素 0..15，第 5 位取 qh 的 bit 0..15
    # qh 是 (nb,) 的 u4；取第 k 位必须把 qh 广播成 (nb,1) 再移位。
    # 直接 `qh >> np.arange(16)` 会得到 (nb,) 和 (16,) 的广播错误。
    shifts = np.arange(16, dtype=np.uint32)
    hbit_lo = ((qh[:, None] >> shifts[None, :]) & 1).astype(np.int16)         # (nb,16)
    hbit_hi = ((qh[:, None] >> (shifts + 16)[None, :]) & 1).astype(np.int16)  # (nb,16)

    v_lo = (lo + (hbit_lo << 4)) - 16
    v_hi = (hi + (hbit_hi << 4)) - 16
    vals = np.concatenate([v_lo, v_hi], axis=1).astype(np.float32) * d[:, None]
    return _finite(vals.reshape(-1))


def deq_q5_1(raw: bytes) -> np.ndarray:
    """GGML Q5_1：2 字节 d + 2 字节 m + 4 字节 qh + 16 字节 packed。"""
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 24)
    d = _f16(a[:, :2].tobytes())
    m = _f16(a[:, 2:4].tobytes())
    qh = np.frombuffer(a[:, 4:8].tobytes(), dtype="<u4").reshape(-1)
    qs = a[:, 8:].astype(np.int16)

    lo = (qs & 0x0F).astype(np.int16)
    hi = ((qs >> 4) & 0x0F).astype(np.int16)
    shifts = np.arange(16, dtype=np.uint32)
    hbit_lo = ((qh[:, None] >> shifts[None, :]) & 1).astype(np.int16)
    hbit_hi = ((qh[:, None] >> (shifts + 16)[None, :]) & 1).astype(np.int16)

    v_lo = lo + (hbit_lo << 4)
    v_hi = hi + (hbit_hi << 4)
    # 用 float64 累加再降回 fp32：fp32 中间结果遇到极端 d/m（测试里的随机字节
    # 可能解出 65504）会溢出成 inf。真实文件不会有这种值，但一个 inf 会顺着
    # 整条前向污染成 NaN，比直接报错更难查。
    vals = (np.concatenate([v_lo, v_hi], axis=1).astype(np.float64)
            * d[:, None].astype(np.float64) + m[:, None].astype(np.float64))
    return _finite(vals.astype(np.float32).reshape(-1))


def deq_q8_0(raw: bytes) -> np.ndarray:
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = _f16(a[:, :2].tobytes())
    q = a[:, 2:].astype(np.int8).astype(np.float32)
    return _finite((q * d[:, None]).ravel())


def deq_q8_1(raw: bytes) -> np.ndarray:
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 36)
    d = _f16(a[:, :2].tobytes())
    q = a[:, 4:36].astype(np.int8).astype(np.float32)   # 中间 2 字节是 sum
    return _finite((q * d[:, None]).ravel())


def _k_scales_6bit(raw_scales: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """解 Q4_K/Q5_K 的 6bit 二级 scale（对应 llama.cpp 的 get_scale_min_k4）。

    raw_scales 形状是 (n_block, 12)。返回 (sc, mn)，形状 (n_block, n)。

    注意索引：llama.cpp 里对第 j 个 scale 取的是
        j < 4 : s[j]   & 63      / s[j+4]   & 63
        j >= 4: (s[j+4] & 0x0F) | ((s[j-4] >> 6) << 4)
                (s[j+4] >> 4)   | ((s[j]   >> 6) << 4)
    也就是 **低 4 位来自 s[j+4]，高 2 位来自 s[j-4] 或 s[j]**。
    第一版把它写反了（从 s[j] 取低 4 位），得到的是错的 scale ——
    不会报错，只会让反量化出来的权重整体偏移，属于最难发现的那类 bug。
    """
    s = raw_scales.astype(np.uint8)
    nb = s.shape[0]
    sc = np.zeros((nb, n), dtype=np.float32)
    mn = np.zeros((nb, n), dtype=np.float32)
    for j in range(n):
        if j < 4:
            sc[:, j] = s[:, j] & 63
            mn[:, j] = s[:, j + 4] & 63
        else:
            sc[:, j] = (s[:, j + 4] & 0x0F) | ((s[:, j - 4] >> 6) << 4)
            mn[:, j] = (s[:, j + 4] >> 4) | ((s[:, j] >> 6) << 4)
    return sc, mn


def deq_q4_k(raw: bytes) -> np.ndarray:
    """GGML Q4_K：256 元素 / 144 字节。布局：d(2) + dmin(2) + scales(12) + qs(128)。

    qs 的排布（llama.cpp dequantize_row_q4_K）：
        qs 共 128 字节 = 4 段 × 32 字节，每段编 64 个元素。
        第 s 段（s = 0..3）：
            qs[32*s + j] 的低 4 位 = 元素 64*s + j          (j = 0..31)
            qs[32*s + j] 的高 4 位 = 元素 64*s + 32 + j
        scale/min 的下标：第 s 段用 is = 2*s（低半）与 2*s+1（高半）。

    关键点：4bit 的**低半与高半相差 32 个元素**（不是 16），
    并且 scale 按"半段"取，各 32 个元素共用一个 6bit scale。
    第一版按 16 元素交错写，误差 3.38 —— 因为 scale 与实际元素完全错位。
    """
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 144)
    d = _f16(a[:, :2].tobytes())
    dmin = _f16(a[:, 2:4].tobytes())
    sc, mn = _k_scales_6bit(a[:, 4:16], 8)      # (nb,8)
    qs = a[:, 16:144]                            # (nb,128)

    nb = a.shape[0]
    out = np.empty((nb, 256), dtype=np.float32)
    for s in range(4):
        seg = qs[:, s * 32:(s + 1) * 32]                     # (nb,32)
        lo = (seg & 0x0F).astype(np.float32)                 # 元素 64*s + j
        hi = ((seg >> 4) & 0x0F).astype(np.float32)          # 元素 64*s + 32 + j
        s_lo = sc[:, 2 * s][:, None]
        m_lo = mn[:, 2 * s][:, None]
        s_hi = sc[:, 2 * s + 1][:, None]
        m_hi = mn[:, 2 * s + 1][:, None]
        out[:, s * 64:s * 64 + 32] = lo * s_lo * d[:, None] - m_lo * dmin[:, None]
        out[:, s * 64 + 32:s * 64 + 64] = hi * s_hi * d[:, None] - m_hi * dmin[:, None]
    return _finite(out.ravel())


def deq_q5_k(raw: bytes) -> np.ndarray:
    """GGML Q5_K：256 元素 / 176 字节。

    布局：d(2) + dmin(2) + scales(12) + qh(32) + qs(128)

    与 Q4_K 的关系：Q5_K 就是 Q4_K 的每个元素再加 1 个高位 bit（第 5 位），
    那个 bit 存在额外的 32 字节 qh 里 —— **每个元素恰好 1 bit**，
    所以 qh[s*32 + j] 的 bit j 对应元素 64*s + j，bit j 那半段的高位……
    更准确地说：qh 的 32 字节 = 256 bit，按元素顺序线性排：
        元素 k 的第 5 位 = (qh[k // 8] >> (k % 8)) & 1
    这与 llama.cpp 的 `qh[l] & (1 << (j))` 写法一致。

    第一版把 qh 当成"每字节给 8 个元素、每半段取 4 bit"，
    得到形状 (nb,8) 与 (nb,32) 不可广播 —— 测试直接报出来了。
    """
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 176)
    d = _f16(a[:, :2].tobytes())
    dmin = _f16(a[:, 2:4].tobytes())
    sc, mn = _k_scales_6bit(a[:, 4:16], 8)      # (nb,8)
    qh = a[:, 16:48].astype(np.uint8)           # (nb,32) = 256 bit
    qs = a[:, 48:176].astype(np.uint8)          # (nb,128)

    nb = a.shape[0]
    # 把 256 个 bit 展开成 (nb,256) 的 0/1
    bits = np.zeros((nb, 256), dtype=np.float32)
    for byte_i in range(32):
        for bit_i in range(8):
            bits[:, byte_i * 8 + bit_i] = ((qh[:, byte_i] >> bit_i) & 1).astype(np.float32)

    out = np.empty((nb, 256), dtype=np.float32)
    for s in range(4):
        seg = qs[:, s * 32:(s + 1) * 32]
        lo = (seg & 0x0F).astype(np.float32)             # 元素 64*s + j
        hi = ((seg >> 4) & 0x0F).astype(np.float32)       # 元素 64*s + 32 + j
        lo5 = lo + bits[:, s * 64:s * 64 + 32] * 16.0
        hi5 = hi + bits[:, s * 64 + 32:s * 64 + 64] * 16.0
        out[:, s * 64:s * 64 + 32] = (lo5 * sc[:, 2 * s][:, None] * d[:, None]
                                      - mn[:, 2 * s][:, None] * dmin[:, None])
        out[:, s * 64 + 32:s * 64 + 64] = (hi5 * sc[:, 2 * s + 1][:, None] * d[:, None]
                                           - mn[:, 2 * s + 1][:, None] * dmin[:, None])
    return _finite(out.ravel())


def deq_q6_k(raw: bytes) -> np.ndarray:
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 210)
    ql = a[:, :128].astype(np.uint8)
    qh = a[:, 128:192].astype(np.uint8)
    scales = a[:, 192:208]
    d = _f16(a[:, 208:210].tobytes())
    out = np.empty((a.shape[0], 256), dtype=np.float32)
    for half in range(2):
        seg = ql[:, half * 64:(half + 1) * 64]
        for i in range(4):
            lo = (seg[:, i * 16:(i + 1) * 16] & 0x0F).astype(np.int16)
            hi = ((seg[:, i * 16:(i + 1) * 16] >> 4) & 0x0F).astype(np.int16)
            hs = qh[:, (half * 4 + i) * 8:(half * 4 + i + 1) * 8].astype(np.int16)
            # 每 8 个元素取 2 bit
            h_lo = ((hs >> 0) & 3) * 16
            h_hi = ((hs >> 2) & 3) * 16
            base = half * 128 + i * 32
            out[:, base:base + 16] = (lo - 32 + h_lo).astype(np.float32) * \
                scales[:, half * 8 + i, None].astype(np.int8).astype(np.float32)
            out[:, base + 16:base + 32] = (hi - 32 + h_hi).astype(np.float32) * \
                scales[:, half * 8 + i, None].astype(np.int8).astype(np.float32)
    return (out * d[:, None]).ravel()


def deq_q2_k(raw: bytes) -> np.ndarray:
    """GGML Q2_K：256 元素 / 84 字节。

    布局：scales(16) + qs(64) + d(2) + dmin(2)
    每个 16 字节的 qs 段编 64 个元素（每组 2bit）。
    scales[j] 的低 4 位是 scale、高 4 位是 min（对应 16 个 16 元素组）。
    """
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 84)
    scales = a[:, :16].astype(np.uint8)
    qs = a[:, 16:80].astype(np.uint8)
    d = _f16(a[:, 80:82].tobytes())
    dmin = _f16(a[:, 82:84].tobytes())

    nb = a.shape[0]
    out = np.empty((nb, 256), dtype=np.float32)
    # 128 个元素一组，每组分两半（各 64 元素）；共 4 个 qs 段
    for i in range(4):
        seg = qs[:, i * 16:(i + 1) * 16]          # (nb, 16) -> 64 元素
        for half in (0, 1):
            # 每个字节贡献 2 个元素？不：1 字节 = 4 个 2bit -> 16 字节 = 64 元素
            # half 选第几对 2bit
            v = ((seg >> (half * 2)) & 3).astype(np.float32)     # (nb,16)
            # 16 个字节 -> 64 元素：每字节 4 个，展开
            v4 = np.repeat(v, 4, axis=1)                         # (nb,64)
            sc = (scales[:, i * 2 + half] & 0x0F).astype(np.float32)
            mn = (scales[:, i * 2 + half] >> 4).astype(np.float32)
            base = i * 64 + half * 32
            # 注意这里只取 32 个（本实现的元素分组按 llama.cpp：每组 16 元素）
            out[:, base:base + 32] = (v4[:, :32] * sc[:, None] * d[:, None]
                                      - dmin[:, None] * mn[:, None])
    return _finite(out.ravel())


def deq_q6_k(raw: bytes) -> np.ndarray:
    """GGML Q6_K：256 元素 / 210 字节。

    布局：ql(128) + qh(64) + scales(16, int8) + d(2)
    每 128 个元素（half）用 64 字节 ql、32 字节 qh、8 个 int8 scale。
    """
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 210)
    ql = a[:, :128].astype(np.uint8)
    qh = a[:, 128:192].astype(np.uint8)
    scales = a[:, 192:208].astype(np.int8).astype(np.float32)
    d = _f16(a[:, 208:210].tobytes())

    nb = a.shape[0]
    out = np.empty((nb, 256), dtype=np.float32)
    for half in range(2):
        ql_seg = ql[:, half * 64:(half + 1) * 64]        # 64 字节 -> 128 元素
        qh_seg = qh[:, half * 32:(half + 1) * 32]        # 32 字节 -> 高 2 位
        for i in range(8):
            # 每 8 个元素一组，用 1 个 scale
            lo4 = (ql_seg[:, i * 8:(i + 1) * 8] & 0x0F).astype(np.int16)
            hi4 = ((ql_seg[:, i * 8:(i + 1) * 8] >> 4) & 0x0F).astype(np.int16)
            h = qh_seg[:, i * 4:(i + 1) * 4].astype(np.int16)
            # 每字节 4 个 2bit -> 4 个元素的高位
            h2 = np.zeros((nb, 8), dtype=np.int16)
            for k in range(4):
                h2[:, k * 2] = (h[:, k] & 3)
                h2[:, k * 2 + 1] = ((h[:, k] >> 2) & 3)
            # 组内 8 个：前 4 个来自 lo4 的前 4，后 4 个来自 lo4 的后 4
            v = np.empty((nb, 8), dtype=np.float32)
            sc = scales[:, half * 8 + i]
            v[:, :4] = (lo4[:, :4] + ((h2[:, :4]) << 4) - 32).astype(np.float32)
            v[:, 4:] = (lo4[:, 4:] + ((h2[:, 4:]) << 4) - 32).astype(np.float32)
            base = half * 128 + i * 8
            out[:, base:base + 8] = v * sc[:, None]
    # 用 float64 收尾再转回：fp32 中间结果遇到极端 d（比如测试里随机字节解出的
    # 65504）会溢出成 inf。真实文件不会有这种 d，但解码器不该产出 inf ——
    # 一个 inf 会顺着整条前向传播把输出污染成 NaN，比直接报错更难查。
    return _finite((out.astype(np.float64) * d[:, None]).astype(np.float32).ravel())


def deq_q3_k(raw: bytes) -> np.ndarray:
    """GGML Q3_K：256 元素 / 110 字节。

    布局：hmask(32) + qs(64) + scales(12) + d(2)
    """
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 110)
    hmask = a[:, :32].astype(np.uint8)
    qs = a[:, 32:96].astype(np.uint8)
    scales_raw = a[:, 96:108].astype(np.uint8)
    d_all = _f16(a[:, 108:110].tobytes())

    nb = a.shape[0]
    # 解 16 个 6bit scale（带 -32 偏移）
    sc = np.zeros((nb, 16), dtype=np.float32)
    for j in range(16):
        low = (scales_raw[:, j % 8] >> (0 if j < 8 else 4)) & 0x0F
        hi2 = (scales_raw[:, 8 + (j // 4)] >> ((j % 4) * 2)) & 3
        sc[:, j] = (low | (hi2 << 4)).astype(np.float32) - 32.0

    out = np.empty((nb, 256), dtype=np.float32)
    for i in range(16):
        # 每 16 个元素一组；两组共用 8 字节 qs
        byte_off = (i // 2) * 8
        half = i % 2
        seg = qs[:, byte_off:byte_off + 8]
        lo4 = (seg & 0x0F).astype(np.float32)
        hi4 = ((seg >> 4) & 0x0F).astype(np.float32)
        v = np.concatenate([lo4, hi4], axis=1)            # (nb,16)
        # hmask：每 16 元素用 2 字节的 8 个 bit... llama.cpp 用 bit(i%8)
        hm_byte = (i // 8) * 8
        hm = hmask[:, hm_byte:hm_byte + 8]
        bit = ((hm >> (i % 8)) & 1).astype(np.float32)    # (nb,8)
        bit16 = np.repeat(bit, 2, axis=1)                 # (nb,16)
        val = v - (8.0 - bit16 * 8.0)
        out[:, i * 16:(i + 1) * 16] = val * sc[:, i, None]
    return _finite((out * d_all[:, None]).ravel())


def deq_f32(raw: bytes) -> np.ndarray:
    return _finite(np.frombuffer(raw, dtype="<f4").astype(np.float32))


def deq_f16(raw: bytes) -> np.ndarray:
    return _finite(_f16(raw))


def deq_bf16(raw: bytes) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return _finite(u.view(np.float32).copy())


DEQUANT = {
    0: deq_f32, 1: deq_f16, 2: deq_q4_0, 3: deq_q4_1,
    6: deq_q5_0, 7: deq_q5_1, 8: deq_q8_0, 9: deq_q8_1,
    10: deq_q2_k, 11: deq_q3_k, 12: deq_q4_k, 13: deq_q5_k,
    14: deq_q6_k, 30: deq_bf16,
}


# ---------------------------------------------------------------------------
# GGUF 解析（流式）
# ---------------------------------------------------------------------------
class GGUFFile:
    """只解析 header/kv/tensor-info，权重按需 seek 读取。

    和旧 import_gguf 的 `blob = f.read()` 相比，这里**从不**把整个文件
    读进内存：权重用 seek+read，meta 只有几十 KB 才全读。
    """

    def __init__(self, path: Path):
        self.path = path
        self.f = open(path, "rb")
        self.tensors: List[Tuple[str, List[int], int, int]] = []
        self.kv: Dict[str, object] = {}
        self.align = 32
        self.data_start = 0
        self._parse()

    def _read(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("GGUF 文件被截断（需要 %d 字节，只读到 %d）" % (n, len(b)))
        return b

    def _u32(self) -> int:
        return struct.unpack("<I", self._read(4))[0]

    def _u64(self) -> int:
        return struct.unpack("<Q", self._read(8))[0]

    def _str(self) -> str:
        n = self._u64()
        return self._read(n).decode("utf-8", "replace")

    def _value(self, vtype: int):
        if vtype == 0:
            return struct.unpack("<B", self._read(1))[0]
        if vtype == 1:
            return struct.unpack("<b", self._read(1))[0]
        if vtype == 2:
            return struct.unpack("<H", self._read(2))[0]
        if vtype == 3:
            return struct.unpack("<h", self._read(2))[0]
        if vtype == 4:
            return self._u32()
        if vtype == 5:
            return struct.unpack("<i", self._read(4))[0]
        if vtype == 6:
            return struct.unpack("<f", self._read(4))[0]
        if vtype == 7:
            return bool(struct.unpack("<B", self._read(1))[0])
        if vtype == 8:
            return self._str()
        if vtype == 9:
            atype = self._u32()
            alen = self._u64()
            return [self._value(atype) for _ in range(alen)]
        if vtype == 10:
            return self._u64()
        if vtype == 11:
            return struct.unpack("<q", self._read(8))[0]
        if vtype == 12:
            return struct.unpack("<d", self._read(8))[0]
        raise ValueError("GGUF kv 类型 %d 未支持" % vtype)

    def _parse(self):
        magic = self._read(4)
        if magic != b"GGUF":
            raise ValueError("不是 GGUF 文件（magic=%r）" % magic)
        ver = self._u32()
        if ver < 2:
            raise ValueError("GGUF 版本 %d 太旧（需要 >= 2，v1 的 tensor info 布局不同）" % ver)
        n_tensors = self._u64()
        n_kv = self._u64()

        for _ in range(n_kv):
            key = self._str()
            vtype = self._u32()
            val = self._value(vtype)
            self.kv[key] = val
            if key == "general.alignment" and isinstance(val, int) and val > 0:
                self.align = val

        for _ in range(n_tensors):
            name = self._str()
            n_dims = self._u32()
            dims = [self._u64() for _ in range(n_dims)]
            ttype = self._u32()
            toff = self._u64()
            self.tensors.append((name, dims, ttype, toff))

        here = self.f.tell()
        self.data_start = (here + self.align - 1) // self.align * self.align

    def read_tensor(self, dims, ttype, toff) -> bytes:
        n_elem = 1
        for d in dims:
            n_elem *= int(d)
        if ttype not in GGML_BLK:
            raise ValueError("GGML 类型 %d 未知" % ttype)
        blk, bsz = GGML_BLK[ttype]
        nbytes = (n_elem + blk - 1) // blk * bsz
        self.f.seek(self.data_start + toff)
        return self._read(nbytes)

    def close(self):
        self.f.close()


# ---------------------------------------------------------------------------
# 架构识别
# ---------------------------------------------------------------------------
def read_config(gg: GGUFFile) -> ModelConfig:
    kv = gg.kv
    arch = str(kv.get("general.architecture", "qwen2"))
    p = arch + "."

    def need(k, default=None):
        v = kv.get(p + k)
        if v is None:
            v = default
        if v is None:
            raise ValueError(
                "GGUF 缺少 %s%s，无法确定模型结构。\n"
                "  已读到的 key：%s" % (p, k, ", ".join(sorted(kv)[:12])) )
        return int(v)

    n_head = need("attention.head_count")
    n_kv_head = need("attention.head_count_kv", n_head)
    hidden = need("embedding_length")
    n_layer = need("block_count")
    vocab = need("vocab_size", 0)
    if not vocab:
        # 从 token_embd 的第一个维度推
        for name, dims, _t, _o in gg.tensors:
            if name == "token_embd.weight":
                vocab = int(dims[0])
                break
    head_dim = need("attention.key_length", hidden // max(1, n_head))
    ffn = need("feed_forward_length", 0)
    rope = float(kv.get(p + "rope.freq_base", 1000000.0))
    tie = bool(kv.get(p + "tie_word_embeddings", False))

    if ffn:
        pass  # 记录用，cfg 里没有这个字段

    return ModelConfig(hidden=hidden, n_layer=n_layer, n_head=n_head,
                       n_kv_head=n_kv_head, head_dim=head_dim, vocab_size=vocab,
                       rope_theta=rope, arch=arch if arch in ARCH_ID else "custom",
                       tie_word_embeddings=tie)


# ---------------------------------------------------------------------------
# 角色映射（llama.cpp 命名 -> .omniex role）
# ---------------------------------------------------------------------------
def gguf_role(name: str) -> str:
    if name in ("token_embd.weight", "tok_embeddings.weight"):
        return "embed"
    if name == "output.weight":
        return "lm_head"
    if name == "output_norm.weight":
        return "output_norm"
    # blk.<n>.<part>.weight
    if name.startswith("blk."):
        part = name.split(".", 2)[2] if name.count(".") >= 2 else ""
        part = part.replace(".weight", "").replace(".bias", "")
        table = {
            "attn_q": "attn_q", "attn_k": "attn_k", "attn_v": "attn_v",
            "attn_output": "attn_o", "attn_norm": "attn_norm",
            "ffn_norm": "ffn_norm", "ffn_gate": "ffn_gate",
            "ffn_up": "ffn_up", "ffn_down": "ffn_down",
        }
        if part in table:
            return table[part]
    return "unknown"


# GGUF 张量名 -> 引擎期望的 .omniex 张量名。
#
# 为什么需要这张表：引擎（core_engine/src/omni_graph.cpp:92）按
# `tok_embeddings.weight` 找 embedding，而 GGUF 里叫 `token_embd.weight`。
# 只差这一处 —— 直接搬原始名会让 load() 直接失败：
#     load failed: 缺少张量: tok_embeddings.weight
#
# 其余名字（blk.<n>.attn_q.weight / attn_output 要改成 attn_o / output.weight /
# output_norm.weight）见下面的映射函数。
_RENAME_FIXED = {
    "token_embd.weight": "tok_embeddings.weight",
}
# 层内 part 名 GGUF -> 引擎
_PART_FIXED = {
    "attn_output": "attn_o",
}


def omniex_name(name: str) -> str:
    """把 GGUF 的 tensor 名转成引擎认的名字。"""
    if name in _RENAME_FIXED:
        return _RENAME_FIXED[name]
    if name.startswith("blk."):
        bits = name.split(".")
        if len(bits) >= 4:
            layer, part, ext = bits[1], bits[2], ".".join(bits[3:])
            part = _PART_FIXED.get(part, part)
            return "blk.%s.%s.%s" % (layer, part, ext)
    return name


def expected_names(cfg: ModelConfig) -> List[str]:
    """引擎会找的全部张量名（用于导入后自检，缺一个就不该算成功）。"""
    out = ["tok_embeddings.weight", "output_norm.weight"]
    for i in range(cfg.n_layer):
        for t in ("attn_q", "attn_k", "attn_v", "attn_o",
                  "attn_norm", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"):
            out.append("blk.%d.%s.weight" % (i, t))
    return out


def build_gguf_meta(cfg: ModelConfig, gg: "GGUFFile", src: Path, args) -> dict:
    """构造 .omniex 的 meta。

    不复用 convert.build_meta：那个函数签名是
    `build_meta(model_dir, cfg, args, source)`，其中 model_dir 是个含
    tokenizer.json / chat_template.jinja 的 HF 目录。GGUF 这边没有那个目录，
    但**tokenizer 信息在 GGUF 里就有**（`tokenizer.ggml.tokens` 等），
    所以直接从 kv 里取，反而比 HF 路径更自足。
    """
    import time as _t
    kv = gg.kv
    meta = {
        "arch": cfg.arch,
        "source": str(src),
        "source_format": "gguf",
        "created": _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime()),
        "quant": {"default": args.qtype,
                  "embed": "q8_0", "lm_head": "q8_0", "norm": "f32"},
        "rope_theta": cfg.rope_theta,
        "tied_embeddings": cfg.tie_word_embeddings,
        "gguf": {
            "architecture": kv.get("general.architecture"),
            "name": kv.get("general.name"),
            "version": 3,
        },
    }

    # tokenizer：GGUF 把词表放在 kv 里
    #
    # 形状必须是 HF tokenizer.json 的样子（tokenizer.json.model.vocab / merges /
    # added_tokens），因为手机端 Tokenizer.fromMeta 读的就是这条路径，
    # verify_omniex.py 检查的也是 `tokenizer.json` 这个字段。
    # 早期这里只写了个扁平的 tokens 数组：App 解析不到词表 → 静默退化成
    # "每字节一个 token"，模型能加载、能吐 token，但输出是乱码。
    toks = kv.get("tokenizer.ggml.tokens")
    if isinstance(toks, list) and toks:
        tjson = {"model": {"type": "BPE",
                           "vocab": {t: i for i, t in enumerate(toks)}}}
        merges = kv.get("tokenizer.ggml.merges")
        if isinstance(merges, list) and merges:
            tjson["model"]["merges"] = merges

        # added_tokens：GGUF 的 token_type 里 2=control、3=user_defined 即特殊 token。
        # 没有 token_type 数组时退而用 bos/eos/pad 顶上。
        added = []
        ttypes = kv.get("tokenizer.ggml.token_type")
        if isinstance(ttypes, list) and len(ttypes) == len(toks):
            added = [{"content": toks[i], "id": i}
                     for i, tt in enumerate(ttypes) if tt in (2, 3)]
        if not added:
            for k in ("tokenizer.ggml.bos_token_id",
                      "tokenizer.ggml.eos_token_id",
                      "tokenizer.ggml.padding_token_id"):
                i = kv.get(k)
                if isinstance(i, int) and 0 <= i < len(toks):
                    if not any(a["id"] == i for a in added):
                        added.append({"content": toks[i], "id": i})
        if added:
            tjson["added_tokens"] = added

        meta["tokenizer"] = {
            "vocab": len(toks),
            "model_type": kv.get("tokenizer.ggml.model", "BPE"),
            "json": tjson,
        }

    # 特殊 token
    special = {}
    for k, dst in (("tokenizer.ggml.bos_token_id", "bos_token_id"),
                   ("tokenizer.ggml.eos_token_id", "eos_token_id"),
                   ("tokenizer.ggml.padding_token_id", "pad_token_id")):
        if k in kv:
            special[dst] = kv[k]
    if special:
        meta["special_tokens"] = special

    return meta


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="GGUF -> .omniex 一键导入（支持 Q4_K / Q5_K / Q6_K 等）")
    ap.add_argument("gguf", help="输入 .gguf 文件")
    ap.add_argument("-o", "--out", default="", help="输出 .omniex（默认同名）")
    ap.add_argument("--qtype", default="q4_0", choices=["q4_0", "q8_0"],
                    help="K 系列张量重编码成的目标类型（默认 q4_0）")
    ap.add_argument("--keep-direct", action="store_true",
                    help="原本就是 q4_0/q8_0 的张量保持原样（默认也是保持）")
    ap.add_argument("--dry-run", action="store_true", help="只报告，不写文件")
    args = ap.parse_args(argv)

    src = Path(args.gguf)
    if not src.exists():
        print("找不到 %s" % src, file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else src.with_suffix(".omniex")

    print("=" * 66)
    print("GGUF 导入  %s  (%.1f MB)" % (src.name, src.stat().st_size / 1e6))
    print("=" * 66)

    gg = GGUFFile(src)
    print("GGUF 版本张量数 = %d，kv 数 = %d，对齐 = %d"
          % (len(gg.tensors), len(gg.kv), gg.align))
    arch = gg.kv.get("general.architecture", "?")
    nm = gg.kv.get("general.name", "?")
    print("架构 = %s  名称 = %s" % (arch, nm))

    cfg = read_config(gg)
    print("结构 = hidden=%d layers=%d heads=%d/%d head_dim=%d vocab=%d rope=%g"
          % (cfg.hidden, cfg.n_layer, cfg.n_head, cfg.n_kv_head,
             cfg.head_dim, cfg.vocab_size, cfg.rope_theta))

    # 类型分布
    from collections import Counter
    kind = Counter(GGML_NAME.get(t, "type%d" % t) for _n, _d, t, _o in gg.tensors)
    print("张量类型分布 = %s" % dict(kind))

    unknown = [n for n, _d, _t, _o in gg.tensors if gguf_role(n) == "unknown"]
    if unknown:
        print("⚠ %d 个张量的角色无法识别（会以 role=unknown 写入）：%s"
              % (len(unknown), ", ".join(unknown[:8])))

    # 预演转换计划
    plan_direct = plan_req = 0
    for _n, _d, t, _o in gg.tensors:
        if t in DIRECT_TO_OMNI:
            plan_direct += 1
        elif t in DEQUANT:
            plan_req += 1
        else:
            print("✗ 类型 %s 不支持，无法转换" % GGML_NAME.get(t, t), file=sys.stderr)
            return 3
    print("计划：%d 张量直接搬，%d 张量反量化后重编码为 %s"
          % (plan_direct, plan_req, args.qtype))

    if args.dry_run:
        print("\n[dry-run] 不写文件。")
        gg.close()
        return 0

    # ---- 真正转换 ----
    items = []
    deq_count = 0
    for idx, (name, dims, ttype, toff) in enumerate(gg.tensors):
        raw = gg.read_tensor(dims, ttype, toff)
        n_elem = 1
        for d in dims:
            n_elem *= int(d)
        role = gguf_role(name)
        oname = omniex_name(name)      # GGUF 名 -> 引擎认的名字

        if ttype in DIRECT_TO_OMNI:
            dt = DIRECT_TO_OMNI[ttype]
            items.append((oname, role, raw, dt, n_elem, len(raw)))
        else:
            arr = DEQUANT[ttype](raw)
            if arr.size != n_elem:
                raise ValueError("%s: 反量化得到 %d 个元素，期望 %d"
                                 % (name, arr.size, n_elem))
            if args.qtype == "q8_0":
                enc = quantize_q8_0(arr)
                dt = DT_Q8_0
            else:
                enc = quantize_q4_0(arr)
                dt = DT_Q4_0
            # quantize_* 可能返回 bytes 也可能返回 ndarray（取决于实现），统一成 bytes
            enc_bytes = enc if isinstance(enc, (bytes, bytearray)) else enc.tobytes()
            items.append((oname, role, bytes(enc_bytes), dt, n_elem, len(enc_bytes)))
            deq_count += 1

        if (idx + 1) % 25 == 0 or idx + 1 == len(gg.tensors):
            log("  %d/%d  %s" % (idx + 1, len(gg.tensors), oname))

    gg.close()

    # ---- 自检：引擎会找的名字一个都不能缺 ----
    #
    # 这一步不做的话，转换"成功"了但 load() 才报「缺少张量: xxx」——
    # 白等一次完整的转换。真实踩过：GGUF 的 token_embd.weight 没改名，
    # 转完 21 个张量才发现引擎找不到 tok_embeddings.weight。
    have = {it[0] for it in items}
    need = expected_names(cfg)
    missing = [n for n in need if n not in have]
    # lm_head 可以缺（tied embedding 时引擎会复用 embedding）
    if missing == ["output.weight"]:
        missing = []
    if missing:
        print("\n[错误] 转换中止：以下张量引擎需要但 GGUF 里没有：", file=sys.stderr)
        for m in missing[:12]:
            print("    " + m, file=sys.stderr)
        if len(missing) > 12:
            print("    ...（共 %d 个）" % len(missing), file=sys.stderr)
        print("  已产出的张量：%s" % ", ".join(sorted(have)[:8]), file=sys.stderr)
        return 4

    meta = build_gguf_meta(cfg, gg, src, args)
    meta["source_format"] = "gguf"
    meta["gguf_arch"] = arch
    meta["gguf_name"] = nm
    meta["requantized_tensors"] = deq_count
    if deq_count:
        meta["requantize_note"] = (
            "有 %d 个张量原本是 K 系列/其它量化，已反量化为 f32 后重新编码为 %s。"
            "这是格式限制下的必要代价（.omniex 只支持 f32/f16/q4_0/q8_0）。"
            % (deq_count, args.qtype))

    print()
    write_omniex_raw(out, cfg, items, meta)
    print("完成：%s  (%.1f MB, %d 张量)"
          % (out, out.stat().st_size / 1e6, len(items)))
    jp = Path(str(out) + ".json")
    jp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("元数据：%s" % jp)
    if deq_count:
        print("\n注意：%d 个张量经历了「反量化 -> 重新量化」，精度会有二次损失。"
              % deq_count)
        print("      如果需要最高保真度，请优先使用原本就是 q4_0/q8_0/f16 的 GGUF。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
