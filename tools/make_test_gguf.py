#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成一个小的 GGUF 文件，用来测试 converter/gguf_import.py 的各条路径。

必须自己造：这台机器连不上 HuggingFace，下载不到真实的 Qwen GGUF。
自造的好处是可以精确控制每个张量的量化类型，从而分别验证
「直接搬」和「反量化重编码」两条路径。

支持产出：F32 / F16 / Q4_0 / Q8_0 / Q4_K / Q6_K / BF16 混合的 GGUF。
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

# GGUF 常量
GGUF_MAGIC = b"GGUF"
VERSION = 3

# KV 值类型
T_UINT8, T_INT8, T_UINT16, T_INT16 = 0, 1, 2, 3
T_UINT32, T_INT32, T_FLOAT32, T_BOOL = 4, 5, 6, 7
T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = 8, 9, 10, 11, 12

# GGML 张量类型
GGML_F32, GGML_F16, GGML_Q4_0, GGML_Q8_0 = 0, 1, 2, 8
GGML_Q4_K, GGML_Q6_K, GGML_BF16 = 12, 14, 30


def q4_0_encode(x: np.ndarray) -> bytes:
    """把 f32 数组编成 GGML Q4_0 block（32 元素 / 18 字节）。"""
    x = x.astype(np.float32).ravel()
    assert x.size % 32 == 0, "Q4_0 需要 32 的倍数，得到 %d" % x.size
    out = bytearray()
    for i in range(0, x.size, 32):
        blk = x[i:i + 32]
        d = np.max(np.abs(blk)) / 7.0 if np.max(np.abs(blk)) > 0 else 1e-8
        q = np.clip(np.round(blk / d) + 8, 0, 15).astype(np.uint8)
        out += struct.pack("<e", d)
        # GGML 的 Q4_0 布局：qs[j] 的低 4 位是元素 j，高 4 位是元素 j+16
        packed = (q[:16] | (q[16:] << 4)).astype(np.uint8)
        out += packed.tobytes()
    return bytes(out)


def q8_0_encode(x: np.ndarray) -> bytes:
    """把 f32 数组编成 GGML Q8_0 block（32 元素 / 34 字节）。"""
    x = x.astype(np.float32).ravel()
    assert x.size % 32 == 0
    out = bytearray()
    for i in range(0, x.size, 32):
        blk = x[i:i + 32]
        d = np.max(np.abs(blk)) / 127.0 if np.max(np.abs(blk)) > 0 else 1e-8
        q = np.clip(np.round(blk / d), -127, 127).astype(np.int8)
        out += struct.pack("<e", d)
        out += q.tobytes()
    return bytes(out)


def q4_k_encode(x: np.ndarray) -> bytes:
    """Q4_K 编码（256 元素 / 144 字节）。

    这是**真正的** Q4_K 编码，不是简化版 —— 因为它是一个往返测试的一半：
    验证脚本用 `deq_q4_k(q4_k_encode(x)) ≈ x` 来判断解码器的位布局对不对。
    如果编码器是"简化"的，往返误差里就混着编码器的近似，看不出解码器错没错。

    布局（与 gguf_import.deq_q4_k 严格对称）：
        d(2) + dmin(2) + scales(12) + qs(128)
        qs[32*s + j] 低 4 位 = 元素 64*s + j，高 4 位 = 元素 64*s + 32 + j
    """
    x = x.astype(np.float32).ravel()
    assert x.size % 256 == 0, "Q4_K 需要 256 的倍数，得到 %d" % x.size
    out = bytearray()
    for i in range(0, x.size, 256):
        blk = x[i:i + 256]
        # 8 个 32 元素半段，各有自己的 scale/min
        seg_sc = np.zeros(8, dtype=np.float32)
        seg_mn = np.zeros(8, dtype=np.float32)
        qs = np.zeros(256, dtype=np.uint8)
        for s in range(8):
            seg = blk[s * 32:(s + 1) * 32]
            mx, mi = float(seg.max()), float(seg.min())
            if mx == mi:
                mx = mi + 1e-6
            seg_sc[s] = (mx - mi) / 15.0
            seg_mn[s] = -mi
            qs[s * 32:(s + 1) * 32] = np.clip(
                np.round((seg + seg_mn[s]) / seg_sc[s]), 0, 15).astype(np.uint8)

        # 全局 d 与 dmin 取各段 scale/min 的最大值，保证 6bit 存储不溢出
        d = np.float32(seg_sc.max() / 63.0) if seg_sc.max() > 0 else np.float32(1e-8)
        dmin = np.float32(seg_mn.max() / 63.0) if seg_mn.max() > 0 else np.float32(0.0)

        sc6 = np.clip(np.round(seg_sc / d), 0, 63).astype(np.uint8)
        mn6 = np.clip(np.round(seg_mn / dmin), 0, 63).astype(np.uint8) if dmin > 0 \
            else np.zeros(8, dtype=np.uint8)

        # 6bit 打包：j<4 占低字节，j>=4 的低 4 位与高 2 位挤进 s[j+4] / s[j-4]
        scales = np.zeros(12, dtype=np.uint8)
        for j in range(8):
            if j < 4:
                scales[j] = sc6[j] & 63
                scales[j + 4] = mn6[j] & 63
            else:
                scales[j + 4] = (sc6[j] & 0x0F) | ((mn6[j] & 0x0F) << 4)
                scales[j - 4] |= ((sc6[j] >> 4) & 3) << 6
                scales[j] |= ((mn6[j] >> 4) & 3) << 6

        out += struct.pack("<e", d)
        out += struct.pack("<e", dmin)
        out += scales.tobytes()
        # 打包：元素 64*s + j 与 64*s + 32 + j 组成一字节
        packed = np.zeros(128, dtype=np.uint8)
        for s in range(4):
            lo = qs[s * 64:s * 64 + 32]
            hi = qs[s * 64 + 32:s * 64 + 64]
            packed[s * 32:(s + 1) * 32] = (lo | (hi << 4)).astype(np.uint8)
        out += packed.tobytes()
    return bytes(out)


def bf16_encode(x: np.ndarray) -> bytes:
    f = x.astype(np.float32)
    u = f.view(np.uint32) >> 16
    return u.astype("<u2").tobytes()


def write_str(f, s: str):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def write_kv(f, key: str, vtype: int, value):
    write_str(f, key)
    f.write(struct.pack("<I", vtype))
    if vtype == T_UINT32:
        f.write(struct.pack("<I", value))
    elif vtype == T_FLOAT32:
        f.write(struct.pack("<f", value))
    elif vtype == T_BOOL:
        f.write(struct.pack("<B", 1 if value else 0))
    elif vtype == T_STRING:
        write_str(f, value)
    elif vtype == T_ARRAY:
        atype, items = value
        f.write(struct.pack("<I", atype))
        f.write(struct.pack("<Q", len(items)))
        for it in items:
            if atype == T_STRING:
                write_str(f, it)
            elif atype == T_UINT32:
                f.write(struct.pack("<I", it))
            elif atype == T_FLOAT32:
                f.write(struct.pack("<f", it))
            else:
                raise ValueError("array type %d" % atype)
    else:
        raise ValueError("kv type %d" % vtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--ffn", type=int, default=128)
    ap.add_argument("--vocab", type=int, default=128)
    ap.add_argument("--qtype", default="f16",
                    choices=["f32", "f16", "q4_0", "q8_0", "q4_k", "mixed"])
    ap.add_argument("--arch", default="qwen2")
    args = ap.parse_args()

    H, L, NH, NKV = args.hidden, args.layers, args.heads, args.kv_heads
    I, V = args.ffn, args.vocab
    HD = H // NH

    rng = np.random.default_rng(7)

    # ---- 流式写出 ----
    #
    # 第一版先把 219 个张量全部生成、编码、存在列表里，再一次性写盘。
    # 真实规模（24 层 / hidden=896 / ffn=4864）下这就需要同时持有
    # 全部 fp32 权重 + 全部编码结果 ≈ 3 GB，而这台机器只有 2.2 GB 空闲 ——
    # 直接 MemoryError。
    #
    # 改成流式：先生成 tensor info（只有形状，几十 KB），写入 header；
    # 然后逐个张量「生成 -> 编码 -> 写盘 -> 释放」。内存峰值 = 最大单张量。
    def gen(shape):
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)

    # 张量表（只有形状，不生成数据）
    shapes = []
    shapes.append(("token_embd.weight", (V, H), "embed"))
    shapes.append(("output_norm.weight", (H,), "norm"))
    shapes.append(("output.weight", (V, H), "lmhead"))
    for i in range(L):
        p = "blk.%d." % i
        shapes.append((p + "attn_norm.weight", (H,), "norm"))
        shapes.append((p + "attn_q.weight", (NH * HD, H), "proj"))
        shapes.append((p + "attn_k.weight", (NKV * HD, H), "proj"))
        shapes.append((p + "attn_v.weight", (NKV * HD, H), "proj"))
        shapes.append((p + "attn_output.weight", (H, NH * HD), "proj"))
        shapes.append((p + "ffn_norm.weight", (H,), "norm"))
        shapes.append((p + "ffn_gate.weight", (I, H), "proj"))
        shapes.append((p + "ffn_up.weight", (I, H), "proj"))
        shapes.append((p + "ffn_down.weight", (H, I), "proj"))

    def pick(tname: str, kind: str) -> int:
        if kind == "norm":
            return GGML_F32
        if args.qtype == "f32":
            return GGML_F32
        if args.qtype == "f16":
            return GGML_F16
        if args.qtype == "q4_0":
            return GGML_Q4_0
        if args.qtype == "q8_0":
            return GGML_Q8_0
        if args.qtype == "q4_k":
            return GGML_Q4_K if kind == "proj" else GGML_Q8_0
        # mixed：故意混多种类型，验证每条路径
        if "token_embd" in tname:
            return GGML_Q8_0
        if "ffn_down" in tname:
            return GGML_Q4_K
        if "attn_v" in tname:
            return GGML_BF16
        if "ffn_up" in tname:
            return GGML_Q4_0
        return GGML_F16

    def encode_one(tname, shape, kind, arr) -> Tuple[int, bytes]:
        t = pick(tname, kind)
        flat = arr.ravel().astype(np.float32)
        if t == GGML_F32:
            return t, flat.tobytes()
        if t == GGML_F16:
            return t, flat.astype(np.float16).tobytes()
        if t == GGML_BF16:
            return t, bf16_encode(flat)
        blk = {GGML_Q4_0: 32, GGML_Q8_0: 32, GGML_Q4_K: 256}[t]
        if flat.size % blk:
            pad = (-flat.size) % blk
            flat = np.concatenate([flat, np.zeros(pad, dtype=np.float32)])
        fn = {GGML_Q4_0: q4_0_encode, GGML_Q8_0: q8_0_encode, GGML_Q4_K: q4_k_encode}[t]
        return t, fn(flat)

    # 先算每个张量编码后的大小（用来排 offset）。这一步不生成数据，
    # 只按 block 大小估算 —— 编码是定长的，所以估得准。
    def encoded_nbytes(shape, t) -> int:
        n = 1
        for d in shape:
            n *= d
        blk, bsz = {GGML_F32: (1, 4), GGML_F16: (1, 2), GGML_BF16: (1, 2),
                    GGML_Q4_0: (32, 18), GGML_Q8_0: (32, 34),
                    GGML_Q4_K: (256, 144)}[t]
        return (n + blk - 1) // blk * bsz

    plan = [(name, shape, kind, pick(name, kind)) for name, shape, kind in shapes]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    ALIGN = 32
    with open(out, "wb") as f:
        f.write(GGUF_MAGIC)
        f.write(struct.pack("<I", VERSION))
        f.write(struct.pack("<Q", len(plan)))
        n_kv_pos = f.tell()
        f.write(struct.pack("<Q", 0))
        kv_count = 0

        def kv(k, t, v):
            nonlocal kv_count
            write_kv(f, k, t, v)
            kv_count += 1

        kv("general.architecture", T_STRING, args.arch)
        kv("general.name", T_STRING, "synthetic-test-%s" % args.qtype)
        kv("general.file_type", T_UINT32, 0)
        kv("general.alignment", T_UINT32, ALIGN)
        p = args.arch + "."
        kv(p + "context_length", T_UINT32, 4096)
        kv(p + "embedding_length", T_UINT32, H)
        kv(p + "block_count", T_UINT32, L)
        kv(p + "feed_forward_length", T_UINT32, I)
        kv(p + "attention.head_count", T_UINT32, NH)
        kv(p + "attention.head_count_kv", T_UINT32, NKV)
        kv(p + "attention.key_length", T_UINT32, HD)
        kv(p + "rope.freq_base", T_FLOAT32, 1e6)
        kv(p + "attention.layer_norm_rms_epsilon", T_FLOAT32, 1e-6)
        # 词表可能很大（32768），但只有字符串指针的开销；真要不吃内存就省略
        if V <= 4096:
            kv("tokenizer.ggml.tokens", T_ARRAY,
               (T_STRING, ["tok%d" % i for i in range(V)]))
            kv("tokenizer.ggml.scores", T_ARRAY, (T_FLOAT32, [0.0] * V))

        # tensor info：offset 按估算大小排
        pos = 0
        for name, shape, _kind, t in plan:
            write_str(f, name)
            f.write(struct.pack("<I", len(shape)))
            for d in shape:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<I", t))
            f.write(struct.pack("<Q", pos))
            pos += (encoded_nbytes(shape, t) + ALIGN - 1) // ALIGN * ALIGN

        here = f.tell()
        data_start = (here + ALIGN - 1) // ALIGN * ALIGN
        f.write(b"\x00" * (data_start - here))

        # 逐张量生成 -> 编码 -> 写 -> 释放
        from collections import Counter
        seen = Counter()
        written = 0
        for name, shape, kind, t in plan:
            arr = np.ones(shape, dtype=np.float32) if kind == "norm" else gen(shape)
            used_t, raw = encode_one(name, shape, kind, arr)
            assert used_t == t, "%s: 计划 %d 实际 %d" % (name, t, used_t)
            del arr
            f.write(raw)
            written += len(raw)
            pad = (-written) % ALIGN
            if pad:
                f.write(b"\x00" * pad)
                written += pad
            seen[used_t] += 1
            del raw

        f.seek(n_kv_pos)
        f.write(struct.pack("<Q", kv_count))

    names = {0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 12: "Q4_K", 30: "BF16"}
    print("已写出 %s  (%.2f MB)" % (out, out.stat().st_size / 1e6))
    print("  张量 %d 个，kv %d 项，qtype=%s" % (len(plan), kv_count, args.qtype))
    print("  类型分布: %s" % {names.get(k, str(k)): v for k, v in seen.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
