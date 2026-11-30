#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
.omniex 校验器（独立实现，不 import convert.py —— 故意用两份代码交叉验证格式）。

检查项
------
1. magic / version / flags
2. META 偏移与 JSON 可解析
3. 目录条目：offset 64 对齐、nbytes 与 dtype/n_elem 自洽、不越界、不重叠
4. role / dtype 取值合法
5. （可选）payload sha256 与 META 中记录一致
6. （可选）反量化一个张量，打印统计量，肉眼判断有没有 NaN / 全零 / scale 异常

用法
----
python converter/verify_omniex.py ./models/tiny.omniex
python converter/verify_omniex.py ./models/tiny.omniex --tensor blk.0.attn_q.weight
python converter/verify_omniex.py ./models/tiny.omniex --check-sha
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

HEADER_SIZE = 256
ENTRY_SIZE = 64
ALIGN = 64
DT_F32, DT_F16, DT_Q4_0, DT_Q8_0 = 0, 1, 2, 3
DTYPE_NAME = {DT_F32: "f32", DT_F16: "f16", DT_Q4_0: "q4_0", DT_Q8_0: "q8_0"}
ROLE_NAME = {0: "unknown", 1: "embed", 2: "lm_head", 3: "attn_q", 4: "attn_k", 5: "attn_v",
             6: "attn_o", 7: "attn_norm", 8: "ffn_norm", 9: "ffn_gate", 10: "ffn_up",
             11: "ffn_down", 12: "output_norm"}
Q4_DT = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
Q8_DT = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
SIZE_TABLE = {DT_F32: (1, 4), DT_F16: (1, 2), DT_Q4_0: (32, 18), DT_Q8_0: (32, 34)}


def parse(path: Path):
    blob = path.read_bytes()
    if len(blob) < HEADER_SIZE:
        raise SystemExit("文件太小，不是 .omniex")
    magic = blob[:8]
    if magic != b"OMNIEX\x00\x01":
        raise SystemExit("magic 不匹配：%r（期望 b'OMNIEX\\x00\\x01'）" % magic)
    (version, flags, arch_id, n_layer) = struct.unpack_from("<IIII", blob, 8)
    if version != 1:
        raise SystemExit("不支持的 version=%d（本工具只认 v1）" % version)
    (n_head, n_kv_head, head_dim, hidden) = struct.unpack_from("<IIII", blob, 24)
    (n_tensors, _res) = struct.unpack_from("<II", blob, 40)
    (meta_len, meta_off, data_off) = struct.unpack_from("<QQQ", blob, 48)
    (rope_theta, vocab) = struct.unpack_from("<fI", blob, 72)
    if meta_off + meta_len > len(blob):
        raise SystemExit("META 越界（meta_len=%d 超出文件）" % meta_len)
    if data_off % ALIGN != 0:
        raise SystemExit("data_offset=%d 未 %d 字节对齐" % (data_off, ALIGN))
    if data_off > len(blob):
        raise SystemExit("data_offset 超出文件")
    meta = json.loads(blob[meta_off:meta_off + meta_len].decode("utf-8"))
    entries = []
    dir_off = HEADER_SIZE + meta_len
    if dir_off + n_tensors * ENTRY_SIZE > len(blob):
        raise SystemExit("张量目录越界（n_tensors=%d）" % n_tensors)
    for i in range(n_tensors):
        raw = blob[dir_off + i * ENTRY_SIZE: dir_off + (i + 1) * ENTRY_SIZE]
        name, dtype, role, n_elem, off, nbytes, gsize, _ = struct.unpack("<28sIIQQQHH", raw)
        name = name.rstrip(b"\x00").decode("utf-8")
        # 严格校验放在 parse 里：任何消费方（校验器 / 训练脚本 / 未来工具）都会因此失败，
        # 而不是等着某个越界访问在别处炸。
        if dtype not in SIZE_TABLE:
            raise SystemExit("%s: 未知 dtype=%d" % (name, dtype))
        blk, bsz = SIZE_TABLE[dtype]
        expect = (n_elem + blk - 1) // blk * bsz
        if nbytes != expect:
            raise SystemExit("%s: nbytes=%d 与 dtype/n_elem 期望值 %d 不符" % (name, nbytes, expect))
        if off % ALIGN:
            raise SystemExit("%s: offset=%d 未 %d 对齐" % (name, off, ALIGN))
        if off + nbytes > len(blob):
            raise SystemExit("%s: payload 越界（%d+%d > %d）" % (name, off, nbytes, len(blob)))
        entries.append(dict(name=name, dtype=dtype, role=role, n_elem=n_elem,
                            offset=off, nbytes=nbytes, group_size=gsize))
    return dict(blob=blob, version=version, flags=flags, arch_id=arch_id, n_layer=n_layer,
                n_head=n_head, n_kv_head=n_kv_head, head_dim=head_dim, hidden=hidden,
                n_tensors=n_tensors, meta=meta, data_offset=data_off, entries=entries)


def fmt(n: int) -> str:
    return "%.2f MB" % (n / 1e6)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--tensor", default=None)
    ap.add_argument("--check-sha", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    path = Path(args.path)
    info = parse(path)
    errors = []

    if info["version"] != 1:
        errors.append("version=%d（本工具只认 v1）" % info["version"])
    if info["data_offset"] % ALIGN:
        errors.append("data_offset 未 %d 对齐" % ALIGN)

    total = 0
    spans = []
    for e in info["entries"]:
        if e["dtype"] not in SIZE_TABLE:
            errors.append("%s: 未知 dtype %d" % (e["name"], e["dtype"]))
            continue
        blk, bsz = SIZE_TABLE[e["dtype"]]
        expect = (e["n_elem"] + blk - 1) // blk * bsz
        if e["nbytes"] != expect:
            errors.append("%s: nbytes=%d 与期望 %d 不符" % (e["name"], e["nbytes"], expect))
        if e["offset"] % ALIGN:
            errors.append("%s: offset 未 %d 对齐" % (e["name"], ALIGN))
        if e["offset"] + e["nbytes"] > len(info["blob"]):
            errors.append("%s: 越界" % e["name"])
        if e["role"] not in ROLE_NAME:
            errors.append("%s: 未知 role %d" % (e["name"], e["role"]))
        total += e["nbytes"]
        spans.append((e["offset"], e["offset"] + e["nbytes"], e["name"]))

    spans.sort()
    for a, b in zip(spans, spans[1:]):
        if a[1] > b[0]:
            errors.append("张量重叠：%s 与 %s" % (a[2], b[2]))

    if args.check_sha:
        expect = info["meta"].get("payload_sha256")
        if expect:
            h = hashlib.sha256()
            for e in info["entries"]:
                h.update(info["blob"][e["offset"]:e["offset"] + e["nbytes"]])
            if h.hexdigest() != expect:
                errors.append("payload sha256 不匹配（文件被改过或写入中断）")

    summary = {
        "file": str(path),
        "size": len(info["blob"]),
        "version": info["version"],
        "flags": bin(info["flags"]),
        "arch_id": info["arch_id"],
        "layers": info["n_layer"],
        "heads": "%d/%d" % (info["n_head"], info["n_kv_head"]),
        "hidden": info["hidden"],
        "vocab": info["meta"].get("tokenizer", {}).get("vocab"),
        "tensors": info["n_tensors"],
        "payload_bytes": total,
        "payload_ratio": round(total / len(info["blob"]), 4),
        "quant": info["meta"].get("quant"),
        "errors": errors,
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print("== .omniex 校验 ==")
        for k, v in summary.items():
            if k == "errors":
                continue
            print("  %-14s %s" % (k, v))
        print()
        print("  %-26s %-6s %-11s %10s %10s" % ("tensor", "dtype", "role", "n_elem", "nbytes"))
        for e in info["entries"][:16]:
            print("  %-26s %-6s %-11s %10d %10d" % (
                e["name"], DTYPE_NAME.get(e["dtype"], "?"),
                ROLE_NAME.get(e["role"], "?"), e["n_elem"], e["nbytes"]))
        if info["n_tensors"] > 16:
            print("  ... 其余 %d 个张量省略" % (info["n_tensors"] - 16))

    if args.tensor:
        target = next((e for e in info["entries"] if e["name"] == args.tensor), None)
        if not target:
            errors.append("找不到张量 %s" % args.tensor)
        else:
            raw = info["blob"][target["offset"]:target["offset"] + target["nbytes"]]
            n = target["n_elem"]
            if target["dtype"] == DT_Q4_0:
                b = np.frombuffer(raw, dtype=Q4_DT)
                d = b["d"].astype(np.float32)
                qs = b["qs"].astype(np.int16)
                w = np.concatenate([(qs & 15) - 8, ((qs >> 4) & 15) - 8], axis=1)
                w = (w * d[:, None]).reshape(-1)[:n]
            elif target["dtype"] == DT_Q8_0:
                b = np.frombuffer(raw, dtype=Q8_DT)
                w = (b["qs"].astype(np.float32) * b["d"].astype(np.float32)[:, None]).reshape(-1)[:n]
            elif target["dtype"] == DT_F16:
                w = np.frombuffer(raw, dtype="<f2").astype(np.float32)[:n]
            else:
                w = np.frombuffer(raw, dtype="<f4").astype(np.float32)[:n]
            print()
            print("  张量 %s: shape=(%d,) mean=%.5f std=%.5f min=%.5f max=%.5f nan=%d" % (
                target["name"], n, float(np.mean(w)), float(np.std(w)),
                float(np.min(w)), float(np.max(w)), int(np.isnan(w).sum())))
            if target["nbytes"] > 0 and target["dtype"] in (DT_Q4_0, DT_Q8_0):
                dq = np.diff(np.sort(w))
                print("  量化步长估计: min_gap=%.6f (越小越细腻)" % float(dq.min()))

    if errors:
        print()
        print("  [FAIL] %d 个问题：" % len(errors))
        for e in errors[:20]:
            print("    - " + e)
        return 1
    print()
    print("  [OK] 文件结构合法")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
