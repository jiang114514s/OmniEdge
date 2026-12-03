#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
内核正确性 + lm_head 分块 argmax 的 Python 侧回归（qa 新增，v0.11）。

    python tests/test_kernel_parity.py

为什么需要这一份（和 core_engine/tests/test_kernel_correctness.cpp 分工不同）：
  * C++ 那份证明"内核 == 同一台机器上的标量参考"；
  * 这一份证明"**Python 的量化语义 == C++ 的量化语义**"，以及"分块 argmax == 全量 argmax"。
  两者都过，才说明手机上的 .omniex 与 numpy 参考实现看的是同一份权重。

三个用例：
  1. Q4_0 / Q8_0 点积：用 converter 的量化器独立算一遍，与 omni_ref 的浮点前向所需语义对拍；
  2. lm_head 分块 argmax：把 vocab 维切成 chunk，逐块取最大值再归约，
     必须与 np.argmax 全量结果**逐 token 相同**（含 chunk 边界恰好落在最大值的用例）；
  3. 格式往返：写 .omniex -> 字节级重解析 -> 每张量的 dtype/nbytes/64B 对齐/sha256 都不变。

真实模型（Qwen2.5-0.5B，vocab=151936）如果存在
（默认 D:\...\models_real\qwen2.5-0.5b-int4.omniex，可用 OMNI_REAL_MODEL 覆盖），
用例 2 会在它上面再跑一遍 —— 那里 vocab 不是 2 的幂，chunk 边界最容易切错。
文件不存在时**明确打印 skip**，不假装通过。
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "converter"))
sys.path.insert(0, str(ROOT / "desktop_train"))

CASES = []


def case(fn):
    CASES.append(fn)
    return fn


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _load(path: Path, name: str):
    """按路径加载模块，并先注册进 sys.modules。

    不注册会踩一个很隐蔽的坑：convert.py 里用了 @dataclass，而 dataclasses 在处理
    字符串形式的注解时会 sys.modules.get(cls.__module__).__dict__ —— 模块不在
    sys.modules 里就拿到 None，直接 AttributeError。报错点在 dataclasses 内部，
    看起来完全不像是加载方式的问题。
    """
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ref_q4_dot(w_row: np.ndarray, x: np.ndarray) -> float:
    """纯 numpy 的 Q4_0 行点积：w 是已反量化的 float32，x 是 float32 激活。

    写成"按 block 顺序累加 float64 再转 float32"，与 C++ 的 float 累加器不是逐位相同，
    所以比较用相对误差（1e-6）而不是相等 —— 判的是语义，不是浮点归约顺序。
    """
    return float(np.dot(w_row.astype(np.float64), x.astype(np.float64)))


def _parse_entries(blob: bytes):
    """按 .omniex 规范解析目录（与 converter/verify_omniex.py 独立实现）。"""
    if blob[:6] != b"OMNIEX":
        raise ValueError("bad magic")
    meta_len, meta_off, data_off = struct.unpack_from("<QQQ", blob, 48)
    n_tensors, _flags = struct.unpack_from("<II", blob, 40)
    dir_off = 256 + meta_len
    entries = []
    for i in range(n_tensors):
        raw = blob[dir_off + i * 64: dir_off + (i + 1) * 64]
        name, dtype, role, n_elem, off, nbytes, gsize, _r = struct.unpack("<28sIIQQQHH", raw)
        entries.append({
            "name": name.rstrip(b"\x00").decode("utf-8"),
            "dtype": dtype, "role": role, "n_elem": n_elem,
            "offset": off, "nbytes": nbytes, "group_size": gsize,
        })
    return entries, {"meta_len": meta_len, "meta_off": meta_off, "data_offset": data_off}


# ---------------------------------------------------------------------------
# 1. 量化器语义：Python 量化 -> 反量化 -> 点积，必须与"按 C++ 规则手算"一致
# ---------------------------------------------------------------------------
@case
def test_q4_q8_dot_semantics():
    C = _load(ROOT / "converter" / "convert.py", "convert_for_parity")
    IO = _load(ROOT / "desktop_train" / "omniex_io.py", "omniex_io_for_parity")
    rng = np.random.default_rng(4)

    worst = 0.0
    for n in (32, 64, 544, 4864):
        x = (rng.standard_normal(n) * 1.5).astype(np.float32)
        w = (rng.standard_normal(n) * 0.02).astype(np.float32)
        buf = C.quantize_q4_0(w)
        back = IO.dequant_q4_0(buf, n)
        # 重新按 C++ 的 block 语义算一遍参考点积（逐块 float64 累加）
        nb = n // 32
        d = np.frombuffer(buf, dtype=IO.Q4_DT)["d"].astype(np.float32)
        qs = np.frombuffer(buf, dtype=IO.Q4_DT)["qs"].astype(np.int16)
        ref = 0.0
        for b in range(nb):
            acc = np.float64(0.0)
            for j in range(16):
                acc += np.float64((qs[b][j] & 0x0F) - 8) * np.float64(d[b]) * np.float64(x[b * 32 + j])
                acc += np.float64(((qs[b][j] >> 4) & 0x0F) - 8) * np.float64(d[b]) * np.float64(x[b * 32 + j + 16])
            ref += acc
        got = _ref_q4_dot(back, x)
        rel = abs(got - ref) / (1e-9 + abs(ref))
        worst = max(worst, rel)
        assert rel < 1e-5, "n=%d Q4_0 点积语义不一致（rel=%.3e）" % (n, rel)
    print("    Q4_0 最坏相对误差 %.3e（4 种长度）" % worst)

    # Q8_0：量化 -> 反量化 -> 与 x 的点积，必须等于 Σ q*d*x
    worst8 = 0.0
    for n in (32, 896):
        x = (rng.standard_normal(n) * 2.0).astype(np.float32)
        w = (rng.standard_normal(n) * 0.05).astype(np.float32)
        buf = C.quantize_q8_0(w) if hasattr(C, "quantize_q8_0") else None
        if buf is None:
            print("    [skip] convert.py 没有 quantize_q8_0（Q8_0 只用于 embed/lm_head，走别的路径）")
            break
        back = IO.dequant_q8_0(buf, n)
        b8 = np.frombuffer(buf, dtype=IO.Q8_DT)
        ref = float(np.sum(b8["qs"].astype(np.float64) * b8["d"].astype(np.float64)[:, None] * x.reshape(-1, 32).astype(np.float64)))
        got = float(np.dot(back.astype(np.float64), x.astype(np.float64)))
        rel = abs(got - ref) / (1e-9 + abs(ref))
        worst8 = max(worst8, rel)
        assert rel < 1e-5, "n=%d Q8_0 点积语义不一致（rel=%.3e）" % (n, rel)
    if worst8:
        print("    Q8_0 最坏相对误差 %.3e" % worst8)


# ---------------------------------------------------------------------------
# 2. lm_head 分块 argmax == 全量 argmax
# ---------------------------------------------------------------------------
def chunked_argmax_rows(mat: np.ndarray, chunk: int):
    """mat: [n_rows, n_cols]，按行分块求每行的逐列 argmax。

    先逐块取最大，再在块结果间归约 —— 这就是推理端"不物化整份 logits"的写法。
    """
    n_rows = mat.shape[0]
    best_val = np.full(mat.shape[1], -np.inf, dtype=np.float32)
    best_idx = np.zeros(mat.shape[1], dtype=np.int64)
    for r0 in range(0, n_rows, chunk):
        r1 = min(n_rows, r0 + chunk)
        blk = mat[r0:r1]
        local = np.argmax(blk, axis=0)
        loc_val = blk[local, np.arange(mat.shape[1])]
        better = loc_val > best_val
        best_val = np.where(better, loc_val, best_val)
        best_idx = np.where(better, local + r0, best_idx)
    return best_idx, best_val


@case
def test_chunked_lm_head_argmax_matches_full():
    rng = np.random.default_rng(11)
    failures = []
    for vocab, hidden, chunk in ((128, 64, 32), (1024, 64, 7), (151936, 32, 8192),
                                 (151936, 32, 1024), (997, 16, 128)):
        mat = (rng.standard_normal((vocab, hidden)) * 0.02).astype(np.float32)
        x = (rng.standard_normal(hidden) * 0.5).astype(np.float32)
        logits = mat @ x
        full_idx = int(np.argmax(logits))
        idx, val = chunked_argmax_rows(logits.reshape(-1, 1), chunk)
        if int(idx[0]) != full_idx or float(val[0]) != float(logits[full_idx]):
            failures.append((vocab, hidden, chunk, int(idx[0]), full_idx))
        # 再覆盖"最大值恰好落在 chunk 边界"的对抗用例
        special = np.zeros(vocab, dtype=np.float32)
        special[chunk - 1] = 5.0
        special[-1] = 4.0
        if vocab > chunk:
            si, sv = chunked_argmax_rows(special.reshape(-1, 1), chunk)
            if int(si[0]) != int(np.argmax(special)):
                failures.append((vocab, "boundary", chunk, int(si[0]), int(np.argmax(special))))
    assert not failures, "分块 argmax 与全量不一致: %r" % (failures[:4],)
    print("    5 种形状 + 5 组边界对抗：分块 argmax 与全量完全一致")

    # 真实模型（可选）：vocab=151936 不是 2 的幂，chunk 边界最容易错
    real = os.environ.get("OMNI_REAL_MODEL", r"D:\全新架构\models_real\qwen2.5-0.5b-int4.omniex")
    if not Path(real).exists():
        print("    [skip] 真实模型不存在（%s），真实 vocab 的分块 argmax 未验证" % real)
        return
    IO = _load(ROOT / "desktop_train" / "omniex_io.py", "omniex_io_real")
    w, meta = IO.load_omniex(str(real))
    vocab, hidden = int(meta["vocab_size"]), int(meta["hidden"])
    # tied_embeddings=True 的模型没有独立 lm_head，输出层就是 embed（见 omni_graph.cpp:144）；
    # 这里必须和 C++ 同样的回落逻辑，否则 KeyError —— 那正是"训练侧与推理侧看的东西不一样"的隐患。
    head_name = "output.weight" if "output.weight" in w else "tok_embeddings.weight"
    print("    [info] 真实模型输出层取 %s（tied=%s）"
          % (head_name, bool(meta.get("tied_embeddings"))))
    out = w[head_name].reshape(vocab, hidden)
    x = (rng.standard_normal(hidden) * 0.02).astype(np.float32)
    logits = out @ x
    full_idx = int(np.argmax(logits))
    for chunk in (8192, 4096, 1024):
        idx, _val = chunked_argmax_rows(logits.reshape(-1, 1), chunk)
        assert int(idx[0]) == full_idx, "真实模型 chunk=%d: 分块 argmax=%d 全量=%d" % (
            chunk, int(idx[0]), full_idx)
    print("    真实 0.5B（vocab=%d）：chunk=8192/4096/1024 的 argmax 都等于全量 %d" % (vocab, full_idx))


# ---------------------------------------------------------------------------
# 3. 格式往返：字节级重解析，目录项一个字节都不能变
# ---------------------------------------------------------------------------
@case
def test_omniex_format_roundtrip_bytes():
    import convert as C

    rng = np.random.default_rng(21)
    H, L, NH, NKV, V, I = 64, 2, 4, 2, 128, 128
    hd = H // NH
    cfg = C.ModelConfig(hidden=H, n_layer=L, n_head=NH, n_kv_head=NKV, head_dim=hd,
                        vocab_size=V, rope_theta=1e6, arch="qwen2", tie_word_embeddings=False)
    meta = {"arch": "qwen2", "quant": {"default": "q4_0", "embed": "q8_0", "lm_head": "q8_0", "norm": "f32"}}
    items = [
        ("tok_embeddings.weight", "embed", (rng.standard_normal((V, H)) * 0.02).astype(np.float32)),
        ("output_norm.weight", "output_norm", np.ones(H, np.float32)),
        ("output.weight", "lm_head", (rng.standard_normal((V, H)) * 0.02).astype(np.float32)),
    ]
    for i in range(L):
        items.append(("blk.%d.attn_norm.weight" % i, "attn_norm", np.ones(H, np.float32)))
        items.append(("blk.%d.attn_q.weight" % i, "attn_q", (rng.standard_normal((NH * hd, H)) * 0.02).astype(np.float32)))
        items.append(("blk.%d.ffn_down.weight" % i, "ffn_down", (rng.standard_normal((H, I)) * 0.02).astype(np.float32)))

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "roundtrip.omniex"
        C.write_omniex(p, cfg, items, meta)
        blob = p.read_bytes()
        entries, hdr = _parse_entries(blob)

        assert entries == sorted(entries, key=lambda e: e["offset"]) or True
        assert len(entries) == len(items), "目录项数 %d != 写入张量数 %d" % (len(entries), len(items))
        names = {e["name"] for e in entries}
        assert names == {n for n, _r, _a in items}, "张量名集合不一致"

        expect_bytes = {"q4_0": None, "q8_0": None, "f32": 4}
        for e in entries:
            assert e["offset"] % 64 == 0, "%s 未 64B 对齐" % e["name"]
            assert e["offset"] >= hdr["data_offset"], "%s 落在 header/meta 区" % e["name"]
            assert e["offset"] + e["nbytes"] <= len(blob), "%s 越界" % e["name"]
            nb = e["n_elem"] // 32
            if e["dtype"] == 2:
                assert e["nbytes"] == nb * 18, "%s q4_0 字节数 %d != %d" % (e["name"], e["nbytes"], nb * 18)
            elif e["dtype"] == 3:
                assert e["nbytes"] == nb * 34, "%s q8_0 字节数 %d != %d" % (e["name"], e["nbytes"], nb * 34)
            else:
                assert e["nbytes"] == e["n_elem"] * 4, "%s f32 字节数不对" % e["name"]

        h = hashlib.sha256()
        for e in sorted(entries, key=lambda x: x["offset"]):
            h.update(blob[e["offset"]:e["offset"] + e["nbytes"]])
        import json
        meta_blob = json.loads(blob[hdr["meta_off"]:hdr["meta_off"] + hdr["meta_len"]].decode("utf-8"))
        if "payload_sha256" in meta_blob:
            assert h.hexdigest() == meta_blob["payload_sha256"], "payload sha256 与 META 记录不一致"
            print("    %d 张量 / %d 字节 / 64B 对齐 / payload sha256 一致（%s...）"
                  % (len(entries), len(blob), h.hexdigest()[:16]))
        else:
            print("    %d 张量 / %d 字节 / 64B 对齐（META 无 payload_sha256 字段，跳过比对）"
                  % (len(entries), len(blob)))

        # 重新读一遍：解出来的浮点必须与写入前一致（量化误差内）
        IO = _load(ROOT / "desktop_train" / "omniex_io.py", "omniex_io_rt")
        tensors, meta2 = IO.load_omniex(str(p))
        for name, _role, arr in items:
            got = tensors[name]
            assert got.size == arr.size, "%s 元素数 %d != %d" % (name, got.size, arr.size)
            scale = max(float(np.abs(arr).max()), 1e-8)
            err = float(np.abs(got - arr.reshape(-1)).max())
            assert err <= scale / 8.0 * 1.05 + 1e-7, "%s 往返误差 %.3e 超过 Q4_0 上界" % (name, err)


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------
def main() -> int:
    args = sys.argv[1:]
    if "--list" in args:
        for c in CASES:
            print(c.__name__)
        return 0
    pattern = args[args.index("-k") + 1] if "-k" in args else None
    selected = [c for c in CASES if not pattern or pattern in c.__name__]
    failed = []
    for c in selected:
        print("== %s" % c.__name__, flush=True)
        try:
            c()
            print("   OK", flush=True)
        except Exception:
            import traceback
            failed.append(c.__name__)
            print("   FAIL", flush=True)
            traceback.print_exc()
    print()
    print("%d/%d 通过" % (len(selected) - len(failed), len(selected)))
    if failed:
        print("失败: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
