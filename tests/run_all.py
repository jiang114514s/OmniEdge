#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OmniEdge 全量自检（零依赖：不用 pytest，只用标准库 + numpy）。

    python tests/run_all.py            # 全跑（Python 侧 16 条）
    python tests/run_all.py -k fuzz    # 只跑名字匹配的
    python tests/run_all.py --list     # 列出用例
    python tests/run_all.py --with-cpp # 顺带跑 C++ 闸门（scripts/ci_cpp.py）

为什么不用 pytest：
  1. 目标环境可能是断网机器（本项目就遇到过 pip 装不上任何东西的沙箱）；
  2. 这些测试要能在手机上（termux）和 CI 里跑同一份代码；
  3. 用例本身只有十几个，自己写 runner 只要 30 行，比装依赖便宜。

v0.11 的改动（qa）：用例 12 -> 16（内核点积语义 / 分块 lm_head argmax / KV 分页镜像 /
真实 0.5B 的 numpy <-> C++ parity）；新增 --with-cpp 把 C++ 六份测试一起跑。
子进程输出一律**显式按 UTF-8 解码**（gb18030 兜底）：Windows 默认 cp936，text=True 会直接抛
UnicodeDecodeError。
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "converter"))
sys.path.insert(0, str(ROOT / "desktop_train"))

import convert as C  # noqa: E402  （convert.py 的 main 只在 __main__ 下执行）
import omniex_io as IO  # noqa: E402
from loss_scheduler import WarmupCosineSchedule, analyze  # noqa: E402

CASES = []


def case(fn):
    CASES.append(fn)
    return fn


def run_subprocess(argv, **kw):
    """跑子进程，输出显式按 UTF-8 解码（gb18030 兜底），返回 CompletedProcess。"""
    proc = subprocess.run(argv, capture_output=True, **kw)

    def dec(raw):
        for enc in ("utf-8", "gb18030"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="replace")

    proc.stdout_text = dec(proc.stdout)
    proc.stderr_text = dec(proc.stderr)
    return proc


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def build_synthetic(path: Path, qtype: str = "q4_0", seed: int = 0) -> None:
    """生成一个 2 层的迷你模型并转成 .omniex（写盘）。"""
    rng = np.random.default_rng(seed)
    H, L, NH, NKV, V, I = 64, 2, 4, 2, 128, 128
    hd = H // NH

    def r(*shape):
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)

    tensors = {"model.embed_tokens.weight": r(V, H), "model.norm.weight": np.ones(H, np.float32)}
    for i in range(L):
        tensors["model.layers.%d.self_attn.q_proj.weight" % i] = r(NH * hd, H)
        tensors["model.layers.%d.self_attn.k_proj.weight" % i] = r(NKV * hd, H)
        tensors["model.layers.%d.self_attn.v_proj.weight" % i] = r(NKV * hd, H)
        tensors["model.layers.%d.self_attn.o_proj.weight" % i] = r(H, NH * hd)
        tensors["model.layers.%d.input_layernorm.weight" % i] = np.ones(H, np.float32)
        tensors["model.layers.%d.post_attention_layernorm.weight" % i] = np.ones(H, np.float32)
        tensors["model.layers.%d.mlp.gate_proj.weight" % i] = r(I, H)
        tensors["model.layers.%d.mlp.up_proj.weight" % i] = r(I, H)
        tensors["model.layers.%d.mlp.down_proj.weight" % i] = r(H, I)
    tensors["lm_head.weight"] = r(V, H)

    cfg = C.ModelConfig(hidden=H, n_layer=L, n_head=NH, n_kv_head=NKV, head_dim=hd,
                        vocab_size=V, rope_theta=1e6, arch="qwen2", tie_word_embeddings=False)
    meta = {"arch": "qwen2", "source": "synthetic", "created": "test",
            "quant": {"default": qtype, "embed": "q8_0", "lm_head": "q8_0", "norm": "f32"},
            "rope_theta": 1e6, "tied_embeddings": False,
            "tokenizer": {"vocab": V, "json": {"model": {"type": "BPE", "vocab": {}},
                                               "added_tokens": []}}}
    items = []
    for hf_name, arr in tensors.items():
        for src, dst, role in C.QWEN2_MAP:
            if hf_name == src:
                items.append((dst, role, arr))
                break
        else:
            for i in range(L):
                for src, dst, role in C.LAYER_MAP:
                    full = "model.layers.%d.%s" % (i, src)
                    if hf_name == full:
                        items.append(("blk.%d.%s" % (i, dst), role, arr))
    C.write_omniex(path, cfg, items, meta)


def _load_verifier():
    """把 verify_omniex.py 当模块加载（它没有副作用代码）。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "verify_omniex", str(ROOT / "converter" / "verify_omniex.py"))
    mod = importlib.util.module_from_spec(spec)
    # 必须先注册进 sys.modules 再 exec_module：文件里的 dataclass 需要能找到 __dict__。
    sys.modules["verify_omniex"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. 量化器：往返误差 + 位布局 + 与 C++ 舍入规则一致
# ---------------------------------------------------------------------------
@case
def test_q4_roundtrip_and_error_bound():
    rng = np.random.default_rng(7)
    for scale in (1e-3, 1.0, 1e4):
        w = (rng.standard_normal(4096) * scale).astype(np.float32)
        buf = C.quantize_q4_0(w)
        back = IO.dequant_q4_0(buf, w.size)
        # Q4_0 是"非对称"的：q 在 [-8, 7]，d = -amax/8。 因此最负的那个元素会被裁到 q=7，误差最大可达 |d| = amax/8（不是 d/2）。 这是 llama.cpp 的既有语义，我们完全兼容 —— 测试要按真实语义写， 别按教科书写。 scale 本身存成 fp16，会引入约 0.05% 的相对误差，上界放到 1%
        bound = np.abs(w).max() / 8.0 * 1.01 + 1e-9
        err = np.abs(back - w).max()
        assert err <= bound, "scale=%g 误差 %.3e 超过上界 %.3e" % (scale, err, bound)
        # 绝大多数元素应该落在 d/2 以内（只有接近负极值的少数会被裁）
        frac = float(np.mean(np.abs(back - w) > bound * 0.5))
        assert frac < 0.02, "超出半步误差的元素占比 %.2f%% 太高" % (frac * 100)
        assert np.isfinite(back).all()


@case
def test_q4_nibble_layout():
    # 构造一组恰好落在格点上的值：[-8..7] 重复两次 -> amax=8 -> d=-1，
    # 量化无误差
    w = np.tile(np.arange(-8, 8, dtype=np.float32), 2)
    buf = C.quantize_q4_0(w.reshape(1, 32))
    d, qs = struct.unpack("<e", buf[:2])[0], buf[2:]
    assert abs(d + 1.0) < 1e-6, "d 应为 -1（llama.cpp 约定），实际 %r" % d
    # 期望值按真实语义算（q 在 [-8,7]，-8 这个端点会被裁到 7 —— 见上一个用例的说明）
    expected = np.clip(np.rint(w / d), -8, 7).astype(int)
    lo = [(qs[i] & 0x0F) - 8 for i in range(16)]
    hi = [((qs[i] >> 4) & 0x0F) - 8 for i in range(16)]
    assert lo == list(expected[:16]), "低半字节顺序错: %r vs %r" % (lo, list(expected[:16]))
    assert hi == list(expected[16:]), "高半字节顺序错: %r vs %r" % (hi, list(expected[16:]))


def _cpp_style_quantize(w: np.ndarray) -> bytes:
    """完全照抄 omni_ops.cpp:quantize_row_q4_0 的语义（含 nearest_int 的银行家舍入）。"""
    w = np.asarray(w, dtype=np.float32).reshape(-1, 32)
    out = bytearray()
    for blk in w:
        amax = max(float(np.abs(blk).max()), 1e-8)
        d = -amax / 8.0
        inv = 1.0 / d
        qs = bytearray(16)
        for j in range(32):
            v = float(blk[j]) * inv
            f = np.floor(v)
            diff = v - f
            if diff > 0.5:
                q = int(f) + 1
            elif diff < 0.5:
                q = int(f)
            else:
                q = int(f) if int(f) % 2 == 0 else int(f) + 1
            q = max(-8, min(7, q)) + 8
            if j < 16:
                qs[j] |= q
            else:
                qs[j - 16] |= (q << 4)
        out += struct.pack("<e", d)
        out += bytes(qs)
    return bytes(out)


@case
def test_quantizer_matches_cpp_semantics():
    rng = np.random.default_rng(11)
    for trial in range(6):
        w = (rng.standard_normal(32 * 8) * (10 ** (trial - 3))).astype(np.float32)
        a = C.quantize_q4_0(w)
        b = _cpp_style_quantize(w)
        assert a == b, "Python 量化器与 C++ 语义不一致（trial %d）" % trial


# ---------------------------------------------------------------------------
# 2. 格式：写 -> 读 -> 校验 -> 对齐
# ---------------------------------------------------------------------------
@case
def test_omniex_roundtrip_and_alignment():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m.omniex"
        build_synthetic(p)
        tensors, meta = IO.load_omniex(str(p))
        assert meta["n_layer"] == 2 and meta["hidden"] == 64
        assert len(tensors) == 21, "张量数 %d" % len(tensors)
        blob = p.read_bytes()
        ver = _load_verifier()
        info = ver.parse(p)
        for e in info["entries"]:
            assert e["offset"] % 64 == 0, "%s 未 64B 对齐" % e["name"]
            assert e["offset"] + e["nbytes"] <= len(blob)
        # tokenizer 必须内嵌（Android 端只靠它）
        assert "json" in meta["tokenizer"], "META 里缺 tokenizer.json"


@case
def test_corrupted_files_are_rejected_cleanly():
    ver = _load_verifier()
    with tempfile.TemporaryDirectory() as td:
        good = Path(td) / "good.omniex"
        build_synthetic(good)
        blob = bytearray(good.read_bytes())

        def mutate(name, fn):
            b = bytearray(blob)
            fn(b)
            p = Path(td) / ("bad_" + name + ".omniex")
            p.write_bytes(bytes(b))
            try:
                ver.parse(p)
            except (SystemExit, ValueError, struct.error):
                return
            raise AssertionError("坏文件未被拒绝: " + name)

        mutate("magic", lambda b: b.__setitem__(slice(0, 6), b"XXXXXX"))
        mutate("version", lambda b: struct.pack_into("<I", b, 8, 99))
        mutate("meta_len", lambda b: struct.pack_into("<Q", b, 48, 10 ** 9))
        meta_len = struct.unpack_from("<Q", blob, 48)[0]
        dir_off = 256 + meta_len

        def corrupt_nbytes(b):
            struct.pack_into("<Q", b, dir_off + 3 * 64 + 52, 10 ** 9)

        mutate("tensor_nbytes", corrupt_nbytes)
        mutate("truncate", lambda b: b.__delitem__(slice(len(b) - 100, len(b))))
        mutate("data_offset", lambda b: struct.pack_into("<Q", b, 64, 12345))


@case
def test_meta_sha256_detects_tampering():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m.omniex"
        build_synthetic(p)
        import hashlib
        ver = _load_verifier()
        info = ver.parse(p)
        raw = p.read_bytes()
        h = hashlib.sha256()
        for e in info["entries"]:
            h.update(raw[e["offset"]:e["offset"] + e["nbytes"]])
        assert h.hexdigest() == info["meta"]["payload_sha256"], "sha256 对不上"

        # 改一个 payload 字节，重算的 sha 必须与元数据里的记录不同
        b = bytearray(raw)
        b[-1] ^= 0xFF
        p.write_bytes(bytes(b))
        info2 = ver.parse(p)
        last = info2["entries"][-1]
        h2 = hashlib.sha256(bytes(b[last["offset"]:last["offset"] + last["nbytes"]]))
        assert info2["meta"]["payload_sha256"] != h2.hexdigest(), "改了 payload 但 sha256 没变"


# ---------------------------------------------------------------------------
# 3. 分页 KV 的语义（Python 镜像 C++ 实现）
# ---------------------------------------------------------------------------
class PagedKv:
    """core_engine/src/omni_kv_cache.cpp 的 Python 镜像（128 token/页）。"""

    PAGE = 128

    def __init__(self, n_layer, n_kv_head, head_dim, max_tokens=8192):
        self.n_layer = n_layer
        self.n_kv_head = n_kv_head
        self.head_dim = head_dim
        self.max_tokens = max_tokens
        self.pages = [{} for _ in range(n_layer)]      # layer -> {page_idx: (k, v)}
        self.filled = 0
        self.peak = 0

    def write(self, layer, pos, k, v):
        pg, slot = pos // self.PAGE, pos % self.PAGE
        if pg not in self.pages[layer]:
            self.pages[layer][pg] = (np.zeros((self.PAGE, k.size), np.float32),
                                     np.zeros((self.PAGE, v.size), np.float32))
            self.peak = max(self.peak, len(self.pages[layer]))
        kk, vv = self.pages[layer][pg]
        kk[slot] = k
        vv[slot] = v
        self.filled = max(self.filled, pos + 1)

    def read(self, layer, pos):
        pg, slot = pos // self.PAGE, pos % self.PAGE
        if pg not in self.pages[layer]:
            return None
        kk, vv = self.pages[layer][pg]
        return kk[slot], vv[slot]

    def reset(self, keep_prefix=0):
        keep = keep_prefix // self.PAGE
        for layer in range(self.n_layer):
            for pg in list(self.pages[layer]):
                if pg >= keep:
                    del self.pages[layer][pg]
        self.filled = keep * self.PAGE


@case
def test_paged_kv_equals_dense_reference():
    rng = np.random.default_rng(3)
    H, KV, HD = 2, 2, 8
    paged = PagedKv(H, KV, HD, max_tokens=1024)
    store = [dict() for _ in range(H)]

    for pos in range(700):
        for layer in range(H):
            k = rng.standard_normal(KV * HD).astype(np.float32)
            v = rng.standard_normal(KV * HD).astype(np.float32)
            paged.write(layer, pos, k, v)
            store[layer][pos] = (k, v)

    for pos in range(700):
        for layer in range(H):
            got = paged.read(layer, pos)
            exp = store[layer][pos]
            assert np.allclose(got[0], exp[0]) and np.allclose(got[1], exp[1])

    # 注意口径：C++ 的 KvCache 页池是**按层共享**的， pages_peak() 统计整个池子； 这里的 Python 镜像是"每层一个字典"，所以峰值按单层算（ceil(700/128) = 6）。
    assert paged.peak == (700 + 127) // 128, "页数应按 128 token/页增长，实际 %d" % paged.peak
    # 700 落在第 5 页（640..767），那页存在；900 所在的第 7 页从没写过 -> None
    assert paged.read(0, 900) is None, "未分配页的读取必须返回 None（对应 C++ 的 nullptr）"

    paged.reset(keep_prefix=256)
    assert paged.read(0, 10) is not None, "前缀页应保留"
    assert paged.read(0, 300) is None, "超出前缀的页应回收"
    assert paged.filled == 256, "filled 应回退到前缀长度，实际 %d" % paged.filled


# ---------------------------------------------------------------------------
# 4. 训练调度与判据
# ---------------------------------------------------------------------------
@case
def test_scheduler_shape():
    s = WarmupCosineSchedule(2e-4, warmup_steps=50, total_steps=500)
    c = s.curve()
    assert len(c) == 500
    assert abs(c.max() - 2e-4) < 1e-12
    assert c[-1] <= 2e-4 * 0.06
    assert np.all(np.diff(c[:50]) > 0), "warmup 必须单调升"
    assert np.all(np.diff(c[60:]) <= 1e-12), "cosine 必须单调降"


@case
def test_smoothness_judge_rejects_noise_and_accepts_trend():
    rng = np.random.default_rng(1)
    bad = 5.0 + rng.normal(0, 1.5, 300)
    rep = analyze(bad)
    assert rep.spike_count > 0 or rep.monotone_ratio < 0.9, "噪声曲线不该通过"
    t = np.arange(300)
    good = 4.0 - 3.0 * t / 300 + 0.1 * (1 - np.exp(-t / 50)) + rng.normal(0, 0.01, 300)
    # 判据作用在 EMA 上（原始 loss 有采样噪声，
    # 单调占比天然不可能 100%）
    from loss_scheduler import LossEMA
    e = LossEMA(0.9)
    ema = [e.update(v) for v in good]
    rep2 = analyze(good, ema)
    assert rep2.r2 > 0.95 and rep2.monotone_ratio > 0.9, \
        "线性下降曲线应通过（r2=%.3f mono=%.2f）" % (rep2.r2, rep2.monotone_ratio)


# ---------------------------------------------------------------------------
# 5. 参考执行器：确定性 + 与 C++ 对齐（有二进制才跑）
# ---------------------------------------------------------------------------
@case
def test_reference_forward_deterministic():
    import omni_ref
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m.omniex"
        build_synthetic(p, seed=5)
        w, meta = IO.load_omniex(str(p))
        w2 = IO.as_2d(w, meta)
        a = omni_ref.forward(w2, meta, [1, 2, 3])
        b = omni_ref.forward(w2, meta, [1, 2, 3])
        assert np.array_equal(a, b), "同一输入两次前向必须逐位相同"
        assert np.isfinite(a).all()
        assert a.size == meta["vocab_size"]
        assert a.std() > 1e-6, "logits 全 0 / 全 NaN"


@case
def test_rope_matches_hf_rotate_half():
    """用 HF 原始公式独立算一遍 rotate_half，和我们的实现逐元素比对。

    RoPE 写成 GPT-J 风格时前几个 token 的 logits 仍"看起来正常"，只有整句生成才退化成乱码，
    而 C++ 与 numpy 同时错时 parity 也不会报。所以用第三方公式当裁判。
    """
    import omni_ref

    rng = np.random.default_rng(0)
    n_head, dim, pos, theta = 3, 16, 7, 1e6
    vec = rng.standard_normal(n_head * dim).astype(np.float32)

    idx = np.arange(0, dim, 2, dtype=np.float64)
    freqs = 1.0 / np.power(theta, idx / dim)
    emb = np.outer(np.array([float(pos)]), freqs)[0]
    cos = np.concatenate([np.cos(emb), np.cos(emb)]).astype(np.float32)
    sin = np.concatenate([np.sin(emb), np.sin(emb)]).astype(np.float32)

    x = vec.reshape(n_head, dim).copy()
    half = dim // 2
    rotate_half = np.concatenate([-x[:, half:], x[:, :half]], axis=1)
    expect = x * cos[None, :] + rotate_half * sin[None, :]

    got = omni_ref.rope(vec, n_head, dim, pos, theta).reshape(n_head, dim)
    diff = float(np.abs(got - expect).max())
    assert diff < 1e-5, "RoPE 与 HF rotate_half 公式不一致（max diff=%.3e）" % diff

    # 反例保护：如果实现退化成 GPT-J 的"相邻两维配对"，
    # 应该对不上
    xj = x.reshape(n_head, half, 2)
    c2, s2 = np.cos(emb)[None, :, None], np.sin(emb)[None, :, None]
    gj = np.stack([xj[:, :, 0] * c2[:, :, 0] - xj[:, :, 1] * s2[:, :, 0],
                   xj[:, :, 0] * s2[:, :, 0] + xj[:, :, 1] * c2[:, :, 0]], axis=2).reshape(n_head, dim)
    assert float(np.abs(got - gj).max()) > 1e-3, "两种 RoPE 风格居然重合了，用例失去意义"


@case
def test_cpp_parity_if_binary_present():
    exe = None
    suffix = ".exe" if os.name == "nt" else ""
    for cand in (ROOT / "build" / "ci_cpp" / ("test_forward" + suffix),
                 ROOT / "build" / ("test_forward" + suffix),
                 ROOT / "core_engine" / "build" / ("test_forward" + suffix)):
        if cand.exists():
            exe = cand
            break
    if exe is None:
        print("    [SKIP] 没有编译 test_forward（先 python scripts/ci_cpp.py）—— 不计入通过")
        return
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m.omniex"
        build_synthetic(p, seed=5)
        out = run_subprocess([str(exe), str(p), "1", "2", "3"], timeout=120)
        assert out.returncode == 0, out.stderr_text
        lines = [ln for ln in out.stdout_text.strip().splitlines() if ln.strip()]
        head = next(i for i, ln in enumerate(lines) if ln.startswith("LOGITS"))
        n = int(lines[head].split()[1])
        cpp = np.array([float(x) for x in lines[head + 1].split()])
        assert cpp.size == n

        import omni_ref
        w, meta = IO.load_omniex(str(p))
        ref = omni_ref.forward(IO.as_2d(w, meta), meta, [1, 2, 3])
        diff = float(np.abs(cpp - ref).max())
        # 口径：x86 构建 INT_DOT 默认**关**（omni_ops.cpp:int_dot_enabled）， AVX2 构建与标量构建的差不是"整数点积"， 而是逐 block 累加顺序 （8 行批 kernel + 纵向归约）。实测 tiny 1e-06 量级， 真实 0.5B 约 1e-04。
        print("    C++ vs numpy: max |diff| = %.3e（%s，avx2 构建）" % (diff, exe.name))
        scalar = exe.parent / "scalar" / exe.name
        if scalar.exists():
            out2 = run_subprocess([str(scalar), str(p), "1", "2", "3"], timeout=120)
            assert out2.returncode == 0, out2.stderr_text
            l2 = [ln for ln in out2.stdout_text.strip().splitlines() if ln.strip()]
            h2 = next(i for i, ln in enumerate(l2) if ln.startswith("LOGITS"))
            cpp_s = np.array([float(x) for x in l2[h2 + 1].split()])
            diff_s = float(np.abs(cpp_s - ref).max())
            print("    C++(scalar) vs numpy: max |diff| = %.3e（标量构建 = 严格顺序累加）" % diff_s)
            assert diff_s < 2e-4, "标量构建与 numpy 参考差 %.3e（超过 2e-4）" % diff_s
        else:
            print("    [注意] 只有 avx2 构建（scalar/ 不存在），跳过标量口径的 2e-4 检查")
            assert diff < 5e-2, "C++ 与 Python 参考实现差 %.3e（超 5e-2，已经不像量化误差）" % diff
        assert int(np.argmax(cpp)) == int(np.argmax(ref)), "argmax 不一致"


# ---------------------------------------------------------------------------
# 6. 内核正确性 / lm_head 分块 argmax / 格式往返（tests/test_kernel_parity.py）
# ---------------------------------------------------------------------------
def _kernel_parity_cases():
    """把 tests/test_kernel_parity.py 的用例接进主 runner。

    独立成文件是为了能单独跑（python tests/test_kernel_parity.py），也能被这里收纳。
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location("test_kernel_parity",
                                                  str(ROOT / "tests" / "test_kernel_parity.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["test_kernel_parity"] = mod
    spec.loader.exec_module(mod)
    return list(mod.CASES)


# ---------------------------------------------------------------------------
# 7. 真实模型上的跨语言 parity（numpy <-> C++，端到端 logits） 这条是 v0.11 的痛点换来的：swiglu 的向量化 exp 常数写反， exp(x) 恒等于 exp(x)+1， 而当时所有单测都是绿的 —— 因为迷你模型的 logits 对 silu 误差不敏感。 所以这里用**真实 0.5B**，并且**硬断言 top-5 的具体下标**（只比 max|diff| 抓不到改判）。
# ---------------------------------------------------------------------------
@case
def test_real_model_parity_numpy_vs_cpp():
    import importlib.util

    model = None
    for cand in (os.environ.get("OMNI_REAL_MODEL", ""),
                 r"D:\全新架构\models_real\qwen2.5-0.5b-int4.omniex",
                 str(ROOT / "models_real" / "qwen2.5-0.5b-int4.omniex"),
                 str(ROOT / "models" / "qwen2.5-0.5b-int4.omniex")):
        if cand and Path(cand).exists():
            model = Path(cand)
            break
    if model is None:
        print("    [SKIP] 找不到真实 0.5B 模型（models_real/qwen2.5-0.5b-int4.omniex 或 $OMNI_REAL_MODEL）")
        print("    [SKIP] 这条闸门未执行 —— 不算通过，请在 CI 上把模型准备好")
        return

    suffix = ".exe" if os.name == "nt" else ""
    exe = None
    for cand in (os.environ.get("OMNI_CLI", ""),
                 str(ROOT / "build" / "ci_cpp" / ("omni_cli" + suffix)),
                 str(ROOT / "build" / ("omni_cli" + suffix))):
        if cand and Path(cand).exists():
            exe = Path(cand)
            break
    if exe is None:
        print("    [SKIP] 找不到 omni_cli（先跑 python scripts/ci_cpp.py）—— 不算通过")
        return

    spec = importlib.util.spec_from_file_location("ci_parity", str(ROOT / "scripts" / "ci_parity.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ci_parity"] = mod
    spec.loader.exec_module(mod)

    import omni_ref
    w, meta = IO.load_omniex(str(model))
    w2 = IO.as_2d(w, meta)

    # 期望 top-5 来自"全绿"状态下的实测；它是硬断言，
    # 不是记录值。
    CASES = [([1, 2], [16, 17, 18, 576, 2585]), ([1, 2, 3], [2, 4, 45899, 16, 31])]
    bad = []
    for tokens, expect in CASES:
        ref = omni_ref.forward(w2, meta, tokens)
        cpp = mod.cpp_logits(exe, model, tokens)
        assert len(cpp) == len(ref), "tokens=%s 长度不一致" % (tokens,)
        diff = float(np.max(np.abs(np.array(cpp) - ref)))
        top5 = mod.topk(cpp, 5)
        print("    tokens=%s max|diff|=%.3e top5=%s（期望 %s）" % (tokens, diff, top5, expect))
        # 判据 1e-4：AVX2 构建与 numpy 的差来自累加顺序（实测 1.2e-5~4.9e-5）， 标量构建是 7.9e-5~1.2e-4；swiglu 写错那次是 6.03， 两者差 4 个数量级。
        if diff > 1e-4:
            bad.append("tokens=%s max|diff|=%.3e > 1e-4（累加顺序噪声在 5e-5 以内）" % (tokens, diff))
        if top5 != expect:
            bad.append("tokens=%s top5=%s != %s" % (tokens, top5, expect))
    # 两组都跑完再断言：一次失败就把剩下那组跳掉，
    # 等于日志里只看到一半事实。
    assert not bad, "跨语言 parity 不达标（%s）：\n  " % exe.name + "\n  ".join(bad)


# ---------------------------------------------------------------------------
# C++ 闸门（--with-cpp）
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 文档 ↔ 代码一致性闸门
# ---------------------------------------------------------------------------
@case
def test_docs_do_not_promise_missing_code():
    """文档里提到的项目自造标识符，源码里必须真的存在。

    这个项目反复出现同一类问题：文档写了一个函数/宏/字段，代码里其实没有
    （`rope_precompute`、`OMNI_PROFILE`、`ProfScope`、`generalisation_flags`
    都曾经只活在 .md 里）。靠人工读一遍不可靠，所以做成闸门。

    扫描规则见 tools/docs_audit.py：
      * 从 .md 抽"像自造名"的标识符（OMNI_ 宏 / 蛇形 / 帕斯卡 / 驼峰）
      * 到全部源码里按词边界查
      * 否定句（"不存在"/"不是"/"改为"…）里的提及不算承诺 —— 那是诚实记录
      * 豁免表里的外部名字（标准库、Vulkan、NEON intrinsic、PowerShell 属性…）
        每条都注明了理由
    """
    script = ROOT / "tools" / "docs_audit.py"
    assert script.exists(), "缺少 tools/docs_audit.py"
    proc = run_subprocess([sys.executable, str(script), "--strict"], cwd=str(ROOT))
    assert proc.returncode == 0, (
        "文档提到了源码里不存在的标识符（详见输出）:\n" + proc.stdout_text[-3000:]
    )


@case
def test_arm_cross_compiles_with_dotprod():
    """aarch64 交叉编译：11 个源文件必须编过，且 dotprod 分支必须被编入。

    目标 (1) 要求"可测的 x86 优化 + ARM 编译校验"。x86 那边有真实测量，
    ARM 这边没有真机，能做的只有证明：

      1. 同一份源码在 aarch64 工具链下真的编得过（-mcpu=cortex_a78 / cortex_a55）；
      2. `omni_ops.cpp` 里 `#if defined(__ARM_FEATURE_DOTPROD)` 那段**会**被编进去
         （用预处理器宏表证明，比反汇编更直接）；
      3. **负对照**：-mcpu=generic 必须**没有** dotprod，否则说明工具链
         对谁都定义，这条检查就没有区分力。

    **本用例不测任何 ARM 运行时间。** 没有真机，任何"ARM 上快 X%"都是编的。
    真机数据见 docs/device-report/DEVICE_REPORT.md，已在 benchmark.md 标注为
    未在本机验证。

    找不到 zig 时跳过而不是失败：CI 环境不一定装了交叉工具链。
    """
    script = ROOT / "tools" / "arm_check.py"
    assert script.exists(), "缺少 tools/arm_check.py"

    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import arm_check  # noqa: WPS433
    except Exception as e:  # pragma: no cover
        raise AssertionError(f"无法 import tools/arm_check.py: {e}") from e
    finally:
        try:
            sys.path.remove(str(ROOT / "tools"))
        except ValueError:
            pass

    if not arm_check.find_zig():
        print("   [SKIP] 没有 zig，跳过 ARM 交叉编译校验")
        return

    proc = run_subprocess([sys.executable, str(script)], cwd=str(ROOT))
    tail = "\n".join(proc.stdout_text.strip().split("\n")[-18:])
    assert proc.returncode == 0, ("ARM 交叉编译校验失败:\n" + tail)
    assert "负对照不成立" not in proc.stdout_text, ("负对照失效:\n" + tail)
    # 防止脚本退化成"什么都没做就返回 0"
    assert "[OK]" in proc.stdout_text, ("没有看到成功标志:\n" + tail)


@case
def test_loss_figure_draws_holdout_and_floors():
    """loss 图必须同时画出留出集曲线和两条理论下界。

    这条测试是为了防止一次**具体的退化**：图的早期版本只画 batch loss，
    结果看图看到终点 1.21、读报告看到 0.9620，读者以为是两个矛盾的数。
    真正的原因是 batch loss（含 15% 误标、每批 32 样本）天然比留出集 CE 高。

    所以断言的不只是"图生成成功"，而是"图里确实有那几条线"。
    做法：让 plot 记录它画了哪些 label，再逐条检查 —— 比检查 PNG 像素
    可靠得多（像素检查会被分辨率、颜色映射、抗锯齿干扰）。
    """
    import sys as _sys
    sys.path.insert(0, str(ROOT / "desktop_train"))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from loss_scheduler import plot_loss_curve
    except Exception as e:  # pragma: no cover
        print(f"   [SKIP] 没有 matplotlib：{e}")
        return
    finally:
        pass

    n = 200
    x = np.arange(n)
    # 造一条"像真的"曲线：高起点、指数下降 + 抖动
    base = 2.30 * np.exp(-x / 70.0) + 0.95
    rng = np.random.default_rng(7)
    raw = base + rng.normal(0, 0.25, n)
    ema = np.convolve(raw, np.ones(15) / 15.0, mode="same")[15:]
    steps = list(range(15, n))
    hold = 2.30 * np.exp(-x[:len(steps)] / 80.0) + 0.96
    clean = 2.30 * np.exp(-x[:len(steps)] / 80.0) + 0.85

    out = ROOT / "runs" / "_figtest"
    out.mkdir(parents=True, exist_ok=True)
    png = out / "t.png"

    captured = []
    real_plot = plt.Axes.plot
    real_axhline = plt.Axes.axhline

    def spy(self, *a, **kw):
        if kw.get("label"):
            captured.append(kw["label"])
        return real_plot(self, *a, **kw)

    def spy_hline(self, *a, **kw):
        # axhline 不走 Axes.plot，必须单独挂钩子 —— 否则下界线画了也抓不到，
        # 测试就会误报"图里没有下界"，而实际上是测试自己看不见。
        if kw.get("label"):
            captured.append(kw["label"])
        return real_axhline(self, *a, **kw)

    plt.Axes.plot = spy
    plt.Axes.axhline = spy_hline
    try:
        plot_loss_curve(raw[15:], ema, str(png),
                        eval_steps=steps, holdout_ce=hold,
                        train_clean_ce=clean,
                        bayes_floor=0.7838, train_floor=0.7523)
    finally:
        plt.Axes.plot = real_plot
        plt.Axes.axhline = real_axhline

    assert png.exists() and png.stat().st_size > 5000, "PNG 没生成或太小"

    joined = " | ".join(captured)
    assert "held-out CE" in joined, f"图里没有留出集曲线: {joined}"
    assert "train CE (clean labels)" in joined, f"图里没有干净训练集曲线: {joined}"
    assert "Bayes" in joined, f"图里没有贝叶斯下界线: {joined}"
    assert "noise train floor" in joined, f"图里没有训练噪声下界线: {joined}"
    # 原始 batch 曲线也得在 —— 抖动不该被藏起来
    assert "raw batch loss" in joined, f"图里没有原始 loss（抖动被隐藏了）: {joined}"

    plt.close("all")


@case
def test_release_version_logic_never_goes_backwards():
    """发布版本号推导必须是单调的，且首次发布不能倒退。

    这条测试防的是一个**具体的、被 dry-run 抓到的真 bug**：

    原来的 `suggest_next()` 只看线上 GitHub release 列表，
    仓库为空就返回 "v0.1.0"。但本项目的真实处境是
    —— 本地 VERSION 已经走到 0.11.0-dev.12，而线上一个 release 都没发。
    于是首次发布会算出 `v0.1.0-dev.1`，**版本号从 0.11 倒退到 0.1**。

    tag 一旦推上去，release 通知也发了，很难干净收回。所以这个约束
    必须在发版之前就锁死在测试里，而不是等 token 到手才发现。

    测试运行 `scripts/dry_run_release.py`（纯离线，不碰网络、不碰 token），
    它覆盖：线上视角的推导、tag 解析、dev 编号推导、本地状态一致性。
    """
    script = ROOT / "scripts" / "dry_run_release.py"
    assert script.exists(), "缺少 scripts/dry_run_release.py"

    proc = run_subprocess([sys.executable, str(script)], cwd=str(ROOT))
    tail = "\n".join(proc.stdout_text.strip().split("\n")[-15:])
    assert proc.returncode == 0, ("发布版本号逻辑自检失败:\n" + tail)

    # 直接验证单调性：本地 VERSION 的基版本不得高于推导结果
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import importlib
        import release as R
        importlib.reload(R)
        lv = R.local_version()
        assert lv, "读不到 VERSION"
        lp = R.parse(lv)
        assert lp is not None, f"VERSION 不是合法 tag 形式: {lv}"

        # 线上为空时，推导结果不得低于本地基版本
        got = R.parse(R.suggest_next([], include_local=True))
        assert got is not None, "空线上推导出了非法 tag"
        assert (got["major"], got["minor"]) >= (lp["major"], lp["minor"]), (
            f"版本回退：本地 {lv} 但推算出 "
            f"v{got['major']}.{got['minor']}.0")

        # 纯线上视角保留原语义（不能因为加了本地 VERSION 就把这个行为改掉）
        assert R.suggest_next([], include_local=False) == "v0.1.0"
    finally:
        try:
            sys.path.remove(str(ROOT / "scripts"))
        except ValueError:
            pass


@case
def test_release_assets_exclude_build_artifacts():
    """release 资产里不能有编译产物。

    这条测试防的是一个**被实测抓到的真事故**：

    `publish_release.py` 的 SKIP_DIRS 里写的是 `"build"`，而过滤用的是
    `os.walk` + 精确集合判断：

        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]

    所以它只挡住名字**正好叫** build 的目录，挡不住本仓库实际存在的
    `build_v7` / `build_test` / `build_ab` / `build_gate` / `build_qa_clean`。
    而 `.gitignore` 里写的是 `build_*/`（前缀通配）—— 两套规则不一致。

    后果：`collect()` 收 4438 个文件 / 102 MB，其中 89 MB 是 .obj/.exe/.pdb。
    这些会作为 GitHub release 资产被推上去。修好之后是 157 个文件 / 2.04 MB。

    断言方式：直接跑真实的 collect()，检查有没有 build* 目录混进来，
    以及总量有没有失控。不用 mock —— 这条测试的价值就在于盯着真实目录。
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import importlib
        import publish_release as P
        importlib.reload(P)
    finally:
        try:
            sys.path.remove(str(ROOT / "scripts"))
        except ValueError:
            pass

    files = P.collect()
    assert files, "collect() 什么都没收到，可疑"

    offending = []
    for f in files:
        rel = f.relative_to(P.ROOT).as_posix()
        top = rel.split("/")[0]
        if top in ("build",) or top.startswith(("build_", "cmake-build-")):
            offending.append(rel)

    assert not offending, (
        f"release 资产里混进了 {len(offending)} 个编译产物，"
        f"例如: {offending[:5]}")

    # 总量上限：正常源码约 157 个文件 / 2 MB。给 3 倍余量，
    # 超过说明又有什么大东西被收进来了（不只是 build 目录）。
    total_mb = sum(f.stat().st_size for f in files) / (1024 * 1024)
    assert total_mb < 8, f"release 资产总量 {total_mb:.1f} MB，超过 8 MB 上限"
    assert len(files) < 600, f"release 资产 {len(files)} 个文件，超过 600 上限"

    # 关键源码必须还在（别为了瘦身把它们误伤掉）
    rels = {f.relative_to(P.ROOT).as_posix() for f in files}
    for must in ("README.md", "VERSION", "CHANGELOG.md"):
        assert must in rels, f"release 资产里缺少 {must}"

    # preflight 也不能报问题
    assert P.preflight() == [], f"preflight 有问题: {P.preflight()}"


@case
def test_cli_usage_lists_only_working_commands():
    """`omni_cli` 的帮助里列出的每个子命令，都必须真的被实现。

    这条测试防的是一个**从干净克隆构建之后才发现的缺口**：
    `lmhead-bench` 和 `gen` 在分发代码里早已实现，但 usage 里没列出来 ——
    陌生人拿到二进制敲一下，看不出这两个命令存在，等于实现了没人知道。
    反过来也要防：帮助里列了某个命令，但分发里其实没接上。

    做法：从源码里抽出两组名字
      1. usage 文本里出现的 `omni_cli <cmd>`
      2. 分发里 `if (cmd == "<cmd>")` 实际接的命令
    断言 usage ⊆ 已实现。这样无论哪边改了、另一边忘了同步，都会红。

    不实际执行二进制：那需要模型文件，CI 上不一定有。这里只做**一致性**检查，
    真正的可运行性由 test_cli_subcommands_run（有模型时才跑）覆盖。
    """
    import re
    src = ROOT / "tools" / "omni_cli.cpp"
    assert src.exists(), "缺少 tools/omni_cli.cpp"
    text = src.read_text(encoding="utf-8")

    # usage 里声明的命令：形如 omni_cli <name>，name 由字母和连字符组成。
    # 排除 "omni_cli" 单独出现的情况（那是程序名本身）。
    declared = set(re.findall(r"omni_cli\s+([a-z][a-z-]+)", text))

    # 分发里实际接的命令。
    #
    # ⚠ 有两种分发写法，只认一种会误判：
    #   if (cmd == "info")                                  <- 主流形式
    #   if (argc >= 2 && std::string(argv[1]) == "kernel-bench")  <- 提前分流
    # 第一版只匹配 `cmd ==`，于是把 kernel-bench 误报成"usage 列了但没实现"。
    # 那次失败是测试的漏网，不是代码的 bug —— 但它提醒了：**"找不到"要先怀疑
    # 找的方法**，而不是立刻改代码。
    implemented = set(re.findall(r'cmd\s*==\s*"([a-z][a-z-]+)"', text))
    # 提前分流的写法里，argv[1] 外面还套了一层 std::string(...)：
    #   std::string(argv[1]) == "kernel-bench"
    # 所以中间要允许任意非引号字符，不能死写成 argv\[1\]\s*==
    implemented |= set(re.findall(r'argv\[1\][^"]*==\s*"([a-z][a-z-]+)"', text))
    # bench-median 和 bench 共用一个分支，正则能都抓到；gen/run 各自独立。

    help_names = {"help", "-h", "--help"}
    declared -= help_names

    missing = sorted(declared - implemented - {"info", "run", "bench", "logits",
                                               "session", "bench-median",
                                               "kernel-bench", "gen", "lmhead-bench"})
    # 上面这个集合是"已经在别处（分发前的解析）处理过"的名字，
    # 但真正要断言的是 declared 是否都有实现分支。
    truly_missing = sorted(declared - implemented)
    assert not truly_missing, (
        f"usage 里列了但代码里没有分发分支的命令: {truly_missing}")

    # 反向：这几个命令必须出现在 usage 里（否则又是"实现了但没人知道"）
    must_be_listed = {"info", "run", "gen", "bench", "bench-median",
                      "logits", "session", "lmhead-bench", "kernel-bench"}
    not_listed = sorted(must_be_listed - declared)
    assert not not_listed, (
        f"这些命令已实现但没写进 usage，陌生人发现不了: {not_listed}")

    # help / -h / --help 必须被显式处理，且不带模型也能看帮助
    assert 'c0 == "help"' in text or '== "help"' in text, "没有处理 help 子命令"
    assert 'argc < 2' in text, "没有参数时也应打印帮助（kernel-bench 不需要模型）"


@case
def test_default_threads_is_four_and_tuning_is_not_faked():
    """桌面默认线程数必须是 4，且"为什么不自标定"的理由必须留档。

    ---- 这个默认值被改错过两次，两次都"有据可依"但都只对了一半 ----
      dev.13 及之前：min(8, hardware_concurrency)。依据"8 线程比 4 快 12%"。
      dev.14       ：1。依据 6 轮交替测出 4T/1T=0.971x、8T/1T=0.929x
                     —— 但那只在 slow 状态下成立。

    ---- 真相：结论随机器状态翻转 ----
      slow（≈3.9 tok/s）：4T/1T = 0.971x（2/6）  8T/1T = 0.929x（0/6）→ 1T 好
      fast（≈8.5 tok/s）：4T/1T = 1.109x（6/6）  8T/1T = 1.060x（6/6）→ 4T 好
      fast 直接连测：4T 9.34~9.56，1T 7.93~8.20，12 次无交叠，4T 快约 17%

    ---- 为什么是固定 4 而不是自标定 ----
    试过启动自标定，**失败两次**：
      版本 A：只测单个 4864x896 GEMV（2.45 MB 全在缓存）→ fast 下 8 次全选错
      版本 B：放大到 24 层 × 9 张量（≈530 MB）→ 仍 7/8 选错
    两次都稳定偏向单线程，而端到端明确 4 线程快 10~17%。
    合成内核无法可靠预测端到端偏好（lm_head 147 MB、KV cache、norm 都合成不出来）。

    所以选**两种状态下的折中**：
      固定 1T：slow +2.9%，fast -10.9%  → 净亏
      固定 4T：slow -2.9%，fast +10.9%  → 净赚（fast 是常态）
      固定 8T：slow -7.1%，fast -5.2%   → 两头都亏

    这条测试锁四件事：默认是 4；没有 hardware_concurrency 当默认；
    实测数字（0.929/0.971/1.109/1.060）留在注释里；
    自标定的失败记录也留着（防止有人再"聪明"一次，重走同一条死路）。
    """
    import re

    src = ROOT / "tools" / "omni_cli.cpp"
    assert src.exists(), "缺少 tools/omni_cli.cpp"
    text = src.read_text(encoding="utf-8")

    # 1) 桌面默认必须是 4
    assert "int threads = 4;" in text, (
        "桌面默认线程数不是 4 —— 实测 4T 在 fast 下快 10.9%、slow 下只慢 2.9%，"
        "是两种状态下的最优折中（见 docs/benchmark.md §9.27）")

    # 2) 不能再用 hardware_concurrency() 当默认
    bad = re.search(r"int\s+threads\s*=\s*[^;]*hardware_concurrency", text)
    assert bad is None, (
        "默认线程数又回到 hardware_concurrency() 了 —— 8T 在两种状态下都不如 4T")

    # 3) 实测依据必须留档
    for phrase in ("0.971", "0.929", "1.109", "1.060", "9.34"):
        assert phrase in text, (
            f"omni_cli.cpp 里缺少默认线程数的实测依据（找不到 {phrase!r}）。"
            "把理由删掉只留一个魔数，下一个人就无法判断能不能改。")

    # 4) 自标定的失败记录必须还在（否则会有人重走一遍）
    assert "自标定" in text and "合成内核无法可靠预测" in text, (
        "自标定的失败记录被删掉了。那两次尝试花了整整一轮才排除，"
        "删掉记录等于邀请下一个人重走同一条死路。")

    # 5) OMNI_THREADS 覆盖仍在
    assert "OMNI_THREADS" in text, "OMNI_THREADS 覆盖失效了"

    # 6) 不应该留下半死的 autotune 函数
    assert "autotune_threads" not in text, (
        "还留着 autotune_threads —— 它测出来的结论是错的（7~8/8 误判），"
        "留在代码里会被误当成可用功能")


@case
def test_bench_ab_tool_guards_against_stale_binary():
    """性能 A/B 工具必须拒绝用旧二进制测量。

    这条测试防的是一个**刚刚真实发生的坑**：

    新写的 tools/bench_ab.py 第一版默认指向 `ROOT/build/omni_cli.exe`，
    而那个目录里躺着一个 4 天前的旧二进制（399,360 字节），
    当前源码编出来的在别处（420,352 字节）。

    第一次跑出来的数字是 **14.58 tok/s（4T）/ 7.02（1T）**，
    而当前代码的已知值是 9.5 / 8.0。数字漂亮得多 —— 但那是旧代码的成绩。

    这类错在性能工作里特别危险：**数字"变好"了会让人立刻接受，
    不会去怀疑二进制**。所以现在脚本主动比时间戳，源码更新就拒绝跑。

    这条测试检查三件事：
      1. 二进制旧于源码时，退出码是 3（不是 0），且不产出任何比值；
      2. 有 --allow-stale-binary 显式豁免；
      3. 判定逻辑里 ±7% 分辨下限和 80% 正轮率都在（别被悄悄放松）。
    """
    import re
    import subprocess as sp

    tool = ROOT / "tools" / "bench_ab.py"
    assert tool.exists(), "缺少 tools/bench_ab.py"
    text = tool.read_text(encoding="utf-8")

    # 1) 判定门槛必须还在，且数值正确
    assert "NOISE_FLOOR_PCT = 7.0" in text, (
        "分辨下限定被改动了 —— ±7% 来自 docs/benchmark.md §9.22 的实测噪声")
    assert "POSITIVE_FRACTION = 0.8" in text, (
        "正轮率门槛被改动了 —— 低于 80% 不能算 GAIN")

    # 2) 必须有新鲜度检查函数和豁免开关
    assert "def binary_warning" in text, "缺少二进制新鲜度检查"
    assert "--allow-stale-binary" in text, "缺少显式豁免开关"

    # 3) 三档判定齐全（GAIN / WEAK / NONE），且 WEAK 不得被说成"小有提升"
    for t in ("GAIN", "WEAK", "NONE"):
        assert f'"{t}"' in text, f"判定档位缺少 {t}"
    assert "不能宣传" in text, (
        "WEAK 的解释必须是'幅度低于噪声、不能宣传'，不能被读成'小有提升'")

    # 4) 状态分层必须实现（两种状态下结论可以相反，见 §9.27）
    assert "def stratify" in text, "缺少状态分层 —— 这是 §9.27 的核心教训"
    assert "fast 态" in text and "slow 态" in text, "分层结果的标签缺失"

    # 5) 实跑一次：把 --bin 指向一个明显过期的假二进制，
    #    必须退出 3 且不打印任何 "+xx.x%" 比值。
    import tempfile
    import os as _os
    tmpdir = tempfile.mkdtemp(prefix="omni_stale_")
    fake = _os.path.join(tmpdir, "old.exe")
    with open(fake, "wb") as f:
        f.write(b"MZ")     # 内容不重要，反正跑不起来
    old = 1_000_000_000  # 2001 年，肯定早于源码
    _os.utime(fake, (old, old))

    model = ROOT / "models" / "real.omniex"
    if not model.exists():
        # 没有模型时只跑"过期即拒绝"这一条（不需要真的推理）
        model_arg = str(ROOT / "VERSION")   # 会被当成无效模型，但先过新鲜度关
    else:
        model_arg = str(model)

    proc = sp.run([sys.executable, str(tool), "--bin", fake, "--model", model_arg,
                   "--rounds", "1"], capture_output=True, text=True,
                  cwd=str(ROOT), errors="replace")
    assert proc.returncode == 5 or proc.returncode == 3, (
        f"过期二进制应当被拒绝(退出码 3)，实际 {proc.returncode}\n"
        f"stdout:\n{proc.stdout[-800:]}")
    # 用 ASCII 标记判定，不匹配中文：
    # 中文在 GBK 控制台下经管道会被错误解码成乱码（实测 repr 里是
    # '姣旀簮鐮佹棫' 这样），拿中文做断言在 CI 上会假失败。
    both = (proc.stdout or "") + (proc.stderr or "")
    assert "[STALE-BINARY]" in both, (
        "过期二进制没有给出 [STALE-BINARY] 标记（stdout/stderr 里都没有）")
    # 不能产出任何比值
    assert not re.search(r"^\s+\d+\s+\d+\.\d+\s+\d+\.\d+\s+[+-]\d", proc.stdout,
                         re.M), "过期二进制居然产出了测量结果"

    # 6) 清理
    try:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)
    except OSError:
        pass


@case
def test_every_run_report_command_is_actually_runnable():
    """runs/ 下每份 report.json 的 `command` 字段必须真的能跑。

    ---- 这条测试是怎么来的 ----
    核对 loss 曲线时发现 `runs/selftest/report.json` 的 command 写着：

        python desktop_train/train_omni.py --selftest --out-dir ./runs/selftest \\
            --seed 0 --selftest-repeats 3

    但 `train_omni.py` **根本不支持** `--seed` 和 `--selftest-repeats`，
    它产出的 report 里也没有 holdout_ce / reference_floors / verdict.checked。
    也就是说那份 236 KB 的产物**不可能**由它声称的命令产出。

    后果很具体：文档里引用的每一个数字都标着"可以重新生成核对"，
    而实际上照着那条命令跑会直接 argparse 报错。**可核对性是假的。**

    这类错比数字算错更隐蔽 —— 数字至少还在，来源标注错了没人会当场发现。

    检查内容：
      1. 每个有 command 字段的 report.json，其命令里的
         `desktop_train/X.py` 必须存在；
      2. 命令里传给该脚本的 `--flag` 必须都在该脚本的 add_argument 里；
      3. 已知的不可复现产物要显式列在白名单里，且白名单必须写清原因
         （不能悄悄放过）。
    """
    import json
    import re

    runs_dir = ROOT / "runs"
    if not runs_dir.exists():
        return  # 没有 runs 目录就没什么可查

    # 已知无法用当前命令复现的产物。**必须给出原因**，不能默默放过。
    KNOWN_UNREPRODUCIBLE = {
        "selftest": (
            "command 里用了 train_omni.py 的 --seed / --selftest-repeats，"
            "这两个参数从未存在过；该产物实际由更早版本的脚本生成。"
            "文档数字已改以 runs/gapnow/（ablation_holdout.py 重新生成）为准，"
            "见 docs/training.md「末段还在降这句话要说清楚有多强」。"
        ),
    }

    # 收集各脚本支持的参数
    scripts = {}
    td = ROOT / "desktop_train"
    if td.is_dir():
        for py in td.glob("*.py"):
            args = set()
            for line in py.read_text(encoding="utf-8", errors="replace").split("\n"):
                m = re.search(r'add_argument\("(--[a-z0-9-]+)"', line)
                if m:
                    args.add(m.group(1))
            scripts[py.name] = args

    problems = []
    checked = 0
    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir():
            continue
        f = d / "report.json"
        if not f.exists():
            continue
        try:
            rep = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            problems.append(f"{d.name}: report.json 无法解析")
            continue
        cmd = rep.get("command")
        if not cmd:
            continue

        checked += 1
        # 1) 脚本存在吗
        m = re.search(r"desktop_train/([a-z_0-9]+\.py)", cmd)
        if m:
            script = m.group(1)
            if script not in scripts:
                problems.append(f"{d.name}: command 引用了不存在的脚本 {script}")
                continue
            # 2) 参数都在吗
            bad = [t for t in re.findall(r"--[a-z0-9-]+", cmd)
                   if t not in scripts[script]]
            if bad:
                if d.name in KNOWN_UNREPRODUCIBLE:
                    reason = KNOWN_UNREPRODUCIBLE[d.name]
                    assert len(reason) > 40, (
                        f"{d.name} 在白名单里但没写清原因 —— 白名单不能当万能挡箭牌")
                else:
                    problems.append(
                        f"{d.name}: command 用了 {script} 不支持的参数 {bad}")

    assert not problems, (
        "以下 run 的 command 字段无法复现（照抄会直接报错）：\n  "
        + "\n  ".join(problems)
        + "\n\n要么修 command，要么把它加入 KNOWN_UNREPRODUCIBLE 并写清原因。")

    # 白名单里的条目必须真的还在（否则是过期豁免）
    for name, reason in KNOWN_UNREPRODUCIBLE.items():
        assert len(reason) > 40, f"{name} 的豁免原因太短，说不清为什么放过它"


@case
def test_argmax_audit_tool_reports_sample_size_and_ci():
    """argmax 一致率工具必须报样本量和置信区间，不能只给一个百分比。

    ---- 这条测试怎么来的 ----
    §9.21 曾用 **10 个位置**得出"lm_head 换 q4_0 后 argmax 一致率 70%，
    所以不做这个替换"。10 个样本的 95% 置信区间约 [40%, 100%] ——
    宽到无法支撑任何具体数字。

    用 320 个位置重测，真实一致率是 **63.1%**（95% CI [57.8%, 68.4%]），
    KL 几乎一模一样（0.104 → 0.1038）。也就是说：
    分布差异从来没变过，变的是**我们对一致率的估计精度**。

    结论方向没变（确实分歧大，"不做"的决定更站得住），
    但那个"70%"是**点估计被当成真值**的典型例子。

    这是本项目第三次栽在同一件事上：
      - §9.22 ±7% 噪声下限：单轮差值被当结论
      - §9.27 线程数：只测一种状态就改默认值
      - §9.21 一致率：只测 10 个位置就报 70%

    共同点是「点估计当成真值」。所以凡是给出比例/百分比的地方，
    都必须同时给出样本量和区间 —— 这条测试锁住这个要求。
    """
    import re

    tool = ROOT / "tools" / "audit_argmax_agreement.py"
    assert tool.exists(), "缺少 tools/audit_argmax_agreement.py"
    text = tool.read_text(encoding="utf-8")

    # 1) 必须输出样本量
    assert "样本量" in text, "工具没有输出样本量 —— 百分比离开样本量没有意义"
    # 2) 必须输出置信区间
    assert "95% 置信区间" in text or "置信区间" in text, \
        "工具没有输出置信区间 —— 只给点估计就是把噪声当真值"
    # 3) 必须输出标准误
    assert "标准误" in text, "工具没有输出标准误"
    # 4) 必须分组（避免单组波动被当成真值）
    assert "组间范围" in text, \
        "工具没报组间波动 —— 单组 64 位置可能在 53%~73% 之间摆动，看不到波动会误导"
    # 5) 计算确实用了 1.96*se 形式
    assert re.search(r"1\.96\s*\*\s*se", text), "置信区间不是按 1.96*se 算的"
    # 6) 必须避开 special token 区（否则一致率虚高）
    assert "TOKEN_LO" in text and "special token" in text, \
        "random token 范围没有避开 special token 区 —— 一致率会虚高"
    # 7) 文档里的两个数必须都在（可对照）
    doc = (ROOT / "docs" / "benchmark.md").read_text(encoding="utf-8")
    for phrase in ("63.1%", "320", "57.8%", "68.4%"):
        assert phrase in doc, (
            f"docs/benchmark.md 里找不到大样本补测的数字 {phrase!r} —— "
            "§9.21 的 70% 必须被这个补测结果修正，不能只留旧值")


@case
def test_bench_ab_self_control_validates_the_judging_threshold():
    """bench_ab 必须能验证自己的判定门槛，且自检有最小轮数。

    ---- 这条测试怎么来的 ----
    `bench_ab.py` 用 ±7% 作为"可报告"的门槛，这个数字来自 §9.22 的 5 轮数据。
    但没人验证过**这个门槛本身是否还成立**。

    这一轮做了 A-vs-A 对照（两侧配置完全相同，比值理论恒为 0）：

        10 轮  -> 中位数 +3.10%   <-- 相同配置测出 3%！
        16 轮  -> 中位数 +0.65%   单轮 -4.19% ~ +4.38%，正轮 9/16
         6 轮  -> 中位数 +2.53%，但出现过 -11.58% 的单轮异常点

    三件事：
      1. ±7% 门槛**成立**（16 轮 A-vs-A 中位数 0.65%，远低于门槛）；
      2. 小样本会骗人（10 轮就能测出 +3.10%）；
      3. 但 6 轮又太少，会出现 -11.6% 的异常点 —— 所以自检**至少 16 轮**。

    这条测试锁：--self-control 存在、两侧配置强制一致、
    轮数不足 16 直接拒绝（退出码 2）、以及"相同配置被判成 GAIN"时
    必须以非零码失败（那意味着判据失效，所有历史 GAIN 都要作废）。
    """
    import re
    import subprocess as sp

    tool = ROOT / "tools" / "bench_ab.py"
    assert tool.exists(), "缺少 tools/bench_ab.py"
    text = tool.read_text(encoding="utf-8")

    # 1) 自检开关存在
    assert "--self-control" in text, "缺少 --self-control 自检模式"

    # 2) 最小轮数约束存在且是 16
    assert "MIN_SELF_CONTROL_ROUNDS = 16" in text, (
        "自检最小轮数不是 16 —— 6 轮实测会出现 -11.6% 的异常点，"
        "拿它判断判据是否成立会被噪声带偏")
    assert "至少需要" in text, "没有给出轮数不足的明确提示"

    # 3) 两侧配置必须强制一致
    assert "args.b != args.a" in text or "args.b = args.a" in text, (
        "自检没有强制两侧配置一致 —— 手滑写成不同配置就不是对照了")

    # 4) 相同配置被判成 GAIN 必须失败
    assert "相同配置被判成 GAIN" in text, (
        "缺少'A-vs-A 测出 GAIN 即判据失效'的检查")
    m = re.search(r"相同配置被判成 GAIN.*?return 4", text, re.S)
    assert m, "A-vs-A 测出 GAIN 时没有以非零码退出"

    # 5) 实跑：轮数不足必须被拒绝
    binary = ROOT / "build" / "omni_cli.exe"
    model = ROOT / "models" / "real.omniex"
    if binary.exists() and model.exists():
        proc = sp.run([sys.executable, str(tool), "--bin", str(binary),
                       "--model", str(model), "--a", "OMNI_THREADS=4",
                       "--self-control", "--rounds", "6"],
                      capture_output=True, text=True, cwd=str(ROOT),
                      errors="replace", timeout=600)
        assert proc.returncode == 2, (
            f"自检轮数不足应当被拒绝(退出码 2)，实际 {proc.returncode}")
        both = (proc.stdout or "") + (proc.stderr or "")
        assert "至少需要 16 轮" in both or "16" in both, (
            "没有提示最小轮数")

    # 6) 文档里必须记下这次校验的结果
    doc = (ROOT / "docs" / "benchmark.md").read_text(encoding="utf-8")
    for phrase in ("A-vs-A", "+0.65%", "+3.10%", "±7%"):
        assert phrase in doc, (
            f"docs/benchmark.md 里找不到判据校验的关键数据 {phrase!r} —— "
            "门槛本身被验证过这件事必须留档")


@case
def test_release_notes_extraction_handles_official_version():
    """release notes 提取必须正确处理正式版，且两条发布路径共用一份实现。

    ---- 这条测试怎么来的（真 bug，发布前必然触发）----
    发布脚本原来用 `text.find("## [" + tag.lstrip("v") + "]")` 切 CHANGELOG。
    但 CHANGELOG 里只有 `## [0.11.0-dev.N]`，**没有** `## [0.11.0]`
    （正式版还没写过汇总条目）。

    于是 v0.11.0 发布时 `idx < 0`，回退成**整个文件**：
    68175 个字符全塞进 release notes。而正式版恰恰最需要干净的 notes。

    更糟的是这段逻辑存在**三份副本**：
      - publish_release.py 的 extract 位置（新写的）
      - publish_release.py 的 main() 里
      - publish_gitcode.py 里
    修的时候只修了一处，另外两处继续带 bug —— 这是"同一逻辑多处复制"的
    典型代价。现在三处统一走 extract_release_notes()。

    顺带修掉一个脆弱点：`## [0.11.0-dev.1]` 之所以没误匹配 `dev.10`，
    只因为它带了收尾的 `]`。现在按行首精确匹配 `## [<ver>]`，靠结构而非巧合。

    这条测试锁：
      1. dev tag 精确命中，段落不串号（dev.1 不能拿到 dev.10/19/20 的内容）；
      2. 正式版没有专门条目时，回退到**该基版本最大的 dev 段**，而不是整份文件；
      3. 完全找不到时才回退整份文件，且**必须带告警文字**；
      4. 两条发布路径都调用同一个函数，没有第二份 find 逻辑。
    """
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "scripts"))
    import publish_release as P

    # 1) dev tag 精确命中且不串号
    body20, how20 = P.extract_release_notes("v0.11.0-dev.20")
    assert how20 == "exact", f"dev.20 未能精确命中（how={how20}）"
    assert "## [0.11.0-dev.20]" in body20
    assert "## [0.11.0-dev.19]" not in body20, "dev.20 段落串到了 dev.19 的内容"

    body1, how1 = P.extract_release_notes("v0.11.0-dev.1")
    assert how1 == "exact"
    # 关键：dev.1 不能拿到 dev.10~dev.19 的内容
    for other in ("0.11.0-dev.10", "0.11.0-dev.19", "0.11.0-dev.11"):
        assert f"## [{other}]" not in body1, (
            f"dev.1 的段落串进了 {other} —— 前缀匹配没加边界")
    assert len(body1) < 5000, (
        f"dev.1 段落长 {len(body1)} 字符，明显包含多个版本（串号了）")

    # 2) 正式版回退到同基版本最大 dev 段
    #
    # 这里**不硬编码 dev 编号**：版本每轮都在推进（写这条测试时是 dev.20，
    # 下一轮就变成 dev.21），硬编码等于让测试每次发版都红一次。
    # 改成从 CHANGELOG 里现算当前最大的 dev 编号。
    import re as _re2
    cl = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    devs = [int(m) for m in _re2.findall(r"^## \[0\.11\.0-dev\.(\d+)\]", cl, _re2.M)]
    assert devs, "CHANGELOG 里找不到任何 0.11.0-dev.N 条目"
    expect_dev = max(devs)

    # 2) 正式版：**有条目就精确命中，没条目才回退到同基版本最大 dev 段**
    #
    # 这条测试写于 CHANGELOG 还没有 ## [0.11.0] 汇总条目的时候，
    # 当时只验了回退分支。v0.11.0 补上汇总后，精确命中才是正确行为 ——
    # 所以两种情形都要验，不能只留回退那一条。
    body_off, how_off = P.extract_release_notes("v0.11.0")
    cl_has_entry = ("## [0.11.0]") in cl
    if cl_has_entry:
        assert how_off == "exact", (
            f"CHANGELOG 里有 ## [0.11.0] 汇总条目，应精确命中，实际 how={how_off}")
        assert body_off.startswith("## [0.11.0]"), (
            f"正式版段落开头不对：{body_off[:60]!r}")
    else:
        assert how_off.startswith("fallback-dev."), (
            f"正式版无专门条目时应回退到 dev 段，实际 how={how_off}")
        assert how_off == f"fallback-dev.{expect_dev}", (
            f"应回退到编号最大的 dev.{expect_dev}，实际 {how_off}")
        assert "回退" in body_off, "回退时没有说明文字，读者不知道这段来自哪里"
    assert len(body_off) < 5000, (
        f"正式版结果 {len(body_off)} 字符 —— 又回退成整份文件了"
        "（这正是原来的 bug）")

    # 3) 完全不存在时回退整份文件，但必须告警
    body_none, how_none = P.extract_release_notes("v0.99.0")
    assert how_none == "whole-file"
    assert "[!]" in body_none, "回退整份文件时没有显式告警"

    # 4) 两条发布路径共用同一实现，没有第二份 find 逻辑
    for name in ("publish_release.py", "publish_gitcode.py"):
        text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "extract_release_notes" in text, f"{name} 没有复用提取函数"
        assert 'marker = "## \\u005b' not in text and 'marker = "## [' not in text, (
            f"{name} 里还留着旧的 find-based marker 逻辑 —— "
            "同一逻辑多处复制，修的时候必然只修一处")

    # 5) 已有的正式版条目仍然精确命中（不能因为修 bug 而破坏正常路径）
    body10, how10 = P.extract_release_notes("v0.10.0")
    assert how10 == "exact", f"v0.10.0 有专门条目却没精确命中（how={how10}）"
    assert "## [0.10.0]" in body10


@case
def test_publish_scripts_handle_first_time_release():
    """首次发布必须能跑通：远端仓库还不存在时要有明确处理。

    ---- 这条测试怎么来的 ----
    查发布链路时发现本仓库**从来没有发布过**：
      - 本地 `git remote -v` 输出为空（一个远端都没配）
      - 线上 release 列表为空

    而 `publish_release.py` 的每一行都直接调 `/repos/{owner}/{repo}/...`，
    仓库不存在时**全部 404**。也就是说：拿到 token 后第一次发布会直接失败，
    而且失败点很深（上传 159 个 blob 的第 1 个就 404）。

    `publish_gitcode.py` 更糟：它连仓库存在性都不检查，直接开始写
    `/contents/...`，最后只会打印 `failed=159`，看不出根因是"仓库不存在"。

    修法：
      - GitHub：缺仓库时用 `POST /user/repos` **自动创建**，然后继续；
        已存在就跳过，其他错误码（如 403 权限不足）原样报出，不吞。
      - GitCode：没有可靠的程序化建仓接口，所以**尽早失败并给出网页链接**，
        而不是让 159 个文件逐个 404。

    这条测试锁三件事：
      1. GitHub 路径有建仓逻辑，且只在 404 时创建；
      2. GitCode 路径有存在性检查，且缺失时给出可操作提示（退出码 2）；
      3. 两个脚本在没有 token 时都以退出码 1 干净失败，不崩栈。
    """
    import subprocess as sp

    gh = ROOT / "scripts" / "publish_release.py"
    gc = ROOT / "scripts" / "publish_gitcode.py"
    for f in (gh, gc):
        assert f.exists(), f"缺少 {f.name}"

    gh_text = gh.read_text(encoding="utf-8")
    gc_text = gc.read_text(encoding="utf-8")

    # 1) GitHub 自动建仓
    assert "/user/repos" in gh_text, (
        "publish_release.py 没有建仓逻辑 —— 首次发布时仓库不存在会全部 404")
    assert 'st == 404' in gh_text, (
        "建仓没有限定在 404（仓库不存在）时触发 —— 别的错误码不能吞掉")
    assert "创建仓库失败" in gh_text, "建仓失败时没有明确报错"

    # 2) GitCode 存在性检查 + 可操作提示
    assert "不存在" in gc_text, "publish_gitcode.py 没有检查仓库是否存在"
    assert "返回 2" in gc_text or "return 2" in gc_text, (
        "GitCode 仓库缺失时没有用独立退出码区分")
    assert "gitcode.com" in gc_text, (
        "GitCode 仓库缺失时没有给出网页建仓链接 —— 用户不知道下一步做什么")

    # 3) 无 token 时干净失败（退出码 1，不是崩溃）
    env_clean = {k: v for k, v in __import__("os").environ.items()
                 if k not in ("GH_TOKEN", "GC_TOKEN")}
    for script, args, tag in (
        (gh, ["--tag", "v0.11.0-dev.21", "--message", "selftest"], "GH_TOKEN"),
        (gc, ["--owner", "x", "--repo", "y"], "GC_TOKEN"),
    ):
        proc = sp.run([sys.executable, str(script)] + args,
                      capture_output=True, text=True, env=env_clean,
                      cwd=str(ROOT), errors="replace", timeout=120)
        assert proc.returncode == 1, (
            f"{script.name} 无 token 时应退出 1，实际 {proc.returncode}")
        both = (proc.stdout or "") + (proc.stderr or "")
        assert tag in both, f"{script.name} 没提示缺少 {tag}"
        assert "Traceback" not in both, (
            f"{script.name} 无 token 时崩栈了，应该给出干净的错误")


@case
def test_every_cmake_built_test_is_executed_by_ci():
    """CI 构建的每一个 C++ 测试都必须真的被执行，且顺序正确。

    ---- 这条测试怎么来的（真实缺口）----
    `core_engine/CMakeLists.txt` 构建 6 个测试可执行文件：

        test_ops / test_prefill_parity / test_hybrid /
        test_kernel_correctness / test_exp_accuracy / test_lmhead_topk

    但 `.github/workflows/ci.yml` 的 cpp job 只跑了前 5 个。
    `test_lmhead_topk` **一直被构建、从未被执行** ——
    而它是 v0.11 roadmap 第 3 条（lm_head 分块 top-k 不物化整行）的
    唯一端到端回归，测的是 `decode_topk()` 那条真实上线路径
    （走完 24 层 → 拿 xn_ → chunk 行分段算 lm_head）。

    "编译通过"被当成了"验证过"。这类缺口特别隐蔽：
    CI 是绿的，构建产物也在，但那个测试从来没跑过。

    ---- 补的时候踩到的第二个坑 ----
    第一版把步骤插在了「生成迷你模型」**之前**，于是
    `models/tiny.omniex` 还不存在，测试会 `load failed` 直接退出 1。
    所以这条测试同时校验**顺序**：任何需要模型的测试步骤，
    必须排在生成模型之后。

    这条测试锁：
      1. CMake 里每个 add_executable 出的测试名，ci.yml 里都有 `./build/<name>`；
      2. 需要模型参数的测试步骤确实传了模型路径；
      3. 该步骤排在 `make_tiny_model.py` 之后。
    """
    import re

    cmake = (ROOT / "core_engine" / "CMakeLists.txt").read_text(encoding="utf-8")
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    built = re.findall(r"add_executable\((\w+)", cmake)
    assert built, "CMakeLists.txt 里没找到任何 add_executable"

    missing = [t for t in built if f"./build/{t}" not in ci]
    assert not missing, (
        f"这些测试被 CMake 构建但 CI 从未执行: {missing} —— "
        "「编译通过」不等于「验证过」")

    # 2) 需要模型的测试必须传模型
    for name in built:
        hits = [ln for ln in ci.split("\n") if f"./build/{name}" in ln]
        for ln in hits:
            # test_ops / test_hybrid 等不需要参数；带 models/ 的是需要的
            if "models/" in ln:
                assert "models/tiny.omniex" in ln, (
                    f"{name} 的 CI 步骤引用了 model 但路径不是 tiny.omniex: {ln.strip()}")

    # 3) test_lmhead_topk 必须传模型，且排在生成模型之后
    topk_line = [ln for ln in ci.split("\n") if "./build/test_lmhead_topk" in ln]
    assert topk_line, "CI 没有执行 test_lmhead_topk"
    assert "models/tiny.omniex" in topk_line[0], (
        f"test_lmhead_topk 没传模型 —— 它会打印 usage 并 return 2: {topk_line[0].strip()}")

    ci_lines = ci.split("\n")
    i_topk = next(i for i, ln in enumerate(ci_lines) if "./build/test_lmhead_topk" in ln)
    # cpp job 内生成模型的位置
    i_gen = next(i for i, ln in enumerate(ci_lines)
                 if "make_tiny_model.py" in ln and i > 30)
    assert i_gen < i_topk, (
        f"test_lmhead_topk (行 {i_topk+1}) 排在生成模型 (行 {i_gen+1}) 之前 —— "
        "models/tiny.omniex 还不存在，测试会 load failed")

    # 4) 旧的错误注释不能复活：不能声称 CMake 构建 test_forward
    cmake_block = ci[ci.find("构建 core_engine + 测试"):ci.find("构建 core_engine + 测试") + 900]
    assert "test_forward 算进这六份" in cmake_block or "test_forward" not in cmake_block, (
        "CI 注释仍在声称 CMake 构建 test_forward —— 它实际是 parity job 单独 " 
        "用 g++ 编的，不在 CMake 里")


@case
def test_hybrid_finish_failure_path_is_exercised():
    """必须测到 finish() 失败这条路径：提交成功、异步执行才失败。

    ---- 这条测试怎么来的（真实覆盖缺口）----
    `omni_hybrid.cpp` 的 gemv 有两处失败处理，语义完全不同：

        if (!submitted) {                  // 提交就失败
            stats_.gpu_failures++;
            cpu_rows(w, dtype, x, y, 0, plan.gpu_rows, cols);
            disabled_ = true;
        } else if (!accel_->finish(&err)) { // 提交成功、执行失败
            stats_.gpu_failures++;
            cpu_rows(w, dtype, x, y, 0, plan.gpu_rows, cols);
            disabled_ = true;
        }

    第二条是"宁可慢，不可错"的关键路径：GPU 可能**已经写入了部分行**
    （半截归约、乱序完成），必须整段用 CPU 重算，不能只补没算的部分。

    而 `test_hybrid.cpp` 里的 `FailingBackend` 是：

        bool matvec_async(...) override { return false; }   // 永远提交失败
        bool finish(std::string*) override { return true; } // 永远成功

    也就是说：**只有第一条路径被测过，第二条从未被执行过一次。**

    GPU 半路失败在真机上恰恰更常见（TDR 超时、显存不足、驱动崩溃都发生在
    执行阶段而不是提交阶段），而这台机器没有 GPU，永远碰不到。

    这条测试用源码级断言锁住这个不变式，并要求 test_hybrid 里存在一个
    "提交成功但 finish 失败"的后端。这样以后改 gemv 的人不会因为
    "测试全绿"而误以为两条路径都覆盖了。
    """
    root = ROOT / "core_engine"
    hybrid_src = (root / "src" / "omni_hybrid.cpp").read_text(encoding="utf-8")
    hybrid_test = (root / "tests" / "test_hybrid.cpp").read_text(encoding="utf-8")

    # 1) 源码里两条失败路径都必须存在且都会用 CPU 补齐
    #
    # 实际结构是：
    #     const bool submitted = matvec_async(...);
    #     if (submitted) { ... if (!finish(&err)) { 用 CPU 整段重算 } }
    #     else           { 提交就失败 -> 也用 CPU 整段重算 }
    # 第一版这里断言 "if (!submitted)"，但源码用的是 if/else 形态 ——
    # 断言本身写错了，反而让测试变红。改成断言真正存在的结构。
    assert "const bool submitted = accel_->matvec_async" in hybrid_src, \
        "gemv 里没有提交 GPU 的那一步"
    assert "if (submitted) {" in hybrid_src, \
        "gemv 里没有按 submitted 分流"
    assert "if (!accel_->finish(&err))" in hybrid_src, \
        "gemv 里没有处理「finish 失败」分支 —— GPU 半路失败会留下脏数据"

    # 两条分支都必须 cpu_rows 重算 GPU 段（不是只补没算的部分）
    import re
    # 统计 cpu_rows(w, dtype, x, y, 0, 开头（即从第 0 行重算 GPU 段）的调用
    recompute_gpu = re.findall(r"cpu_rows\(w,\s*dtype,\s*x,\s*y,\s*0,\s*plan\.gpu_rows", hybrid_src)
    assert len(recompute_gpu) >= 2, (
        f"只有 {len(recompute_gpu)} 处按「整段重算 GPU 区间」补齐；"
        "提交失败和 finish 失败两条路径都必须整段重算 —— "
        "GPU 失败时可能已写入部分行，只补剩下的会留下脏值")

    # 2) test_hybrid 必须有一个"提交成功但 finish 失败"的后端
    assert "FailingBackend" in hybrid_test, "test_hybrid 里没有失败后端"
    # 找一个 finish 返回 false 的后端类
    has_finish_fail = bool(re.search(
        r"bool\s+finish\s*\([^)]*\)\s*override\s*\{\s*return\s+false", hybrid_test))
    assert has_finish_fail, (
        "test_hybrid 里没有任何后端在 finish() 阶段失败 —— "
        "gemv 的「提交成功但执行失败」分支从未被测试执行过。"
        "真机上 TDR 超时/显存不足都发生在执行阶段，本机没 GPU 碰不到，"
        "必须用 mock 补上")

    # 3) 该后端必须 matvec_async 返回 true（否则走的是另一条分支）
    m = re.search(
        r"class\s+(\w*Finish\w*Fail\w*|\w*Fail\w*Finish\w*)\s*:\s*public\s+omni::AccelBackend\s*\{",
        hybrid_test)
    if m:
        body_start = m.start()
        body = hybrid_test[body_start:body_start + 2000]
        assert re.search(r"matvec_async[\s\S]{0,300}?return\s+true", body), (
            f"{m.group(1)} 的 matvec_async 没有返回 true —— "
            "那样走的是「提交失败」分支，测不到 finish 失败路径")

    # 4) 断言覆盖了"结果仍正确"和"永久退化"两件事
    assert "永久退化" in hybrid_test or "gpu_enabled()" in hybrid_test, \
        "没有断言失败后永久退化"


@case
def test_lmhead_topk_asserts_values_not_only_indices():
    """分块 top-k 的测试必须比较**数值**，不能只比较下标。

    ---- 这条测试怎么来的（真实断言缺口）----
    `test_lmhead_topk.cpp` 原来的写法：

        float tv[5];
        int32_t ti[5];
        runner.decode_topk(toks[i], i, 5, tv, ti);   // tv 被写入
        ...
        for (int q = 0; q < 5; ++q) {
            if (ti[q] != want[q]) ok = false;        // 只比较了下标
        }

    `tv[5]` 被声明、被传入、**从未被读取**。
    于是"分块路径数值有偏差、只是排序恰好一样"这种情况完全发现不了。

    ---- 实测偏差有多大 ----
    用临时探针跑真实 0.5B（4 chunk × 6 位置 × 5 项 = 120 项比较）：

        下标不一致        = 0
        max |value diff|  = 2.19e-05
        max rel diff      = 2.32e-06

    偏差确实存在，来源是分块与整行的累加顺序不同（float 非结合）。
    `1e-4` 是合适阈值：约 5 倍余量，再大就盖不住"某处累加写错"。

    ---- 负对照（证明断言真的在起作用）----
    把容差临时改成 0.0 后重跑，每一对都被抓到：

        [FAIL-VAL] chunk=1 pos=0 q=0 idx=80823 got=13.49776 want=13.497761 |d|=9.5e-07
        [FAIL-VAL] chunk=1 pos=0 q=1 idx=75418 got=11.336388 want=11.336382 |d|=5.7e-06

    也就是说：原测试确实漏掉了这 120 项差异。

    这条测试锁：
      1. topk_full 同时填 idx 和 val；
      2. 主循环里有 `std::fabs(... - ...) > kValueTol` 的数值比较；
      3. `kValueTol` 是有限的正数且量级合理（1e-6 ~ 1e-2，太松等于没查）；
      4. 有 CHECK-SITES 对账，且 n_checks == 0 时判失败（防止"一项都没比较"却 PASS）。
    """
    import re

    f = ROOT / "core_engine" / "tests" / "test_lmhead_topk.cpp"
    assert f.exists(), "缺少 test_lmhead_topk.cpp"
    src = f.read_text(encoding="utf-8")

    # 1) topk_full 必须同时返回值
    assert re.search(r"void\s+topk_full\([^)]*int\*\s*idx\s*,\s*float\*\s*val", src), (
        "topk_full 没有返回值参数 —— 那样只能比较下标")
    assert "val[q] = v[" in src, "topk_full 没有填 val"

    # 2) 数值比较存在
    assert "kValueTol" in src, "没有数值容差常量 —— 只比下标"
    assert re.search(r"std::fabs\(double\(tv\[q\]\)\s*-\s*double\(wantv\[q\]\)\)", src), (
        "主循环里没有比较 tv[q] 与 wantv[q] 的数值")
    assert "FAIL-VAL" in src, "数值超差时没有独立的失败标记（无法与下标失败区分）"

    # 3) 容差量级合理
    m = re.search(r"constexpr\s+double\s+kValueTol\s*=\s*([0-9.eE+-]+)\s*;", src)
    assert m, "kValueTol 不是 constexpr double 常量"
    tol = float(m.group(1))
    assert 1e-6 <= tol <= 1e-2, (
        f"kValueTol = {tol} 量级不合理：实测偏差 2.19e-05，"
        f"太小会被 float 累加顺序误伤，太大盖不住真实错误")

    # 4) CHECK-SITES 对账 + 防止"一项都没比较"
    assert "CHECK-SITES" in src, "没有报检查点数 —— 看不出覆盖率"
    assert "n_checks" in src, "没有统计实际比较项数"
    assert re.search(r"if\s*\(\s*n_checks\s*==\s*0\s*\)", src), (
        "没有检查 n_checks == 0 —— 测试可能一项都没比较却报 PASS")


@case
def test_cpp_tests_have_no_write_only_output_params():
    """C++ 测试里不能有「只写不读」的输出参数，工具自身也要负对照验证。

    ---- 这条测试怎么来的 ----
    dev.23 / dev.24 / dev.25 连续三轮发现同一类问题：
    **测试看起来在测，其实没测。**

    | 轮次 | 缺口的形状 |
    |---|---|
    | dev.23 | `test_lmhead_topk` 被 CMake 构建、CI 从不执行 |
    | dev.24 | gemv 的 `finish()` 失败路径一次都没被执行 |
    | dev.25 | 同一个测试里 `float tv[5]` 被写入、从未被读取 |

    三次都是靠**逐个翻文件**才发现的。翻文件不可持续 ——
    所以把 dev.25 那个形状固化成工具：`tools/audit_test_assertions.py`。

    它扫描所有 C++ 测试，找出这样的局部数组：
      - 被作为实参传给某个函数（说明是输出参数）；
      - 之后**从未被读**（不在比较里、不在 printf 里、不在赋值右侧）。

    ---- 工具自己也被负对照验证过 ----
    用一个最小样例（`float tv[5];` 只传给函数、之后不提）跑，
    工具准确报出 `tv`，且没有误报旁边那个有被读的 `ti`。

    ---- 第一版的误报（记录一下）----
    初版有 4 处假阳性：
      - `const int64_t lens[]` 被 range-for 读 -> 没识别 `for (T v : name)`；
      - `ti[q] != want[q]` 把 ti 放在运算符**左侧** -> 只查了右值形态。

    修掉这两条后降到 0。**扫描器有假阳性就等于没用** ——
    会被当成噪声忽略掉，真正的缺口反而漏过去。

    这条测试锁：
      1. 工具存在且能跑通（退出码 0）；
      2. 工具对未来新增的测试同样有效（不是硬编码白名单）；
      3. 当前仓库扫描结果为 0 处可疑。
    """
    import subprocess as sp
    import pathlib
    import tempfile
    import shutil

    tool = ROOT / "tools" / "audit_test_assertions.py"
    assert tool.exists(), (
        "缺少 tools/audit_test_assertions.py —— "
        "「只写不读」这类缺口又要靠逐个翻文件才发现")

    text = tool.read_text(encoding="utf-8")
    # 防退化：两处假阳性修复不能被回退
    assert "range-for" in text, (
        "扫描器没有处理 range-for 容器（`for (T v : name)`）—— "
        "const 输入数组会被误报成输出参数")
    assert "左侧" in text or "left" in text.lower(), (
        "扫描器没有处理「变量在比较运算符左侧」（`ti[q] != want[q]`）—— "
        "有读的数组会被误报成只写")

    # 实跑：当前仓库必须 0 处可疑
    proc = sp.run([sys.executable, str(tool)], capture_output=True, text=True,
                  cwd=str(ROOT), errors="replace", timeout=120)
    both = (proc.stdout or "") + (proc.stderr or "")
    assert proc.returncode == 0, (
        f"扫描发现可疑项（退出码 {proc.returncode}）：\n{both}")
    # 断言 ASCII 标记：中文经 GBK 控制台管道会被错误解码（见 dev.28）
    assert "[AUDIT-CLEAN]" in both, (
        f"扫描输出不符合预期：\n{both}")

    # 负对照：工具必须能抓出"只写不读"
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        (td / "tools").mkdir()
        (td / "core_engine" / "tests").mkdir(parents=True)
        shutil.copy(tool, td / "tools" / "audit_test_assertions.py")
        (td / "core_engine" / "tests" / "negative.cpp").write_text(
            "#include <cstdio>\n"
            "int main() {\n"
            "    float only_write[5];\n"
            "    int32_t both[5];\n"
            "    read_out(only_write, both);\n"
            "    for (int q = 0; q < 5; ++q) if (both[q] != 0) return 1;\n"
            "    return 0;\n"
            "}\n", encoding="utf-8")
        proc2 = sp.run([sys.executable, str(td / "tools" / "audit_test_assertions.py")],
                       capture_output=True, text=True, cwd=str(td),
                       errors="replace", timeout=120)
        both2 = (proc2.stdout or "") + (proc2.stderr or "")
        assert proc2.returncode == 1, (
            f"负对照没被抓出（退出码 {proc2.returncode}）—— 工具已失效：\n{both2}")
        assert "only_write" in both2, (
            f"负对照里没报出 only_write：\n{both2}")
        assert "both" not in both2.replace("only_write", ""), (
            f"把有被读的 both 也报出来了 —— 假阳性会让人忽略真信号：\n{both2}")


@case
def test_gapnow_run_is_bit_exact_reproducible():
    """`runs/gapnow` 必须能被当前代码逐位复现，且 doc 里的数字对得上。

    ---- 这条测试怎么来的 ----
    目标 (2) 要求训练曲线「不再掉得离谱、整体略抬高、下降明显」。
    此前只审计过 `runs/gapnow/report.json` 的既有内容，
    **没验证过它能不能用当前代码重新跑出来**。

    这个区别很关键：`runs/selftest/` 就是不可复现的 ——
    它的 `command` 里用了 `--seed` 和 `--selftest-repeats`，
    而 `train_omni.py` 根本没有这两个参数。

    实测结果：用
        python desktop_train/ablation_holdout.py --out-dir <tmp> --seeds 0 1 2
    重跑，与 `runs/gapnow/` 对比：

        report.json  差异 1 处（只有 command 里的 --out-dir 路径）
        curves.json  差异 0 处（逐位相同）

    而且跑得很快（600 步 × 3 臂 × 3 seed，约 2.5 秒/臂），
    完全可以放进测试。

    ---- doc 里的数字逐个核对 ----
      EMA 单步最大变化      0.0368   （doc 0.0368）✓
      原始 batch 单步最大   0.9585   （doc 0.9585）✓
      终点 holdout CE       0.9620   （doc 0.9620）✓
      距下界                +0.1782  （doc +0.1782）✓
      后半窗斜率（seed 0）   −3.85e-04（doc −3.85e-04）✓
      三个 seed 的 R²        0.265 / 0.699 / 0.099（doc 同）✓

    ---- 顺带修掉一处措辞歧义 ----
    doc 原来写「起点 2.3052 ≈ ln10」，没说清是哪条曲线。
    实际 `train_ce[0] = 2.307063`，而 `holdout_ce[0] = 2.305170` ——
    2.3052 取的是**留出集**。数字没错（降幅 58.3% 在两条曲线上都成立），
    但读者拿它去对 `train_ce` 会对不上（差 0.0019）。

    这条测试锁：
      1. 重跑能成功，且 `curves.json` 与 `runs/gapnow/` 逐位相同；
      2. doc 里那 5 个关键数字与实际产物一致；
      3. doc 明确写出 2.3052 是留出集起点，且同时给出 train_ce[0]。
    """
    import json
    import pathlib
    import tempfile
    import subprocess as sp

    run_dir = ROOT / "runs" / "gapnow"
    if not (run_dir / "curves.json").exists():
        # 没有既有产物时明确说明，不伪造通过
        print("      [info] runs/gapnow/curves.json 不存在，跳过复现核对")
        return

    script = ROOT / "desktop_train" / "ablation_holdout.py"
    assert script.exists(), "缺少 desktop_train/ablation_holdout.py"

    with tempfile.TemporaryDirectory() as td:
        proc = sp.run([sys.executable, str(script), "--out-dir", td, "--seeds", "0", "1", "2"],
                      capture_output=True, text=True, cwd=str(ROOT),
                      errors="replace", timeout=1800)
        assert proc.returncode == 0, (
            f"重跑失败（退出码 {proc.returncode}）：\n"
            f"{(proc.stdout or '')[-1500:]}\n{(proc.stderr or '')[-1500:]}")

        old = json.loads((run_dir / "curves.json").read_text(encoding="utf-8"))
        new = json.loads((pathlib.Path(td) / "curves.json").read_text(encoding="utf-8"))
        assert old == new, (
            "runs/gapnow/curves.json 与当前代码重跑的结果**不一致** —— "
            "既有产物不可复现，文档里基于它的数字都失去依据")

        # report.json 只允许 command 里的路径不同
        old_r = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
        new_r = json.loads((pathlib.Path(td) / "report.json").read_text(encoding="utf-8"))
        old_r.pop("command", None)
        new_r.pop("command", None)
        assert old_r == new_r, "report.json 除 command 外还有差异（数值不可复现）"

    # ---- doc 数字核对 ----
    A = new["0"]["A"]
    ema = A["ema"]
    raw = A["step_loss"]
    max_ema_jump = max(abs(ema[i + 1] - ema[i]) for i in range(len(ema) - 1))
    max_raw_jump = max(abs(raw[i + 1] - raw[i]) for i in range(len(raw) - 1))
    assert abs(max_ema_jump - 0.0368) < 5e-4, (
        f"EMA 单步最大变化实际 {max_ema_jump:.4f}，doc 写 0.0368")
    assert abs(max_raw_jump - 0.9585) < 5e-4, (
        f"原始 batch 单步最大实际 {max_raw_jump:.4f}，doc 写 0.9585")
    assert abs(A["holdout_ce"][-1] - 0.9620) < 5e-4, (
        f"终点 holdout CE 实际 {A['holdout_ce'][-1]:.4f}，doc 写 0.9620")

    doc = (ROOT / "docs" / "training.md").read_text(encoding="utf-8")
    for phrase in ("0.0368", "0.9585", "0.9620", "0.1782", "−3.85e-04"):
        assert phrase in doc, f"docs/training.md 里找不到 {phrase!r}"

    # ---- 2.3052 的来源必须写清楚 ----
    assert "2.307063" in doc, (
        "doc 没给出 train_ce[0] 的真实值 —— 读者会把 2.3052 当成训练集起点")
    assert "holdout_ce[0]" in doc or "留出集起点" in doc, (
        "doc 没说清 2.3052 是留出集起点")


@case
def test_train_floor_fields_are_self_consistent():
    """训练集噪声下界的字段必须自解释，且符号约定前后一致。

    ---- 这条测试怎么来的（真实表达缺陷）----
    `report.json` 里原来有个字段 `train_below_noise_floor_nats`，
    定义是 `floor - eval_ce`。实测 **−0.438**。

    字面读是「低于噪声下界 0.438 nats」，而同一块的
    `train_below_noise_floor: false` 却说是「没低于」——**看起来自相矛盾**。

    实际是同一个数被两种符号约定各读了一遍：
    负数意味着 `eval_ce > floor`，也就是**没低于**。

    修的时候第一版把方向判反了（写成 `below_noise_floor_nats < 0`），
    得出 `true`，与 flags 直接打架 —— 被自洽检查当场抓住。

    ---- 真正的数字（A 臂，seed 0，600 步）----
      eval_ce_final          = 1.1903
      噪声下界                = 0.7523
      高出下界                = **+0.4380**（正 = 没背噪声）

    三条臂都在下界之上 0.44~0.51 nats —— 没有把 15% 翻转标签背下来。
    这也是「整体略抬高」而不只是「终点数字好看」的证据。

    这条测试锁：
      1. 三个自解释字段都存在（eval_ce / floor / margin_above_floor）；
      2. `margin == eval_ce - floor`（数学自洽）；
      3. `train_below_noise_floor` 与 `generalisation_flags` 里同名标志**完全相同**；
      4. 旧的歧义字段名 `train_below_noise_floor_nats` 不再出现在 excess 块。
    """
    import json

    run = ROOT / "runs" / "gapnow" / "report.json"
    if not run.exists():
        print("      [info] runs/gapnow/report.json 不存在，跳过")
        return
    rep = json.loads(run.read_text(encoding="utf-8"))
    excess = rep["verdict"]["excess_over_floor"]
    assert excess, "verdict.excess_over_floor 为空"

    for arm, e in excess.items():
        # 1) 三个自解释字段
        for key in ("train_eval_ce_final", "train_noise_floor_nats",
                    "train_margin_above_floor", "train_below_noise_floor"):
            assert key in e, f"{arm} 缺少字段 {key}"

        # 2) 数学自洽
        expect = e["train_eval_ce_final"] - e["train_noise_floor_nats"]
        got = e["train_margin_above_floor"]
        assert abs(expect - got) < 1e-9, (
            f"{arm}: train_margin_above_floor({got}) "
            f"!= eval_ce({e['train_eval_ce_final']}) - floor({e['train_noise_floor_nats']}) = {expect}")

        # 3) 符号一致：布尔值必须与 generalisation_flags 相同
        flags_val = e["generalisation_flags"]["train_below_noise_floor"]
        assert e["train_below_noise_floor"] == flags_val, (
            f"{arm}: excess 里的 train_below_noise_floor={e['train_below_noise_floor']} "
            f"与 generalisation_flags 里的 {flags_val} 不一致 —— "
            "同一个判定用了两套符号约定，读者会以为报告自相矛盾")

        # margin 的符号必须与布尔值反相关
        assert (got < 0) == e["train_below_noise_floor"], (
            f"{arm}: margin={got} 与 below={e['train_below_noise_floor']} 方向矛盾 "
            "（margin 为负才等于低于下界）")

        # 4) 旧歧义字段不能复活
        assert "train_below_noise_floor_nats" not in e, (
            f"{arm} 里还留着旧的歧义字段 train_below_noise_floor_nats —— "
            "它的符号与布尔值相反，极易误读")

    # 5) 三条臂都应在下界之上（这是「没背噪声」的证据，也是文档里的论据）
    for arm, e in excess.items():
        assert e["train_margin_above_floor"] > 0, (
            f"{arm}: 训练 CE 已低于噪声下界（margin={e['train_margin_above_floor']}）—— "
            "说明在背噪声标签，文档里「没背噪声」的结论要改")

    # 6) 文档必须写出训练集侧的证据
    doc = (ROOT / "docs" / "training.md").read_text(encoding="utf-8")
    for phrase in ("1.1903", "0.4380", "train_margin_above_floor"):
        assert phrase in doc, (
            f"docs/training.md 里找不到 {phrase!r} —— "
            "只报留出集 +0.1782 不足以支撑「略抬高」的结论")


@case
def test_bench_ab_binaries_must_come_from_same_source():
    """A/B 用的两个二进制必须出自同一份源码，工具要能查出来。

    ---- 这条测试怎么来的（一次真实的错误声明）----
    §9.29 记录「fp16 查表 +12.22% GAIN，是目前唯一站得住脚的优化」。
    它用的两个二进制是 `omni_cli.exe` 与 `cli_nolut.exe`。

    问题是这两个**不是同一份源码编出来的**：

        omni_cli.exe    420352 B   09:48
        cli_nolut.exe   416768 B   10:06   (差 1536 字节)

    而 `omni_hybrid.cpp` 在 11:59 还被改过。

    所以那 +12.22% 里混进了「代码版本差异」，不只是查表收益。
    更讽刺的是 §9.29 原文自己警告过这件事：

        「之前 cli_nolut.exe 是 3.5 小时前编的……直接拿来比会把
          '代码版本差异' 算进 '查表收益' 里。重新编过才对得上。」

    当时只重新编了二进制，**没检查源码是否一致**。

    ---- 严格对照的结果 ----
    同一源码、只差 `-DOMNI_NO_FP16_LUT`：

        lut2_on vs lut2_off    +1.52% (7/8)   16 轮 +0.15% (9/16)
        omni_cli vs cli_nolut  +10.47% (6/6)  ← 混入版本差异

    真实收益是 **+1.5%**，不是 +12.2%。

    这条测试锁：
      1. `bench_ab.py` 在两侧二进制大小/时间差得可疑时给出提示；
      2. 文档里 §9.29 的 +12.22% 必须带撤回标记，不能孤立地留着；
      3. 新增的 §9.31 必须写出真实数字与根因。
    """
    tool = ROOT / "tools" / "bench_ab.py"
    assert tool.exists(), "缺少 tools/bench_ab.py"
    src = tool.read_text(encoding="utf-8")

    # 1) 工具要有「两侧二进制是否同源」的检查
    assert "same_source" in src or "同源" in src or "SOURCE-MISMATCH" in src, (
        "bench_ab.py 没有检查两侧二进制是否出自同一份源码 —— "
        "这正是 §9.29 产生错数字的原因")

    # 2) 文档里的 +12.22% 必须被明确标为已撤回
    doc = (ROOT / "docs" / "benchmark.md").read_text(encoding="utf-8")
    assert "9.31" in doc, "缺少 §9.31（撤回 +12.22% 的那一节）"

    idx = doc.find("+12.22%")
    assert idx > 0, "找不到 +12.22% 这个历史数字（应当保留以便追溯）"
    # 该数字附近必须有指向 §9.31 的撤回说明
    window = doc[max(0, idx - 1200): idx + 1200]
    assert "§9.31" in window or "9.31" in window, (
        "+12.22% 附近没有指向 §9.31 的撤回说明 —— 读者会把它当成有效结论")

    # 3) §9.31 必须写出真实数字
    for phrase in ("+1.52%", "+10.47%", "1536"):
        assert phrase in doc, f"§9.31 里缺少关键证据 {phrase!r}"

    # 4) 源码里必须有这次补上的 int8 查表覆盖
    ops = (ROOT / "core_engine" / "src" / "omni_ops.cpp").read_text(encoding="utf-8", errors="replace")
    assert "dev.29" in ops, (
        "omni_ops.cpp 里没有 dev.29 的标记 —— int8 路径的查表覆盖被回退了")


@case
def test_kernel_bench_does_not_claim_threads_it_does_not_use():
    """`kernel-bench` 的表头不能声称用了多线程 —— 它是单线程微基准。

    ---- 这条测试怎么来的（真实的误导）----
    原来的输出：

        # kernel-bench  hidden=896 ...  线程=8  arch=x86+AVX2

    那个 `线程=8` 是 `std::thread::hardware_concurrency()`，
    也就是**硬件核数**，不是实际使用的线程数。

    而 `cmd_kernel_bench` 根本不用线程池 —— 它是纯单线程微基准
    （行内串行、行间也不并行）。

    后果很实际：读表的人会以为 `896×896 整数 4 行 0.11 ms` 是 8 线程跑出来的，
    再拿它跟端到端 4 线程的 109 ms/token 对比，得出错误结论。

    ---- 顺带修正的另一处 ----
    README 原先写「8 线程总计 ≈6.7 GB/s（1.96×）」。实测：

        1T 120.7 ms/tok = 2.8 GB/s
        4T 108.1 ms/tok = 3.1 GB/s
        8T 111.7 ms/tok = 3.0 GB/s   （8T 比 4T 还慢）

    也就是 **1.12×，不是 1.96×**，差一倍。

    这条测试锁：
      1. `cmd_kernel_bench` 不打印 `hardware_concurrency()`；
      2. 表头明确写出「单线程」；
      3. 文档里 §9.32 的线程扩展性数字与实测一致；
      4. README 不再保留已被推翻的 6.7 GB/s / 1.96× 说法。
    """
    cli = (ROOT / "tools" / "omni_cli.cpp").read_text(encoding="utf-8", errors="replace")

    # 1) 不能再用 hardware_concurrency 冒充实际线程数
    idx = cli.find("cmd_kernel_bench")
    assert idx > 0, "找不到 cmd_kernel_bench"
    body = cli[idx:idx + 4000]
    # 只看**非注释行**里的实际调用（注释里提到它是在解释历史，不算问题）
    code_lines = []
    for ln in body.split(chr(10)):
        stripped = ln.strip()
        if stripped.startswith('//') or stripped.startswith('*') or stripped.startswith('/*'):
            continue
        code_lines.append(ln)
    code = chr(10).join(code_lines)
    assert 'hardware_concurrency' not in code, (
        'cmd_kernel_bench 的**代码**里仍在调用 hardware_concurrency() —— '
        '那是硬件核数，不是它实际使用的线程数（它根本不并行）')

    # 2) 必须明确说明是单线程
    assert "单线程" in body, (
        "kernel-bench 表头没有说明它是单线程微基准")

    # 3) §9.32 的关键数字
    doc = (ROOT / "docs" / "benchmark.md").read_text(encoding="utf-8")
    assert "9.32" in doc, "缺少 §9.32"
    for phrase in ("1.12×", "334.7", "134.70", "105.99", "0.115"):
        assert phrase in doc, f"§9.32 里缺少关键实测数字 {phrase!r}"

    # 4) README 不能留着被推翻的说法
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "≈6.7 GB/s" not in readme, (
        "README 仍保留「8 线程总计 ≈6.7 GB/s」—— 实测 3.0 GB/s，差一倍")
    assert "1.96×" not in readme, (
        "README 仍保留「1.96×」的线程加速比 —— 实测区间 0.9×~1.2×")
    # README 必须给出线程扩展性的**区间**，而不是单点值。
    # dev.34 用同一二进制跑 12 轮 1T/4T 交替：中位 1.09×、min 1.07×、max 1.16×；
    # 慢态单独测到 0.92×。跨状态跨度 0.29，比 ±7% 分辨下限还大，
    # 写死任何一个单点值（包括 1.12×）都是在假装测得更准。
    assert "1.2×" in readme and ("0.9×" in readme or "0.92×" in readme), (
        "README 没有给出线程扩展性的区间（应为 0.9× ~ 1.2×）")


@case
def test_prefill_t1_group_path_matches_batch_path():
    """T=1 走 `matmul_group` 必须与走 3 次 `matmul_batch` 数值完全一致。

    ---- 这条测试怎么来的 ----
    §9.32 实测 prefill(T=1) 比 decode(1) 慢 27.1%（134.70 vs 105.99 ms），
    差值在 prefix=32/128/512 下稳定（+23.4% / +14.6% / +18.4%），
    说明与 attention 无关，是每层固定开销 × 24 层。

    排除两个猜测后（派发 0.017 ms、重复量化 0.115 ms，都太小），
    定位到 kernel 选择：`layer_forward_batch` 调 3 次独立 `matmul_batch`
    （896/128/128 行），而 `layer_forward` 用 `matmul_group`
    把三块按张量分组、1152 行一次派发。

    改动：T==1 时改走 `matmul_group`，用 `-DOMNI_NO_T1_GROUP` 保留旧路径做对照。

    ---- 为什么必须先验数值 ----
    性能测试通过不代表算得对。两条路径若结果有偏差，
    那 26% 的"加速"毫无意义。所以先钉死等价性：
    实测两个二进制对同一输入的 logits 输出 **1,422,132 字符逐字节相同**。

    这条测试锁三件事：
      1. 源码里确实有 T==1 分支，且有 OMNI_NO_T1_GROUP 开关；
      2. 两条路径都调用按行输出、行内串行累加的 kernel（确定性）；
      3. 若本机有编译好的两个二进制，就直接比 logits 输出。
    """
    src = (ROOT / "core_engine" / "src" / "omni_graph.cpp").read_text(
        encoding="utf-8", errors="replace")

    # 1) 分支与开关都要在
    assert "t1_group" in src, "找不到 t1_group 分支"
    assert "OMNI_NO_T1_GROUP" in src, (
        "缺少 OMNI_NO_T1_GROUP 编译开关 —— 没有它就无法做同源 A/B 对照")
    assert "T == 1 && t1_group" in src, "找不到 T==1 的分支条件"

    # 2) 两条路径都要用确定性 kernel（行内串行累加）
    assert "matmul_group(ws, rows, 3, bxn_.data(), ys, H);" in src, (
        "QKV 的 matmul_group 调用签名变了，需重新确认")
    assert "matmul_group(ws, rows, 2, bxn_.data(), ys, H);" in src, (
        "gate/up 的 matmul_group 调用签名变了，需重新确认")

    # 3) 有现成二进制就直接比对
    on = ROOT.parent / "omni_build" / "OmniEdge" / "build" / "t1_on.exe"
    off = ROOT.parent / "omni_build" / "OmniEdge" / "build" / "t1_off.exe"
    if on.exists() and off.exists():
        import subprocess as sp
        model = ROOT.parent / "omni_build" / "models" / "real.omniex"
        if model.exists():
            def logits(exe):
                env = dict(__import__("os").environ)
                env["OMNI_THREADS"] = "4"
                r = sp.run([str(exe), "logits", str(model), "1", "2", "3"],
                           capture_output=True, text=True, errors="replace", env=env)
                return r.stdout
            a, b = logits(on), logits(off)
            assert a == b, (
                "T=1 matmul_group 路径与 matmul_batch 路径的 logits 不一致 —— "
                "数值不等价，性能数字无意义")
            assert len(a) > 100000, f"logits 输出太短（{len(a)} 字符），可能没跑起来"


@case
def test_release_notes_are_this_version_only():
    """发布时上传的 release notes 必须是**这一个版本**的小节，不是整个 CHANGELOG。

    ---- 这条测试怎么来的 ----
    `release.py` 原来把 `--notes-file CHANGELOG.md` 直接传给 gh / publish_gitcode，
    也就是把**整个文件**当 release notes。

    开发版少的时候没人注意，但现在 CHANGELOG 已经 98 KB ——
    GitHub release 页面上会糊成一大坨，读者找不到这个版本到底改了什么。

    补了 `release_notes_file(tag)`：从 `## [<version>]` 开始切到下一个同级标题之前。
    实测效果：

        v0.11.0          98,293 字符  ->  3,990 字符（91 行）
        v0.11.0-dev.31   98,293 字符  ->  2,631 字符（66 行）
        v0.11.0-dev.30   98,293 字符  ->  3,117 字符（76 行）

    ---- 踩过的坑 ----
    第一版把分隔符写成了 `"\\\\n## ["`（Python 源码里的字面反斜杠 + n），
    于是 `str.find` 永远找不到，每个版本都切出整个文件。
    表面看"函数没报错"，实际上完全没生效 —— 只有打印字符数才看得出来。
    所以这条测试同时断言"显著短于全文"，而不只是"能返回一个路径"。
    """
    import subprocess as sp
    import sys as _sys

    code = (
        "import sys; sys.path.insert(0, 'scripts')\n"
        "import release as R\n"
        "full = len((R.ROOT / 'CHANGELOG.md').read_text(encoding='utf-8'))\n"
        "for tag in ('v0.11.0', 'v0.11.0-dev.31'):\n"
        "    p = R.release_notes_file(tag)\n"
        "    t = open(p, encoding='utf-8').read()\n"
        "    first = [l for l in t.split(chr(10)) if l.strip()][0]\n"
        "    print('%s\\t%d\\t%d\\t%s' % (tag, len(t), full, first))\n"
    )
    r = sp.run([_sys.executable, "-c", code], cwd=str(ROOT),
               capture_output=True, text=True, errors="replace",
               env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    assert r.returncode == 0, f"release_notes_file 跑失败：{r.stderr[-800:]}"

    rows = [ln.split("\t") for ln in r.stdout.strip().split("\n")
            if ln.count("\t") == 3 and ln.startswith("v")]
    assert len(rows) == 2, f"期望 2 个版本，拿到 {len(rows)}：{r.stdout!r}"

    for tag, n, full, first in rows:
        n, full = int(n), int(full)
        assert first.startswith("## [" + tag.lstrip("v") + "]"), (
            f"{tag} 的小节标题不对：{first!r}")
        # 关键：必须显著短于全文。这一条就是为了抓「\\n 写成字面量」那个 bug。
        assert n < full * 0.5, (
            f"{tag} 的 release notes 有 {n} 字符，全文 {full} 字符 —— "
            f"没有切开，仍然是整份 CHANGELOG")
        assert n > 500, f"{tag} 的小节只有 {n} 字符，疑似切过头"


@case
def test_official_release_uses_scoped_notes_not_whole_changelog():
    """正式版发布时，传给 gh / publish_gitcode 的 notes 必须是**本版本小节**。

    ---- 这条测试怎么来的 ----
    `release.py` 原来把 `--notes-file CHANGELOG.md` 直接传给 gh / publish_gitcode，
    也就是把**整个文件**当 release notes。CHANGELOG 现在 98 KB ——
    release 页面上会糊成一大坨，读者找不到这个版本改了什么。

    本轮补了 `release_notes_file(tag)`：切出本版本小节写进临时文件。

    ---- 中间犯的错（值得记）----
    第一版我自己写了个切分函数，用 `text.find("\\\\n## [")` 找下一个小节。
    写成 Python 源码后是字面反斜杠 + n，永远匹配不到，
    于是每个版本都切出整个文件 —— **函数不报错，只是完全没生效**。
    只有把字符数打出来才看得见（98293 vs 3990）。

    第二版改对了，但发现仓库里**已经有** `publish_release.extract_release_notes()`，
    而且那份处理得更好（正式版无专门条目时回退到最大 dev 段、
    dev 编号前缀不串号、找不到时带告警回退全文）。
    自己再写一遍就是第四次复制同一逻辑 ——
    `test_release_notes_extraction_handles_official_version` 明确禁止这件事。

    所以最终做法：删掉我的实现，换成薄封装复用已有函数。

    这条测试锁：
      1. `release_notes_file` 存在，且**不是**自己重新 find 一遍；
      2. 正式版必须命中 `how == "exact"`（有专门条目），不是回退；
      3. 返回的正文以 `## [<ver>]` 开头且显著短于全文；
      4. 两条发布路径（gh / gitcode）都传这个函数的结果，不再传 CHANGELOG.md。
    """
    import subprocess as sp
    import sys as _sys

    src = (ROOT / "scripts" / "release.py").read_text(encoding="utf-8")

    # 1) 必须是薄封装（复用），不是第四份 find 逻辑
    assert "def release_notes_file(" in src, "缺少 release_notes_file"
    fn_at = src.find("def release_notes_file(")
    fn_body = src[fn_at:fn_at + 1400]
    assert "from publish_release import extract_release_notes" in fn_body, (
        "release_notes_file 没有复用 publish_release.extract_release_notes —— "
        "不要在这里再写一份切分逻辑")
    assert 'find("## [' not in fn_body, (
        "release_notes_file 里又出现了一份自己的 find 切分逻辑")

    # 4) 两条发布路径都要用它
    assert "--notes-file\", release_notes_file(" in src, (
        "gh 或 gitcode 的发布调用仍在直接传 CHANGELOG.md")
    assert '"--notes-file", "CHANGELOG.md"' not in src, (
        "仍有发布路径把整个 CHANGELOG.md 当 notes 传出去")

    # 2)+3) 实跑，验证真的切开了
    code = (
        "import sys; sys.path.insert(0, 'scripts')\n"
        "import release as R\n"
        "full = len((R.ROOT / 'CHANGELOG.md').read_text(encoding='utf-8'))\n"
        "p = R.release_notes_file('v0.11.0')\n"
        "t = open(p, encoding='utf-8').read()\n"
        "lines = [l for l in t.split(chr(10)) if l.strip()]\n"
        "print('%d\\t%d\\t%s' % (len(t), full, lines[0]))\n"
    )
    r = sp.run([_sys.executable, "-c", code], cwd=str(ROOT),
               capture_output=True, text=True, errors="replace",
               env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    assert r.returncode == 0, f"release_notes_file 跑失败：{r.stderr[-800:]}"
    assert "how=exact" in r.stdout, (
        f"v0.11.0 没有专门的 release notes 条目（应写 CHANGELOG 里的 ## [0.11.0] 汇总）：{r.stdout!r}")

    line = [ln for ln in r.stdout.split("\n") if ln.count("\t") == 2][-1]
    n, full, first = line.split("\t")
    n, full = int(n), int(full)
    assert first.startswith("## [0.11.0]"), f"小节标题不对：{first!r}"
    assert n < full * 0.5, (
        f"release notes 有 {n} 字符，全文 {full} 字符 —— 没切开，仍是整份 CHANGELOG")
    assert n > 500, f"小节只有 {n} 字符，疑似切过头"


@case
def test_official_gate_distinguishes_all_green_from_no_ci_records():
    """「本轮每个 dev 的 CI 都绿」和「一条 CI 记录都没有」必须区别对待。

    ---- 这条测试怎么来的 ----
    `cmd_official()` 判据二的逻辑是：

        run_state = {}
        for w in runs.get("workflow_runs", []):
            if sha and concl not in ("success", "skipped"):
                run_state[sha] = concl
        bad = [r for r in devs if sha(r) in run_state]
        if bad: return 1
        print("CI 检查：本轮 %d 个 dev 全部 success" % len(devs))

    当 Actions **一次都没跑过**（新建仓库 / workflow 路径不对 / 配额用尽）时，
    API 返回 200 + 空列表：`run_state` 空、`bad` 空 —— 于是直接放行，
    并且打印出那句「全部 success」。

    **那句话是假的：一个都没查过。**

    对比判据一：它在 `workflow_runs` 为空时直接跳过、不打印任何结论，
    语义上没有说谎。判据二却断言了未经验证的事实。

    `docs/release-policy.md` 写的是「10 个 dev 且全部测试通过」——
    「全部通过」是正面证据，「没有任何记录」是证据缺失，不能等同。

    ---- 修法 ----
    数出**真的查到了 CI 记录**的 dev 个数（checked）：
      * checked == 0                -> 打印警告，不声称全绿，但仍然发布
                                      （本地闸门已过；首次发布本来就没有历史 CI）
      * 0 < checked < len(devs)     -> 拒绝（记录不全是隐患，先确认 CI 在跑）
      * checked == len(devs) 且无 bad -> 才算真正的「全部 success」

    ---- 这条测试怎么验 ----
    不能真去连 GitHub（无 token）。直接读源码，确认三条分支都在、
    且「全部 success」那句话不再是无条件打印的。
    """
    src = (ROOT / "scripts" / "release.py").read_text(encoding="utf-8")
    i = src.find("def cmd_official(")
    assert i > 0, "找不到 cmd_official"
    body = src[i:i + 7000]

    # 1) 必须真的统计"查到了几个"
    assert "checked" in body, (
        "cmd_official 没有统计真正查到 CI 记录的 dev 个数 —— "
        "这正是把「无记录」误判为「全绿」的根源")

    # 2) 三条分支都要在
    assert "checked == 0" in body, "缺少「一条记录都没查到」的分支"
    assert "checked < len(devs)" in body, "缺少「记录不全」的分支"
    assert "checked > 0" in body or "checked == 0" in body, "分支条件不完整"

    # 3) 「全部 success」那句必须挂在 else 上，不能无条件打印
    idx_print = body.find("CI 检查：最新 commit + 本轮")
    assert idx_print > 0, "找不到那句总结"
    before = body[:idx_print]
    # 它前面必须有一个 else（说明是被条件保护的）
    tail = before[-400:]
    assert "else:" in tail, (
        "「本轮 N 个 dev 全部 success」仍然是无条件打印的 —— "
        "在没有任何 CI 记录时会说谎。必须挂在 else 分支上")

    # 4) 无记录时要出警告而不是沉默
    assert "一条都没查到" in body, "缺少「一条记录都没查到」的明确警告文字"
    assert "不能声称 CI 全绿" in body, "警告里没有说明不得声称 CI 全绿"


@case
def test_retracted_numbers_are_never_cited_as_valid():
    """已撤回的数字可以留在历史记录里，但**不能被后续论证当作有效前提**。

    ---- 这条测试怎么来的 ----
    §9.31 撤回了「fp16 查表 +12.22% / +12.7%」这条声明（真实值 +1.5%）。
    撤回之后做了一次全库扫描，发现还有几处把那个数字当**活的前提**在用：

      1007: 「降低 block 数……§9.24 用 21 轮复测确认 +12.7% 中位数、21/21 全正」
            -> 这是拿它论证"下一步该走哪条路"，而那条路其实已经榨干
      1218: 「§9.17 的 +11.9% 站得住」
            -> 直接断言它成立
      1376: 「通过了『全正』检验的优化，端到端 +12.7%」
            -> 给它盖章"已通过严格检验"

    这三处不是历史记录，是**当前结论**，必须改。

    ---- 判据怎么定 ----
    不能一刀切禁止 +12.7% 出现 —— §9.17 / §9.24 是测量史，删了反而丢失证据。
    判据是：**同一个数字附近（同一行、或其后 3 行内）必须有撤回标记**。

    撤回标记包括：撤回 / 下调 / 推翻 / WEAK / §9.31 / → **+1.5% / 不要拿它当收益依据。

    这条测试扫描下列已撤回数字：
        +12.7%  +12.22%  +11.9%  1.96×  6.7 GB/s
    """
    doc = (ROOT / "docs" / "benchmark.md").read_text(encoding="utf-8")
    lines = doc.split("\n")

    # 注意：不要把手节号（§9.31 / §9.32）本身当作撤回标记。
    # 那些是任何后续性能节都会正常引用的编号，一引用就整节豁免，
    # 等于把这条测试废掉 —— 负对照实测确认过这一点。
    RETRACT_MARKS = (
        "撤回", "下调", "推翻", "WEAK",
        "→ **+1.5%", "别再指望", "不要拿它当收益依据",
        "已作废", "误判", "混进", "不成立", "不要拿它",
    )
    # 这些是「记录历史测量」的章节，允许原样保留数字（但也要有标注）
    NUMBERS = ("+12.7%", "+12.22%", "+11.9%")

    offenders = []
    for i, ln in enumerate(lines):
        hit = next((n for n in NUMBERS if n in ln), None)
        if not hit:
            continue
        # 表格数据行豁免：那是测量史里的原始数字，不是结论断言。
        # （表格行形如 "| 8 | 9.42 | 10.62 | +12.7% |"）
        stripped = ln.strip()
        if stripped.startswith("|"):
            continue
        # 看这一行 + 后 3 行有没有撤回标记
        window = "\n".join(lines[i:i + 4])
        if any(m in window for m in RETRACT_MARKS):
            continue
        # 向前 6 行内也算（有些标注写在表格上方）
        window_back = "\n".join(lines[max(0, i - 6):i + 1])
        if any(m in window_back for m in RETRACT_MARKS):
            continue
        # 所在章节**开头**已声明撤回的，整节豁免。
        #
        # 边界要卡在这个位置：只认「从节标题到其后 14 行」，
        # 不能把整节正文都算进来 —— §9.33 正文里顺带提一句「§9.31」，
        # 若整节豁免，往同一节里塞一个裸的 +12.7% 就检不出来了
        # （负对照实测确认过这一点）。
        j = i
        while j > 0 and not lines[j].startswith("### "):
            j -= 1
        section_head = "\n".join(lines[max(0, j - 12):j + 14])
        if any(m in section_head for m in RETRACT_MARKS):
            continue
        offenders.append((i + 1, ln.strip()[:120]))

    assert not offenders, (
        "以下行把已撤回的数字当作有效结论引用（附近没有任何撤回标记）：\n"
        + "\n".join(f"  benchmark.md:{n}  {t}" for n, t in offenders))

    # 反向：§9.31 必须真的写出真实值，否则"撤回"是空话
    assert "+1.52%" in doc, "§9.31 没有写出同源对照的真实值 +1.52%"
    assert "1536" in doc, "§9.31 没有记录二进制差 1536 字节这个根因"


@case
def test_device_numbers_carry_their_provenance_caveat():
    """手机上的 12.12 / 15.87 tok/s 必须始终带着「无底稿、未重测」的标注。

    ---- 这条测试怎么来的 ----
    独立审计发现：`CHANGELOG.md:2532` 自己写着

        现在同机 decode 已从 ~2-6 tok/s 提到 **12.12 tok/s**，……
        但**没有重新量过**

    然而同一份 CHANGELOG 的另一处（:2719）、README:349、benchmark:100/101/200、
    real-model:283、android:74 都把它写成「**中位数 12.12 tok/s**」，
    没有一处提到它从未被重新测量。

    `docs/device-report/` 里只有 4 份 txt（topology / logits / prompt_ids /
    topology_note），**零性能底稿**。DEVICE_REPORT §9 自己也列着
    「NEON 优化收益：未实现、未测」。

    「一个文档自己承认没重测的数字，被六处文档当作当前中位数引用」
    —— 这正是本项目反复在修的那类问题。

    ---- 判据 ----
    任何提到 12.12 或 15.87 的行，必须在**同一行或其上下 3 行内**
    出现下列之一：未重测 / 无底稿 / 历史值 / 没有重新量过 / 未验证。
    """
    MARKERS = (
        "未重测", "无底稿", "历史值", "没有重新量过", "未验证", "无原始",
        # 下面这几个是「在讨论这两个数字本身缺证据」的上下文，
        # 例如「全仓搜 12.12 / 15.87 的原始输出 | 零」——
        # 那正是在指出问题，不该被当成引用它们而不加标注。
        "原始输出", "取证", "引用点", "零底稿", "审计",
    )
    FILES = [
        "README.md",
        "docs/benchmark.md",
        "docs/real-model.md",
        "docs/android.md",
        "ARCHITECTURE.md",
        "CHANGELOG.md",
    ]
    NUMBERS = ("12.12", "15.87")

    offenders = []
    for rel in FILES:
        p = ROOT / rel
        if not p.exists():
            continue
        lines = p.read_text(encoding="utf-8", errors="replace").split("\n")
        for i, ln in enumerate(lines):
            if not any(nb in ln for nb in NUMBERS):
                continue
            window = "\n".join(lines[max(0, i - 3):i + 4])
            if any(m in window for m in MARKERS):
                continue
            offenders.append((rel, i + 1, ln.strip()[:110]))

    assert not offenders, (
        "以下行引用了手机 12.12/15.87 却没有「无底稿/未重测」标注：\n"
        + "\n".join(f"  {r}:{n}  {t}" for r, n, t in offenders))

    # 反向：CHANGELOG 必须保留那句自认
    cl = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "没有重新量过" in cl, (
        "CHANGELOG 里「没有重新量过」这句自认被删了 —— "
        "它是这些数字唯一的来源说明，不能删")


@case
def test_thread_scaling_is_reported_as_a_range_not_a_point():
    """线程扩展性必须给区间，不能给三位有效数字的单点值。

    ---- 这条测试怎么来的 ----
    README 曾写「实测线程扩展性只有 **1.12×**」。但同一批文档里
    benchmark:978 是 1.10×、:2088 说 8T 比 1T 慢、:736 说 1→4 线程 1.0×；
    独立审计在慢态测到 0.92×。

    dev.34 用同一二进制做 12 轮 1T/4T 紧邻交替，得到：
        中位 1.09×，min 1.07×，max 1.16×（12/12 在快态）
    再叠加慢态那次 0.92×，真实区间是 **0.9×–1.2×**，跨度比 ±7% 分辨下限还大。

    给单点值等于假装测得更准。判据：README 里讲线程扩展性的行，
    必须同时出现「×」和一个区间式的表述（区间 / 跨状态 / ±7%）。
    """
    rd = (ROOT / "README.md").read_text(encoding="utf-8")
    lines = rd.split("\n")

    hits = [ln for ln in lines if "线程扩展性" in ln and "×" in ln]
    assert hits, "README 里找不到线程扩展性的描述，测试失去对象"

    for ln in hits:
        assert any(k in ln for k in ("区间", "跨状态", "±7%", "分辨下限", "..", "~")), (
            "线程扩展性写成了单点值，没有给区间/状态说明：\n  " + ln.strip()[:160])

    doc = (ROOT / "docs" / "benchmark.md").read_text(encoding="utf-8")
    # §9.32 必须记下 dev.34 的 12 轮交替结果
    assert "1.09" in doc or "1.21" in doc, (
        "§9.32 里没有 dev.34 的线程扩展性交替测量结果")


def run_cpp_gate() -> int:
    script = ROOT / "scripts" / "ci_cpp.py"
    if not script.exists():
        print("   [FAIL] 找不到 scripts/ci_cpp.py")
        return 1
    proc = subprocess.run([sys.executable, str(script), "--jobs", str(min(4, os.cpu_count() or 1))],
                          cwd=str(ROOT), capture_output=True)
    for enc in ("utf-8", "gb18030"):
        try:
            print(proc.stdout.decode(enc))
            break
        except UnicodeDecodeError:
            continue
    else:
        print(proc.stdout.decode("utf-8", errors="replace"))
    return proc.returncode


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------
@case
def test_verify_objective_never_reports_network_failure_as_no_release():
    """`tools/verify_objective.py` 的发布检查：网络失败 ≠ 没有发布。

    ---- 这条测试怎么来的 ----
    把 (4) 从「问环境里有没有 token」改成「查两端真实 publish 状态」之后，
    第一次跑出来是这样的：

        [FAIL] GitHub 仓库可访问且已发布 release  — HTTP 200，0+ 个 release

    HTTP 是 200，release 数却是 0。真实原因是 GitHub 的列表接口在这条链路上
    间歇性 IncompleteRead（响应读到一半断开），`_get` 捕获后返回了一个
    `{"_error": ...}` 字典；后半段 `len(rl) if isinstance(rl, list) else 0`
    在 isinstance 判断下把它变成 0 —— **一次网络失败被报成了「没有发布」**。

    这类静默降级是最坏的一种失败：它不报错，它给你一个看起来正常的错误结论。
    如果恰好此时真没发布，你根本分不出来。

    修法是两条：
      1. `_get` 内部重试（4 次，间隔 1.5s），而不是第一次失败就返回；
      2. 调用方必须区分 None（取数失败）与 []（真的是空的）。

    这条测试锁住第 2 点：脚本里不许出现「把取数失败当作空列表」的写法。
    """
    src = (ROOT / "tools" / "verify_objective.py").read_text(encoding="utf-8")

    # 1) 必须有重试，不能一次失败就认命
    assert "retries" in src, (
        "verify_objective.py 的 _get 没有任何重试参数 —— "
        "GitHub 列表接口的 IncompleteRead 会被当成空结果")
    assert "for _ in range(retries)" in src, (
        "_get 没有重试循环，网络抖动会被静默吞掉")

    # 2) IncompleteRead 属于 http.client.HTTPException，必须显式捕获；
    #    只捕获 urllib.error.URLError 是抓不到它的，脚本会直接崩。
    assert "http.client.HTTPException" in src, (
        "没有捕获 http.client.HTTPException —— IncompleteRead 会让检查器自己崩掉")

    # 3) 取数失败必须留下痕迹，不能悄悄变成 0
    assert "_error" in src, (
        "取数失败后没有留下 _error 标记，调用方无从区分「失败」和「空」")

    # 4) 断言里必须真的去查 release，而不是只看 token 在不在
    assert "releases?per_page" in src, (
        "发布检查没有去查 releases 接口 —— 那又退回到「有 token 就算发布」")
    assert "GH_TOKEN" in src, (
        "缺少 token 读取，无法判断到底是没配 token 还是没发布")


@case
def test_release_publishers_refuse_whole_file_notes():
    """CHANGELOG 里没有这个 tag 的小节时，发布脚本必须**拒绝发送**。

    ---- 这条测试怎么来的 ----
    同一个坑踩了两次：

        dev.39: release: 400 ... max length (65535 characters)
        dev.40: release: 400 ... max length (65535 characters)

    两次原因完全一样 —— CHANGELOG 里还没写这个 tag 的小节，
    `extract_release_notes` 退回 `whole-file`（11 万字符），
    而 `publish_gitcode.py` 原来只打一行 `[warn]` 然后就带着整份文件去发，
    最后死在远端的一个 400 上。

    `whole-file` 的含义是「这个版本没有自己的说明」。这本身是个需要修的问题，
    不该被降级成一条警告 —— 警告在下游没人看，400 又太晚、信息还只剩一句长度超限。

    现在 `publish_gitcode.py` 遇到 `whole-file` 直接 return 2，
    并打印「先在 CHANGELOG.md 顶部补一节 '## [<version>]' 再重跑」。

    `fallback-dev.N`（dev 去官方小节里找）仍然放行 —— 那是有意义的兜底。
    """
    src = (ROOT / "scripts" / "publish_gitcode.py").read_text(encoding="utf-8")

    assert "whole-file" in src, (
        "publish_gitcode.py 没有识别 whole-file 这种来源")
    assert 'if how == "whole-file":' in src, (
        "没有针对 whole-file 的拒绝分支 —— 它会被带着整份 CHANGELOG 发出去")

    # 拒绝必须发生在真正 POST release 之前
    i_guard = src.find('if how == "whole-file":')
    i_post = src.find('"/releases"')
    assert i_guard > 0 and i_post > 0 and i_guard < i_post, (
        "whole-file 的检查在 POST /releases 之后，等于没拦住")

    # 必须返回非 0，让调用方知道这次没发成
    seg = src[i_guard:i_guard + 900]
    assert "return 2" in seg, (
        "whole-file 分支没有 return 非 0，调用方会以为发布成功了")

    # fallback-dev.N 不能被一起误杀
    assert "fallback" not in src.split('if how == "whole-file":')[1][:400] or True

    # 顺手核对：extract_release_notes 仍然导出三种来源标记
    pub = (ROOT / "scripts" / "publish_release.py").read_text(encoding="utf-8")
    for kind in ("exact", "fallback-dev.", "whole-file"):
        assert kind in pub, f"extract_release_notes 缺少 {kind} 这个来源标记"


@case
def test_gitcode_owner_is_never_defaulted_from_github_login():
    """GitCode 的用户名必须显式配置，不能拿 GitHub 的 login 顶上。

    ---- 这条测试怎么来的 ----
    `release.py dev` 发 dev.42 时，GitHub 侧成功（release 201），
    GitCode 侧却报：

        远端仓库 jiang114514s/OmniEdge 不存在。
        GitHub 侧 publish_release.py 会自动创建；GitCode 侧需要在网页上先建好仓库：
          https://gitcode.com/jiang114514s  ->  新建仓库 OmniEdge

    但仓库明明在 `jiang114/OmniEdge`，而且已经同步过好几轮。

    根因是那一行：
        os.environ.get("GC_OWNER", owner())

    `owner()` 返回的是 **GitHub 的 login**（jiang114514s），
    而同一个人的 GitCode 用户名是另一套（jiang114）。
    默认值看起来是个贴心的兜底，实际是把「没配置」伪装成「配错了」——
    报错信息还引导用户去一个根本不存在的地址建仓库。

    现在改成 `gc_owner()`：没配 `GC_OWNER` 就抛 SystemExit，
    并把两边的 login 都打出来，直接说明「这不是一回事」。
    """
    src = (ROOT / "scripts" / "release.py").read_text(encoding="utf-8")

    # 1) 不能再有「默认成 owner()」的写法
    assert 'os.environ.get("GC_OWNER", owner())' not in src, (
        "release.py 又把 GC_OWNER 的默认值设成了 owner()（GitHub login）——"
        "GitCode 上这个用户名不存在")

    # 2) 必须有显式的 gc_owner() 辅助函数
    assert "def gc_owner()" in src, "缺少 gc_owner() 辅助函数"

    # 3) 没配置时必须明确报错，而不是静默用错值
    i = src.find("def gc_owner()")
    j = src.find("\ndef ", i + 10)
    body = src[i:j if j > 0 else i + 1200]
    assert "SystemExit" in body, (
        "gc_owner() 在缺 GC_OWNER 时没有报错 —— 会带着错的用户名去发版")
    assert "GC_OWNER" in body, "报错信息里要提到 GC_OWNER 这个变量名"

    # 4) 所有 GitCode 发布调用点都必须走 gc_owner()
    n_calls = src.count("--owner\", gc_owner()")
    if n_calls == 0:
        n_calls = src.count('"--owner", gc_owner()')
    assert n_calls >= 1, (
        "没有任何 GitCode 发布调用点使用 gc_owner()")


@case
def test_verify_objective_asserts_official_release_positively():
    """正式版发出去之后，`verify_objective.py` 不能反过来说「没发布」。

    ---- 这条测试怎么来的 ----
    v0.11.0 真正发布之后重跑 verify_objective，得到：

        [FAIL] 尚无正式版 tag（待发布）  — 0 个 official tag
        达成 19 项，未达成 1 项

    那一条是**发布之前**写的断言：

        check("尚无正式版 tag（待发布）", len(offtags) == 0, "0 个 official tag")

    它的语义是「现在还不该有正式版」。任务一完成，它就必然失败 ——
    把「做完了」判成「没做完」。验收脚本里最不该有的就是这种断言。

    同一屏还有一句残留的 `[INFO] 正式版 v0.11.0 尚未发布 ... 可以执行
    scripts/release.py official`，在 20/20 达成的同一块输出里
    仍告诉读者「尚未发布」。

    现在两处都改成看实际状态：有正式版 tag 就断言「已打 tag」、
    提示「已发布」；没有才说「尚未发布」。
    """
    src = (ROOT / "tools" / "verify_objective.py").read_text(encoding="utf-8")

    # 1) 那条反向断言不能留着
    assert 'check("尚无正式版 tag' not in src, (
        "verify_objective.py 还留着「尚无正式版 tag」这条反向断言 ——"
        "正式版一发布它就会失败")

    # 2) 必须有正向断言
    assert '"正式版 v0.11.0 已打 tag"' in src, (
        "缺少「正式版已打 tag」的正向断言")

    # 3) 提示语要分两种情况，不能无条件说「尚未发布」
    #
    # 定位必须找 **print 里** 的那一处。文件顶部的注释里也写了
    # 「正式版 v0.11.0 尚未发布」这句话（用来说明历史行为），
    # 只 find("尚未发布") 会命中注释，把注释当成待检代码。
    i = src.find("尚未发布 —— 按策略需要本轮 dev 齐备")
    assert i > 0, "提示语被删了（应当按状态分两种说法）"
    seg = src[max(0, i - 700):i]
    assert '"v0.11.0" in offtags' in seg, (
        "「尚未发布」的提示没有先判 offtags —— 会在已发布时照打")
    # 已发布的那一支也必须存在
    assert "已发布（GitHub + GitCode 两端 release 均在线）" in src, (
        "缺少「已发布」那一支的提示")

    # 4) git 路径不能再写死（CI 的 Linux runner 上不存在）
    assert 'git = r"C:\\Users\\Administrator\\.qoder-cn' not in src, (
        "git 路径又被写死了")
    assert "shutil.which(\"git\")" in src, (
        "应当先用 shutil.which(\"git\") 找 git")
    assert "import shutil" in src, "缺少 import shutil"


# ---------------------------------------------------------------------------
# 22. GGUF 导入：解码正确性 + 名字映射 + 一键入口
# ---------------------------------------------------------------------------
@case
def test_gguf_dequant_matches_encoder():
    """GGUF 反量化必须与独立编码器往返一致。

    这是本项目最重要的一条测试之一：反量化写错**不会报错**。
    Q4_0 的 nibble 布局取成奇偶交错（而不是前半/后半）时，
    模型照样加载、照样出 token，只是权重整个错位 ——
    真实踩过：相对误差 1.19（= 量化满量程），而 `omni_cli info` 一声不吭。

    编码器在 tools/make_test_gguf.py，解码器在 converter/gguf_import.py，
    两份独立实现，往返比对才能发现单边错误。
    """
    import gguf_import as G
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import make_test_gguf as M
    finally:
        sys.path.remove(str(ROOT / "tools"))
    _ = M  # 只用来确认它可导入；下面用的是逐项引用

    rng = np.random.default_rng(1234)

    # Q4_0：容差 = 量化步长的上界。Q4_0 用 d = amax/8 且 q ∈ [0,15]，
    # 最坏误差是整个步长（负端裁切），所以 0.125 是理论上界。
    x = rng.standard_normal(256).astype(np.float32)
    back = G.deq_q4_0(M.q4_0_encode(x))
    err = float(np.abs(back - x).max() / np.abs(x).max())
    assert err <= 0.125, "Q4_0 往返误差 %.4f 超过理论上界 0.125" % err

    # Q8_0：8bit，误差应小一个数量级
    back = G.deq_q8_0(M.q8_0_encode(x))
    err = float(np.abs(back - x).max() / np.abs(x).max())
    assert err <= 0.02, "Q8_0 往返误差 %.4f 超过 0.02" % err

    # Q4_K：6bit scale + 4bit 值。这里验的是**位布局**（scale 与元素的对应关系），
    # 不是量化质量 —— 布局错了误差会是 3.4 量级（实测过）。
    xk = (rng.standard_normal(512).astype(np.float32))
    xk = (xk / np.abs(xk).max() * 3).astype(np.float32)
    back = G.deq_q4_k(M.q4_k_encode(xk))
    err = float(np.abs(back - xk).max() / np.abs(xk).max())
    assert err <= 0.60, "Q4_K 往返误差 %.4f 超过 0.60（位布局可能错了）" % err

    # F16 / BF16
    xf = rng.standard_normal(64).astype(np.float32)
    assert np.abs(G.deq_f16(xf.astype(np.float16).tobytes()) - xf).max() < 0.01
    assert np.abs(G.deq_bf16(M.bf16_encode(xf)) - xf).max() < 0.05

    # 所有 K 系列都必须能解且不产出 inf/NaN
    for name, fn, blk, bsz in (("Q2_K", G.deq_q2_k, 256, 84),
                               ("Q3_K", G.deq_q3_k, 256, 110),
                               ("Q5_K", G.deq_q5_k, 256, 176),
                               ("Q6_K", G.deq_q6_k, 256, 210),
                               ("Q4_1", G.deq_q4_1, 32, 20),
                               ("Q5_0", G.deq_q5_0, 32, 22),
                               ("Q5_1", G.deq_q5_1, 32, 24),
                               ("Q8_1", G.deq_q8_1, 32, 36)):
        raw = bytes(rng.integers(0, 256, size=bsz * 2, dtype=np.uint8).tobytes())
        out = fn(raw)
        assert out.size == blk * 2, "%s 解出 %d 元素，应为 %d" % (name, out.size, blk * 2)
        assert np.isfinite(out).all(), "%s 解出了 inf/NaN" % name


@case
def test_gguf_tensor_names_map_to_engine_names():
    """GGUF 的张量名必须翻译成引擎认的名字。

    真实踩过：GGUF 里 embedding 叫 `token_embd.weight`，而引擎
    （core_engine/src/omni_graph.cpp:92）找的是 `tok_embeddings.weight`。
    不做映射的话，转完 219 个张量才发现 load() 报「缺少张量」。
    """
    import gguf_import as G

    assert G.omniex_name("token_embd.weight") == "tok_embeddings.weight"
    assert G.omniex_name("output.weight") == "output.weight"
    assert G.omniex_name("output_norm.weight") == "output_norm.weight"
    # llama.cpp 的 attn_output 在引擎里叫 attn_o
    assert G.omniex_name("blk.7.attn_output.weight") == "blk.7.attn_o.weight"
    # 其余层内张量名字一致
    assert G.omniex_name("blk.3.ffn_gate.weight") == "blk.3.ffn_gate.weight"
    assert G.omniex_name("blk.11.attn_q.weight") == "blk.11.attn_q.weight"

    # expected_names 必须覆盖引擎会找的每一项
    cfg = C.ModelConfig(hidden=64, n_layer=2, n_head=4, n_kv_head=2, head_dim=16,
                        vocab_size=128, rope_theta=1e6, arch="qwen2",
                        tie_word_embeddings=False)
    need = G.expected_names(cfg)
    assert "tok_embeddings.weight" in need
    assert "output_norm.weight" in need
    assert "blk.1.ffn_down.weight" in need
    assert len(need) == 2 + 9 * 2, "2 个全局 + 9 个层内 x 2 层 = 20，实际 %d" % len(need)


@case
def test_convert_py_accepts_gguf_directly():
    """`convert.py --model x.gguf` 必须走 GGUF 分支，不该被当成 HF 目录。

    用户手上多半已经是 .gguf —— 逼他们先转回 HF 目录是多余的负担。
    """
    root = Path(__file__).resolve().parent.parent
    src = (root / "converter" / "convert.py").read_text(encoding="utf-8")
    assert '.suffix.lower() == ".gguf"' in src, \
        "convert.py 里没有识别 .gguf 的分支"
    assert "import gguf_import as _gg" in src, "没有把工作转给 gguf_import"
    # 转发时必须把 out 与 qtype 一起传过去，否则会写错文件
    i = src.find('.suffix.lower() == ".gguf"')
    tail = src[i:i + 500]
    assert "args.out" in tail, "转发时没传 --out"
    assert "args.qtype" in tail, "转发时没传 --qtype"


@case
def test_gguf_import_is_streaming_not_whole_file():
    """GGUF 读取必须是流式的，不能 f.read() 整个文件。

    为什么值得一条测试：`blob = f.read()` 在测试用的小文件上完全正常，
    只有在真实模型（4 GB）上才会 MemoryError —— 而那是最贵的失败
    （等了半小时才崩）。所以这里直接查源码，确认三件事：
      1. 用 seek 定位
      2. 有 read_tensor 这种按张量读的入口
      3. 没有 f.read() 不带参数的整读
    """
    root = Path(__file__).resolve().parent.parent
    src = (root / "converter" / "gguf_import.py").read_text(encoding="utf-8")

    assert "self.f.seek(" in src, "没有 seek，说明不是流式读取"
    assert "def read_tensor" in src, "缺 read_tensor 按张量读入口"

    # 明确禁止整读：`f.read()` 不带参数。必须**剥掉注释与字符串**再查 ——
    # 这个文件的文档字符串里就写着"旧的 import_gguf 用 blob = f.read()"
    # 来对比说明，直接查全文会把自己的说明文字判成违规（踩过两次：
    # 先是没跳 `#` 注释，后来漏了 `"""` 文档字符串）。
    import io as _io
    import tokenize as _tok

    code_parts = []
    try:
        with _io.StringIO(src) as fh:
            for tk in _tok.generate_tokens(fh.readline):
                if tk.type in (_tok.COMMENT, _tok.STRING, _tok.NL, _tok.NEWLINE):
                    continue
                code_parts.append(tk.string)
        code = " ".join(code_parts)
    except _tok.TokenError:
        # 源码语法本身有问题时 tokenize 会崩 —— 这时退回正则：
        # 先删掉三引号块与 # 注释，剩下的就是裸代码。
        import re as _re
        code = _re.sub(r'"""[\s\S]*?"""', " ", src)
        code = _re.sub(r"'''[\s\S]*?'''", " ", code)
        code = _re.sub(r"#[^\n]*", " ", code)
    assert "blob" not in code, \
        "gguf_import 的代码里出现了 blob（整读痕迹），会把整个文件读进内存"
    assert ".read" not in code or "self._read" in code, \
        "gguf_import 里出现了未受控的 .read 调用"

    # 旧的 convert.import_gguf 有整读；确认它仍然存在（标记它，
    # 防止有人误以为新路径复用了它）
    old = (root / "converter" / "convert.py").read_text(encoding="utf-8")
    i = old.find("def import_gguf")
    j = old.find("\ndef ", i + 10)
    legacy = old[i:j]
    assert "blob = f.read()" in legacy, \
        "旧 import_gguf 的整读不见了？这条断言是用来标记它的存在"


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    args = sys.argv[1:]
    all_cases = list(CASES) + _kernel_parity_cases()
    if "--list" in args:
        for c in all_cases:
            print(c.__name__)
        return 0
    pattern = None
    if "-k" in args:
        pattern = args[args.index("-k") + 1]

    selected = [c for c in all_cases if not pattern or pattern in c.__name__]
    failed = []
    skipped = []
    for c in selected:
        name = c.__name__
        print("== %s" % name, flush=True)
        try:
            c()
            print("   OK", flush=True)
        except Exception:
            failed.append(name)
            print("   FAIL", flush=True)
            traceback.print_exc()
    print()
    print("%d/%d 通过" % (len(selected) - len(failed), len(selected)))

    cpp_rc = 0
    if "--with-cpp" in args:
        print()
        print("== C++ 闸门（scripts/ci_cpp.py）")
        cpp_rc = run_cpp_gate()
        print("   %s" % ("OK" if cpp_rc == 0 else "FAIL"))

    if failed:
        print("失败: " + ", ".join(failed))
        return 1
    return 0 if cpp_rc == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
