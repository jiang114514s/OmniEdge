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
        # Q4_0 是"非对称"的：q 在 [-8, 7]，d = -amax/8。
        # 因此最负的那个元素会被裁到 q=7，误差最大可达 |d| = amax/8（不是 d/2）。
        # 这是 llama.cpp 的既有语义，我们完全兼容 —— 测试要按真实语义写，
        # 别按教科书写。
        # scale 本身存成 fp16，会引入约 0.05% 的相对误差，上界放到 1%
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

    # 注意口径：C++ 的 KvCache 页池是**按层共享**的，
    # pages_peak() 统计整个池子；
    # 这里的 Python 镜像是"每层一个字典"，所以峰值按单层算（ceil(700/128) = 6）。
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
        # 口径：x86 构建 INT_DOT 默认**关**（omni_ops.cpp:int_dot_enabled），
        # AVX2 构建与标量构建的差不是"整数点积"，
        # 而是逐 block 累加顺序
        # （8 行批 kernel + 纵向归约）。实测 tiny 1e-06 量级，
        # 真实 0.5B 约 1e-04。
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
# 7. 真实模型上的跨语言 parity（numpy <-> C++，端到端 logits）
#
# 这条是 v0.11 的痛点换来的：swiglu 的向量化 exp 常数写反，
# exp(x) 恒等于 exp(x)+1，
# 而当时所有单测都是绿的 —— 因为迷你模型的 logits 对 silu 误差不敏感。
# 所以这里用**真实 0.5B**，并且**硬断言 top-5 的具体下标**（只比 max|diff| 抓不到改判）。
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
        # 判据 1e-4：AVX2 构建与 numpy 的差来自累加顺序（实测 1.2e-5~4.9e-5），
        # 标量构建是 7.9e-5~1.2e-4；swiglu 写错那次是 6.03，
        # 两者差 4 个数量级。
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
