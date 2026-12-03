#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
跨语言 parity（端到端）：numpy 参考实现 <-> C++ 运行时，在**真实 0.5B 模型**上对到 logits。

    python scripts/ci_parity.py                       # 自动找 omni_cli 与模型
    python scripts/ci_parity.py --tokens 1 2          # 只跑一组 token
    python scripts/ci_parity.py --build               # 没有 omni_cli 时先编一份（zig/g++ 自动选）

为什么必须单独成一条闸门（这条是被真事逼出来的）：
  v0.11 期间 swiglu 的向量化 exp 把 Cephes 的一个常数符号写反了，exp(x) 恒等于 exp(x)+1，
  相对误差 73%~135%。当时**所有测试都是绿的**：test_ops 19/19、test_hybrid 28/28、
  simd selfcheck PASS、test_forward 在迷你模型上逐位一致 —— 因为迷你模型（hidden=64、
  随机权重）的 logits 对 silu 的误差不敏感。也就是说，现有测试体系在"数值近似的正确性"
  上整个是盲的。
  真实 0.5B 上这个 bug 让 max|diff| 从 2.64e-05 涨到 6.13，top-5 直接改判：
      numpy / 修好后: [16, 17, 18, 576, 2585]
      bug 版本      : [16, 1096, 576, 15, 17]
  所以这里**不只断言 max|diff|，还硬断言 top-5 的具体下标**。少断言 top-5，这条闸门就抓不到它。

模型与二进制的优先顺序（都不猜，找不到就明确 SKIP 并给非零退出码 controlled by --allow-skip）：
  模型：$OMNI_REAL_MODEL > models_real/qwen2.5-0.5b-int4.omniex > models/qwen2.5-0.5b-int4.omniex
  二进制：$OMNI_CLI > build/ci_cpp/omni_cli(.exe) > build/omni_cli(.exe)
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IS_WIN = os.name == "nt"
EXE = ".exe" if IS_WIN else ""

MODEL_CANDIDATES = [
    os.environ.get("OMNI_REAL_MODEL", ""),
    r"D:\全新架构\models_real\qwen2.5-0.5b-int4.omniex",
    str(ROOT / "models_real" / "qwen2.5-0.5b-int4.omniex"),
    str(ROOT / "models" / "qwen2.5-0.5b-int4.omniex"),
]
# 顺序有讲究：先找**本仓库 CI 闸门**编出来的二进制（build/ci_cpp/omni_cli），
# 因为 build/ 下可能有 kernel/analyst 临时建的 omni_cli_*.exe，也可能是几小时前
# 别人拿旧源码编的 —— 拿那种二进制做 parity 等于在测别人的旧代码。
CLI_CANDIDATES = [
    os.environ.get("OMNI_CLI", ""),
    str(ROOT / "build" / "ci_cpp" / ("omni_cli" + EXE)),
    str(ROOT / "build" / ("omni_cli" + EXE)),
]


def say(msg: str = "") -> None:
    print(msg, flush=True)


def decode(raw: bytes) -> str:
    for enc in ("utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def find_model() -> Path | None:
    for c in MODEL_CANDIDATES:
        if c and Path(c).exists():
            return Path(c)
    return None


def find_cli() -> Path | None:
    for c in CLI_CANDIDATES:
        if c and Path(c).exists():
            return Path(c)
    return None


def build_cli(shadow_root: Path, out: Path) -> Path:
    """用 zig（优先）或系统 g++ 编一份 omni_cli。产物落在 README 约定的 build/ 下。"""
    srcs = sorted(str(p) for p in (shadow_root / "core_engine" / "src").glob("*.cpp"))
    cli = str(shadow_root / "tools" / "omni_cli.cpp")
    inc = "-I" + str(shadow_root / "core_engine" / "include")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        import ziglang  # type: ignore
        cc = [str(Path(ziglang.__file__).parent / ("zig.exe" if IS_WIN else "zig")), "c++"]
    except Exception:
        import shutil
        g = shutil.which("g++") or shutil.which("clang++")
        if not g:
            raise RuntimeError("没有 omni_cli，也找不到编译器（zig / g++ / clang++）")
        cc = [g]
    # 与 README §2.5 同一条命令；Windows 上不加 -lpthread（zig 会报找不到 pthread 导入库）
    cmd = cc + ["-std=c++17", "-O2", "-ffp-contract=off", "-fno-fast-math", inc, cli] + srcs + \
          ["-o", str(out)] + ([] if IS_WIN else ["-lpthread"])
    say("[parity] 编译 omni_cli: %s" % " ".join(cc[:1] + ["..."]))
    proc = subprocess.run(cmd, cwd=str(shadow_root), capture_output=True)
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError("编译 omni_cli 失败:\n" + decode(proc.stdout + proc.stderr)[-3000:])
    return out


def cpp_logits(cli: Path, model: Path, tokens: list) -> "list[float]":
    argv = [str(cli), "logits", str(model)] + [str(t) for t in tokens]
    proc = subprocess.run(argv, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError("omni_cli logits 失败(%d):\n%s"
                           % (proc.returncode, decode(proc.stderr)[-2000:]))
    text = decode(proc.stdout)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    head = next(i for i, ln in enumerate(lines) if ln.startswith("LOGITS"))
    n = int(lines[head].split()[1])
    vals = [float(x) for x in lines[head + 1].split()]
    if len(vals) != n:
        raise RuntimeError("C++ 输出的 logits 数量不符：声明 %d，实际 %d" % (n, len(vals)))
    return vals


def topk(vals, k=5):
    idx = sorted(range(len(vals)), key=lambda i: (-vals[i], i))[:k]
    return [int(i) for i in idx]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="真实模型上的 numpy <-> C++ logits parity")
    ap.add_argument("--tokens", nargs="+", default=None, help="只跑指定 token 序列")
    ap.add_argument("--build", action="store_true", help="没有 omni_cli 时先编译")
    # 判据 1e-4 的来历（本机实测，不是拍脑袋）：
    #   * AVX2 构建（走 8 行批 kernel + 纵向归约）与 numpy：1.2e-5 ~ 4.9e-5；
    #   * 标量构建（严格 block 顺序累加）与 numpy：7.9e-5 ~ 1.2e-4；
    #   两者差异来自累加顺序（跨微架构不逐位，docs/parity.md 第 4 条已承认），不是语义分歧。
    #   1e-4 对 AVX2 构建留了 2~6 倍余量，又比这次 swiglu 的 6.03 小 4 个数量级：
    #   不会因为噪声翻红，也绝不会漏掉"常数写错"这种量级的错。
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--allow-skip", action="store_true",
                    help="缺模型/缺二进制时返回 0（默认返回 2：闸门没生效不能算通过）")
    args = ap.parse_args(argv)

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    model = find_model()
    if model is None:
        say("[parity] SKIP: 找不到真实模型（设置了 OMNI_REAL_MODEL 或用 models_real/qwen2.5-0.5b-int4.omniex）")
        say("[parity] 注意：SKIP 不等于通过 —— 这条闸门在 CI 上必须拿到模型才有意义")
        return 0 if args.allow_skip else 2
    say("[parity] model = %s (%d 字节)" % (model, model.stat().st_size))

    cli = find_cli()
    if cli is None and args.build:
        try:
            shadow_root = Path("C:/oe") if Path("C:/oe").exists() else ROOT
            cli = build_cli(shadow_root, ROOT / "build" / ("omni_cli" + EXE))
        except RuntimeError as exc:
            say("[parity] SKIP: %s" % exc)
            return 0 if args.allow_skip else 2
    if cli is None:
        say("[parity] SKIP: 找不到 omni_cli（先 python scripts/ci_cpp.py，或加 --build）")
        return 0 if args.allow_skip else 2
    say("[parity] cli   = %s" % cli)

    sys.path.insert(0, str(ROOT / "converter"))
    sys.path.insert(0, str(ROOT / "desktop_train"))
    import numpy as np
    import omniex_io as IO
    import omni_ref

    w, meta = IO.load_omniex(str(model))
    say("[parity] numpy 侧加载完成：%d 张量 / hidden=%d / vocab=%d / tied=%s"
        % (len(w), meta["hidden"], meta["vocab_size"], bool(meta.get("tied_embeddings"))))

    # (tokens, 期望 top-5 或 None)。期望值来自**修好 swiglu 之后**的实测；
    # 它存在的意义是：任何"数值上小到不影响 max|diff| 但足以改变排序"的改动都会被抓住。
    CASES = [
        ([1, 2], [16, 17, 18, 576, 2585]),
        ([1, 2, 3], [2, 4, 45899, 16, 31]),
    ]
    if args.tokens:
        CASES = [(list(map(int, args.tokens)), None)]

    failures = 0
    for tokens, expect_top5 in CASES:
        ref = omni_ref.forward(IO.as_2d(w, meta), meta, tokens)
        cpp = cpp_logits(cli, model, tokens)
        if len(cpp) != len(ref):
            say("[parity] FAIL tokens=%s 长度不一致：cpp=%d numpy=%d"
                % (tokens, len(cpp), len(ref)))
            failures += 1
            continue
        diff = max(abs(float(a) - float(b)) for a, b in zip(cpp, ref))
        got_top5 = topk(cpp, 5)
        ok = diff <= args.tol
        if expect_top5 is not None:
            ok = ok and got_top5 == expect_top5
        say("[parity] tokens=%-10s max|diff|=%.3e  top5_cpp=%s  top5_numpy=%s  %s"
            % (str(tokens), diff, got_top5, topk(list(ref), 5), "PASS" if ok else "FAIL"))
        if expect_top5 is not None and got_top5 != expect_top5:
            say("[parity]   期望 top5 = %s" % expect_top5)
        if not ok:
            failures += 1
            # 打印最可疑的几个位置，方便判断是"整体偏移"还是"个别 token 被改判"
            order = sorted(range(len(ref)), key=lambda i: -abs(float(cpp[i]) - float(ref[i])))[:5]
            say("[parity]   偏差最大的 5 个位置：%s"
                % [(int(i), round(float(cpp[i]), 6), round(float(ref[i]), 6)) for i in order])

    say("")
    if failures:
        say("[parity] 失败：%d 组 token 不达标" % failures)
        return 1
    say("[parity] 全部通过：%d 组 token（max|diff| 判据 %.1e + top-5 硬断言）"
        % (len(CASES), args.tol))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
