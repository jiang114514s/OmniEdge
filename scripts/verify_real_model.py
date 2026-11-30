#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
真实模型端到端验证（PC 端，不需要手机）。

做四件事：
  1. 用 converter/verify_omniex.py 校验结构；
  2. 用 tools/omni_cli 跑一次 bench，拿到真实的 prefill/decode 数字；
  3. 用 omni_cli 的 logits 与 converter/omni_ref.py 做跨语言比对（默认 2 个 token，
     因为 numpy 参考实现是逐 token 全量矩阵乘，0.5B 上很慢）；
  4. 打印一张汇总表，可直接贴进 docs/benchmark.md。

用法：
    python scripts/verify_real_model.py models/qwen2.5-0.5b-int4.omniex \
        --cli build/omni_cli --prefill 32 --decode 32 --parity-tokens 2
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "converter"))
sys.path.insert(0, str(ROOT / "desktop_train"))


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--cli", default=str(ROOT / "build" / "omni_cli"))
    ap.add_argument("--prefill", type=int, default=32)
    ap.add_argument("--decode", type=int, default=32)
    ap.add_argument("--parity-tokens", type=int, default=2)
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()

    model = Path(args.model)
    if not model.exists():
        print("模型不存在: %s" % model)
        return 2

    print("== 1. 结构校验 ==")
    r = run([sys.executable, str(ROOT / "converter" / "verify_omniex.py"), str(model), "--check-sha"])
    tail = [l for l in r.stdout.splitlines() if l.strip()][-3:]
    print("\n".join(tail))
    if r.returncode != 0:
        print(r.stderr)
        return 1

    print()
    print("== 2. C++ 引擎 bench ==")
    cli = Path(args.cli)
    if not cli.exists():
        print("找不到 CLI：%s（先 make cli 或按 docs/build.md 编译）" % cli)
        return 2
    r = run([str(cli), "info", str(model)])
    print(r.stdout.strip() or r.stderr.strip())
    r = run([str(cli), "bench", str(model), str(args.prefill), str(args.decode)])
    line = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if not line:
        print("bench 失败:", r.stdout, r.stderr)
        return 1
    bench = json.loads(line[0])
    print(json.dumps(bench, ensure_ascii=False))

    print()
    if args.skip_parity:
        print("== 3. 跨语言比对：已跳过 ==")
    else:
        print("== 3. 跨语言比对（C++ vs numpy 参考实现，%d token）==" % args.parity_tokens)
        import numpy as np

        import omni_ref
        from omniex_io import as_2d, load_omniex

        tokens = list(range(1, args.parity_tokens + 1))
        r = run([str(cli), "logits", str(model)] + [str(t) for t in tokens])
        # 老版本 CLI 没有 logits 子命令时，回退到 test_forward
        if r.returncode != 0:
            fwd = Path(args.cli).with_name("test_forward")
            if not fwd.exists():
                print("没有 logits 输出（omni_cli 无 logits 子命令，且找不到 test_forward）")
                print("建议：make cpp-test 后重跑，或先 --skip-parity")
                return 0
            r = run([str(fwd), str(model)] + [str(t) for t in tokens])
        lines = r.stdout.strip().splitlines()
        if len(lines) < 2:
            print("logits 读取失败:", r.stdout[:200], r.stderr[:200])
            return 1
        cpp = np.array([float(x) for x in lines[1].split()])
        w, meta = load_omniex(str(model))
        ref = omni_ref.forward(as_2d(w, meta), meta, tokens)
        diff = float(np.abs(cpp - ref).max())
        print("logits=%d  max|diff|=%.3e  %s" % (cpp.size, diff,
                                                 "OK" if diff < 1e-3 else "FAIL"))
        if diff >= 1e-3:
            return 1

    print()
    print("== 4. 汇总 ==")
    print("bench   : %s" % json.dumps(bench, ensure_ascii=False))
    print("说明    : 这是 PC CPU 的数字，手机上的数字必须真机测（docs/android.md）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
