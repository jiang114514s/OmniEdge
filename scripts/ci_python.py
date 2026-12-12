#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跑 `tests/test_*.py` 里的 Python 侧单元测试，汇总 [OK]/[FAIL]。

为什么需要它
------------
C++ 闸门（`scripts/ci_cpp.py`）只编译 `core_engine/tests/*.cpp`，管不到
`converter/gguf_import.py`。dev.50 那个 Q6_K 反量化 bug 就住在 Python 里：
C++ 一直是对的，所以 C++ 全绿、numpy parity 也全绿，模型还是答非所问。

现在 Python 侧也有真断言了（见 `tests/test_gguf_dequant.py`），这个脚本把它们
接进同一条闸门：

    python scripts/ci_python.py            # 跑全部
    python scripts/ci_python.py --only test_gguf_dequant

判据：任一测试退出码非 0，或出现 [FAIL]，整条就红。**没有测试**也算红 ——
"没有测试"不等于"通过了"。
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="跑 tests/test_*.py")
    ap.add_argument("--only", action="append", default=None, help="只跑指定测试（文件名不含 .py）")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    files = sorted(TESTS.glob("test_*.py"))
    if args.only:
        want = set(args.only)
        files = [p for p in files if p.stem in want]
    if not files:
        print("[ci_python] 没有找到 tests/test_*.py —— 闸门不完整，按失败处理")
        return 1

    total_ok = total_fail = 0
    bad = []
    for p in files:
        proc = subprocess.run([sys.executable, "-X", "utf8", str(p)],
                              cwd=str(ROOT), capture_output=True)
        text = (proc.stdout or b"").decode("utf-8", "replace") + \
               (proc.stderr or b"").decode("utf-8", "replace")
        for line in text.splitlines():
            print(line)
        m = re.search(r"\[CHECK-SITES\]\s*(\d+)\s*\(\[OK\]\s*(\d+)\s*/\s*\[FAIL\]\s*(\d+)", text)
        if m:
            total_ok += int(m.group(2))
            total_fail += int(m.group(3))
        if proc.returncode != 0 or (m and int(m.group(3)) > 0):
            bad.append(p.stem)

    print("")
    print("[ci_python] 汇总：[OK] %d / [FAIL] %d，%d/%d 份通过"
          % (total_ok, total_fail, len(files) - len(bad), len(files)))
    if bad:
        print("[ci_python] 失败：%s" % ", ".join(bad))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
