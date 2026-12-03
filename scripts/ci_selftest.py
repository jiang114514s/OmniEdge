#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试清理 + 闸门自检（qa）。

    python scripts/ci_selftest.py            # 清掉仓库根目录的临时产物 + 检查 .gitignore 覆盖
    python scripts/ci_selftest.py --check    # 只检查，不删除（CI 里用这个）

为什么需要它：
  测试产物一旦写到仓库根目录（例如早期用 pwsh 的 "cmd > qa_forward_out.txt"，
  PowerShell 会按 UTF-16LE 写，文件根本不是 UTF-8 编码），就会：
    1) 混进 git status，被误提交；
    2) 让"这个文件到底是什么编码"变成需要人来判断的事。
  所以这里列出所有**不该出现在仓库根**的产物模式，发现就报错（并清理）。

检查项：
  1. 仓库根下的临时产物（qa_*.txt、*_out.txt、*_err.txt、*.log、临时 .omniex 等）不存在；
  2. .gitignore 覆盖了测试产物的落点：build/ 与 models/；
  3. 仓库里没有非 UTF-8 的文本文件（只查常见源码/文档后缀，跳过 build/ 等生成目录）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 仓库根下不允许存在的临时产物（前缀/后缀匹配）
FORBIDDEN_PATTERNS = [
    "qa_*.txt", "*_out.txt", "*_err.txt", "*.log", "*.tmp",
    "test_forward", "test_forward.exe", "test_ops", "test_ops.exe",
    "test_hybrid", "test_hybrid.exe", "test_kernel_correctness", "test_kernel_correctness.exe",
    "test_exp_accuracy", "test_exp_accuracy.exe",
    "tiny.omniex", "roundtrip.omniex",
]

SKIP_DIRS = {"build", ".git", "runs", "models", "data", "node_modules", ".github_ignore"}
TEXT_EXT = {".md", ".py", ".cpp", ".h", ".hpp", ".yml", ".yaml", ".txt", ".kt", ".json",
            ".sh", ".cmake", ".gradle", ".kts", ".cmake", ".in"}


def say(msg: str = "") -> None:
    print(msg, flush=True)


def find_strays() -> list:
    out = []
    for pat in FORBIDDEN_PATTERNS:
        for p in ROOT.glob(pat):
            if p.is_file():
                out.append(p)
    return sorted(set(out))


def gitignore_ok() -> list:
    problems = []
    gi = ROOT / ".gitignore"
    if not gi.exists():
        return ["没有 .gitignore"]
    text = gi.read_text(encoding="utf-8", errors="replace")
    lines = {ln.strip() for ln in text.splitlines()}
    for need in ("build/", "models/"):
        if need not in lines:
            problems.append(".gitignore 缺少 %s（测试/模型产物会混进 git status）" % need)
    return problems


def non_utf8_files() -> list:
    bad = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if rel.parts and rel.parts[0] in SKIP_DIRS:
            continue
        if p.suffix.lower() not in TEXT_EXT and p.name.lower() not in (".gitignore", ".gitattributes"):
            continue
        try:
            raw = p.read_bytes()
        except Exception:
            continue
        if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
            bad.append((str(rel), "UTF-16（PowerShell 重定向的典型产物）"))
            continue
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            bad.append((str(rel), "非 UTF-8: %s" % exc))
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="测试产物清理与闸门自检")
    ap.add_argument("--check", action="store_true", help="只检查不删除")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    problems = 0

    strays = find_strays()
    if strays:
        if args.check:
            for p in strays:
                say("[stray] 不该出现在仓库根：%s（%d 字节）" % (p.name, p.stat().st_size))
            problems += len(strays)
        else:
            for p in strays:
                say("[clean] 删除 %s（%d 字节）" % (p.name, p.stat().st_size))
                p.unlink()
    else:
        say("[clean] 仓库根没有临时产物")

    for msg in gitignore_ok():
        say("[gitignore] %s" % msg)
        problems += 1

    bad = non_utf8_files()
    for name, why in bad:
        say("[encoding] %s：%s" % (name, why))
    problems += len(bad)
    if not bad:
        say("[encoding] 所有文本文件都是 UTF-8（U+FFFD 检查见 scripts 之外的工具）")

    if problems:
        say("")
        say("[selftest] 发现 %d 个问题" % problems)
        return 1
    say("")
    say("[selftest] 干净")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
