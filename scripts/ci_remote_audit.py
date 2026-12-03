#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""远端内容闸门：直接向 GitHub 拉真实 blob，逐条核对字节数与行数。

为什么需要这个东西
------------------
这个仓库被整片回滚过两次（01:04:33 / 01:31:31），而且出现过"以为推上去了、
其实推的是旧版"的情况。所有人都可能误判工作区状态 —— 包括我。

所以判据不能是"我看了一眼工作区"、"大小看起来对"，只能是：
    **从远端把字节拉下来，跟期望逐条比对。**

用法
----
    python scripts/ci_remote_audit.py              # 用内置清单
    python scripts/ci_remote_audit.py --json out.json
    python scripts/ci_remote_audit.py --ref <sha>  # 指定提交

退出码
------
    0  全部一致
    1  有不一致 / 缺失
    2  网络或鉴权失败（不是内容问题，别误判为代码错）

凭证
----
    GH_TOKEN 环境变量。仓库是公开的，匿名也能读；带 token 只是为了避免限流。
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request

API = "https://api.github.com/repos/jiang114514s/OmniEdge"

# (路径, 期望字节数, 期望行数, 说明)
# 期望值是"正确版本"的指纹。回滚后的旧版会在字节数上立刻暴露。
MANIFEST = [
    # ---- 测试入口：回滚后是 19763 B / 485 行（12 条用例，缺 --with-cpp）
    ("tests/run_all.py",                          27482, 636, "16 条用例 + --with-cpp/-k/--list"),
    # ---- CI：回滚后是 4154 B / 110 行（4 个 job）
    (".github/workflows/ci.yml",                   5953, 135, "5 个 job（python/cpp/jni-hostcheck/cli/parity）"),
    # ---- 闸门脚本
    ("scripts/ci_cpp.py",                         33208, 0, "C++ 闸门（三方对账 + tally 自测 + --allow-missing-sites）"),
    ("scripts/ci_parity.py",                       9954, 222, "真实 0.5B numpy<->C++ 端到端"),
    ("scripts/ci_selftest.py",                     4680, 139, "闸门自检"),
    ("tests/test_kernel_parity.py",               15257, 319, "kernel 级对拍"),
    # ---- C++ 测试
    ("core_engine/tests/test_kernel_correctness.cpp", 30456, 0, "算子/分页KV/分块argmax/matmul_topk(G组5条)"),
    ("core_engine/tests/test_exp_accuracy.cpp",     5936, 0, "exp 近似函数级判据"),
    ("core_engine/tests/test_lmhead_topk.cpp",      4018, 102, "分块 top-k 等价性"),
    ("core_engine/tests/test_forward.cpp",          5358, 0, "前向：avx2 vs 标量（原 [OK]x0）"),
    ("core_engine/tests/test_prefill_parity.cpp",   4554, 0, "prefill vs 逐 token（原 [OK]x0）"),
    # ---- 核心源码（本版修复的主体）
    ("core_engine/src/omni_ops.cpp",              48357, 1100, "含 omni_exp_ps256 / matmul_topk_parallel"),
    ("core_engine/include/omni/omni_ops.h",        6953, 122, "含 omni_exp_approx / matmul_topk_parallel"),
    ("core_engine/src/omni_graph.cpp",            38447, 0,   "Qwen2 forward（行数不计）"),
    ("core_engine/src/omni_thread_pool.cpp",      11289, 0,   "工作窃取 + blocks_done_ 收口"),
    ("core_engine/src/omni_hybrid.cpp",            8833, 0,   "标定独立临时缓冲"),
    # ---- 文档
    ("docs/parity.md",                             5607, 150, "精度口径（1.5e-02 已作废）"),
    ("docs/incidents.md",                          8340, 217, "4 条真实事故"),
    # ---- 版本
    ("VERSION",                                      13, 1,   "0.11.0-dev.5\n"),
]


def _get(url: str, token: str | None, raw: bool = False) -> bytes:
    """带重试的 GET。

    GitHub 偶发 RemoteDisconnected / 超时（本机实测），一次失败不代表内容有问题。
    重试 3 次仍失败才报错 —— 但报的是 ERROR（exit 2 口径），不是 DIFF，
    避免把网络抖动误判成"文件是旧版"。
    """
    headers = {"User-Agent": "omni-audit", "Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = "token " + token
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as resp:
                return resp.read()
        except Exception as exc:                      # 网络类，可重试
            last = exc
            time.sleep(2 * (attempt + 1))
    raise last


def fetch_text(path: str, ref: str | None, token: str | None) -> bytes:
    if ref:
        url = "%s/contents/%s?ref=%s" % (API, path, ref)
        meta = json.loads(_get(url, token))
        if isinstance(meta, list):
            raise RuntimeError("%s 是目录不是文件" % path)
        if meta.get("encoding") == "base64":
            return base64.b64decode(meta["content"])
        return _get(meta["download_url"], token)
    # 无 ref：走 git trees 一次性拿全量 sha，再逐个取 blob
    head = json.loads(_get(API + "/git/ref/heads/main", token))["object"]["sha"]
    tree = json.loads(_get("%s/git/trees/%s?recursive=1" % (API, head), token))["tree"]
    idx = {e["path"]: e for e in tree if e["type"] == "blob"}
    entry = idx.get(path)
    if entry is None:
        raise KeyError(path)
    blob = json.loads(_get("%s/git/blobs/%s" % (API, entry["sha"]), token))
    return base64.b64decode(blob["content"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="核对远端仓库的真实文件内容")
    ap.add_argument("--ref", default=None, help="指定提交 sha / 分支 / tag")
    ap.add_argument("--json", default=None, help="把结果写成 JSON")
    ap.add_argument("--token-env", default="GH_TOKEN")
    args = ap.parse_args(argv)

    token = os.environ.get(args.token_env)
    head_url = API + ("/commits/" + args.ref if args.ref else "/git/ref/heads/main")
    try:
        head = (json.loads(_get(API + "/git/ref/heads/main", token))["object"]["sha"]
                if not args.ref else args.ref)
    except Exception as exc:
        print("[!] 取不到远端 head: %s: %s" % (type(exc).__name__, exc))
        return 2

    print("远端: %s" % head)
    print("")
    print("%-48s %9s %9s %6s  %s" % ("路径", "远端 B", "期望 B", "行", "结果"))
    print("-" * 96)

    results = []
    bad = 0
    for path, size, lines, note in MANIFEST:
        try:
            data = fetch_text(path, args.ref, token)
        except KeyError:
            print("%-48s %9s %9s %6s  MISSING  %s" % (path, "-", str(size), "-", note))
            results.append({"path": path, "status": "missing"})
            bad += 1
            continue
        except Exception as exc:
            print("%-48s %9s %9s %6s  ERROR %s: %s"
                  % (path, "-", str(size), "-", type(exc).__name__, str(exc)[:40]))
            results.append({"path": path, "status": "error", "why": str(exc)[:100]})
            bad += 1
            continue

        n_lines = data.count(b"\n")
        ok_size = len(data) == size
        ok_lines = (lines == 0) or (n_lines == lines)
        ok = ok_size and ok_lines
        if not ok:
            bad += 1
        print("%-48s %9d %9d %6d  %s  %s"
              % (path, len(data), size, n_lines, "OK  " if ok else "DIFF", note))
        results.append({"path": path, "remote_bytes": len(data),
                        "expect_bytes": size, "remote_lines": n_lines,
                        "expect_lines": lines, "ok": ok})

    print("")
    if bad:
        print("== 远端内容闸门：失败 %d 项 ==" % bad)
        print("   拒绝发版。上面标 DIFF/MISSING 的，要么工作区没落住，要么推错了。")
    else:
        print("== 远端内容闸门：全部一致（%d 项）==" % len(MANIFEST))

    if args.json:
        with open(args.json, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"ref": head, "results": results}, f,
                      ensure_ascii=False, indent=1)
        print("   结果已写入 %s" % args.json)

    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
