#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把当前工作区发布到 GitHub（不依赖 git 二进制，全走 REST API）。

为什么有这个脚本：这套开发环境里可能没有 git，但"发布"这件事不该被工具缺失卡住。
它做的就是一个最小 git 客户端：blob -> tree -> commit -> ref，然后按版本打 tag + release。

用法：
    export GH_TOKEN=...                 # 需要 repo 权限
    python scripts/publish_release.py \
        --repo OmniEdge --tag v0.1.1 \
        --message "fix: ..." --title "OmniEdge v0.1.1"

环境变量：
    GH_TOKEN    必填（不要写进仓库）
    REPO_NAME   默认 OmniEdge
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
from pathlib import Path

API = "https://api.github.com"
ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", "build",
             "runs", "outputs", ".gradle", ".idea", ".cxx", ".venv"}
SKIP_SUFFIX = {".pyc", ".omniex", ".part", ".so", ".o", ".a", ".apk", ".png", ".pt",
               ".safetensors", ".gguf"}


def keep_file(p: Path) -> bool:
    """docs/assets 里的 PNG 是要提交的（README 要用），其余图片一律不发。"""
    rel = p.relative_to(ROOT).as_posix()
    if p.suffix == ".png":
        return rel.startswith("docs/assets/")
    if p.suffix in SKIP_SUFFIX:
        return False
    return True


def call(token: str, method: str, path: str, payload=None, retries: int = 4):
    """带重试的 API 调用。

    真实遇到的坑：往 GitHub 传 blob 时偶发读超时（沙箱网络对大响应会卡住），
    不重试就会"卡在半路"，看起来像脚本死掉。所以：30s 超时 + 4 次退避重试 + 逐次打印。
    """
    body = json.dumps(payload).encode() if payload is not None else None
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(
            API + path,
            data=body,
            method=method,
            headers={"Authorization": "token " + token,
                     "Accept": "application/vnd.github+json",
                     "User-Agent": "OmniEdge-publisher",
                     "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            if e.code < 500 and e.code != 429:
                return e.code, {"error": detail}
            last = "%s %s" % (e.code, detail[:120])
        except Exception as e:                      # 超时 / 连接被重置
            last = "%s: %s" % (type(e).__name__, str(e)[:120])
        time.sleep(1.5 * (attempt + 1))
        print("    retry %d/%d %s %s (%s)" % (attempt + 1, retries, method, path[:60], last),
              flush=True)
    return 0, {"error": last or "unknown"}


def preflight() -> list:
    """发布前自检：把"引用存在性"这种低级错误挡在推送之前。

    真实事故：v0.6.0 发布时 CMakeLists 已经引用了 tests/test_prefill_parity.cpp，
    但那个文件我还没写 —— 于是 GitHub CI 的 cpp job 编译失败（1 error），
    而本地因为不用 cmake，根本没发现。**发布脚本必须自己检查这一致性。**
    """
    problems = []
    cmake = ROOT / "core_engine" / "CMakeLists.txt"
    if cmake.exists():
        import re
        text = cmake.read_text(encoding="utf-8")
        for block in re.findall(r"add_(?:executable|library)\(([^)]*)\)", text):
            parts = [p.strip() for p in block.replace("\n", " ").split() if p.strip()]
            for p in parts[1:]:
                if p.endswith(".cpp") or p.endswith(".c"):
                    if not (ROOT / "core_engine" / p).exists():
                        problems.append("CMake 引用了不存在的源文件: core_engine/" + p)
    ci = ROOT / ".github" / "workflows" / "ci.yml"
    if ci.exists():
        import re
        text = ci.read_text(encoding="utf-8")
        for m in re.findall(r"(?:python|python3)\s+([A-Za-z0-9_./-]+\.py)", text):
            if not (ROOT / m).exists():
                problems.append("CI 引用了不存在的脚本: " + m)
        # 只匹配"以 tests/ 开头"的路径，别把 converter/tests/... 截成 tests/...
        for m in re.findall(r"(?<![A-Za-z0-9_./-])tests/[A-Za-z0-9_./-]+\.(?:cpp|py)", text):
            if not (ROOT / m).exists():
                problems.append("CI 引用了不存在的测试: " + m)
    return problems


def collect():
    out = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            p = Path(dirpath) / fn
            if not keep_file(p):
                continue
            out.append(p)
    # models/ 与 data/ 只放 .gitkeep 与示例数据
    keep = []
    for p in out:
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith("models/") and p.name != ".gitkeep":
            continue
        keep.append(p)
    return sorted(keep)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("REPO_NAME", "OmniEdge"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--message", required=True)
    ap.add_argument("--title", default=None)
    ap.add_argument("--body-file", default="CHANGELOG.md")
    ap.add_argument("--prerelease", action="store_true", help="标成 pre-release（开发版）")
    args = ap.parse_args()

    token = os.environ.get("GH_TOKEN", "")
    if not token:
        print("缺少 GH_TOKEN 环境变量", file=sys.stderr)
        return 1

    st, me = call(token, "GET", "/user")
    if st != 200:
        print("鉴权失败:", st, me, file=sys.stderr)
        return 1
    owner = me["login"]

    st, ref = call(token, "GET", "/repos/%s/%s/git/ref/heads/main" % (owner, args.repo))
    parents = [ref["object"]["sha"]] if st == 200 and "object" in ref else []

    problems = preflight()
    if problems:
        print("preflight 失败，拒绝发布：", file=sys.stderr)
        for p in problems:
            print("  - " + p, file=sys.stderr)
        return 1
    print("preflight ok", flush=True)

    files = collect()
    print("collect %d files" % len(files), flush=True)
    entries = []
    for idx, p in enumerate(files):
        rel = p.relative_to(ROOT).as_posix()
        st, res = call(token, "POST", "/repos/%s/%s/git/blobs" % (owner, args.repo),
                       {"content": base64.b64encode(p.read_bytes()).decode(),
                        "encoding": "base64"})
        if st not in (200, 201):
            print("blob 失败", rel, st, res, file=sys.stderr)
            return 1
        entries.append({"path": rel, "mode": "100644", "type": "blob", "sha": res["sha"]})
        if (idx + 1) % 10 == 0:
            print("  uploaded %d/%d" % (idx + 1, len(files)), flush=True)

    st, tree = call(token, "POST", "/repos/%s/%s/git/trees" % (owner, args.repo),
                    {"tree": entries})
    if st not in (200, 201):
        print("tree 失败", tree, file=sys.stderr)
        return 1

    st, commit = call(token, "POST", "/repos/%s/%s/git/commits" % (owner, args.repo),
                      {"message": args.message, "tree": tree["sha"], "parents": parents})
    if st not in (200, 201):
        print("commit 失败", commit, file=sys.stderr)
        return 1
    sha = commit["sha"]

    call(token, "PATCH", "/repos/%s/%s/git/refs/heads/main" % (owner, args.repo),
         {"sha": sha, "force": True})
    call(token, "POST", "/repos/%s/%s/git/refs" % (owner, args.repo),
         {"ref": "refs/tags/" + args.tag, "sha": sha})

    body = ""
    bf = ROOT / args.body_file
    if bf.exists():
        text = bf.read_text(encoding="utf-8")
        marker = "## [" + args.tag.lstrip("v")
        idx = text.find(marker)
        body = text[idx:] if idx >= 0 else text

    st, rel = call(token, "POST", "/repos/%s/%s/releases" % (owner, args.repo),
                   {"tag_name": args.tag, "name": args.title or args.tag,
                    "body": body, "draft": False, "prerelease": bool(args.prerelease)})
    print("commit", sha)
    print("release", st, rel.get("html_url", rel.get("error", "")))
    return 0 if st in (200, 201) else 1


if __name__ == "__main__":
    raise SystemExit(main())
