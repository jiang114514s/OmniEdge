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


def call(token: str, method: str, path: str, payload=None):
    req = urllib.request.Request(
        API + path,
        data=json.dumps(payload).encode() if payload is not None else None,
        method=method,
        headers={"Authorization": "token " + token,
                 "Accept": "application/vnd.github+json",
                 "User-Agent": "OmniEdge-publisher",
                 "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            body = r.read()
            return r.status, (json.loads(body) if body else {})
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode("utf-8", "replace")}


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

    files = collect()
    entries = []
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        st, res = call(token, "POST", "/repos/%s/%s/git/blobs" % (owner, args.repo),
                       {"content": base64.b64encode(p.read_bytes()).decode(),
                        "encoding": "base64"})
        if st not in (200, 201):
            print("blob 失败", rel, st, res, file=sys.stderr)
            return 1
        entries.append({"path": rel, "mode": "100644", "type": "blob", "sha": res["sha"]})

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
                    "body": body, "draft": False, "prerelease": False})
    print("commit", sha)
    print("release", st, rel.get("html_url", rel.get("error", "")))
    return 0 if st in (200, 201) else 1


if __name__ == "__main__":
    raise SystemExit(main())
