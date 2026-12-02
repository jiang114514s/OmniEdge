#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
版本发布器（按 docs/release-policy.md 的规则执行）。

    python scripts/release.py status     # 当前计数
    python scripts/release.py dev        # 发开发版 v0.X.0-dev.N（GitHub + GitCode，prerelease）
    python scripts/release.py official   # 发正式版 v0.X.0（要求 10 个 dev 且 CI 全绿）
    python scripts/release.py prune      # 删除 CI 失败的开发版

环境变量：
    GH_TOKEN   GitHub token
    GC_TOKEN   GitCode token（可选；没有就只发 GitHub）
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

GH_API = "https://api.github.com"
REPO = os.environ.get("REPO_NAME", "OmniEdge")
DEV_PER_OFFICIAL = 10


def gh(method: str, path: str, payload=None):
    token = os.environ.get("GH_TOKEN", "")
    if not token:
        raise SystemExit("缺少 GH_TOKEN")
    req = urllib.request.Request(
        GH_API + path, method=method,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Authorization": "token " + token,
                 "Accept": "application/vnd.github+json",
                 "User-Agent": "OmniEdge-release", "Content-Type": "application/json"})
    # 网络层要重试：拉 release 列表时真的遇到过
    # http.client.IncompleteRead(374053 bytes read, 6619 more expected) ——
    # 一次瞬时抖动就让整个发版流程挂掉，没有道理。
    last_err = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                body = r.read()
                return r.status, (json.loads(body) if body else {})
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            # 4xx 是我们自己的问题，重试没用；5xx 与超时才重试
            if e.code < 500 and e.code not in (429,):
                return e.code, {"error": detail}
            last_err = "HTTP %d: %s" % (e.code, detail)
        except Exception as e:                        # IncompleteRead / 超时 / 连接重置
            last_err = "%s: %s" % (type(e).__name__, e)
        time.sleep(1.5 * (2 ** attempt))
    return 0, {"error": last_err}


def owner() -> str:
    st, me = gh("GET", "/user")
    if st != 200:
        raise SystemExit("GitHub 鉴权失败: %s" % me)
    return me["login"]


def tags() -> list:
    """拉全部 release。

    注意：失败时**不能**返回空列表 —— 否则计数会从 1 重来，拿已存在的 tag 去建 release，
    直接 422 already_exists（真实踩过）。
    """
    st, data = gh("GET", "/repos/%s/%s/releases?per_page=100" % (owner(), REPO))
    if st != 200:
        raise SystemExit("拉取 release 列表失败（%s）：%s" % (st, data))
    return data


def parse(tag: str):
    m = re.match(r"^v(\d+)\.(\d+)\.(\d+)(?:-dev\.(\d+))?$", tag)
    if not m:
        return None
    major, minor, patch, dev = m.groups()
    return dict(major=int(major), minor=int(minor), patch=int(patch),
                dev=int(dev) if dev else None)


def local_tests() -> bool:
    """发版前跑本地闸门：preflight + Python 12 项。"""
    sys.path.insert(0, str(ROOT / "scripts"))
    import publish_release as pub
    problems = pub.preflight()
    if problems:
        print("preflight 失败:", problems, file=sys.stderr)
        return False
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "run_all.py")],
                       capture_output=True, text=True, cwd=str(ROOT))
    ok = r.returncode == 0
    print("tests/run_all.py:", "PASS" if ok else "FAIL")
    if not ok:
        print(r.stdout[-1200:], file=sys.stderr)
    return ok


def cmd_status() -> int:
    rels = tags()
    devs = [r for r in rels if r.get("prerelease")]
    official = [r for r in rels if not r.get("prerelease")]
    print("正式版:", [r["tag_name"] for r in official][:5])
    print("开发版:", [r["tag_name"] for r in devs][:12])
    print("下一个正式版:", suggest_next(official))
    return 0


def suggest_next(official: list) -> str:
    parsed = [parse(r["tag_name"]) for r in official]
    parsed = [p for p in parsed if p]
    if not parsed:
        return "v0.1.0"
    top = max(parsed, key=lambda p: (p["major"], p["minor"], p["patch"]))
    return "v%d.%d.0" % (top["major"], top["minor"] + 1)


def cmd_dev() -> int:
    if not local_tests():
        print("本地闸门没过，拒绝发开发版", file=sys.stderr)
        return 1
    rels = tags()
    official = [r for r in rels if not r.get("prerelease")]
    target = suggest_next(official)                    # e.g. v0.10.0
    existing = {r["tag_name"] for r in rels}
    n = 1
    for r in rels:
        p = parse(r["tag_name"])
        # 注意：这里比的必须是**去掉 -dev.N 的基版本**。
        # 原来写成 "v%d.%d.0-dev." == target（target 是 "v0.10.0"），永远不成立，
        # 好在后面还有 while 兜底把 n 顶上去，所以 dev 编号一直是对的 —— 掩盖了这个 bug。
        if p and p["dev"] and "v%d.%d.0" % (p["major"], p["minor"]) == target:
            n = max(n, p["dev"] + 1)
    # 双保险：算出的 tag 若已存在（上次发布只成功一半就会出现），继续往后挪
    while ("%s-dev.%d" % (target, n)) in existing:
        n += 1
    tag = "%s-dev.%d" % (target, n)
    print("发开发版:", tag)

    env = dict(os.environ)
    rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "publish_release.py"),
                          "--repo", REPO, "--tag", tag,
                          "--message", "dev: %s" % tag,
                          "--title", "%s (dev build %d/%d)" % (tag, n, DEV_PER_OFFICIAL),
                          "--prerelease"], env=env)
    if rc != 0:
        print("GitHub 发布失败", file=sys.stderr)
        return rc
    (ROOT / "VERSION").write_text("%s\n" % tag.lstrip("v"), encoding="utf-8")
    if os.environ.get("GC_TOKEN"):
        subprocess.call([sys.executable, str(ROOT / "scripts" / "publish_gitcode.py"),
                         "--owner", os.environ.get("GC_OWNER", owner()),
                         "--repo", REPO, "--tag", tag,
                         "--title", "%s (dev)" % tag, "--notes-file", "CHANGELOG.md"],
                        env=env)
    print("dev 发布完成:", tag, "(本地计数器已写入 VERSION)")
    return 0


def cmd_official() -> int:
    if not local_tests():
        print("本地闸门没过，拒绝发正式版", file=sys.stderr)
        return 1
    rels = tags()
    official = [r for r in rels if not r.get("prerelease")]
    target = suggest_next(official)
    devs = []
    for r in rels:
        p = parse(r["tag_name"])
        # 同上：比基版本，不要比 "-dev." 前缀（那条判断永远为假，导致计数恒为 0）
        if p and p["dev"] and "v%d.%d.0" % (p["major"], p["minor"]) == target:
            devs.append(r)
    print("目标正式版:", target, "| 已累计 dev:", len(devs))
    if len(devs) < DEV_PER_OFFICIAL:
        print("开发版不足 %d 个（当前 %d），按策略不发正式版" % (DEV_PER_OFFICIAL, len(devs)),
              file=sys.stderr)
        return 1

    # 最新 commit 的 CI 必须全绿
    st, runs = gh("GET", "/repos/%s/%s/actions/runs?per_page=1" % (owner(), REPO))
    if st == 200 and runs.get("workflow_runs"):
        run = runs["workflow_runs"][0]
        if run.get("conclusion") != "success":
            print("最新 CI 不是 success（%s），拒绝发正式版" % run.get("conclusion"),
                  file=sys.stderr)
            return 1
    env = dict(os.environ)
    rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "publish_release.py"),
                          "--repo", REPO, "--tag", target,
                          "--message", "release: %s" % target,
                          "--title", "OmniEdge %s" % target], env=env)
    if rc != 0:
        return rc
    if os.environ.get("GC_TOKEN"):
        subprocess.call([sys.executable, str(ROOT / "scripts" / "publish_gitcode.py"),
                         "--owner", os.environ.get("GC_OWNER", owner()),
                         "--repo", REPO, "--tag", target, "--title", "OmniEdge %s" % target,
                         "--notes-file", "CHANGELOG.md"], env=env)
    (ROOT / "VERSION").write_text("%s\n" % target.lstrip("v"), encoding="utf-8")
    print("正式版发布完成:", target)
    return 0


def cmd_prune() -> int:
    """删除 CI 失败的开发版（GitHub + GitCode）。正式版永不删。"""
    who = owner()
    st, runs = gh("GET", "/repos/%s/%s/actions/runs?per_page=100" % (who, REPO))
    bad_shas = set()
    if st == 200:
        for r in runs.get("workflow_runs", []):
            if r.get("conclusion") == "failure":
                bad_shas.add(r["head_sha"])
    removed = 0
    for r in tags():
        if not r.get("prerelease"):
            continue
        tag = r["tag_name"]
        st, ref = gh("GET", "/repos/%s/%s/git/ref/tags/%s" % (who, REPO, tag))
        sha = (ref.get("object") or {}).get("sha") if st == 200 else None
        if sha and sha in bad_shas:
            gh("DELETE", "/repos/%s/%s/releases/%d" % (who, REPO, r["id"]))
            gh("DELETE", "/repos/%s/%s/git/refs/tags/%s" % (who, REPO, tag))
            print("删除失败开发版:", tag)
            removed += 1
    print("prune 完成，删除 %d 个" % removed)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["status", "dev", "official", "prune"])
    args = ap.parse_args()
    return {"status": cmd_status, "dev": cmd_dev,
            "official": cmd_official, "prune": cmd_prune}[args.action]()


if __name__ == "__main__":
    raise SystemExit(main())
