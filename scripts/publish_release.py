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

# 目录**前缀**也要跳过的。为什么需要单独一组：
#
# SKIP_DIRS 是 `os.walk` 里的精确集合判断，所以 "build" 只挡住名字**正好叫**
# build 的目录，挡不住 build_v7 / build_test / build_ab / build_gate 这些。
# 而 .gitignore 里写的是 `build_*/`（前缀通配），两套规则不一致 ——
# 后果是 release 会把编译产物当资产推上去。
#
# 实测（v0.11.0-dev.13 自查）：collect() 收了 4438 个文件 / 102 MB，其中
#   build_v7     2299 files  54.7 MB
#   build_test   1891 files  34.7 MB
#   build_qa_clean 56 files   1.9 MB
#   build_ab       23 files   0.6 MB
#   build_gate      9 files   3.4 MB
# 也就是说 **89 MB 的 .obj/.exe/.pdb 会变成 GitHub release 资产**。
#
# 这不只是"上传慢"：release 页面上会挂一堆编译中间件，而且这些文件的路径
# 带着本机绝对路径信息，没有任何发布价值。修法是让这里和 .gitignore 对齐。
SKIP_DIR_PREFIXES = ("build_", "cmake-build-")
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



def extract_release_notes(tag: str, changelog: str | None = None) -> tuple:
    """从 CHANGELOG 提取某个 tag 对应的段落。返回 (正文, 说明)。

    为什么单独抽出来：GitHub（publish_release.py）和 GitCode
    （publish_gitcode.py）都要做这件事，两边各写一份必然只修一边。

    ---- 修掉的两个缺陷 ----
    缺陷 1（真 bug）：原本用 `text.find("## [" + ver + "]")`，
    正式版 v0.11.0 在 CHANGELOG 里没有对应标题（只有 v0.11.0-dev.N），
    于是 `idx < 0` 回退成**整个文件** —— 68112 字符全塞进 release notes。
    正式版发布时必然触发，而正式版恰恰最需要干净 notes。

    缺陷 2（脆弱）：`## [0.11.0-dev.1]` 没误匹配 `dev.10`，
    只因为它带了收尾的 `]`。靠巧合成立，不是靠结构。

    ---- 现在的规则 ----
    1. 行首精确匹配 `## [<ver>]`（<ver> 后面必须紧跟 `]`）；
    2. 正式版找不到时，**退而取该基版本下编号最大的 dev 段落**
       （正式版的内容就是这批 dev 的汇总），并说明用的是哪一段；
    3. 仍找不到才回退整份文件，并在说明里明确告警；
    4. 段落范围 = 匹配行 ~ 下一个 `## [` 行之前（不含）。
    """
    import re as _re

    if changelog is None:
        cl = ROOT / "CHANGELOG.md"
        changelog = cl.read_text(encoding="utf-8") if cl.exists() else ""

    ver = tag.lstrip("v").strip()
    lines = changelog.split("\n")

    def section_at(idx_line: int) -> str:
        out = []
        for ln in lines[idx_line:]:
            if out and _re.match(r"^## \[", ln):
                break
            out.append(ln)
        return "\n".join(out).strip()

    # ---- 1. 精确匹配 ----
    exact = _re.compile(r"^## \[" + _re.escape(ver) + r"\]")
    for i, ln in enumerate(lines):
        if exact.match(ln):
            return section_at(i), "exact"

    # ---- 2. 正式版回退到同基版本的最大 dev 段 ----
    m = _re.match(r"^(\d+)\.(\d+)\.0$", ver)
    if m:
        # CHANGELOG 标题里**没有** v 前缀（`## [0.11.0-dev.20]`），
        # 而 git tag 有（`v0.11.0-dev.20`）。第一版这里写成 "v%s.%s.0-dev."
        # 多带了一个 v，导致正式版回退永远匹配不上 —— 白写了。
        base = "%s.%s.0-dev." % (m.group(1), m.group(2))
        best_i, best_n = -1, -1
        pat = _re.compile(r"^## \[" + _re.escape(base) + r"(\d+)\]")
        for i, ln in enumerate(lines):
            mm = pat.match(ln)
            if mm:
                n = int(mm.group(1))
                if n > best_n:
                    best_n, best_i = n, i
        if best_i >= 0:
            body = section_at(best_i)
            header = ("本段取自 %s%d（该正式版本尚未单独撰写条目时的回退）。\n"
                      "建议正式发布前在 CHANGELOG 补一个 `## [%s]` 汇总段。\n\n"
                      % (base, best_n, ver))
            return header + body, "fallback-dev.%d" % best_n

    # ---- 3. 整份文件（明确告警）----
    warn = ("[!] CHANGELOG 里找不到 `## [%s]` 段，这里退回了整份文件。"
            "正式发布前请补写该版本的汇总条目。\n\n" % ver)
    return warn + changelog.strip(), "whole-file"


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

    # 资产合理性：防止把编译产物当 release 资产推上去。
    #
    # 真实事故（v0.11.0-dev.13 自查发现）：SKIP_DIRS 里写的是 "build"，
    # 而 os.walk 用的是精确集合判断，挡不住 build_v7 / build_test 这类
    # 带后缀的目录。实测会收 4438 个文件 / 102 MB，其中 89 MB 是 .obj/.exe。
    # 修好之后再加这道检查，是为了防止以后新增 build_xxx 目录时又漏掉。
    for d in ("build",):
        if d in SKIP_DIRS:
            continue
        problems.append("SKIP_DIRS 丢掉了 build，编译产物会被推成 release 资产")
    if not SKIP_DIR_PREFIXES:
        problems.append("SKIP_DIR_PREFIXES 为空，build_* 目录会被推成 release 资产")
    return problems


def collect():
    out = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames
                       if d not in SKIP_DIRS and not d.startswith(SKIP_DIR_PREFIXES)]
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

    # ---- 确保远端仓库存在（首次发布必须有这一步）----
    #
    # 真实处境：本仓库从来没有发布过 —— 本地没有配置任何 remote，
    # 线上 release 列表为空。而下面的每一行都直接调 /repos/{owner}/{repo}/...，
    # 仓库不存在时**全部 404**，第一次发布会在这里失败。
    #
    # 所以先在缺仓库时把它建出来。已存在（200）就直接继续，
    # 只有 404 才创建 —— 别的错误码（403 权限不足等）必须原样报出来，
    # 不能吞掉假装建成功了。
    st, probe = call(token, "GET", "/repos/%s/%s" % (owner, args.repo))
    if st == 404:
        st2, created = call(token, "POST", "/user/repos", {
            "name": args.repo,
            "description": "OmniEdge — 端侧推理引擎（CPU+Vulkan 混合，.omniex 量化格式）",
            "private": False,
            "has_issues": True,
            "has_wiki": False,
        })
        if st2 not in (200, 201):
            print("创建仓库失败:", st2, created, file=sys.stderr)
            return 1
        print("已创建远端仓库 %s/%s" % (owner, args.repo), flush=True)
    elif st != 200:
        print("无法确认仓库状态:", st, probe, file=sys.stderr)
        return 1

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
        # 与 publish_gitcode.py 共用同一实现。这里原来各写一份，
        # 结果两处的 find 逻辑都有同一个缺陷（正式版找不到标题就回退整份文件），
        # 修的时候只修了一处 —— 所以现在强制走 extract_release_notes。
        body, how = extract_release_notes(args.tag, text)
        if how != "exact":
            print("[warn] release notes 来源: " + how, file=sys.stderr)

    st, rel = call(token, "POST", "/repos/%s/%s/releases" % (owner, args.repo),
                   {"tag_name": args.tag, "name": args.title or args.tag,
                    "body": body, "draft": False, "prerelease": bool(args.prerelease)})
    print("commit", sha)
    print("release", st, rel.get("html_url", rel.get("error", "")))
    return 0 if st in (200, 201) else 1


if __name__ == "__main__":
    raise SystemExit(main())
