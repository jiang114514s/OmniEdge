#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把仓库同步到 GitCode（api.gitcode.com v5，Gitee 风格 API）。

为什么单独写：GitCode 的 Contents API 一次只能提交一个文件，而且对空文件（.gitkeep）会报
"content must not be empty"，还有 429 限流。这些坑都写在下面对应位置了。

用法：
    export GC_TOKEN=...           # GitCode 私人令牌（在 设置 → 访问令牌 里生成）
    python scripts/publish_gitcode.py --owner jiang114 --repo OmniEdge \
        --tag v0.8.0 --title "OmniEdge v0.8.0 — 12.8 tok/s" --notes-file CHANGELOG.md

说明：
  * 只上传有变化的文件（先 GET 拿远端内容做 sha256 比对），省时间也省限额；
  * 每个文件一个 commit（API 限制），提交信息统一为 "chore: sync <path>"；
  * --tag 会额外创建一个 tag + release（GitCode 支持 Gitee 风格的 /releases）。
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import publish_release as pub  # noqa: E402  复用它收集文件 / preflight

API = "https://api.gitcode.com/api/v5"


class Client:
    def __init__(self, token: str):
        self.token = token

    def call(self, method: str, path: str, payload=None, retries: int = 4):
        sep = "&" if "?" in path else "?"
        url = API + path + sep + "access_token=" + urllib.parse.quote(self.token)
        data = json.dumps(payload).encode() if payload is not None else None
        last = ""
        for attempt in range(retries):
            req = urllib.request.Request(
                url, data=data, method=method,
                headers={"Content-Type": "application/json;charset=UTF-8",
                         "User-Agent": "OmniEdge-publisher"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    body = r.read()
                    return r.status, (json.loads(body) if body else {})
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")
                if e.code == 429:                      # 限流：退避重试
                    last = "429"
                    time.sleep(5 * (attempt + 1))
                    continue
                if e.code < 500:
                    return e.code, {"error": detail[:200]}
                last = detail[:120]
            except Exception as exc:
                last = str(exc)[:100]
            time.sleep(2 * (attempt + 1))
        return 0, {"error": last}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--branch", default="main")
    ap.add_argument("--tag", default="")
    ap.add_argument("--title", default="")
    ap.add_argument("--notes-file", default="CHANGELOG.md")
    # 只建 tag/release，不同步文件。
    #
    # 为什么需要：Contents API 一次只能提交一个文件，166 个文件在这条
    # 出网链路上要跑几小时（实测单次 GitHub API 就要 200 秒）。
    # 而「创建 release」和「同步文件」是两件独立的事 —— release 只依赖 tag。
    # 拆开之后可以先让 release 落地，代码再慢慢补。
    ap.add_argument("--skip-sync", action="store_true",
                    help="只创建 tag/release，不逐个同步文件")
    args = ap.parse_args()

    token = os.environ.get("GC_TOKEN", "")
    if not token:
        print("缺少 GC_TOKEN", file=sys.stderr)
        return 1
    problems = pub.preflight()
    if problems:
        print("preflight 失败：", problems, file=sys.stderr)
        return 1

    cli = Client(token)
    repo_path = "/repos/%s/%s" % (args.owner, args.repo)

    # ---- 先确认远端仓库存在（首次发布必须）----
    #
    # 与 GitHub 那条路径同样的问题：下面每一行都直接写
    # /repos/{owner}/{repo}/contents/...，仓库不存在时全部 404。
    #
    # 区别：GitHub 有公开的 `POST /user/repos` 可以程序化建仓，
    # GitCode 这边的创建入口在网页端/另一套接口上，**没有可靠地程序化建仓**。
    # 所以这里选择**尽早失败并说清怎么办**，而不是让 159 个文件
    # 逐个 404、最后只报一句 "failed=159"。
    st, probe = cli.call("GET", repo_path)
    if st == 404:
        print(
            "远端仓库 %s/%s 不存在。\n"
            "  GitHub 侧 publish_release.py 会自动创建；GitCode 侧需要在网页上先建好仓库：\n"
            "    https://gitcode.com/%s  ->  新建仓库 %s\n"
            "  建好（哪怕是空仓库、带一个 README）之后重跑本脚本即可。"
            % (args.owner, args.repo, args.owner, args.repo),
            file=sys.stderr)
        return 2
    if st not in (200, 201):
        print("无法确认仓库状态: %s %s" % (st, str(probe)[:200]), file=sys.stderr)
        return 1

    changed = same = failed = 0

    for p in ([] if args.skip_sync else pub.collect()):
        rel = p.relative_to(ROOT).as_posix()
        raw = p.read_bytes()
        url = repo_path + "/contents/" + urllib.parse.quote(rel)
        if not raw:
            raw = b"\n"                              # GitCode 不接受空文件
        payload = {"content": base64.b64encode(raw).decode(),
                   "message": "chore: sync " + rel, "branch": args.branch}

        def remote_sha():
            """取远端 blob 的 sha 与内容 sha256；取不到返回 (None, None)。

            这里的 GET 会**偶发失败**（真机上见过 403/超时/返回体缺 content），
            而原来的写法是"取不到 sha 就当新文件 POST"，于是 POST 撞上
            "The path cannot be created: X ,because X already exist" 400。
            每次随机几个文件报这个错，看起来像 GitCode 的 bug，其实是这一条的分支写漏了。
            """
            for _ in range(3):
                st, cur = cli.call("GET", url)
                if st == 200 and isinstance(cur, dict):
                    sha = cur.get("sha")
                    if cur.get("content"):
                        return sha, hashlib.sha256(base64.b64decode(cur["content"])).hexdigest()
                    if sha:
                        return sha, None
                time.sleep(1.5)
            return None, None

        sha, remote_hash = remote_sha()
        if remote_hash is not None and remote_hash == hashlib.sha256(raw).hexdigest():
            same += 1
            continue

        if sha:
            payload["sha"] = sha
            st2, res = cli.call("PUT", url, payload)
        else:
            st2, res = cli.call("POST", url, payload)
        # POST 撞"已存在" → 说明 GET 没拿到 sha，重新取一次再 PUT（不要直接放弃）
        if st2 == 400 and "already exist" in str(res).lower():
            sha2, _ = remote_sha()
            if sha2:
                payload["sha"] = sha2
                st2, res = cli.call("PUT", url, payload)
        if st2 in (200, 201):
            changed += 1
            print("  ~ " + rel, flush=True)
        else:
            failed += 1
            print("  FAIL %s (%s) %s" % (rel, st2, str(res)[:160]), file=sys.stderr, flush=True)
        time.sleep(1.0)

    print("sync done: changed=%d unchanged=%d failed=%d" % (changed, same, failed))

    if args.tag:
        # 复用 publish_release 的实现，不要在两边各写一份 ——
        # 之前这里用的是 `text.find("## [" + ver + "]")`，正式版
        # （CHANGELOG 里只有 dev 条目）会回退成整个文件。GitHub 那条路径
        # 已经修过了，这里如果继续各写一份，就只会修一边。
        notes = ""
        if args.notes_file and (ROOT / args.notes_file).exists():
            text = (ROOT / args.notes_file).read_text(encoding="utf-8")
            notes, how = pub.extract_release_notes(args.tag, text)

            # whole-file 必须**拒绝发送**，不能带着整份 CHANGELOG 去撞远端。
            #
            # 这条是踩出来的：dev.39 和 dev.40 各撞了一次
            #   release: 400 The description is out of max length (65535 characters)
            # 原因都是 CHANGELOG 里还没有这个 tag 的小节，extract_release_notes
            # 退回 whole-file（11 万字符）。原来的代码只打一行 [warn] 就继续发，
            # 把「这个版本没有自己的说明」这个真实问题，延后成远端的一个 400。
            #
            # 拒绝发送反而更友好：错误在本地说清楚，附带怎么修。
            if how == "whole-file":
                print("[abort] CHANGELOG 里找不到 %s 的小节，release notes 会退回整个文件"
                      "（%d 字符），GitCode 上限 65535，必定 400。" % (args.tag, len(notes)),
                      file=sys.stderr)
                print("        先在 CHANGELOG.md 顶部补一节 '## [%s]'，再重跑。"
                      % args.tag.lstrip("v"), file=sys.stderr)
                print("        代码已经同步完成（上面的 sync done），只有 release 没建。",
                      file=sys.stderr)
                return 2
            if how != "exact":
                print("[warn] release notes 来源: " + how, file=sys.stderr)
        # 开发版要标成 prerelease（GitHub 那边是 --prerelease，这里保持一致）
        is_dev = "-dev." in args.tag
        st, rel_res = cli.call("POST", repo_path + "/releases", {
            "tag_name": args.tag, "name": args.title or args.tag,
            "body": notes, "target_commitish": args.branch, "prerelease": is_dev})
        print("release:", st, str(rel_res)[:200])
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
