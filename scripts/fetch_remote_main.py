"""把远端 main 的对象取到本地，然后报告它与本地历史的关系。

为什么需要这个脚本：
  本地仓库缺远端 main（6c4133b1f8cd）的 commit 对象，于是
  scripts/git_push.py 判定"与远端没有共同祖先"并拒绝推送（它从不 force push）。
  git.exe 的 smart-HTTP 在这台机器上被连接重置，dulwich 的 urllib3 栈却能连通，
  所以用 dulwich 定向 fetch 一个 ref，而不是整仓 clone。

用法：
  python fetch_remote_main.py [--remote github|gitcode] [--retries 8]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from dulwich import porcelain
from dulwich.repo import Repo

REMOTES = {
    "github": ("https://github.com/jiang114514s/OmniEdge.git", "GH_TOKEN", "jiang114514s"),
    "gitcode": ("https://gitcode.com/jiang114/OmniEdge.git", "GC_TOKEN", "jiang114"),
}


def with_token(url: str, token: str, user: str) -> str:
    if not token:
        return url
    proto, rest = url.split("://", 1)
    return f"{proto}://{user}:{token}@{rest}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--remote", default="github", choices=sorted(REMOTES))
    ap.add_argument("--retries", type=int, default=8)
    ap.add_argument("--ref", default="refs/heads/main")
    ap.add_argument("--local-ref", default="refs/remotes/gh/main")
    args = ap.parse_args(argv)

    url, env, user = REMOTES[args.remote]
    token = os.environ.get(env, "")
    if not token:
        print(f"缺少 {env}", file=sys.stderr)
        return 2
    auth_url = with_token(url, token, user)

    repo = Repo(args.repo)
    last = None
    for i in range(1, args.retries + 1):
        try:
            print(f"[fetch {i}/{args.retries}] all heads -> refs/remotes/origin/*")
            # dulwich 1.2.9 的 porcelain.fetch 没有 refspecs 参数，
            # 它固定把所有分支取到 refs/remotes/origin/*，正好够用。
            porcelain.fetch(repo, auth_url, quiet=False)
            print("fetch OK")
            last = None
            break
        except Exception as exc:  # 网络抖动是常态，逐次重试
            last = exc
            print(f"  failed: {type(exc).__name__}: {exc}")
            time.sleep(5)

    if last is not None:
        print("fetch 全部失败", file=sys.stderr)
        return 1

    remote_head = None
    for name, sha in sorted(repo.get_refs().items()):
        if b"refs/remotes" in name:
            print(f"  ref {name.decode()} -> {sha.decode()}")
            if name.endswith(b"/main") and remote_head is None:
                remote_head = sha
    if remote_head is None:
        print("fetch 后仍没有远端 main ref", file=sys.stderr)
        return 1

    local_head = repo.head()
    print(f"local  HEAD : {local_head.decode()}")
    print(f"remote main : {remote_head.decode()}")

    # 关系判定
    have_remote = False
    try:
        repo.get_object(remote_head)
        have_remote = True
    except KeyError:
        have_remote = False
    print(f"本地已有远端 main 的 commit 对象: {have_remote}")

    if have_remote:
        ahead = list(porcelain.get_tree_diff(
            repo, repo.get_object(local_head).tree, repo.get_object(remote_head).tree))
        print(f"local 相对 remote 的差异条目: {len(ahead)}")
        try:
            bases = repo.get_walker(include=[local_head], exclude=[remote_head])
            n = sum(1 for _ in bases)
            print(f"local 独有提交数（排除远端 main 可达）：{n}")
        except Exception as exc:
            print(f"  walker 失败: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
