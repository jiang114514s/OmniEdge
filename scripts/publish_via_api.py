"""通过 GitHub REST API 发布提交（绕开 git smart-HTTP）。

为什么需要它：
  这台机器上 `git push` 报 "Recv failure: Connection was reset"，
  dulwich 的 push 报 "object header exceeds maximum size"，
  但 https://api.github.com 稳定可达（1.7s）。所以直接用 Git Data API
  上传 blob -> 建子树 -> 建根树 -> 建 commit -> 移动 ref -> 建 tag。

用法：
  python publish_api.py --repo <本地仓库> --owner jiang114514s --repo-name OmniEdge \
      --parent 6c4133b1f8cd --message-file msg.txt --tag v0.11.0-dev.48 [--dry-run]

设计上的两个克制：
  1. 只上传内容真的变了的 blob（拿远端递归树比 sha），不重传整仓。
  2. ref 只做 fast-forward：若远端 main 不是 --parent，直接拒绝，绝不 force。
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import PurePosixPath

API = "https://api.github.com"


class Api:
    def __init__(self, token: str):
        self.token = token
        self.calls = 0

    def request(self, method: str, path: str, payload=None, *, raw: bytes | None = None,
                content_type: str = "application/json", retries: int = 6):
        url = path if path.startswith("http") else API + path
        body = raw if raw is not None else (
            json.dumps(payload).encode() if payload is not None else None)
        headers = {
            "Authorization": f"token {self.token}",
            "User-Agent": "omni-publish",
            "Accept": "application/vnd.github+json",
        }
        if body is not None:
            headers["Content-Type"] = content_type
        last = None
        for attempt in range(1, retries + 1):
            try:
                req = urllib.request.Request(url, data=body, headers=headers, method=method)
                with urllib.request.urlopen(req, timeout=60) as resp:
                    self.calls += 1
                    data = resp.read()
                    return json.loads(data) if data else {}
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:400]
                # 4xx 是逻辑错误，重试没意义（409 冲突除外）
                if exc.code < 500 and exc.code != 409:
                    raise SystemExit(f"{method} {path} -> HTTP {exc.code}: {detail}")
                last = f"HTTP {exc.code}: {detail}"
            except Exception as exc:
                last = f"{type(exc).__name__}: {exc}"
            print(f"    retry {attempt}/{retries}: {last}")
            time.sleep(4)
        raise SystemExit(f"{method} {path} 重试耗尽：{last}")


def git(repo: str, *args: str) -> str:
    out = subprocess.run(["git", *args], cwd=repo, capture_output=True, check=True)
    return out.stdout.decode("utf-8")


def to_lf(content: bytes) -> bytes:
    """文本文件统一成 LF 再上传。

    本地工作区是 CRLF（Git for Windows 默认），而远端历史上是 LF。
    不做这一步的话，一次推送会把远端每个文件都改成 CRLF —— 40 多个文件
    凭空出现全文件 diff，以后 review 都看不清。二进制（含 NUL）和
    非 UTF-8 文件原样上传。
    """
    if b"\x00" in content:
        return content
    try:
        content.decode("utf-8")
    except UnicodeDecodeError:
        return content
    return content.replace(b"\r\n", b"\n")


def list_head(repo: str) -> dict[str, tuple[str, str]]:
    """返回 {path: (mode, blob_sha)}，来自本地 HEAD 的完整树。"""
    raw = subprocess.run(["git", "ls-tree", "-r", "-z", "HEAD"], cwd=repo,
                         capture_output=True, check=True).stdout.decode("utf-8")
    files = {}
    for rec in raw.split("\0"):
        if not rec:
            continue
        meta, path = rec.split("\t", 1)
        mode, _typ, sha = meta.split()
        files[path] = (mode, sha)
    return files


def remote_tree(api: Api, owner: str, name: str, sha: str) -> tuple[dict[str, str], dict[str, str]]:
    """返回 ({path: blob_sha}, {dir_path: tree_sha})，来自远端提交的递归树。"""
    data = api.request("GET", f"/repos/{owner}/{name}/git/trees/{sha}?recursive=1")
    blobs, trees = {}, {}
    for item in data.get("tree", []):
        if item["type"] == "blob":
            blobs[item["path"]] = item["sha"]
        elif item["type"] == "tree":
            trees[item["path"]] = item["sha"]
    return blobs, trees


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="本地仓库路径")
    ap.add_argument("--owner", default="jiang114514s")
    ap.add_argument("--repo-name", default="OmniEdge")
    ap.add_argument("--parent", required=True, help="远端当前 main 的 sha（只允许 fast-forward）")
    ap.add_argument("--message-file", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--tag-message", default="")
    ap.add_argument("--release-title", default="")
    ap.add_argument("--release-body-file", default="")
    ap.add_argument("--asset", action="append", default=[], help="要附加到 release 的文件")
    ap.add_argument("--prerelease", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    token = os.environ.get("GH_TOKEN", "")
    if not token:
        print("缺少 GH_TOKEN", file=sys.stderr)
        return 2
    api = Api(token)

    # ---- 1. 远端当前状态（顺带确认可以 fast-forward）----
    head = api.request("GET", f"/repos/{args.owner}/{args.repo_name}/git/ref/heads/main")
    current = head["object"]["sha"]
    print(f"remote main = {current}")
    if current != args.parent:
        print(f"拒绝：远端 main 已不是 --parent（{args.parent}）。不做 force。", file=sys.stderr)
        return 3

    parent_commit = api.request("GET", f"/repos/{args.owner}/{args.repo_name}/git/commits/{current}")
    remote_blobs, remote_trees = remote_tree(api, args.owner, args.repo_name, parent_commit["tree"]["sha"])
    print(f"remote tree: {len(remote_blobs)} blobs / {len(remote_trees)} trees")

    local = list_head(args.repo)
    print(f"local  HEAD: {len(local)} files")

    changed = {p: v for p, v in local.items() if remote_blobs.get(p) != v[1]}
    deleted = [p for p in remote_blobs if p not in local]
    print(f"需要上传 {len(changed)} 个 blob，删除 {len(deleted)} 个")

    if args.dry_run:
        for p in sorted(changed):
            print(f"  ~ {p}")
        for p in sorted(deleted):
            print(f"  - {p}")
        return 0

    # ---- 2. 上传 blob ----
    new_blob_sha: dict[str, str] = {}
    for i, (path, (mode, sha)) in enumerate(sorted(changed.items()), 1):
        content = to_lf(subprocess.run(["git", "cat-file", "blob", sha], cwd=args.repo,
                                       capture_output=True, check=True).stdout)
        res = api.request("POST", f"/repos/{args.owner}/{args.repo_name}/git/blobs",
                          {"content": base64.b64encode(content).decode(), "encoding": "base64"})
        new_blob_sha[path] = res["sha"]
        print(f"  [{i}/{len(changed)}] {path}  {len(content)} B")

    # ---- 3. 逐层重建目录树 ----
    # 需要重建的目录 = 有新增/修改文件的目录，以及它们的所有祖先
    dirty_dirs: set[str] = set()
    for path in changed:
        parent = str(PurePosixPath(path).parent)
        while parent not in ("", "."):
            dirty_dirs.add(parent)
            parent = str(PurePosixPath(parent).parent)
    for path in deleted:
        parent = str(PurePosixPath(path).parent)
        while parent not in ("", "."):
            dirty_dirs.add(parent)
            parent = str(PurePosixPath(parent).parent)

    ordered = sorted(dirty_dirs, key=lambda d: d.count("/"), reverse=True)
    new_tree_sha: dict[str, str] = {}

    def parent_of(path: str) -> str:
        """"android_app/app" -> "android_app"；"android_app" -> ""（根）。

        PurePosixPath 对没有斜杠的路径返回 "."，不能直接和根目录的 "" 比，
        漏掉这一步会让根树里没有任何子目录条目。
        """
        q = str(PurePosixPath(path).parent)
        return "" if q in (".", "") else q

    def entries_for(directory: str):
        out = []
        prefix = directory + "/" if directory else ""
        for path, (mode, sha) in local.items():
            if not path.startswith(prefix):
                continue
            rest = path[len(prefix):]
            if "/" in rest:
                continue
            real = new_blob_sha.get(path, sha)
            out.append({"path": rest, "mode": "100644" if mode == "100644" else mode,
                        "type": "blob", "sha": real})
        # 子目录（底向上，new_tree_sha 里已就绪）
        for sub, sub_sha in new_tree_sha.items():
            if parent_of(sub) == directory:
                out.append({"path": PurePosixPath(sub).name, "mode": "040000",
                            "type": "tree", "sha": sub_sha})
        return out

    for directory in ordered:
        base = remote_trees.get(directory)
        payload = {"tree": entries_for(directory)}
        if base:
            payload["base_tree"] = base
        res = api.request("POST", f"/repos/{args.owner}/{args.repo_name}/git/trees", payload)
        new_tree_sha[directory] = res["sha"]
        print(f"  tree {directory} -> {res['sha'][:12]}")

    root_entries = [e for e in entries_for("")]
    root_payload = {"tree": root_entries, "base_tree": parent_commit["tree"]["sha"]}
    root = api.request("POST", f"/repos/{args.owner}/{args.repo_name}/git/trees", root_payload)
    print(f"root tree -> {root['sha']}")

    # ---- 4. 建 commit ----
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    message = open(args.message_file, encoding="utf-8").read()
    commit = api.request("POST", f"/repos/{args.owner}/{args.repo_name}/git/commits", {
        "message": message,
        "tree": root["sha"],
        "parents": [current],
        "author": {"name": "jiang114514s", "email": "jiang114514s@users.noreply.github.com", "date": now},
        "committer": {"name": "jiang114514s", "email": "jiang114514s@users.noreply.github.com", "date": now},
    })
    print(f"commit -> {commit['sha']}")

    # ---- 5. fast-forward ref ----
    upd = api.request("PATCH", f"/repos/{args.owner}/{args.repo_name}/git/refs/heads/main",
                      {"sha": commit["sha"], "force": False})
    print(f"main -> {upd['object']['sha']}")

    # ---- 6. tag ----
    if args.tag:
        tag_obj = api.request("POST", f"/repos/{args.owner}/{args.repo_name}/git/tags", {
            "tag": args.tag,
            "message": args.tag_message or args.tag,
            "object": commit["sha"],
            "type": "commit",
            "tagger": {"name": "jiang114514s",
                       "email": "jiang114514s@users.noreply.github.com", "date": now},
        })
        api.request("POST", f"/repos/{args.owner}/{args.repo_name}/git/refs",
                    {"ref": f"refs/tags/{args.tag}", "sha": tag_obj["sha"]})
        print(f"tag {args.tag} -> {tag_obj['sha']}")

    # ---- 7. release + 附件 ----
    if args.release_title:
        body = ""
        if args.release_body_file:
            body = open(args.release_body_file, encoding="utf-8").read()
        rel = api.request("POST", f"/repos/{args.owner}/{args.repo_name}/releases", {
            "tag_name": args.tag,
            "target_commitish": commit["sha"],
            "name": args.release_title,
            "body": body,
            "prerelease": args.prerelease,
        })
        print(f"release -> {rel['html_url']}")
        for path in args.asset:
            name = os.path.basename(path)
            data = open(path, "rb").read()
            up = api.request("POST",
                             f"https://uploads.github.com/repos/{args.owner}/{args.repo_name}"
                             f"/releases/{rel['id']}/assets?name={name}",
                             raw=data, content_type="application/octet-stream")
            print(f"  asset {name} -> {up.get('size')} bytes  {up.get('browser_download_url')}")

    print(f"完成，共 {api.calls} 次 API 调用")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
