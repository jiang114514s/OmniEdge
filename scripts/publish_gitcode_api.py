"""把本仓库内容推到 GitCode（走 REST API，因为 git 传输在这台机器上不通）。

现场情况（都是实测，不是猜测）：
  * `git push` / `git ls-remote` 对 github.com 与 gitcode.com 都会卡住或
    "Recv failure: Connection was reset" —— git 的 smart-HTTP 走不通。
  * dulwich 能连通（fetch 成功），但 push 报
    "object header exceeds maximum size"；`git fsck` 干净，所以是 dulwich
    自身的 pack 限制，不是仓库损坏。
  * `https://api.gitcode.com/api/v5` 与 `https://api.github.com` 都秒回。

所以：GitHub 用 Git Data API 一次性建树+建提交（已发布），
GitCode 只有 Gitee 风格的内容 API（一个文件一次提交），用它逐文件同步。

用法：
  python publish_gitcode_api.py --owner jiang114 --repo-name OmniEdge \
      --baseline-tree-sha <GitHub 那个 commit 的 tree>  # 只同步与之一致的差异集
  python publish_gitcode_api.py --all     # 全量 177 个文件都推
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
import urllib.parse
import urllib.request

API = "https://api.gitcode.com/api/v5"
REPO = "D:\\" + chr(0x5168) + chr(0x65B0) + chr(0x67B6) + chr(0x6784) + "\\OmniEdge"


class Api:
    """带节流的 GitCode 客户端。

    GitCode 的 REST 限流是 **50 次/分钟/用户**（实测触发过：
    `429 ... Threshold: 50 times per user per Minute`）。逐文件同步时
    一文件两次调用，很容易撞上限。所以这里自己排队：任意 60 秒窗口内
    最多发 42 次，留出余量。
    """

    LIMIT = 42
    WINDOW = 60.0

    def __init__(self, token: str):
        self.token = token
        self.calls = 0
        self.stamps: list[float] = []

    def _wait_slot(self) -> None:
        now = time.monotonic()
        self.stamps = [t for t in self.stamps if now - t < self.WINDOW]
        if len(self.stamps) >= self.LIMIT:
            sleep = self.WINDOW - (now - self.stamps[0]) + 0.5
            if sleep > 0:
                print(f"    [throttle] 限流窗口已满，等待 {sleep:.1f}s")
                time.sleep(sleep)

    def request(self, method: str, path: str, payload=None, *, retries: int = 5, allow=(404,)):
        body = json.dumps(payload).encode() if payload is not None else None
        headers = {
            "Authorization": f"Bearer {self.token}",
            "User-Agent": "omni-publish",
            "Accept": "application/json",
        }
        if body is not None:
            headers["Content-Type"] = "application/json"
        last = None
        for attempt in range(1, retries + 1):
            self._wait_slot()
            try:
                req = urllib.request.Request(API + path, data=body, headers=headers, method=method)
                self.stamps.append(time.monotonic())
                with urllib.request.urlopen(req, timeout=45) as resp:
                    self.calls += 1
                    raw = resp.read()
                    return json.loads(raw) if raw else {}
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:300]
                if exc.code in allow:
                    return {"__status": exc.code}
                if exc.code == 429:
                    # 撞限流就等，不算失败
                    last = "HTTP 429 限流"
                    print(f"    [429] 等待 15s 后重试（{path}）")
                    time.sleep(15)
                    continue
                if exc.code < 500:
                    return {"__error": f"HTTP {exc.code}: {detail}"}
                last = f"HTTP {exc.code}: {detail}"
            except Exception as exc:
                last = f"{type(exc).__name__}: {exc}"
            time.sleep(3)
        return {"__error": f"重试耗尽：{last}"}


def git(*args: str) -> bytes:
    res = subprocess.run(["git", *args], cwd=REPO, capture_output=True)
    if res.returncode != 0:
        raise SystemExit(res.stderr.decode("utf-8", "replace")[:400])
    return res.stdout


def head_files() -> dict[str, tuple[str, str]]:
    raw = git("ls-tree", "-r", "-z", "HEAD").decode()
    out = {}
    for rec in raw.split("\0"):
        if not rec:
            continue
        meta, path = rec.split("\t", 1)
        mode, _t, sha = meta.split()
        out[path] = (mode, sha)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default="jiang114")
    ap.add_argument("--repo-name", default="OmniEdge")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--paths-file", default="", help="只推这些路径（每行一个）")
    ap.add_argument("--message", default="sync: v0.11.0-dev.48 content")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--release-title", default="")
    ap.add_argument("--release-body-file", default="")
    ap.add_argument("--prerelease", action="store_true")
    args = ap.parse_args(argv)

    token = os.environ.get("GC_TOKEN", "")
    if not token:
        print("缺少 GC_TOKEN", file=sys.stderr)
        return 2
    api = Api(token)

    files = head_files()
    wanted = list(files)
    if args.paths_file:
        # utf-8-sig：Windows PowerShell 的 Set-Content -Encoding utf8 会写 BOM，
        # 不剥掉的话第一个路径会变成 "\ufeffVERSION"。
        wanted = [l.strip() for l in open(args.paths_file, encoding="utf-8-sig") if l.strip()]
    print(f"待同步 {len(wanted)} 个文件（本地共 {len(files)}）")

    ok = fail = skip = 0
    for i, path in enumerate(wanted, 1):
        mode, sha = files[path]
        content = git("cat-file", "blob", sha)
        quoted = urllib.parse.quote(path)
        cur = api.request("GET", f"/repos/{args.owner}/{args.repo_name}/contents/{quoted}?ref={args.branch}")
        if "__error" in cur:
            print(f"  [{i}] {path}  GET 失败: {cur['__error']}")
            fail += 1
            continue
        exists = "__status" not in cur
        if exists and cur.get("sha") == sha:
            skip += 1
            continue
        payload = {
            "message": f"{args.message}: {path}",
            "content": base64.b64encode(content).decode(),
            "branch": args.branch,
        }
        if exists:
            payload["sha"] = cur["sha"]
        if args.dry_run:
            print(f"  [dry] {'update' if exists else 'create'} {path}")
            ok += 1
            continue
        method = "PUT" if exists else "POST"
        res = api.request(method, f"/repos/{args.owner}/{args.repo_name}/contents/{quoted}", payload)
        if "__error" in res:
            # Gitee 风格：新文件也接受 POST，更新必须 PUT；反过来试一次
            alt = "POST" if method == "PUT" else "PUT"
            res = api.request(alt, f"/repos/{args.owner}/{args.repo_name}/contents/{quoted}", payload)
        if "__error" in res:
            print(f"  [{i}] {path}  写入失败: {res['__error']}")
            fail += 1
        else:
            print(f"  [{i}] {path}  {content.__len__()} B  ok")
            ok += 1

    print(f"完成：写入 {ok}，跳过（内容相同）{skip}，失败 {fail}，API 调用 {api.calls}")

    if args.tag and not args.dry_run:
        body = ""
        if args.release_body_file:
            body = open(args.release_body_file, encoding="utf-8").read()
        rel = api.request("POST", f"/repos/{args.owner}/{args.repo_name}/releases", {
            "tag_name": args.tag,
            "name": args.release_title or args.tag,
            "body": body,
            "target_commitish": args.branch,
            "prerelease": args.prerelease,
        })
        if "__error" in rel:
            print(f"release 创建失败: {rel['__error']}")
        else:
            print(f"release -> {rel.get('html_url') or rel}")

    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
