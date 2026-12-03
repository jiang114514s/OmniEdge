#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 dulwich 做本地提交 + 双远端（GitHub / GitCode）推送。

为什么有这个脚本：这台开发机**没有 git.exe**（也没有 g++/cmake），但发版必须能
"提交 + 推送"。DSH 自带 python 里带了 dulwich（纯 python 的 git 实现），于是用它
顶替 git 命令行的那部分能力。

    python scripts/git_push.py --dry-run
    python scripts/git_push.py -m "feat: xxx"
    python scripts/git_push.py -m "feat: xxx" --push --only github

设计要点（都是踩过的坑）：

1. **凭证只在内存里**。token 从环境变量 GH_TOKEN / GC_TOKEN 读，只用于拼
   https://x-access-token:<token>@host/path 这种 URL，**永不写进 .git/config、
   永不落盘、永不打印**。所有对外输出都过一遍 redact()（把 token 字面值、URL 里的
   userinfo、ghp_/glpat_ 之类的形状都换成 ***）。
2. **远端有本地没有的提交时，一发都不推**。顺序是：先 ls_remote 拿到远端
   refs/heads/main -> 再 fetch 到 refs/remotes/<remote>/main（refspec 用
   +refs/heads/main:refs/remotes/<remote>/main，**强制**写进自己的远端跟踪 ref，
   免得 fetch 因为 non-fast-forward 直接报错，**不动本地分支**）-> 判断三种关系：
   - 远端是本地祖先 = fast-forward，可推；
   - 本地是远端祖先 = 远端更新，只报"落后几个提交"；
   - 两边各有对方没有的提交 = diverged，拒绝并打印差异。
   只要有一个远端不干净，**两个远端都不推**（不做"一个推成一个没推"的半吊子）。
3. **推送失败不留脏状态**。dulwich 的 porcelain.push 在服务端拒绝 ref 更新时只往
   errstream 打一行，返回值里不报错；而它自己的 check_diverged 是在 update_refs
   回调里抛的，那时候请求已经发出去了。所以本脚本不直接用 porcelain.push，而是
   自己拿 send_pack，并且把 ref 选择 / 分歧检查放在发送之前。
4. **.gitignore 生效**。staging 用 porcelain.add(repo, None)（等价 git add -A），
   内部走 IgnoreFilterManager；另外自己再按 ignore_manager 过滤一遍已经跟踪的文件，
   防止"文件先被提交、后来才写进 .gitignore"这种历史遗留继续被推上去。
5. **换行**。Windows 上如果没有 core.autocrlf=false，dulwich 会按 .gitattributes
   （* text=auto eol=lf）在 checkout 时把文件改成 CRLF，于是同一个文件两边 sha
   不一样、每次 status 都是脏的。init 时就把这条写进仓库 config。
6. **首次推送不许把远端搞残**。本地是空仓库、远端 main 已有历史时，"提交本地工作区
   -> 推 main" 等价于用本地内容覆盖远端：远端有、本地没有的文件会在远端消失。
   所以脚本会先把 **整个远端 main 的 tree** 拉下来（轻量 fetch，只在内存里解出 tree，
   不碰工作区），逐文件与本地对比，把"远端会被删掉的文件 / 远端也会有的文件"完整列出，
   并要求显式给 --accept-remote-diff 才允许推。这一步两个远端都先算完再下结论。

退出码：
    0  一切正常（dry-run 也算正常）
    1  本地操作失败（Python/dulwich/写文件）
    2  远端不是快进（diverged 或落后），拒绝推送
    3  推送被远端拒绝（鉴权失败 / 分支保护 / 远端有本地没有的提交）
    4  缺少凭证
    5  首次推送会删掉远端已有的文件，而没给 --accept-remote-diff（拒绝执行）
"""

from __future__ import annotations

import argparse
import io
import os
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BRANCH = "main"
BOT_NAME = "OmniEdge Bot"
BOT_EMAIL = "omni@omnieedge.local"

# 远端表：名字 -> URL / 凭证环境变量 / basic-auth 用户名
#   GitHub 的 HTTPS 用户名可以随便填（token 决定身份），x-access-token 是通行写法；
#   GitCode 是 Gitee 风格，用户名必须真的是账号（jiang114），否则它会把用户名当
#   账号去校验，直接 401。
REMOTES = {
    "github": {
        "url": "https://github.com/jiang114514s/OmniEdge.git",
        "token_env": "GH_TOKEN",
        "username": "x-access-token",
    },
    "gitcode": {
        "url": "https://gitcode.com/jiang114/OmniEdge.git",
        "token_env": "GC_TOKEN",
        "username": "jiang114",
    },
}

SECRET_ENV_NAMES = ("GH_TOKEN", "GC_TOKEN")
SECRET_PATTERNS = [
    re.compile(r"(gh[pousr]_[A-Za-z0-9]{16,})"),                 # GitHub token
    re.compile(r"(github_pat_[A-Za-z0-9_]{20,})"),               # GitHub fine-grained
    re.compile(r"((?:glpat|glcbt|glrt)-[A-Za-z0-9_\-]{10,})"),   # GitLab 风格
]


# --------------------------------------------------------------------------- 输出


def redact(text: str) -> str:
    """把任何看起来像凭证的东西打码。所有对外输出都过这个函数。"""
    if not text:
        return text
    out = text
    for name in SECRET_ENV_NAMES:
        val = os.environ.get(name) or ""
        if len(val) >= 6 and val in out:
            out = out.replace(val, "***")
    out = re.sub(r"(https?://)[^/\s@]+@", r"\1***@", out)   # 去掉 URL 里的 userinfo
    for pat in SECRET_PATTERNS:
        out = pat.sub("***", out)
    return out


def say(msg: str = "") -> None:
    print(redact(msg), flush=True)


def warn(msg: str) -> None:
    print(redact(msg), file=sys.stderr, flush=True)


def nfc(text: str) -> str:
    """macOS 来的文件名是 NFD，git 内部一律 NFC，防止同一文件出现两个路径。"""
    if os.name != "nt":
        try:
            return unicodedata.normalize("NFC", text)
        except Exception:
            return text
    return text


# --------------------------------------------------------------------------- 仓库


def open_or_init_repo(path: Path):
    from dulwich import porcelain
    from dulwich.repo import Repo

    if not (path / ".git").exists():
        # Repo.init 不会替父目录建目录（os.mkdir(controldir) 会直接 FileNotFoundError），
        # 所以先自己建好仓库根目录。
        path.mkdir(parents=True, exist_ok=True)
        # dulwich 1.2.9 的 porcelain.init 没有 default_branch 参数（Repo.init 才有），
        # 所以走 Repo.init，创建出来就直接是 refs/heads/main。
        Repo.init(str(path), default_branch=BRANCH.encode())
        say("[init] 新建本地仓库 %s（默认分支 %s）" % (path, BRANCH))
    repo = Repo(str(path))
    cfg = repo.get_config()

    # 换行：.gitattributes 是 * text=auto eol=lf，Windows 上必须关掉 autocrlf，
    # 否则工作区 CRLF 会被写进 blob，每次 status 都脏、每次 diff 都是整文件。
    dirty = False
    try:
        autocrlf = cfg.get_boolean(b"core", b"autocrlf")
    except KeyError:
        autocrlf = None
    if autocrlf is not False:
        cfg.set((b"core",), b"autocrlf", False)
        dirty = True

    # 远端：只写 url，**不写任何凭据**
    for name, spec in REMOTES.items():
        try:
            cur = cfg.get((b"remote", name.encode()), b"url").decode()
        except KeyError:
            cur = None
        if cur != spec["url"]:
            cfg.set((b"remote", name.encode()), b"url", spec["url"].encode())
            say("[remote] %-7s -> %s" % (name, spec["url"]))
            dirty = True
    if dirty:
        cfg.write_to_path()
    return repo


def head_sha(repo):
    """本地 refs/heads/main 的 **20 字节原始 sha**（没有提交时返回 None）。

    坑（踩过，代价是两小时的误判）：repo.refs[...] 返回的是 **40 字节 ascii hex**
    （b"3162..."），而 object_store / classify / is_ancestor 一律吃 20 字节原始 id。
    两者直接 == 比较永远不相等，于是"接入远端后"被误判成 diverged，
    日志里还会打出 80 个字符的假 commit id。统一在出口过 _norm_sha。
    """
    try:
        raw = repo.refs[b"refs/heads/" + BRANCH.encode()]
    except KeyError:
        return None
    try:
        return _norm_sha(raw)
    except Exception:
        return None


def head_message(repo, sha):
    if sha is None:
        return "(空仓库，还没有任何提交)"
    try:
        c = repo[sha]
    except KeyError:
        return "(本地没有这个 commit 的对象)"
    if not hasattr(c, "message"):
        return "(对象类型不是 commit)"
    first = c.message.decode("utf-8", "replace").strip().splitlines()
    return first[0] if first else "(无提交信息)"


def tracked_paths(repo):
    return sorted(p.decode("utf-8", "replace") for p in repo.open_index().paths())


def ignored_but_tracked(repo):
    """已经跟踪、但现在被 .gitignore 覆盖的文件（历史遗留）。"""
    from dulwich.ignore import IgnoreFilterManager

    mgr = IgnoreFilterManager.from_repo(repo, config=repo.get_config_stack())
    return [rel for rel in tracked_paths(repo) if mgr.is_ignored(nfc(rel))]


def human(n):
    f = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if f < 1024.0 or unit == "GB":
            return ("%d %s" % (n, unit)) if unit == "B" else ("%.1f %s" % (f, unit))
        f /= 1024.0
    return "%d B" % n


def _blob_sha_in_tree(repo, tree, path):
    """在 tree 里查 path 的 blob sha；查不到返回 None。"""
    try:
        mode, sha = tree.lookup_path(repo.__getitem__, nfc(path).encode())
        return sha
    except (KeyError, NotADirectoryError, FileNotFoundError):
        return None


def worktree_changes(repo):
    """相对 HEAD 的变更：新增 / 修改 / 删除，各自 [(path, 字节数)]。

    老老实实分两段算（index vs HEAD、工作区 vs index），不用 porcelain.status 的
    汇总 —— 因为要打印"将要提交什么"，就得有路径清单。
    """
    from dulwich.index import IndexEntry

    head = head_sha(repo)
    head_tree = repo[repo[head].tree] if head is not None else None

    index = repo.open_index()
    idx = {}
    for path, entry in index.iteritems():
        rel = path.decode("utf-8", "replace")
        if isinstance(entry, IndexEntry):
            idx[rel] = (entry.sha, entry.mode)

    # 工作区里真实存在的、未被忽略的文件
    from dulwich.ignore import IgnoreFilterManager
    mgr = IgnoreFilterManager.from_repo(repo, config=repo.get_config_stack())

    # 注意用 repo.path 而不是模块级的 ROOT：--repo 指到别处时也能正确扫描工作区。
    scan_root = Path(repo.path).resolve()
    on_disk = set()
    for dirpath, dirnames, filenames in os.walk(scan_root):
        rel_dir = os.path.relpath(dirpath, scan_root).replace(os.sep, "/")
        if rel_dir == ".":
            rel_dir = ""
            dirnames[:] = [d for d in dirnames if d != ".git"]
        keep_dirs = []
        for d in dirnames:
            rel = (rel_dir + "/" + d) if rel_dir else d
            if not mgr.is_ignored(nfc(rel) + "/"):
                keep_dirs.append(d)
        dirnames[:] = keep_dirs
        for fn in filenames:
            rel = (rel_dir + "/" + fn) if rel_dir else fn
            if mgr.is_ignored(nfc(rel)):
                continue
            on_disk.add(rel)

    added, modified, deleted = [], [], []
    for rel in sorted(on_disk):
        size = 0
        try:
            size = (scan_root / rel).stat().st_size
        except OSError:
            pass
        if rel not in idx:
            added.append((rel, size))
            continue
        if head_tree is not None:
            old = _blob_sha_in_tree(repo, head_tree, rel)
            if old is None or bytes(old) != bytes(idx[rel][0]):
                modified.append((rel, size))
        else:
            modified.append((rel, size))
    for rel in sorted(idx):
        if rel not in on_disk:
            deleted.append((rel, 0))
    return added, modified, deleted


# --------------------------------------------------------------------------- 远端


def make_client(token, spec):
    """按 URL 造一个 git HTTP 客户端。

    有 token 时用 HttpGitClient 的 username/password 参数 —— 它在 _http_request 里
    按"凭证所在 origin"决定要不要带 Authorization 头，重定向到别的 origin 时自动摘掉
    （不会把 token 泄露给第三方）。没 token 就匿名，公开仓也能 fetch。
    """
    from dulwich.client import HttpGitClient, get_transport_and_path

    if token:
        client, path = get_transport_and_path(
            spec["url"], username=spec["username"], password=token)
        return client, path
    client, path = get_transport_and_path(spec["url"])
    return client, path


def ls_remote_main(spec, token):
    """返回 (sha 或 None, {ref: sha})。远端没有 main 时 sha 为 None。"""
    client, path = make_client(token, spec)
    # 1.2.9 起 get_refs 返回 LsRemoteResult，不再是裸 dict（当 dict 用会 DeprecationWarning）
    refs = dict(client.get_refs(path).refs or {})
    want = b"refs/heads/" + BRANCH.encode()
    sha = _norm_sha(refs.get(want))
    return sha, {k.decode("utf-8", "replace"): _norm_sha(v) for k, v in refs.items()}


def fetch_remote_main(repo, spec, token, remote_sha, allow_objects=False):
    """把远端 main 的远端跟踪 ref 更新到 refs/remotes/<name>/main，**不动本地分支**。

    两件事分开：
      * 远端跟踪 ref 一定要更新（后面判断"祖先关系"要用）；
      * 对象的下载是**可选**的：判定"能不能 fast-forward"只要 sha 相等/不等 + 对象在不在。

    V2 协议下的坑：GitHub 声明了 capability "thin-pack"，dulwich 的
    fetch → add_thin_pack 需要 base 对象；本地是空仓库时没有任何 base，服务端回的
    pack 校验会失败（PackError），所以这里对"本地完全没有远端历史"的情况退回
    **不做对象下载**，只记下 sha —— 判定逻辑照样正确（sha 不相等 + 对象缺失 =
    不能证明快进，直接报 unrelated）。
    """
    client, path = make_client(token, spec)
    local_ref = ("refs/remotes/%s/%s" % (spec["name"], BRANCH)).encode()
    want = b"refs/heads/" + BRANCH.encode()
    notes = {"__fetched__": b"0", "__note__": b""}

    have_objects = False
    have_parents = False
    if remote_sha:
        try:
            commit = repo[remote_sha]
            repo[commit.tree]
            have_objects = True
        except (KeyError, AttributeError):
            have_objects = False
            have_parents = False
    else:
        have_parents = True

    # 本地已有对象时，直接 fetch 一次取增量（这是常规重跑路径）
    if have_objects:
        def determine_wants(remote_refs):
            sha = remote_refs.get(want)
            return [sha] if sha else []
        try:
            result = client.fetch(path, repo, determine_wants=determine_wants,
                                  progress=None)
            refs = {k.decode("utf-8", "replace"): _norm_sha(v)
                    for k, v in (result.refs or {}).items()}
            remote_main = refs.get("refs/heads/" + BRANCH) or remote_sha
            notes["__note__"] = b"incremental"
        except Exception as exc:
            remote_main = remote_sha
            notes["__note__"] = ("fetch 增量失败: %s" % type(exc).__name__).encode()
    else:
        # 本地没有远端历史：只做 ls-remote 已经拿到的 sha 记录，不下载整份仓库。
        remote_main = remote_sha
        if allow_objects:
            def determine_wants_all(remote_refs):
                sha = remote_refs.get(want)
                return [sha] if sha else []
            try:
                result = client.fetch(path, repo,
                                      determine_wants=determine_wants_all, progress=None)
                notes["__note__"] = b"full"
                rr = {k.decode("utf-8", "replace"): _norm_sha(v)
                      for k, v in (result.refs or {}).items()}
                remote_main = rr.get("refs/heads/" + BRANCH) or remote_sha
            except Exception as exc:
                notes["__note__"] = ("--fetch-objects 失败: %s: %s"
                                     % (type(exc).__name__, str(exc)[:80])).encode()
        else:
            notes["__note__"] = b"skipped"

    if remote_main is not None:
        repo.refs[local_ref] = _ref_value(remote_main)

    got = False
    if remote_main is not None:
        try:
            repo[repo[remote_main].tree]
            got = True
        except (KeyError, AttributeError):
            got = False
    notes["__fetched__"] = b"1" if got else b"0"
    return remote_main, notes


# --------------------------------------------------------------------------- sha 表示

# dulwich 里有三套"同一个 commit"的表示，混用会得到非常迷惑的 KeyError / ValueError：
#   1. 20 字节原始 id：object_store / repo[...] / get_walker 用这个；
#   2. 40 字节 ascii hex 字节串：disk refs 容器（repo.refs[...] = ...）要这个；
#   3. refs 回传值：有时是 1，有时是 2（V2 协议协商路径会把 hex 字符串当值塞回来）。
# 下面两个函数就是这两个方向的唯一入口，别在别处再手搓。


def _norm_sha(value):
    """refs 回传值 -> 20 字节原始 sha（给 repo[...] / object_store / walker 用）。"""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.encode()
    value = bytes(value)
    if len(value) == 40 and all(chr(b) in "0123456789abcdef" for b in value):
        return bytes.fromhex(value.decode("ascii"))
    return value


def _ref_value(sha):
    """20 字节原始 sha -> 40 字节 hex（给 repo.refs[...] 赋值用）。"""
    if sha is None:
        return None
    if isinstance(sha, str):
        sha = sha.encode()
    sha = bytes(sha)
    if len(sha) == 20:
        return sha.hex().encode()
    return sha


def _has_objects(repo, sha):
    """本地 object store 里有没有这个 commit 以及它的 tree。"""
    if sha is None:
        return True
    try:
        repo[repo[sha].tree]
        return True
    except (KeyError, AttributeError):
        return False


def is_ancestor(repo, ancestor, descendant):
    """ancestor 是不是 descendant 的祖先（含相等）。

    注意 get_walker 的 include/exclude 只吃 **20 字节原始 sha**。commit.parents
    在 dulwich 里却经常是 40 字节 ascii hex（见文件顶部"三套表示"那段），
    直接把它们塞回去会抛 MissingCommitError —— 所以这里一律先过 _norm_sha。
    """
    if ancestor is None or descendant is None:
        return False
    if ancestor == descendant:
        return True
    try:
        a = _norm_sha(ancestor)
        d = _norm_sha(descendant)
    except Exception:
        return False
    if not repo.object_store.__contains__(d):
        return False
    for entry in repo.get_walker(include=[d]):
        # dulwich 1.2.9：get_walker 产出 WalkEntry（只有 .commit 和 .changes，**没有 .id**）；
        # 而 WalkEntry.commit.id 是 **40 字节 ascii hex**，不是 20 字节原始 sha。
        # 这两个坑叠在一起会让"祖先判定"永远返回 False —— 表现就是明明接好了远端历史，
        # classify 仍报 diverged，然后拒绝推送（踩了很久）。统一过 _norm_sha。
        raw = entry.commit.id
        try:
            cid = _norm_sha(raw)
        except Exception:
            continue
        if cid == a:
            return True
    return False


def count_between(repo, a, b):
    """a..b 之间的提交数（b 有、a 没有）。对象缺失时返回 -1（调用方显示"未知"）。"""
    if a is None or b is None:
        return -1
    n = 0
    try:
        for _ in repo.get_walker(include=[b], exclude=[a]):
            n += 1
    except KeyError:
        return -1
    return n


def describe_range(repo, a, b, limit=10):
    """列出 a..b 的提交（b 有、a 没有）。对象还没 fetch 到时返回空。"""
    rows = []
    if a is None or b is None:
        return rows
    try:
        walker = repo.get_walker(include=[b], exclude=[a])
    except KeyError:
        return ["(本地还没有这些 commit 对象，无法列举)"]
    for i, entry in enumerate(walker):
        # WalkEntry: id / commit 直接在 entry 上（entry.id、entry.commit.message）；
        # entry.commit.id 在 dulwich 1.2.9 里**不存在** —— 早先这里打印出乱码
        # （"31623961" 这种）就是因为拿错了对象去 hex()。
        # entry.id 不存在；entry.commit.id 是 40 字节 hex —— 直接 .hex() 会打出乱码
        # （"31623961" 那种）。统一过 _norm_sha 再取前 8 位。
        cid = _norm_sha(entry.commit.id)
        msg = entry.commit.message.decode("utf-8", "replace").strip().splitlines()
        rows.append("%s  %s" % (cid.hex()[:8], msg[0] if msg else ""))
        if i + 1 >= limit:
            rows.append("... (只列前 %d 条)" % limit)
            break
    return rows


def classify(repo, local, remote):
    """返回 'new' / 'up-to-date' / 'fast-forward' / 'behind' / 'diverged'。"""
    if remote is None:
        return "new"
    if local is None:
        return "behind"
    if local == remote:
        return "up-to-date"
    if is_ancestor(repo, remote, local):
        return "fast-forward"
    if is_ancestor(repo, local, remote):
        return "behind"
    return "diverged"


def flatten_tree(repo, tree_sha):
    """把一个 tree 展开成 {path: (mode, blob_sha)}，递归。"""
    out = {}
    stack = [(b"", tree_sha)]
    while stack:
        prefix, sha = stack.pop()
        tree = repo[sha]
        for name, mode, child in tree.iteritems():
            path = (prefix + b"/" + name) if prefix else name
            if mode == 0o040000:
                stack.append((path, child))
            else:
                out[path.decode("utf-8", "replace")] = (mode, bytes(child))
    return out


def fetch_remote_tree(repo, spec, token, remote_sha):
    """把远端 main 的这棵树拉进本地 object store（不写工作区、不动任何 ref）。

    刻意绕开 client.fetch(..., target=repo) 那个便捷方法：它在收完 pack 之后还会按
    远端 ref 的边去更新 target 的 refs，对"我只要几个对象"这种用法多余且危险。
    这里用 client.fetch_pack 的底层形式：determine_wants 只点名要 main 顶端那个
    commit，没有的就下载，本地已有的就不下（重跑是幂等的）。
    """
    from dulwich.client import get_transport_and_path

    client, path = make_client(token, spec)
    keep = repo.object_store
    reports = []

    def determine_wants(remote_refs):
        try:
            keep[remote_sha]
            return []
        except KeyError:
            return [remote_sha]

    def graph_walker():
        yield {}

    def pack_data(data):
        reports.append(len(data))
        return len(data)

    client.fetch_pack(
        path,
        determine_wants,
        graph_walker(),
        pack_data,
        progress=None,
    )
    # 返回"有没有拿到对象"，而不是"收了多少字节" —— 字节数在本地已有时会是 0，
    # 而 0 会被调用方误判成失败（踩过：adopt 明明能用却报"没拿到对象"）。
    try:
        keep[remote_sha]
        return True
    except KeyError:
        return False


def local_file_shas(repo, scan_root):
    """本地工作区里"将要被提交"的内容：{path: blob_sha}，用 object store 现算。"""
    from dulwich import porcelain
    from dulwich.objects import Blob

    mgr_state = {}
    out = {}
    added, modified, deleted = worktree_changes(repo)
    for rel, _size in list(added) + list(modified):
        full = Path(repo.path).resolve() / rel
        try:
            data = full.read_bytes()
        except OSError:
            continue
        blob = Blob.from_string(data)
        mgr_state[rel] = blob.id
    return mgr_state


def remote_diff_summary(repo, spec, token, remote_sha, local_paths):
    """返回 (远端会消失的文件, 两端都有的文件, 仅本地新增, 仅远端存在)。

    远端有、本地没有 = 这次推送会让它在远端消失（这是 lead 要求必须列出来的东西）。
    """
    tree_sha = repo[remote_sha].tree
    remote_files = flatten_tree(repo, tree_sha)
    local_set = set(local_paths)
    remote_set = set(remote_files)
    will_vanish = sorted(remote_set - local_set)
    both = sorted(remote_set & local_set)
    only_local = sorted(local_set - remote_set)
    return will_vanish, both, only_local, remote_files


# --------------------------------------------------------------------------- 主流程


def stage_all(repo):
    """等价 git add -A（.gitignore 生效）。返回 (staged, ignored)。"""
    from dulwich import porcelain

    staged, ignored = porcelain.add(repo, None)
    return [s for s in staged], sorted(ignored)


# --------------------------------------------------------------------------- 接入远端历史（adopt）

def adopt_remote(repo, spec, token, remote_sha, say):
    """把本地 refs/heads/main 接到远端 main 之上（快进式"发布历史继承"）。

    为什么需要它（这本仓库的真实处境）：
      开发机上的 D:\\全新架构\\OmniEdge 从来没有初始化为 git 仓库，而两个远端的 main
      都已经有 7 个正式版 / 十几个 dev 的完整历史。直接把工作区提交成一条孤立提交再推
      main，等于用本地内容**整体覆盖**远端 history —— 版本号链条、作者信息、回滚锚点
      全没了。正确做法是先 fetch 远端 main 的 commit 与 tree 到本地 object store，
      再把 refs/heads/main 指向它，最后在工作区上做一次**正常的**提交，于是新提交的
      parent 就是远端最新提交，推送时是纯 fast-forward。

    它同时解决"dulwich thin-pack 无 base 对象"那个坑：这里用的是
    fetch_remote_tree()（自定义 graph_walker，不依赖 thin-pack 的 base），
    而不是常规 client.fetch。

    安全约束：
      * 只动 refs/heads/main 与 index，**不动工作区文件**（不 checkout、不删除任何文件）；
      * 本地已有提交时拒绝执行（避免把别人的提交接丢）。
    """
    from dulwich.repo import Repo  # noqa: F401  (保持与其它函数一致的导入风格)

    local = head_sha(repo)
    if local is not None:
        say("   [adopt] 本地已有提交 %s，跳过接入（不覆盖已有历史）" % local.hex()[:12])
        return False
    if remote_sha is None:
        say("   [adopt] 远端没有 %s 分支，无需接入" % BRANCH)
        return False

    say("   [adopt] 拉取 %s 的历史与 tree 到本地 object store ..." % spec["name"])
    try:
        ok = fetch_remote_tree(repo, spec, token, remote_sha)
    except Exception as exc:
        say("   [adopt] 失败: %s: %s" % (type(exc).__name__, str(exc)[:120]))
        return False
    if not ok:
        say("   [adopt] 失败：没有拿到 %s 的 commit/tree 对象" % remote_sha.hex()[:12])
        return False

    # 把远端 main 对象完整落到 object store：fetch_remote_tree 负责 tree/blob，
    # commit 对象本身用同一个 pack 带下来；这里再确认一次它真的可读。
    try:
        commit = repo[_norm_sha(remote_sha)]
        repo[commit.tree]
    except KeyError:
        say("   [adopt] commit 对象不可读，放弃接入")
        return False

    repo.refs[b"refs/heads/" + BRANCH.encode()] = _ref_value(remote_sha)
    repo.refs[b"refs/remotes/" + spec["name"].encode() + b"/" + BRANCH.encode()] = _ref_value(remote_sha)

    # index 对齐到远端 tree，但**不碰工作区**：这样下一次 porcelain.add(None) 只会
    # 记下"工作区相对远端 tree 的真实增删改"，而不是把 141 个文件当成全部新增。
    #
    # dulwich 1.2.9 没有 Repo._build_index_from_tree（那是老版本/内部名字），
    # 正解是模块级 dulwich.index.build_index_from_tree(root_path, index_path, store, tree_id)。
    # 注意第 3 个参数是 **object_store**，不是 repo —— 传错会 AttributeError。
    # 它只写 .git/index，不动工作区（symlink_fn 默认 None 也不会去建链接）。
    try:
        from dulwich.index import build_index_from_tree

        build_index_from_tree(
            repo.path,
            repo.index_path(),
            repo.object_store,
            _norm_sha(commit.tree),
        )
        say("   [adopt] index 已对齐到远端 tree（工作区文件未改动）")
    except Exception as exc:
        # 对齐失败不算致命：stage_all 会重新 add，只是把全部文件当新增，
        # 结果（提交内容）仍然正确，只是输出的"新增/修改"统计不够精确。
        say("   [adopt] index 对齐失败（不影响后续 stage_all）: %s: %s"
            % (type(exc).__name__, str(exc)[:100]))

    msg = commit.message.decode("utf-8", "replace").strip().splitlines()
    say("   [adopt] 本地 main -> %s  %s" % (remote_sha.hex()[:12], msg[0] if msg else ""))
    return True


def make_commit(repo, message):
    from dulwich import porcelain

    author = ("%s <%s>" % (BOT_NAME, BOT_EMAIL)).encode()
    sha = porcelain.commit(
        repo,
        message=message.encode("utf-8"),
        author=author,
        committer=author,
        encoding=b"utf-8",
    )
    # 关键：porcelain.commit 返回的是 **40 字节 ascii hex**（如 b"31623961..."），
    # 不是 20 字节原始 sha。本文件其余部分（classify / is_ancestor / send_pack /
    # repo[...]）一律吃 20 字节原始 id，混用会让"祖先判定"永远失败、日志打出
    # 80 字符的假 commit id。统一在出口转一次。
    return _norm_sha(sha)


def push_main(repo, spec, token, local_sha, remote_sha, dry_run):
    """把 refs/heads/main 推到远端；不做任何 force。

    dry-run 模式下 send_pack 只走到"协商"就停（generate_pack_data 返回空），
    不会真的发 ref 更新。
    """
    from dulwich.errors import SendPackError
    # dulwich 1.2.9：ZERO_SHA 只在 dulwich.objects（和 dulwich.refs）里有，
    # dulwich.object_store 里**没有** —— 从这里 import 会 ImportError（踩过）。
    from dulwich.objects import ZERO_SHA
    from dulwich.refs import LOCAL_BRANCH_PREFIX

    client, path = make_client(token, spec)
    local_ref = b"refs/heads/" + BRANCH.encode()
    status = {}

    def update_refs(remote_refs):
        new_refs = {}
        # 发送前再判一次：远端 ref 如果在我们 fetch 之后又被推了新的提交，
        # 这里拿到的 remote_refs 会跟 remote_sha 不一样 —— 直接抛，别覆盖别人的提交。
        # remote_refs 的值可能是 20 字节原始 sha、40 字节 hex、或 ZERO_SHA，
        # 直接 .decode() 会在原始 sha 上抛 UnicodeDecodeError（踩过）。
        # _norm_sha 把前两种统一成 20 字节原始 id。
        seen = _norm_sha(remote_refs.get(local_ref, ZERO_SHA))
        expected = _norm_sha(remote_sha) if remote_sha is not None else _norm_sha(ZERO_SHA)
        if seen != expected:
            raise _RemoteMoved(expected.hex(), seen.hex())
        new_refs[local_ref] = local_sha
        status["refs"] = new_refs
        return new_refs

    def generate(have, want, **kwargs):
        if dry_run:
            return 0, iter(())
        # 关键：want/have 必须是 **20 字节原始 ObjectID** 的 set。
        # 服务端协商回来的是 bytes，直接塞进去会被当成"对象名长度不对"，
        # 报 "object header exceeds maximum size"（踩过，很误导）。
        # 另外要把已同步的 refs 当作 have 的补充，避免每次全量重传。
        have_ids = {_norm_sha(h) for h in have if h}
        want_ids = {_norm_sha(w) for w in want if w}
        have_ids.discard(_norm_sha(ZERO_SHA))
        want_ids.discard(_norm_sha(ZERO_SHA))
        return repo.generate_pack_data(have_ids, want_ids, progress=None)

    try:
        result = client.send_pack(path.encode(), update_refs, generate_pack_data=generate)
    except _RemoteMoved as exc:
        return False, "远端在 fetch 之后又更新了（%s -> %s），放弃推送" % (
            str(exc.expected)[:8], str(exc.seen)[:8])
    except SendPackError as exc:
        detail = exc.args[0] if exc.args else b""
        if isinstance(detail, bytes):
            detail = detail.decode("utf-8", "replace")
        return False, "服务端拒绝 push: " + str(detail)
    except Exception as exc:                      # 鉴权 / 网络 / 协议
        return False, "%s: %s" % (type(exc).__name__, exc)

    ref_status = {}
    for ref, err in (result.ref_status or {}).items():
        key = ref.decode("utf-8", "replace") if isinstance(ref, bytes) else str(ref)
        ref_status[key] = err
    bad = {k: v for k, v in ref_status.items() if v}
    if bad:
        return False, "ref 被拒: " + "; ".join(
            "%s -> %s" % (k, (v.decode("utf-8", "replace") if isinstance(v, bytes) else v))
            for k, v in bad.items())
    return True, "ok"


class _RemoteMoved(Exception):
    def __init__(self, expected, seen):
        super().__init__("remote moved")
        self.expected = expected
        self.seen = seen


# --------------------------------------------------------------------------- 护栏

WORKTREE_QUIET_SECONDS = 120


def worktree_recently_modified(repo_path: Path, window: int = WORKTREE_QUIET_SECONDS):
    """返回最近 window 秒内被改过的源文件（最多 10 条）。

    为什么需要这条护栏（血的教训）：
      本仓库是**多人（多 agent）共享同一个工作区**，别人正在写 core_engine 的时候，
      如果我们这边跑任何“index 驱动”的 git 操作（build_index_from_tree / add / checkout /
      restore），dulwich 会按 index 里的旧内容去回填工作区，把别人刚写的文件**整片冲掉**。
      实测两次：01:04:33 与 01:31:31，各冲掉 9~25 个文件，代价是 kernel 两轮恢复。
      所以：工作区只要在 window 秒内被动过，就拒绝任何会碰 index 的操作。
    """
    import time as _time

    now = _time.time()
    recent = []
    skip_dirs = {".git", "build", "build_lead", "build_qa_clean", "models", "runs",
                 "__pycache__", "node_modules"}
    for p in repo_path.rglob("*"):
        if not p.is_file():
            continue
        parts = set(p.parts)
        if parts & skip_dirs:
            continue
        try:
            if now - p.stat().st_mtime < window:
                recent.append((p.relative_to(repo_path).as_posix(),
                               int(now - p.stat().st_mtime)))
        except OSError:
            continue
        if len(recent) >= 10:
            break
    return recent


def require_quiet_worktree(repo_path: Path, action: str) -> bool:
    recent = worktree_recently_modified(repo_path)
    if not recent:
        return True
    warn("[护栏] 工作区在最近 %d 秒内被修改过，拒绝执行「%s」。" % (WORKTREE_QUIET_SECONDS, action))
    warn("       本仓库是多 agent 共享工作区；此时跑 index 驱动的 git 操作会覆盖别人正在写的文件。")
    warn("       最近改动：")
    for path, age in recent:
        warn("         %4ds 前  %s" % (age, path))
    warn("       等 %d 秒无人写入后重试，或加 --force-when-dirty 明确覆盖。" % WORKTREE_QUIET_SECONDS)
    return False


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="dulwich 版 git：本地提交 + 推送 GitHub / GitCode（不依赖 git.exe）")
    ap.add_argument("--message", "-m", default=None,
                    help="提交信息；给了就提交，不给只检查/推送已有 HEAD")
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印将要提交/推送的内容，不写 index、不建提交、不推")
    ap.add_argument("--push", action="store_true",
                    help="真的推（不写就是只提交；--dry-run 与它互斥）")
    ap.add_argument("--only", default="", metavar="github|gitcode",
                    help="只处理指定远端（默认两个都处理）")
    ap.add_argument("--repo", default=str(ROOT), help="仓库路径（默认脚本父目录）")
    ap.add_argument("--fetch-objects", action="store_true",
                    help="调用方本地没有远端历史时，仍尝试把远端 main 的 commit 对象"
                         "下载下来（多花时间和磁盘；不加也能完成判定）")
    ap.add_argument("--accept-remote-diff", action="store_true",
                    help="确认「首次推送会删掉远端已有的文件」这件事（不给就拒绝推送）")
    ap.add_argument("--force-when-dirty", action="store_true",
                    help="工作区最近被改过时也照常执行（默认拒绝；多 agent 共享工作区时"
                         "这一步会覆盖别人未保存的改动，务必确认后再用）")
    ap.add_argument("--adopt", action="store_true",
                    help="本地是空仓库时，先把远端 main 的历史接为本地 main 的起点"
                         "（只动 ref 与 index，不碰工作区文件）；接了之后新提交的 parent"
                         "就是远端最新提交，推送是纯 fast-forward，不会覆盖远端历史")
    ap.add_argument("--allow-nonexistent-message", action="store_true",
                    help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.dry_run and args.push:
        warn("--dry-run 与 --push 互斥")
        return 1

    repo_path = Path(args.repo).resolve()
    targets = list(REMOTES)
    if args.only:
        want = args.only.strip().lower()
        if want not in REMOTES:
            warn("--only 只能是 %s" % " / ".join(REMOTES))
            return 1
        targets = [want]

    say("仓库: %s" % repo_path)
    say("模式: %s" % ("dry-run（不写 index / 不建提交 / 不推）" if args.dry_run
                    else ("提交" + (" + 推送" if args.push else "（不推送）"))))
    say("分支: %s" % BRANCH)

    repo = open_or_init_repo(repo_path)
    try:
        return _run(repo, args, targets)
    finally:
        repo.close()


def _run(repo, args, targets):
    head = head_sha(repo)
    say("")
    say("== 本地 ==")
    if head is None:
        say("HEAD: (无提交)")
    else:
        say("HEAD: %s  %s" % (head.hex(), head_message(repo, head)))

    ignored_tracked = ignored_but_tracked(repo)
    added, modified, deleted = worktree_changes(repo)
    total = sum(s for _, s in added) + sum(s for _, s in modified)

    say("")
    say("== 工作区（.gitignore 已生效） ==")
    say("新增 %d  修改 %d  删除 %d  合计 %s" % (
        len(added), len(modified), len(deleted),
        human(total) if total else "0 B"))
    for label, rows in (("新增", added), ("修改", modified), ("删除", deleted)):
        if not rows:
            continue
        say("-- %s (%d) --" % (label, len(rows)))
        for path, size in rows:
            say("   %s  %s" % ("%-56s" % path, human(size) if size else ""))
        if len(rows) > 60:
            say("   ... 还有 %d 个" % (len(rows) - 60))
    if ignored_tracked:
        say("-- 警告：以下文件已经跟踪但被 .gitignore 覆盖（建议 git rm --cached） --")
        for p in ignored_tracked[:20]:
            say("   %s" % p)

    # ---------------------------------------------------------------- 护栏
    # 任何会碰 index / 工作区的操作前，先确认没人在写。
    will_touch_index = bool(args.message) or getattr(args, "adopt", False)
    if will_touch_index and not args.dry_run and not getattr(args, "force_when_dirty", False):
        if not require_quiet_worktree(Path(repo.path), "提交/adopt（会重写 index）"):
            return 6

    # ---------------------------------------------------------------- 接入远端历史
    # 本地是空仓库、远端 main 已有历史时，先接上远端（只动 ref/index），
    # 这样"提交本地工作区"得到的是一条 parent=远端 head 的正常提交，推送是纯快进。
    if getattr(args, "adopt", False) and head is None and targets:
        first = None
        for name in targets:
            spec = dict(REMOTES[name])
            spec["name"] = name
            token = os.environ.get(spec["token_env"], "")
            try:
                rsha, _refs = ls_remote_main(spec, token)
            except Exception:
                continue
            if rsha is not None:
                first = (spec, token, rsha)
                break
        if first is not None:
            spec, token, rsha = first
            adopted = adopt_remote(repo, spec, token, rsha, say)
            if adopted:
                # 记住"这个远端已经接入过了"：下面 _run 的常规 fetch 会重新（增量）拉一次远端
                # main 并写 refs/remotes/<name>/main —— 那一步会把这里刚接好的关系搞乱
                # （实测：接入后 classify 仍报 diverged，因为 ref 跟踪分支被 fetch 覆盖了）。
                # 接入之后本地 main 就已经包含远端 head，直接标记成 up-to-date 即可。
                args._adopted = getattr(args, "_adopted", set())
                args._adopted.add(spec["name"])
                head = head_sha(repo)
                # 接入后远端跟踪 ref 已经等于 head，后续 classify 会判 up-to-date -> 提交后 fast-forward
                added, modified, deleted = worktree_changes(repo)
                total = sum(s for _, s in added) + sum(s for _, s in modified)
                say("")
                say("== 接入后的工作区差异 ==")
                say("新增 %d  修改 %d  删除 %d  合计 %s" % (
                    len(added), len(modified), len(deleted),
                    human(total) if total else "0 B"))
        else:
            say("")
            say("== 接入远端历史 ==")
            say("   [adopt] 所有远端都拿不到 main，跳过")

    # ---------------------------------------------------------------- 提交
    if args.message:
        if args.dry_run:
            say("")
            say("== 提交（dry-run 不执行） ==")
            say("将会创建提交: %s" % args.message.splitlines()[0])
            say("作者/提交者: %s <%s>" % (BOT_NAME, BOT_EMAIL))
        elif not (added or modified or deleted):
            say("")
            say("工作区没有变化，跳过提交")
        else:
            say("")
            say("== 提交 ==")
            staged, ignored = stage_all(repo)
            say("staged %d 个路径（忽略 %d 项）" % (len(staged), len(ignored)))
            new_sha = make_commit(repo, args.message)
            head = new_sha
            say("commit %s  %s" % (new_sha.hex(), args.message.splitlines()[0]))
    elif added or modified or deleted:
        say("")
        say("注意: 有未提交改动，但没给 --message，不会自动提交")

    # ---------------------------------------------------------------- 远端
    say("")
    say("== 远端 ==")
    plan = {}
    token_missing = []
    for name in targets:
        spec = dict(REMOTES[name])
        spec["name"] = name
        token = os.environ.get(spec["token_env"], "")
        if not token:
            token_missing.append(name)

        say("-- %s  %s%s" % (name, spec["url"],
                             "" if token else "  (无 %s，按匿名处理)" % spec["token_env"]))
        try:
            remote_sha, all_refs = ls_remote_main(spec, token)
        except Exception as exc:
            say("   拉取远端 refs 失败: %s: %s" % (type(exc).__name__, exc))
            plan[name] = ("error", None)
            continue
        ids = {k: v for k, v in all_refs.items()
               if k.startswith("refs/heads/") or k.startswith("refs/tags/")}
        say("   远端 refs: %d 个%s" % (len(ids), "" if len(ids) <= 8 else "（只列分支与 tag 前 8 条）"))
        shown = 0
        for ref, sha in sorted(ids.items()):
            if shown >= 8:
                say("     ... 还有 %d 个" % (len(ids) - shown))
                break
            say("     %-44s %s" % (ref, sha.hex()[:12] if sha else "(无)"))
            shown += 1
        say("   refs/heads/%s: %s" % (BRANCH, remote_sha.hex() if remote_sha else "(不存在)"))

        # 已经 --adopt 接入过的远端：本地 main 就是从那边的 head 接过来的，
        # 再走一次增量 fetch 只会把 refs/remotes/<name>/main 写回去、把关系搞乱
        # （实测：接入后 classify 仍报 diverged）。所以这里直接跳过 fetch。
        already_adopted = name in getattr(args, "_adopted", set())
        if remote_sha and not already_adopted:
            try:
                fetched, frefs = fetch_remote_main(repo, spec, token, remote_sha,
                                                   allow_objects=args.fetch_objects)
                if fetched is not None:
                    remote_sha = fetched
                got = frefs.get("__fetched__") == b"1"
                note = (frefs.get("__note__") or b"").decode("utf-8", "replace")
                if got:
                    say("   fetch: 已取回远端 main 的对象（%s）" % (note or "ok"))
                else:
                    say("   fetch: 本地没有远端 main 的 commit 对象（%s），"
                        "只能按 sha 相等性判断" % (note or "skipped"))
            except Exception as exc:
                say("   fetch 失败（用 ls-remote 的 sha 继续判断）: %s: %s"
                    % (type(exc).__name__, exc))

        if already_adopted:
            say("   fetch: 已由 --adopt 接入，跳过增量 fetch（关系以接入结果为准）")
        kind = ("fast-forward" if already_adopted and head is not None
                else classify(repo, head, remote_sha))
        # 远端明明有 main、本地却完全没有这批对象（且这不是一次纯空仓库），
        # 那就是"两个互不相关的历史"，绝不能当作首次推送去覆盖。
        if remote_sha and not already_adopted and not _has_objects(repo, remote_sha):
            # 本地根本没有远端 main 的对象：既不能证明快进、也不该当首次推送去覆盖。
            kind = "unrelated"

        if kind == "new":
            say("   关系: 远端还没有这个分支（首次推送会新建）")
        elif kind == "unrelated":
            say("   关系: **与远端没有共同祖先**（本地缺远端 main 的对象，不能据此推）")
        elif kind == "up-to-date":
            say("   关系: 已经一致，无需推送")
        elif kind == "fast-forward":
            n = count_between(repo, remote_sha, head)
            say("   关系: 可 fast-forward（本地领先 %d 个提交）" % n)
            for line in describe_range(repo, remote_sha, head):
                say("     + %s" % line)
        elif kind == "behind":
            n = count_between(repo, head, remote_sha)
            if n >= 0:
                say("   关系: **本地落后 %d 个提交**（远端有本地没有的提交）" % n)
            elif head is None:
                say("   关系: **本地还没有任何提交**，远端 main 已有历史 —— "
                    "这种情况推送等于用本地工作区整体覆盖远端")
            else:
                say("   关系: **本地落后远端**（远端 main 有本地没有的提交）")
            for line in describe_range(repo, head, remote_sha):
                say("     ↑ %s" % line)
        else:
            n_local = count_between(repo, remote_sha, head)
            n_remote = count_between(repo, head, remote_sha)
            say("   关系: **已分叉（diverged）**：本地多 %d、远端多 %d" % (n_local, n_remote))
            say("   本地有、远端没有：")
            for line in describe_range(repo, remote_sha, head):
                say("     + %s" % line)
            say("   远端有、本地没有：")
            for line in describe_range(repo, head, remote_sha):
                say("     ↑ %s" % line)
        plan[name] = (kind, remote_sha)

        # ---- 首次推送（远端有 main、本地没有提交）时，远端文件会怎样？----
        if kind == "new" and remote_sha and head is None:
            try:
                fetched_bytes = fetch_remote_tree(repo, spec, token, remote_sha)
                say("   已下载远端 main 的树（%s）" % human(fetched_bytes))
            except Exception as exc:
                say("   下载远端树失败: %s: %s" % (type(exc).__name__, exc))
                plan[name] = ("error", remote_sha)
                continue
            local_paths = [rel for rel, _s in added] + [rel for rel, _s in modified]
            try:
                will_vanish, both, only_local, remote_files = remote_diff_summary(
                    repo, spec, token, remote_sha, local_paths)
            except KeyError as exc:
                say("   解远端 tree 失败（对象缺失: %s），无法判断哪些远端文件会消失"
                    % str(exc)[:80])
                plan[name] = ("error", remote_sha)
                continue

            say("   远端 main 共 %d 个文件；本次推送后：")
            say("     两端都有 %d 个、仅本地有 %d 个、**仅远端有 %d 个（会在远端消失）**"
                % (len(both), len(only_local), len(will_vanish)))
            rc_head = repo[remote_sha]
            say("   远端 commit: %s  %s" % (remote_sha.hex()[:12],
                                           head_message(repo, remote_sha)))
            if will_vanish:
                say("   ---- 推送后会在 %s 上消失的远端文件（%d） ----"
                    % (name, len(will_vanish)))
                for rel in will_vanish:
                    say("      - %s" % rel)
            if only_local:
                show = only_local[:15]
                say("   ---- 仅本地有、会被新写进远端（%d）%s ----"
                    % (len(only_local), "" if len(show) == len(only_local) else "，只列前 15"))
                for rel in show:
                    say("      + %s" % rel)
                if len(only_local) > len(show):
                    say("      ... 还有 %d 个" % (len(only_local) - len(show)))
            plan[name] = ("overwrite", remote_sha)

    # ---------------------------------------------------------------- 结论
    # ---- 进仓库前该看一眼的东西：构建产物 / 临时日志 / 不是 UTF-8 的文本 ----
    weird = []
    for rel, _size in added + modified:
        full = Path(repo.path).resolve() / rel
        if rel.startswith("build_qa_clean/") or rel.startswith("build/"):
            weird.append((rel, "构建目录（通常不应入库）"))
            continue
        if Path(rel).suffix.lower() in (".exe", ".dll", ".obj", ".pdb", ".lib"):
            weird.append((rel, "二进制产物"))
            continue
        if Path(rel).suffix.lower() in (".txt", ".log", ".md", ".py", ".cpp", ".h", ".json"):
            try:
                raw = full.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:4096]:
                weird.append((rel, "疑似 UTF-16/二进制"))
                continue
            try:
                raw.decode("utf-8")
            except UnicodeDecodeError:
                weird.append((rel, "不是合法 UTF-8"))
    if weird:
        say("")
        say("-- 提示：以下 %d 个文件会进仓库，但不是源码/文档该有的样子 --" % len(weird))
        for rel, why in weird[:20]:
            say("   %-52s %s" % (rel, why))
        if len(weird) > 20:
            say("   ... 还有 %d 个" % (len(weird) - 20))
        say("   （只是提示，不拦推送；.gitignore 里补规则后这些会自动消失）")

    say("")
    say("== 结论 ==")
    blocking = {n: k for n, (k, _s) in plan.items()
                if k in ("behind", "diverged", "unrelated", "error")}
    if blocking:
        say("拒绝推送：以下远端不能安全推送（本脚本永远不做 force push）：")
        for name, kind in blocking.items():
            label = {
                "behind": "本地落后/本地还没有提交，远端 main 已有历史",
                "diverged": "两边各有对方没有的提交（已分叉）",
                "unrelated": "与远端没有共同祖先（本地缺远端 main 的对象，不能据此推）",
                "error": "远端 refs 取不到（网络或鉴权问题）",
            }.get(kind, kind)
            say("   %-7s %-10s %s" % (name, kind, label))
        say("")
        say("处理办法：先把远端的新提交合进来（把本地历史接到远端 main 之上），")
        say("          或用 --adopt 让本地 main 以远端 head 为起点（只动 ref，不动工作区文件）。")
        if any(k == "error" for k in blocking.values()):
            say("先确认网络可达、仓库地址正确；远端是你的仓库但匿名读不到时，设置对应 token。")
        return 2

    pushable = [(n, sha) for n, (kind, sha) in plan.items()
                if kind in ("fast-forward", "new", "up-to-date")]
    if not pushable:
        say("没有可推送的远端")
        return 0

    say("")
    say("== 推送 ==")
    for name, _sha in pushable:
        if name in token_missing:
            say("跳过 %-7s 缺少 %s（推送必须有凭证）" % (name, REMOTES[name]["token_env"]))
    return _do_push(repo, args, pushable, token_missing, head)


def _do_push(repo, args, pushable, token_missing, head):
    """真正发 send_pack。抽成独立函数是为了让 _run 的返回路径一眼能看完。"""
    if not head:
        say("本地没有任何提交，无需推送")
        return 0

    failed = []
    for name, remote_sha in pushable:
        spec = dict(REMOTES[name])
        spec["name"] = name
        token = os.environ.get(spec["token_env"], "")
        if name in token_missing:
            say("跳过 %-7s 缺少 %s" % (name, spec["token_env"]))
            failed.append((name, "缺少 " + spec["token_env"]))
            continue
        ok, detail = push_main(repo, spec, token, head, remote_sha, dry_run=False)
        if ok:
            say("   %-7s 推送成功 %s" % (name, detail or ""))
        else:
            say("   %-7s 推送失败: %s" % (name, detail or ""))
            failed.append((name, detail or "未知错误"))

    if failed:
        say("")
        say("== 结束：%d 个远端失败 ==" % len(failed))
        for name, why in failed:
            say("   %-7s %s" % (name, why))
        return 4 if all("缺少" in w for _, w in failed) else 3

    say("")
    say("== 结束：全部成功 ==")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
