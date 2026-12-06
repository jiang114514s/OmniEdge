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
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.github.com/repos/jiang114514s/OmniEdge"

# (路径, 期望字节数, 期望行数, 说明)
# 期望值是"正确版本"的指纹。回滚后的旧版会在字节数上立刻暴露。
#
# ⚠ 手填数字一定会漂移（两类事故都发生过：代码改了清单没改 → 误报 DIFF；
#   清单改了代码回滚 → 误报 OK）。所以这里保留期望值只为了"人可读"，
#   **真判据是 sha256**：跑一次 `--update` 就把 docs/ci-manifest.lock 重新生成，
#   那份 lock 里有每个文件的 sha256，比对的是字节本身而不是我们手抄的数字。
MANIFEST = [
    # ---- 测试入口：回滚后是 19763 B / 485 行（12 条用例，缺 --with-cpp）
    ("tests/run_all.py",                          27482, 636, "16 条用例 + --with-cpp/-k/--list"),
    # ---- CI：回滚后是 4154 B / 110 行（4 个 job）
    (".github/workflows/ci.yml",                   5953, 135, "5 个 job（python/cpp/jni-hostcheck/cli/parity）"),
    # ---- 闸门脚本
    ("scripts/ci_cpp.py",                         41241, 826, "C++ 闸门（三方对账 + bench 审计 + --bench 入口）"),
    ("scripts/ci_parity.py",                       9954, 222, "真实 0.5B numpy<->C++ 端到端"),
    ("scripts/ci_selftest.py",                     4680, 139, "闸门自检"),
    ("scripts/ci_remote_audit.py",                29686, 621, "远端内容闸门（sha256 lock + 双后端）"),
    ("tests/test_kernel_parity.py",               15257, 319, "kernel 级对拍"),
    # ---- C++ 测试（断言来源）
    ("core_engine/tests/test_kernel_correctness.cpp", 30456, 567, "算子/分页KV/分块argmax/matmul_topk(G组5条)"),
    ("core_engine/tests/test_ops.cpp",            11010, 235, "基础算子 + [CHECK-SITES]"),
    ("core_engine/tests/test_hybrid.cpp",         11224, 228, "混合后端 / 标定 / mock GPU"),
    ("core_engine/tests/test_exp_accuracy.cpp",    5936, 132, "exp 近似函数级判据"),
    ("core_engine/tests/test_lmhead_topk.cpp",     4018, 102, "分块 top-k 等价性"),
    ("core_engine/tests/test_forward.cpp",         5358, 124, "前向：avx2 vs 标量（原 [OK]x0）"),
    ("core_engine/tests/test_prefill_parity.cpp",  4554, 105, "prefill vs 逐 token（原 [OK]x0）"),
    # ---- 内核
    ("core_engine/src/omni_ops.cpp",              49256, 1122, "含 exp 近似 / matmul_topk_parallel / 派发计数"),
    ("core_engine/include/omni/omni_ops.h",        7644, 135, "含 omni_exp_approx / kernel_call_count"),
    ("core_engine/src/omni_thread_pool.cpp",      12477, 284, "工作窃取 + 净工作耗时判串行"),
    ("core_engine/include/omni/omni_thread_pool.h", 7511, 135, "kDispatchUs=20us 实测固定开销"),
    ("core_engine/src/omni_graph.cpp",            38447, 833, "Qwen2 forward"),
    ("core_engine/src/omni_hybrid.cpp",            8833, 203, "标定独立临时缓冲"),
    # ---- bench / 探针
    ("tools/bench_p1.cpp",                        12458, 264, "8 行批量 vs 逐行 A/B"),
    ("tools/bench_p2.cpp",                        12206, 255, "派发开销（直通/真派发分开断言）"),
    ("tools/probe_dispatch.cpp",                   3261, 84,  "派发成本 vs 块数"),
    ("tools/probe_dispatch2.cpp",                  2213, 48,  "唤醒延迟累积假设的证伪"),
    # ---- 文档
    ("docs/parity.md",                             5607, 150, "精度口径（1.5e-02 已作废）"),
    ("docs/incidents.md",                         17952, 470, "8 条真实事故（INC-001..008）"),
    ("docs/ci-gates.md",                           7705, 199, "闸门体系：6 原则 + 3 条测量纪律"),
    ("docs/ci-manifest.lock",                      5322, 174, "sha256 判据（本文件亦受审计）"),
    ("docs/perf/profile_decode.md",               27905, 514, "decode 剖析 + P1 两层结论 + P2 派发开销"),
    # ---- 版本
    ("VERSION",                                      13, 1,   "0.11.0-dev.7\n"),
]


# ---------------------------------------------------------------------------
# 后端适配层（backend）
#
# 为什么抽这一层：审计的判据（"远端真实字节 == 期望字节"）与托管平台无关，
# 但取字节的手段各平台不同。GitHub 走 Git Data API（git/trees + git/blobs），
# GitCode/Gitee 走 v5 API（/repos/:owner/:repo/git/blobs 等）。
# 把差异收进一个 backend 类，上面的比对逻辑一行都不用改。
#
# 每个 backend 必须能自报 availability：拿不到凭证或凭证被判无效时，
# 结论是 BLOCKED（exit 2 口径），**绝不能**变成"内容不一致"（exit 1）——
# 把"没验成"报成"验失败"，和把"验失败"报成"通过"是同一类错误。
# ---------------------------------------------------------------------------


class Backend:
    """远端只读访问的最小接口。"""

    name = "abstract"

    def availability(self):
        """返回 (ok: bool, reason: str)。ok=False 时 main 会把整个后端标 BLOCKED。"""
        raise NotImplementedError

    def head(self, ref=None) -> str:
        """远端的 commit sha（或 tag 指向的 sha）。"""
        raise NotImplementedError

    def blob(self, path: str, ref=None) -> bytes:
        """按路径取文件的真实字节。文件不存在时抛 KeyError。"""
        raise NotImplementedError


def _http_get(url: str, headers: dict, retries: int = 3) -> bytes:
    """带重试的 GET。

    各平台的偶发断连（RemoteDisconnected / 超时）都不代表内容有问题：
    重试 3 次仍失败才报错 —— 报的是 ERROR（exit 2 口径），不是 DIFF，
    避免把网络抖动误判成"文件是旧版"。
    """
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            # 4xx 是确定性失败（鉴权/路径），重试没意义；5xx 才值得重试
            if 400 <= exc.code < 500:
                raise
            last = exc
            time.sleep(2 * (attempt + 1))
        except Exception as exc:
            last = exc
            time.sleep(2 * (attempt + 1))
    raise last


class GitHubBackend(Backend):
    name = "github"

    def __init__(self, api: str, token: str | None, ref: str | None = None):
        self.api = api.rstrip("/")
        self.token = token
        self.ref = ref
        self._tree_cache = None   # (ref, {path: entry})

    def _headers(self) -> dict:
        h = {"User-Agent": "omni-audit", "Accept": "application/vnd.github+json"}
        if self.token:
            h["Authorization"] = "token " + self.token
        return h

    def _get(self, url: str) -> bytes:
        return _http_get(url, self._headers())

    def availability(self):
        """公开仓库匿名也能读；但匿名额度只有 60 次/小时，很紧。

        先探一次 /rate_limit：额度用尽时**当场**报 BLOCKED，不要等到第 N 个文件才 403。
        实测事故：20 项清单跑到第 20 项死在 VERSION 上，前面 19 项都 OK ——
        如果那时按 DIFF 处理，就会去查一个根本不存在的 VERSION 问题。
        """
        try:
            raw = self._get("https://api.github.com/rate_limit")
            core = json.loads(raw)["resources"]["core"]
        except Exception as exc:
            return False, "取不到 rate_limit：%s: %s" % (type(exc).__name__, exc)
        left, limit = core.get("remaining"), core.get("limit")
        if not left:
            wait = max(0, int(core.get("reset", 0)) - int(time.time()))
            hint = "（设置 GH_TOKEN 可提到 5000 次/小时）" if not self.token else ""
            return False, ("GitHub 额度已用尽（%d/%d），%d 秒后重置%s"
                           % (limit, limit, wait, hint))
        return True, (("匿名可读，剩余 %d/%d" % (left, limit)) if not self.token
                      else ("带 token，剩余 %d/%d" % (left, limit)))

    def head(self, ref=None) -> str:
        r = ref or self.ref
        if r and len(r) == 40 and all(c in "0123456789abcdef" for c in r.lower()):
            return r
        try:
            return json.loads(self._get(self.api + "/git/ref/heads/main"))["object"]["sha"]
        except Exception:
            if r:
                return r
            raise

    def _tree(self, ref=None) -> dict:
        """git trees 每轮只取一次。

        每取一个文件就重拉一次 recursive tree，是 M 次请求换 1 次 ——
        匿名限流 60 次/小时，20 项清单会在第 60 次请求上撞 403。
        这不是理论问题：本机实测就是在这里撞的。
        """
        h = self.head(ref)
        if self._tree_cache and self._tree_cache[0] == h:
            return self._tree_cache[1]
        tree = json.loads(self._get("%s/git/trees/%s?recursive=1" % (self.api, h)))["tree"]
        idx = {e["path"]: e for e in tree if e.get("type") == "blob"}
        self._tree_cache = (h, idx)
        return idx

    def blob(self, path: str, ref=None) -> bytes:
        r = ref or self.ref
        # 走 git trees 一次性拿全量 sha，再逐个取 blob：比 contents API 省得多，
        # 而且避开 contents API 对 >1MB 文件不给 base64 内容的限制。
        try:
            idx = self._tree(ref)
            entry = idx.get(path)
            if entry is None:
                raise KeyError(path)
            blob = json.loads(self._get("%s/git/blobs/%s" % (self.api, entry["sha"])))
            return base64.b64decode(blob["content"])
        except KeyError:
            raise
        except Exception:
            # 兜底：contents API（指定 ref 时唯一可靠的方式）
            url = "%s/contents/%s" % (self.api, path) + (("?ref=%s" % r) if r else "")
            meta = json.loads(self._get(url))
            if isinstance(meta, list):
                raise RuntimeError("%s 是目录不是文件" % path)
            if meta.get("encoding") == "base64":
                return base64.b64decode(meta["content"])
            return _http_get(meta["download_url"], self._headers())


class GitCodeBackend(Backend):
    """GitCode（Gitee 系 v5 API）。**当前 blocked：token 被判 401。**

    接口对照（GitHub -> GitCode v5）：
        /git/ref/heads/main   -> /repos/:o/:r/git/refs/heads/main（返回 object.sha）
        /git/trees/:sha?recursive=1 -> /repos/:o/:r/git/trees/:sha?recursive=1
        /git/blobs/:sha       -> /repos/:o/:r/git/blobs/:sha（base64 content）
    鉴权头也不同：GitHub 是 `Authorization: token X`，Gitee/GitCode 用 `access_token=` 查询参数
    或 `Authorization: token X`（两种都试，谁通用谁）。

    这些差异已经写死在下面，token 一旦可用，无需改调用方。
    """

    name = "gitcode"

    def __init__(self, api: str, token: str | None, ref: str | None = None):
        self.api = api.rstrip("/")
        self.token = token
        self.ref = ref

    def _headers(self) -> dict:
        return {"User-Agent": "omni-audit", "Accept": "application/json"}

    def _get(self, url: str) -> bytes:
        sep = "&" if "?" in url else "?"
        if self.token:
            url = url + sep + "access_token=" + self.token
        return _http_get(url, self._headers())

    def availability(self):
        """分三种情况，因为它们的处理方式完全不同（2026-12 实测结论）：

          401 —— 请求没带/带错凭证。带 access_token 之后**不再出现**，说明 token 是被收下的。
          404 Project not found —— 鉴权已过，是**仓库坐标不对**（owner/repo 拼错，或该镜像
                根本还没建）。这是最容易误判成「token 无效」的一种：它跟 token 一点关系都没有。
          200 —— 可用。
        前两种都必须 BLOCKED（exit 2），但报的原因要不一样，否则会有人去重发 token。
        """
        if not self.token:
            return False, "没有 token（GitCode 的仓库读取需要鉴权；不带 token 时实测返回 401）"
        try:
            self._get(self.api + "/git/refs/heads/main")
            return True, "token 可用"
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", "replace")
            except Exception:
                pass
            if exc.code == 401:
                return False, "token 被判 401（GitCode 侧未授权）"
            if exc.code == 404:
                return False, ("仓库坐标不存在：%s"
                               "（鉴权已通过，是 owner/repo 或镜像本身的问题，**不是** token 无效）"
                               " body=%s" % (self.api, body[:160]))
            return False, "探测失败 HTTP %d：%s" % (exc.code, body[:120])
        except Exception as exc:
            return False, "探测失败：%s: %s" % (type(exc).__name__, exc)

    def head(self, ref=None) -> str:
        r = ref or self.ref
        if r and len(r) == 40 and all(c in "0123456789abcdef" for c in r.lower()):
            return r
        d = json.loads(self._get(self.api + "/git/refs/heads/main"))
        return d.get("object", d).get("sha")

    def blob(self, path: str, ref=None) -> bytes:
        r = ref or self.ref
        h = self.head(r)
        tree = json.loads(self._get("%s/git/trees/%s?recursive=1" % (self.api, h)))["tree"]
        idx = {e["path"]: e for e in tree if e.get("type") == "blob"}
        entry = idx.get(path)
        if entry is None:
            raise KeyError(path)
        blob = json.loads(self._get("%s/git/blobs/%s" % (self.api, entry["sha"])))
        if blob.get("encoding") == "base64":
            return base64.b64decode(blob["content"])
        return base64.b64decode(blob["content"]) if "content" in blob else b""


BACKENDS = {
    "github": (GitHubBackend, "https://api.github.com/repos/jiang114514s/OmniEdge", "GH_TOKEN"),
    "gitcode": (GitCodeBackend, "https://api.gitcode.com/api/v5/repos/jiang114514s/OmniEdge", "GITCODE_TOKEN"),
}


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


# ---------------------------------------------------------------------------
# 清单锁（docs/ci-manifest.lock）
#
# 为什么不再只靠上面那张手填表：期望值只要是人抄的，就一定会漂。
# 我们撞过两类对称的漂移，方向相反、危害不同：
#   代码改了、清单没改 -> 审计报 DIFF -> 去查一个不存在的代码问题（假警报）；
#   清单改了、代码回滚 -> 审计报 OK   -> 放行一个旧版本（假通过，更危险）。
# 两种都源于同一件事：**期望值和被期望的东西是两份独立的副本**。
#
# lock 把"期望"变成"上一次确认过的字节的 sha256"：
#   * 只有一处真值（lock 文件），代码里那张表降级为"人可读的提示"；
#   * 更新必须显式 `--update`，并在 diff 里暴露——谁改了期望值，commit 里看得见；
#   * lock 本身也受审计（远端 lock == 本地 lock），改 lock 不能偷偷改。
LOCK_PATH = "docs/ci-manifest.lock"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_lock(root: Path) -> dict:
    """按 MANIFEST 的路径列表，从**本地工作区**读真实字节，生成 lock 内容。"""
    files = []
    for path, _size, _lines, note in MANIFEST:
        p = root / path
        if not p.exists():
            raise FileNotFoundError("本地缺文件，拒绝生成 lock: %s" % path)
        b = p.read_bytes()
        files.append({"path": path, "bytes": len(b), "lines": b.count(b"\n"),
                      "sha256": sha256_bytes(b), "note": note})
    return {
        "generated_by": "python scripts/ci_remote_audit.py --update",
        "count": len(files),
        "files": files,
    }


def load_lock(root: Path):
    """读本地 lock；不存在返回 None（老仓库/首次接入）。"""
    p = root / LOCK_PATH
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def render_lock(lock: dict) -> str:
    return json.dumps(lock, ensure_ascii=False, indent=1) + "\n"


def _is_access_error(exc: Exception) -> bool:
    """限流 / 鉴权 / 网络：都属于"没验成"，不是"验失败"。"""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (401, 403, 429) or 500 <= exc.code < 600
    return isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError, OSError))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="核对远端仓库的真实文件内容")
    ap.add_argument("--ref", default=None, help="指定提交 sha / 分支 / tag")
    ap.add_argument("--json", default=None, help="把结果写成 JSON")
    ap.add_argument("--backend", default="github", choices=sorted(BACKENDS),
                    help="托管平台；gitcode 目前 blocked（401），会以 exit 2 明确报出")
    ap.add_argument("--update", action="store_true",
                    help="按本地工作区重新生成 docs/ci-manifest.lock（显式动作，会打印 diff）")
    ap.add_argument("--no-lock", action="store_true",
                    help="忽略 lock，只用 MANIFEST 里的期望字节数（退化为旧行为）")
    ap.add_argument("--token-env", default=None,
                    help="凭证环境变量名（默认按后端取：GH_TOKEN / GITCODE_TOKEN）")
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parent.parent

    # --update：按本地工作区重写 lock，并**打印每一处变化**。
    # 之所以要打印而不是静默写入：改期望值这个动作本身就是需要被看见的，
    # 它应该出现在 commit diff 和 CI 日志里，而不是"顺手刷一下"。
    if args.update:
        old = load_lock(root)
        new = build_lock(root)
        old_map = {e["path"]: e for e in (old or {}).get("files", [])}
        print("[lock] 生成 %s（%d 个文件）" % (LOCK_PATH, new["count"]))
        if not old:
            print("[lock] 首次生成（此前没有 lock）")
        changed = 0
        for e in new["files"]:
            prev = old_map.get(e["path"])
            if prev is None:
                print("  + %-46s %7d B  %4d 行  (新增)" % (e["path"], e["bytes"], e["lines"]))
                changed += 1
            elif prev.get("sha256") != e["sha256"]:
                print("  ~ %-46s %7d -> %7d B  %4d -> %4d 行  sha %s -> %s"
                      % (e["path"], prev.get("bytes", 0), e["bytes"],
                         prev.get("lines", 0), e["lines"],
                         str(prev.get("sha256"))[:12], e["sha256"][:12]))
                changed += 1
        for gone in sorted(set(old_map) - {e["path"] for e in new["files"]}):
            print("  - %-46s (从清单移除)" % gone)
            changed += 1
        (root / LOCK_PATH).write_text(render_lock(new), encoding="utf-8", newline="\n")
        print("[lock] 写入完成，%d 处变化" % changed)
        return 0

    lock = None if args.no_lock else load_lock(root)
    lock_map = {e["path"]: e for e in (lock or {}).get("files", [])}
    if lock:
        print("[lock] %s：%d 个文件（真判据是 sha256，MANIFEST 的数字仅供参考）"
              % (LOCK_PATH, lock.get("count", len(lock_map))))
    else:
        print("[lock] 没有 %s，退化为手填期望值 —— 建议跑一次 --update" % LOCK_PATH)

    cls, api, default_env = BACKENDS[args.backend]
    env_name = args.token_env or default_env
    token = os.environ.get(env_name)
    backend = cls(api, token, args.ref)

    # 后端不可用时必须是 BLOCKED（exit 2），不能变成 DIFF（exit 1）：
    # "没验成"和"验失败"是两件事，混在一起会让人去查根本不存在的代码问题。
    ok_avail, why = backend.availability()
    if not ok_avail:
        print("[BLOCKED] %s：%s" % (backend.name, why))
        print("   本后端本次未做任何内容核对 —— 这**不是**通过，也不是内容不一致。")
        if backend.name == "gitcode" and "404" in why:
            print("   两种可能，API 无法区分：")
            print("     (a) owner 应为 jiang114（用户名的 GitCode 版本）")
            print("     (b) GitCode 上尚未创建该镜像仓库")
            print("   请用户提供正确坐标后重试 —— **不要**再去怀疑 token。")
        return 2
    try:
        head = backend.head(args.ref)
    except Exception as exc:
        print("[!] 取不到远端 head: %s: %s" % (type(exc).__name__, exc))
        return 2

    print("[%s] 远端: %s  （凭证：%s）" % (backend.name, head, why))
    print("")
    print("%-48s %9s %9s %6s  %s" % ("路径", "远端 B", "期望 B", "行", "结果"))
    print("-" * 96)

    results = []
    bad = 0
    lock_mismatch = 0   # 远端 lock 与本地 lock 不一致：判据本身可疑
    blocked = 0   # 访问层问题（限流/鉴权）：既不是 OK 也不是 DIFF
    for path, size, lines, note in MANIFEST:
        try:
            data = backend.blob(path, args.ref)
        except KeyError:
            print("%-48s %9s %9s %6s  MISSING  %s" % (path, "-", str(size), "-", note))
            results.append({"path": path, "status": "missing"})
            bad += 1
            continue
        except Exception as exc:
            # 限流 / 鉴权失败**不是**内容问题：它们是"没验成"，只能进 BLOCKED（exit 2）。
            # 把它算成 DIFF，会让人去查一个根本不存在的代码问题 —— 这就是假警报的制造方式。
            if _is_access_error(exc):
                print("%-48s %9s %9s %6s  BLOCKED %s: %s"
                      % (path, "-", str(size), "-", type(exc).__name__, str(exc)[:40]))
                results.append({"path": path, "status": "blocked", "why": str(exc)[:100]})
                blocked += 1
                continue
            print("%-48s %9s %9s %6s  ERROR %s: %s"
                  % (path, "-", str(size), "-", type(exc).__name__, str(exc)[:40]))
            results.append({"path": path, "status": "error", "why": str(exc)[:100]})
            bad += 1
            continue

        n_lines = data.count(b"\n")
        exp = lock_map.get(path)
        if exp is not None:
            # lock 在：**真判据是 sha256**。字节数/行数只用来生成人能读的说明，
            # 不再参与判定 —— 手抄的数字漂了也不会造成假警报或假通过。
            ok_size = len(data) == exp["bytes"]
            ok_lines = True
            ok = (sha256_bytes(data) == exp["sha256"])
            size, lines = exp["bytes"], exp["lines"]
        else:
            ok_size = len(data) == size
            ok_lines = (lines == 0) or (n_lines == lines)
            ok = ok_size and ok_lines
        if not ok:
            bad += 1
        if ok:
            verdict = "OK  "
        elif not ok_size and not ok_lines:
            verdict = "DIFF(bytes+lines %d!=%d)" % (lines, n_lines)
        elif not ok_size:
            verdict = ("DIFF(sha/bytes)" if exp is not None else "DIFF(bytes)")
        else:
            verdict = "DIFF(lines %d!=%d)" % (lines, n_lines)
        print("%-48s %9d %9d %6d  %s  %s"
              % (path, len(data), size, n_lines, verdict, note))
        results.append({"path": path, "remote_bytes": len(data),
                        "expect_bytes": size, "remote_lines": n_lines,
                        "expect_lines": lines, "ok": ok})

    # lock 自审：把 lock 文件本身也当成受管对象去远端取一次，与本地逐字节比。
    # 这一步不写进 MANIFEST（否则 lock 要记录自己的 hash，循环），单独做。
    if lock:
        try:
            remote_lock = backend.blob(LOCK_PATH, args.ref)
            local_lock = (root / LOCK_PATH).read_bytes()
            if sha256_bytes(remote_lock) != sha256_bytes(local_lock):
                print("")
                print("[lock] 不一致：远端 %s 与本地不同（远端 %d B / 本地 %d B）"
                      % (LOCK_PATH, len(remote_lock), len(local_lock)))
                print("       这意味着\"期望值\"被就地改过 —— 判据本身可疑，不能据此判定内容对错。")
                lock_mismatch = 1
        except KeyError:
            print("")
            print("[lock] 远端不存在 %s —— 首次接入需要先把它推上去" % LOCK_PATH)
            lock_mismatch = 1
        except Exception as exc:
            print("[lock] 取不到远端 lock（%s）：跳过自审" % type(exc).__name__)

    # 清单自检：MANIFEST 里手填的行数与 lock 记录不一致时，喊一声（不判失败）。
    # 这就是上次"7705/7705 却 DIFF"那类问题的正面处理：手抄的东西会漂，
    # 与其让它某天变成假警报，不如每次跑都顺手报出来。
    stale = []
    for path, size, lines, _note in MANIFEST:
        exp = lock_map.get(path)
        if exp is None:
            continue
        if exp["bytes"] != size or (lines != 0 and exp["lines"] != lines):
            stale.append((path, size, exp["bytes"], lines, exp["lines"]))
    if stale:
        print("")
        print("[lock] 提示：MANIFEST 里 %d 项手填值与 lock 不符（真判据是 sha256，不影响结果）："
              % len(stale))
        for p, sb, lb, sl, ll in stale:
            print("         %-46s bytes %d -> %d%s" % (
                p, sb, lb, ("，lines %d -> %d" % (sl, ll)) if sl else ""))

    print("")
    if bad:
        print("== 远端内容闸门：失败 %d 项 ==" % bad)
        print("   拒绝发版。上面标 DIFF/MISSING 的，要么工作区没落住，要么推错了。")
    elif blocked:
        print("== 远端内容闸门：未完成（%d 项因访问层问题未核对）==" % blocked)
        print("   这不是通过，也不是内容不一致：限流/鉴权挡住了核对。")
        print("   处理：设置 GH_TOKEN 提高限额，或稍后重跑。**不要**当成代码问题去查。")
    else:
        print("== 远端内容闸门：全部一致（%d 项）==" % len(MANIFEST))

    if blocked:
        print("")
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        print("!! [BLOCKED] 本次未完成，**不可当作通过**。")
        print("!! 原因不是内容不一致，而是核对被打断（限流 / 鉴权 / 网络）。")
        print("!! 处理：重跑一次。**不要**看到「未完成」就手工判定继续发版。")
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")

    if args.json:
        with open(args.json, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"backend": backend.name, "ref": head, "results": results}, f,
                      ensure_ascii=False, indent=1)
        print("   结果已写入 %s" % args.json)

    if bad or lock_mismatch:
        return 1
    return 2 if blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())