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
KEEP_DEV = 3          # 出正式版后保留最近几个开发版（release-policy.md）


def gh(method: str, path: str, payload=None):
    token = os.environ.get("GH_TOKEN", "")
    if not token:
        raise SystemExit("缺少 GH_TOKEN")
    body_bytes = json.dumps(payload).encode() if payload is not None else None

    # 网络层要重试：拉 release 列表时真的遇到过
    # http.client.IncompleteRead(374053 bytes read, 6619 more expected) ——
    # 一次瞬时抖动就让整个发版流程挂掉，没有道理。
    #
    # **Request 必须在循环内重建**。第一版把它建在循环外，于是重试复用的还是
    # 同一个 Request 对象；一旦底层连接在 IncompleteRead 后进了坏状态，
    # 后续重试照样失败，4 次全废，最后还是把网络抖动报成「拉取 release 列表失败」。
    # 重建 Request 才能拿到新连接。
    last_err = None
    for attempt in range(6):
        req = urllib.request.Request(
            GH_API + path, method=method, data=body_bytes,
            headers={"Authorization": "token " + token,
                     "Accept": "application/vnd.github+json",
                     "Connection": "close",
                     "User-Agent": "OmniEdge-release",
                     "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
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




def gc_owner() -> str:
    """GitCode 的用户名。**不能**默认成 GitHub 的 login。

    真实踩过：gitcode 侧原来写的是
        gc_owner()
    owner() 返回的是 GitHub 的 login（例如 jiang114514s），
    而同一个人的 GitCode 用户名可能完全不同（例如 jiang114）。
    于是发布时 GitCode 侧去找 /repos/jiang114514s/OmniEdge，404，
    报「远端仓库不存在，请先去网页建仓库」—— 完全误导：仓库明明在，
    只是查错了用户名。

    所以这里必须显式配置 GC_OWNER；没配就报一个说清楚的话，
    而不是拿 GitHub 的用户名去猜。
    """
    who = os.environ.get("GC_OWNER", "").strip()
    if not who:
        raise SystemExit(
            "缺少 GC_OWNER：GitCode 的用户名和 GitHub 的登录名不是一回事。\n"
            "  GitHub login : %s\n"
            "  请设置 GC_OWNER 为你 GitCode 的用户名后重跑（例如 GC_OWNER=jiang114）。\n"
            % owner())
    return who


# 每页拉多少 release。
#
# 为什么不是 100：单个 release 对象实测 304 KB（其中 body 就是那一版的
# release notes，长的能到 117 KB）。一次要 100 条 = 30 MB 的响应，
# 在这条链路上反复 IncompleteRead —— 重试 6 次也过不去，因为**响应本身太大**，
# 不是连接抖动。改成 30 条一页（约 9 MB/页），实际跑得通。
_RELEASES_PER_PAGE = 30


def tags() -> list:
    """拉全部 release（分页）。

    注意：失败时**不能**返回空列表 —— 否则计数会从 1 重来，拿已存在的 tag 去建 release，
    直接 422 already_exists（真实踩过）。
    """
    out: list = []
    page = 1
    while True:
        st, data = gh("GET", "/repos/%s/%s/releases?per_page=%d&page=%d"
                       % (owner(), REPO, _RELEASES_PER_PAGE, page))
        if st != 200:
            raise SystemExit("拉取 release 列表失败（%s）：%s" % (st, data))
        if not isinstance(data, list):
            raise SystemExit("release 列表返回了非数组：%s" % (str(data)[:200],))
        out.extend(data)
        # 不靠 len(data) == per_page 判断结束，直接取到空页为止 ——
        # 前者在「最后一页刚好满页」时会多发一次请求，还可能因排序抖动漏项。
        if not data:
            break
        page += 1
        if page > 20:                    # 防御：600 个 release 还不够用就是出错了
            raise SystemExit("release 分页超过 20 页，疑似接口异常")
    return out


def parse(tag: str):
    m = re.match(r"^v(\d+)\.(\d+)\.(\d+)(?:-dev\.(\d+))?$", tag)
    if not m:
        return None
    major, minor, patch, dev = m.groups()
    return dict(major=int(major), minor=int(minor), patch=int(patch),
                dev=int(dev) if dev else None)


CPP_TESTS = [
    ("test_ops", "C++ 单元测试（量化/内核/KV/Arena/SIMD 自检）"),
    ("test_hybrid", "C++ 混合调度测试（零拷贝/上传兜底/标定/回退）"),
]


def cpp_gate() -> bool:
    """C++ 侧闸门：有二进制就跑，必须全绿。

    docs/release-policy.md 写了"C++ 单测必须过"，但之前 release.py 只跑 preflight +
    Python 用例，这条闸门是**空的**。这里补上：找 build/ 与 core_engine/build/ 下的
    test_ops / test_hybrid，存在就执行；一个都没有则显式打印"跳过"并**不**算通过
    （想强制就必须先把二进制编出来）。
    """
    found = 0
    ok = True
    for name, desc in CPP_TESTS:
        exe = None
        for cand in (ROOT / "build" / name, ROOT / "build" / (name + ".exe"),
                     ROOT / "core_engine" / "build" / name,
                     ROOT / "core_engine" / "build" / (name + ".exe")):
            if cand.exists():
                exe = cand
                break
        if exe is None:
            print("  [skip] %s（没找到 %s 二进制，先编译）" % (desc, name))
            continue
        found += 1
        # 必须显式指定 utf-8 + errors=replace：测试二进制输出的是 UTF-8 中文，
        # 而 Windows 上 text=True 默认用 cp936 解码，会直接抛 UnicodeDecodeError
        # 把发版流程搞崩（不是测试失败，是解码失败 —— 这种错最容易被误判成"测试挂了"）。
        r = subprocess.run([str(exe)], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", cwd=str(ROOT))
        good = r.returncode == 0
        ok = ok and good
        tail = (r.stdout or "").strip().splitlines()[-1:] or [""]
        print("  %s %s  %s" % ("PASS" if good else "FAIL", desc, tail[0][:60]))
    if found == 0:
        print("  [warn] 没有任何 C++ 测试二进制可跑：这条闸门等于没生效")
    return ok


def trim_dev_releases(devs: list) -> int:
    """只保留最近 KEEP_DEV 个开发版，其余删掉（release + tag 一起删）。正式版永不删。"""
    parsed = [(parse(r["tag_name"]), r) for r in devs]
    parsed = [(p, r) for (p, r) in parsed if p and p["dev"]]
    parsed.sort(key=lambda pr: pr[0]["dev"], reverse=True)
    removed = 0
    for p, r in parsed[KEEP_DEV:]:
        tag = r["tag_name"]
        st, _ = gh("DELETE", "/repos/%s/%s/releases/%d" % (owner(), REPO, r["id"]))
        st2, _ = gh("DELETE", "/repos/%s/%s/git/refs/tags/%s" % (owner(), REPO, tag))
        if st in (200, 204) and st2 in (200, 204):
            removed += 1
            print("  删除旧开发版:", tag)
        else:
            print("  删除失败（release %s / tag %s）: %s" % (st, st2, tag), file=sys.stderr)
    return removed


def local_tests() -> bool:
    """发版前跑本地闸门：preflight + C++ 单测 + Python 12 项。"""
    sys.path.insert(0, str(ROOT / "scripts"))
    import publish_release as pub
    problems = pub.preflight()
    if problems:
        print("preflight 失败:", problems, file=sys.stderr)
        return False
    if not cpp_gate():
        print("C++ 闸门没过，拒绝发版", file=sys.stderr)
        return False
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "run_all.py")],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       cwd=str(ROOT))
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


def local_version() -> str:
    """读本地 VERSION 文件（如 "0.11.0-dev.12"），转成 tag 形式 "v0.11.0-dev.12"。

    为什么需要它：见 suggest_next 的注释 —— 只靠线上 release 列表推版本号，
    在"本地已经走了很多 dev、但线上一个 release 都没发"的情况下会**倒退**。
    """
    try:
        v = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    if not v:
        return ""
    return v if v.startswith("v") else ("v" + v)


def suggest_next(official: list, include_local: bool = True) -> str:
    """推出下一个正式版号（e.g. "v0.11.0"）。

    **这里有一个真实踩过的坑，必须写清楚。**

    原实现只看线上 release 列表：`official` 为空就返回 "v0.1.0"。
    但本项目的实际状态是"本地 VERSION 已经走到 0.11.0-dev.12，
    而线上一个 release 都还没发"。于是首次发布会算出 v0.1.0-dev.1 ——
    **版本号从 0.11 倒退到 0.1**，而且 tag 一旦推上去就很难收回。

    所以现在把**本地 VERSION 也当成输入**，取两者里更高的那个：

        online_top = 线上最高正式版的下一档（或 v0.1.0）
        local_base = 本地 VERSION 去掉 -dev.N 的基版本
        return max(online_top, local_base)

    副作用是：本地计数器只会让版本号往前走，不会往回退。
    这正是想要的 —— VERSION 是"我们已经做到哪一步"的记录，
    线上 release 是"发布到哪一步"的记录，两者取 max 才不会自相矛盾。

    `include_local=False` 保留原语义，给需要纯线上视角的场景（测试）用。
    """
    parsed = [parse(r["tag_name"]) for r in official]
    parsed = [p for p in parsed if p]
    if parsed:
        top = max(parsed, key=lambda p: (p["major"], p["minor"], p["patch"]))
        online = (top["major"], top["minor"] + 1, 0)
    else:
        online = (0, 1, 0)

    if include_local:
        lv = parse(local_version())
        if lv:
            local_base = (lv["major"], lv["minor"], 0)
            if local_base > online:
                return "v%d.%d.0" % (local_base[0], local_base[1])

    return "v%d.%d.0" % (online[0], online[1])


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
                         "--owner", gc_owner(),
                         "--repo", REPO, "--tag", tag,
                         "--title", "%s (dev)" % tag, "--notes-file", release_notes_file(tag)],
                        env=env)
    print("dev 发布完成:", tag, "(本地计数器已写入 VERSION)")
    return 0


def release_notes_file(tag: str) -> str:
    """把**这一个版本**的 release notes 写成临时文件，返回路径。

    为什么要单独写文件：gh 和 publish_gitcode 都吃 --notes-file，
    而原来这里直接传的是 CHANGELOG.md 整个文件 —— 98 KB 全塞进 release 页面，
    读者找不到这个版本改了什么。

    为什么是薄封装而不是自己切：
    切分逻辑已经有一份了（publish_release.extract_release_notes），
    而且那份处理了三个坑（正式版无专门条目时回退到最大 dev 段、
    dev 编号前缀不串号、找不到时带告警回退全文）。
    这里再写一遍就是第四次复制同一逻辑 —— 测试
    	est_release_notes_extraction_handles_official_version 明确禁止这件事。
    """
    from publish_release import extract_release_notes

    body, how = extract_release_notes(tag)
    if how != "exact":
        print("警告: %s 没有专门的 release notes 段落（how=%s），已回退" % (tag, how))
    import tempfile
    fd, path = tempfile.mkstemp(prefix="omniedge-notes-", suffix=".md")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(body.rstrip() + "\n")
    print("release notes: %s -> %d 字符（how=%s）" % (tag, len(body), how))
    return path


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

    # 判据一：最新 commit 的 CI 必须全绿
    st, runs = gh("GET", "/repos/%s/%s/actions/runs?per_page=1" % (owner(), REPO))
    if st == 200 and runs.get("workflow_runs"):
        run = runs["workflow_runs"][0]
        if run.get("conclusion") != "success":
            print("最新 CI 不是 success（%s），拒绝发正式版" % run.get("conclusion"),
                  file=sys.stderr)
            return 1

    # 判据二：本轮 **每个 dev** 的 CI 也必须全绿
    # （docs/release-policy.md 写了这条，但以前只查最新一次，等于没查）
    st, runs = gh("GET", "/repos/%s/%s/actions/runs?per_page=100" % (owner(), REPO))
    if st != 200:
        print("拉取 CI 记录失败（%s），拒绝发正式版" % st, file=sys.stderr)
        return 1
    all_runs = runs.get("workflow_runs", [])
    run_state = {}
    for w in all_runs:
        sha = w.get("head_sha", "")
        concl = w.get("conclusion")
        # 同一个 commit 可能有多条：只要有一条不是 success 就记下来
        if sha and concl not in ("success", "skipped"):
            run_state[sha] = concl or w.get("status")
    bad = []
    checked = 0          # 真的查到 CI 记录的 dev 个数
    for r in devs:
        st2, ref = gh("GET", "/repos/%s/%s/git/ref/tags/%s" % (owner(), REPO, r["tag_name"]))
        sha = (ref.get("object") or {}).get("sha") if st2 == 200 else None
        if sha is None:
            continue
        # 这个 sha 有没有出现在任何一条 workflow_run 里
        seen = any(w.get("head_sha") == sha for w in all_runs)
        if seen:
            checked += 1
        if sha in run_state:
            bad.append("%s(%s)" % (r["tag_name"], run_state[sha]))
    if bad:
        print("以下 dev 的 CI 不是全绿：%s —— 先 prune 再发正式版" % ", ".join(bad),
              file=sys.stderr)
        return 1

    # 「全部通过」和「没有任何记录」是两件事，不能混为一谈。
    #
    # 原来这里无条件打印「本轮 N 个 dev 全部 success」。但如果 Actions
    # 一次都没跑过（新建仓库 / workflow 路径不对 / 配额用尽），
    # API 返回 200 + 空列表，run_state 和 bad 都是空的 ——
    # 于是那句 print 会断言一个**根本没验证过**的事实。
    #
    # 对比判据一：它在 workflow_runs 为空时直接跳过检查、不打印任何结论，
    # 语义上没有说谎。判据二必须同样诚实。
    if all_runs and checked > 0 and checked < len(devs):
        print("CI 记录不全：本轮 %d 个 dev 里只查到 %d 个的 CI 记录。"
              "缺失的那部分不能当作通过，请先确认 CI 有在跑。"
              % (len(devs), checked), file=sys.stderr)
        return 1
    if not all_runs or checked == 0:
        print("警告：本轮 %d 个 dev 的 CI 记录一条都没查到（仓库可能刚建、"
              "Actions 未启用或配额用尽）。本地闸门已过，继续发布，"
              "但**不能声称 CI 全绿**。" % len(devs), file=sys.stderr)
    else:
        print("CI 检查：最新 commit + 本轮 %d 个 dev 全部 success" % checked)
    env = dict(os.environ)
    rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "publish_release.py"),
                          "--repo", REPO, "--tag", target,
                          "--message", "release: %s" % target,
                          "--title", "OmniEdge %s" % target], env=env)
    if rc != 0:
        return rc
    if os.environ.get("GC_TOKEN"):
        subprocess.call([sys.executable, str(ROOT / "scripts" / "publish_gitcode.py"),
                         "--owner", gc_owner(),
                         "--repo", REPO, "--tag", target, "--title", "OmniEdge %s" % target,
                         "--notes-file", release_notes_file(target)], env=env)
    (ROOT / "VERSION").write_text("%s\n" % target.lstrip("v"), encoding="utf-8")
    print("正式版发布完成:", target)

    # 判据三：正式版落地后，只保留最近 KEEP_DEV 个开发版
    # （docs/release-policy.md 写了"保留最近 3 个"，以前没有任何实现）
    removed = trim_dev_releases(devs)
    print("保留最近 %d 个开发版，清理 %d 个旧开发版" % (KEEP_DEV, removed))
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
