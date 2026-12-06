"""dry_run_release.py —— 在没有 token 的情况下，验证发布流程的**逻辑**。

为什么需要它
------------
目标 (4) 要求"按 10 dev → 正式版策略发布"。发布本身卡在 token 上，
但**流程逻辑是否正确，与 token 无关**，可以现在就验证：
版本号怎么推导、什么时候该出正式版、裁剪时保留哪些、VERSION 怎么写。

如果等 token 到手才发现编号推导错了，那才是最坏的情况 ——
发出去的 tag 名字是错的，改都改不回来（tag 可以被删除但 release 通知已发）。

做法
----
不连网。把线上 release 列表**作为输入参数**喂进去，直接调用推导函数，
逐条断言。这样既不需要 token，也不污染任何真实状态。

用法
----
    python scripts/dry_run_release.py
"""
from __future__ import annotations

import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import release as R  # noqa: E402


def mk(tag, prerelease):
    return {"tag_name": tag, "prerelease": prerelease}


def check(name, got, want):
    ok = got == want
    print(f"  [{'OK' if ok else 'FAIL'}] {name}: {got!r}" + ("" if ok else f"  (期望 {want!r})"))
    return ok


def main() -> int:
    all_ok = True
    print("=== 1. suggest_next：从线上 release 推导下一个正式版 ===\n")

    cases = [
        ("空仓库", [], "v0.1.0"),
        ("只有 dev", [mk("v0.1.0-dev.1", True), mk("v0.1.0-dev.2", True)], "v0.1.0"),
        ("已有 v0.1.0", [mk("v0.1.0", False)], "v0.2.0"),
        ("已有 v0.10.0", [mk("v0.10.0", False)], "v0.11.0"),
        ("v0.10.0 + devs", [mk("v0.10.0", False), mk("v0.11.0-dev.3", True)], "v0.11.0"),
        ("跳号 v0.9 -> v0.10", [mk("v0.9.0", False), mk("v0.10.0", False)], "v0.11.0"),
        ("乱序", [mk("v0.10.0", False), mk("v0.2.0", False), mk("v0.9.0", False)], "v0.11.0"),
    ]
    for label, rels, want in cases:
        official = [r for r in rels if not r.get("prerelease")]
        # 这组测的是**纯线上视角**的推导规则，所以显式关掉本地 VERSION 的影响。
        # 不关的话，仓库里真实的 VERSION=0.11.0-dev.12 会把每条都拉到 v0.11.0，
        # 测试就变成在测"本地文件"而不是"推导逻辑"。
        all_ok &= check(label, R.suggest_next(official, include_local=False), want)

    print("\n=== 1b. 版本倒退回归（线上空 + 本地已走很远）===\n")
    # 这正是本项目的真实处境：VERSION=0.11.0-dev.12，线上 release 一个都没有。
    # 原实现只返回 v0.1.0，会让首次发布倒退成 v0.1.0-dev.1。
    lv = R.local_version()
    print(f"  本地 VERSION -> {lv!r}")
    got = R.suggest_next([], include_local=True)
    ok = R.parse(got) is not None and R.parse(lv) is not None
    if ok:
        g = R.parse(got)
        l = R.parse(lv)
        ok = (g["major"], g["minor"]) >= (l["major"], l["minor"])
    print(f"  [{'OK' if ok else 'FAIL'}] 空线上 + 本地 {lv} -> {got}（不得低于本地基版本）")
    all_ok &= ok

    # 纯线上视角仍然要保留原语义
    all_ok &= check("include_local=False 时仍返回 v0.1.0",
                    R.suggest_next([], include_local=False), "v0.1.0")
    all_ok &= check("include_local=False 且已有 v0.10.0",
                    R.suggest_next([mk("v0.10.0", False)], include_local=False), "v0.11.0")

    print("\n=== 2. parse：tag 解析 ===\n")
    pcases = [
        ("v0.11.0-dev.12", {"major": 0, "minor": 11, "patch": 0, "dev": 12}),
        # 正式版没有 dev 编号，parse 返回 None 是正确语义（不是 0）：
        # 用 0 的话 "v0.11.0" 和 "v0.11.0-dev.0" 会混为一谈。
        ("v0.11.0", {"major": 0, "minor": 11, "patch": 0, "dev": None}),
        ("v1.2.3-dev.4", {"major": 1, "minor": 2, "patch": 3, "dev": 4}),
    ]
    for tag, want in pcases:
        got = R.parse(tag)
        sub = all(got.get(k) == v for k, v in want.items()) if got else False
        print(f"  [{'OK' if sub else 'FAIL'}] {tag}: {got}")
        all_ok &= sub
    all_ok &= check("非法 tag 返回 None", R.parse("not-a-tag"), None)

    print("\n=== 3. dev 编号推导（模拟 cmd_dev 的算法）===\n")
    # 复刻 release.py L202-L217 的逻辑
    def derive_dev(rels, target):
        existing = {r["tag_name"] for r in rels}
        n = 1
        for r in rels:
            p = R.parse(r["tag_name"])
            if p and p["dev"] and "v%d.%d.0" % (p["major"], p["minor"]) == target:
                n = max(n, p["dev"] + 1)
        while ("%s-dev.%d" % (target, n)) in existing:
            n += 1
        return "%s-dev.%d" % (target, n)

    dcases = [
        ("线上什么都没有 -> dev.1", [], "v0.1.0", "v0.1.0-dev.1"),
        ("已有 dev.12 -> dev.13",
         [mk("v0.11.0-dev.12", True)], "v0.11.0", "v0.11.0-dev.13"),
        ("已有 dev.3, dev.7 -> dev.8（取 max+1，不是 count+1）",
         [mk("v0.11.0-dev.3", True), mk("v0.11.0-dev.7", True)],
         "v0.11.0", "v0.11.0-dev.8"),
        ("目标已被占 -> 继续往后挪",
         [mk("v0.11.0-dev.1", True)], "v0.11.0", "v0.11.0-dev.2"),
        ("跨基版本不串号",
         [mk("v0.10.0-dev.9", True)], "v0.11.0", "v0.11.0-dev.1"),
    ]
    for label, rels, target, want in dcases:
        all_ok &= check(label, derive_dev(rels, target), want)

    print("\n=== 4. 什么时候该出正式版（DEV_PER_OFFICIAL）===\n")
    print(f"  DEV_PER_OFFICIAL = {R.DEV_PER_OFFICIAL}")
    all_ok &= check("策略是 10", R.DEV_PER_OFFICIAL, 10)

    print("\n=== 5. 本地真实状态（不联网）===\n")
    import subprocess
    git = "C:/Users/Administrator/.qoder-cn/bin/git/cmd/git.exe"
    local = subprocess.run([git, "tag", "--list"], cwd=str(ROOT),
                           capture_output=True, text=True).stdout.split()
    print(f"  本地 tag: {sorted(local)}")
    ver = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    print(f"  VERSION : {ver}")
    all_ok &= check("VERSION 有对应的本地 tag", "v" + ver in local, True)

    # 本地有 12 个 dev 但线上 release 列表为空（从未发布）。
    # 这意味着 suggest_next 会返回 v0.1.0 —— 与 VERSION 里的 0.11.0 不一致。
    # 这不是 bug，只是"本地计数器"和"线上版本"本来就是两套东西；
    # 但第一次真正发布时必须注意这一点，否则会发出 v0.1.0-dev.1 而不是 v0.11.0-dev.13。
    print("\n  已修复：suggest_next 现在同时看线上 release 和本地 VERSION，取较高者。")
    print(f"    当前推导结果 = {R.suggest_next([])}，不会倒退到 v0.1.0。")

    print("\n" + ("=== 全部通过 ===" if all_ok else "=== 有失败 ==="))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
