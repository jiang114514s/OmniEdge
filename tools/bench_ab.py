"""bench_ab.py —— 交替 A/B 基准，带机器状态分层和统计判据。

为什么需要它
------------
这个项目在性能结论上犯过好几次同一类错：

  - 默认线程数改了三次（8 → 1 → 4），每次都有"实测支撑"，
    但前两次的测量**只覆盖了机器的一种吞吐状态**。
  - fp16 查表的复测里出现过 −59.4% 的假异常点，
    查明是测量跨了状态切换的瞬间。
  - §9.22 记录了同一个配置连跑 5 次能差 29.9%，而 A-vs-A 对照也能差 6.9%。

根因不是"测得少"，是**测量方法每次都是临时手写的**：
忘了交替、忘了分层、忘了记录正轮数、拿单轮差值当结论。

这个脚本把这些约束变成默认行为，不再依赖每次记得。

它做什么
--------
1. **交替**：每轮里 A、B 各跑一次，比的是同一轮内的比值。
   这样机器状态漂移（快/慢两态）在比值里被抵消。
2. **分层**：按 noLUT（或指定的基线配置）的绝对吞吐把轮次分成
   fast / slow 两组，分别报告 —— 因为已知两种状态下结论可以相反。
3. **统计判据**：给中位数、最小/最大、正轮数、以及"是否超过分辨下限"。
4. **可复现**：把命令行写进输出，任何人能照着跑。

用法
----
    # 比较两个环境变量配置
    python tools/bench_ab.py --bin build/omni_cli.exe --model models/real.omniex \
        --a "OMNI_THREADS=1" --b "OMNI_THREADS=4"

    # 比较 LUT 开/关（用两个不同的二进制）
    python tools/bench_ab.py --bin-a build/cli_nolut.exe --bin-b build/omni_cli.exe

不加 --a/--b 时默认比较"默认配置"vs"OMNI_THREADS=1"，用来验证默认值是否合理。

判据（不要跳过这段）
--------------------
输出里的 `verdict` 是三档：

    GAIN    中位数 >= +7%（分辨下限）且正轮数 >= 80%
    WEAK    中位数为正但不足 7%，或正轮数不够 —— **不能宣传成提速**
    NONE    中位数 <= 0，或正轮数接近一半

±7% 这个门槛来自 §9.22 的实测噪声下限：同配置连跑 5 次能差 29.9%，
A-vs-A 也能差 6.9%。低于它的差异在单轮测量里看不见。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 分辨下限：低于这个的相对差异不能被单轮测量看见（docs/benchmark.md §9.22）
NOISE_FLOOR_PCT = 7.0

# 判定"多数轮次为正"的门槛
POSITIVE_FRACTION = 0.8


def parse_env(spec: str) -> dict:
    """把 "K1=V1,K2=V2" 解析成 dict。空字符串表示不设任何变量。"""
    out = {}
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise SystemExit(f"环境变量格式应为 K=V，收到: {part!r}")
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def run_once(binary: str, model: str, prefill: int, decode: int, repeat: int,
             extra_env: dict, base_env: dict) -> float | None:
    """跑一次 bench-median，返回中位数 tok/s。"""
    env = dict(base_env)
    env.update(extra_env)
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        proc = subprocess.run(
            [binary, "bench-median", model, str(prefill), str(decode), str(repeat)],
            capture_output=True, text=True, env=env, errors="replace", timeout=900)
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "tok_per_sec_median" in obj:
            return float(obj["tok_per_sec_median"])
    return None


def median(v):
    return statistics.median(v) if v else 0.0


def stratify(pairs):
    """按基线（B 侧 = 通常是 noLUT / 单线程）的绝对吞吐分成两态。

    阈值取全体基线的中位数：一半快、一半慢。
    这不是物理阈值，只是把"这台机器当前处于哪个状态"显式分出来 ——
    因为已知两种状态下最优配置**可以相反**（§9.27）。
    """
    if not pairs:
        return [], []
    base = [b for _, b in pairs]
    cut = median(base)
    fast = [p for p in pairs if p[1] >= cut]
    slow = [p for p in pairs if p[1] < cut]
    return fast, slow


def summarize(name, pairs, ratio_fn):
    if not pairs:
        return None
    ratios = [ratio_fn(a, b) for a, b in pairs]
    pos = sum(1 for r in ratios if r > 0)
    med = median(ratios)
    verdict = "NONE"
    if med >= NOISE_FLOOR_PCT and pos >= POSITIVE_FRACTION * len(ratios):
        verdict = "GAIN"
    elif med > 0:
        verdict = "WEAK"
    return {
        "group": name,
        "n": len(ratios),
        "median_pct": round(med, 2),
        "min_pct": round(min(ratios), 2),
        "max_pct": round(max(ratios), 2),
        "positive": f"{pos}/{len(ratios)}",
        "verdict": verdict,
    }


def same_source_warning(a: str, b: str) -> str | None:
    """两侧二进制是否出自同一份源码 —— 按字节数和时间差猜，给警告或 None。

    为什么必须有这个检查：§9.29 记录「fp16 查表 +12.22% GAIN」，
    用的两个二进制是 omni_cli.exe 与 cli_nolut.exe。它们
    **不是同一份源码编出来的**（差 1536 字节，时间差 18 分钟，
    期间 omni_hybrid.cpp 还被改过）。

    于是 +12.22% 里混进了「代码版本差异」。用严格同源对照重测，
    真实收益只有 +1.52%（7/8 为正）。

    更讽刺的是 §9.29 原文自己警告过这件事：
      「之前 cli_nolut.exe 是 3.5 小时前编的……直接拿来比会把
        '代码版本差异' 算进 '查表收益' 里。重新编过才对得上。」
    当时只重新编了二进制，没检查源码是否一致。

    判据：字节数不同 + 修改时间差 > 10 分钟 => 大概率不同源。
    （字节数相同也不能证明同源，但不同则几乎肯定不同源。）
    """
    try:
        sa = os.path.getsize(a)
        sb = os.path.getsize(b)
        ta = os.path.getmtime(a)
        tb = os.path.getmtime(b)
    except OSError:
        return None
    dt_min = abs(ta - tb) / 60.0
    if sa != sb and dt_min > 10.0:
        return (
            '[SOURCE-MISMATCH] 两侧二进制很可能不是同一份源码编出来的：\n'
            f'    A: {a}  ({sa} B, {time.strftime("%H:%M", time.localtime(ta))})\n'
            f'    B: {b}  ({sb} B, {time.strftime("%H:%M", time.localtime(tb))})\n'
            f'  字节数差 {abs(sa - sb)}，时间差 {dt_min:.0f} 分钟。\n'
            '  这样测出的差异会混入「代码版本差异」，不能算作配置差异的收益。\n'
            '  修法：用同一份源码、只改目标宏，重新编两个二进制。\n'
            '  （9.31 就是踩了这个坑：记成 +12.22%，真实值 +1.5%）'
        )
    return None


def binary_warning(path: str) -> str | None:
    """检查二进制的"新鲜度"，返回警告文本或 None。

    为什么必须检查：这个脚本第一版默认指向 `ROOT/build/omni_cli.exe`，
    而那个目录里躺着一个**4 天前**的旧二进制（399,360 字节），
    当前源码编出来的在别处（420,352 字节）。

    结果第一次跑出来的数字是 14.58 tok/s（4T）和 7.02（1T）——
    而当前代码的已知值是 9.5 / 8.0。数字漂亮得多，但那是**旧代码**的成绩，
    拿它做任何结论都是错的。

    这类错在性能工作里特别危险：数字"变好"了会让人立刻接受，
    不会去怀疑二进制。所以这里主动比时间戳。
    """
    try:
        bin_mtime = os.path.getmtime(path)
    except OSError:
        return None
    newest_src = 0.0
    for sub in ("core_engine/src", "core_engine/include", "tools"):
        d = os.path.join(ROOT, sub)
        for dirpath, _, files in os.walk(d):
            for fn in files:
                if fn.endswith((".cpp", ".h", ".hpp")):
                    try:
                        newest_src = max(newest_src, os.path.getmtime(
                            os.path.join(dirpath, fn)))
                    except OSError:
                        pass
    if newest_src and bin_mtime < newest_src:
        import datetime
        # 注意开头这个 [STALE-BINARY] 标记：中文在 GBK 控制台下会被错误解码，
        # 任何自动判定（包括 tests/run_all.py）都应该认这个 ASCII 标记，
        # 而不是去匹配中文。这是我调试这条测试时踩的坑。
        return (f"[STALE-BINARY] {path} 比源码旧"
                f"（二进制 {datetime.datetime.fromtimestamp(bin_mtime):%m-%d %H:%M}，"
                f"最新源码 {datetime.datetime.fromtimestamp(newest_src):%m-%d %H:%M}）。"
                "测出来的数可能来自旧代码，结论不可用。")
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="交替 A/B 基准，带状态分层")
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "omni_cli.exe"),
                    help="A、B 用同一个二进制时指定这个")
    ap.add_argument("--bin-a", default=None, help="A 侧专用二进制（可选）")
    ap.add_argument("--bin-b", default=None, help="B 侧专用二进制（可选）")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "real.omniex"))
    ap.add_argument("--a", default="", help='A 侧环境变量，如 "OMNI_THREADS=1"')
    ap.add_argument("--b", default="", help='B 侧环境变量；留空表示用默认配置')
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--prefill", type=int, default=16)
    ap.add_argument("--decode", type=int, default=24)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--allow-stale-binary", action="store_true",
                    help="允许二进制比源码旧（默认拒绝，见 binary_warning）")
    ap.add_argument("--self-control", action="store_true",
                    help="A/B 两侧用同一配置，验证噪声下限本身是否仍然成立")
    args = ap.parse_args()

    if args.self_control:
        # A-vs-A 对照：两侧完全相同，比值理论上恒为 0。
        #
        # 实测（16 轮）：中位数 +0.65%，单轮 -4.19% ~ +4.38%。
        # 这就是 +-7% 门槛的实测依据 —— 低于它的差异单轮分辨不出来。
        #
        # 这里强制两侧一致，避免手滑写成不同配置还以为在做对照。
        if not args.b:
            args.b = args.a
        elif args.b != args.a:
            print(f"--self-control 要求 --a 与 --b 相同，当前 "
                  f"--a={args.a!r} --b={args.b!r}", file=sys.stderr)
            return 2
        if not args.a:
            print("--self-control 需要 --a 指定一个配置（两侧都用它）",
                  file=sys.stderr)
            return 2
        # 自检至少要 16 轮。实测教训：6 轮时出现过 -11.58% 的单轮异常点，
        # 峰峰值 16.07 个百分点 —— 拿这个去判断"判据是否成立"反而会被噪声误导。
        # 16 轮时中位数稳定在 +0.65%。
        MIN_SELF_CONTROL_ROUNDS = 16
        if args.rounds < MIN_SELF_CONTROL_ROUNDS:
            print(f"--self-control 至少需要 {MIN_SELF_CONTROL_ROUNDS} 轮"
                  f"（当前 {args.rounds}）。"
                  f"6 轮实测会出现 -11.6% 的单轮异常点，判据本身会被噪声带偏。",
                  file=sys.stderr)
            return 2

    bin_a = args.bin_a or args.bin
    bin_b = args.bin_b or args.bin
    for p in (bin_a, bin_b, args.model):
        if not os.path.exists(p):
            print(f"找不到: {p}", file=sys.stderr)
            return 2

    env_a = parse_env(args.a)
    env_b = parse_env(args.b)
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("OMNI_")}

    print(f"A: {bin_a}  env={env_a or '(默认)'}")
    print(f"B: {bin_b}  env={env_b or '(默认)'}")
    print(f"模型: {args.model}  rounds={args.rounds} "
          f"prefill={args.prefill} decode={args.decode} repeat={args.repeat}")

    # 二进制新鲜度检查 —— 见 binary_warning 的注释（这条检查是踩坑换来的）
    stale = [w for w in (binary_warning(bin_a), binary_warning(bin_b)) if w]
    # 两侧是否同源（§9.31 的教训：不同源会把版本差异算成配置收益）
    mism = same_source_warning(bin_a, bin_b)
    if mism:
        stale.append(mism)
    for w in stale:
        print()
        print(w)
    if stale and not args.allow_stale_binary:
        print()
        print("  [STALE-BINARY] 已中止。确认要用旧二进制测量的话，加 --allow-stale-binary。")
        return 3
    print()
    print("  轮    A(tok/s)    B(tok/s)     A/B")
    print("  " + "-" * 44)

    pairs = []
    for r in range(1, args.rounds + 1):
        a = run_once(bin_a, args.model, args.prefill, args.decode, args.repeat,
                     env_a, base_env)
        b = run_once(bin_b, args.model, args.prefill, args.decode, args.repeat,
                     env_b, base_env)
        if a is None or b is None:
            print(f"  {r:2d}   （某侧失败，跳过）")
            continue
        pairs.append((a, b))
        ratio = 100.0 * (a - b) / b if b else 0.0
        print(f"  {r:2d}   {a:8.2f}   {b:8.2f}   {ratio:+6.1f}%")

    if not pairs:
        print("\n没有有效的配对测量。", file=sys.stderr)
        return 1

    print()
    rows = [summarize("全部", pairs, lambda a, b: 100.0 * (a - b) / b if b else 0.0)]
    fast, slow = stratify(pairs)
    if len(fast) >= 3 and len(slow) >= 3:
        rows.append(summarize("fast 态", fast, lambda a, b: 100.0 * (a - b) / b if b else 0.0))
        rows.append(summarize("slow 态", slow, lambda a, b: 100.0 * (a - b) / b if b else 0.0))
    else:
        print(f"（未分层：fast={len(fast)} slow={len(slow)}，"
              f"两组都需 >=3 轮才分层报告）")
        print()

    print(f"  {'分组':<10} {'n':>3}  {'中位数':>8}  {'min':>7}  {'max':>7}  "
          f"{'正轮':>7}  判定")
    print("  " + "-" * 62)
    for r in rows:
        if r is None:
            continue
        print(f"  {r['group']:<10} {r['n']:>3}  {r['median_pct']:>+7.2f}%  "
              f"{r['min_pct']:>+6.2f}%  {r['max_pct']:>+6.2f}%  "
              f"{r['positive']:>7}  {r['verdict']}")

    print()
    print(f"  判据：中位数 >= +{NOISE_FLOOR_PCT:.0f}% 且正轮 >= "
          f"{POSITIVE_FRACTION*100:.0f}% 才算 GAIN（±7% 是 §9.22 的噪声下限）。")
    print("  WEAK 的意思不是'小有提升'，是**幅度低于噪声、单轮看不见、不能宣传**。")

    if args.self_control:
        # A-vs-A：正确的表现是"没有差异"。若测出 GAIN，说明判据失效。
        overall = rows[0]
        print()
        print("  === 自检（A-vs-A）===")
        print(f"  两侧配置相同，正确结果应接近 0。实测中位数 {overall['median_pct']:+.2f}%")
        span = overall["max_pct"] - overall["min_pct"]
        print(f"  单轮峰峰值 {span:.2f} 个百分点")
        if overall["verdict"] == "GAIN":
            print("  [FAIL] 相同配置被判成 GAIN —— 判据失效，"
                  "所有历史 GAIN 结论都不可信")
            return 4
        if abs(overall["median_pct"]) > NOISE_FLOOR_PCT:
            print(f"  [FAIL] 中位数偏离零点超过 {NOISE_FLOOR_PCT:.0f}% —— "
                  "存在系统性偏差（顺序效应/热机）")
            return 4
        print("  [OK] 判据成立：相同配置没有产生虚假正收益。")
        return 0

    verdicts = {r["verdict"] for r in rows if r}
    if "GAIN" in verdicts and "NONE" not in verdicts:
        print("\n  结论：有可报告的正向差异。")
        return 0
    if verdicts == {"NONE"}:
        print("\n  结论：没有可报告的差异。")
        return 0
    print("\n  结论：差异方向存在但幅度不足以支撑宣传；如需确认，加大 --rounds。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
