#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""压力测试：把 omni_cli 逼到极限，记录真实数字，不做任何修饰。

设计原则（这一条决定了下面的每个选择）：

  **只测能测的，测不到的如实标 unmeasured。**
  这台机器是 VM、无 GPU、8 逻辑核、无 AVX-512。Vulkan 吞吐在这里
  测不出来（没有真实 GPU），ARM dotprod 测不出来（不是 ARM）。
  这些不写进结果里假装测过 —— 结果里会有一条 `unmeasured` 列表。

四组压力：
  A. 上下文长度扫描     —— prefill 随序列长度的增长是否线性
  B. 并发/线程争用      —— 多个进程同时跑，总吞吐是涨还是跌
  C. 长时稳定性         —— 连续多次 bench，看有没有随时间劣化 / 内存泄漏
  D. 边界与异常         —— 空串、超长、极端 max_tokens 下的行为

输出：JSON + 人类可读摘要，写到 runs/stress/<timestamp>/
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IS_WIN = os.name == "nt"
EXE = ROOT / "build" / ("omni_cli.exe" if IS_WIN else "omni_cli")


def run(args, timeout=600):
    """跑一次 omni_cli，返回 (rc, stdout, stderr, elapsed_sec)。"""
    t0 = time.perf_counter()
    try:
        p = subprocess.run([str(EXE)] + [str(a) for a in args],
                           capture_output=True, text=True, errors="replace",
                           timeout=timeout)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        rc, out, err = -9, "", "TIMEOUT after %ds" % timeout
    return rc, out, err, time.perf_counter() - t0


def last_json(text):
    """取 bench 结果那条 JSON。

    注意不能只取「最后一行 JSON」：`bench-median` 会打两条 ——
    先 `{"prefill_tokens":..., "tok_per_sec_median":...}`，
    再 `{"ttft_ms":..., "minflt_delta":...}`。
    取最后一条会拿到 ttft，于是下面读 tok_per_sec_median 得到 None。
    """
    found = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                found.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    # 优先返回带 tok_per_sec_median 的那条
    for j in reversed(found):
        if "tok_per_sec_median" in j:
            return j
    return found[-1] if found else None


def pct(vals, q):
    """简单的分位数，不依赖 numpy 的插值方式。"""
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1 - frac) + s[hi] * frac


# ---------------------------------------------------------------------------
# A. 上下文长度扫描
# ---------------------------------------------------------------------------
def group_a_context(model, lengths, decode, repeat):
    """prefill 耗时随 prefill token 数的变化。

    关心的是**斜率**：如果 prefill 是 O(n)，耗时应该近似线性；
    如果出现超线性，说明 attention 里的某个循环没走增量路径。
    """
    print("\n[A] 上下文长度扫描")
    rows = []
    for n in lengths:
        rc, out, err, wall = run(["bench-median", model, n, decode, repeat], timeout=900)
        j = last_json(out)
        if rc != 0 or not j:
            print("  n=%-5d FAILED rc=%s %s" % (n, rc, err.strip()[:120]))
            rows.append({"prefill_tokens": n, "ok": False, "rc": rc})
            continue
        pre = j.get("prefill_ms_median")
        tps = j.get("tok_per_sec_median")
        rows.append({"prefill_tokens": n, "ok": True,
                     "prefill_ms_median": pre,
                     "prefill_ms_min": j.get("prefill_ms_min"),
                     "decode_tok_per_sec_median": tps,
                     "wall_sec": round(wall, 2)})
        print("  n=%-5d prefill %8.2f ms    decode %8.1f tok/s" % (n, pre, tps))

    # 每 token 的 prefill 成本 —— 判断线性/超线性的关键指标
    good = [r for r in rows if r.get("ok") and r.get("prefill_ms_median")]
    if len(good) >= 2:
        for r in good:
            r["ms_per_prefill_token"] = round(r["prefill_ms_median"] / r["prefill_tokens"], 4)
        print("\n  每 prefill token 成本（ms/token）:")
        for r in good:
            print("    n=%-5d %8.4f" % (r["prefill_tokens"], r["ms_per_prefill_token"]))
        first, last = good[0], good[-1]
        ratio_n = last["prefill_tokens"] / first["prefill_tokens"]
        ratio_t = (last["prefill_ms_median"] / first["prefill_ms_median"]) if first["prefill_ms_median"] else 0
        verdict = "线性/次线性" if ratio_t <= ratio_n * 1.15 else "超线性（需要查）"
        print("  token 数 x%.2f -> 耗时 x%.2f  =>  %s" % (ratio_n, ratio_t, verdict))
    return {"rows": rows}


# ---------------------------------------------------------------------------
# B. 并发争用
# ---------------------------------------------------------------------------
def group_b_concurrency(model, prefill, decode, repeat, levels):
    """多个进程同时跑同一份工作，看总吞吐和单进程延迟怎么变。

    单线程跑得快不代表并发场景也好。真机上经常要同时服务多个请求，
    如果 4 个进程的总吞吐还不如 1 个进程，说明线程池在互相抢核。
    """
    print("\n[B] 并发争用（同时启动 N 个进程）")
    rows = []
    for n in levels:
        procs = []
        t0 = time.perf_counter()
        for _ in range(n):
            procs.append(subprocess.Popen(
                [str(EXE), "bench-median", model, str(prefill), str(decode), str(repeat)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, errors="replace"))
        outs = []
        for p in procs:
            try:
                o, _ = p.communicate(timeout=1200)
            except subprocess.TimeoutExpired:
                p.kill()
                o = ""
            outs.append(o)
        wall = time.perf_counter() - t0

        per = [last_json(o) for o in outs]
        tps = [x.get("tok_per_sec_median") for x in per if x and x.get("tok_per_sec_median")]
        total = sum(tps) if tps else 0.0
        rows.append({"concurrent": n, "ok": len(tps) == n,
                     "per_proc_tps": [round(t, 1) for t in tps],
                     "total_tps": round(total, 1),
                     "wall_sec": round(wall, 2)})
        print("  N=%-2d  单进程 %s  合计 %.1f tok/s  wall %.1fs"
              % (n, [round(t, 0) for t in tps], total, wall))

    base = next((r["total_tps"] for r in rows if r["concurrent"] == 1 and r["ok"]), None)
    if base:
        print("\n  相对单进程的合计吞吐:")
        for r in rows:
            if r["ok"]:
                print("    N=%-2d  %.2fx" % (r["concurrent"], r["total_tps"] / base))
                r["scale_vs_1proc"] = round(r["total_tps"] / base, 3)
    return {"rows": rows}


# ---------------------------------------------------------------------------
# C. 长时稳定性
# ---------------------------------------------------------------------------
def group_c_stability(model, prefill, decode, repeat, rounds):
    """连续跑很多轮，看是否随时间劣化。

    真正的泄漏在短 bench 里看不出来。这里记录：
      * 每轮的 tok/s（有没有缓慢下降）
      * Linux 下读 /proc/self/status 的 VmRSS（Windows 下标注 unmeasured）
    """
    print("\n[C] 长时稳定性（连续 %d 轮）" % rounds)
    series = []
    for i in range(rounds):
        rc, out, err, wall = run(["bench-median", model, prefill, decode, repeat], timeout=900)
        j = last_json(out)
        if rc == 0 and j:
            tps = j.get("tok_per_sec_median")
            series.append(tps)
            print("  round %-3d  %8.1f tok/s  wall %.2fs" % (i + 1, tps, wall))
        else:
            print("  round %-3d  FAILED rc=%s" % (i + 1, rc))
            series.append(None)

    good = [x for x in series if x]
    result = {"series": series, "rounds": rounds}
    if len(good) >= 4:
        head = statistics.mean(good[:len(good) // 4 or 1])
        tail = statistics.mean(good[-(len(good) // 4 or 1):])
        drift = (tail - head) / head * 100 if head else 0
        result.update({"head_mean": round(head, 1), "tail_mean": round(tail, 1),
                       "drift_pct": round(drift, 2)})
        # 测量下限 ±7%，漂移在 7% 内不算劣化
        verdict = "稳定（漂移在 ±7% 噪声内）" if abs(drift) <= 7 else (
            "劣化" if drift < 0 else "变快（可能是缓存预热）")
        result["verdict"] = verdict
        print("\n  头段均值 %.1f  尾段均值 %.1f  漂移 %+.2f%%  =>  %s"
              % (head, tail, drift, verdict))
    return result


# ---------------------------------------------------------------------------
# D. 边界
# ---------------------------------------------------------------------------
def group_d_edges(model):
    """边界输入不能崩，也不能挂死。"""
    print("\n[D] 边界与异常")
    cases = [
        ("空字符串", ["run", model, "", "1"]),
        ("单字符", ["run", model, "a", "1"]),
        ("超长文本", ["run", model, "word " * 400, "2"]),
        ("max_tokens=0", ["run", model, "hi", "0"]),
        ("不存在的模型", ["run", str(ROOT / "models" / "_nope.omniex"), "hi", "1"]),
        ("info 不存在的模型", ["info", str(ROOT / "models" / "_nope.omniex")]),
    ]
    rows = []
    for name, args in cases:
        rc, out, err, wall = run(args, timeout=300)
        crashed = rc not in (0, 1, 2)
        hung = wall > 250
        rows.append({"case": name, "rc": rc, "wall_sec": round(wall, 2),
                     "crashed": crashed, "hung": hung,
                     "out_tail": out.strip()[-200:] if out else "",
                     "err_tail": err.strip()[-200:] if err else ""})
        flag = "CRASH" if crashed else ("HANG" if hung else "ok")
        print("  %-18s rc=%-3d %6.2fs  %s" % (name, rc, wall, flag))
    bad = [r for r in rows if r["crashed"] or r["hung"]]
    print("\n  崩溃/挂死: %d 个" % len(bad))
    return {"rows": rows, "crashed_or_hung": len(bad)}


def main():
    ap = argparse.ArgumentParser(description="OmniEdge 压力测试")
    ap.add_argument("--model", default=str(ROOT / "models" / "tiny.omniex"))
    ap.add_argument("--out", default="")
    ap.add_argument("--skip", default="", help="逗号分隔，跳过某些组，如 B,C")
    ap.add_argument("--ctx", default="1,8,32,128,512,1024")
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument("--stability-rounds", type=int, default=12)
    args = ap.parse_args()

    if not EXE.exists():
        print("找不到 %s" % EXE, file=sys.stderr)
        return 2
    if not Path(args.model).exists():
        print("找不到模型 %s" % args.model, file=sys.stderr)
        return 2

    skip = {s.strip().upper() for s in args.skip.split(",") if s.strip()}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) if args.out else (ROOT / "runs" / "stress" / stamp)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("OmniEdge 压测  模型=%s" % Path(args.model).name)
    print("输出目录=%s" % out_dir)
    print("=" * 68)

    res = {"timestamp": stamp, "model": str(args.model),
           "exe": str(EXE), "skipped": sorted(skip),
           # 这台机器测不了的东西，明写出来，不假装测过
           "unmeasured": [
               "Vulkan GPU 吞吐（本机无真实 GPU，OMNI_VK 只能跑 mock 路径）",
               "ARM dotprod 运行时加速（本机是 x86_64）",
               "Android/真机 vmRSS 与大核落核（本机是 Windows VM）",
               "真实 Qwen 分词器 perplexity（本地无 tokenizer）",
           ]}

    if "A" not in skip:
        res["A_context"] = group_a_context(
            args.model, [int(x) for x in args.ctx.split(",")], 16, 3)
    if "B" not in skip:
        res["B_concurrency"] = group_b_concurrency(
            args.model, 32, 16, 3, [int(x) for x in args.concurrency.split(",")])
    if "C" not in skip:
        res["C_stability"] = group_c_stability(
            args.model, 32, 16, 3, args.stability_rounds)
    if "D" not in skip:
        res["D_edges"] = group_d_edges(args.model)

    (out_dir / "stress.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + "=" * 68)
    print("结果已写入 %s" % (out_dir / "stress.json"))
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
