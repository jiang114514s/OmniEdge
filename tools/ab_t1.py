"""tools/ab_t1.py — session 增量 prefill 的同源 A/B

背景（docs/benchmark.md §9.33）：
    layer_forward_batch 在 T==1 时改走 matmul_group，多轮对话的增量 prefill
    （TTFT）快了 23.9%（两轮各 10/10 为正），数值与旧路径逐字节相同。

怎么用：
    # 先用同一份源码编两个二进制，只差一个宏
    zig c++ -std=c++17 -O2 ... tools/omni_cli.cpp core_engine/src/*.cpp \
        -o build/t1_on.exe
    zig c++ -std=c++17 -O2 ... -DOMNI_NO_T1_GROUP ... -o build/t1_off.exe

    python tools/ab_t1.py --on build/t1_on.exe --off build/t1_off.exe \
        --model /path/to/real.omniex --rounds 10

为什么要有 --on/--off/--model 参数：
    第一版把 `C:\\omni_build\\...` 硬编码在文件里。那台机器上能跑，
    换一台/换个人就 FileNotFoundError —— 文档里的数字于是**不可复现**。
    现在找不到路径时会明确告诉你该怎么传参，而不是丢一个 traceback。

为什么必须交替测：
    这台机器有两种吞吐状态（快态 ~9.5 tok/s、慢态 ~3.8-4.2 tok/s @4T），
    会在运行中途切换。先跑完 ON 再跑 OFF 会把状态差异算进「优化收益」。
    所以每轮都是 ON、OFF 紧邻着跑，比较的比值才有效。
"""
import argparse
import json
import os
import pathlib
import statistics as st
import subprocess as sp
import sys

_ap = argparse.ArgumentParser(description="session 增量 prefill 的同源 A/B")
_ap.add_argument("--on", default=None, help="T=1 走 matmul_group 的二进制")
_ap.add_argument("--off", default=None, help="-DOMNI_NO_T1_GROUP 编出来的二进制")
_ap.add_argument("--model", default=None, help="真实 .omniex 模型路径")
_ap.add_argument("--rounds", type=int, default=10, help="交替轮数（默认 10）")
_ap.add_argument("--threads", type=int, default=4, help="线程数（默认 4）")
_ap.add_argument("--prefixes", default="1,2,3,4,5,6,7,8",
                 help="传给 session 的 prefix 列表（默认 1..8）")
_a = _ap.parse_args()

_HERE = pathlib.Path(__file__).resolve().parent.parent


def _need(explicit, default_rel, what, hint):
    cands = [explicit, str(_HERE / default_rel)]
    for c in cands:
        if c and pathlib.Path(c).exists():
            return str(c)
    sys.stderr.write(
        "找不到%s。已试过：\n" % what
        + "".join("  %s\n" % c for c in cands if c)
        + "\n请显式指定，例如：\n  %s\n" % hint
    )
    raise SystemExit(2)


ON = _need(_a.on, "build/t1_on.exe", "T=1-on 二进制",
           "python tools/ab_t1.py --on build/t1_on.exe --off build/t1_off.exe "
           "--model /path/real.omniex")
OFF = _need(_a.off, "build/t1_off.exe", "T=1-off 二进制",
            "python tools/ab_t1.py --on build/t1_on.exe --off build/t1_off.exe "
            "--model /path/real.omniex")
MODEL = _need(_a.model, "models/real.omniex", "模型",
              "python tools/ab_t1.py --model /path/to/real.omniex")


def run_session(exe):
    env = dict(os.environ)
    env["OMNI_THREADS"] = str(_a.threads)
    r = sp.run([exe, "session", MODEL, "new", _a.prefixes],
               capture_output=True, text=True, errors="replace", env=env)
    incs = []
    for ln in r.stdout.split("\n"):
        ln = ln.strip()
        if ln.startswith("{") and "incremental_ms" in ln:
            try:
                incs.append(json.loads(ln)["incremental_ms"])
            except json.JSONDecodeError:
                pass
    return incs


print("=== session 增量 prefill：每轮取各 prefix 的中位数 ===")
print("  ON  = %s" % ON)
print("  OFF = %s" % OFF)
print("  模型 = %s   线程 = %d   轮数 = %d" % (MODEL, _a.threads, _a.rounds))
print()
print(f"  {'轮':>3} {'ON(中位)':>10} {'OFF(中位)':>10} {'ON 快':>9}")

ratios = []
for i in range(_a.rounds):
    a = run_session(ON)
    b = run_session(OFF)
    if not a or not b:
        print(f"  {i + 1:3d}: 数据不足（ON {len(a)} 条 / OFF {len(b)} 条）")
        continue
    av, bv = st.median(a), st.median(b)
    r = 100.0 * (bv - av) / bv
    ratios.append(r)
    print(f"  {i + 1:3d} {av:10.1f} {bv:10.1f} {r:+8.2f}%")

if ratios:
    print()
    print(f"  中位数   {st.median(ratios):+.2f}%")
    print(f"  min/max  {min(ratios):+.2f}% / {max(ratios):+.2f}%")
    print(f"  正轮     {sum(1 for x in ratios if x > 0)}/{len(ratios)}")
    print()
    print("  注意：这是 session 内部计时（prefill 路径），不是 bench_ab（decode 路径）。")
    print("  decode 不受本改动影响，用 bench_ab 测它得到接近 0 是对的。")
else:
    sys.stderr.write("一轮都没跑成，检查上面的路径和错误信息。\n")
    raise SystemExit(1)
