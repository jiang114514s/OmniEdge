"""audit_argmax_agreement.py —— 用大样本测两个 .omniex 的 argmax 一致率。

为什么需要它
------------
§9.21 曾用 **10 个位置**得出"lm_head 换 q4_0 后 argmax 一致率 70%，
所以不做这个替换"。10 个样本的 95% 置信区间约 [40%, 100%] ——
宽到无法支撑任何具体数字。

用 320 个位置重测，真实一致率是 **63.1%**（95% CI [57.8%, 68.4%]）。
结论方向没变（确实分歧大），但原来那个"70%"是点估计被当成真值的典型例子。

这个脚本把那次补测变成可复现的：
  - 分组抽样（默认 5 组 × 64 位置），报每组 + 合计
  - 一定输出样本量、标准误、95% 置信区间
  - 组间波动也打出来（提醒读者点估计有多不稳）

用法
----
    python tools/audit_argmax_agreement.py \\
        --a models/real.omniex --b models/real_q4emb.omniex \\
        --groups 5 --per-group 64

    # 指定 token（例如从真实 prompt 编码后传进来）
    python tools/audit_argmax_agreement.py --a A --b B --tokens 1234 5678 ...

注意
----
本机没有 Qwen tokenizer，所以默认用**固定种子的伪随机 token**，范围避开
special token 区（那些位置两个模型都平凡一致，会虚高一致率）。
判据"同一串 token 下两个模型分布有多接近"与文本内容无关，所以这样测是有效的；
但如果你有真实 tokenizer，用 --tokens 传真实序列更贴近实际使用。

退出码：0 = 跑完（无论一致率高低）；1 = 工具缺失或运行失败。
"""
from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Qwen2.5 词表大小；random token 落在这个范围内
VOCAB = 151936
# 避开 special token 区：0..~1200 里有大量 <|im_start|> 之类的特殊 token，
# 在那些位置上两个模型都会给同一批 special token 高分，一致率会被虚高。
TOKEN_LO = 1200
TOKEN_HI = VOCAB - 100


def gen_tokens(seed: int, n: int) -> list[int]:
    """固定种子的 LCG，保证可复现。"""
    s = seed
    out = []
    for _ in range(n):
        s = (s * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(TOKEN_LO + s % (TOKEN_HI - TOKEN_LO))
    return out


def run_group(binary: str, a: str, b: str, toks: list[int], threads: int = 4):
    cmd = [binary, a, b] + [str(t) for t in toks]
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                       env=env, timeout=3600)
    if p.returncode != 0:
        return None, (p.stderr or "")[:300]
    m = re.search(r"argmax agreement\s*=\s*(\d+)/(\d+)\s*\(([\d.]+)%\)", p.stdout)
    t = re.search(r"top-10 overlap >=7\s*=\s*(\d+)/(\d+)\s*\(([\d.]+)%\)", p.stdout)
    k = re.search(r"mean KL\(A\|\|B\)\s*=\s*([\d.eE+-]+) nats", p.stdout)
    if not m:
        return None, "输出里找不到 argmax agreement"
    return dict(
        same=int(m.group(1)), n=int(m.group(2)), pct=float(m.group(3)),
        top10_pct=float(t.group(3)) if t else None,
        kl=float(k.group(1)) if k else None,
    ), None


def main() -> int:
    ap = argparse.ArgumentParser(description="大样本 argmax 一致率（带置信区间）")
    ap.add_argument("--a", required=True, help="基准模型（精度更高的一侧）")
    ap.add_argument("--b", required=True, help="对照模型")
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "compare_models.exe"))
    ap.add_argument("--groups", type=int, default=5)
    ap.add_argument("--per-group", type=int, default=64)
    ap.add_argument("--tokens", type=int, nargs="*", default=None,
                    help="指定 token 序列（给定则忽略 --groups/--per-group）")
    args = ap.parse_args()

    if not os.path.exists(args.bin):
        print(f"找不到 {args.bin}（先构建 tools/compare_models.cpp）", file=sys.stderr)
        return 1
    for p in (args.a, args.b):
        if not os.path.exists(p):
            print(f"找不到模型 {p}", file=sys.stderr)
            return 1

    rows = []
    if args.tokens:
        r, err = run_group(args.bin, args.a, args.b, args.tokens)
        if r is None:
            print(f"失败: {err}", file=sys.stderr)
            return 1
        rows.append(r)
        print(f"  单组 n={r['n']}: argmax {r['same']}/{r['n']} = {r['pct']}%")
    else:
        print(f"A = {args.a}")
        print(f"B = {args.b}")
        print(f"{args.groups} 组 x {args.per_group} 位置 = "
              f"{args.groups * args.per_group} 个位置\n")
        for g in range(args.groups):
            toks = gen_tokens(1000 + g * 7919, args.per_group)
            r, err = run_group(args.bin, args.a, args.b, toks)
            if r is None:
                print(f"  组 {g}: 失败 {err}")
                continue
            rows.append(r)
            extra = ""
            if r["top10_pct"] is not None:
                extra += f"  top10>={7} {r['top10_pct']:.1f}%"
            if r["kl"] is not None:
                extra += f"  KL {r['kl']:.4f}"
            print(f"  组 {g}: argmax {r['same']}/{r['n']} = {r['pct']:.1f}%{extra}")

    if not rows:
        print("没有任何成功测量。", file=sys.stderr)
        return 1

    same = sum(r["same"] for r in rows)
    n = sum(r["n"] for r in rows)
    p_hat = same / n
    se = math.sqrt(p_hat * (1 - p_hat) / n)
    lo, hi = 100 * (p_hat - 1.96 * se), 100 * (p_hat + 1.96 * se)

    print()
    print("=== 合计 ===")
    print(f"  样本量           {n} 个位置")
    print(f"  argmax 一致      {same}/{n} = {100*p_hat:.1f}%")
    print(f"  标准误           {100*se:.1f}%")
    print(f"  95% 置信区间     [{lo:.1f}%, {hi:.1f}%]")
    if len(rows) > 1:
        pcts = [r["pct"] for r in rows]
        print(f"  组间范围         [{min(pcts):.1f}%, {max(pcts):.1f}%]"
              f"  （说明点估计有多不稳）")
    if any(r["top10_pct"] is not None for r in rows):
        v = [r["top10_pct"] for r in rows if r["top10_pct"] is not None]
        print(f"  平均 top-10 重叠 {sum(v)/len(v):.1f}%")
    if any(r["kl"] is not None for r in rows):
        v = [r["kl"] for r in rows if r["kl"] is not None]
        print(f"  平均 KL          {sum(v)/len(v):.4f} nats")

    print()
    print("  提醒：n < 100 时区间宽度超过 ±10 个百分点，")
    print("        这时报具体百分比是把点估计当真值 —— 本项目栽过（§9.21 的 7/10）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
