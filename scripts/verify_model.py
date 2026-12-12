"""一条命令判定"这个模型会不会说梦话"。

动机
----
模型能加载、能跑、不崩，不代表它答得对。困惑度（perplexity）是唯一一个
**不需要人工看输出**就能判定的量：它对"权重被解错/分词切错/模板套错"极其敏感，
而对"文风好不好"不敏感。所以用它当门槛。

阈值来自实测（同一台机器、同一份引擎二进制）：
    Qwen2.5-0.5B-Instruct Q4_0    simple 11.90   prose 90.32   → 真机答对，可用
    Llama-3.2-1B-Instruct  Q4_0   simple 51.12   prose 540.78  → 能跑但会答非所问
因此 simple 文本上：<=20 PASS，<=40 WARN，>40 FAIL。

用法
----
    python scripts/verify_model.py MODEL.omniex TOKENIZER.json
    python scripts/verify_model.py MODEL.omniex TOKENIZER.json --exe build/ci_cpp/eval_ppl.exe
    python scripts/verify_model.py MODEL.omniex TOKENIZER.json --text "自定义文本"

为什么不用 omni_cli run "文本"
------------------------------
CLI 内嵌编码器没有 BPE 合并表（merges 不在 .omniex 里），会把文本切成"每字节一个
token"。本脚本用 tokenizer.json 的 merges 编码，再走 id 路径（eval_ppl），
所以量到的是模型真实表现。

关于"整数网格"自检的教训
------------------------
不要用 `y/d ∈ ℤ` 去验 K 系列的反量化：被丢掉的位解出来是 0，而 0 是整数，
这种自检对"位被丢弃"完全无效。要验这一类错误，必须拿同一份权重的另一种量化
当真值做交叉比对（见 CHANGELOG dev.50 §1）。
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tools"))

SIMPLE = ("It was a sunny day. The cat sat on the mat. The dog ran in the park. "
          "She said hello to her friend. They walked home together.")
PROSE = ("The key to inference on a phone is not to push more arithmetic through the chip, "
         "but to keep every tensor as close as possible to the place where it is actually used. "
         "When the weights stay resident and the key-value cache stops moving back and forth, "
         "the gaps between operators fill up with work instead of stalls.")


def find_exe(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            sys.exit("找不到 eval_ppl：%s" % p)
        return p
    for cand in (ROOT / "build" / "ci_cpp" / "eval_ppl.exe",
                 ROOT / "build" / "eval_ppl.exe",
                 ROOT / "build" / "ci_cpp" / "eval_ppl",
                 ROOT / "build" / "eval_ppl"):
        if cand.is_file():
            return cand
    sys.exit("找不到 eval_ppl，先跑 scripts/ci_cpp.py，或用 --exe 指定")


def measure(exe: Path, model: Path, ids: list[int]) -> tuple[float, int]:
    cmd = [str(exe), str(model), "4"] + [str(i) for i in ids]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    out = (r.stdout or "") + (r.stderr or "")
    m = re.search(r"perplexity\s*=\s*([0-9.]+)", out)
    if not m:
        sys.exit("eval_ppl 没有输出 perplexity，原始输出：\n%s" % out[-800:])
    n = re.search(r"tokens\s*=\s*(\d+)", out)
    return float(m.group(1)), int(n.group(1)) if n else 0


def verdict(ppl: float) -> tuple[str, str]:
    if ppl <= 20.0:
        return "PASS", "输出正常"
    if ppl <= 40.0:
        return "WARN", "可以跑，但已经比正常模型差一截，长回答容易跑题"
    return "FAIL", "这个模型会答非所问（权重被解错/分词切错/模板套错，或架构尚未适配）"


def main() -> int:
    ap = argparse.ArgumentParser(description="用困惑度判定 .omniex 的输出质量")
    ap.add_argument("model", help=".omniex 模型文件")
    ap.add_argument("tokenizer", help="与模型配套的 tokenizer.json")
    ap.add_argument("--exe", default=None, help="eval_ppl 可执行文件路径")
    ap.add_argument("--text", default=None, help="自定义评测文本（默认跑内置的两段）")
    ap.add_argument("--json", action="store_true", help="输出 JSON（给 CI 用）")
    args = ap.parse_args()

    from qwen_bpe import QwenBPE  # noqa: E402

    model = Path(args.model)
    if not model.is_file():
        sys.exit("找不到模型：%s" % model)
    exe = find_exe(args.exe)
    tok = QwenBPE(str(args.tokenizer))

    cases = [("simple", args.text if args.text else SIMPLE)]
    if not args.text:
        cases.append(("prose", PROSE))

    rows = []
    simple_ppl = None
    for name, text in cases:
        ids = tok.encode(text)
        ppl, n = measure(exe, model, ids)
        if name == "simple":
            # 只有 simple 文本参与判定：它全是高频词与常见句式，正常模型必然低于 20。
            # prose 段是技术英文长句，0.5B 级模型本来就在 90 附近（实测 Qwen2.5-0.5B = 90.32），
            # 拿它当门槛会把好模型误判成 FAIL —— 所以 prose 只作参考打印。
            tag, why = verdict(ppl)
            simple_ppl = ppl
        else:
            tag, why = "参考", "不参与判定（技术英文长句，小模型天然偏高）"
        rows.append({"case": name, "tokens": n, "ppl": round(ppl, 2), "verdict": tag, "why": why})
        print("%-7s tokens=%-4d perplexity=%10.2f   %-4s %s" % (name, n, ppl, tag, why))

    tag, why = verdict(simple_ppl)
    print("")
    print("结论：%s（simple 段 %.2f）—— %s" % (tag, simple_ppl, why))
    if args.json:
        import json
        print(json.dumps({"model": str(model), "rows": rows, "verdict": tag}, ensure_ascii=False))
    return 0 if tag != "FAIL" else 2


if __name__ == "__main__":
    sys.exit(main())
