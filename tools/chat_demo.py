#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
真实文本端到端验证：.omniex + 真 tokenizer + C++ 引擎，看模型到底会不会说话。

做的是标准 Qwen2.5 chat 模板：

    <|im_start|>system
    You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
    <|im_start|>user
    {问题}<|im_end|>
    <|im_start|>assistant

然后用 tools/omni_cli gen 让 C++ 引擎续写，再用 tokenizer 解回文本。

    python tools/chat_demo.py --model models/qwen2.5-0.5b-int4.omniex \
        --tokenizer ../qwen05/tokenizer.json --prompt "用一句话解释什么是 mmap" \
        --max-tokens 24 --temperature 0.0
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bpe import BPETokenizer  # noqa: E402

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def build_prompt(question: str) -> str:
    return ("<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
            "<|im_start|>user\n" + question + "<|im_end|>\n"
            "<|im_start|>assistant\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--cli", default=str(Path(__file__).resolve().parent.parent / "build" / "omni_cli"))
    ap.add_argument("--prompt", default="用一句话解释什么是 mmap")
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    tk = BPETokenizer.from_file(args.tokenizer)
    text = build_prompt(args.prompt)
    ids = tk.encode(text)
    print("[1] prompt tokens: %d  %s..." % (len(ids), ids[:8]))

    csv = ",".join(str(i) for i in ids)
    out = subprocess.run([args.cli, "gen", args.model, csv, str(args.max_tokens),
                          str(args.temperature)], capture_output=True, text=True, timeout=1800)
    if out.returncode != 0:
        print("gen failed:", out.stderr[:400])
        return 1
    # 只认 "IDS <n>" 这一行，后面紧跟 id 列表（stdout 里可能还混着别的诊断）
    lines = [l for l in out.stdout.splitlines() if l.strip()]
    idx = next((i for i, l in enumerate(lines) if l.startswith("IDS ")), None)
    gen_ids = [int(x) for x in lines[idx + 1].split()] if idx is not None and idx + 1 < len(lines) else []
    print("[2] %s" % (out.stderr.strip() or "generated %d tokens" % len(gen_ids)))

    reply = tk.decode(gen_ids)
    print("[3] 回答:")
    print("    " + reply.replace("\n", "\n    "))
    if not reply.strip():
        print("!! 空输出：可能是 tokenizer 与模型词表不匹配")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
