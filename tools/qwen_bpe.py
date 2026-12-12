#!/usr/bin/env python3
"""Qwen2/2.5 的字节级 BPE + ChatML 模板（独立实现，用于验证引擎语义）。

存在理由：
  这台机器上没有可用的 `transformers`（huggingface_hub 版本冲突），
  装着的 `tokenizers` 1.0.0-rc.5 是个残 API（连 encode 都没有）。
  但判断"手机上答非所问"到底是分词错还是权重错，必须能自己把中文编码成正确 id、
  再把引擎吐出来的 id 解码成人话。所以按 GPT-2/Qwen2 的公开算法实现一遍。

自检标准（不靠感觉，跑 --selftest）：
  * decode(encode(x)) == x  对 ASCII / 中文 / emoji 都成立
  * <|im_start|> = 151644、<|im_end|> = 151645  —— Qwen2/2.5 公开常量

典型用法：
  # 1. 把一句话编码成引擎能吃的 id 列表
  python tools/qwen_bpe.py --tokenizer tokenizer.json encode "你是谁"

  # 2. 套上 ChatML 模板再编码（**指令模型的正确用法**）
  python tools/qwen_bpe.py --tokenizer tokenizer.json chat "你是谁"

  # 3. 把引擎输出解码
  python tools/qwen_bpe.py --tokenizer tokenizer.json decode 104198,102661

  # 4. 直接跑一句（内部调用 omni_cli，输出人话）
  python tools/qwen_bpe.py --tokenizer tokenizer.json --cli build/omni_cli.exe \
      --model m.omniex ask "你是谁"
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from functools import lru_cache

try:
    import regex as re  # 标准库 re 不支持 \p{L}，Qwen 的切分正则用了它
except ImportError:  # pragma: no cover
    import re  # type: ignore

IM_START_ID_EXPECT = 151644
IM_END_ID_EXPECT = 151645
DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 的 byte -> unicode 表（Qwen2 沿用同一张）。"""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_ENCODER = bytes_to_unicode()
BYTE_DECODER = {v: k for k, v in BYTE_ENCODER.items()}


def chat_prompt(user: str, system: str = DEFAULT_SYSTEM, history: list[tuple[str, str]] | None = None) -> str:
    """按 HuggingFace 的 Qwen2.5 chat_template 拼 prompt。"""
    sb = []
    if system:
        sb.append(f"<|im_start|>system\n{system}<|im_end|>\n")
    for role, content in (history or []):
        sb.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    sb.append(f"<|im_start|>user\n{user}<|im_end|>\n")
    sb.append("<|im_start|>assistant\n")
    return "".join(sb)


LLAMA3_SYSTEM = "You are a helpful assistant."


def llama3_prompt(user: str, system: str = LLAMA3_SYSTEM,
                  history: list[tuple[str, str]] | None = None) -> str:
    """Llama-3.x 的 prompt，照抄官方 chat_template 的结构。

    与 ChatTemplate.kt 的 buildLlama3 逐字节对齐：BOS + system（含日期两行）
    + 每轮 <|start_header_id|>role<|end_header_id|>\\n\\n内容<|eot_id|> + assistant 头。
    桌面端用这个函数跑通，App 里那段 Kotlin 才算被验证过（两边拼出来必须是同一串）。
    """
    sb = ["<|begin_of_text|>"]
    if system:
        today = __import__("datetime").date.today().strftime("%d %b %Y")
        sb.append("<|start_header_id|>system<|end_header_id|>\n\n")
        sb.append("Cutting Knowledge Date: December 2023\n")
        sb.append(f"Today Date: {today}\n\n")
        sb.append(system)
        sb.append("<|eot_id|>")
    for role, content in (history or []):
        sb.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>")
    sb.append(f"<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>")
    sb.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    return "".join(sb)


TEMPLATES = {"chatml": chat_prompt, "llama3": llama3_prompt}


class QwenBPE:
    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            self.cfg = json.load(f)
        model = self.cfg["model"]
        self.vocab: dict[str, int] = model["vocab"]
        self.ranks: dict[tuple[str, str], int] = {}
        for i, m in enumerate(model.get("merges", [])):
            a, b = (m.split(" ", 1) if isinstance(m, str) else (m[0], m[1]))
            self.ranks[(a, b)] = i
        self.added: dict[str, int] = {}
        for t in self.cfg.get("added_tokens", []):
            self.added[t["content"]] = t["id"]
            self.vocab.setdefault(t["content"], t["id"])
        self.id_to_token = {v: k for k, v in self.vocab.items()}
        self.pat = self._pattern()

    def _pattern(self) -> str:
        def dig(node):
            if isinstance(node, dict):
                if isinstance(node.get("pattern"), dict) and node["pattern"].get("Regex"):
                    return node["pattern"]["Regex"]
                for v in node.values():
                    r = dig(v)
                    if r:
                        return r
            elif isinstance(node, list):
                for v in node:
                    r = dig(v)
                    if r:
                        return r
            return None
        return dig(self.cfg.get("pre_tokenizer")) or dig(self.cfg.get("normalizer")) or r"[\s\S]"

    @lru_cache(maxsize=8192)
    def _bpe_piece(self, token: str) -> tuple[str, ...]:
        parts = list(token)
        if len(parts) <= 1:
            return tuple(parts)
        while True:
            best_rank, best_idx = None, None
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_idx = r, i
            if best_idx is None:
                return tuple(parts)
            parts[best_idx:best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]

    def encode(self, text: str, *, allow_special: bool = True) -> list[int]:
        pieces: list[tuple[str, bool]] = []
        if allow_special and self.added:
            keys = sorted(self.added, key=len, reverse=True)
            pos = 0
            for m in re.finditer("|".join(re.escape(k) for k in keys), text):
                if m.start() > pos:
                    pieces.append((text[pos:m.start()], False))
                pieces.append((m.group(0), True))
                pos = m.end()
            if pos < len(text):
                pieces.append((text[pos:], False))
        else:
            pieces = [(text, False)]

        ids: list[int] = []
        for chunk, is_special in pieces:
            if is_special:
                ids.append(self.added[chunk])
                continue
            for m in re.finditer(self.pat, chunk):
                seg = m.group(0)
                if not seg:
                    continue
                mapped = "".join(BYTE_ENCODER[b] for b in seg.encode("utf-8"))
                for piece in self._bpe_piece(mapped):
                    ids.append(self.vocab[piece])
        return ids

    def decode(self, ids: list[int]) -> str:
        out, buf = [], []
        for i in ids:
            tok = self.id_to_token.get(i)
            if tok is None:
                continue
            if tok in self.added:
                if buf:
                    out.append(bytes(buf).decode("utf-8", "replace"))
                    buf = []
                out.append(tok)
            else:
                for ch in tok:
                    b = BYTE_DECODER.get(ch)
                    if b is not None:
                        buf.append(b)
        if buf:
            out.append(bytes(buf).decode("utf-8", "replace"))
        return "".join(out)


def selftest(tok: QwenBPE) -> int:
    print(f"vocab={len(tok.vocab)} merges={len(tok.ranks)} added={len(tok.added)}")
    bad = 0
    for s in ["hello world", "你是谁", "你好，世界！", "I love 中文 123", "🙂 emoji", "mmap 是什么"]:
        ids = tok.encode(s)
        back = tok.decode(ids)
        ok = back == s
        bad += 0 if ok else 1
        print(f"  {'[OK ]' if ok else '[BAD]'} {s!r} -> {ids} -> {back!r}")

    # 控制 token 的 id 按词表实测，不写死：不同家族完全不同
    # （Qwen2.5 的 <|im_end|> 是 151645，Llama-3 的 <|eot_id|> 是 128009）。
    for name in ("<|im_start|>", "<|im_end|>", "<|start_header_id|>", "<|eot_id|>",
                 "<|begin_of_text|>", "<|end_of_text|>"):
        got = tok.vocab.get(name)
        if got is None:
            print(f"  [ -- ] {name} 不在词表（这个家族没有它）")
        else:
            single = tok.encode(name) == [got]
            bad += 0 if single else 1
            print(f"  {'[OK ]' if single else '[BAD]'} {name} = {got}"
                  f"{'' if single else '（但 encode 结果不是单 token！）'}")
    return 0 if bad == 0 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Qwen2 字节级 BPE + ChatML 模板")
    ap.add_argument("--tokenizer", required=True, help="HuggingFace tokenizer.json")
    ap.add_argument("--cli", default="", help="omni_cli 路径（ask 子命令需要）")
    ap.add_argument("--model", default="", help=".omniex 路径（ask 子命令需要）")
    ap.add_argument("--template", default="chatml", choices=sorted(TEMPLATES.keys()),
                    help="对话模板：chatml（Qwen 系）/ llama3（Llama-3.x）")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("cmd", choices=["selftest", "encode", "chat", "decode", "ask", "prompt"])
    ap.add_argument("text", nargs="?", default="")
    args = ap.parse_args(argv)

    tok = QwenBPE(args.tokenizer)
    mk = TEMPLATES[args.template]
    if args.cmd == "selftest":
        return selftest(tok)

    if args.cmd == "encode":
        print(",".join(map(str, tok.encode(args.text))))
        return 0

    if args.cmd == "prompt":
        # 打印模板原文（肉眼比对 App 拼出来的是不是同一串）
        print(mk(args.text))
        return 0

    if args.cmd == "chat":
        print(",".join(map(str, tok.encode(mk(args.text)))))
        return 0

    if args.cmd == "decode":
        ids = [int(x) for x in args.text.replace(" ", ",").split(",") if x.strip()]
        print(tok.decode(ids))
        return 0

    # ask：编码 -> 调 omni_cli gen -> 解码
    if not (args.cli and args.model):
        print("ask 需要 --cli 和 --model", file=sys.stderr)
        return 2
    ids = tok.encode(mk(args.text))
    csv = ",".join(map(str, ids))
    proc = subprocess.run([args.cli, "gen", args.model, csv, str(args.max_tokens), str(args.temp)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    out_ids: list[int] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line or line.startswith("IDS") or not line[0].isdigit():
            continue
        out_ids = [int(x) for x in line.split()]
        break
    print(tok.decode(out_ids))
    return 0


if __name__ == "__main__":
    sys.exit(main())
