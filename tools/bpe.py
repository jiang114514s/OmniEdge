#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纯 Python 的 byte-level BPE（读 HF tokenizer.json），零第三方依赖。

用途：在没有 Android、也没有 transformers 的机器上，把"真实模型能不能用"这件事验证掉。
与 Kotlin 侧 (android_app/.../Tokenizer.kt) 是同一套算法，用于交叉验证分词结果。

    from bpe import BPETokenizer
    tk = BPETokenizer.from_file("tokenizer.json")
    ids = tk.encode("你好，世界")
    print(tk.decode(ids))
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional


def _byte_to_char() -> Dict[int, str]:
    """GPT-2 的 byte->unicode 映射：可打印字节保持原样，其余映射到 256+n。"""
    bs = list(range(ord("!"), ord("~") + 1)) + \
         list(range(ord("¡"), ord("¬") + 1)) + \
         list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class BPETokenizer:
    # GPT-2 的预分词正则原本用 \p{L}/\p{N}（Python 的 re 不支持），
    # 这里用等价写法：[^\W\d_] = 字母，\d = 数字，[^\s\w] = 标点。
    SPLIT = re.compile(
        r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+",
        re.UNICODE,
    )

    def __init__(self, vocab: Dict[str, int], merges: List[str],
                 special: Optional[Dict[str, int]] = None):
        self.vocab = vocab
        self.id_to_token = {v: k for k, v in vocab.items()}
        self.special = special or {}
        self.ranks: Dict[tuple, int] = {}
        for i, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) == 2:
                self.ranks[(parts[0], parts[1])] = i
        self.b2c = _byte_to_char()
        self.c2b = {c: b for b, c in self.b2c.items()}

    @classmethod
    def from_file(cls, path: str) -> "BPETokenizer":
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
        model = obj["model"]
        vocab = dict(model["vocab"])
        merges = model.get("merges", [])
        if merges and isinstance(merges[0], list):          # 新格式是 [a, b] 对
            merges = ["%s %s" % (a, b) for a, b in merges]
        special = {}
        for t in obj.get("added_tokens", []):
            special[t["content"]] = t["id"]
            vocab.setdefault(t["content"], t["id"])
        return cls(vocab, merges, special)

    # ---------------- encode ----------------
    def _bpe(self, token: str) -> List[str]:
        parts = list(token)
        if len(parts) <= 1:
            return parts
        while True:
            best, best_idx = None, -1
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, best_idx = r, i
            if best_idx < 0:
                return parts
            parts[best_idx:best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]

    def encode(self, text: str, add_special: bool = False) -> List[int]:
        ids: List[int] = []
        # 先把 special token 切出来
        pattern = "|".join(re.escape(s) for s in sorted(self.special, key=len, reverse=True)) if self.special else None
        if pattern:
            for piece in re.split("(" + pattern + ")", text):
                if not piece:
                    continue
                if piece in self.special:
                    ids.append(self.special[piece])
                    continue
                ids.extend(self._encode_plain(piece))
        else:
            ids.extend(self._encode_plain(text))
        return ids

    def _encode_plain(self, text: str) -> List[int]:
        out: List[int] = []
        for chunk in self.SPLIT.findall(text):
            mapped = "".join(self.b2c[b] for b in chunk.encode("utf-8"))
            for sym in self._bpe(mapped):
                tid = self.vocab.get(sym)
                if tid is not None:
                    out.append(tid)
        return out

    # ---------------- decode ----------------
    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        buf = bytearray()
        for i in ids:
            tok = self.id_to_token.get(i)
            if tok is None:
                continue
            if skip_special and tok in self.special:
                continue
            for ch in tok:
                b = self.c2b.get(ch)
                if b is not None:
                    buf.append(b)
        return buf.decode("utf-8", errors="replace")


if __name__ == "__main__":
    import sys
    tk = BPETokenizer.from_file(sys.argv[1])
    text = sys.argv[2] if len(sys.argv) > 2 else "你好，世界"
    ids = tk.encode(text)
    print("ids:", ids)
    print("roundtrip:", tk.decode(ids))
