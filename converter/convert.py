#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OmniEdge 模型转换器：HuggingFace (safetensors) -> .omniex (INT4/INT8 混合精度)

设计要点
--------
1. 三种后端：
   - reference : 纯 numpy 量化，零外部依赖，**任何机器都能跑**（默认）
   - llama.cpp : 调 llama.cpp 的 convert_hf_to_gguf.py + llama-quantize 得到 GGUF，
                 再把 GGUF 里已经量化好的 block 原样搬进 .omniex（不做二次量化，
                 避免“量化两次”的精度损失）。需要本地有 llama.cpp checkout。
   - mnn       : 调 MNNConvert 生成 .mnn 作为对照产物，.omniex 仍由 reference 生成。
2. 精度策略（per-role）：
   attn/ffn  -> q4_0 (32 权重 / 18 字节)
   embed/lm_head -> q8_0 (32 权重 / 34 字节)，对质量最敏感的两块不省
   norm      -> f32
3. 输出严格遵循 converter/OMNIEX_SPEC.md（v1）。

在本地运行
----------
# 最小验证（不需要下载模型）：见 tests/make_tiny_model.py
python converter/convert.py --model ./tests/tiny_qwen --out ./models/tiny.omniex --backend reference

# 真实模型
python converter/convert.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --out ./models/qwen2.5-0.5b-int4.omniex \
    --qtype q4_0 --embed-dtype q8_0 --backend auto

# llama.cpp 后端（要求 $LLAMA_CPP_DIR 指向 clone 下来的仓库）
python converter/convert.py --model ./Qwen2.5-0.5B-Instruct \
    --out ./models/qwen2.5-0.5b-int4.omniex --backend llama.cpp \
    --llama-cpp-dir ./llama.cpp
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------- 常量

MAGIC = b"OMNIEX\x00\x01"
HEADER_SIZE = 256
ENTRY_SIZE = 64
ALIGN = 64

DT_F32, DT_F16, DT_Q4_0, DT_Q8_0 = 0, 1, 2, 3
DTYPE_NAME = {DT_F32: "f32", DT_F16: "f16", DT_Q4_0: "q4_0", DT_Q8_0: "q8_0"}

Q4_0_BLOCK, Q4_0_BYTES = 32, 18
Q8_0_BLOCK, Q8_0_BYTES = 32, 34

ROLE = {
    "unknown": 0, "embed": 1, "lm_head": 2, "attn_q": 3, "attn_k": 4, "attn_v": 5,
    "attn_o": 6, "attn_norm": 7, "ffn_norm": 8, "ffn_gate": 9, "ffn_up": 10,
    "ffn_down": 11, "output_norm": 12,
}

ARCH_ID = {"qwen2": 1, "llama": 2, "custom": 3}

# Qwen2 / Llama 的 HF 张量名 -> OmniEdge 名字 + role
QWEN2_MAP = [
    ("model.embed_tokens.weight", "tok_embeddings.weight", "embed"),
    ("model.norm.weight", "output_norm.weight", "output_norm"),
    ("lm_head.weight", "output.weight", "lm_head"),
]
LAYER_MAP = [
    # Qwen2 的 q/k/v 投影是带 bias 的（config 里没有 attention_bias 字段，但权重里有）。
    # 早先漏掉 bias，模型照样能跑、logits 也"看起来正常"，但整句输出是乱码 —— 真实文本验证才抓得到。
    ("self_attn.q_proj.bias", "attn_q.bias", "attn_q"),
    ("self_attn.k_proj.bias", "attn_k.bias", "attn_k"),
    ("self_attn.v_proj.bias", "attn_v.bias", "attn_v"),
    ("self_attn.q_proj.weight", "attn_q.weight", "attn_q"),
    ("self_attn.k_proj.weight", "attn_k.weight", "attn_k"),
    ("self_attn.v_proj.weight", "attn_v.weight", "attn_v"),
    ("self_attn.o_proj.weight", "attn_o.weight", "attn_o"),
    ("input_layernorm.weight", "attn_norm.weight", "attn_norm"),
    ("post_attention_layernorm.weight", "ffn_norm.weight", "ffn_norm"),
    ("mlp.gate_proj.weight", "ffn_gate.weight", "ffn_gate"),
    ("mlp.up_proj.weight", "ffn_up.weight", "ffn_up"),
    ("mlp.down_proj.weight", "ffn_down.weight", "ffn_down"),
]


def log(msg: str) -> None:
    print("[convert] " + msg, flush=True)


# ---------------------------------------------------------------- 量化内核
# 注意：这三个函数是 .omniex 数值语义的“参考实现”。
# C++ 侧 core_engine/src/omni_ops.cpp 与 Python 侧 desktop_train/train_omni.py
# 必须与之逐位一致（core_engine/tests/test_forward.cpp + tests/run_all.py 会验证）。

Q4_DT = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
Q8_DT = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])


def quantize_q4_0(w: np.ndarray) -> bytes:
    """float32 [n] -> Q4_0 bytes；n 必须是 32 的倍数。"""
    w = np.ascontiguousarray(w, dtype=np.float32)
    if w.size % Q4_0_BLOCK != 0:
        raise ValueError("Q4_0 需要元素数为 32 的倍数，实际 %d" % w.size)
    blocks = w.reshape(-1, Q4_0_BLOCK)
    amax = np.abs(blocks).max(axis=1)
    amax = np.maximum(amax, np.float32(1e-8))
    d = (-amax / np.float32(8.0)).astype(np.float32)          # llama.cpp: d = max / -8
    q = np.rint(blocks / d[:, None]).astype(np.int16)
    q = np.clip(q, -8, 7)
    qu = (q + 8).astype(np.uint8)                              # -> [0, 15]
    packed = (qu[:, :16] | (qu[:, 16:] << 4)).astype(np.uint8)  # 低半字节 = i, 高 = i+16
    out = np.zeros(blocks.shape[0], dtype=Q4_DT)
    out["d"] = d.astype(np.float16)
    out["qs"] = packed
    return out.tobytes()


def dequantize_q4_0(buf: bytes, n_elem: int) -> np.ndarray:
    blocks = np.frombuffer(buf, dtype=Q4_DT)
    d = blocks["d"].astype(np.float32)
    qs = blocks["qs"].astype(np.int16)
    lo = (qs & 0x0F) - 8
    hi = ((qs >> 4) & 0x0F) - 8
    vals = np.concatenate([lo, hi], axis=1).astype(np.float32) * d[:, None]
    return vals.reshape(-1)[:n_elem]


def quantize_q8_0(w: np.ndarray) -> bytes:
    w = np.ascontiguousarray(w, dtype=np.float32)
    if w.size % Q8_0_BLOCK != 0:
        raise ValueError("Q8_0 需要元素数为 32 的倍数，实际 %d" % w.size)
    blocks = w.reshape(-1, Q8_0_BLOCK)
    amax = np.abs(blocks).max(axis=1)
    amax = np.maximum(amax, np.float32(1e-8))
    d = (amax / np.float32(127.0)).astype(np.float32)
    q = np.clip(np.rint(blocks / d[:, None]), -127, 127).astype(np.int8)
    out = np.zeros(blocks.shape[0], dtype=Q8_DT)
    out["d"] = d.astype(np.float16)
    out["qs"] = q
    return out.tobytes()


def dequantize_q8_0(buf: bytes, n_elem: int) -> np.ndarray:
    blocks = np.frombuffer(buf, dtype=Q8_DT)
    d = blocks["d"].astype(np.float32)
    return (blocks["qs"].astype(np.float32) * d[:, None]).reshape(-1)[:n_elem]


def pad_to_multiple(w: np.ndarray, k: int = 32) -> Tuple[np.ndarray, int]:
    """Qwen 的 vocab 行数 / hidden 不一定是 32 的倍数，量化前补齐（逻辑元素数不变）。"""
    flat = np.ascontiguousarray(w, dtype=np.float32).reshape(-1)
    rem = flat.size % k
    if rem == 0:
        return flat, 0
    return np.concatenate([flat, np.zeros(k - rem, dtype=np.float32)]), k - rem


# ---------------------------------------------------------------- 数据模型

@dataclass
class TensorEntry:
    name: str
    dtype: int
    role: int
    n_elem: int
    offset: int = 0
    nbytes: int = 0
    group_size: int = 0

    def pack(self) -> bytes:
        raw = self.name.encode("utf-8")[:27]
        return struct.pack(
            "<28sIIQQQHH",
            raw, self.dtype, self.role, self.n_elem,
            self.offset, self.nbytes, self.group_size, 0,
        )


@dataclass
class ModelConfig:
    hidden: int
    n_layer: int
    n_head: int
    n_kv_head: int
    head_dim: int
    vocab_size: int
    rope_theta: float
    arch: str
    tie_word_embeddings: bool


def load_config(model_dir: Path) -> ModelConfig:
    raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    hidden = int(raw.get("hidden_size", 896))
    n_head = int(raw.get("num_attention_heads", 14))
    return ModelConfig(
        hidden=hidden,
        n_layer=int(raw.get("num_hidden_layers", 24)),
        n_head=n_head,
        n_kv_head=int(raw.get("num_key_value_heads", n_head)),
        head_dim=int(raw.get("head_dim", hidden // max(n_head, 1))),
        vocab_size=int(raw.get("vocab_size", 151936)),
        rope_theta=float(raw.get("rope_theta", 1000000.0)),
        arch=str(raw.get("model_type", "qwen2")),
        tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
    )


# ---------------------------------------------------------------- HF 读取

class _RawSafeTensors:
    """不依赖 safetensors 包的最小读取实现（纯 numpy，mmap 零拷贝）。

    格式：u64 header_len + JSON header {tensor: {dtype, shape, data_offsets}} + 原始 buffer。
    支持的 dtype：F32 / F16 / BF16（BF16 用 uint16 左移 16 位转 float32）。
    """

    NP = {"F32": "<f4", "F16": "<f2", "BF16": None, "I64": "<i8", "I32": "<i4", "U8": "u1"}

    def __init__(self, path: Path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n).decode("utf-8"))
        self.base = 8 + n

    def keys(self) -> List[str]:
        return [k for k in self.header if k != "__metadata__"]

    def get(self, name: str) -> np.ndarray:
        info = self.header[name]
        dt = info["dtype"]
        begin, end = info["data_offsets"]
        shape = tuple(int(x) for x in info["shape"])
        raw = np.memmap(self.path, dtype=np.uint8, mode="r",
                        offset=self.base + begin, shape=(end - begin,))
        if dt == "BF16":
            u16 = raw.view("<u2").astype(np.uint32)
            return (u16 << 16).view("<f4").reshape(shape)
        arr = raw.view(self.NP[dt])
        return np.array(arr).reshape(shape)


def _to_float32(arr) -> np.ndarray:
    """把各种 safetensors dtype 统一成 float32。

    坑：safetensors 0.9 会把 bfloat16 原样返回，而 numpy 不认识 bf16，
    直接 astype(np.float32) 会抛 "data type 'bfloat16' not understood"。
    bf16 就是 fp32 的高 16 位，所以左移 16 位再按 fp32 解释即可。
    """
    if str(getattr(arr, "dtype", "")) == "bfloat16":
        u = np.asarray(arr.view(np.uint16) if hasattr(arr, "view") else arr).astype(np.uint32)
        return (u << 16).view(np.float32)
    return np.asarray(arr, dtype=np.float32)


def iter_hf_tensors(model_dir: Path) -> Iterable[Tuple[str, np.ndarray]]:
    """按文件顺序读出所有权重，返回 (hf_name, float32 数组)。

    优先用 safetensors 包；装不上时用内置 _RawSafeTensors（纯 numpy，结果一致）。
    再没有就退回 *.bin（torch load）。大模型按张量流式读取，不会一次性吃掉 2 GB 内存。
    """
    shards = sorted(model_dir.glob("*.safetensors"))
    if shards:
        try:
            from safetensors import safe_open  # noqa: F401
            lib = True
        except Exception:
            lib = False
            log("未安装 safetensors 包，使用内置零依赖读取器（结果一致）")

        for shard in shards:
            if lib:
                # 真机踩坑：某些 safetensors 版本（如 0.9.0rc）遇到 bfloat16 会直接抛
                # "data type 'bfloat16' not understood" —— 于是"装了库反而比不装更糟"。
                # 这里先试一下，失败就整片退回内置读取器（它手工解 BF16，稳定）。
                try:
                    from safetensors import safe_open
                    with safe_open(str(shard), framework="np", device="cpu") as f:
                        names = list(f.keys())
                        for name in names:
                            yield name, _to_float32(f.get_tensor(name))
                    continue
                except TypeError as exc:
                    log("safetensors 读不了 bf16（%s），改用内置读取器：%s" % (exc, shard.name))
                except Exception as exc:                       # noqa: BLE001
                    log("safetensors 读取失败（%s），改用内置读取器：%s" % (exc, shard.name))
            reader = _RawSafeTensors(shard)
            for name in reader.keys():
                yield name, _to_float32(reader.get(name))
        return

    bins = sorted(model_dir.glob("pytorch_model*.bin"))
    if not bins:
        raise FileNotFoundError("在 %s 下找不到 *.safetensors 或 pytorch_model*.bin" % model_dir)
    import torch  # 只有老格式才需要
    for b in bins:
        state = torch.load(str(b), map_location="cpu", weights_only=True)
        for name, t in state.items():
            yield name, t.detach().float().numpy()


def resolve_model_dir(model: str) -> Path:
    cand = Path(model)
    if cand.is_dir() and (cand / "config.json").exists():
        return cand
    log("本地没有该目录，尝试从 HuggingFace 拉取（需要联网 + huggingface_hub）")
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model, allow_patterns=[
        "*.json", "*.safetensors", "*.txt", "*.model", "*.jinja",
    ]))


# ---------------------------------------------------------------- 量化调度

def pick_dtype(role: str, qtype: str, embed_dtype: str) -> int:
    """per-role 精度策略：norm 永远 f32；embed/lm_head 用 embed_dtype。"""
    if role in ("attn_norm", "ffn_norm", "output_norm"):
        return DT_F32
    if role in ("embed", "lm_head"):
        return {"q8_0": DT_Q8_0, "f16": DT_F16, "q4_0": DT_Q4_0}[embed_dtype]
    if qtype == "q8_0":
        return DT_Q8_0
    if qtype == "f16":
        return DT_F16
    return DT_Q4_0


def encode_tensor(arr: np.ndarray, dtype: int) -> Tuple[bytes, int]:
    """返回 (payload bytes, group_size)。"""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if dtype == DT_F32:
        return flat.astype("<f4").tobytes(), 0
    if dtype == DT_F16:
        pad, _ = pad_to_multiple(flat, 32)
        return pad.astype("<f2").tobytes(), 0
    if dtype == DT_Q4_0:
        pad, _ = pad_to_multiple(flat, Q4_0_BLOCK)
        return quantize_q4_0(pad), Q4_0_BLOCK
    if dtype == DT_Q8_0:
        pad, _ = pad_to_multiple(flat, Q8_0_BLOCK)
        return quantize_q8_0(pad), Q8_0_BLOCK
    raise ValueError("未知 dtype %r" % dtype)


# ---------------------------------------------------------------- 写文件

def write_omniex(
    out_path: Path,
    cfg: ModelConfig,
    items: List[Tuple[str, str, np.ndarray]],     # (omni_name, role, array)
    meta: dict,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # META 长度必须在写 payload 之前固定下来（否则目录偏移会被挤走）。
    # 技巧：先塞一个 64 字符的 sha256 占位符，回填时长度完全一致。
    meta["payload_sha256"] = "0" * 64
    meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    dir_offset = HEADER_SIZE + len(meta_bytes)
    data_offset = (dir_offset + ENTRY_SIZE * len(items) + ALIGN - 1) // ALIGN * ALIGN

    entries: List[TensorEntry] = []
    pos = data_offset
    digest = hashlib.sha256()
    tmp = out_path.with_suffix(out_path.suffix + ".part")

    with open(tmp, "wb") as f:
        f.seek(data_offset)
        for idx, (name, role, arr) in enumerate(items):
            # 1D 的 bias 一律 fp32：体积极小（每层 3×896 floats），但省掉它会让注意力整体偏移
            dtype = DT_F32 if name.endswith(".bias") else pick_dtype(
                role, meta["quant"]["default"], meta["quant"]["embed"])
            payload, gsize = encode_tensor(arr, dtype)
            entry = TensorEntry(
                name=name, dtype=dtype, role=ROLE[role],
                n_elem=int(arr.size), offset=pos, nbytes=len(payload), group_size=gsize,
            )
            f.write(payload)
            digest.update(payload)
            entries.append(entry)
            pos += len(payload)
            # 每张量 64 字节对齐，方便单张量 mmap
            pad = (-pos) % ALIGN
            if pad:
                f.write(b"\x00" * pad)
                pos += pad
            if idx % 24 == 0:
                log("  写入 %d/%d  %s (%s, %.1f MB)" % (
                    idx + 1, len(items), name, DTYPE_NAME[dtype], len(payload) / 1e6))

        meta["payload_sha256"] = digest.hexdigest()
        meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        assert HEADER_SIZE + len(meta_bytes) <= dir_offset, "META 变长会破坏目录偏移，请重跑"

        # 回填 HEADER
        head = bytearray(HEADER_SIZE)
        struct.pack_into("<8sIIII", head, 0, MAGIC, 1, 0b011, ARCH_ID.get(cfg.arch, 3),
                         cfg.n_layer)
        struct.pack_into("<IIII", head, 24, cfg.n_head, cfg.n_kv_head, cfg.head_dim, cfg.hidden)
        struct.pack_into("<II", head, 40, len(entries), 0)
        struct.pack_into("<QQQ", head, 48, len(meta_bytes), HEADER_SIZE, data_offset)
        struct.pack_into("<fI", head, 72, cfg.rope_theta, cfg.vocab_size)
        f.seek(0)
        f.write(bytes(head))
        f.seek(HEADER_SIZE)
        f.write(meta_bytes)
        f.seek(dir_offset)
        for e in entries:
            f.write(e.pack())
        f.flush()
        os.fsync(f.fileno())

    tmp.replace(out_path)
    log("完成：%s  (%.1f MB, %d 张量)" % (out_path, out_path.stat().st_size / 1e6, len(entries)))


# ---------------------------------------------------------------- llama.cpp 后端

def run_llama_cpp_backend(model_dir: Path, out_path: Path, llama_dir: Path,
                          qtype: str, cfg: ModelConfig, meta: dict) -> None:
    """走 GGUF 往返：HF -> GGUF(f16) -> quantize(Q4_0) -> 抽取已量化 block 写入 .omniex。

    这样做的价值：量化实现来自 llama.cpp（工业级、被验证过），我们只负责“搬容器”，
    不做二次量化，因此不会出现 quantize(dequantize(x)) 的精度损失。
    """
    script = llama_dir / "convert_hf_to_gguf.py"
    quant_bin = None
    for cand in ("llama-quantize", "quantize", "build/bin/llama-quantize"):
        path = llama_dir / cand
        if path.exists():
            quant_bin = path
            break
    if not script.exists() or quant_bin is None:
        raise SystemExit(
            "找不到 llama.cpp 工具链：需要 %s 与 llama-quantize 可执行文件。"
            "请 git clone https://github.com/ggerganov/llama.cpp && cmake -B build && cmake --build build -j"
            % script)

    with tempfile.TemporaryDirectory() as td:
        f16_gguf = Path(td) / "model-f16.gguf"
        q_gguf = Path(td) / "model-q4_0.gguf"
        log("llama.cpp: HF -> GGUF f16")
        subprocess.run([sys.executable, str(script), str(model_dir),
                        "--outfile", str(f16_gguf), "--outtype", "f16"], check=True)
        log("llama.cpp: GGUF f16 -> %s" % qtype.upper())
        subprocess.run([str(quant_bin), str(f16_gguf), str(q_gguf), qtype.upper()], check=True)
        log("llama.cpp: 抽取量化 block -> .omniex")
        import_gguf(q_gguf, out_path, cfg, meta)


def import_gguf(gguf_path: Path, out_path: Path, cfg: ModelConfig, meta: dict) -> None:
    """最小 GGUF 读取器：只解析 header / kv / tensor info，然后按 offset 取原始字节。

    支持 GGML type: 0=F32, 1=F16, 2=Q4_0, 8=Q8_0（其它类型直接跳过并告警）。
    """
    GGML_TYPE_TO_DT = {0: DT_F32, 1: DT_F16, 2: DT_Q4_0, 8: DT_Q8_0}
    TYPE_SIZE = {0: (1, 4), 1: (1, 2), 2: (32, 18), 8: (32, 34)}

    with open(gguf_path, "rb") as f:
        blob = f.read()
    if blob[:4] != b"GGUF":
        raise ValueError("不是 GGUF 文件")
    ver = struct.unpack_from("<I", blob, 4)[0]
    n_tensors, n_kv = struct.unpack_from("<QQ", blob, 8)
    pos = 24

    def read_str(buf_off: int) -> Tuple[str, int]:
        (ln,) = struct.unpack_from("<Q", blob, buf_off)
        s = blob[buf_off + 8: buf_off + 8 + ln].decode("utf-8", "replace")
        return s, buf_off + 8 + ln

    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    align = 32
    for _ in range(n_kv):
        key, pos = read_str(pos)
        (vtype,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        if vtype in fixed:
            if key == "general.alignment" and vtype == 4:
                align = struct.unpack_from("<I", blob, pos)[0]
            pos += fixed[vtype]
        elif vtype == 8:
            s, pos = read_str(pos)
        elif vtype == 9:
            (atype,) = struct.unpack_from("<I", blob, pos)
            pos += 4
            (alen,) = struct.unpack_from("<Q", blob, pos)
            pos += 8
            unit = fixed.get(atype, 1)
            if atype == 8:
                for _i in range(alen):
                    _s, pos = read_str(pos)
            else:
                pos += unit * alen
        else:
            raise ValueError("GGUF kv 类型 %d 未支持（key=%s）" % (vtype, key))

    infos = []
    for _ in range(n_tensors):
        name, pos = read_str(pos)
        (n_dims,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        dims = list(struct.unpack_from("<" + "Q" * n_dims, blob, pos))
        pos += 8 * n_dims
        ttype, toff = struct.unpack_from("<IQ", blob, pos)
        pos += 12
        infos.append((name, dims, ttype, toff))
    data_start = (pos + align - 1) // align * align

    items = []
    unmapped = 0
    for name, dims, ttype, toff in infos:
        n_elem = 1
        for d in dims:
            n_elem *= int(d)
        if ttype not in GGML_TYPE_TO_DT:
            log("  跳过不支持的类型 %d: %s" % (ttype, name))
            unmapped += 1
            continue
        blk, bsz = TYPE_SIZE[ttype]
        nbytes = n_elem // blk * bsz
        raw = blob[data_start + toff: data_start + toff + nbytes]
        role = guess_role(name)
        items.append((name, role, raw, GGML_TYPE_TO_DT[ttype], n_elem, nbytes))
    if unmapped:
        log("警告：%d 个张量类型不支持，已跳过（模型可能不可用）" % unmapped)
    write_omniex_raw(out_path, cfg, items, meta)


def guess_role(name: str) -> str:
    if name.startswith("token_embd"):
        return "embed"
    if name.startswith("output"):
        return "lm_head"
    for key, role in (("attn_q", "attn_q"), ("attn_k", "attn_k"), ("attn_v", "attn_v"),
                      ("attn_output", "attn_o"), ("attn_norm", "attn_norm"),
                      ("ffn_norm", "ffn_norm"), ("ffn_gate", "ffn_gate"),
                      ("ffn_up", "ffn_up"), ("ffn_down", "ffn_down"),
                      ("output_norm", "output_norm")):
        if key in name:
            return role
    return "unknown"


def write_omniex_raw(out_path, cfg, items, meta) -> None:
    """items: (name, role, raw_bytes, dtype, n_elem, nbytes) —— 已量化，直接落盘。"""
    meta["payload_sha256"] = "0" * 64        # 占位，长度与真实 sha256 完全一致
    meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    dir_offset = HEADER_SIZE + len(meta_bytes)
    data_offset = (dir_offset + ENTRY_SIZE * len(items) + ALIGN - 1) // ALIGN * ALIGN
    entries, pos, digest = [], data_offset, hashlib.sha256()
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    with open(tmp, "wb") as f:
        f.seek(data_offset)
        for name, role, raw, dtype, n_elem, nbytes in items:
            entries.append(TensorEntry(name=name, dtype=dtype, role=ROLE.get(role, 0),
                                       n_elem=n_elem, offset=pos, nbytes=nbytes,
                                       group_size=32 if dtype in (DT_Q4_0, DT_Q8_0) else 0))
            f.write(raw)
            digest.update(raw)
            pos += nbytes
            pad = (-pos) % ALIGN
            if pad:
                f.write(b"\x00" * pad)
                pos += pad
        meta["payload_sha256"] = digest.hexdigest()
        meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        head = bytearray(HEADER_SIZE)
        struct.pack_into("<8sIIII", head, 0, MAGIC, 1, 0b011, ARCH_ID.get(cfg.arch, 3), cfg.n_layer)
        struct.pack_into("<IIII", head, 24, cfg.n_head, cfg.n_kv_head, cfg.head_dim, cfg.hidden)
        struct.pack_into("<II", head, 40, len(entries), 0)
        struct.pack_into("<QQQ", head, 48, len(meta_bytes), HEADER_SIZE, data_offset)
        struct.pack_into("<fI", head, 72, cfg.rope_theta, cfg.vocab_size)
        f.seek(0)
        f.write(bytes(head))
        f.seek(HEADER_SIZE)
        f.write(meta_bytes)
        f.seek(dir_offset)
        for e in entries:
            f.write(e.pack())
    tmp.replace(out_path)
    log("完成：%s (%.1f MB, %d 张量, llama.cpp 量化块)" % (
        out_path, out_path.stat().st_size / 1e6, len(entries)))


# ---------------------------------------------------------------- 主流程

def build_meta(model_dir: Path, cfg: ModelConfig, args, source: str) -> dict:
    meta = {
        "arch": cfg.arch,
        "source": source,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "quant": {"default": args.qtype, "embed": args.embed_dtype,
                  "lm_head": args.embed_dtype, "norm": "f32"},
        "rope_theta": cfg.rope_theta,
        "tied_embeddings": cfg.tie_word_embeddings,
        "tokenizer": {"vocab": cfg.vocab_size},
    }
    tj = model_dir / "tokenizer.json"
    if tj.exists():
        tok = json.loads(tj.read_text(encoding="utf-8"))
        meta["tokenizer"]["model_type"] = tok.get("model", {}).get("type", "BPE")
        meta["tokenizer"]["pre_tokenizer"] = tok.get("pre_tokenizer", {}).get("type", "unknown")
        meta["tokenizer"]["json"] = tok  # 完整 tokenizer 内嵌，分发只需一个文件
    for name in ("chat_template.jinja", "chat_template.txt"):
        f = model_dir / name
        if f.exists():
            meta["chat_template"] = f.read_text(encoding="utf-8")
            break
    cfgj = model_dir / "generation_config.json"
    if cfgj.exists():
        try:
            g = json.loads(cfgj.read_text(encoding="utf-8"))
            meta["special_tokens"] = {k: g[k] for k in ("bos_token_id", "eos_token_id", "pad_token_id") if k in g}
        except Exception:
            pass
    return meta


def collect_items(model_dir: Path, cfg: ModelConfig, cfg_limit: int = 0
                  ) -> List[Tuple[str, str, np.ndarray]]:
    """把 HF 张量名映射成 OmniEdge 名字（保持写入顺序 = 推理端顺序 = 顺序读盘）。"""
    rename = {src: (dst, role) for src, dst, role in QWEN2_MAP}
    for i in range(cfg.n_layer):
        for src, dst, role in LAYER_MAP:
            rename["model.layers.%d.%s" % (i, src)] = ("blk.%d.%s" % (i, dst), role)

    items, seen, skipped = [], set(), 0
    for hf_name, arr in iter_hf_tensors(model_dir):
        if hf_name not in rename:
            skipped += 1
            continue
        dst, role = rename[hf_name]
        if cfg.tie_word_embeddings and role == "lm_head":
            skipped += 1
            continue
        if cfg_limit:
            parts = dst.split(".")
            if len(parts) >= 3 and parts[0] == "blk" and int(parts[1]) >= cfg_limit:
                continue
        items.append((dst, role, arr))
        seen.add(dst)
    missing = [v[0] for v in rename.values() if v[0] not in seen
               and not (cfg.tie_word_embeddings and v[0] == "output.weight")]
    if missing:
        log("警告：缺少 %d 个期望张量（例如 %s）" % (len(missing), missing[:3]))
    if skipped:
        log("跳过 %d 个未映射张量（rotary/quant 辅助权重等）" % skipped)
    return items


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="HF -> .omniex (INT4 混合精度) 转换器")
    ap.add_argument("--model", required=True, help="HF repo id 或本地模型目录")
    ap.add_argument("--out", required=True, help="输出 .omniex 路径")
    ap.add_argument("--qtype", default="q4_0", choices=["q4_0", "q8_0", "f16"])
    ap.add_argument("--embed-dtype", default="q8_0", choices=["q8_0", "q4_0", "f16"])
    ap.add_argument("--group-size", type=int, default=32,
                    help="Q4_0/Q8_0 固定 32；保留参数用于将来 Q4_K 等分组量化")
    ap.add_argument("--backend", default="auto", choices=["auto", "reference", "llama.cpp", "mnn"])
    ap.add_argument("--llama-cpp-dir", default=os.environ.get("LLAMA_CPP_DIR", ""))
    ap.add_argument("--limit-layers", type=int, default=0, help="只转前 N 层（冒烟测试用）")
    args = ap.parse_args(argv)

    t0 = time.time()

    # ---- GGUF 直接导入 ----
    #
    # 用户手上多半已经是 .gguf（社区分发的主流格式），不该被逼着先转回 HF 目录。
    # 这里识别到 .gguf 就把工作交给 converter/gguf_import.py ——
    # 它自己解析 GGUF 的元数据（架构/层数/词表）与量化块，不需要 HF 目录，
    # 也不需要 llama.cpp。
    #
    # 这样 `convert.py --model foo.gguf --out foo.omniex` 就是完整的一条命令。
    _mp = Path(args.model)
    if _mp.suffix.lower() == ".gguf":
        import gguf_import as _gg
        log("检测到 GGUF 输入，转到 gguf_import 流程：%s" % _mp)
        return _gg.main([str(_mp), "-o", args.out, "--qtype",
                         "q8_0" if args.qtype == "q8_0" else "q4_0"])

    model_dir = resolve_model_dir(args.model)
    cfg = load_config(model_dir)
    log("模型：%s  hidden=%d layers=%d heads=%d/%d vocab=%d tie=%s" % (
        model_dir, cfg.hidden, cfg.n_layer, cfg.n_head, cfg.n_kv_head,
        cfg.vocab_size, cfg.tie_word_embeddings))
    meta = build_meta(model_dir, cfg, args, args.model)
    out = Path(args.out)

    backend = args.backend
    if backend == "auto":
        backend = "llama.cpp" if args.llama_cpp_dir else "reference"
    log("后端：%s  量化：%s（embed/lm_head=%s）" % (backend, args.qtype, args.embed_dtype))

    if backend == "llama.cpp":
        run_llama_cpp_backend(model_dir, out, Path(args.llama_cpp_dir), args.qtype, cfg, meta)
    else:
        if backend == "mnn":
            _try_mnn(model_dir, out)
        items = collect_items(model_dir, cfg, args.limit_layers)
        if not items:
            raise SystemExit("没有可转换的张量，检查 --model 指向的目录结构")
        log("待写入 %d 个张量" % len(items))
        write_omniex(out, cfg, items, meta)

    side = out.with_suffix(out.suffix + ".json")
    side.write_text(json.dumps({k: v for k, v in meta.items() if k != "tokenizer"},
                               ensure_ascii=False, indent=2), encoding="utf-8")
    log("元数据：%s   总耗时 %.1fs" % (side, time.time() - t0))
    return 0


def _try_mnn(model_dir: Path, out: Path) -> None:
    """MNN 后端：仅作为对照产物（.mnn），.omniex 仍由 reference 量化器生成。

    为什么这样设计：MNN 的量化块布局与 .omniex 不同，直接搬会破坏 role 语义；
    保留它用于「同一张量、两套内核」的数值对照（见 docs/benchmark.md）。
    """
    MNNConvert = shutil.which("MNNConvert")
    if not MNNConvert:
        log("未找到 MNNConvert，跳过 MNN 对照产物（不影响 .omniex 生成）")
        return
    target = out.with_suffix(".mnn")
    log("MNN 对照产物 -> %s" % target)
    try:
        subprocess.run([MNNConvert, "-f", "HF", "--modelFile", str(model_dir),
                        "--MNNModel", str(target), "--weightQuantBits", "4"], check=True)
    except subprocess.CalledProcessError as exc:
        log("MNNConvert 失败（已忽略）：%s" % exc)


if __name__ == "__main__":
    raise SystemExit(main())
