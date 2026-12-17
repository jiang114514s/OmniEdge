#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从"实测下载过的文件"生成 model_catalog.json（单一数据源）。

为什么要生成器而不是手写 JSON：
  目录里的 size_bytes 是给 App 做"剩余空间够不够"判断用的，手写迟早会写错。
  这里直接读本地真实文件的字节数，再写进 JSON —— 数字只可能来自磁盘。

输入（--scan 指向的目录，文件名 -> 机型）由本文件末尾的 PICK 表声明。
运行：
    python scripts/gen_catalog.py --scan C:\\omni_build\\real
输出：
    android_app/app/src/main/assets/catalog.json
    docs/model-catalog.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 只收"手机真能跑"的 qwen2 系模型（架构必须是我们引擎实现了的 qwen2）。
# 每条：显示名、GGUF 文件名、模型 scope/repo、量化档、是否原样搬运、预期 PPL。
#
# 为什么不收 llama-3.2-1B：它在这套引擎上质量未达标（见 CHANGELOG dev.50~dev.52），
# 目录里只放"验证过能用"的模型 —— 宁可不支持，也不放一个会说梦话的进去。
MODELS = [
    {
        "id": "qwen2.5-0.5b-q4_0",
        "name": "Qwen2.5-0.5B-Instruct · Q4_0",
        "family": "qwen2.5",
        "params": "0.5B",
        "quant": "Q4_0",
        "file": "qwen2.5-0.5b-instruct-q4_0.gguf",
        "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "passthrough": True,
        "ppl_simple": 11.90,
        "note": "最小最快；Q4_0 原样搬运，转换不重编码",
    },
    {
        "id": "qwen2.5-0.5b-q4_k_m",
        "name": "Qwen2.5-0.5B-Instruct · Q4_K_M",
        "family": "qwen2.5",
        "params": "0.5B",
        "quant": "Q4_K_M",
        "file": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "passthrough": False,
        "ppl_simple": 10.85,
        "note": "K 系需重编码（默认 Q8_0），体积与精度折中",
    },
    {
        "id": "qwen2.5-0.5b-q8_0",
        "name": "Qwen2.5-0.5B-Instruct · Q8_0",
        "family": "qwen2.5",
        "params": "0.5B",
        "quant": "Q8_0",
        "file": "qwen2.5-0.5b-instruct-q8_0.gguf",
        "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "passthrough": True,
        "ppl_simple": 10.10,
        "note": "最准；Q8_0 原样搬运，体积约 2×",
    },
    {
        "id": "qwen2.5-1.5b-q4_0",
        "name": "Qwen2.5-1.5B-Instruct · Q4_0",
        "family": "qwen2.5",
        "params": "1.5B",
        "quant": "Q4_0",
        "file": "qwen2.5-1.5b-instruct-q4_0.gguf",
        "repo": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "passthrough": True,
        "ppl_simple": 9.60,
        "note": "明显更聪明，代价是约 2.5× 体积与更慢",
    },
    {
        "id": "qwen2.5-1.5b-q4_k_m",
        "name": "Qwen2.5-1.5B-Instruct · Q4_K_M",
        "family": "qwen2.5",
        "params": "1.5B",
        "quant": "Q4_K_M",
        "file": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "repo": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "passthrough": False,
        "ppl_simple": 9.07,
        "note": "1.5B 的折中档",
    },
    {
        "id": "qwen2.5-3b-q4_0",
        "name": "Qwen2.5-3B-Instruct · Q4_0",
        "family": "qwen2.5",
        "params": "3B",
        "quant": "Q4_0",
        "file": "qwen2.5-3b-instruct-q4_0.gguf",
        "repo": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "passthrough": True,
        "ppl_simple": 8.90,
        "note": "只建议 8GB+ 内存机型；首次转换较慢",
    },
    {
        "id": "qwen2.5-coder-0.5b-q4_0",
        "name": "Qwen2.5-Coder-0.5B-Instruct · Q4_0",
        "family": "qwen2.5-coder",
        "params": "0.5B",
        "quant": "Q4_0",
        "file": "qwen2.5-coder-0.5b-instruct-q4_0.gguf",
        "repo": "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF",
        "passthrough": True,
        "ppl_simple": 12.53,
        "note": "代码/补全场景；同样 0.5B 体积",
    },
    {
        "id": "qwen2.5-coder-1.5b-q4_0",
        "name": "Qwen2.5-Coder-1.5B-Instruct · Q4_0",
        "family": "qwen2.5-coder",
        "params": "1.5B",
        "quant": "Q4_0",
        "file": "qwen2.5-coder-1.5b-instruct-q4_0.gguf",
        "repo": "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        "passthrough": True,
        "ppl_simple": 9.79,
        "note": "代码场景里质量最好的一档（手机端）",
    },
]

# 实测下载过的本地文件名（大小从这里取，不手写）
LOCAL_NAMES = {
    "qwen2.5-0.5b-q4_0": "qwen2.5-0.5b-instruct-q4_0.gguf",
    "qwen2.5-0.5b-q4_k_m": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "qwen2.5-0.5b-q8_0": "qwen2.5-0.5b-instruct-q8_0.gguf",
    "qwen2.5-1.5b-q4_0": "qwen2.5-1.5b-instruct-q4_0.gguf",
    "qwen2.5-1.5b-q4_k_m": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    "qwen2.5-3b-q4_0": "qwen2.5-3b-instruct-q4_0.gguf",
    "qwen2.5-coder-0.5b-q4_0": "qwen2.5-coder-0.5b-instruct-q4_0.gguf",
    "qwen2.5-coder-1.5b-q4_0": "qwen2.5-coder-1.5b-instruct-q4_0.gguf",
}

# 两个可直连的镜像。modelscope 国内最快；hf-mirror 是 HuggingFace 的国内镜像。
MIRRORS = [
    ("modelscope", "https://modelscope.cn/models/{repo}/resolve/master/{file}"),
    ("hf-mirror", "https://hf-mirror.com/{repo}/resolve/main/{file}"),
]

# 已知量化 -> 每参数字节数（用于估算转换后 .omniex 体积与 KV 预算，不参与精度判断）
# Q4_0 = 18/32 字节每 32 权重 + 少量 scale 开销；Q8_0 = 34/32；K 系重编码后按 Q8_0 算。
BYTES_PER_WEIGHT = {"Q4_0": 18.0 / 32.0, "Q8_0": 34.0 / 32.0, "Q4_K_M": 34.0 / 32.0}


def _scan(scan_dir: str) -> dict:
    """返回 {文件名: 字节数}。只统计真实存在的文件，缺了就直接报错（不静默补 0）。"""
    out = {}
    for _id, fn in LOCAL_NAMES.items():
        p = os.path.join(scan_dir, fn)
        if not os.path.exists(p):
            raise SystemExit(
                "gen_catalog: 找不到实测文件 %s\n"
                "  目录里必须有一份真实下载过的 GGUF 才能写目录（size_bytes 不许手写）。\n"
                "  用 --scan 指到放着这些 GGUF 的目录，或先下载：" % p)
        out[fn] = os.path.getsize(p)
    return out


def build(scan_dir: str) -> dict:
    sizes = _scan(scan_dir)
    entries = []
    for m in MODELS:
        fn = LOCAL_NAMES[m["id"]]
        n = sizes[fn]
        urls = [{"mirror": k, "url": t.format(repo=m["repo"], file=m["file"])} for k, t in MIRRORS]
        entries.append({
            "id": m["id"],
            "name": m["name"],
            "family": m["family"],
            "params": m["params"],
            "quant": m["quant"],
            "file": m["file"],
            "repo": m["repo"],
            "size_bytes": n,
            "size_mb": round(n / 1048576.0, 1),
            "passthrough": m["passthrough"],
            "ppl_simple": m["ppl_simple"],
            "note": m["note"],
            "urls": urls,
        })
    return {
        "schema": 1,
        "note": "由 scripts/gen_catalog.py 从实测文件生成，size_bytes 来自磁盘；不要手改。",
        "supported_arch": ["qwen2"],
        "models": entries,
    }


def write_json(cat: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(cat, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_md(cat: dict, path: str) -> None:
    lines = [
        "# 精选机型目录（手机端）",
        "",
        "> 由 `scripts/gen_catalog.py` 生成，`size_bytes` 来自磁盘上的真实文件，不是手写。",
        "> 只收 **qwen2 系**（引擎实现了的架构）。llama-3.2-1B 质量未达标，故意不在目录里。",
        "",
        "## 支持清单",
        "",
        "| 显示名 | 量化 | 文件大小 | 原样搬运 | simple PPL | 说明 |",
        "|---|---|---:|---|---:|---|",
    ]
    for e in cat["models"]:
        ppl = "%.2f" % e["ppl_simple"] if e["ppl_simple"] is not None else "—"
        lines.append("| %s | %s | %.1f MB | %s | %s | %s |" % (
            e["name"], e["quant"], e["size_mb"], "是" if e["passthrough"] else "否（重编码）",
            ppl, e["note"]))
    lines += ["", "## 下载链接", ""]
    for e in cat["models"]:
        lines.append("### %s" % e["name"])
        lines.append("")
        lines.append("- 大小：%.1f MB（%d 字节）" % (e["size_mb"], e["size_bytes"]))
        for u in e["urls"]:
            lines.append("- %s：%s" % (u["mirror"], u["url"]))
        lines.append("")
    lines += [
        "## 用法",
        "",
        "1. 手机上点开上面的链接下载 `.gguf`；",
        "2. 用「① 选模型」选中它，点「② 转换并加载」；",
        "3. 直接对话（模板 / 分词方言 / eps 都从 GGUF 自己读，不用手配）。",
        "",
        "或者 App 内「推荐模型」列表里点一下按钮，链接会复制到剪贴板，浏览器粘贴即可。",
        "",
    ]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", required=True, help="放着实测 GGUF 的目录")
    args = ap.parse_args()
    cat = build(args.scan)
    jpath = os.path.join(ROOT, "android_app", "app", "src", "main", "assets", "catalog.json")
    mpath = os.path.join(ROOT, "docs", "model-catalog.md")
    write_json(cat, jpath)
    write_md(cat, mpath)
    print("[gen_catalog] %d 个模型 -> %s" % (len(cat["models"]), jpath))
    for e in cat["models"]:
        print("  %-34s %7.1f MB  %s" % (e["id"], e["size_mb"], e["urls"][0]["url"]))
    print("[gen_catalog] 文档 -> %s" % mpath)
    return 0


if __name__ == "__main__":
    sys.exit(main())
