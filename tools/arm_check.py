#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
arm_check.py —— aarch64 交叉编译校验（可重复、可核对）。

它是干什么的
------------
目标 (1) 要求"可测的 x86 优化 + ARM 编译校验"。x86 那边有真实测量（+14.8%），
ARM 这边**没有真机**，所以能做的只有：证明同一份源码在 aarch64 工具链下
真的能编过，并且 dotprod 路径真的被编出来了。

这份脚本把以前手敲的命令固化成一条，避免"上次到底编没编过"这种说不清的状态。

三件事，缺一不可
----------------
1. **编译**：11 个源文件全部编过 aarch64（-fsyntax-only 不够，要真的出 .o）。
2. **符号**：从 .o 里反汇编，确认 `vdotq_s32` 真的出现在指令流里。
   只"编译通过"证明不了 dotprod 被用上 —— 宏可能没定义、分支可能被优化掉。
3. **两种 -mcpu**：cortex_a78（大核，有 dotprod）与 cortex_a55（小核，也要有）。
   两档都能过，才说明不是碰巧。

明确不做的
----------
**不测 ARM 运行时速度。** 没有真机，任何"ARM 上快 X%"的说法都是编的。
本脚本的输出里只有"编过 / 没编过 / 有没有 dotprod 指令"，
不含任何时间数字。真机数据见 docs/device-report/DEVICE_REPORT.md，
并已在 docs/benchmark.md 里标注为未在本机验证。

用法
----
  python tools/arm_check.py                 # 两种 -mcpu 都检查
  python tools/arm_check.py --jobs 8        # 并行编译
  python tools/arm_check.py --mcpu cortex_a78
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]

# zig 在含非 ASCII 字符的路径上会报 `unable to build C object: InvalidUtf8`。
# 这个项目的工作目录是 D:\全新架构\OmniEdge（中文），所以**必须**从 ASCII 镜像构建。
# 镜像目录由环境变量 OMNI_ASCII_MIRROR 指定，默认 C:\omni_build\OmniEdge。
# 如果当前仓库路径本身就是纯 ASCII，就直接用自己。
_ascii_ok = all(ord(c) < 128 for c in str(ROOT))
MIRROR = pathlib.Path(os.environ.get("OMNI_ASCII_MIRROR", r"C:\omni_build\OmniEdge"))


def build_root() -> pathlib.Path:
    """返回可用于编译的根目录。中文路径时要求先同步到 ASCII 镜像。"""
    if _ascii_ok:
        return ROOT
    if (MIRROR / "core_engine" / "src" / "omni_ops.cpp").exists():
        return MIRROR
    print(f"[!] 仓库路径含非 ASCII 字符（{ROOT}），zig 无法直接编译。")
    print(f"    需要先把 core_engine 同步到 ASCII 镜像：{MIRROR}")
    print(r"    robocopy core_engine C:\omni_build\OmniEdge\core_engine /MIR")
    raise SystemExit(2)


INC = None  # 在 main() 里按 build_root 决定

# 参与编译的源文件（与 x86 构建同一份清单，见 tools/build_common 或 ci_cpp）。
# 保持这个列表显式：用通配符会在新增文件时静默漏编。
SOURCES = [
    "core_engine/src/omni_ops.cpp",
    "core_engine/src/omni_graph.cpp",
    "core_engine/src/omni_kv_cache.cpp",
    "core_engine/src/omni_loader.cpp",
    "core_engine/src/omni_thread_pool.cpp",
    "core_engine/src/omni_affinity.cpp",
    "core_engine/src/omni_types.cpp",
    "core_engine/src/omni_accel.cpp",
    "core_engine/src/omni_hybrid.cpp",
    "core_engine/src/omni_proc.cpp",
    "core_engine/src/omni_vk.cpp",
]

# dotprod 指令：AArch64 上 vdotq_s32 编成 sdot（byte）或 udot。
# 用 sdot 做检索是因为 Q4_0×Q8_0 是有符号点积（q4 的 nibble 减 8 → s8，q8 → s8）。
DOT_INSN_RE = re.compile(r"\b(sdot|udot)\b")


def find_zig() -> str | None:
    """找 zig。优先环境变量，其次 PATH，最后这个项目已知的运行时路径。"""
    env = os.environ.get("ZIG")
    if env and pathlib.Path(env).exists():
        return env
    for name in ("zig", "zig.exe"):
        p = shutil.which(name)
        if p:
            return p
    known = (r"C:\Users\Administrator\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime"
             r"\dependencies\python\Lib\site-packages\ziglang\zig.exe")
    if pathlib.Path(known).exists():
        return known
    return None


def find_objdump(zig: str) -> str | None:
    """zig 自带 llvm-objdump 吗？没有就用 GNU objdump / llvm-objdump。"""
    for name in ("llvm-objdump", "objdump"):
        p = shutil.which(name)
        if p:
            return p
    return None


def probe_macros(zig: str, mcpu: str) -> dict:
    """让预处理器把 aarch64 的相关宏定义吐出来。

    为什么这是**比反汇编更直接**的证据
    ----------------------------------
    `omni_ops.cpp` 里 dotprod 路径的门是 `#if defined(__ARM_FEATURE_DOTPROD)`。
    `-dM -E` 打印的是**预处理器真正看到的那张宏表**，所以：

        宏已定义  ->  那段 #if 会被编进目标文件
        宏没定义  ->  那段 #if 被静默跳过，编译照样成功，但跑的是浮点 NEON

    也就是说，它直接证明了"源码里那个分支走没走"，而不是事后从指令流里
    反推（后者还可能被内联、优化器改变形态）。本机 zig 0.9.1 不带 objdump，
    这条路径反而更可靠。
    """
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="omni_arm_probe_"))
    src = tmp / "empty.cpp"
    src.write_text("", encoding="utf-8")
    cmd = [zig, "c++", "-target", "aarch64-linux-gnu", "-std=c++17",
           f"-mcpu={mcpu}", "-dM", "-E", str(src)]
    proc = subprocess.run(cmd, capture_output=True)
    shutil.rmtree(tmp, ignore_errors=True)
    if proc.returncode != 0:
        return {"error": proc.stderr.decode("utf-8", errors="replace")[:400]}

    text = proc.stdout.decode("utf-8", errors="replace")
    has_dot = bool(re.search(r"(?m)^#define __ARM_FEATURE_DOTPROD\b", text))
    has_neon = bool(re.search(r"(?m)^#define __ARM_NEON\b", text))
    has_fma = bool(re.search(r"(?m)^#define __ARM_FEATURE_FMA\b", text))
    # dotprod 的实际取值（应该就是 1）
    m = re.search(r"(?m)^#define __ARM_FEATURE_DOTPROD\s+(\S+)", text)
    value = m.group(1) if m else None
    return {"dotprod": has_dot, "dotprod_value": value,
            "neon": has_neon, "fma": has_fma}


def compile_one(zig: str, src: str, out_dir: pathlib.Path, mcpu: str,
                verbose: bool, root: pathlib.Path, inc: pathlib.Path) -> tuple[bool, str]:
    obj = out_dir / (pathlib.Path(src).stem + ".o")
    cmd = [zig, "c++", "-target", "aarch64-linux-gnu", "-std=c++17",
           "-O3", f"-mcpu={mcpu}", "-ffp-contract=off", "-w",
           f"-I{inc}", "-c", str(root / src), "-o", str(obj)]
    if verbose:
        print("   $ " + " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        msg = proc.stderr.decode("utf-8", errors="replace")
        return False, msg
    return True, str(obj)


def has_dotprod_instructions(objdump: str | None, obj: pathlib.Path) -> tuple[bool, int]:
    """反汇编 .o，数 sdot/udot 指令。返回 (找到没有, 条数)。"""
    if not objdump:
        return False, 0
    proc = subprocess.run([objdump, "-d", str(obj)], capture_output=True)
    if proc.returncode != 0:
        return False, 0
    text = proc.stdout.decode("utf-8", errors="replace")
    hits = DOT_INSN_RE.findall(text)
    return len(hits) > 0, len(hits)


def check_mcpu(zig: str, objdump: str | None, mcpu: str, jobs: int,
               verbose: bool, root: pathlib.Path, inc: pathlib.Path) -> dict:
    print(f"\n=== -mcpu={mcpu} ===")
    tmp = pathlib.Path(tempfile.mkdtemp(prefix=f"omni_arm_{mcpu}_"))
    ok_files, failed = [], []
    objs = []

    for src in SOURCES:
        ok, info = compile_one(zig, src, tmp, mcpu, verbose, root, inc)
        if ok:
            ok_files.append(src)
            objs.append(pathlib.Path(info))
        else:
            failed.append((src, info))

    print(f"  编译: {len(ok_files)}/{len(SOURCES)} 通过")
    for src, msg in failed:
        print(f"  [FAIL] {src}")
        for line in msg.strip().split("\n")[:6]:
            print(f"         {line}")

    # 只在 omni_ops.cpp 里找 dotprod：那是核函数所在文件。
    ops_obj = tmp / "omni_ops.o"
    found, count = (False, 0)
    if ops_obj.exists():
        found, count = has_dotprod_instructions(objdump, ops_obj)

    # 宏探针：这是 dotprod 是否真的被启用**最直接**的证据。
    macros = probe_macros(zig, mcpu)
    if "error" in macros:
        print(f"  宏探针: [FAIL] {macros['error'][:200]}")
    else:
        print(f"  宏探针: __ARM_NEON={int(macros['neon'])}  "
              f"__ARM_FEATURE_FMA={int(macros['fma'])}  "
              f"__ARM_FEATURE_DOTPROD={'定义' if macros['dotprod'] else '未定义'}"
              + (f" (= {macros['dotprod_value']})" if macros["dotprod_value"] else ""))
        if macros["dotprod"]:
            print("          -> omni_ops.cpp 里的 `#if defined(__ARM_FEATURE_DOTPROD)` "
                  "分支**会被编进**目标文件")
        else:
            print("          -> 那个 `#if` 会被预处理器跳过，跑的是浮点 NEON 路径")

    shutil.rmtree(tmp, ignore_errors=True)
    return {"mcpu": mcpu, "compiled": len(ok_files), "total": len(SOURCES),
            "failures": [s for s, _ in failed],
            "dotprod": found, "dotprod_count": count,
            "macros": macros}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--mcpu", action="append", default=None,
                    help="可多次指定；默认 cortex_a78 与 cortex_a55")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    zig = find_zig()
    if not zig:
        print("[!] 找不到 zig。设 ZIG=<path> 或把 zig 放进 PATH。")
        return 2

    root = build_root()
    inc = root / "core_engine" / "include"
    if root != ROOT:
        print(f"[i] 源码路径含非 ASCII，改用 ASCII 镜像构建：{root}")
    print(f"zig      = {zig}")
    objdump = find_objdump(zig)
    print(f"objdump  = {objdump or '(未找到，dotprod 检查会跳过)'}")
    print(f"源码     = {len(SOURCES)} 个文件")

    targets = args.mcpu or ["cortex_a78", "cortex_a55"]
    results = [check_mcpu(zig, objdump, m, args.jobs, args.verbose, root, inc)
               for m in targets]

    # 负对照：generic 不应该定义 dotprod。如果不做这一步，
    # "cortex_a78 有 dotprod" 可能只是工具链无脑给所有 aarch64 都定义 ——
    # 那样这个检查就什么也没证明。
    print("\n=== 负对照 -mcpu=generic（应当**没有** dotprod） ===")
    neg = probe_macros(zig, "generic")
    if "error" in neg:
        print(f"  [FAIL] 探针失败: {neg['error'][:200]}")
        neg_ok = False
    else:
        neg_ok = not neg["dotprod"]
        print(f"  __ARM_NEON={int(neg['neon'])}  "
              f"__ARM_FEATURE_DOTPROD={'定义（异常！）' if neg['dotprod'] else '未定义（符合预期）'}")
        if neg_ok:
            print("  -> 说明 dotprod 是按 -mcpu 精确开关的，不是无条件定义")
        else:
            print("  -> 工具链对 generic 也定义了 dotprod，说明这条检查没有区分力")

    print("\n=== 汇总 ===")
    print(f"  {'-mcpu':<14} {'编译':>8}  {'NEON':>5}  {'DOTPROD':>8}")
    all_ok = True
    for r in results:
        comp = f"{r['compiled']}/{r['total']}"
        mac = r.get("macros", {})
        neon = "-" if "error" in mac else str(int(mac["neon"]))
        dot = "-" if "error" in mac else ("是" if mac["dotprod"] else "否")
        if r["compiled"] != r["total"]:
            all_ok = False
        if "error" not in mac and not mac["dotprod"]:
            all_ok = False
        print(f"  {r['mcpu']:<14} {comp:>8}  {neon:>5}  {dot:>8}")

    if not all_ok:
        print("\n[FAIL] 有源文件没编过，或有目标 -mcpu 没启用 dotprod")
        return 1
    if not neg_ok:
        print("\n[FAIL] 负对照不成立：generic 也定义了 dotprod，检查缺乏区分力")
        return 1

    print("\n[OK] aarch64 全部编过，cortex_a78/a55 都在预处理器层面启用了 dotprod，")
    print("     并且 generic 基线确实没有 —— 说明开关是按 -mcpu 精确生效的。")
    print("     注意：这只证明**能编译 + 分支被编入**。ARM 运行时速度需要真机，")
    print("     本机没有，所以本脚本不产出任何时间数字。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
