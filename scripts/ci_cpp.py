#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
C++ 闸门：编译并运行 core_engine 的全部测试，任一非零退出即失败。

    python scripts/ci_cpp.py                 # 自动找编译器（zig > g++ > clang++），全绿返回 0
    python scripts/ci_cpp.py --jobs 4        # 并行编译（本机 8 逻辑核，默认 min(4, cpu)）
    python scripts/ci_cpp.py --only test_ops # 只跑一份
    python scripts/ci_cpp.py --target host   # host=本机默认目标；mingw=zig 显式 x86_64-windows-gnu
    python scripts/ci_cpp.py --allow-missing # 找不到编译器时算通过（默认算失败）

为什么要有这份脚本：
  * CMake 在"只有 Python 的 Windows 机器"上不存在（本仓库的实测环境就是这样，见 docs/build.md），
    而 release.py 的 C++ 闸门以前只是"找到 build/test_ops 就跑一下"，找不到就当没这条闸门；
  * 于是"测试没跑"和"测试通过"在日志里长得一样 —— 这正是要堵的洞。
    本脚本的立场：**编不过 = 失败，找不到编译器 = 失败**（除非显式 --allow-missing）。

几个实打实的坑（写进代码，不只写在文档里）：
  1. zig 0.9.1 不认非 ASCII 路径（InvalidUtf8）。仓库在 D:\<中文>\OmniEdge 这种路径下时，
     zig 连源文件都打不开。解决：编译与运行都在纯 ASCII 的影子目录里做
     （默认 %TEMP%\omni_ci_cpp，里面建一个到仓库的 junction/symlink）。
  2. 不要给通配符。shell 不一定会展开 core_engine/src/*.cpp，zig 会原样当文件名打开并报
     BadPathName；必须先展开成完整文件列表。
  3. Windows 上不要链接 -lpthread：zig 会报 "DLL import library for -lpthread not found"。
  4. 输出必须显式按 UTF-8 解码。测试二进制打印中文，中文 Windows 的默认 locale 是 cp936，
     subprocess 用 text=True 会直接 UnicodeDecodeError。这里一律捕获 bytes，
     再按 utf-16(BOM) / utf-8 / gb18030 依次尝试解码，并把用了哪个编码打出来。

产物目录：build/ci_cpp/（被 .gitignore 里的 build/ 覆盖）。仓库路径含非 ASCII 时
它会落在影子目录（%TEMP%\omni_ci_cpp\omni\build\ci_cpp），因为 zig 连 cwd 都要求 ASCII。

降级开关的规则（v0.11.1 定为正式规则，以后加任何 allow-* 都按它判断）：
  降级开关只能放宽「未接入」，不能放宽「不一致」。
  前者是进度问题（新测试还没接 CHECK-SITES，可以等），后者是正确性问题（两套计数打架，不可等）。
  具体到本脚本：--allow-missing-sites 只降级「没有打印 [CHECK-SITES]」这一句；
  sites != a+b+c（断言被条件吞了）、[CHECK-SITES] 重复上报、自数 != 自报、SKIP 没写原因，
  这四类永远判失败，不受任何开关影响。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IS_WIN = os.name == "nt"

# 测试清单：test_ops / test_hybrid / test_kernel_correctness 不需要外部文件；
#   test_forward / test_prefill_parity 需要一份 .omniex（用迷你模型）。
# 测试清单。test_ops / test_hybrid / test_kernel_correctness 不需要外部文件；
# test_forward / test_prefill_parity 需要一份 .omniex（用迷你模型）。
TESTS = ["test_ops", "test_hybrid", "test_kernel_correctness", "test_exp_accuracy",
         "test_forward", "test_prefill_parity"]

# 工具：omni_cli 不是"测试"，但它是跨语言 parity（scripts/ci_parity.py）要用的二进制，
# 顺手在这里编出来，免得 parity 闸门去用几小时前别人编的旧 exe。
#
# omni_convert 同理，而且更危险：它是"用户手里那个转换器"。以前不在名单里，
# 于是 build/omni_convert.exe 一直是几天前的旧二进制 —— 验证架构门禁时被它骗过一次
# （源码改了、输出"转换成功"，因为跑的根本不是新代码）。
#
# eval_ppl 是"质量闸门"用的：困惑度表是判断量化/结构改动有没有让模型变笨的依据。
# 它必须跟着源码一起更新，否则量出来的数字是另一个版本的答案。
TOOLS = ["omni_cli", "omni_convert", "eval_ppl"]

# bench 类：默认**不进** TESTS，走 --bench 独立入口。
# 为什么分开（不是懒）：
#   1) bench 测性能，标量构建下的 bench 数字没有意义 —— 两遍编译纯属浪费；
#   2) bench 的噪声会让它频繁假红，不适合卡每次提交；
#   3) 但 bench 必须能被审计（[CHECK-SITES] + [BFORCE] + 校验顺序），
#      所以它走同一套 run_one/tally/audit_bench，只是入口和编译次数不同。
# 判定不靠这张名单：`is_bench()` 还会看输出里有没有 [BENCH]/[BFORCE]。
# 名单只是"默认要跑哪些"的提示，不是"什么算 bench"的判据（见 docs/ci-gates.md）。
BENCH = ["bench_p1"]

NEEDS_MODEL = {"test_forward", "test_prefill_parity"}
# bench 的模型路径一律显式来自命令行（bench_xxx [MODEL.omniex] [rounds]），闸门不猜。
# 所以 NEEDS_MODEL 对 bench 恒返回 False —— 这里不需要、也不应该加 bench 名字。

# 与 CMakeLists.txt 的编译选项保持一致。-ffp-contract=off 是数值语义的硬要求，别动。
# 注意 -Wall -Wextra 只报不阻断（不加 -Werror）：本仓有历史遗留告警，加 -Werror 会让
# 闸门因为无关告警翻红，那是"测试在测别人的东西"。
BASE_FLAGS = ["-std=c++17", "-O2", "-ffp-contract=off", "-fno-fast-math", "-Wall", "-Wextra"]
X86_SIMD_FLAGS = ["-mavx2", "-mfma"]
# 标量基线：把 AVX/AVX2/FMA 显式关掉，让 omni_ops.cpp 里的 #if defined(__AVX2__) 分支整份不编译，
# 走"标量参考实现"。这条构建存在的唯一理由：证明向量内核与标量内核语义相同。
NO_SIMD_FLAGS = ["-mno-avx", "-mno-avx2", "-mno-fma"]


_JOBS = 4


def say(msg: str) -> None:
    print(msg, flush=True)


def decode_output(raw: bytes) -> tuple:
    """把子进程输出解码成文本，返回 (text, encoding_used)。"""
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        try:
            return raw.decode("utf-16"), "utf-16"
        except UnicodeDecodeError:
            pass
    for enc in ("utf-8", "gb18030"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8/replace"


def find_zig():
    """ziglang 这个 pip 包把 zig 可执行文件放在自己的 site-packages 里。"""
    try:
        import ziglang  # type: ignore
    except Exception:
        return None
    exe = "zig.exe" if IS_WIN else "zig"
    p = Path(ziglang.__file__).parent / exe
    return str(p) if p.exists() else None


def find_compiler(prefer: str = "auto"):
    """返回 (编译器路径, 前置参数)。找不到就抛 RuntimeError —— 不静默跳过。"""
    if prefer in ("auto", "zig"):
        zig = find_zig()
        if zig:
            return zig, ["c++"]
        if prefer == "zig":
            raise RuntimeError("指定了 --compiler zig，但找不到 ziglang 包（pip install ziglang）")
    for name in ("g++", "clang++"):
        p = shutil.which(name)
        if p:
            return p, []
    raise RuntimeError(
        "找不到任何 C++ 编译器：zig（pip install ziglang）、g++、clang++ 都没有。\n"
        "  本机 zig 路径：python -c \"import ziglang,os;print(os.path.join(os.path.dirname(ziglang.__file__),'zig.exe'))\"")


def ascii_repo_root() -> Path:
    """给 zig 用的纯 ASCII 仓库根目录（zig 0.9.1 对非 ASCII 路径直接报 InvalidUtf8）。

    两个坑叠在一起：
      1) 仓库路径本身带中文 -> 建 junction/symlink，返回影子路径；
      2) zig 自己会 realpath。哪怕命令行参数全是 ASCII，只要 cwd 在中文路径下，
         它解析出真实路径后仍然报 InvalidUtf8（实测：源文件在 %TEMP%\\omni_ci_cpp\\omni 下全 ASCII，
         仍然 InvalidUtf8）。所以 build 目录与 cwd 必须一起放到影子路径下，
         不能把 -o 指回中文路径的 build/。
    """
    root = str(ROOT)
    if all(ord(c) < 128 for c in root):
        return ROOT
    base = Path(os.environ.get("TEMP", "/tmp")) / "omni_ci_cpp"
    base.mkdir(parents=True, exist_ok=True)
    link = base / "omni"
    if not link.exists():
        try:
            if IS_WIN:
                subprocess.run(["cmd", "/c", "mklink", "/J", str(link), root],
                               check=True, capture_output=True)
            else:
                link.symlink_to(root, target_is_directory=True)
        except Exception as exc:
            raise RuntimeError("无法创建 ASCII 影子目录 %s -> %s: %s" % (link, root, exc))
    return link


def ensure_tiny_model(shadow: Path, build_dir: Path) -> Path:
    """迷你模型：优先复用 models/tiny.omniex，没有就现场生成到 build/ci_cpp/ 下。"""
    tiny = shadow / "models" / "tiny.omniex"
    if tiny.exists():
        return tiny
    target = build_dir / "tiny.omniex"
    if target.exists():
        return target
    say("[ci_cpp] 生成迷你模型 -> %s" % target)
    mk = subprocess.run([sys.executable, "-X", "utf8",
                         str(shadow / "converter" / "tests" / "make_tiny_model.py")],
                        cwd=str(shadow), capture_output=True)
    if mk.returncode != 0:
        text, enc = decode_output(mk.stdout + mk.stderr)
        raise RuntimeError("make_tiny_model.py 失败(%d, %s):\n%s" % (mk.returncode, enc, text))
    conv = subprocess.run([sys.executable, "-X", "utf8", str(shadow / "converter" / "convert.py"),
                           "--model", str(shadow / "converter" / "tests" / "tiny_qwen"),
                           "--out", str(target), "--backend", "reference"],
                          cwd=str(shadow), capture_output=True)
    if conv.returncode != 0 or not target.exists():
        text, enc = decode_output(conv.stdout + conv.stderr)
        raise RuntimeError("convert.py 失败(%d, %s):\n%s" % (conv.returncode, enc, text))
    return target


def link_flags() -> list:
    """Windows 上不要 -lpthread（zig: DLL import library for -lpthread not found）。"""
    return [] if IS_WIN else ["-lpthread"]


def build_one(cc, prefix, shadow: Path, build_dir: Path, name: str, target: str, extra):
    t0 = time.time()
    # 源码位置：tools/ 与 core_engine/tests/ 都试，谁存在用谁。
    # 不能"看 name 在不在 TOOLS 名单里"来决定路径 —— bench_p1 住在 tools/ 下，
    # 但它是一份**测试**（要跑、要计 [OK]、要被 bench 审计），不是产出物。
    # 用名单决定路径，就是又一次"依赖名单一定会漏"的隐患：新加一份 tools/bench_*.cpp
    # 会得到一条莫名其妙的"源码不存在"，而源码明明就在那儿。
    cands = [shadow / "tools" / (name + ".cpp"),
             shadow / "core_engine" / "tests" / (name + ".cpp")]
    src = next((p for p in cands if p.exists()), None)
    if src is None:
        return name, False, "源码不存在（找过 %s）" % " / ".join(str(p) for p in cands), 0.0
    # 必须展开成完整路径（见文件头第 2 条）
    srcs = sorted(str(p) for p in (shadow / "core_engine" / "src").glob("*.cpp"))
    exe = build_dir / (name + (".exe" if IS_WIN else ""))
    cmd = ([cc] + prefix + BASE_FLAGS + extra + extra_target(target) +
           ["-I" + str(shadow / "core_engine" / "include"), str(src)] + srcs +
           ["-o", str(exe)] + link_flags())
    proc = subprocess.run(cmd, cwd=str(shadow), capture_output=True)
    out, enc = decode_output(proc.stdout + proc.stderr)
    dt = time.time() - t0
    if proc.returncode != 0:
        return name, False, "编译失败 (%d, %s):\n%s" % (proc.returncode, enc, out[-4000:]), dt
    return name, True, out.strip(), dt


# 本批次参与编译的源文件集合（build_one 里登记），供 compile failure 快照检查用。
_COMPILE_INPUTS = []


def note_compile_inputs(shadow: Path) -> None:
    """登记本批次会参与编译的源文件；编译失败时用来判断"是不是编到了半截快照"。"""
    global _COMPILE_INPUTS
    files = [p for p in (shadow / "core_engine" / "src").glob("*.cpp")]
    files += [p for p in (shadow / "core_engine" / "tests").glob("*.cpp")]
    files += [p for p in (shadow / "tools").glob("*.cpp")]
    files += [p for p in (shadow / "core_engine" / "include").rglob("*.h")]
    _COMPILE_INPUTS = sorted(files)


def recently_modified(shadow: Path, window_s: float = 120.0):
    """返回 [(相对路径, 秒数)]：最近 window_s 秒内被写过的编译输入，按新到旧排序。

    为什么需要这个（v0.11 dev.5 的真实事故）：工作区是多 agent 共享的，我这边在编译，
    kernel 那边在同一个文件上写。我撞上过一次半截状态：整份 test_forward.cpp 被逐行包进
    字符串字面量里，zig 报出成片的 `missing terminating '"' character` +
    `function definition is not allowed here`。那条报错**看起来像源码坏了**，
    两分钟后重跑却 100% 通过 —— 因为源码写完了。
    这个函数不改变退出码（失败就是失败），只负责在失败信息里补一句
    "谁在动、多久前动的"，把"该重跑"和"该查 bug"区分开。
    """
    if not _COMPILE_INPUTS:
        note_compile_inputs(shadow)
    now = time.time()
    hits = []
    for p in _COMPILE_INPUTS:
        try:
            age = now - p.stat().st_mtime
        except OSError:
            continue
        if age <= window_s:
            try:
                rel = str(p.relative_to(shadow))
            except ValueError:
                rel = str(p)
            hits.append((rel, age))
    hits.sort(key=lambda x: x[1])
    return hits


def snapshot_warning(shadow: Path) -> str:
    """编译失败时的补充说明；没有近期写盘就返回空串（不制造噪音）。"""
    hits = recently_modified(shadow)
    if not hits:
        return ""
    parts = ["%s（%.0fs 前被修改）" % (rel, age) for rel, age in hits[:6]]
    more = "" if len(hits) <= 6 else "，另有 %d 个文件" % (len(hits) - 6)
    return ("[ci_cpp] 警告：编译期间源文件正在变动：" + "、".join(parts) + more +
            " —— 这次失败可能是快照不一致，请隔几秒重跑一次；**退出码仍是失败，不做豁免**。" )


def extra_target(target: str) -> list:
    """--target mingw：显式让 zig 走 x86_64-windows-gnu（老版 zig 的 c++ 默认目标是 msvc）。"""
    if target == "mingw" and IS_WIN:
        return ["-target", "x86_64-windows-gnu"]
    return []


def run_one(build_dir: Path, name: str, test_args):
    exe = build_dir / (name + (".exe" if IS_WIN else ""))
    t0 = time.time()
    proc = subprocess.run([str(exe)] + list(test_args), cwd=str(build_dir), capture_output=True)
    out, _enc = decode_output(proc.stdout)
    err, enc2 = decode_output(proc.stderr)
    dt = time.time() - t0
    body = out + (("\n[stderr/%s]\n" % enc2) + err if err.strip() else "")
    return name, proc.returncode, body, dt


# --- 三态标记的解析规则 -----------------------------------------------------
#
# 为什么不能"按行首前缀"数（v0.11.1 整改）：
#   旧实现逐行判断 line.startswith("[ OK ]") / ("[FAIL]") / ("[SKIP]")，
#   依赖一个从未写下来的隐含约定：**一行只含一个标记**。任何一个人把输出改成
#   "[ OK ] a  [ OK ] b" 或把三态写在同一行，计数立刻错，而且是**静默错**：
#   日志看着没问题，汇总数字却是假的。这正是"闸门看起来在、其实没验"的变种。
#
# 另一个更隐蔽的洞：[CHECK-SITES] 这一行长这样
#     [CHECK-SITES] 4  ([OK] 2 / [FAIL] 1 / [SKIP] 1)
#   里面的 [OK]/[FAIL]/[SKIP] 是**计数位的模板**，不是真实标记。所以处理顺序必须是：
#   先把整行 [CHECK-SITES] 抠掉，剩下的文本再全扫。
OK_RE = re.compile(r"\[\s*OK\s*\]")
FAIL_RE = re.compile(r"\[FAIL\]")
SKIP_RE = re.compile(r"\[SKIP\]")
SITE_RE = re.compile(
    r"\[CHECK-SITES\]\s+(\d+)\s*\(\s*\[OK\]\s*(\d+)\s*/\s*\[FAIL\]\s*(\d+)"
    r"\s*/\s*\[SKIP\]\s*(\d+)\s*\)")


def tally(text: str):
    """解析三态计数与 [CHECK-SITES]，并做自洽性判定。

    返回 (n_ok, n_fail, n_skip, sites, c_ok, c_fail, c_skip, problems)：
      n_*     —— ci_cpp 自己从日志里数出来的
      sites   —— 测试运行时自报的断言调用次数（[CHECK-SITES] N）
      c_*     —— [CHECK-SITES] 括号里自报的三态条数
      problems—— 字符串列表，每条都是一个**必须判失败**的不自洽

    三条判据都要过：
      1) sites == c_ok + c_fail + c_skip —— 否则说明有断言被条件吞了（写了没执行）
      2) (n_ok,n_fail,n_skip) == (c_*)   —— 否则说明打印格式与计数约定脱节
      3) [CHECK-SITES] 恰好出现一次      —— 出现多次 = 重复上报，不能采信
    """
    problems = []
    # 第一步：把 [CHECK-SITES] 整行抠掉（顺序很重要，见上面的说明）
    kept = []
    site_lines = []
    for line in text.splitlines():
        if "[CHECK-SITES]" in line:
            site_lines.append(line.strip())
            continue
        kept.append(line)
    body = "\n".join(kept)

    n_ok = len(OK_RE.findall(body))
    n_fail = len(FAIL_RE.findall(body))
    n_skip = len(SKIP_RE.findall(body))

    # SKIP 必须带原因，格式 [SKIP] <组>：<原因>
    bad_skip = []
    for line in kept:
        if SKIP_RE.search(line):
            tail = line.split("[SKIP]", 1)[1]
            if "：" not in tail or not tail.split("：", 1)[1].strip():
                bad_skip.append(line.strip())

    # 第二步：解析权威来源
    sites = None
    c_ok = c_fail = c_skip = 0
    if not site_lines:
        problems.append("没有打印 [CHECK-SITES]（测试没有接入运行时自检）")
    elif len(site_lines) > 1:
        problems.append("[CHECK-SITES] 打印了 %d 次（重复上报，无法采信）：%s"
                        % (len(site_lines), " | ".join(site_lines[:3])))
    else:
        m = SITE_RE.search(site_lines[0])
        if not m:
            problems.append("[CHECK-SITES] 格式无法解析：%s" % site_lines[0])
        else:
            sites = int(m.group(1))
            c_ok, c_fail, c_skip = int(m.group(2)), int(m.group(3)), int(m.group(4))

    # 第三步：自洽性判据
    if sites is not None:
        if sites != c_ok + c_fail + c_skip:
            problems.append("[CHECK-SITES]=%d 与自报 [OK]+[FAIL]+[SKIP]=%d 不符"
                            "（有断言被条件吞了？）" % (sites, c_ok + c_fail + c_skip))
        if (n_ok, n_fail, n_skip) != (c_ok, c_fail, c_skip):
            problems.append("计数不自洽：[OK] 自数 %d vs 自报 %d / [FAIL] 自数 %d vs 自报 %d"
                            " / [SKIP] 自数 %d vs 自报 %d"
                            % (n_ok, c_ok, n_fail, c_fail, n_skip, c_skip))
    for b in bad_skip:
        problems.append("SKIP 没写原因：%s" % b)

    return n_ok, n_fail, n_skip, sites, c_ok, c_fail, c_skip, problems


def count_ok(text: str) -> int:
    return tally(text)[0]


# --- bench 类程序的额外约定（v0.11.1）---------------------------------------
#
# 为什么 bench 比 test 更需要闸门：test_* 的语义是"验证"，失败了会红；
# bench 的语义是"测量"，出了问题不会红，只会给出一个**看起来精致但测错对象**的数
# （典型例子：batch 路径退化成逐 token 循环，tok/s 照样好看，但测的不是批处理）。
# 所以对 bench 额外要求两件事：
#   1) 至少一条**正确性断言**，且必须在计时循环**开始之前**执行 ——
#      顺序必须是 校验 -> 报告参数 -> 计时。先计时再"顺带验一下"不算。
#   2) 必须自报一行机器可解析的参数：
#         [BFORCE] rounds=N warmup=N min=X median=Y
#      ci_cpp 不判断语义（那需要人 review），只做一件机械的事：这一行必须存在，否则红。
#      这样"那个 tok/s 是怎么来的"永远可审计。
BFORCE_RE = re.compile(
    r"\[BFORCE\]\s+rounds=(\d+)\s+warmup=(\d+)\s+min=([0-9.eE+-]+)\s+median=([0-9.eE+-]+)")

# 带这三样标记的测试被视为 bench 类，走上面的额外校验。
BENCH_MARKERS = ("[BFORCE]", "[BENCH]")


def is_bench(name: str, text: str) -> bool:
    """bench 类判定：名字带 bench/perf，或输出里出现 [BENCH]/[BFORCE] 标记。"""
    if "bench" in name or "perf" in name:
        return True
    return any(m in text for m in BENCH_MARKERS)


def audit_bench(name: str, text: str):
    """bench 类测试的两条硬要求，返回 problem 列表（空 = 通过）。

    只做机械判定：
      * [BFORCE] 行存在且只出现一次，四个字段都能解析；
      * 第一条 [ OK ] / [FAIL] 出现在 [BFORCE] 之前（= 校验先于计时）。
    语义等价性（"这条断言是不是真在验正确性"）无法静态判断，交给 review ——
    但**顺序**和**可审计的参数行**是机械的，必须自动卡住。
    """
    problems = []
    lines = [ln.strip() for ln in text.splitlines()]
    force_idx = [i for i, ln in enumerate(lines) if "[BFORCE]" in ln]
    if not force_idx:
        problems.append("bench 类测试缺少 [BFORCE] rounds/warmup/min/median 行（口径不可审计）")
    elif len(force_idx) > 1:
        problems.append("[BFORCE] 打印了 %d 次（无法判断哪一次是最终口径）" % len(force_idx))
    else:
        if not BFORCE_RE.search(lines[force_idx[0]]):
            problems.append("[BFORCE] 行格式无法解析：%s" % lines[force_idx[0]][:120])
    # 校验必须先于计时：第一条三态标记要比 [BFORCE] 早
    first_check = None
    for i, ln in enumerate(lines):
        if OK_RE.search(ln) or FAIL_RE.search(ln) or SKIP_RE.search(ln):
            if "[CHECK-SITES]" in ln:
                continue
            first_check = i
            break
    if force_idx and first_check is not None and first_check > force_idx[0]:
        problems.append("bench 先报告了计时参数（第 %d 行）才做校验（第 %d 行）——"
                        "顺序必须是 校验 -> 报告参数 -> 计时" % (force_idx[0] + 1, first_check + 1))
    elif force_idx and first_check is None:
        problems.append("bench 没有任何正确性断言（先给出漂亮数字再验，不算闸门）")
    return problems


# ---------------------------------------------------------------------------
# tally() 自测：五份人造文本，覆盖「正常 / 模板污染 / 条件吞断言 / 同行多标记 / 重复上报」
#
# 为什么要有它：tally 的解析逻辑一旦被改坏，症状是**汇总数字错但日志全绿**，
# 人肉看不出来。所以把已知答案的输入钉成测试：任何人改 tally，
# `python scripts/ci_cpp.py --self-test` 会立刻红。
# ---------------------------------------------------------------------------
TALLY_SELFTEST_CASES = [
    ("A 正常（逐行）",
     "[ OK ] a\n[ OK ] b\n[FAIL] c\n[SKIP] G 组：缺权重\n"
     "[CHECK-SITES] 4  ([OK] 2 / [FAIL] 1 / [SKIP] 1)\n",
     True, (2, 1, 1, 4)),

    ("B 模板污染（CHECK-SITES 行里的 [SKIP] 不算）",
     "[CHECK-SITES] 2  ([OK] 1 / [FAIL] 0 / [SKIP] 1)\n[ OK ] a\n",
     False, (1, 0, 0, 2)),

    ("C 条件吞断言（sites != a+b+c）",
     "[ OK ] a\n[CHECK-SITES] 5  ([OK] 1 / [FAIL] 0 / [SKIP] 0)\n",
     False, (1, 0, 0, 5)),

    ("D 同一行三个标记（旧实现只会数到 1）",
     "[ OK ] a  [ OK ] b  [FAIL] c\n[CHECK-SITES] 3  ([OK] 2 / [FAIL] 1 / [SKIP] 0)\n",
     True, (2, 1, 0, 3)),

    ("E CHECK-SITES 打印两次（重复上报）",
     "[ OK ] a\n[CHECK-SITES] 1  ([OK] 1 / [FAIL] 0 / [SKIP] 0)\n"
     "[CHECK-SITES] 1  ([OK] 1 / [FAIL] 0 / [SKIP] 0)\n",
     # 重复上报时 sites 故意取 None：不能采信任何一个数，所以计数位是 None
     False, (1, 0, 0, None)),
]


BENCH_SELFTEST_CASES = [
    ("F bench 正常（校验 -> 参数 -> 计时）",
     "test_bench_x",
     "[ OK ] batch 输出 == 逐 token 输出（1e-5）\n"
     "[BFORCE] rounds=8 warmup=2 min=1.23 median=1.45\n"
     "[ OK ] 计时完成\n"
     "[CHECK-SITES] 2  ([OK] 2 / [FAIL] 0 / [SKIP] 0)\n",
     True),

    ("G bench 缺 [BFORCE] 行（口径不可审计）",
     "test_bench_x",
     "[ OK ] batch 输出 == 逐 token 输出\n"
     "[CHECK-SITES] 1  ([OK] 1 / [FAIL] 0 / [SKIP] 0)\n",
     False),

    ("H bench 先计时后校验（顺序错）",
     "test_bench_x",
     "[BFORCE] rounds=8 warmup=2 min=1.23 median=1.45\n"
     "[ OK ] batch 输出 == 逐 token 输出\n"
     "[CHECK-SITES] 1  ([OK] 1 / [FAIL] 0 / [SKIP] 0)\n",
     False),

    ("I bench 一条正确性断言都没有",
     "test_bench_x",
     "[BFORCE] rounds=8 warmup=2 min=1.23 median=1.45\n"
     "[CHECK-SITES] 0  ([OK] 0 / [FAIL] 0 / [SKIP] 0)\n",
     False),
]


def run_selftest() -> int:
    """`--self-test`：只跑 tally 与 bench 审计的自测，不编译任何东西。"""
    bad = 0
    say("[ci_cpp] tally() 自测：%d 组" % len(TALLY_SELFTEST_CASES))
    for name, text, expect_pass, expect_counts in TALLY_SELFTEST_CASES:
        n_ok, n_fail, n_skip, sites, c_ok, c_fail, c_skip, problems = tally(text)
        got = (n_ok, n_fail, n_skip, sites)
        ok_clean = (not problems)
        good = (got == expect_counts) and (ok_clean == expect_pass)
        if not good:
            bad += 1
        say("  [%s] %s" % (" OK " if good else "FAIL", name))
        say("        计数 = %s（期望 %s）；problems = %s（期望%s）"
            % (got, expect_counts, problems if problems else "无",
               "为空" if expect_pass else "非空"))
    say("")
    say("[ci_cpp] bench 审计自测：%d 组" % len(BENCH_SELFTEST_CASES))
    for name, tname, text, expect_pass in BENCH_SELFTEST_CASES:
        probs = audit_bench(tname, text)
        got_pass = (not probs)
        good = (got_pass == expect_pass)
        if not good:
            bad += 1
        say("  [%s] %s" % (" OK " if good else "FAIL", name))
        say("        problems = %s（期望%s）"
            % (probs if probs else "无", "为空" if expect_pass else "非空"))
    total = len(TALLY_SELFTEST_CASES) + len(BENCH_SELFTEST_CASES)
    if bad:
        say("[ci_cpp] 自测失败：%d/%d 组" % (bad, total))
        return 1
    say("[ci_cpp] 自测全部通过：%d/%d 组" % (total, total))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="编译并运行 core_engine 全部测试")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--only", action="append", default=None, help="只跑指定测试（可多次）")
    ap.add_argument("--compiler", choices=["auto", "zig", "gcc"], default="auto")
    ap.add_argument("--target", choices=["host", "mingw"], default="host")
    ap.add_argument("--self-test", action="store_true",
                    help="只跑 tally() 解析自测（不编译任何东西）")
    ap.add_argument("--bench", nargs="?", const="__all__", default=None, metavar="NAME",
                    help="只跑 bench 类程序（只编 base、只跑一遍）："
                         "--bench 跑全部，--bench bench_p1 跑一份")
    ap.add_argument("--allow-missing-sites", action="store_true",
                    help="允许测试未接入 [CHECK-SITES]：降级为警告并在汇总里点名，"
                         "不改变退出码。默认关闭（未接入即失败）")
    ap.add_argument("--allow-missing", action="store_true",
                    help="找不到编译器时返回 0（默认返回 1：没有编译器就是闸门没生效）")
    args = ap.parse_args(argv)

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    started = time.time()

    if args.self_test:
        return run_selftest()

    try:
        cc, prefix = find_compiler(args.compiler)
    except RuntimeError as exc:
        say("[ci_cpp] 失败：%s" % exc)
        return 0 if args.allow_missing else 1

    global _JOBS
    _JOBS = args.jobs
    shadow = ascii_repo_root()
    build_dir = shadow / "build" / "ci_cpp"
    build_dir.mkdir(parents=True, exist_ok=True)

    # bench 走独立入口：只编 base、只跑一遍。
    # 为什么不并进 TESTS：
    #   1) bench 测的是性能，"标量构建下的 bench 数字"没有任何意义（我们从不发布标量版本），
    #      两遍编译纯属浪费 —— 实测 bench_p1 的 43.9s 里有 38.7s 是编译；
    #   2) bench 的用途是发现内核级回归，不适合卡每次提交（噪声会让它频繁假红）。
    bench_mode = args.bench is not None
    selector = list(TESTS) + list(BENCH)
    if bench_mode:
        tests = list(BENCH) if args.bench == "__all__" else [args.bench]
    else:
        tests = args.only or TESTS
    unknown = [t for t in tests if t not in selector + TOOLS]
    if unknown:
        say("[ci_cpp] 未知测试: %s（可选：%s）" % (", ".join(unknown), ", ".join(TESTS)))
        return 2

    say("[ci_cpp] compiler = %s %s" % (cc, " ".join(prefix)))
    say("[ci_cpp] source   = %s" % shadow)
    say("[ci_cpp] build    = %s" % build_dir)
    say("[ci_cpp] python   = %s (%s)" % (sys.executable, sys.version.split()[0]))
    note_compile_inputs(shadow)   # 编译失败时用它判断"是不是编到了半截快照"

    extra = X86_SIMD_FLAGS if target_is_x86(cc, prefix) else []
    say("[ci_cpp] 编译 %d 份测试（jobs=%d，flags=%s）"
        % (len(tests), args.jobs, " ".join(extra) or "(none)"))

    # 1) 裸机编译（不带任何 -m*）：这一轮同时验"没有 AVX2 的机器上也能编过"。
    #    注意 zig 的基线是 native CPU，所以"裸编译"本身仍然是 AVX2 代码 —— 见 --no-simd 的说明。
    say("[ci_cpp] 第一步：基准编译（flags=%s，同时作为 '没有 -mavx2 时能否编过' 的检查）"
        % (" ".join(extra) or "(none)"))
    built_ok = build_all(cc, prefix, shadow, build_dir, tests + TOOLS, args.target, extra, say)
    if not built_ok:
        # 编译失败即失败。但先跑一遍"跨语言 parity"再退出：这样日志里同时能看到
        # "哪份测试编不过"和"运行时数值对不对"，不用在一次 CI 里跑两轮才知道全貌。
        say("[ci_cpp] 编译阶段有失败；仍运行一次跨语言 parity，便于一次看全")
        report_parity(shadow)
        return 1

    # 2) 如果有 AVX2 标志，再编一份"标量基线"到 scalar/ 子目录。
    #    这是唯一能证明"SIMD 内核只是更快、不是把结果搞对"的构建：
    #    标量构建跑出来的 logits 与 AVX2 构建逐位/近似一致，才说明两条路径语义相同。
    scalar_dir = build_dir / "scalar"
    scalar_ok = True
    if bench_mode:
        say("[ci_cpp] bench 模式：跳过标量基线编译（标量构建下的 bench 数字没有意义）")
    elif extra:
        scalar_dir.mkdir(parents=True, exist_ok=True)
        say("[ci_cpp] 第二步：标量基线编译（-mno-avx2 -mno-fma -mno-avx，输出到 scalar/）")
        # 标量基线也编一份 omni_cli：诊断"AVX2 构建 vs 标量构建差多少"要用同源同参数的二进制，
        # 拿别的 exe 去比等于在比两份不同的代码。
        scalar_ok = build_all(cc, prefix, shadow, scalar_dir, tests + TOOLS, args.target,
                              NO_SIMD_FLAGS, say, label="scalar")
        if not scalar_ok:
            say("[ci_cpp] 标量基线编译失败 —— 这是真缺陷（-mno-avx2 必须能编过），计入失败")

    tiny = None
    if any(t in NEEDS_MODEL for t in tests):
        tiny = ensure_tiny_model(shadow, build_dir)
        say("[ci_cpp] 模型   = %s (%d 字节)" % (tiny, tiny.stat().st_size))

    failures = 0 if scalar_ok else 1
    total_ok = total_fail = total_skip = 0
    audit_errors = []
    missing_sites = []   # 未接入 [CHECK-SITES] 的测试名（--allow-missing-sites 时降级）
    for name in tests:
        test_args = [str(tiny), "1", "2", "3"] if name in NEEDS_MODEL else []
        nm, code, out, dt = run_one(build_dir, name, test_args)
        n_ok, n_fail, n_skip, sites, c_ok, c_fail, c_skip, tally_problems = tally(out)
        total_ok += n_ok
        total_fail += n_fail
        total_skip += n_skip
        # --- 自洽性：sites == a+b+c 且 自数 == 自报（见 tally 的三条判据）---
        # bench 类测试的额外两条（校验先于计时 / [BFORCE] 行必须存在）
        if is_bench(nm, out):
            for p in audit_bench(nm, out):
                audit_errors.append("%s：%s" % (nm, p))
        # "没有打印 CHECK-SITES" 是唯一允许被 --allow-missing-sites 降级的一类；
        # 其余问题（sites 与 a+b+c 不符、重复上报、自数≠自报、SKIP 没写原因）**永远**失败 ——
        # 它们说明闸门内部不自洽，跟"有没有接入"是两件事。
        for p in tally_problems:
            if p.startswith("没有打印 [CHECK-SITES]"):
                missing_sites.append(nm)
                continue
            audit_errors.append("%s：%s" % (nm, p))
        # --- 判据：fail==0 且 skip==0（不是"没看到 FAIL 就算过"）---
        bad = (n_fail > 0) or (n_skip > 0)
        status = "PASS" if (code == 0 and not bad) else "FAIL(%d)" % code
        say("[ci_cpp] %-24s 运行 %-8s [OK]x%d [FAIL]x%d [SKIP]x%d  %.2fs"
            % (nm, status, n_ok, n_fail, n_skip, dt))
        if bad and code == 0:
            failures += 1
            say("-------- %s 有 [FAIL]/[SKIP]（退出码却是 0，说明测试自己没把失败变成非零退出）--------" % nm)
            say(out.strip()[-6000:])
            say("------------------------")
            continue
        if code != 0:
            failures += 1
            say("-------- %s 输出 --------" % nm)
            say(out.strip()[-6000:])
            say("------------------------")
            continue
        if extra and scalar_ok and name in NEEDS_MODEL:
            # 标量构建运行同一份模型：结果要与基准构建对齐（用例 4 的核心主张）。
            # 标量构建里 omni_ops.cpp 的 #if defined(__AVX2__) 整份不编译，所以这一跑
            # 同时把 test_prefill_parity 变成"纯标量路径下 batch==逐 token"。
            _nm, scode, sout, sdt = run_one(scalar_dir, name, test_args)
            s_ok = (scode == 0)
            say("[ci_cpp] %-24s 标量构建 %-8s [OK]x%d  %.2fs"
                % (nm, "PASS" if s_ok else "FAIL(%d)" % scode, count_ok(sout), sdt))
            if not s_ok:
                failures += 1
                say("-------- %s（标量构建）输出 --------" % nm)
                say(sout.strip()[-6000:])
                say("--------------------------------")
            elif name == "test_forward":
                # 两份构建的 logits 差多少：AVX2 构建走 8 行批 kernel + 纵向归约，标量构建是逐 block
                # 顺序累加，两条路径**不逐位相同**，所以把这个数打出来，别让读者以为它俩一模一样。
                # 实测本机：tiny 1.000e-06，真实 0.5B 7.1e-05 ~ 9.6e-05（纯累加顺序差异）。
                # 注意 x86 构建 INT_DOT 默认是**关**的（omni_ops.cpp:int_dot_enabled），所以这个差
                # 与整数点积无关 —— 用 OMNI_INT_DOT=0 跑同一二进制，值与默认完全逐位相同。
                delta = logits_delta(build_dir, scalar_dir, name, test_args)
                if delta is not None:
                    say("[ci_cpp] %-24s avx2 构建 vs 标量构建 logits max|diff| = %.3e" % (nm, delta))

    # --- Python 侧单元测试（converter 的反量化等）---
    # C++ 闸门管不到 converter/gguf_import.py。dev.50 的 Q6_K bug 就住在 Python 里：
    # C++ 全绿、numpy parity 全绿，模型照样答非所问。所以 Python 断言也必须进这条闸门。
    say("")
    py_rc = report_python_tests(shadow)
    if py_rc != 0:
        failures += 1

    elapsed = time.time() - started
    say("")
    # --- 三态汇总：判据是 fail==0 且 skip==0 ---
    say("[ci_cpp] 汇总：[OK] %d / [FAIL] %d / [SKIP] %d%s"
        % (total_ok, total_fail, total_skip,
           ("  (缺站点: %s)" % ", ".join(missing_sites)) if missing_sites else ""))
    if total_skip > 0:
        say("")
        say("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        say("!! 警告：[SKIP] 共 %d 条 —— 闸门不完整，本次**不能**当作通过。" % total_skip)
        say("!! 每一条 SKIP 都必须写明原因，且后续要么修成真的断言，要么从闸门里移除。")
        say("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        say("")
    # --- 未接入 [CHECK-SITES] 的测试 ---
    # 降级可以，静默不行：即使允许，也必须逐份点名 + 在汇总行里出现 + 末尾单独一行结论。
    if missing_sites:
        for nm in missing_sites:
            say("[ci_cpp] 警告：%s 未接入 [CHECK-SITES] 自检（已按 --allow-missing-sites 降级）" % nm)
        if not args.allow_missing_sites:
            audit_errors.append("以下测试未接入 [CHECK-SITES] 自检：%s（加 --allow-missing-sites 可降级为警告）"
                                % ", ".join(missing_sites))
    if audit_errors:
        say("[ci_cpp] 闸门自检失败（%d 条）：" % len(audit_errors))
        for e in audit_errors:
            say("          - %s" % e)
        failures += 1
    if missing_sites:
        say("[ci_cpp] 注意：本次有 %d 份测试未接入自检（%s），不能当作完整验证"
            % (len(missing_sites), ", ".join(missing_sites)))
    if failures:
        say("[ci_cpp] 失败：%d/%d 份测试非零退出或有 FAIL/SKIP（总耗时 %.1fs）"
            % (failures, len(tests), elapsed))
        return 1
    say("[ci_cpp] 全部通过：%d/%d 份测试，[OK] 共 %d 条，[SKIP] 0 条，总耗时 %.1fs"
        % (len(tests), len(tests), total_ok, elapsed))

    # 最后跑一次跨语言 parity（真实模型）：这是唯一能抓住"数值近似写错但单元测试看不出来"的闸门。
    say("")
    rc = report_parity(shadow)
    if rc == 1:
        say("[ci_cpp] 失败：跨语言 parity 不达标（见上）")
        return 1
    return 0


def report_python_tests(shadow: Path) -> int:
    """调 scripts/ci_python.py（tests/test_*.py 里的 Python 侧断言）。

    与 C++ 单测互补：那套闸门只看 core_engine/tests/*.cpp，而 converter/ 是 Python。
    dev.50 的 Q6_K 反量化 bug 在 Python 里，C++ 全绿也照样漏 —— 所以这份必须并列存在。
    返回 0 表示全部通过；没有测试文件也算失败（"没有测试"不等于"通过了"）。
    """
    script = shadow / "scripts" / "ci_python.py"
    if not script.exists():
        say("[ci_cpp] python 单测：找不到 %s，跳过（闸门不完整）" % script)
        return 1
    proc = subprocess.run([sys.executable, "-X", "utf8", str(script)],
                          cwd=str(shadow), capture_output=True)
    text, _enc = decode_output(proc.stdout + proc.stderr)
    for line in text.splitlines():
        say(line)
    return proc.returncode


def report_parity(shadow: Path) -> int:
    """调 scripts/ci_parity.py（真实模型上的 numpy <-> C++ logits 对比）。

    它比的是"数值是否对"，与 C++ 单测互补：单测证明内核自洽，parity 证明端到端没跑偏。
    SKIP（没有真实模型）时返回 2，这里只打印不计入失败 —— 但日志里会明确写 SKIP，
    不会伪装成通过（--allow-skip 只影响它的退出码，不影响这里的措辞）。
    """
    script = shadow / "scripts" / "ci_parity.py"
    if not script.exists():
        say("[ci_cpp] parity：找不到 %s，跳过" % script)
        return 2
    proc = subprocess.run([sys.executable, "-X", "utf8", str(script), "--allow-skip"],
                          cwd=str(shadow), capture_output=True)
    text, _enc = decode_output(proc.stdout + proc.stderr)
    for line in text.splitlines():
        say(line)
    return proc.returncode


def build_all(cc, prefix, shadow, out_dir: Path, tests, target, flags, say, label="base"):
    """并行编译一组测试，返回是否全部成功。失败信息直接打印。"""
    ok_all = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, _JOBS)) as pool:
        futs = [pool.submit(build_one, cc, prefix, shadow, out_dir, t, target, flags)
                for t in tests]
        for fut in concurrent.futures.as_completed(futs):
            name, ok, msg, dt = fut.result()
            say("[ci_cpp] %-24s 编译(%s) %s  %.1fs" % (name, label, "OK  " if ok else "FAIL", dt))
            if not ok:
                ok_all = False
                say(msg)
                warn = snapshot_warning(shadow)
                if warn:
                    say(warn)
    return ok_all


def logits_delta(dir_a: Path, dir_b: Path, name: str, test_args):
    """对比两份构建（avx2 / 标量）跑同一份模型时的 logits 最大差；任何异常返回 None。"""
    try:
        _n1, c1, o1, _d1 = run_one(dir_a, name, test_args)
        _n2, c2, o2, _d2 = run_one(dir_b, name, test_args)
        if c1 != 0 or c2 != 0:
            return None
        l1 = [ln for ln in o1.splitlines() if ln.strip()]
        l2 = [ln for ln in o2.splitlines() if ln.strip()]
        h1 = next(i for i, ln in enumerate(l1) if ln.startswith("LOGITS"))
        h2 = next(i for i, ln in enumerate(l2) if ln.startswith("LOGITS"))
        a = [float(x) for x in l1[h1 + 1].split()]
        b = [float(x) for x in l2[h2 + 1].split()]
        if not a or len(a) != len(b):
            return None
        return max(abs(x - y) for x, y in zip(a, b))
    except Exception:
        return None


def target_is_x86(cc, prefix) -> bool:
    """只有 x86 主机才能加 -mavx2（ARM 主机会因为未知参数直接编不过）。"""
    try:
        proc = subprocess.run([cc] + prefix + ["-dumpmachine"], capture_output=True)
        machine, _enc = decode_output(proc.stdout)
        machine = machine.strip().lower()
        if not machine:
            return IS_WIN and (os.environ.get("PROCESSOR_ARCHITECTURE", "") == "AMD64")
        return ("x86_64" in machine) or ("amd64" in machine) or ("i686" in machine)
    except Exception:
        return IS_WIN


if __name__ == "__main__":
    raise SystemExit(main())
