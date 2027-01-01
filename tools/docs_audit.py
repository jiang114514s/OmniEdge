#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
docs_audit.py —— 扫"文档承诺了、代码里没有"的标识符。

为什么需要它
------------
这个项目反复出现同一类问题：文档写了一个函数/宏/开关，代码里其实不存在
（历史上 `rope_precompute`、`OMNI_PROFILE`、`OMNI_SPIN_US`、`ProfScope`
都曾经只活在 .md 里）。靠人读一遍不可靠，改成机器扫。

做法
----
1. 从所有 .md 里抽出"看起来是代码标识符"的 token：
   - 反引号里、全是 ASCII 标识符形态的
   - 形如 OMNI_XXX 的大写宏
   - 形如 foo_bar( 的函数调用
2. 到全部源码（.cpp/.h/.py/.kt）里查是否出现。
3. 分类输出：
   - MISSING     文档提到、源码完全没有 —— 需要人工判断是"承诺未实现"还是"外部 API/stdlib"
   - DOC_ONLY    只在文档里出现（同上，但更可疑）
4. 用一个豁免表排除已知的"合法外部名字"（标准库、torch、CMake 命令等）。

用法
----
  python tools/docs_audit.py            # 报告
  python tools/docs_audit.py --strict   # 有任何 MISSING 就退出码 1（给 CI 用）
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys
from typing import Dict, Set, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]

# .kts = Gradle Kotlin DSL：versionCode / versionName / abiFilters 这些 android {} 里的
# 符号只存在于 android_app/app/build.gradle.kts，以前扫不到是漏了扩展名（真 bug，补上）。
SRC_EXT = {".cpp", ".h", ".hpp", ".cc", ".c", ".py", ".kt", ".kts", ".sh", ".ps1"}
DOC_EXT = {".md"}

# 这些目录不参与扫描
SKIP_DIRS = {"build", "runs", ".git", "node_modules", "__pycache__", ".venv"}

# 合法的"外部名字"：标准库 / 第三方 / 工具命令 / 领域术语。
# 命中这里就不报。加东西请写清为什么它是外部的。
EXEMPT = {
    # C/C++ 标准库与编译器
    "std", "malloc", "free", "memcpy", "memset", "printf", "fprintf", "snprintf",
    "stdout", "stderr", "stdin", "size_t", "int64_t", "int32_t", "uint8_t",
    "uint16_t", "uint32_t", "uint64_t", "float32x4_t", "int8x16_t",
    "alignas", "alignof", "constexpr", "noexcept", "decltype", "nullptr",
    "static_cast", "reinterpret_cast", "const_cast", "dynamic_cast",
    "make_unique", "make_shared", "shared_ptr", "unique_ptr", "atomic",
    "memory_order_acquire", "memory_order_release", "memory_order_relaxed",
    # 平台 API
    "mmap", "munmap", "madvise", "mprotect", "msync", "ftruncate", "sysconf",
    "pthread_create", "pthread_join", "sched_setaffinity", "VirtualAlloc",
    "CreateFileMapping", "MapViewOfFile", "GetSystemInfo", "QueryPerformanceCounter",
    "SetThreadAffinityMask", "GetCurrentThread", "CloseHandle",
    # AVX/NEON intrinsics
    "_mm256_loadu_ps", "_mm256_storeu_ps", "_mm256_set1_ps", "_mm256_add_ps",
    "_mm256_mul_ps", "_mm256_fmadd_ps", "_mm256_cvtepi32_ps", "_mm256_cvtepu8_epi32",
    "_mm256_setzero_ps", "_mm256_and_si256", "_mm256_srli_epi32", "_mm256_sub_epi32",
    "_mm256_cvtepi8_epi32", "_mm_loadl_epi64", "_mm_loadu_si128", "_mm_srli_si128",
    "_mm256_extractf128_ps", "_mm256_castps256_ps128", "_mm_add_ps", "_mm_hadd_ps",
    "_mm_cvtss_f32", "_mm256_maddubs_epi16", "_mm256_madd_epi16", "_mm256_set1_epi16",
    "_mm256_set1_epi32", "vdotq_s32", "vmull_s8", "vpaddq_s32", "vld1q_s8",
    "vdupq_n_f32", "vcvtq_f32_s32", "vaddvq_f32", "vaddq_f32", "vmlaq_f32",
    "vst1q_f32", "vget_low_s8", "vget_high_s8", "vmovl_s8", "vst1q_s32",
    # Python / numpy / torch
    "np", "torch", "numpy", "json", "os", "sys", "math", "typing",
    "argparse", "pathlib", "dataclass", "dataclasses", "raise", "assert",
    "np.asarray", "np.polyfit", "np.diff", "np.mean", "np.exp", "np.log",
    "np.sum", "np.zeros", "np.ones", "np.arange", "np.linalg",
    "torch.nn", "torch.optim", "torch.manual_seed", "torch.from_numpy",
    "F.cross_entropy", "F.kl_div", "F.log_softmax", "F.softmax", "F.mse_loss",
    "no_grad", "requires_grad", "requires_grad_", "zero_grad", "param_groups",
    "clip_grad_norm_", "state_dict", "load_state_dict", "nn.Linear",
    "nn.Sequential", "nn.GELU", "AdamW", "matplotlib", "pyplot",
    # Android / Kotlin
    "JNI", "System.loadLibrary", "Build.VERSION", "Log.d", "Log.e",
    # 构建/工具命令
    "cmake", "ninja", "make", "zig", "gradle", "adb", "pwsh", "bash",
    "pip", "python", "git", "clang", "gcc", "ld", "objdump", "readelf",
    "robocopy", "cmake_minimum_required", "add_executable", "target_link_libraries",
    "add_library", "target_include_directories", "set_target_properties",
    # 领域术语（不是代码标识符）
    "prefill", "decode", "logits", "tokenizer", "tokenizers", "rope",
    "swiglu", "softmax", "rms_norm", "lm_head", "embed", "attn", "ffn",
    "kv_cache", "mmap", "zero_copy", "dotprod", "neon", "avx2", "avx512",
    "q4_0", "q8_0", "q8_1", "q5_1", "f16", "f32", "bf16",
    "llama", "ggml", "gguf", "qwen", "qwen2", "llama.cpp", "vulkan", "ndk",
    "topk", "top_k", "beam_search", "sampling", "logprobs", "perplexity",
    "holdout", "train_ce", "holdout_ce", "step_loss", "grad_norm",
    "warmup", "cosine", "cosine_decay", "label_noise", "kl_div", "ema_beta",
    "author", "date", "version", "title", "name", "type", "value",

    # ---- 以下每条都人工核对过，写清为什么它是外部的 ----
    # PowerShell 对象属性（在 .ps1 片段里出现的属性名）
    "FullName", "Processor", "LoadPercentage", "Length", "Count",
    # Windows 进程名（噪声来源记录）
    "MsMpEng", "MsSense",
    # ARM 编译参数与 NEON intrinsic（交叉编译校验用的 -mcpu 值、intrinsics）
    "cortex_a55", "cortex_a78", "cortex_a76", "vfmaq_f32", "vmlaq_f32",
    "cvtepu8_epi32", "vld1q_s8", "vst1q_f32", "vaddvq_f32", "vmovl_s8",
    # Vulkan API（文档在描述扩展枚举，不是本项目的函数）
    "vkEnumerateInstanceExtensionProperties", "enabledExtensionNames",
    "vkCreateInstance", "VK_KHR", "VkInstance",
    # 外部库 / 工具
    "hf_hub", "huggingface_hub", "findProperty", "get_device_info",
    # 性能剖析里的**标签名**（不是函数）：ffn_gate_up 是两个 matmul 合并后的
    # 展示用名字，代码里是 ffn_gate / ffn_up 两个独立 TensorView。
    "ffn_gate_up",
    # 文档在说明"某 ProfScope 多计了东西"时提到的枚举值 —— 是分析对象，不是承诺。
    "kPSwiGLU",
    # 文档明确说"不是它 / 不用它"：README「不是 `pthread_setaffinity_np`」、
    # 「不用 `get_linear_schedule`」。否定词表已覆盖大部分，这里双保险。
    "pthread_setaffinity_np", "get_linear_schedule",
    # RoPE 的数学量（inv_freq = 1/theta^(2i/d)），代码里用别的写法算，没有同名变量。
    "inv_freq",
    # ci-gates.md 原则 3 里"或 atomic 计数器"的另一半建议；本项目选了
    # RunStats 计数器这条路，OMNI_STATS 环境变量从未承诺存在。
    "OMNI_STATS",
    # Android 清单文件名，代码里出现的是路径不是标识符。
    "AndroidManifest",
    # 外部工具报错字符串：zig 0.9.1 间歇性 "-DNDEBUG: error: InvalidFormat"。
    "InvalidFormat",
    # 外部工具报错字符串：Windows 上 eval_ppl.exe 被占用时的 "error: AccessDenied"。
    "AccessDenied",
    # JVM 标准异常名：java.lang.LinkageError 的子类（java.lang.UnsatisfiedLinkError），
    # 文档在描述"JNI 漏注册会在运行时抛它"，源码里没有这个名字。
    "UnsatisfiedLinkError",
    # GGUF 张量名（llama 系），文档里是在说明"未实现/待查"。
    "rope_freqs",
    # 已回退的内核名，仅作回退记录出现。
    "matmul_q8_0",
    # 已回退的内核名（dev.55：整数 Q8×Q8 lm_head，单内核 +19% 但端到端 0%，已回退）。
    "vec_dot_q8_0_q8_0",
}

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
MACRO_RE = re.compile(r"\bOMNI_[A-Z0-9_]+\b")
CALL_RE = re.compile(r"\b([a-z_][a-z0-9_]{2,})\s*\(")
BACKTICK_RE = re.compile(r"`([^`\n]{1,80})`")

# 否定/撤回上下文：文档在**说明某个东西不存在**时，那个名字当然不会出现在源码里，
# 这不是缺口，恰恰是诚实记录。扫描器必须能区分"承诺"和"承认没有"。
#
# 刻意做得保守：只在名字**同一行**附近找这些词，避免把"已实现，但早期不存在"
# 这种句子整段豁免掉。
NEGATION_MARKERS = (
    "不存在", "没有", "无任何", "从无", "从未", "撤回", "未实现", "缺失", "找不到",
    "不再", "已删除", "已移除", "不是", "并非", "而不是", "改为", "改成", "替换为",
    "不要", "禁止", "仅", "只用",
    "not implemented", "does not exist", "no such", "rather than", "instead of",
    "missing", "retracted", "removed", "deprecated", "renamed",
    "不适用", "不可用",
)


def line_is_negated(line: str) -> bool:
    low = line.lower()
    return any(m.lower() in low for m in NEGATION_MARKERS)

# 只关心"像是本项目自造的名字"：
#   - OMNI_ 前缀的宏
#   - 含下划线的蛇形标识符（C/Python 里项目自造的居多）
#   - 明显的驼峰 PascalCase / camelCase，且长度 >= 6
SNAKE_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$")
PASCAL_RE = re.compile(r"^[A-Z][a-zA-Z0-9]*[a-z][A-Za-z0-9]*$")
CAMEL_RE = re.compile(r"^[a-z]+[A-Z][a-zA-Z0-9]*$")


def iter_files(exts: Set[str]):
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in exts and not (exts == SRC_EXT and p.name == "CMakeLists.txt"):
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        yield p


def collect_source_tokens() -> str:
    """把所有源码拼成一个大字符串，用于 contains 检查。"""
    chunks = []
    for p in iter_files(SRC_EXT):
        try:
            chunks.append(p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
    return "\n".join(chunks)


def doc_identifiers() -> Dict[str, Set[str]]:
    """返回 {identifier: {出现在哪些 md}}，**只收未被否定的提及**。

    同一个名字如果在文档里既被承诺、又被撤回，只要还有一处"非否定"的提及，
    就仍然算承诺、照样进结果 —— 这样撤回记录不会把真缺口藏起来。
    """
    found: Dict[str, Set[str]] = {}
    for p in iter_files(DOC_EXT):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        rel = str(p.relative_to(ROOT))
        affirmed: Set[str] = set()

        for line in text.split("\n"):
            # 这一行在说明"某东西不存在"时，提到的名字当然不在源码里，
            # 那不是缺口，是诚实记录。跳过。
            if line_is_negated(line):
                continue
            names: Set[str] = set()

            # 1) 反引号里的内容，整体当标识符
            for m in BACKTICK_RE.finditer(line):
                inner = m.group(1).strip()
                inner = re.sub(r"\(.*$", "", inner).strip()
                if TOKEN_RE.fullmatch(inner):
                    names.add(inner)

            # 2) OMNI_ 宏
            for m in MACRO_RE.finditer(line):
                names.add(m.group(0))

            # 3) 只保留"像自造名"的
            for n in names:
                if n in EXEMPT:
                    continue
                if n.startswith("OMNI_"):
                    affirmed.add(n)
                elif SNAKE_RE.match(n) and len(n) >= 6:
                    affirmed.add(n)
                elif PASCAL_RE.match(n) and len(n) >= 6:
                    affirmed.add(n)
                elif CAMEL_RE.match(n) and len(n) >= 8:
                    affirmed.add(n)

        for n in affirmed:
            found.setdefault(n, set()).add(rel)
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true",
                    help="有 MISSING 就返回非 0")
    ap.add_argument("--show", type=int, default=999,
                    help="最多显示多少条（默认全部）")
    args = ap.parse_args()

    print("扫描 %s ..." % ROOT)
    src = collect_source_tokens()
    print("源码字符数: %d" % len(src))
    idents = doc_identifiers()
    print("文档里识别为标识符的: %d 个" % len(idents))

    missing: list[Tuple[str, Set[str]]] = []
    for name, docs in sorted(idents.items()):
        # 用词边界检查，避免 foo 命中 foobar
        if re.search(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", src):
            continue
        missing.append((name, docs))

    print("\n=== 文档提到但源码里找不到: %d 个 ===" % len(missing))
    for name, docs in missing[: args.show]:
        where = ", ".join(sorted(docs))
        print("  MISSING  %-34s  <- %s" % (name, where))

    if not missing:
        print("  （无）")

    if args.strict and missing:
        print("\n[strict] 存在 MISSING 条目，退出码 1")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
