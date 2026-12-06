"""扫描 C++ 测试：找出「声明并写入、但从未被读取」的输出参数。

这类缺口的特征是：某个变量接住了被测函数的输出，然后代码只用了其中一部分
（或完全没用），于是那一部分行为实际上没有被断言。

真实案例（dev.23~dev.25）：
  - test_lmhead_topk.cpp 里 `float tv[5]` 传给 decode_topk，之后从未读取
    -> 只比较了下标，120 项数值差异全被忽略

本脚本用朴素但足够可靠的启发式：
  1. 找到所有 `TYPE name[N];` / `TYPE name[...];` 形式的局部数组声明；
  2. 统计该名字在整个文件里「非声明」出现次数；
  3. 若某个数组被传给了某个函数（出现在调用实参里）但从不作为右值被读，
     就标出来。

不追求完备（C++ 没有真解析器在这里不现实），目标是**不再靠肉眼翻文件**。
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "core_engine" / "tests"


def strip_comments(src: str) -> str:
    # 去 // 行注释与 /* */ 块注释，保留行结构
    src = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def find_out_params(src: str):
    """返回 [(name, decl_line, n_total_after)]，n_total_after 为声明之后的引用数。"""
    lines = src.split("\n")
    results = []
    # 局部数组声明：类型 名字[常量或变量]
    decl_re = re.compile(
        r"^\s*(?:const\s+)?(?:float|double|int|int32_t|int64_t|uint8_t|uint32_t|"
        r"std::size_t|size_t|char)\s+(\w+)\s*\[([^\]]*)\]\s*(?:=\s*\{[^}]*\})?\s*;")
    for i, ln in enumerate(lines):
        m = decl_re.match(ln)
        if not m:
            continue
        name = m.group(1)
        # 统计声明之后该名字出现的次数（排除声明行本身）
        after = "\n".join(lines[i + 1:])
        uses = len(re.findall(r"\b" + re.escape(name) + r"\b", after))
        results.append((name, i + 1, uses, ln.strip()))
    return results


def classify(src: str, name: str, decl_line: int):
    """判断一个数组是「只写不读」还是「有读」。

    读的形式：
      - 出现在赋值右侧：`= name[...]`
      - 出现在函数实参里**之后**又被读（难判），所以退而看：
        是否出现在 printf/比较/赋值右值中
    写的形式：
      - `name[...] = `
      - 作为非 const 指针实参传给函数（无法静态判断读写）
    """
    lines = src.split("\n")
    reads = 0
    writes = 0
    passed_as_arg = 0
    printf_use = 0
    for i, ln in enumerate(lines):
        if i + 1 == decl_line:
            continue
        if not re.search(r"\b" + re.escape(name) + r"\b", ln):
            continue
        # name[...] = ...   -> 写
        if re.search(r"\b" + re.escape(name) + r"\s*\[[^\]]*\]\s*=(?!=)", ln):
            writes += 1
            continue
        # 出现在 printf 家族里 -> 读
        if re.search(r"\b(printf|fprintf|snprintf|std::printf|std::fprintf)\b", ln):
            printf_use += 1
            reads += 1
            continue
        # 出现在比较/算术/赋值右侧 -> 读
        if re.search(r"(?:=|==|!=|<|>|<=|>=)\s*[^=]*\b" + re.escape(name) + r"\b", ln):
            reads += 1
            continue
        # 出现在比较运算符**左侧**（`ti[q] != want[q]`）也是读。
        # 第一版只查了"右值"形态，把 `if (ti[q] != want[q])` 判成了不读 ——
        # 这正是扫描器自己产生假阳性的原因。
        if re.search(r"\b" + re.escape(name) + r"\s*\[[^\]]*\]\s*(?:[=!<>]=|[+\-*/%]?=(?!=)|\+|-|\|\||&&)", ln):
            # 但要排除纯写入 `name[i] = ...`
            if not re.search(r"\b" + re.escape(name) + r"\s*\[[^\]]*\]\s*=(?!=)", ln):
                reads += 1
                continue
        # 单纯作为表达式一部分（例如复合条件里的 `ti[0], ti[1], ...`）
        if re.search(r"(?:,|\()\s*" + re.escape(name) + r"\s*\[", ln):
            reads += 1
            continue
        # range-for 的容器：`for (T v : name)` —— 这是**读**，不是输出参数
        if re.search(r"for\s*\([^)]*:\s*" + re.escape(name) + r"\b", ln):
            reads += 1
            continue
        # 作为函数实参（可能是输出参数，无法静态判定）
        passed_as_arg += 1
    return dict(reads=reads, writes=writes, passed_as_arg=passed_as_arg, printf=printf_use)


def main() -> int:
    files = sorted(TESTS.glob("*.cpp"))
    suspicious = []
    for f in files:
        raw = f.read_text(encoding="utf-8", errors="replace")
        src = strip_comments(raw)
        for name, line, uses, decl in find_out_params(src):
            if uses == 0:
                suspicious.append((f.name, line, name, decl, "声明后从未被提及"))
                continue
            # const 数组只能是输入，不可能是"接住输出却没读"的容器
            if decl.lstrip().startswith("const ") or " const " in decl:
                continue
            c = classify(src, name, line)
            # 关键判据：被当作实参传出去、但没有任何读操作
            if c["passed_as_arg"] > 0 and c["reads"] == 0:
                suspicious.append(
                    (f.name, line, name, decl,
                     f"作为实参传入 {c['passed_as_arg']} 次但从不被读（写 {c['writes']} 次）"))

    print(f"扫描 {len(files)} 个 C++ 测试文件")
    if not suspicious:
        print("")
        print("[AUDIT-CLEAN] no write-only output params")
        return 0
    print("")
    print(f"[AUDIT-SUSPECT] {len(suspicious)} found:")
    for fn, line, name, decl, why in suspicious:
        print(f"  {fn}:{line}  {name}")
        print(f"     声明: {decl}")
        print(f"     问题: {why}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
