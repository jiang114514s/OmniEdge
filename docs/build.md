# 在没有 cmake / 没有 MSVC 的机器上编译 core_engine

## 为什么需要这份文档

这套代码本来只需要 `cmake -B build core_engine && cmake --build build`。
但真实世界经常是：一台只装了 Python 的 Windows 机器、没有 VS、pip 连不上外网。
这种情况下仍然可以验证 C++ 实现，只要拿到任意一个 C++17 编译器。

## 方案 A：系统自带 g++ / clang++（Linux / macOS / WSL 首选）

```bash
# x86：加 -mavx2 -mfma 走 SIMD 路径（实测 2.2x）
g++ -std=c++17 -O2 -mavx2 -mfma -ffp-contract=off -fno-fast-math -Icore_engine/include \
    core_engine/tests/test_ops.cpp core_engine/src/*.cpp -o test_ops -lpthread
./test_ops
```

跨语言对齐：

```bash
g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -Icore_engine/include \
    core_engine/tests/test_forward.cpp core_engine/src/*.cpp -o build/test_forward -lpthread
python converter/tests/make_tiny_model.py
python converter/convert.py --model converter/tests/tiny_qwen --out models/tiny.omniex --backend reference
python tests/run_all.py -k parity
```

## 方案 B：只有 Python（本项目实测路径）

`ziglang` 这个 PyPI 包自带完整 zig 工具链，可以当 C++ 编译器用：

```bash
python -m pip install ziglang           # 或者从镜像下 wheel 离线装
python -c "import ziglang, os; print(os.path.join(os.path.dirname(ziglang.__file__), 'zig.exe'))"
```

然后用它编译（Windows 上要 `-target x86_64-windows-gnu`，zig 会带上自己的 libc++）：

```bash
ZIG=<上面打印的 zig.exe 路径>
$ZIG c++ -target x86_64-windows-gnu -std=c++17 -O2 -ffp-contract=off -fno-fast-math \
    -Icore_engine/include core_engine/tests/test_ops.cpp core_engine/src/*.cpp -o build/test_ops.exe
./build/test_ops.exe
```

## 两个真实踩过的坑

1. **路径里不能有中文**。zig 0.9 对非 ASCII 路径会报 `InvalidUtf8`，把仓库复制到
   `C:\omni_build` 这类纯 ASCII 路径下再编即可（`robocopy` / `cp -r`）。
2. **不要用 PowerShell 的通配符**。`zig c++ core_engine/src/*.cpp` 会被原样传给编译器并报
   `BadPathName`；用 `(Get-ChildItem core_engine/src/*.cpp).FullName` 展开成文件列表。

## 本地实测结果（zig 0.9.1 / Windows x64 / Python 3.12）

```
== omni_engine 单元测试 ==
  [ OK ] fp16 往返
     max_err=0.087754 |d|=0.087500 beyond_half=112/1024
  [ OK ] Q4_0 最大误差 <= |d|
  [ OK ] Q4_0 负尾裁剪元素 < 17%
  [ OK ] vec_dot_q4_0 == dot(dequant)
  [ OK ] matmul 行切分 == 单行点积
  [ OK ] parallel_for 无遗漏无重复
  [ OK ] KV 分页按 128 token/页 分配
  [ OK ] KV 读取命中
  [ OK ] reset 保留前缀页
  [ OK ] 未写入的层返回 nullptr（不野指针）
     simd selfcheck PASS: q4 0.586122 vs 0.586122, q8 -5.504102 vs -5.504101,
                          int PASS 0.584487 vs 0.584487 (vs float 0.586122)
  [ OK ] 向量内核与标量内核数值一致（自检）
  [ OK ] 整数点积与浮点参考相对误差 < 1%
  [ OK ] 整数矩阵乘 4 行 kernel == 单行点积
  [ OK ] OMNI_INT_DOT 开关生效
  [ OK ] 大核选择：SM8550 三档频率 -> [7,3,4,5,6]
  [ OK ] 大核按频率降序（最高频在最前）
  [ OK ] 同频机器：全部核入选
  [ OK ] 频率全未知：返回空交给兜底
  [ OK ] Arena 对齐分配

全部通过（0 个失败）    # 共 19 条
```

`test_hybrid` 是另一份（28 条），覆盖分片边界、零拷贝与上传两条权重路径、自动标定、失败回退，
以及 host 指针对齐的算术（`align_host_import`）：

```bash
$ZIG c++ -target x86_64-windows-gnu -std=c++17 -O2 -mavx2 -mfma -ffp-contract=off \
    -Icore_engine/include core_engine/tests/test_hybrid.cpp core_engine/src/*.cpp \
    -o build/test_hybrid.exe && ./build/test_hybrid.exe
```

跨语言对齐（`converter/omni_ref.py` 的 numpy 参考前向，同一份 `models/tiny.omniex`，token = 1,2,3）：

```
$ python tests/run_all.py
== test_cpp_parity_if_binary_present
    C++ vs numpy: max |diff| = 5.243e-07（test_forward.exe，avx2 构建）
```

> **注意这条数字现在由谁打印**：`build/test_forward` 自己**不再输出** `max|cpp-numpy|`
> （它只打 6 条 `[CHECK-SITES]` 和一行 `LOGITS 128` 加 128 个浮点值），比对逻辑搬到了
> `tests/run_all.py` 的 `test_cpp_parity_if_binary_present` 用例里，判据是 `< 1e-4`。
> 原文档这里贴的 `max |cpp - numpy| = 5.127e-07 / mean = 2.700e-07` 是**旧命令的旧输出**：
> 一是 `test_forward` 已不打印这两行，二是 `tiny.omniex` 重生成过，当前实测是
> **`5.243e-07`（mean 2.566e-07）**（2026-12-03 复核；mean 由 `omni_ref` 侧脚本统计，
> run_all 只打印 max，别把两个来源混成一条命令的输出）。

这个量级就是"同一套浮点语义"该有的样子（fp32 累加顺序一致 → 只剩最后几位舍入差异）。
## 桌面命令行：不装 Android / 不装 Python 也能跑推理

`tools/omni_cli.cpp` 只依赖 core_engine，用来验证"这份 .omniex 到底能不能推"：

```bash
omni_cli info  models/tiny.omniex          # 结构 / 拓扑 / 线程数
omni_cli run   models/tiny.omniex "hi" 8   # 字节级分词（冒烟），greedy 解码
omni_cli bench models/tiny.omniex 32 64    # prefill 32 / decode 64，输出 JSON
```

本机实测（Windows x64 / zig 0.9.1 / 迷你模型 21 张量）：

```
file      : 0 MB (mmap)
arch_id   : 1   layers=2  hidden=64  head_dim=16
heads     : 4 q / 2 kv   vocab=128  rope_theta=1000000
cores     : 4 total, 4 big [0,1,2,3]  max_freq=0 MHz     <- Windows 没有 cpufreq 节点，退化策略
threads   : 4 (mapped: caller + 3 workers)
{"prefill_tokens": 32, "prefill_ms": 19.28, "decode_tokens": 64, "decode_ms": 101.57, "tok_per_sec": 630.08, "threads": 4}
```

注意：**这是玩具模型的数字**（0.5M 参数），它的意义是证明"图能跑通、KV 页在增长、线程池在干活"，
不是性能结论。真实 0.5B 的数字必须在手机上测（见 `docs/benchmark.md`）。

## ARM / Android：想要整数点积就得开 dotprod

`int_dot_enabled()` 的缺省值按架构定（理由见 `docs/benchmark.md` §7）：编译期定义了
`__ARM_FEATURE_DOTPROD` 才默认启用 Q4_0×Q8_0 整数点积，否则走浮点 NEON 路径。

```bash
# 让 clang 打开 dotprod（ARMv8.2-A 及以上；SM8550 的 A715/A510 支持）
# 方式一：直接给 CPU
$ZIG c++ -target aarch64-linux-gnu -std=c++17 -O3 -mcpu=cortex_a78 \
    -ffp-contract=off -Icore_engine/include tools/omni_cli.cpp core_engine/src/*.cpp -o omni_cli

# 方式二（NDK / 系统 clang）：给 -march（注意 aarch64 的写法没有 "v8.2-"）
clang++ --target=aarch64-linux-android24 -std=c++17 -O3 -march=armv8.2a+dotprod \
    -ffp-contract=off -Icore_engine/include tools/omni_cli.cpp core_engine/src/*.cpp -o omni_cli
```

跑起来先看自检那行日志，它会同时打印整数内核和浮点内核的结果：

```
[omni] simd selfcheck PASS: q4 0.586122 vs 0.586122, q8 -5.504102 vs -5.504101,
       int PASS 0.584487 vs 0.584487 (vs float 0.586122)
```

`int PASS` 说明整数 SIMD 内核与标量整数内核一致；`(vs float ...)` 是量化误差本身，
0.5861 → 0.5845 约 0.28%，属于 Q8 激活量化的正常范围。对不上会把 `int` 路径
自动关掉（`g_int_dot_broken`），不会影响正确性。

想强制开关（不经编译期判断）：`OMNI_INT_DOT=1` / `OMNI_INT_DOT=0`。
