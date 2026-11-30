# 在没有 cmake / 没有 MSVC 的机器上编译 core_engine

## 为什么需要这份文档

这套代码本来只需要 `cmake -B build core_engine && cmake --build build`。
但真实世界经常是：一台只装了 Python 的 Windows 机器、没有 VS、pip 连不上外网。
这种情况下仍然可以验证 C++ 实现，只要拿到任意一个 C++17 编译器。

## 方案 A：系统自带 g++ / clang++（Linux / macOS / WSL 首选）

```bash
g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -Icore_engine/include \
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
  [ OK ] Arena 对齐分配

全部通过（0 个失败）
```

跨语言对齐（`test_forward` vs `converter/omni_ref.py`，同一份 `models/tiny.omniex`，token = 1,2,3）：

```
logits n=128
max |cpp - numpy| = 5.127e-07
mean |diff|       = 2.700e-07
```

这个量级就是"同一套浮点语义"该有的样子（fp32 累加顺序一致 → 只剩最后几位舍入差异）。
