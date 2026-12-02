# 跨语言数值对齐（Parity）

## 为什么要专门写这份文档

这套仓库里有**三份**数值实现：

| 实现 | 位置 | 用途 |
|---|---|---|
| C++ 引擎 | `core_engine/` | 手机 / 桌面端真实推理 |
| numpy 参考实现 | `converter/omni_ref.py` | 在无编译器环境里复算，供比对 |
| PyTorch 训练视图 | `desktop_train/train_omni.py` 的 `QuantLinear` | 续训时前向就走量化语义 |

三份实现只要有一处语义漂移，就会出现"训练 loss 很好、手机上胡说八道"这种最难查的 bug。
所以本项目把"一致"当成**可执行断言**，不靠代码评审。

## 被固定的六条规则

1. **block 布局**：`{fp16 d; uint8 qs[16]}`，32 权重/块，18 字节，无 padding。
2. **scale 语义**：`d = -amax/8`（负号来自 llama.cpp），因此 `q ∈ [-8, 7]`，
   最负的极值会被裁到 7 —— 误差上界是 `|d|`，不是 `|d|/2`。
3. **nibble 打包**：`qs[j] = q[j] | (q[j+16] << 4)`，低半字节是前半 16 个。
4. **累加顺序**：同一编译产物上结果**逐位可复现**；跨微架构之间允许最后几位不同。
   编译时 `-ffp-contract=off`、禁 `-ffast-math`，NEON 用 `vaddvq_f32` 纵向归约。

   > **dev.8 起这句话的边界变了，写清楚免得被骗。**
   >
   > 原来是「严格按权重下标 0..31 的顺序累加到一个 fp32 累加器」。写整数内核时
   > 发现单累加器版本被 `vfmadd` 的 4 周期延迟卡死（实测 14 周期/块，而吞吐只要 4），
   > 于是把内层拆成两条部分和、外层拆成 4 条独立链 —— 现在是**分组求和再合并**，
   > 不再是严格的顺序累加。
   >
   > 影响：同一台机器、同一份二进制，结果仍然逐位可复现（确定性没变）；
   > 但「x86 与 ARM 的每一位都相同」这个更强的性质**不再成立**，
   > 两者的差异在 1 ulp 量级。C++ 与 numpy 参考实现的实测差仍是 5e-7（tiny）
   > / 9.5e-5（0.5B），远低于 1e-4 的断言线。
   >
   > 也就是说：**parity 的性质从"逐位一致"降级为"1e-6 量级一致"**，这是
   > 用一点数值严格性换 `896×896` 上 26% 的速度。判断标准仍然是 top-k 是否一致。
5. **RoPE**：`rotate_half`（NeoX 风格）—— 第 `i` 维与第 `i + head_dim/2` 维配对旋转，
   `freq = theta^{-2i/head_dim}`，`theta=1e6`。
   **不是**「相邻两维 `(2i, 2i+1)` 成对」（那是 GPT-J 风格）。
   这一条踩过坑：写成 GPT-J 风格时前几个 token 的 logits 看起来正常，
   整句输出却退化成乱码，而且 C++ 与 numpy 同时错时 parity 照样通过 ——
   parity 只能证明两边一致，证明不了语义正确。
6. **RMSNorm**：平方和用 double 累积，`eps=1e-6`，`x * (1/sqrt(mean+eps)) * w`。

## 怎么验

```bash
python tests/run_all.py -k parity     # 有 test_forward 二进制时才真正比对
```

涉及 parity 的用例：

| 用例 | 抓什么 |
|---|---|
| `test_quantizer_matches_cpp_semantics` | Python 量化器与 C++ `nearest_int`（银行家舍入）是否逐字节一致 |
| `test_q4_nibble_layout` | nibble 顺序、`d` 的符号与取值 |
| `test_q4_roundtrip_and_error_bound` | 误差上界是否符合真实语义（`|d|` 而非 `|d|/2`） |
| `test_cpp_parity_if_binary_present` | 同一份 `.omniex` + 同一串 token，C++ 与 numpy 的 logits 差值 < 1e-4 |

没有 C++ 二进制时最后一项会**显式跳过并打印原因**，绝不静默通过 —— 静默跳过是这类测试最常见的腐烂方式。

## 实测结果（zig 0.9.1 编译，Windows x64）

```
$ ./build/test_forward models/tiny.omniex 1 2 3
LOGITS 128
-0.071372 0.147685 0.169510 0.006338 ...

max |cpp - numpy| = 5.127e-07
mean |diff|       = 2.700e-07
```

真实 0.5B 模型（290 张量 / 351 MB）上同一套比对：

```
max|diff| = 9.5e-05   mean = 1.7e-05   argmax 一致，top-5 一致
```

差一个数量级是正常的（24 层注意力累加 + q/k/v bias 的 fp32 加法），
**判断标准看 top-k 是否一致**，而不是只盯绝对误差。

这是"同一套浮点语义"该有的量级：累加顺序一致时，剩下的只有最后几位舍入差异（约 1 ulp）。
如果这个数字变成 1e-3 量级，几乎必然是某个 block 的 scale 或 RoPE 频率算错了。

编译方式见 `docs/build.md`（含没有 cmake 时怎么用 zig 编译，以及两个踩过的坑）。

## 常见漂移点（踩过的坑）

| 现象 | 根因 | 定位方法 |
|---|---|---|
| 只有 x86 有差异 | 编译器把 `a*b+c` 合成 FMA | 检查是否真的加了 `-ffp-contract=off` |
| 只有 ARM 有差异 | NEON 归约顺序不同（横向 vs 纵向） | 固定 `vaddvq_f32` 并按块顺序累加 |
| 第 1 个 token 一致，后面逐渐漂 | RoPE 用了 fp16 预计算表 | 统一用 fp32 现场算（0.5B 规模开销可忽略） |
| 训练正常、推理乱码 | 训练用 `F.linear` 原始权重，没走伪量化 | 确认 `QuantLinear` 真的替换了 q/k/v/o |
| 词表维度分布异常 | embed 与 lm_head 的量化类型不一致 | 比对 META 里的 `quant.embed`/`quant.lm_head` |
