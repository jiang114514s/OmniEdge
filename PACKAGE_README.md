# 本压缩包说明

> **历史文件（v0.6.2 交付说明，保留原文不改）。** 文中「没修但该知道的：ARM 分支没有 NEON」
> 这一条在 **v0.7 已经修掉**（NEON 内核 + 运行时对拍），v0.10 又补了整数点积与 `kernel-bench`。
> 想看你手上这份代码的现状，读 `README.md` / `CHANGELOG.md` / `docs/benchmark.md`，
> 不要读这份。

这是 `jiang114514s/OmniEdge` **main 分支完整源码**（12 commits 的 tar 快照）+ **在本机真机上跑出来的实验数据与修复**。

## 内含什么

```
OmniEdge/
├── README.md / ARCHITECTURE.md / CHANGELOG.md / LICENSE / Makefile   ← 原始文件
├── android_app/  converter/  core_engine/  desktop_train/
├── scripts/  tests/  tools/  data/  models/                          ← 原始目录
│
├── core_engine/src/omni_affinity.cpp        ← ★ 已改：拓扑判定修复（v3）
├── CHANGELOG.md                             ← ★ 已加：0.6.2 条目
└── docs/
    ├── benchmark.md                         ← ★ 已填：真机全表（原为空表）
    ├── patches/
    │   ├── omni_affinity.fixed.cpp          ← ★ 新增：修复后完整文件
    │   └── topology-fix-notes.cpp           ← ★ 新增：修复函数 + 设计注释
    └── device-report/                       ← ★ 新增：真机实验报告
        ├── DEVICE_REPORT.md                 ← 完整报告（241 行）
        ├── cpu_topology_raw.txt             ← /sys 原始拓扑 + meminfo + props
        ├── logits_cpp_tiny.txt              ← C++ 侧 tiny 模型 logits 原始输出
        └── prompt_ids.txt                   ← 端到端生成用的 16 个 token id
```

标 ★ 的共 7 个条目（其中 `device-report/` 是目录，内含上面 4 个文件；其余 6 个是单文件），
这批是本次新增或修改，剩下的是原始快照。

> 2026-12-03 复核：`DEVICE_REPORT.md` 当前是 **241 行**（原文写 265 行）；"7 个文件"这个说法与
> 目录项不一致（7 个 ★ 里有 1 个是目录），已改成"7 个条目"。

## 核心结论

| 项 | 结果 |
|---|---|
| 设备 | OnePlus PKG110 / SM8550（骁龙 8 Gen 2）/ Android 15 / 8 逻辑核分 2.016 / 2.803 / 3.187 GHz 三档 |
| 编译器 | Termux clang 21.1.8，aarch64-unknown-linux-android24，**本机原生编译** |
| 模型 | Qwen2.5-0.5B-Instruct → `.omniex` Q4_0，**350,982,976 字节**，290 张量，转换 10.8 s |
| 修复前 | 1/2/4/6 线程 decode 2.27 / 2.28 / 2.33 / 2.17 tok/s —— **多线程完全无效** |
| 修复后 | 1/2/3/4/5 线程 decode 2.12 / 3.12 / **4.60** / 3.00~3.47 / 3.94 tok/s |
| 数值一致性 | 修复前后 logits **1,477,790 字节逐字节相同** |
| 正确性 | C++ 单测 11/11、Python 12/12、C++↔numpy 真实 0.5B `max|diff|=4.125e-05` |

## 修了什么

1. **`detect_topology` 90% 硬阈值** → 只在"与最高频相差 ≤10%"内取核。SM8550 上 3.187G 与 2.803G 差 13.7%，
   3 个 2.8G 核全被判成小核，`big_cores` 只剩 `[7]`，下游把**所有线程（含调用线程）都绑到 cpu7 单核**。
   改为频档聚类（与已纳入最低频落差 ≤15%）。
2. **去重键** → 必须用 `(physical_package_id, core_id)`。真机上 cpu3 = `pkg1/core0`、cpu7 = `pkg2/core0`，
   是两颗独立物理核；只用 `core_id` 去重会误删 cpu3（5 线程 3.18 → 3.96 tok/s）。

## 没修但该知道的

- **ARM 分支没有 NEON**。`core_engine/src/omni_ops.cpp` 第 9 行注释原文：
  「ARM 的 NEON 留在 v0.4」。Android 上 `vec_dot_q4_0` / `vec_dot_q8_0` 永远走标量。
  README 写的"标量参考实现 + NEON 实现逐位对齐测试"与代码不符。
  tied embedding 让输出层每 token 做 151936×896 全量标量点积，这是 2–6 tok/s 的主因。
  建议：`vdotq_s32`（ARMv8.2 dotprod，SM8550 支持）+ `vfmaq_f32`。
- **KV 页复用测不到**：`omni_cli bench` 每次新建 `Qwen2Runner`，prefill 随上下文严格线性
  （256 tok 时 112 ms/token）。需给 CLI 加会话模式才能验证设计目标。

## 未验证项

Android APK（需 Gradle + NDK，本机无 Android SDK）、冷启动 TTFT、RSS/minflt、
simpleperf 热点、128k 长上下文、NEON 优化收益 —— 全部未做，详见 `DEVICE_REPORT.md` §9。

## 怎么复现

```bash
export LD_LIBRARY_PATH=/data/local/tmp/omp/lib
cd /data/local/tmp/omni
./omni_cli_v3 info qwen05.omniex
# cores     : 8 total, 5 big [7,3,4,5,6]  max_freq=3187 MHz
for t in 1 2 3 4 5; do OMNI_THREADS=$t ./omni_cli_v3 bench qwen05.omniex 32 64; done
```

完整的构建环境搭建步骤（11 类踩坑）见 `docs/device-report/DEVICE_REPORT.md` §2。
