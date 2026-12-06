# 闸门体系

> 闸门的价值不在于「有多少条」，而在于**每条都不能骗人**。
> 本文记录这个项目的闸门设计原则、当前所有闸门、以及每条闸门的**已知失效模式**。

---

## 一、核心原则

### 原则 1：没有 `check()` 的 PASS 不算 PASS

进程退出码 0 只说明「没崩」，不说明「结果对」。

反例（v0.11.0-dev.5 修复前）：`test_forward` / `test_prefill_parity` 的 `[OK]x0`，
PASS 唯一来源是退出码。而我们唯一的 avx2-vs-标量证据（`logits max|diff|`）
**只是一行 printf** —— diff 变成 1e-2 也不会红。

现状：两份测试分别有 6 条 / 5 条运行时记录型断言。

### 原则 2：`[CHECK-SITES]` 必须由运行时自报

不能写另一个脚本去正则数源码 —— 那是「用一个可能错的量校验另一个量」。

每个测试内部维护 `g_ok/g_fail/g_skip/g_sites`，退出时打印：

```
[CHECK-SITES] 19  ([OK] 19 / [FAIL] 0 / [SKIP] 0)
```

`ci_cpp` 拿它与 `[OK]+[FAIL]+[SKIP]` 三方对账。**两边来自同一个运行时，才叫自检。**

### 原则 3：降级开关只能放宽「未接入」，不能放宽「不一致」

| 类别 | 例子 | 可否降级 |
|---|---|---|
| 进度问题 | 新测试还没接 `CHECK-SITES` | ✅ 可等，可降级 |
| 正确性问题 | 两套计数打架 | ❌ 永远判失败 |

`--allow-missing-sites` 只降级「没有打印 `[CHECK-SITES]`」这一句。以下四类永远判失败：

- `sites != a+b+c`（断言被条件吞了）
- `[CHECK-SITES]` 重复上报（不知道信哪个数）
- 自数 != 自报（两套计数打架）
- `SKIP` 没写原因（违规格式）

**以后加任何 `allow-*` 开关，都按这条判断：它放宽的是进度，还是正确性？**

### 原则 4：降级可以，静默不行

`--allow-missing-sites` 生效时仍然：

1. 逐份点名 `警告：<测试名> 未接入 [CHECK-SITES] 自检（已降级）`
2. 汇总行追加 `(缺站点: a, b)`
3. 末尾单独一行 `注意：本次有 N 份测试未接入自检，不能当作完整验证`

如果加了开关但输出里看不出哪些没接入，那就又变回「看起来在」了。

### 原则 5：bench 必须先校验，再报参数，最后计时

bench 比 test 更危险：test 的语义是验证，**bench 的语义是测量** ——
出问题不会红，只会给你一个看起来精致但**测错对象**的数。

三条硬约束（全部机械可判，不依赖语义判断）：

1. `[BFORCE] rounds=N warmup=N min=X median=Y` 行必须存在、只出现一次、四个字段可解析
2. 第一条三态标记必须**早于** `[BFORCE]` 行
3. 至少有一条正确性断言（只有 `[BFORCE]` 没有任何三态 → 红）

第 2 条针对的陷阱：**先计时再"顺带验一下"不算闸门**。

第 3 条之外还有个更难抓的：**batch 跑成了循环但结果碰巧对**。
光比输出相等抓不到，必须断言「走的是批路径」。

**这条已经从"建议"变成"已实现"（v0.11.0-dev.12）**。做法是给 `RunStats` 加两个计数器，
由 `matmul_batch()` 在三条路径上分别记账：

| 字段 | 含义 |
|---|---|
| `batch_gemv_calls` | 走批路径（T≥2，一次处理多行的融合 kernel）的次数 |
| `serial_gemv_calls` | 退化成逐行处理的次数 |

`test_prefill_parity.cpp` 里先取快照、prefill 后再取，做差断言：

```
batch_gemv_calls +168   serial_gemv_calls +0      <- 4 token prompt 实测
[ OK ] prefill 走了批路径（batch_gemv_calls 增加）
[ OK ] prefill 没有退化成逐行（serial_gemv_calls 未增加）
```

两个断言缺一不可：只看 `batch>0` 抓不到"批路径跑了一部分、其余偷偷逐行"。

**计数口径的两个细节**（写在这里免得以后改坏）：

1. `T == 1` 时**不计数** —— 那时"批"和"逐行"本来就是同一件事。
   测试在单 token prompt 上改断言"两个计数都不动"，这仍然是一条真断言，
   而且能抓住"T==1 也被错误计进批路径"的记账 bug。
2. 单 token 场景用 `report(true, ...)` 而不是 `++g_skip`。
   它是**适用性豁免**，不是"没测到"；用 SKIP 会让 `--tokens 5` 这种正常调用在 CI 里报红。

> 为什么不用 `OMNI_STATS` 环境变量：计数器要能被测试**直接读**，
> 环境变量开关还得管"没开时读到什么"，多一层不确定性。放在 `RunStats` 里，
> `runner.stats()` 本来就返回它，零额外机制。

**加断言时被实测打脸一次，值得记下来。** 第一版断言不分构建，一律要求
`batch > 0 && serial == 0`。结果 `ci_cpp` 的**标量构建**直接报红：

```
[FAIL] prefill 走了批路径（batch_gemv_calls 增加）  batch_gemv_calls=+0  serial_gemv_calls=+14
[FAIL] prefill 没有退化成逐行（serial_gemv_calls 未增加）  batch_gemv_calls=+0  serial_gemv_calls=+14
```

这不是 bug，是**事实**：批化的收益来自 `__AVX2__` 下的融合 kernel，
标量路径本来就没有批实现，prefill 逐行是它的正常行为。

所以断言按构建能力分岔：

| 构建 | 断言 |
|---|---|
| `__AVX2__` | `batch > 0` 且 `serial == 0` |
| 无 AVX2 | `serial > 0` 且 `batch == 0`（不虚报批计数） |
| prompt 长度 1 | 两者都 `== 0`（计数口径正确） |

如果当时为了"让测试变绿"把标量那条也写成 `batch > 0`，测试就会**撒谎** ——
它会声称标量构建走了根本不存在的批路径。宁可让断言分岔，也不让闸门说假话。

---

### 原则 6：内核级比值不能直接外推为端到端收益

从「内核 A 比内核 B 慢 X%」到「改用它能在 decode 上赚 X%」，中间隔着：
并行度 + 批大小 + 带宽瓶颈 + 调度开销。

**前者是测量，后者是推论。推论必须另有测量支撑，否则不许写进决策。**

真实案例（dev.5，P1）：

- **层一（已证实）**：单线程内核级，8 行批量比逐行慢 26~41%（三个可信形状一致）
- **层二（未证实）**：这对 decode 端到端的影响 —— 未测量，不给数字

decode 走 `pool_->parallel_for` 多线程分块，每线程每次只处理 chunk 行的 8 行批。
**单线程的劣势在多线程下会被带宽瓶颈掩盖掉一部分** —— 所以
「改 decode 走逐行能赚 26~41%」是**错的推论**。

正确动作：确认内核级结论成立，但「改 decode」这个决定挂到端到端测量上。
**在拿到端到端数据之前，不改代码。**

---

## 二、测量纪律

### 纪律 1：必须报分布，不只报 min / median

真实案例：`ffn_gate_up` 的 batch 侧

```
p75 = 1.833 ms      max = 59.301 ms      <- 32 倍
```

**p75 到 max 跳 30 倍以上，这不是「慢」，是单次 60 ms 量级的抢占**
（Windows 调度器 / 杀毒扫描整段抢走 CPU）。

由此：**只有 min 和 p25 是干净数据，median 在存在抢占时会被污染。**

### 纪律 2：同一形状两轮结论不同 = 信噪比不足

`attn_q_896x896` 两轮结果：

```
rounds=9 ： min +28.2%   median  -2.9%    <- 方向矛盾
rounds=15： min +25.0%   median +11.9%    <- 方向一致但倍率差 2 倍
```

**不需要讨论「哪个才是对的」，直接判为不可用。**
两轮给出不同结论，这本身就证明它信噪比不够。

### 纪律 3：「不可用」必须给理由，且理由要指向具体机制

| 形状 | 排除理由 | 判定 |
|---|---|---|
| `attn_q_896x896` | 亚毫秒（0.127~0.288 ms）+ 跨度 2.27 + 两轮口径不一致 | 信噪比不足 |
| `lm_head_151936x896` | spread 5.32（33.5->178.5 ms）+ p25 已跳 89 ms + 仅 1 个干净样本 | 分布严重偏斜 |

**排除的形状不参与结论、不取平均。** 把不可用数据平均进结论，等于伪造一个更精确的假数字。

---

## 三、当前闸门清单

| 闸门 | 断言数 | 内容 |
|---|---|---|
| `test_ops` | 19 | 反量化 / 点积 / 归一化等基础算子 |
| `test_hybrid` | 28 | 混合后端、标定、mock GPU |
| `test_kernel_correctness` | 24 | 算子 / 分页 KV / 分块 argmax / matmul_topk（G 组 5 条） |
| `test_exp_accuracy` | 5 | exp 近似函数级判据（`[-20,20]` 4001 点） |
| `test_forward` | 6 | 前向 + avx2 vs 标量（**原 `[OK]x0`**） |
| `test_prefill_parity` | 5 | prefill vs 逐 token（**原 `[OK]x0`**） |
| **合计** | **87** | `[OK] 87 / [FAIL] 0 / [SKIP] 0` |

另有：

- `scripts/ci_parity.py` — 真实 0.5B numpy ↔ C++ 端到端，top-5 硬断言
- `scripts/ci_remote_audit.py` — **远端内容闸门**，直接从 GitHub 拉 blob 逐字节比对
- `tests/run_all.py` — 16 条用例，含 `--with-cpp` / `-k` / `--list`

---

## 四、已知失效模式（每条都真实发生过）

| 失效模式 | 案例 | 现在的防线 |
|---|---|---|
| 断言只是 printf | `test_forward` 的 `[OK]x0` | 原则 1 + `CHECK-SITES` |
| 只校验下标不校验值 | G 组只比 `ti[i]`，`tv` 不进判据 | 按形状拆分 + 值相对误差断言 |
| 按行首前缀解析，同行多标记少数 | `tally()` 旧实现 `n_ok=1`（实际 2） | 先抠掉 `CHECK-SITES` 行再全扫 |
| 汇总数字不是数出来的 | `[SKIP] 0` 取自标记而非日志 | 三方对账 |
| 静默跳过 | 疑似 G 组被条件跳过（实际是数错） | `CHECK-SITES` 运行时自报 |
| 远端是旧版 | `run_all.py` / `ci.yml` 停在回滚版本 | `ci_remote_audit.py` 硬闸门 |
| 先给数字再验证 | bench 只报 tok/s 不校验 | 原则 5 + `[BFORCE]` 顺序检查 |
| 测错对象 | batch 退化成循环，耗时数照样好看 | 断言「走了批内核」 |

---

## 五、怎么跑

```bash
# C++ 闸门（含 bench 审计与三方对账）
python scripts/ci_cpp.py

# 闸门自身的自测（9 组：5 组 tally + 4 组 bench）
python scripts/ci_cpp.py --self-test

# 端到端 parity
python scripts/ci_parity.py

# 远端内容闸门（发版前必须 exit 0）
python scripts/ci_remote_audit.py

# 全量
python tests/run_all.py --with-cpp
```

---

## 六、发版判据

```
ci_cpp.py   必须 [FAIL]==0 且 [SKIP]==0 且 audit_errors 为空
ci_parity.py 必须 top-5 全中
ci_remote_audit.py 必须 exit 0
```

三者任一不过，**拒绝打 tag**。