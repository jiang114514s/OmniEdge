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
光比输出相等抓不到，必须断言「走的是批路径」（`OMNI_STATS` 或 atomic 计数器）。

---

## 二、当前闸门清单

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

## 三、已知失效模式（每条都真实发生过）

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

## 四、怎么跑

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

## 五、发版判据

```
ci_cpp.py   必须 [FAIL]==0 且 [SKIP]==0 且 audit_errors 为空
ci_parity.py 必须 top-5 全中
ci_remote_audit.py 必须 exit 0
```

三者任一不过，**拒绝打 tag**。
