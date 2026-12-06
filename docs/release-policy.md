# 版本策略（Release Policy）

> 规则一句话：**每 10 个开发版（dev）且功能全部稳固，才发一个正式版；不稳定的版本删掉；正式版按 0.1 递增。**

## 1. 三类版本

| 类型 | 标签格式 | GitHub | GitCode | 用途 |
|---|---|---|---|---|
| 开发版 | `v0.10.0-dev.3` | prerelease | prerelease | 每次功能/优化落地就跑，允许不完整 |
| 正式版 | `v0.10.0` | latest release | release | 10 个 dev 且全部测试通过后才发 |
| 紧急修复 | `v0.9.2` | release | release | 只修 bug、不加功能（不占 dev 配额） |

**递增规则**：正式版 `v0.1.0 → v0.2.0 → …` 每次 minor +1（即你说的 0.1 斩）。
开发版挂在目标正式版下面：`v0.10.0-dev.1 … dev.10` → 发 `v0.10.0`。

## 2. 发版门槛（脚本强制，不靠自觉）

```bash
python scripts/release.py dev        # 发一个开发版（自动 +1）
python scripts/release.py official   # 发正式版（自动校验 10 个 dev + CI 全绿）
python scripts/release.py prune      # 删除 CI 失败的开发版（GitHub + GitCode）
python scripts/release.py status     # 看当前计数
```

`dev` 之前必须过（`release.py local_tests()` 逐条执行，任一条失败即拒绝发版）：
1. `scripts/publish_release.py` 的 preflight（CMake/CI 引用的文件都存在）；
2. **C++ 闸门**：找到 `build/test_ops` 与 `build/test_hybrid` 就执行，必须退出码 0；
   一个二进制都没找到会打印 `[warn] 这条闸门等于没生效` 并继续（不伪装通过）；
3. `python tests/run_all.py` 12/12。

`official` 之前必须过（`release.py cmd_official()`）：
1. 本轮 **10 个 dev 全部到齐**；
2. 最新 commit 的 CI 是 `success`；
3. 本轮**每个 dev** 的 CI 也都是 `success`（不是只看最新那一次）。

> 这三条以前有两处是空的：C++ 闸门从来没跑过（只跑 preflight + Python），
> `official` 只查最新一次 CI、不查 10 个 dev。v0.11 补齐，
> 发版时会打印 `CI 检查：最新 commit + 本轮 N 个 dev 全部 success`。

## 3. 删除规则

只要满足一条就删：
- 该 dev 版本的 CI run 结论是 `failure` —— 用 `python scripts/release.py prune`；
- 该 dev 版本依赖的 commit 已被后续 dev 取代（**保留最近 3 个**，更早的删 release + tag）
  —— `release.py official` 发完正式版后**自动执行** `trim_dev_releases()`。
  以前这条只写在文档里、没有实现（`prune` 只处理失败的那些，从不按数量裁剪）。

正式版**永不删除**。

## 4. 当前状态

| 项 | 值 |
|---|---|
| 最近正式版 | **`v0.10.0`**（2026-12-02 发布） |
| 下一个目标正式版 | `v0.11.0` |
| 已累计 dev | 本轮已从 0 走到 10（`v0.10.0-dev.1` … `dev.10`）→ 触发 `v0.10.0`；`v0.11.0` 从 `dev.1` 重新计数 |
| 完成后保留 | 正式版 + 最近 3 个 dev（`trim_dev_releases`，v0.11 起生效） |

## 5. 为什么这么定

- 开发版发得勤，是为了让每个优化都有可回滚的锚点（本项目已经出现"预取反而更慢"、
  "q4 embed 不提速"这类必须留证据的负结果）。
- 正式版门槛是"10 个 dev + CI 绿"，是为了避免把半成品当里程碑（v0.6.0 的 CI 红就是这么来的）。
- 删除失败的 dev，是为了不让仓库里堆着一堆"看起来能装、其实编不过"的标签。

### 「全部通过」与「没有任何记录」不是一回事

`cmd_official()` 有两条 CI 判据。它们的核心区别在于：

| 情形 | 语义 | 处理 |
|---|---|---|
| 查到本轮所有 dev 的 CI，都是 success | **正面证据** | 放行，可以写「全部 success」 |
| 查到一部分，有的不是 success | 有失败 | 拒绝 |
| 查到一部分，其余查不到 | 记录不全 | **拒绝**（先确认 CI 在跑） |
| 一条都查不到 | **证据缺失** | 打印警告，不声称全绿，仍发布 |

最后一条为什么仍然发布：本地闸门（`local_tests()`）已经过了，
而且首次发布本来就不可能有历史 CI 记录 —— 卡在这里会让仓库永远发不出第一版。

但**绝对不能把「没有记录」说成「全部通过」**。原先的代码在空列表下会打印
「CI 检查：本轮 10 个 dev 全部 success」，一个都没查过却说全绿，
这正是本仓库反复在修的那类问题（判据写在文档里，代码里那条判断等于没查）。

已修正为：无记录时明确打印
「一条都没查到……但**不能声称 CI 全绿**」，并把它写成测试
`test_official_gate_distinguishes_all_green_from_no_ci_records`，带负对照。


## 首次发布 runbook（token 到位后照做）

当前状态：本地全部条件已满足，**只缺凭证**。
`tools/verify_objective.py` 的输出是「达成 17 项，未达成 1 项：发布（缺 token）」。

### 一条命令

```bash
GH_TOKEN=<github_pat> GC_TOKEN=<gitcode_pat> python scripts/release.py official
```

### 它会依次做什么

| 步骤 | 行为 | 失败时 |
|---|---|---|
| 1 | `local_tests()` 跑 C++ 单测 + 混合调度 + `run_all.py` | 拒绝，不推任何东西 |
| 2 | 检查本轮 10 个 dev tag 是否齐备 | 拒绝 |
| 3 | CI 判据一：最新 commit 必须 success | 拒绝 |
| 4 | CI 判据二：本轮每个 dev 的 CI 必须 success | 见下 |
| 5 | 打 `v0.11.0` tag 并推到 GitHub | 报错，不留半成品 |
| 6 | 用 `extract_release_notes` 切出 `v0.11.0` 段落作 release notes | 回退时告警 |
| 7 | 同步到 GitCode（含 tag 与 release） | 报错 |

### 第一次发布特有的两件事

**仓库不存在会自动创建。** `publish_release.py` 在 GitHub 返回 404 时
走 `POST /user/repos` 建库；403 会如实报错，不吞。

**不会有任何 CI 记录。** 因为此前从未 push 过，也就从未触发过 Actions。
CI 判据一在 `workflow_runs` 为空时**跳过**检查（不打印结论），
所以不会死锁。判据二在一条记录都查不到时会打印：

```
警告：本轮 N 个 dev 的 CI 记录一条都没查到（仓库可能刚建、
Actions 未启用或配额用尽）。本地闸门已过，继续发布，
但**不能声称 CI 全绿**。
```

**看到这句是正常的。** 它说的是实话：一个都没查过，所以不说「全绿」。
发布后 Actions 会开始跑，从那以后的 dev 就都有 CI 记录了。

### push 之后要确认的事

```bash
# 1) Actions 有没有真的触发
GH_TOKEN=... python scripts/release.py ci-status

# 2) release notes 是不是 v0.11.0 那一段（不是整个 CHANGELOG）
#    GitHub 页面上看，应为约 4,000 字符而不是 98,000
```

`release_notes_file()` 已把 notes 从 98,293 字符切到 3,990 字符。
如果看到整个 CHANGELOG，说明 `extract_release_notes` 回退了，
它会在 stderr 打出 `how=fallback-*`。

### 发布之后

按 `10 dev → 正式版` 的循环，下一个正式版是 `v0.12.0`，需要
dev.37 … dev.46 这 10 个。`v0.11.0-dev.36` 已经是下一轮的起点。

保留策略：正式版永久保留；dev 只留最近 3 个。

