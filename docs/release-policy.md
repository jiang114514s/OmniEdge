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
