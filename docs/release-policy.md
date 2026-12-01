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

`dev` 之前必须过：
1. `scripts/publish_release.py` 的 preflight（CMake/CI 引用的文件都存在）；
2. `python tests/run_all.py` 12/12；
3. 本地 C++ 单测（`test_ops` / `test_hybrid`）+ `test_prefill_parity`。

`official` 之前必须过：最近 10 个 dev 里**没有** CI 失败记录，且最新 commit 的 5 个 CI job 全绿。

## 3. 删除规则

只要满足一条就删（`prune` 自动执行）：
- 该 dev 版本的 CI run 结论是 `failure`；
- 该 dev 版本依赖的 commit 已被后续 dev 取代（保留最近 3 个，更早的删 tag，release 说明进 CHANGELOG）。

正式版**永不删除**。

## 4. 当前状态

| 项 | 值 |
|---|---|
| 最近正式版 | `v0.9.1` 之前的 `v0.9.0`（v0.9.1 按新规则视为修复版） |
| 下一个目标正式版 | `v0.10.0` |
| 已累计 dev | 0（本策略从 `v0.10.0-dev.1` 开始计数） |

## 5. 为什么这么定

- 开发版发得勤，是为了让每个优化都有可回滚的锚点（本项目已经出现"预取反而更慢"、
  "q4 embed 不提速"这类必须留证据的负结果）。
- 正式版门槛是"10 个 dev + CI 绿"，是为了避免把半成品当里程碑（v0.6.0 的 CI 红就是这么来的）。
- 删除失败的 dev，是为了不让仓库里堆着一堆"看起来能装、其实编不过"的标签。
