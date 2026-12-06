# 发布准备状态（v0.11.0 冲刺）

本文件记录"发正式版之前，本地还差什么"的当前真实状态。
每次发版前请重读，不要凭记忆。

## 当前状态：**可回溯 dev 5 个（dev.7~dev.11），代码与证据全部就绪，只差 token**

| 项 | 状态 |
|---|---|
| `VERSION` | `0.11.0-dev.11` |
| CHANGELOG dev 条目 | **11 个**（dev.1 ~ dev.11） |
| 全部测试 | **60 项全过**（`test_ops` 21 / `test_hybrid` 28 / `test_forward` 6 / `test_prefill_parity` 5） |
| 发版闸门 `release.local_tests()` | **PASS** |
| 工作树 | 干净 |
| 本地 git tag | `v0.11.0-dev.7 / .8 / .9 / .10 / .11` |
| GitHub / GitCode 远端 | **未配置**（等 token） |
| `GH_TOKEN` / `GC_TOKEN` | **缺失** |

## 为什么本地 tag 只有 dev.7 ~ dev.10

这个仓库的 git 历史从 `e5eb801`（"probe"）之后的 `38c007a`（dev.7）开始，
**dev.1 ~ dev.6 对应的提交不在当前历史里**（历史被压过/重建过）。

CHANGELOG 里 dev.1 ~ dev.6 的条目是真实的（记录了当时的改动与结论），
但它们的**代码状态已经不可回溯**。给它们打 tag 会指向错误的树，
那比不打更糟 —— 所以**只给有确凿提交依据的四个版本打了 tag**。

要补齐 dev.1~6 只有两条路：找到原始历史，或者不复原、直接从 dev.7 起算十个。
本次采用后者：dev.7 ~ dev.16 才是"能逐版本回溯"的那十个。

> 这条写在这里，是为了避免下一个人看到 "只有 4 个 tag 但有 10 个 CHANGELOG 条目"
> 就以为漏打了四个 tag，然后随便找提交补上 —— 那会把错误固化进发布历史。

## 拿到 token 后怎么做（一条命令）

```powershell
$env:GH_TOKEN = '<GitHub PAT，需 repo 权限，账号 jiang114514s>'
$env:GC_TOKEN = '<GitCode PAT，账号 jiang114>'
powershell -NoProfile -ExecutionPolicy Bypass -File C:\omni_build\release_ready.ps1 -Confirm
```

脚本会：

1. 检查工作树干净、`VERSION` 与每个 tag 一致（**不一致直接拒绝发布**）
2. 推 `main` + 全部 tag 到 GitHub 与 GitCode
3. **推送后立刻把远端 URL 里的 token 抹掉**（不留在 `.git/config`）
4. 打印下一步要跑的 `release.py dev` / `release.py official`

token 只在内存里拼 URL，**不落盘、不打印、不写入任何文件**；
所有输出都过一遍脱敏（`***REDACTED***` / `//***:***@`）。

不带 `-Confirm` 就是 dry run，只做检查不推送。

## 满 10 个能回溯的 dev 后发正式版

```powershell
cd D:\全新架构\OmniEdge
python scripts/release.py dev        # 逐个发 dev Release
python scripts/release.py official   # 发 v0.11.0
```

按 `docs/release-policy.md`：10 dev 全绿 → 发 `v0.11.0`；
发版后删掉失败的 dev，只保留正式版 + 最近 3 个 dev。

## 发版前必须复核的三件事

1. **`docs/benchmark.md` 的 §9.16 / §9.17 / §9.18 是这一轮的全部实测依据**
   —— 里面每一个百分比都有对应的探针和轮次数，不要在不复测的情况下改这些数字。
2. **§9.17 的 +11.9% 是唯一一个端到端正收益**。
   §9.18 内核快了但端到端无收益（中位数 −0.2%），**不要把它算进提速**。
3. **§9.15 的自旋默认关闭**是基于本机 8 vCPU 实测的；换机器要重测，
   头文件里写了具体怎么测。

## 仍未验证的项（发版说明里不要写成已实现）

- Vulkan GPU 真实吞吐（本机无 Vulkan 设备，`OMNI_VK=mock` 只验证了调度零损耗）
- ARM dotprod 的**实际加速比**（只有编译期证据，见 §9.9）
- Android NDK 构建（本机没装 NDK，`aarch64-linux-android` 报 `features.h` not found）
- 真机上的 `vmRSS` / 落核 / TTFT

## 发布流程自检（v0.11.0-dev.13 新增，离线可跑）

发布本身卡在 token 上，但**流程逻辑对不对与 token 无关**，所以现在有一条
不联网的自检：`python scripts/dry_run_release.py`，并已接入 `tests/run_all.py`。

它验证四件事：

| 项 | 内容 |
|---|---|
| `suggest_next` | 从线上 release 列表推导下一个正式版号 |
| `parse` | tag 解析（正式版 `dev=None`，不是 0） |
| dev 编号推导 | 取 `max(已有dev)+1`，不是 `count+1`；已被占用则往后挪；跨基版本不串号 |
| 本地一致性 | `VERSION` 必须有对应的本地 tag |

### 它抓到了一个会导致版本号倒退的真 bug

**原实现**：`suggest_next()` 只看线上 GitHub release 列表，为空就返回 `v0.1.0`。

**本项目的真实处境**：本地 `VERSION` 已经走到 `0.11.0-dev.12`，
而线上**一个 release 都还没发**（从未发布过）。

**后果**：首次发布会算出 `v0.1.0-dev.1` —— **版本号从 0.11 倒退到 0.1**。
tag 一旦推上去、release 通知也发了，很难干净收回。这是"等 token 到手才执行"
最危险的失败模式：错误发生在第一步，而第一步就不可逆。

**修法**：`suggest_next(official, include_local=True)` 现在同时看两处，取较高者：

```
online_top = 线上最高正式版的下一档（或 v0.1.0）
local_base = 本地 VERSION 去掉 -dev.N 的基版本
return max(online_top, local_base)
```

语义上这是对的：`VERSION` 记录"我们已经做到哪一步"，线上 release 记录
"发布到哪一步"，两者取 max 才不会自相矛盾。`include_local=False` 保留原语义，
给需要纯线上视角的场景（测试）用。

**当前推导结果**：`v0.11.0`（不会倒退到 `v0.1.0`）。

### 自检本身被打脸一次，记下来

第一版自检里 `parse("v0.11.0")` 断言 `dev == 0`，实际返回 `None`。**是测试写错了**：
正式版没有 dev 编号，用 `0` 会让 `v0.11.0` 和 `v0.11.0-dev.0` 混为一谈。

第二版又有个失败：加了本地 `VERSION` 影响之后，前 3 个"纯线上推导"用例
全被真实的 `VERSION=0.11.0-dev.12` 拉到 `v0.11.0`。这不是实现错，
是**测试没表意清楚自己要测什么** —— 那 3 条测的是推导规则，不是本地文件。
改成显式 `include_local=False` 之后才对。

两次都记在这里，因为"测试失败先怀疑测试"和"测试失败先改代码"之间
的选择，是靠具体证据定的，不是靠习惯。

### 发版前的最终清单（token 到手后照这个走）

```bash
# 1. 确认闸门（本地，不需要 token）
python tests/run_all.py --with-cpp
python tools/docs_audit.py --strict
python scripts/dry_run_release.py

# 2. 设置凭据
$env:GH_TOKEN = "..."    # 只需 repo 权限
$env:GC_TOKEN = "..."    # 可选，没有就只发 GitHub

# 3. 看当前状态（这一步会连网，需要 token）
python scripts/release.py status

# 4. 发 dev（会自动跑本地闸门，不过就拒绝发）
python scripts/release.py dev

# 5. 攒够 10 个 dev 之后发正式版
python scripts/release.py official
```

### 自查又抓到一个：89 MB 编译产物会被推成 release 资产

**现象。** 为了确认发布脚本到底会往 GitHub 推什么，直接调了 `collect()`：

```
修复前：4438 个文件 / 102.8 MB
修复后： 157 个文件 /   2.04 MB
```

102 MB 里 89 MB 是编译产物：

| 目录 | 文件数 | 大小 |
|---|---:|---:|
| `build_v7` | 2299 | 54.7 MB |
| `build_test` | 1891 | 34.7 MB |
| `build_qa_clean` | 56 | 1.9 MB |
| `build_gate` | 9 | 3.4 MB |
| `build_ab` | 23 | 0.6 MB |

**根因：两套排除规则不一致。**

`publish_release.py` 用的是：

```python
SKIP_DIRS = {..., "build", ...}
dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
```

`os.walk` 这里做的是**精确集合判断**，所以 `"build"` 只挡住名字正好叫 `build`
的目录，挡不住本仓库实际存在的 `build_v7` / `build_test` / `build_ab`。

而 `.gitignore` 里写的是 `build_*/`（前缀通配）—— 两套规则本来就不一致，
只是**一直没人在发布前看过 collect() 的输出**，所以没暴露。

**修法。** 增加一组前缀规则，让两边对齐：

```python
SKIP_DIR_PREFIXES = ("build_", "cmake-build-")
dirnames[:] = [d for d in dirnames
               if d not in SKIP_DIRS and not d.startswith(SKIP_DIR_PREFIXES)]
```

**这不只是"上传慢"。** release 页面上会挂一堆 `.obj`/`.exe`/`.pdb`，
而且 `build_ab/tree/...` 这类路径带着本机目录结构，没有任何发布价值。
真正该发的是源码树 + 文档 + 脚本（157 个文件 / 2 MB）。

**加了回归测试** `test_release_assets_exclude_build_artifacts`：
直接跑真实的 `collect()`，断言没有 `build*` 目录混进来、总量不超 8 MB、
文件数不超 600，同时确认 `README.md` / `VERSION` / `CHANGELOG.md` 还在
（别为了瘦身把它们误伤）。

**验证这条测试不是空转**：把修复临时改回坏状态再跑一遍 ——
报出「release 资产里混进了 4281 个编译产物」，退出码 1。恢复后通过。

> 这类"规则写了但没生效"的问题，光读代码看不出来，必须**真的把输出打出来看**。
> 这也是为什么发布前要跑 `dry_run_release.py` 和 `collect()` 的计数：
> 它们不需要 token，却能在推送之前暴露全部资产问题。

### 从干净克隆构建：陌生人视角验收

前两轮查的是发布**脚本**。这一轮查发布**产物本身能不能用** ——
做法是在一个空目录里 `git clone` 本地仓库，然后从零构建、逐条跑命令。
这是唯一能发现"我们本地有 build 目录所以看不出来"那类问题的方法。

**结果（v0.11.0-dev.13）：**

| 项 | 结果 |
|---|---|
| 跟踪文件数 | **156** |
| 跟踪的 `build*` 目录 | **0** |
| 顶层结构 | `.github` `android_app` `converter` `core_engine` `data` `desktop_train` `docs` `scripts` `tests` `tools` + 9 个根文件 |
| 从零构建 | **OK，17.2 秒**，产物 419,328 字节 |
| 7 个子命令 | 全部 **exit=0** |

所以一个陌生人拿到仓库后，`zig c++ ...` 一条命令就能出可执行文件，
不需要任何本机状态。

### 发现的缺口：实现了但没人发现

`omni_cli` 的分发里有 9 个子命令，但**帮助文本只列了 7 个**：

- `lmhead-bench`（本轮之前几轮一直在用它做 A/B）没列；
- `gen`（只走 top-k 采样路径）没列。

还有一处逻辑问题：`argc < 3` 就打印 usage，
可 `kernel-bench` **根本不需要模型参数** —— 任何人想不带参数先看看能干什么，
都会在读到帮助之前被 `return 2`。

**修法**：usage 补全 9 个命令 + 3 个环境变量；新增 `help` / `-h` / `--help`
（退出码 0，与"参数错误"的 2 区分开）；无参数时打印完整帮助。

修完实测 9 个命令全部可跑：

```
info           exit=0  file      : 334 MB (mmap)
logits         exit=0  LOGITS 151936
gen            exit=0  IDS 5
session        exit=0  {"prefix": 64, "new_tokens": 8, ...}
bench-median   exit=0  {"prefill_tokens": 8, ...}
lmhead-bench   exit=0  {"variant": "full_logits", ...}
kernel-bench   exit=0  # kernel-bench  hidden=256 ffn=512 vocab=1024 ...
```

### 新增测试 test_cli_usage_lists_only_working_commands

从源码里抽两组名字做**双向**断言：

- usage 里列出的命令 → 分发里必须有对应分支（防"文档列了但没实现"）；
- 已实现的命令 → usage 里必须列出（防"实现了但没人知道"）。

写这条测试时**连续失败两次**，两次都是测试自己的问题，记下来：

1. 只匹配 `cmd == "x"`，把 `kernel-bench` 误报成没实现。
   实际上它走的是提前分流：`std::string(argv[1]) == "kernel-bench"`。
   → 补上第二种分发形态。

2. 补了还不行，因为 `argv[1]` 外面套着 `std::string(...)`，
   正则 `argv\[1\]\s*==` 匹配不到 `argv[1]) ==`。
   → 改成 `argv\[1\][^"]*==`。

两次教训一样：**"找不到"要先怀疑找的方法，而不是立刻改代码。**
如果第一次就认定是代码的 bug 去"修" `kernel-bench`，那就把好好的代码改坏了。

## 首次发布的准备清单（token 到手后照着走）

本节是**当前仓库的真实状态** + 拿到 token 之后要做的事。
所有"流程层面"的问题都已在本节对应位置修好并加了测试，
剩下的只有"需要凭据才能执行"的动作。

### 当前状态（无需 token 就能确认的）

| 项 | 值 |
|---|---|
| 本地 commit | `979632c`（dev.21 之后） |
| 本地 tag | `v0.11.0-dev.1` … `v0.11.0-dev.21`，**21 个 dev** |
| 本地 `git remote -v` | **空 —— 一个远端都没配** |
| 线上 release 列表 | **空 —— 从未发布过** |
| `VERSION` | 与最新 tag 一致（由 `dry_run_release.py` 断言） |
| 发布包 | 159 文件 / **2.14 MB** / 编译产物 0 个 |
| 与 git 跟踪文件对比 | 158 个全部打包 + `models/.gitkeep`，**无遗漏无多余** |

「21 个 dev」远超 10 dev → 正式版的门槛，数量条件早已满足。

### 这一轮补上的两个真实缺陷

#### 缺陷 1：没有建仓逻辑（首次发布必然失败）

`publish_release.py` 的每一行都直接调 `/repos/{owner}/{repo}/...`。
仓库不存在时**全部 404** —— 而本仓库线上确实是空的。
失败点还很深：上传 159 个 blob 的第 1 个就 404，看不出根因。

`publish_gitcode.py` 更糟：连仓库存在性都不检查，直接写 `/contents/...`，
最后只会打印 `failed=159`。

修法：

| 平台 | 处理 |
|---|---|
| GitHub | 缺仓库时 `POST /user/repos` **自动创建**，然后继续；已存在就跳过；其他错误码（如 403 权限不足）**原样报出，不吞** |
| GitCode | 没有可靠的程序化建仓接口 → **尽早失败**（退出码 2）并给出网页建仓链接，而不是让 159 个文件逐个 404 |

#### 缺陷 2：正式版 release notes 会变成整份 CHANGELOG

见 CHANGELOG dev.21。`text.find("## [" + ver + "]")` 在正式版上找不到标题
（CHANGELOG 里只有 dev 条目），回退成整个文件 68175 字符。
而且这段逻辑有**三份副本**，修的时候只修一处。

现在三处统一走 `extract_release_notes()`：正式版优先回退到该基版本
**编号最大的 dev 段**，并说明来源；完全找不到才回退整份文件且带 `[!]` 告警。

### token 到手后的执行顺序

```bash
# 0. 确认两项自检都过（不需要 token）
python scripts/dry_run_release.py
python tests/run_all.py

# 1. 配 GitHub 远端（本地目前一个 remote 都没有）
git remote add origin https://github.com/jiang114514s/OmniEdge.git
git push -u origin main
git push origin --tags

# 2. 发布正式版 v0.11.0（脚本会自动建仓、生成 notes、打 tag、发 release）
export GH_TOKEN=...
python scripts/publish_release.py \
    --repo OmniEdge \
    --tag v0.11.0 \
    --message "OmniEdge v0.11.0" \
    --title "OmniEdge v0.11.0" \
    --body-file CHANGELOG.md

# 3. 同步 GitCode
export GC_TOKEN=...
python scripts/publish_gitcode.py \
    --owner jiang114 --repo OmniEdge \
    --tag v0.11.0 --title "OmniEdge v0.11.0" \
    --notes-file CHANGELOG.md
```

**注意 v0.11.0 的 release notes 会取自 dev.21 段落** —— 因为 CHANGELOG 里
还没有 `## [0.11.0]` 汇总条目。如果希望正式版有独立 notes，
**发布前先补写一段 `## [0.11.0] - <日期>`**，`extract_release_notes` 会精确命中它。

### 发布后的收尾（按 10 dev → 正式版策略）

策略要求：保留正式版 + 最近 3 个 dev，删掉其余 dev。
当前有 21 个 dev，发布 v0.11.0 后应清理 `v0.11.0-dev.1` ~ `v0.11.0-dev.18`。

### 仍未验证的项目（不能因为发布就当成已验）

| 项 | 状态 |
|---|---|
| Vulkan 真实 GPU 吞吐 | **未测**。本机只有虚拟显示驱动（OrayIddDriver / Ctyun CVGDOD），无真实 GPU |
| ARM dotprod **运行时**加速 | **未测**。只验证了编译通过 + 宏被编入 + generic 负对照 |
| Android NDK 构建 | **失败**（`fatal error: 'features.h' file not found`） |
| 真机 `vmRSS` / 落核 / TTFT | **未测** |
| 真实困惑度（自然语言） | **未测**。本机无 Qwen tokenizer |

这些在 `docs/benchmark.md` 里都已标注为未验证，发布时不得改写措辞。
