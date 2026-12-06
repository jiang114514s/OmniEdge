# 访问权限与安全策略（Access & Security）

> 一句话：**任何人都能看，只有所有者能改，仓库里没有任何凭证。**

## 1. 公开只读（无需登录 / 无需注册）

| 平台 | 地址 | 匿名可见 |
|---|---|---|
| GitHub | https://github.com/jiang114514s/OmniEdge | ✅ 全部文件、README / ARCHITECTURE / docs / 源码 / Release |
| GitCode | https://gitcode.com/jiang114/OmniEdge | ✅ 同上（国内直连） |

实测（不带任何凭证的请求）：

```
https://github.com/jiang114514s/OmniEdge                    -> 200
https://gitcode.com/jiang114/OmniEdge                       -> 200
https://gitcode.com/jiang114/OmniEdge/raw/main/README.md    -> 200（5890 字节，正文可读）

> **修正记录（v0.11.0-dev.13 实测）**：上面这行原先写的是
> `https://raw.gitcode.com/jiang114/OmniEdge/raw/main/README.md -> 200`。
> 复测发现**那个子域名返回 403**（HEAD 和 GET 都是），并不能读。
> 能读的是 `gitcode.com/.../raw/...` 这条路径。已改。
>
> 顺带记一条方法论：403 不代表仓库不存在 ——
> `https://gitcode.com/jiang114/OmniEdge` 本身是 **200**，仓库在。
> 错的是 raw 的域名形式，不是仓库。把这两件事混在一起会得出
> "发布失败"的错误结论。
>
> 复核命令（三条都要跑，只看一条会误判）：
>
> ```bash
> curl -s -o /dev/null -w '%{http_code}\n' https://github.com/jiang114514s/OmniEdge
> curl -s -o /dev/null -w '%{http_code}\n' https://gitcode.com/jiang114/OmniEdge
> curl -s -o /dev/null -w '%{http_code} %{size_download}\n' \
>   https://gitcode.com/jiang114/OmniEdge/raw/main/README.md
> ```


```

> **观察时间 2026-12-01；2026-12-03 的文档复核环境没有外网（`web_fetch` 对该 URL 超时），
> 上面三条本次未重测**，属于"当时为真、需联网复核"的断言。复核命令：
> `curl -sI <url> | head -1`（期望 200）；若返回 404/403 说明仓库路径或可见性变了。

## 2. 写权限：只有所有者

| 动作 | 匿名用户 | 外部登录用户 | 仓库所有者 |
|---|---|---|---|
| 浏览 / 克隆 / 下载 Release | ✅ | ✅ | ✅ |
| 提 Issue / PR | ❌ | ✅（需登录） | ✅ |
| 直接 push 到 `main` | ❌ | ❌ | ✅ |
| 修改已有文件 / 删除分支 | ❌ | ❌ | ✅ |

实测：匿名调用写接口 `PUT /contents/...` 返回 **401**（被拒）。

> 同上：**2026-12-01 观察，2026-12-03 复核环境无外网，未重测。**
> 复核命令：`curl -s -o /dev/null -w '%{http_code}\n' -X PUT https://api.github.com/repos/jiang114514s/OmniEdge/contents/README.md`
> （期望 401；401 表示"无凭证"，而不是"无权限"）。

分支保护（GitHub `main`）：

```
allow_force_pushes : false     # 谁都不能强推覆盖历史
allow_deletions    : false     # 分支不可删
collaborators      : 仅 jiang114514s（admin）
```

## 3. 凭证策略

- 仓库内**不存任何 token / 密码 / 私钥**（已全仓扫描 `ghp_`、`PYP-`、口令字串，0 命中）。
- 发布脚本 `scripts/publish_release.py` / `publish_gitcode.py` 只从环境变量读
  `GH_TOKEN` / `GC_TOKEN`，**从不写入文件、不打印**。
- 泄露应急：到 GitHub Settings → Developer settings 撤销 token；GitCode 同理；然后
  在本机 `unset GH_TOKEN GC_TOKEN` 重发。

> 注意：token 能推送就等于能改代码。**不要把 token 贴进 issue / 聊天 / 截图**，
> 需要给协作者权限时，用平台的 Collaborator 邀请，而不是共享 token。

## 4. CI 权限

`.github/workflows/ci.yml` 只读仓库内容、不使用任何 secret：

```yaml
permissions:
  contents: read
```

## 4.1 账号本身怎么保护（"别人登不上我的账号"）

代码仓的权限只管"能不能改代码"，账号安全要靠平台侧：

| 措施 | 怎么做 | 作用 |
|---|---|---|
| 开 2FA | GitHub：Settings → Password and authentication → Two-factor authentication；GitCode：设置 → 安全设置 | 密码泄露也登不进 |
| token 最小权限 | 只勾 `repo`（GitHub）/ 只勾仓库读写（GitCode），**不要**勾 `admin`、`delete_repo` | 即使泄露也删不掉仓库 |
| token 定期轮换 | 每次公开发布后重新生成一次，旧的立即 Revoke | 缩短泄露窗口 |
| 不在任何地方贴 token | 包括 issue、聊天、截图、CI 日志 | 这是最常见的泄露途径 |
| 检查登录记录 | GitHub：Settings → Sessions；GitCode：安全设置 → 登录日志 | 发现陌生设备立刻改密 + 退出全部会话 |

本仓库的发布脚本**只从环境变量读 token**，运行结束不落盘；你在本机跑完可以
`unset GH_TOKEN GC_TOKEN`（PowerShell：`Remove-Item Env:GH_TOKEN`）。

## 5. 报告问题

发现安全问题请开 Issue（不要贴复现用的敏感数据），或直接提 PR 修。
本项目是推理/训练引擎，**不处理用户数据、不上传任何内容**，模型与日志都在本地。
