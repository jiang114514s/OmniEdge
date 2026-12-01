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
https://raw.gitcode.com/jiang114/OmniEdge/raw/main/README.md -> 200（正文可读）
```

## 2. 写权限：只有所有者

| 动作 | 匿名用户 | 外部登录用户 | 仓库所有者 |
|---|---|---|---|
| 浏览 / 克隆 / 下载 Release | ✅ | ✅ | ✅ |
| 提 Issue / PR | ❌ | ✅（需登录） | ✅ |
| 直接 push 到 `main` | ❌ | ❌ | ✅ |
| 修改已有文件 / 删除分支 | ❌ | ❌ | ✅ |

实测：匿名调用写接口 `PUT /contents/...` 返回 **401**（被拒）。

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

## 5. 报告问题

发现安全问题请开 Issue（不要贴复现用的敏感数据），或直接提 PR 修。
本项目是推理/训练引擎，**不处理用户数据、不上传任何内容**，模型与日志都在本地。
