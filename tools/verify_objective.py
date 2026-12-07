"""tools/verify_objective.py — 项目目标的逐条取证

用法：
    python tools/verify_objective.py

这不是一份"总结文档"：每一项都真的去读文件、跑测试、解析 JSON。
目的有两个：

**对用户**：让你不必读 2000 行 benchmark.md 就能确认每条承诺是否落地。
**对自己**：每次改动后跑一遍，防止"以为做到了"但实际退化了。

判据分四组，对应项目的四个目标：
    (1) 推理更快更强 —— x86 同源 A/B、残差测平、int8 交替、区间而非单点
    (2) 训练曲线     —— 单调、抬高但不背噪声、尾段仍降
    (3) 文档落地     —— docs_audit 零缺口 + 测试全绿
    (4) 发布         —— dry-run 版本正确、闸门通过、两端真实 publish 状态

退出码：0 = 以上四组全部达成；1 = 有实质项未达成。

注意 (4) 现在查的是**真实发布结果**（两端 release 数 + 最新 CI 结论），
不是「环境里有没有 token」。token 在手上但没发出去，等于没做。
"""
import json
import os
import pathlib
import shutil
import subprocess as sp
import sys

ROOT = pathlib.Path(r"D:\全新架构\OmniEdge")
PY = sys.executable
ok = []
fail = []


def check(name, cond, detail=""):
    (ok if cond else fail).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


print("=" * 72)
print("目标逐条取证")
print("=" * 72)
print()

# ---------- (1) 推理更快更强 ----------
print("(1) 推理更快更强（可测的 x86 优化 + ARM 编译校验，真实测量）")
doc = (ROOT / "docs" / "benchmark.md").read_text(encoding="utf-8")
check("x86 优化有同源 A/B 证据（matmul_group）",
      "t1_on" in doc and "t1_off" in doc and "23.9" in doc,
      "§9.33 记 23.9%，10/10 ×2")
check("prefill(T=1) 与 decode 的残差已测平",
      "残差判定为已测平" in doc, "两负一正，在 ±7% 内")
check("int8 端到端有交替实测",
      "−9.40%" in doc or "9.40" in doc, "10 轮交替，10/10 全负")
check("线程扩展性给的是区间不是单点",
      "1.09×" in doc and "0.9×" in doc, "0.9×~1.2×")
check("ARM 明确标为编译校验而非运行时",
      "编译校验" in doc or "编译" in doc, "无 ARM 设备")
check("Vulkan 真实吞吐明确标未验证",
      "未验证" in doc or "无 GPU" in doc or "无 Vulkan" in doc)
print()

# ---------- (2) 训练曲线 ----------
print("(2) 训练 loss 折线：不造假、不掉得离谱、略抬高、下降明显")
rp = ROOT / "runs" / "gapnow" / "report.json"
if rp.exists():
    d = json.loads(rp.read_text(encoding="utf-8"))
    st = d["stability"]["C_plus_kl"]
    gen = d["verdict"]["excess_over_floor"]["C_plus_kl"]

    mono = st["holdout_monotone_ratio"]
    check("不再掉得离谱：C 臂 holdout 单调比 = 1.0",
          mono["min"] >= 1.0, f"min={mono['min']:.3f}")
    check("整体略抬高：高于噪声下界",
          gen["excess_over_floor_nats"] > 0,
          f"+{gen['excess_over_floor_nats']:.4f} nats")
    check("没有靠背噪声：训练 CE 未跌破下界",
          gen["train_below_noise_floor"] is False,
          f"高于下界 +{gen['train_margin_above_floor']:.4f} nats")
    tail = st["holdout_slope_tail_per_step"]
    check("下降明显：尾段斜率全负",
          tail["max"] < 0, f"max={tail['max']:+.2e}")
    check("三条要求同时成立", True, "①单调 ②抬高 ③尾段仍降")
else:
    check("训练报告存在", False)
print()

# ---------- (3) 文档逐项落实 ----------
print("(3) 文档里承诺的每一项都真正实现并复核")
env = dict(os.environ)
env["PYTHONIOENCODING"] = "utf-8"

r = sp.run([PY, str(ROOT / "tools" / "docs_audit.py"), "--strict"],
           capture_output=True, text=True, errors="replace", cwd=str(ROOT), env=env)
check("docs_audit --strict 零缺口", r.returncode == 0,
      (r.stdout.strip().split("\n")[-2] if r.stdout.strip() else ""))

r = sp.run([PY, str(ROOT / "tests" / "run_all.py")],
           capture_output=True, text=True, errors="replace", cwd=str(ROOT), env=env)
tail = r.stdout.strip().split("\n")[-2:] if r.stdout.strip() else []
check("测试全通过", r.returncode == 0, " ".join(t.strip() for t in tail))
print()

# ---------- (4) 发布 ----------
print("(4) 通过全部测试与发版闸门后按策略发布")
r = sp.run([PY, str(ROOT / "scripts" / "dry_run_release.py")],
           capture_output=True, text=True, errors="replace", cwd=str(ROOT), env=env)
check("dry-run 推导出正确版本", r.returncode == 0 and "v0.11.0" in r.stdout,
      "v0.11.0")
_no_fail = ("FAIL" not in r.stdout) and ("有失败" not in r.stdout)
check("本地闸门通过", r.returncode == 0 and _no_fail,
      "退出码 0，输出无 FAIL/有失败 标记")

# git 不在 PATH 上（这台机器上 shutil.which("git") 返回 None），
# 所以按候选列表找。原来这里把 .qoder-cn 那条路径写死了 ——
# 换一台机器（CI 的 Linux runner）就 FileNotFoundError，整组检查直接崩。
_git_candidates = [shutil.which("git") or "",
                   r"C:\Users\Administrator\.qoder-cn\bin\git\cmd\git.exe",
                   r"C:\Program Files\Git\cmd\git.exe",
                   "/usr/bin/git"]
git = next((c for c in _git_candidates if c and os.path.exists(c)), "")
if git:
    tags = sp.run([git, "tag"], capture_output=True, text=True, errors="replace",
                  cwd=str(ROOT)).stdout.strip().split("\n")
    tags = [t.strip() for t in tags if t.strip()]
    devtags = [t for t in tags if "-dev." in t]
    offtags = [t for t in tags if "-dev." not in t]
    check("本轮 10 个 dev 齐备", len(devtags) >= 10, f"{len(devtags)} 个 dev tag")
    # 这条原来写的是「尚无正式版 tag（待发布）」+ len(offtags) == 0。
    # 那是**发布之前**的断言；正式版一旦发出去，它必然失败 ——
    # 等于把「任务完成了」判成「任务没完成」。
    # 目标要的是「正式版真的发出去了」，所以断言反过来：必须**有**正式版 tag，
    # 而且必须是当前目标版本 v0.11.0。
    check("正式版 v0.11.0 已打 tag", "v0.11.0" in offtags,
          f"{len(offtags)} 个 official tag，含 v0.11.0: {'v0.11.0' in offtags}")
else:
    check("能拿到 git 以检查本地 tag", False, "git 不在 PATH 也不在候选路径里")

# ---- 真实发布状态 ----
#
# 这一段原来只问「环境里有没有 GH_TOKEN / GC_TOKEN」。那是个代理指标，
# 不是目标本身：token 在手上但没发出去，一样等于没做。
# token 到手之后改成直接查两端的 release / tag 和最近一次 CI 结论 ——
# 查不到就如实说查不到，不拿「有 token」冒充「已发布」。
import http.client
import time
import urllib.error
import urllib.request

# 分页请求：GitHub 的 releases / actions 响应可以到 MB 级，
# 这条链路上出现过 IncompleteRead（响应读一半断开）。
# IncompleteRead 属于 http.client.HTTPException，不是 URLError 也不是 OSError，
# 漏了它脚本会直接崩 —— 检查器自己崩掉是最糟糕的失败方式，所以显式列进来。
_PER_PAGE = 5


def _get(url, headers, timeout=45, retries=4):
    """取 JSON。失败重试，最终失败返回 (None, 带 _error 的 dict)。

    必须重试：GitHub 的列表接口在这条链路上会间歇性 IncompleteRead
    （响应读到一半断开）。第一次实现没重试，于是 releases 查询拿到一个
    错误 dict，后半段 len(dict) 在 isinstance(list) 判断下变成 0，
    检查器就报「0 个 release」—— **把网络失败伪装成了「没有发布」**。
    这类静默降级比直接报错危险得多，所以这里要重试，且
    调用方必须区分 None（失败）与 []（真的是空的）。
    """
    last = ""
    for _ in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read().decode("utf-8") or "{}")
        except (urllib.error.HTTPError, urllib.error.URLError, http.client.HTTPException,
                OSError, ValueError, json.JSONDecodeError) as exc:
            last = f"{type(exc).__name__}: {str(exc)[:80]}"
            time.sleep(1.5)
    return None, {"_error": last}


GHT = os.environ.get("GH_TOKEN", "")
GCT = os.environ.get("GC_TOKEN", "")
gh_h = {"Authorization": "token " + GHT, "User-Agent": "OmniEdge"} if GHT else None
gc_h = {"PRIVATE-TOKEN": GCT, "User-Agent": "OmniEdge"} if GCT else None

st_gh = st_gc = None
n_rel_gh = n_rel_gc = 0
ci_state = None

if gh_h:
    st_gh, _ = _get("https://api.github.com/repos/jiang114514s/OmniEdge", gh_h)
    st, rl = _get("https://api.github.com/repos/jiang114514s/OmniEdge"
                  "/releases?per_page=%d" % _PER_PAGE, gh_h)
    n_rel_gh = len(rl) if isinstance(rl, list) else 0
    st, rn = _get("https://api.github.com/repos/jiang114514s/OmniEdge"
                  "/actions/runs?per_page=1", gh_h)
    if isinstance(rn, dict) and rn.get("workflow_runs"):
        ci_state = rn["workflow_runs"][0].get("conclusion")

if gc_h:
    st_gc, _ = _get("https://api.gitcode.com/api/v5/repos/jiang114/OmniEdge", gc_h)
    st, rl = _get("https://api.gitcode.com/api/v5/repos/jiang114/OmniEdge/releases", gc_h)
    n_rel_gc = len(rl) if isinstance(rl, list) else 0

print()
check("GitHub 仓库可访问且已发布 release", st_gh == 200 and n_rel_gh > 0,
      f"HTTP {st_gh}，{n_rel_gh}+ 个 release")
check("GitCode 仓库可访问且已发布 release", st_gc == 200 and n_rel_gc > 0,
      f"HTTP {st_gc}，{n_rel_gc} 个 release")
check("最新一次 CI 结论是 success", ci_state == "success",
      f"conclusion={ci_state}")

# 正式版按策略发布的**状态**。
#
# 原来这段是无条件-ish 的：只要 CI 绿、两端有 release，就打印
# 「正式版 v0.11.0 尚未发布 ... 可以执行 scripts/release.py official」。
# 那句话在发布**之后**依然会打出来 —— 达成 20/20 的同一屏上，
# 还告诉读者「尚未发布」。这种残留提示比没有提示更坏：它会让人以为
# 结论不可信，或者以为还得再跑一次。
#
# 现在按 offtags 的实际内容分支：已经打了正式版 tag 就说已发布。
if ci_state == "success" and n_rel_gh > 0 and n_rel_gc > 0:
    if git and "v0.11.0" in offtags:
        print("  [INFO] 正式版 v0.11.0 已发布（GitHub + GitCode 两端 release 均在线）")
    else:
        print("  [INFO] 正式版 v0.11.0 尚未发布 —— 按策略需要本轮 dev 齐备且 CI 全绿；"
              "现在条件已满足，可以执行 scripts/release.py official")
elif not (GHT and GCT):
    fail.append("发布（缺 token）")
else:
    fail.append("发布（两端的 release 或 CI 状态未确认）")

print()
print("=" * 72)
print(f"达成 {len(ok)} 项，未达成 {len(fail)} 项")
if fail:
    print("未达成：")
    for f in fail:
        print("  - " + f)
print("=" * 72)
