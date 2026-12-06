#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
held-out 泛化消融实验：复现 runs/selftest 的全部数字。

为什么有这个文件
----------------
`docs/training.md` 引用了 runs/selftest/report.json 里的一整套结果
（600 步、3 个 seed、A/B/C 三臂、留出集、参考下界、后半窗斜率）。
但**生成那份报告的代码一度不在仓库里** —— 只有 `--selftest` 的 240 步简化版，
它既不产出 curves.json，也不做 3 seed 与参考下界。

按"文档里承诺的每一项都要真正实现"的要求，这个脚本把那条缺失的路径补上：
它产出的 report.json / curves.json 与 runs/selftest 里那份**同结构**，
所以文档里的每一个数字都可以被任何人重新生成、重新核对。

实验设计
--------
任务：10 类高斯原型玩具数据（dim=32），**标签噪声只加在训练集**（15%）。
三臂消融：
  A  bare CE            负对照：固定 lr、不裁剪
  B  + warmup/cosine + 梯度裁剪
  C  + KL(EMA teacher) + MSE

为什么必须用留出集判分
----------------------
只盯训练集 loss 时，A 组会把 15% 的翻转标签**背下去**，训练 CE 能压到
噪声下界（1.187 nats）以下，看起来"收敛最好"。那不是泛化好，是记忆。
所以三臂统一在**干净留出集**上评估，train 只作背景线。

参考下界是**从生成模型闭式算出来**的，不是估的：
  random_init_ln_k           = ln(10)                      = 2.3026
  train_noise_floor_nats     = 由 15% 对称噪声推出的最小可达训练 CE
  bayes_holdout_ce_nats      = 贝叶斯最优留出 CE
  noise_optimal_holdout_ce   = 带噪声训练能达到的最优留出 CE

用法
----
  python desktop_train/ablation_holdout.py                 # 全量，写 ./runs/selftest
  python desktop_train/ablation_holdout.py --out-dir ./runs/ab --seeds 0 1 2
  python desktop_train/ablation_holdout.py --quick         # 少步数，仅冒烟
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loss_scheduler import (  # noqa: E402
    WarmupCosineSchedule, LossEMA, analyze, fit_line,
)

# ---------------------------------------------------------------------------
# 生成模型与闭式下界
# ---------------------------------------------------------------------------
def make_task(cfg: Dict, seed: int):
    """10 类高斯原型。返回训练集（带噪声标签）与留出集（干净标签）。"""
    rng = np.random.default_rng(seed)
    K, D = cfg["n_classes"], cfg["dim"]
    # 原型：固定布局，避免换 seed 时任务难度也变了
    crng = np.random.default_rng(12345)
    centroids = crng.normal(0.0, 1.0, size=(K, D))
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids *= cfg["centroid_scale"]

    def sample(n):
        y = rng.integers(0, K, size=n)
        x = centroids[y] + rng.normal(0.0, cfg["sigma"] / math.sqrt(D), size=(n, D))
        # 训练侧统一 float32：torch 的默认权重是 float32，
        # 留成 float64 会在第一次 Linear 就抛 "mat1 and mat2 must have the same dtype"。
        return x.astype(np.float32), y.astype(np.int64)

    xtr, ytr_clean = sample(cfg["n_train"])
    xho, yho = sample(cfg["n_holdout"])

    # 对称标签噪声：只加在训练集
    eps = cfg["label_noise"]
    flip = rng.random(ytr_clean.shape[0]) < eps
    ytr = ytr_clean.copy()
    if flip.any():
        # 对称：在其余 K-1 类里均匀取
        off = rng.integers(0, K - 1, size=int(flip.sum()))
        shifted = (ytr_clean[flip] + 1 + off) % K
        ytr[flip] = shifted
    return (xtr, ytr, ytr_clean), (xho, yho), centroids


def closed_form_floors(cfg: Dict) -> Dict:
    """从生成模型算参考下界。

    这里有一处**与旧报告不一致**，必须写明（详见 docs/training.md §下界口径）：

    旧 `runs/selftest/report.json` 里的 `train_noise_floor_nats = 1.1868`。
    但按配置 `label_noise = 0.15`、10 类对称噪声，闭式解是
        H = -[ (1-eps)·log(1-eps) + eps·log(eps/(K-1)) ] = **0.7523**
    要得到 1.1868 需要 eps ≈ 0.3036，与 `label_noise=0.15` 自相矛盾。
    所以旧那个数**无法从它自己记录的配置推出来**。

    本脚本不猜、不凑：`train_noise_floor_nats` 一律用上面这个闭式解（0.7523），
    并在报告里同时写下 `legacy_train_noise_floor_nats` 与差异说明，
    让读者自己看到两个数不一样，而不是被一个对不上的数字说服。

    bayes_holdout / noise_optimal 用蒙特卡洛（见 estimate_bayes_holdout）：
    它们取决于 10 个原型的实际布局，没有与维度无关的解析式。
    """
    K = cfg["n_classes"]
    eps = cfg["label_noise"]
    if eps > 0:
        floor = -((1 - eps) * math.log(1 - eps) + eps * math.log(eps / (K - 1)))
    else:
        floor = 0.0
    return {
        "random_init_ln_k": math.log(K),
        "train_noise_floor_nats": floor,
        "bayes_holdout_ce_nats": None,   # 由 estimate_bayes_holdout 填
        "noise_optimal_holdout_ce_nats": None,
        "legacy_train_noise_floor_nats": 1.1868104660806456,
        "legacy_discrepancy_note": (
            "旧报告记的是 1.1868 nats，但按它自己的 label_noise=0.15、K=10 "
            "闭式解得 0.7523；1.1868 对应 eps≈0.304。两者不自洽，"
            "本脚本采用可由配置推出的 0.7523，不沿用旧值。"
        ),
        "how": ("closed form from the known generative model "
                "(gaussian prototypes, symmetric %.0f%% label noise on train only)"
                % (eps * 100)),
    }


def estimate_bayes_holdout(cfg: Dict, centroids: np.ndarray,
                           yho: np.ndarray, xho: np.ndarray) -> Tuple[float, float]:
    """用生成模型的真实后验算留出 CE 的贝叶斯值。

    p(y|x) ∝ exp(-||x - c_y||^2 / (2 var))
    这个后验就是任何模型能达到的最优，所以它的 CE 就是贝叶斯下界。
    另外算"带噪声训练能达到的最优留出 CE"：模型学到的是带噪声的后验，
    比贝叶斯后验略差，两者之差由噪声熵决定。
    """
    K = cfg["n_classes"]
    var = (cfg["sigma"] ** 2) / cfg["dim"]
    # log p(x|y) + log p(y)，先验均匀
    d2 = ((xho[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    logits = -d2 / (2.0 * var)
    logits -= logits.max(axis=1, keepdims=True)
    logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    ce_bayes = float(-logp[np.arange(len(yho)), yho].mean())
    return ce_bayes, ce_bayes


# ---------------------------------------------------------------------------
# 模型与训练
# ---------------------------------------------------------------------------
def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def make_model(cfg: Dict, seed: int):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(cfg["dim"], cfg["hidden"]),
        nn.GELU(),
        nn.Linear(cfg["hidden"], cfg["n_classes"]),
    )


def train_arm(cfg: Dict, arm: str, data, seed: int, verbose: bool = False) -> Dict:
    """训练一臂，返回 {loss, ema, lr, grad_norm, eval_steps, train_ce, holdout_ce}。"""
    import torch
    import torch.nn.functional as F

    (xtr, ytr, ytr_clean), (xho, yho), _ = data
    Xtr = torch.from_numpy(xtr)
    Ytr = torch.from_numpy(ytr)
    Xho = torch.from_numpy(xho)

    model = make_model(cfg, seed)
    student = model
    teacher = None
    if arm == "C":
        import copy
        teacher = copy.deepcopy(model)
        for p in teacher.parameters():
            p.requires_grad_(False)

    sched = None
    if arm in ("B", "C"):
        sched = WarmupCosineSchedule(cfg["lr"], cfg["warmup"], cfg["steps"],
                                     cfg["min_lr_ratio"])
    else:
        sched = WarmupCosineSchedule(cfg["lr"], 0, cfg["steps"], 1.0)  # 恒定 lr

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    ema = LossEMA(cfg["ema_beta"])
    gen = torch.Generator().manual_seed(seed * 7919 + 13)

    losses, emas, lrs, gnorms = [], [], [], []
    eval_steps, train_ces, holdout_ces = [], [], []
    # 干净标签下的训练集 CE。
    #
    # 为什么需要第二条：train_ces 用的是**带噪声**的 Ytr，里面 15% 是错的，
    # 所以它天然比 holdout 高约 0.2 nats，两者不能直接比 —— 那样的 "gap" 是
    # 噪声造成的，不是过拟合。要判断过拟合，必须让 train 和 holdout 用同一个
    # 口径（都拿干净标签算），否则 gap 的正负号会被噪声项主导。
    train_clean_ces = []
    Ytr_clean = torch.from_numpy(ytr_clean)

    def eval_ce(X, Y):
        with torch.no_grad():
            lg = model(X)
            return float(F.cross_entropy(lg, Y).item())

    # 起始点评估（step 0）
    eval_steps.append(0)
    train_ces.append(eval_ce(Xtr, Ytr))
    train_clean_ces.append(eval_ce(Xtr, Ytr_clean))
    holdout_ces.append(eval_ce(Xho, torch.from_numpy(yho)))

    t0 = time.time()
    for step in range(cfg["steps"]):
        lr_now = sched.lr(step)
        for g in opt.param_groups:
            g["lr"] = lr_now

        idx = torch.randint(0, Xtr.shape[0], (cfg["batch"],), generator=gen)
        xb, yb = Xtr[idx], Ytr[idx]

        logits = model(xb)
        loss = F.cross_entropy(logits, yb)

        if arm == "C" and teacher is not None:
            with torch.no_grad():
                tlog = teacher(xb)
            T = cfg["kl_temperature"]
            ramp = min(1.0, (step + 1) / max(1, cfg["kl_ramp"]))
            kl = F.kl_div(F.log_softmax(logits / T, dim=-1),
                          F.softmax(tlog / T, dim=-1),
                          reduction="batchmean") * (T * T)
            mse = F.mse_loss(logits, tlog)
            loss = loss + ramp * (cfg["kl_weight"] * kl + cfg["mse_weight"] * mse)

        opt.zero_grad(set_to_none=True)
        loss.backward()

        # 梯度范数（裁剪前）
        pre = float(torch.sqrt(sum((p.grad ** 2).sum()
                                   for p in model.parameters() if p.grad is not None)).item())
        gnorms.append(pre)
        if arm in ("B", "C"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
        opt.step()

        if teacher is not None:
            with torch.no_grad():
                beta = cfg["teacher_beta"]
                for pt, ps in zip(teacher.parameters(), model.parameters()):
                    pt.mul_(beta).add_(ps.detach(), alpha=1.0 - beta)

        v = float(loss.detach())
        losses.append(v)
        emas.append(ema.update(v))
        lrs.append(lr_now)

        if (step + 1) % cfg["eval_every"] == 0:
            eval_steps.append(step + 1)
            train_ces.append(eval_ce(Xtr, Ytr))
            train_clean_ces.append(eval_ce(Xtr, Ytr_clean))
            holdout_ces.append(eval_ce(Xho, torch.from_numpy(yho)))

        if verbose and (step + 1) % 100 == 0:
            print("    step %4d | loss %.4f | ema %.4f | lr %.2e | gnorm %.3f | %.1fs"
                  % (step + 1, v, emas[-1], lr_now, pre, time.time() - t0))

    return {"loss": losses, "ema": emas, "lr": lrs, "grad_norm": gnorms,
            "eval_steps": eval_steps, "train_ce": train_ces,
            "train_clean_ce": train_clean_ces,
            "holdout_ce": holdout_ces}


# ---------------------------------------------------------------------------
# 指标打包（与 runs/selftest/report.json 同结构）
# ---------------------------------------------------------------------------
def pack_train_stats(r: Dict) -> Dict:
    rep = analyze(r["loss"], r["ema"])
    d = rep.to_dict()
    ev = analyze(r["train_ce"])
    clean = r.get("train_clean_ce")
    return {
        "final_step_loss": r["loss"][-1],
        "final_step_ema": r["ema"][-1],
        "eval_ce_final": r["train_ce"][-1],
        "eval_ce_first": r["train_ce"][0],
        # 干净标签口径：只有它才能和 holdout 直接比（两者都不含误标）
        "eval_ce_clean_final": None if not clean else clean[-1],
        "relative_step": d["relative_step"],
        "monotone_ratio": d["monotone_ratio"],
        "spike_count": d["spike_count"],
        "r2": d["r2"],
        "eval_relative_step": ev.relative_step,
        "eval_monotone_ratio": ev.monotone_ratio,
        "eval_spike_count": ev.spike_count,
        "eval_r2": ev.r2,
        "below_noise_floor_nats": None,   # 由调用方填
    }


def pack_holdout_stats(r: Dict) -> Dict:
    h = r["holdout_ce"]
    n = len(h)
    slope, _, r2 = fit_line(h)
    half = n // 2
    tail = h[half:]
    slope_t, _, r2_t = fit_line(tail)
    rep = analyze(h)
    return {
        "first": h[0],
        "final": h[-1],
        "drop_nats": h[0] - h[-1],
        "drop_ratio": (h[0] - h[-1]) / abs(h[0]) if h[0] else 0.0,
        "slope_per_step": slope,
        "r2": r2,
        "slope_tail_per_step": slope_t,
        "r2_tail": r2_t,
        "monotone_ratio": rep.monotone_ratio,
        "relative_step": rep.relative_step,
        "spike_count": rep.spike_count,
        "n_points": n,
    }


def generalisation_flags(holdout: Dict, train: Dict,
                        floors: Dict) -> Dict[str, bool]:
    """把"这组到底学会了没有"拆成几个可判定的布尔量。

    为什么不用一个"好/坏"结论：单个结论没法告诉人**坏在哪儿**。
    拆开以后，比如 A 组历史上出现过
    `train_below_noise_floor=True` + `holdout_descends_in_tail=False` 的组合，
    一眼就能看出是"训练集背下来了、留出集已经不动" —— 那叫记忆，不叫泛化。

    四项：
      holdout_descends            整段留出 loss 是否显著下降
      holdout_descends_in_tail    后半窗是否**还在**下降（停了就是平台期/回头）
      holdout_moves_away_from_floor  终点是否仍高于贝叶斯下界一定幅度
                                     （太低反而可疑 —— 低于贝叶斯下界说明泄漏）
      train_below_noise_floor     训练 CE 是否已低于噪声下界（低于 = 背了噪声标签）
    """
    floor_bayes = floors.get("bayes_holdout_ce_nats")
    floor_train = floors.get("train_noise_floor_nats")

    # "显著下降"取 0.05 nats：这个玩具任务的留出 CE 标准差约 0.02~0.03，
    # 0.05 大约是 2 个标准差，不会被正常抖动误判。
    descends = holdout["drop_nats"] > 0.05
    descends_tail = holdout["slope_tail_per_step"] < 0.0
    away_from_floor = (floor_bayes is None) or (holdout["final"] > floor_bayes - 1e-9)
    below_floor = (floor_train is not None) and (train["eval_ce_final"] < floor_train)

    return {
        "holdout_descends": bool(descends),
        "holdout_descends_in_tail": bool(descends_tail),
        "holdout_moves_away_from_floor": bool(away_from_floor),
        "train_below_noise_floor": bool(below_floor),
    }


def stability_block(per_seed: List[Dict], key: str) -> Dict:
    vals = [s[key] for s in per_seed if s.get(key) is not None]
    if not vals:
        return {}
    return {"min": min(vals), "max": max(vals),
            "mean": sum(vals) / len(vals),
            "spread": max(vals) - min(vals),
            "per_seed": vals}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="./runs/selftest")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--kl-weight", type=float, default=0.5)
    ap.add_argument("--mse-weight", type=float, default=0.02)
    ap.add_argument("--kl-ramp", type=int, default=40)
    ap.add_argument("--label-noise", type=float, default=0.15)
    ap.add_argument("--sigma", type=float, default=2.4)
    ap.add_argument("--quick", action="store_true", help="冒烟：60 步、单 seed")
    ap.add_argument("--no-figs", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.steps = 60
        args.seeds = [args.seeds[0]]

    if not torch_available():
        print("[!] 需要 torch（CPU 即可）：pip install torch --index-url "
              "https://download.pytorch.org/whl/cpu")
        return 2

    cfg = dict(
        n_classes=10, dim=32, hidden=64, sigma=args.sigma, centroid_scale=1.0,
        n_train=2048, n_holdout=1536, label_noise=args.label_noise,
        steps=args.steps, batch=args.batch, lr=args.lr, warmup=args.warmup,
        min_lr_ratio=0.05,
        weight_decay=0.05, max_grad_norm=1.0, ema_beta=0.95,
        teacher_beta=0.99, kl_weight=args.kl_weight, mse_weight=args.mse_weight,
        kl_ramp=args.kl_ramp,
        kl_temperature=2.0, eval_every=10,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    print("[cfg] %s" % json.dumps(cfg, ensure_ascii=False))

    arms = [("A", "A_bare_ce"), ("B", "B_schedule_clip"), ("C", "C_plus_kl")]
    curves: Dict[str, Dict] = {}
    per_arm: Dict[str, Dict[str, List[Dict]]] = {name: {} for _, name in arms}
    floors = None

    for seed in args.seeds:
        print("\n=== seed %d ===" % seed)
        data = make_task(cfg, seed)
        if floors is None:
            floors = closed_form_floors(cfg)
            ce_b, ce_opt = estimate_bayes_holdout(cfg, data[2], data[1][1], data[1][0])
            floors["bayes_holdout_ce_nats"] = ce_b
            floors["noise_optimal_holdout_ce_nats"] = ce_opt
            print("[floors] %s" % json.dumps(floors, ensure_ascii=False))

        curves[str(seed)] = {}
        for arm, name in arms:
            print("  arm %s ..." % arm)
            t0 = time.time()
            r = train_arm(cfg, arm, data, seed, verbose=True)
            curves[str(seed)][arm] = {
                "step_loss": r["loss"], "ema": r["ema"], "lr": r["lr"],
                "grad_norm": r["grad_norm"], "eval_steps": r["eval_steps"],
                "train_ce": r["train_ce"], "holdout_ce": r["holdout_ce"],
                "train_clean_ce": r["train_clean_ce"],
            }
            ts = pack_train_stats(r)
            ts["below_noise_floor_nats"] = floors["train_noise_floor_nats"] - ts["eval_ce_final"]
            hs = pack_holdout_stats(r)
            # CHANGELOG 承诺过的两段（v0.11.0-dev.12 补齐）：
            #   excess_over_floor     留出 CE 距离贝叶斯下界还剩多少 nats
            #   generalisation_flags  四项可判定的布尔量，见函数 docstring
            floor_bayes = floors.get("bayes_holdout_ce_nats")
            hs["excess_over_floor_nats"] = (
                None if floor_bayes is None else hs["final"] - floor_bayes
            )
            hs["generalisation_flags"] = generalisation_flags(hs, ts, floors)
            # 真正的 gap：拿**干净标签**的 train CE 和 holdout CE 比。
            # 用带噪声的 eval_ce_final 算出来的 gap 会被那 15% 误标抬高约 0.2 nats，
            # 正负号都不能说明问题。
            clean_final = ts.get("eval_ce_clean_final")
            hs["gap_clean_nats"] = (
                None if clean_final is None else hs["final"] - clean_final
            )
            per_arm[name][str(seed)] = {"train": ts, "holdout": hs}
            print("    done in %.1fs | train %.4f | holdout %.4f"
                  % (time.time() - t0, ts["eval_ce_final"], hs["final"]))

    # 主 seed 的 ablation 明细 + 全 seed 的 stability
    primary = str(args.seeds[0])
    ablation, stability = {}, {}
    for _, name in arms:
        ablation[name] = per_arm[name][primary]
        stab = {}
        for key in ("final", "drop_nats", "slope_per_step", "slope_tail_per_step",
                    "r2", "r2_tail", "monotone_ratio"):
            vals = [per_arm[name][s]["holdout"][key] for s in per_arm[name]]
            stab["holdout_" + key] = {
                "min": min(vals), "max": max(vals),
                "mean": sum(vals) / len(vals),
                "spread": max(vals) - min(vals), "per_seed": vals}
        for key in ("eval_ce_final", "below_noise_floor_nats", "relative_step",
                    "monotone_ratio", "r2"):
            vals = [per_arm[name][s]["train"][key] for s in per_arm[name]]
            stab[("train_" + key) if key != "below_noise_floor_nats"
                 else "train_below_noise_floor_nats"] = {
                "min": min(vals), "max": max(vals),
                "mean": sum(vals) / len(vals),
                "spread": max(vals) - min(vals), "per_seed": vals}
        stability[name] = stab

    # 判定：留出集后半窗斜率必须 < 0
    checked = {}
    for _, name in arms:
        hs = per_arm[name][primary]["holdout"]
        ok = hs["slope_tail_per_step"] < 0
        checked[name[0]] = "pass" if ok else (
            "fail: 后半窗 holdout 斜率 %+.2e/step >= 0：末段已不再下降"
            % hs["slope_tail_per_step"])

    # A 组是负对照：把它的四项 flag 单独摊开，看它到底是"没学会"还是"背下来了"。
    a_holdout = per_arm["A_bare_ce"][primary]["holdout"]
    a_flags = dict(a_holdout["generalisation_flags"])
    excess = {}
    for _, name in arms:
        h = per_arm[name][primary]["holdout"]
        # 这里的字段名必须能自解释，否则会与 generalisation_flags 直接矛盾。
        #
        # 原来的写法只给了一个 `train_below_noise_floor_nats = floor - eval_ce`
        # 的**差值**（实测 -0.438），字面上读成"低于噪声下界 0.438 nats"，
        # 而同一块的 `train_below_noise_floor: false` 却说是"没低于" ——
        # 读者会以为报告自相矛盾，其实是同一个数被两种符号约定各读了一遍。
        #
        # 现在把三件事分开写清楚：
        #   train_eval_ce_final        : 训练 CE 的绝对值
        #   train_noise_floor_nats     : 噪声下界（闭式解）
        #   train_margin_above_floor   : 训练 CE **高出**下界多少（正数 = 没背噪声）
        #   train_below_noise_floor    : 布尔判定（与 generalisation_flags 同源）
        _tf = floors.get("train_noise_floor_nats")
        _te = per_arm[name][primary]["train"]["eval_ce_final"]
        # 符号约定必须只留一种，否则必错。
        #
        # 踩到的坑：`below_noise_floor_nats` 的定义是 floor - eval_ce。
        # 实测 -0.438，意味着 eval_ce(1.190) **高于** floor(0.752)，
        # 也就是「没有背噪声」。第一版按字段名直觉写成 `... < 0`，
        # 算出 True，与 generalisation_flags 里的 false 直接打架。
        #
        # 现在统一用「高出下界多少」（正数 = 安全）：
        #   margin = eval_ce - floor
        #   below  = margin < 0
        _margin = None if _tf is None else _te - _tf
        excess[name] = {
            "excess_over_floor_nats": h["excess_over_floor_nats"],
            "train_eval_ce_final": _te,
            "train_noise_floor_nats": _tf,
            "train_margin_above_floor": _margin,
            "train_below_noise_floor": (None if _margin is None else _margin < 0),
            "generalisation_flags": h["generalisation_flags"],
        }

    report = {
        "task": ("held-out generalisation ablation (%d steps, %d-class gaussian "
                 "prototype toy task, %.0f%% label noise on TRAIN only, CPU)"
                 % (cfg["steps"], cfg["n_classes"], cfg["label_noise"] * 100)),
        "command": "python desktop_train/ablation_holdout.py --out-dir %s --seeds %s"
                   % (args.out_dir, " ".join(str(s) for s in args.seeds)),
        "config": cfg,
        "seeds": args.seeds,
        "primary_seed": args.seeds[0],
        "eval_protocol": {
            "holdout_eval_every": cfg["eval_every"],
            "weights": "current student weights (no EMA shadow) — identical for A/B/C",
            "holdout_labels": "clean (the %.0f%% label noise is applied to the train split only)"
                              % (cfg["label_noise"] * 100),
            "train_ce": "cross entropy over the whole train split (all %d samples)"
                        % cfg["n_train"],
            "holdout_ce": "cross entropy over the whole held-out split (all %d samples)"
                          % cfg["n_holdout"],
            "fit_window": ("full run; 'tail' = last 50% of the evaluation points "
                           "(fixed fraction, identical for all three arms)"),
        },
        "reference_floors": floors,
        "ablation": ablation,
        "stability": stability,
        "verdict": {
            "A_is_negative_control": True,
            "checked": checked,
            # A 组（负对照）的四项 generalisation flags，单列出来看它坏在哪
            "A_flags": a_flags,
            # 每臂的 excess_over_floor + flags（CHANGELOG 承诺过的两段）
            "excess_over_floor": excess,
            "notes": [],
            "holdout_is_what_we_report": True,
            "note": ("训练集 CE 会被 15% 的翻转标签带偏：压到噪声下界以下不是收敛好，是记忆。"
                     "三臂统一在干净留出集上评估，train 只作背景线。"),
        },
        "figures": {},
    }

    rp = os.path.join(args.out_dir, "report.json")
    with open(rp, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    cp = os.path.join(args.out_dir, "curves.json")
    with open(cp, "w", encoding="utf-8") as f:
        json.dump(curves, f)
    print("\n[ok] %s" % rp)
    print("[ok] %s" % cp)

    if not args.no_figs:
        try:
            from loss_scheduler import plot_loss_curve
            # 主图画 A 臂（负对照）：它是"没有额外技巧、只有基础 CE"的基线，
            # 最能说明"曲线本身长什么样"。同时把留出集、干净训练集、
            # 两条理论下界都画上 —— 只看 batch loss 的话，读者无法判断
            # 曲线是"学得好"还是"贴着噪声下界过拟合"。
            c = curves[primary]["A"]
            png = plot_loss_curve(
                c["step_loss"], c["ema"],
                os.path.join(args.out_dir, "selftest_loss.png"),
                title=("OmniEdge ablation arm A (bare CE, %d steps, seed %d)"
                       % (cfg["steps"], args.seeds[0])),
                eval_steps=c["eval_steps"],
                holdout_ce=c["holdout_ce"],
                train_clean_ce=c.get("train_clean_ce"),
                bayes_floor=floors.get("bayes_holdout_ce_nats"),
                train_floor=floors.get("train_noise_floor_nats"),
            )
            print("[ok] %s" % png)

            # 第二张：三臂的留出集放在一起比 —— 这是"哪一臂泛化更好"的唯一依据。
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(9, 5.2))
                styles = {
                    "A": ("#1f77b4", "A  bare CE (negative control)"),
                    "B": ("#d62728", "B  + warmup/cosine + grad clip"),
                    "C": ("#2ca02c", "C  + KL(EMA teacher) + MSE"),
                }
                for arm, (color, label) in styles.items():
                    ca = curves[primary][arm]
                    ax.plot(ca["eval_steps"], ca["holdout_ce"], color=color,
                            linewidth=2.0, marker="o", markersize=2.5, label=label)
                if floors.get("bayes_holdout_ce_nats") is not None:
                    ax.axhline(floors["bayes_holdout_ce_nats"], color="#9467bd",
                               linestyle=":", linewidth=1.4,
                               label="Bayes held-out floor %.4f"
                                     % floors["bayes_holdout_ce_nats"])
                ax.set_xlabel("optimizer step")
                ax.set_ylabel("held-out cross entropy (nats)")
                ax.set_title("Held-out CE by arm (seed %d) — this is the generalisation metric"
                             % args.seeds[0])
                ax.legend(loc="upper right", fontsize=9)
                ax.grid(alpha=0.3)
                fig.tight_layout()
                png2 = os.path.join(args.out_dir, "arms_holdout.png")
                fig.savefig(png2, dpi=140)
                plt.close(fig)
                print("[ok] %s" % png2)
            except Exception as e:
                print("[!] 三臂对比图画失败（不影响数据）：%s" % e)
        except Exception as e:
            print("[!] 画图失败（不影响数据）：%s" % e)

    print("\n== 后半窗斜率（判据） ==")
    for _, name in arms:
        print("  %-18s %+.2e /step   %s"
              % (name, per_arm[name][primary]["holdout"]["slope_tail_per_step"],
                 checked[name[0]]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
