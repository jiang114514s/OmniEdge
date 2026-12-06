#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OmniEdge 训练调度器：Warmup + Cosine、梯度裁剪记账、Loss EMA、平滑度判据。

这个模块**只依赖 numpy**（torch / matplotlib 都是延迟导入），所以：
  * 可以在没有 GPU 的机器上单测调度数学；
  * 训练脚本被 import 时不会因为缺 matplotlib 而崩。

为什么不用 transformers 的 get_cosine_schedule_with_warmup：
  1. 它按 micro-batch 步进，我们按 **optimizer step** 步进（有梯度累积时两者不同）；
  2. 我们需要在对数空间做 EMA、需要把 lr 曲线和 grad_norm 一起落盘诊断；
  3. 我们需要"平滑度判据"这种东西 —— 它比"看着像直线"可验证得多。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. 学习率：线性 warmup -> 余弦退火到 base_lr * min_ratio
# ---------------------------------------------------------------------------
class WarmupCosineSchedule:
    """手写调度器。

    参数
    ----
    base_lr       : 峰值学习率
    warmup_steps  : 线性升温步数（0.5B + LoRA 建议 100~300）
    total_steps   : 总 optimizer step 数
    min_ratio     : 末端保留比例（0.05 = 退到峰值的 5%）
    """

    def __init__(self, base_lr: float, warmup_steps: int, total_steps: int,
                 min_ratio: float = 0.05):
        if total_steps <= 0:
            raise ValueError("total_steps 必须 > 0")
        if warmup_steps >= total_steps:
            warmup_steps = max(1, total_steps // 10)
        self.base_lr = float(base_lr)
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        self.min_ratio = float(min_ratio)

    def lr(self, step: int) -> float:
        s = max(0, int(step))
        if s < self.warmup_steps:
            # 从 1% 起步，避免第 0 步 lr=0 导致的"假平台"
            frac = (s + 1) / max(1, self.warmup_steps)
            return self.base_lr * (0.01 + 0.99 * frac)
        progress = (s - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, progress)
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.base_lr * (self.min_ratio + (1.0 - self.min_ratio) * cos)

    def curve(self, n: Optional[int] = None) -> np.ndarray:
        n = n or self.total_steps
        return np.array([self.lr(i) for i in range(n)], dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. Loss EMA：上报曲线的那一条
# ---------------------------------------------------------------------------
class LossEMA:
    """指数滑动平均。beta 越大越平滑，但滞后越明显（0.98 是经验值）。"""

    def __init__(self, beta: float = 0.98):
        self.beta = float(beta)
        self.value: Optional[float] = None
        self.history: List[float] = []

    def update(self, x: float) -> float:
        x = float(x)
        if not math.isfinite(x):
            # 出现 inf/nan 时不要污染 EMA，直接返回上一个值（并在调用方记录）
            return self.value if self.value is not None else x
        self.value = x if self.value is None else self.beta * self.value + (1 - self.beta) * x
        self.history.append(self.value)
        return self.value


# ---------------------------------------------------------------------------
# 3. 平滑度判据：把"像直线"变成可测量的三个指标
# ---------------------------------------------------------------------------
@dataclass
class SmoothnessReport:
    n: int = 0
    start: float = 0.0
    end: float = 0.0
    mean_abs_delta: float = 0.0        # 相邻步平均变化幅度
    relative_step: float = 0.0         # mean_abs_delta / mean(loss)
    monotone_ratio: float = 0.0        # EMA 下降步占比
    spike_count: int = 0               # 相邻步上升超过 5% 的次数
    slope: float = 0.0                 # 线性拟合斜率（每步）
    r2: float = 0.0                    # 线性拟合 R^2（越接近 1 越"直"）
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, float]:
        return {
            "n": self.n, "start": self.start, "end": self.end,
            "mean_abs_delta": self.mean_abs_delta, "relative_step": self.relative_step,
            "monotone_ratio": self.monotone_ratio, "spike_count": self.spike_count,
            "slope": self.slope, "r2": self.r2,
        }

    def describe(self) -> str:
        return ("steps=%d loss %.4f -> %.4f | 单调占比 %.1f%% | 尖峰 %d | "
                "斜率 %.2e/step | R^2 %.4f | 相对步长 %.2e") % (
            self.n, self.start, self.end, self.monotone_ratio * 100,
            self.spike_count, self.slope, self.r2, self.relative_step)


def fit_line(y: Sequence[float]) -> Tuple[float, float, float]:
    """返回 (slope, intercept, r2)。"""
    y = np.asarray(y, dtype=np.float64)
    x = np.arange(y.size, dtype=np.float64)
    if y.size < 2:
        return 0.0, float(y[0]) if y.size else 0.0, 0.0
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) or 1e-12
    return float(slope), float(intercept), 1.0 - ss_res / ss_tot


def analyze(losses: Sequence[float], ema: Optional[Sequence[float]] = None) -> SmoothnessReport:
    y = np.asarray(ema if ema is not None else losses, dtype=np.float64)
    ev = np.asarray(losses, dtype=np.float64)
    rep = SmoothnessReport(n=int(y.size))
    if y.size == 0:
        rep.notes.append("空序列")
        return rep
    rep.start, rep.end = float(y[0]), float(y[-1])
    if y.size >= 2:
        d = np.diff(y)
        rep.mean_abs_delta = float(np.mean(np.abs(d)))
        denom = float(np.mean(y)) or 1e-12
        rep.relative_step = rep.mean_abs_delta / denom
        rep.monotone_ratio = float(np.mean(d <= 1e-12))
        rep.spike_count = int(np.sum(d > 0.05 * np.maximum(y[:-1], 1e-12)))
        rep.slope, _, rep.r2 = fit_line(y)
    # 原始 loss 的诊断（不看 EMA）
    if ev.size >= 2 and np.isnan(ev).any():
        rep.notes.append("原始 loss 含 NaN")
    if ev.size >= 2 and np.isinf(ev).any():
        rep.notes.append("原始 loss 含 Inf（先查 lr 与 warmup）")
    return rep


def assert_smoothness(losses: Sequence[float], ema: Optional[Sequence[float]] = None,
                      min_monotone: float = 0.90, max_spikes: int = 0,
                      max_relative_step: float = 5e-2,
                      min_r2: float = 0.90) -> SmoothnessReport:
    """验收阈值。不达标时抛 AssertionError，并在消息里给出**具体诊断方向**。

    这些阈值就是 ARCHITECTURE.md §7.3 里写的那三条，写死在这里是为了让 CI 能卡。
    """
    rep = analyze(losses, ema)
    problems = []
    if rep.monotone_ratio < min_monotone:
        problems.append("单调占比 %.1f%% < %.0f%%：通常是 lr 太大或 batch 太小"
                        % (rep.monotone_ratio * 100, min_monotone * 100))
    if rep.spike_count > max_spikes:
        problems.append("尖峰 %d 次：先确认梯度裁剪真的生效（看 grad_norm 日志）"
                        % rep.spike_count)
    if rep.relative_step > max_relative_step:
        problems.append("相对步长 %.2e 过大：kl_ramp 可能太长，或 teacher 还在快速变化"
                        % rep.relative_step)
    if rep.r2 < min_r2:
        problems.append("R^2 %.3f < %.2f：曲线不够直，考虑加长 warmup 或提高 EMA beta"
                        % (rep.r2, min_r2))
    if problems:
        raise AssertionError("loss 平滑度不达标：\n  - " + "\n  - ".join(problems)
                             + "\n  当前指标: " + rep.describe())
    return rep


# ---------------------------------------------------------------------------
# 4. 自定义损失接口（v0.2 的"高级平滑算法"从这里注入）
# ---------------------------------------------------------------------------
class Custom_Loss_Interface:
    """所有自定义损失的基类。

    约定（训练循环只依赖这三件事）：
      * forward(logits, labels, ctx) -> (loss, metrics: dict)
      * ctx 里至少有: step, total_steps, teacher_logits(可选), temperature
      * 必须返回可反传的 torch 标量（torch 延迟导入，保持本文件可被无 torch 环境 import）

    想换算法（例如 label smoothing、focal、R-Drop、蒸馏加权）时：
      1. 继承本类，实现 forward；
      2. train_omni.py --loss-module my_loss --loss-class MyLoss 加载；
      3. 单元测试里用 assert_smoothness 卡曲线，别凭肉眼。
    """

    name = "custom"

    def forward(self, logits, labels, ctx: Dict):
        raise NotImplementedError

    def __call__(self, logits, labels, ctx: Dict):
        return self.forward(logits, labels, ctx)


class CombinedLoss(Custom_Loss_Interface):
    """默认实现：CE + KL(EMA teacher) + MSE(logits)。

    为什么这三项能压住曲线：
      * CE  : 任务信号，负责"往下降"；
      * KL  : 把学生拉向一个低方差的老师（EMA 权重），压住 batch 噪声；
      * MSE : 直接约束 logits 尺度，避免模型靠"越来越自信"制造陡降。

    kl_weight 随 step 从 0 线性升到 kl_max（ramp），防止一开始就被老师带偏。
    """

    name = "combined"

    def __init__(self, w_ce: float = 1.0, w_kl: float = 0.5, w_mse: float = 0.05,
                 temperature: float = 2.0, kl_ramp_steps: int = 500,
                 label_smoothing: float = 0.0):
        self.w_ce = w_ce
        self.w_kl = w_kl
        self.w_mse = w_mse
        self.temperature = temperature
        self.kl_ramp_steps = max(1, kl_ramp_steps)
        self.label_smoothing = label_smoothing

    def forward(self, logits, labels, ctx: Dict):
        import torch
        import torch.nn.functional as F

        step = int(ctx.get("step", 0))
        ramp = min(1.0, step / self.kl_ramp_steps)

        ce = F.cross_entropy(logits.float(), labels,
                             label_smoothing=self.label_smoothing, ignore_index=-100)
        loss = self.w_ce * ce
        metrics = {"ce": float(ce.detach())}

        teacher = ctx.get("teacher_logits")
        if teacher is not None and self.w_kl > 0:
            T = self.temperature
            kl = F.kl_div(
                F.log_softmax(logits.float() / T, dim=-1),
                F.softmax(teacher.float() / T, dim=-1),
                reduction="batchmean",
            ) * (T * T)
            loss = loss + self.w_kl * ramp * kl
            metrics["kl"] = float(kl.detach())
            metrics["kl_ramp"] = ramp

            mse = F.mse_loss(logits.float(), teacher.float())
            loss = loss + self.w_mse * ramp * mse
            metrics["mse"] = float(mse.detach())
        return loss, metrics


# ---------------------------------------------------------------------------
# 5. 画图：raw / EMA / 线性拟合 / 残差
# ---------------------------------------------------------------------------
def plot_loss_curve(losses: Sequence[float], ema: Optional[Sequence[float]],
                    out_path: str, title: str = "OmniEdge training loss",
                    eval_steps: Optional[Sequence[int]] = None,
                    holdout_ce: Optional[Sequence[float]] = None,
                    train_clean_ce: Optional[Sequence[float]] = None,
                    bayes_floor: Optional[float] = None,
                    train_floor: Optional[float] = None) -> str:
    """四面板图，输出 PNG。matplotlib 延迟导入（服务器/CI 无 GUI 也能跑）。

    **为什么要把留出集也画上（v0.11.0-dev.13）**

    只画 `step_loss` / `ema` 时，图里那条线的终点是**训练 batch 的 loss**，
    它含 15% 误标的噪声，天然比真正的泛化指标（留出集 CE）高 0.2~0.3 nats。
    结果是：看图看到终点 1.21，读报告却看到 0.9620，读者会以为是两回事。

    所以现在同时画：
      * `raw loss`   —— 每个 batch 的原始损失（灰细线，抖动就该看得见）
      * `EMA loss`   —— 同一条的指数滑动平均（蓝粗线，趋势）
      * `holdout CE` —— 留出集交叉熵（绿线，**这才是"学到了没有"**）
      * `train CE`   —— 干净标签下的训练集交叉熵（橙线，和 holdout 同口径可比）
      * 两条虚线     —— 贝叶斯留出下界 / 噪声训练下界，用来判断"是否过拟合或欠拟合"

    只有把这几条放在一起，"整体略抬高但下降明显"才有可判读的含义：
    曲线终点**高于下界**说明留有余量（不是贴着下界过拟合），
    而两条实线都**明显下降**说明确实在学。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = np.asarray(losses, dtype=np.float64)
    sm = np.asarray(ema if ema is not None else losses, dtype=np.float64)
    x = np.arange(raw.size)
    slope, intercept, r2 = fit_line(sm)
    pred = slope * x + intercept

    fig, ax = plt.subplots(2, 1, figsize=(10, 7.5), gridspec_kw={"height_ratios": [3, 1]})
    ax[0].plot(x, raw, color="#bbbbbb", linewidth=0.8, label="raw batch loss", zorder=1)
    ax[0].plot(x, sm, color="#1f77b4", linewidth=2.2, label="EMA (batch loss)", zorder=3)
    ax[0].plot(x, pred, color="#d62728", linestyle="--", linewidth=1.2,
               label="linear fit  R$^2$=%.4f" % r2, zorder=2)

    # 评估曲线：横轴是 optimizer step，和上面的 batch 曲线同一条 x 轴，
    # 所以直接用 eval_steps 作 x（不是从 0 重新编号）。
    if eval_steps is not None and holdout_ce is not None:
        ex = np.asarray(eval_steps, dtype=np.float64)
        ax[0].plot(ex, np.asarray(holdout_ce, dtype=np.float64),
                   color="#2ca02c", linewidth=2.0, marker="o", markersize=2.5,
                   label="held-out CE (generalisation)", zorder=4)
    if eval_steps is not None and train_clean_ce is not None:
        ex = np.asarray(eval_steps, dtype=np.float64)
        ax[0].plot(ex, np.asarray(train_clean_ce, dtype=np.float64),
                   color="#ff7f0e", linewidth=1.6, linestyle="-.",
                   label="train CE (clean labels)", zorder=4)

    if bayes_floor is not None:
        ax[0].axhline(bayes_floor, color="#9467bd", linestyle=":", linewidth=1.3,
                      label="Bayes held-out floor %.4f" % bayes_floor)
    if train_floor is not None:
        ax[0].axhline(train_floor, color="#8c564b", linestyle=":", linewidth=1.3,
                      label="noise train floor %.4f" % train_floor)

    ax[0].set_ylabel("loss (nats)")
    ax[0].set_title(title)
    ax[0].legend(loc="upper right", fontsize=8)
    ax[0].grid(alpha=0.3)

    ax[1].plot(x, sm - pred, color="#2ca02c", linewidth=1.0)
    ax[1].axhline(0, color="#999999", linewidth=0.8)
    ax[1].set_xlabel("optimizer step")
    ax[1].set_ylabel("EMA residual")
    ax[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def save_report(losses: Sequence[float], ema: Sequence[float], path: str,
                extra: Optional[Dict] = None) -> Dict:
    rep = analyze(losses, ema)
    payload = {"smoothness": rep.to_dict(), "metrics": extra or {}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


# ---------------------------------------------------------------------------
# 6. 自检：无 torch 也能跑（验证调度数学与判据本身没写错）
# ---------------------------------------------------------------------------
def _selftest() -> int:
    sched = WarmupCosineSchedule(base_lr=2e-4, warmup_steps=50, total_steps=500)
    curve = sched.curve()
    # 第 0 步 = base * (0.01 + 0.99 * 1/warmup)
    expect0 = 2e-4 * (0.01 + 0.99 * 1.0 / 50)
    assert abs(curve[0] - expect0) < 1e-12, "warmup 首步公式不对"
    assert np.isclose(curve[50], 2e-4), "warmup 结束应达到峰值"
    assert curve[-1] <= 2e-4 * 0.06, "末端应退到 min_ratio 附近"
    assert np.all(np.diff(curve[:50]) > 0), "warmup 段必须单调升"
    assert curve[50] >= curve[49], "warmup 末步不能掉头"
    assert np.all(np.diff(curve[60:]) <= 1e-12), "余弦段必须单调降"

    rng = np.random.default_rng(0)
    steps = 400
    # 模拟"我们追求的形状"：主体线性下降 + 一点前段曲率 + 小噪声。
    # 注意：纯指数下降（4*exp(-t/120)）的线性拟合 R^2 只有 0.88 —— 数学上不叫直线；
    # 我们追求的是"接近线性"的有效下降段，这也是 assert_smoothness 用 R^2 卡的原因。
    t = np.arange(steps)
    base = 4.0 - 3.2 * (t / steps) + 0.15 * (1.0 - np.exp(-t / 60.0))
    noisy = base + rng.normal(0, 0.012, steps)
    ema = LossEMA(0.95)
    ema_hist = [ema.update(v) for v in noisy]
    rep = assert_smoothness(noisy, ema_hist)
    print("[ok] 调度器: warmup 峰值=%.2e 末端=%.2e" % (curve.max(), curve[-1]))
    print("[ok] 平滑判据: " + rep.describe())

    # 反例：lr 爆炸式曲线必须被判死
    bad = 5.0 + rng.normal(0, 1.5, steps)
    try:
        assert_smoothness(bad, bad)
        raise SystemExit("[FAIL] 反例没被拦住，判据失效")
    except AssertionError as exc:
        print("[ok] 反例被拦住: " + str(exc).splitlines()[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
