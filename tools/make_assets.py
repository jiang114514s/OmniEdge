#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 docs/assets 里的图（可重复生成，不是一次性截图）。

    python tools/make_assets.py

产出：
    docs/assets/lr_schedule.png      Warmup+Cosine 的真实曲线（含峰值/末端标注）
    docs/assets/smoothness_judge.png 判据长什么样：什么是"能过"，什么是"过不了"

说明：这两张图只证明**调度器与判据**的行为。模型真实训练曲线由
    python desktop_train/train_omni.py --selftest
产出（runs/selftest/selftest_loss.png），本脚本会在存在时把它拷进 docs/assets。
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "desktop_train"))

from loss_scheduler import LossEMA, WarmupCosineSchedule, analyze, fit_line  # noqa: E402

OUT = ROOT / "docs" / "assets"


def lr_curve() -> Path:
    s = WarmupCosineSchedule(base_lr=2e-4, warmup_steps=100, total_steps=600, min_ratio=0.05)
    y = s.curve()
    x = np.arange(y.size)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(x, y * 1e4, color="#1f77b4", linewidth=2.0, label="learning rate (x1e-4)")
    ax.axvline(s.warmup_steps, color="#d62728", linestyle=":", linewidth=1.2)
    ax.annotate("warmup end (step %d)" % s.warmup_steps,
                xy=(s.warmup_steps, y[s.warmup_steps] * 1e4),
                xytext=(s.warmup_steps + 20, y.max() * 1e4 * 0.82),
                arrowprops=dict(arrowstyle="->", color="#d62728"), color="#d62728")
    ax.annotate("peak %.2e" % y.max(), xy=(s.warmup_steps, y.max() * 1e4),
                xytext=(s.warmup_steps + 120, y.max() * 1e4 * 0.98),
                color="#1f77b4", fontsize=9)
    ax.annotate("tail %.2e (%.0f%% of peak)" % (y[-1], 100 * y[-1] / y.max()),
                xy=(x[-1], y[-1] * 1e4), xytext=(x[-1] - 210, y[-1] * 1e4 + 0.35),
                color="#1f77b4", fontsize=9)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("lr (1e-4)")
    ax.set_title("OmniEdge Warmup + Cosine schedule (hand-written, per optimizer step)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    p = OUT / "lr_schedule.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def judge_shape() -> Path:
    rng = np.random.default_rng(0)
    steps = 300
    t = np.arange(steps)

    # 反例：没有调度/裁剪时常见的锯齿 + 尖峰
    bad = 5.0 + rng.normal(0, 0.55, steps) + np.where(t == 120, 2.2, 0.0) + np.where(t == 210, -1.8, 0.0)
    bad = np.maximum(bad, 0.2)
    ema_bad = LossEMA(0.9)
    bad_ema = [ema_bad.update(v) for v in bad]
    rep_bad = analyze(bad, bad_ema)

    # 正例：本项目追求的形状（线性下降 + 小噪声）
    good = 4.0 - 3.0 * t / steps + 0.12 * (1 - np.exp(-t / 50)) + rng.normal(0, 0.012, steps)
    ema_good = LossEMA(0.95)
    good_ema = [ema_good.update(v) for v in good]
    rep_good = analyze(good, good_ema)

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for ax, raw, ema, rep, title, color in (
        (axes[0], bad, bad_ema, rep_bad,
         "REJECTED  r2=%.3f  monotone=%.0f%%  spikes=%d" % (
             rep_bad.r2, rep_bad.monotone_ratio * 100, rep_bad.spike_count), "#d62728"),
        (axes[1], good, good_ema, rep_good,
         "ACCEPTED  r2=%.3f  monotone=%.0f%%  spikes=%d" % (
             rep_good.r2, rep_good.monotone_ratio * 100, rep_good.spike_count), "#2ca02c"),
    ):
        ax.plot(t, raw, color="#cccccc", linewidth=0.8, label="raw loss")
        ax.plot(t, ema, color=color, linewidth=2.0, label="EMA loss")
        slope, intercept, _ = fit_line(ema)
        ax.plot(t, slope * t + intercept, color="#1f1f1f", linestyle="--", linewidth=1.0, label="linear fit")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylabel("loss")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    axes[1].set_xlabel("optimizer step")
    fig.suptitle("OmniEdge smoothness judge: assert_smoothness()", fontsize=12)
    fig.tight_layout()
    p = OUT / "smoothness_judge.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def copy_selftest() -> Path | None:
    src = ROOT / "runs" / "selftest" / "selftest_loss.png"
    if not src.exists():
        return None
    dst = OUT / "selftest_loss.png"
    shutil.copyfile(src, dst)
    return dst


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for p in (lr_curve(), judge_shape()):
        print("wrote", p.relative_to(ROOT), p.stat().st_size, "bytes")
    s = copy_selftest()
    if s:
        print("wrote", s.relative_to(ROOT), s.stat().st_size, "bytes")
    else:
        print("（runs/selftest/selftest_loss.png 不存在，跳过真实曲线拷贝）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
