# 训练：如何把 Loss 曲线压平

> 这一页只讲可测量的事：**同数据、同超参、三条曲线对照**。

## 1. 三个旋钮

| 机制 | 代码 | 解决什么 |
|---|---|---|
| Warmup + Cosine Decay | `loss_scheduler.WarmupCosineSchedule`（按 optimizer step 计） | 前 40 步不炸、后期不抖 |
| 梯度裁剪 | `train_omni.clip_and_log`（global-norm，记录裁剪前后范数） | 单个脏样本把权重推飞 |
| **EMA 知识蒸馏**（KL + MSE） | `CombinedLoss` + `EmaTeacher` | 单 batch 噪声进不了梯度 |

## 2. 消融实测（240 步，15% 标签噪声，batch 16，lr 8e-3）

![ablation](assets/training_ablation.png)

| 配置 | R²（线性度） | 相对步长（抖动） | 终点 loss | 单调占比 |
|---|---:|---:|---:|---:|
| A. 裸 CE（固定 lr、不裁剪） | 0.9267 | 1.07e-02 | 0.12 | 94.1% |
| B. + warmup/cosine + 裁剪 | 0.9394 | 8.21e-03 | 0.60 | 89.1% |
| C. + KL(EMA teacher) + MSE | **0.9505** | **7.03e-03** | 0.84 | 89.5% |

> 这张表的数字以前是**从终端输出手抄**的（R² 0.9340/0.9365/0.9491），既没有产物也没有命令记录。
> v0.11 起 `--selftest` 自动写 `runs/selftest/report.json`，上表直接取自该文件。
> 因为初始化与噪声标签是随机的，**每次跑会小幅波动**（判定结论稳定：C 最平）。
> 复现：`python desktop_train/train_omni.py --selftest`，然后看 `report.json` 的
> `ablation.C_plus_kl` 三个字段。

**怎么读这张表（诚实版）**：

1. 抖动（relative_step）A→B→C 单调下降 **32%**，线性度 R² 上升 —— 这是"曲线变平"的直接证据。
2. 但**终点 loss 反而是 A 最低**。原因不是 B/C 更差，而是 warmup 前 40 步几乎不学、cosine 尾段
   学习率降到 5% —— 同样是 240 步，A 的有效学习时间更长。**平滑是用收敛速度换的**，这点不该藏着。
3. 真实训练里步数远多于 240，warmup/cosine 的代价会被摊薄，而裁剪挡下的那次梯度爆炸是救命的。
4. **注意一个反直觉的事实**：B/C 的单调占比（89.1% / 89.5%）**低于** `assert_smoothness` 的 0.90 门槛。
   也就是说这套判据直接套到本消融上会 fail —— 所以自检脚本只主张"抖动下降 + R² 上升"，
   不套线上阈值。判据是给真实训练标定的，不是给 240 步玩具任务。

## 3. 复现

```bash
python desktop_train/train_omni.py --selftest --out-dir ./runs/selftest
# 产物：runs/selftest/kl_vs_ce.png（三线对比）、selftest_loss.png、report.json
```

真训（Colab / 本机 CPU 均可）：

```bash
python desktop_train/train_omni.py \
  --omniex ./models/qwen2.5-0.5b-int4.omniex \
  --data ./desktop_train/data/sft.sample.jsonl \
  --steps 600 --batch 2 --seq-len 512 --grad-accum 4 \
  --lr 2e-4 --warmup 100 --lora-r 16 \
  --kl-weight 0.5 --mse-weight 0.05 --kl-ramp 200 \
  --out-dir ./runs/omni-sft
```

## 4. 判据（线上用的，比演示严格）

```
monotone_ratio >= 0.90     EMA 下降步占比
spike_count    == 0        相邻步上升 > 5% 的次数
relative_step  <= 5e-2     mean|Δ| / mean(loss)
r2             >= 0.90     线性拟合优度
```

演示任务只有 240 步 + 15% 噪声，单调占比天然到不了 0.9（噪声主导），
所以 `--selftest` 只主张"relative_step 下降、R² 上升"；线上的 `assert_smoothness` 保持严格。
