# desktop_train — 云端续训骨架

## 一句话

**不用 Trainer。** 手写循环 + 自定义损失接口 + 可验证的曲线判据。

## 文件

| 文件 | 作用 |
|---|---|
| `train_omni.py` | 训练主程序：加载 .omniex → LoRA → 手写循环 → 出图 |
| `loss_scheduler.py` | Warmup+Cosine、Loss EMA、平滑度判据、`Custom_Loss_Interface`、画图 |
| `omniex_io.py` | .omniex 读取与反量化（与 C++ 侧逐位一致） |
| `colab_train.ipynb` | Colab 一键跑（含"没有 .omniex 就现转一份"的分支） |

## 本地跑

```bash
pip install -r requirements.txt

# 1) 只验证调度数学（不需要 torch）
python loss_scheduler.py

# 2) 小模型自检：120 步，出 selftest_loss.png
python train_omni.py --selftest --out-dir ./runs/selftest

# 3) 真训
python train_omni.py \
  --omniex ../models/qwen2.5-0.5b-int4.omniex \
  --data ./data/sft.jsonl \
  --steps 600 --batch 2 --seq-len 512 --grad-accum 4 \
  --lr 2e-4 --warmup 100 --lora-r 16 \
  --out-dir ./runs/omni-sft
```

## 三件套分别解决什么

| 机制 | 症状 | 实现 |
|---|---|---|
| Warmup + Cosine | 前 100 步 loss 爆炸、后期抖动 | `WarmupCosineSchedule`（按 **optimizer step** 步进） |
| 梯度裁剪 | 单个脏样本把权重推飞 | `clip_and_log`（记录裁剪前后范数，便于定位） |
| CE + KL + MSE | 曲线呈锯齿，没法判断趋势 | `CombinedLoss`（EMA teacher 提供低方差锚点） |

## 判据（写死在代码里，CI 可卡）

```
monotone_ratio >= 0.90     EMA 下降步占比
spike_count   == 0         相邻步上升 > 5% 的次数
relative_step <= 5e-2      mean|Δ| / mean(loss)
r2            >= 0.90      线性拟合优度
```

不达标时 `assert_smoothness` 抛出**带诊断方向**的错误，而不是只说"失败了"。

## 关于"Loss 直线下降"

严格单调在 mini-batch SGD 里不存在。我们做的是把**方差压到拟合残差不可见**：
慢启动（warmup）、限幅（clip）、锚定（EMA teacher）、平滑上报（EMA loss）。
展示曲线时同时给 raw 与 EMA 两条 —— 只贴 EMA 那条是自欺，两条一起贴才叫复现。
