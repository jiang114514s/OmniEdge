#!/usr/bin/env bash
# 本地全量自检：不需要 GPU、不需要联网
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== 1. 生成迷你模型 =="
python converter/tests/make_tiny_model.py

echo "== 2. 转换 =="
python converter/convert.py --model converter/tests/tiny_qwen \
  --out models/tiny.omniex --backend reference

echo "== 3. 校验 .omniex =="
python converter/verify_omniex.py models/tiny.omniex --check-sha --tensor blk.0.attn_q.weight

echo "== 4. 训练调度器自检 =="
python desktop_train/loss_scheduler.py

echo "== 5. .omniex 读取（训练侧） =="
python desktop_train/omniex_io.py models/tiny.omniex

echo "== 6. core_engine 单元测试 =="
if command -v cmake >/dev/null 2>&1; then
  cmake -B build -DCMAKE_BUILD_TYPE=Release core_engine >/dev/null
  cmake --build build -j >/dev/null
  ./build/test_ops
else
  echo "跳过：没有 cmake"
fi

echo "全部通过"
