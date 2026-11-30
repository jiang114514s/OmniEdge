#!/usr/bin/env bash
# 下载（或转换）Qwen2.5-0.5B 到本地 .omniex
# 用法: bash scripts/fetch_model.sh [输出路径]
set -euo pipefail
OUT="${1:-models/qwen2.5-0.5b-int4.omniex}"
mkdir -p "$(dirname "$OUT")"

python - <<'PY'
import sys
try:
    import huggingface_hub  # noqa: F401
except Exception:
    print("缺少 huggingface_hub：pip install huggingface_hub", file=sys.stderr)
    sys.exit(1)
PY

python converter/convert.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --out "$OUT" \
  --qtype q4_0 --embed-dtype q8_0 --backend reference

python converter/verify_omniex.py "$OUT" --check-sha
echo "完成: $OUT"
