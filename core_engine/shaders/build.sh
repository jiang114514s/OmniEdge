#!/usr/bin/env bash
# 把 GLSL compute shader 编成 SPIR-V（VulkanBackend 运行时按名字加载 .spv）
#
# 依赖：glslangValidator（Android NDK 里是 <ndk>/shader-tools/<host>/glslangValidator；
#      Linux 上 apt install glslang-tools）
set -euo pipefail
cd "$(dirname "$0")"

GLSLANG="${GLSLANG:-glslangValidator}"
if ! command -v "$GLSLANG" >/dev/null 2>&1; then
  echo "找不到 glslangValidator（用 GLSLANG=/path/to/glslangValidator 指定）" >&2
  exit 1
fi

for f in *.comp; do
  out="${f%.comp}.spv"
  "$GLSLANG" -V --target-env vulkan1.1 "$f" -o "$out"
  echo "compiled $f -> $out"
done

python3 embed.py
