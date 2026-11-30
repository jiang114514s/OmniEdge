#!/usr/bin/env bash
# 一键构建 Android APK（含缺失 wrapper 的兜底）
set -euo pipefail
cd "$(dirname "$0")/../android_app"

if [ ! -f gradlew ]; then
  echo "[*] 没有 gradlew，尝试生成（需要本机有 gradle）"
  gradle wrapper --gradle-version 8.7
fi

./gradlew :app:assembleDebug "$@"
echo "APK: app/build/outputs/apk/debug/app-debug.apk"
