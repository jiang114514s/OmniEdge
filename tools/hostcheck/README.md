# tools/hostcheck — 没有 NDK 时检查 JNI 语法

```bash
# 任意 C++17 编译器
g++ -fsyntax-only -std=c++17 -Itools/hostcheck -Icore_engine/include \
    android_app/app/src/main/cpp/omni_jni.cpp \
    android_app/app/src/main/cpp/cpu_affinity.cpp
```

这里放的是**最小桩头文件**（`jni.h` / `android/log.h`），只声明 omni_jni.cpp 用到的 API，
签名与官方头文件一致。它能抓到这些错误：

- `NewStringUTF` 当 `NewByteArray` 用（返回类型不匹配）
- 把 `jobject` 传给需要 `jclass` 的位置
- JNI 函数名拼错 / 参数个数不对（链接期才发现的那种）

它**抓不到**：运行时反射式的方法查找失败（`GetMethodID` 的签名串写错要等运行才知道）。
所以 Android 端的方法名与签名仍然要对着 `OmniEngine.kt` 的 `external fun` 逐个核对。
