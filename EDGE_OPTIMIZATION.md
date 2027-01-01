# Edge optimization — dev.56 local build

Base: jiang114514s/OmniEdge main df8df495f56f48ba10aeb1e36f4af3adf2fb9740 + previous SM8550 fixes. Not an upstream release. Old reports in docs/SM8550-dev56 are historical. This revision's evidence is in docs/edge-plus/.

## 本轮基准
OnePlus PKG110 / SM8550 / Android 15 / Adreno 740。Qwen2.5 0.5B, 350982976 bytes, SHA256 a825c994dd6c4d56cdbcc8cb787bcde3c7b40ee9fc7aa69168cc6a21d469f8bf。Android clang 21.1.8, C++17 -O3 -ffp-contract=off -march=armv8.2-a+dotprod。4 线程，未锁频。每次独立进程 bench 32 64，不含模型加载、采样和 UI。数值单位 tok/s。

|日志|配置|逐次结果|中位|
|---|---|---|---:|
|abc|旧 dev.56 手机修复版 CPU 重编|5.27 / 4.45 / 5.87|5.27|
|abc|新 CPU|16.50 / 16.72 / 24.59|16.72|
|abc|新 Vulkan 混合|11.90 / 16.38 / 16.60|16.38|
|finalab|最终嵌入 shader 构建，CPU|27.16 / 23.70 / 20.49|23.70|
|finalab|最终嵌入 shader 构建，混合|12.48 / 14.58 / 12.13|12.48|

abc 中 CPU prefill 32 中位 2349.22 → 1154.07 ms；finalab 中 CPU 为 870.44 ms，混合 908.48 ms。两组共 384 次混合输出层调用，无失败。仅输出层混合，不是全 GPU。long 为同进程 CPU bench-median 32 128 5，10.19–14.97，中位 11.93。portable 为通用 ARM64 无 Vulkan 非 DOTPROD 构建单次 12.70。不同轮次受温度、系统负载、标定影响；不承诺跨机型加速，不将峰值当持续速度。

## 改动
- 工作线程与调用方持续领块，按代等待全部返回；锁外自旋，异常在归队后重抛。仅支持单调用者，不得在同一池递归派发。线程本地 prefill 行缓冲复用，进程采样使用可重入解析。
- ARM64 DOTPROD Q4×Q8 四行共用激活，保留尾行、标量及无 DOTPROD 路径。NEON scale 查表。CLI 继承架构 batch 默认值。
- Vulkan 权重在兼容内存类型上直接映射写入，否则 staging + 传输屏障。手机实测 staging。按 dtype 缓存管线，修复 Q4 高低半字节下标；校验 shader 长度和魔数；标定使用最多 8192 行和并行 CPU 对照。OMNI_VK=0 不再初始化 Vulkan，bench 计数走 stderr。GPU 发生故障可回退 CPU，不能仅据初始化判断已加速。
- JNI 生命周期持有后端，嵌入 SPIR-V；Android ARM64 去掉无效 -mfpu=neon。Kotlin 默认 CPU，显式 Params(useVulkan=true) 才申请混合。原生 API 26 ARM64 两种 .so 已链接；未构建、安装或启动 APK。无 Windows、x86、独显实机结果。
- test_prefill_parity 对照每层七个投影、实际批长、dtype 与整数开关精确断言计数，保留误差和 argmax 判据。parity 是修正前失败证据，parity2 和 float 为修正后结果。test_edge 测线程池精确覆盖和异常恢复，传入模型时另测 GPU Q4/Q8 切换及 32 步 logits。

## 构建（仓库根目录）
```sh
cmake -S core_engine -B build -DOMNI_ENABLE_VULKAN=OFF -DOMNI_X86_AVX2=OFF
cmake --build build --config Release -j4
ctest --test-dir build -C Release --output-on-failure
```
需要 AVX2/FMA 的专用 x86 构建设 OMNI_X86_AVX2=ON；仅确认硬件支持后对 ARM64 设置 OMNI_ARM_DOTPROD=ON。Vulkan 构建设置 OMNI_ENABLE_VULKAN=ON，安装 Vulkan SDK，检查配置日志是否识别 SDK。重建 shader：bash core_engine/shaders/build.sh（glslangValidator 和 Python3）。
```sh
export OMNI_SHADER_DIR="$PWD/core_engine/shaders" OMNI_THREADS=4
OMNI_VK=0 ./build/omni_cli bench "$MODEL" 32 64
OMNI_VK=1 ./build/omni_cli bench "$MODEL" 32 64
./build/test_edge "$MODEL"
```
Android CMake 开关 OMNI_ANDROID_VULKAN=OFF 可完全移除 Vulkan 链接。模型、编译器和 APK 不包含在源码包中。
Gradle: -PomniVulkan=OFF 纯 CPU，-PomniDotprod=ON 仅用于支持该指令的设备。
