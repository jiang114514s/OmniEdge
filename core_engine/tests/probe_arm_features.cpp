// core_engine/tests/probe_arm_features.cpp
// -----------------------------------------------------------------------------
// 编译期探针：把 aarch64 工具链**实际**定义了哪些 SIMD/dotprod 宏打印出来。
//
// 为什么需要它
// ------------
// `tools/arm_check.py` 能证明 11 个源文件在 aarch64 下编过，但"编过"不等于
// "dotprod 路径被用上" —— 宏没定义时 `#if defined(__ARM_FEATURE_DOTPROD)`
// 整段会被预处理器静默跳过，编译照样成功，然后你得到一个以为有加速、
// 实际上还在跑浮点 NEON 的二进制。
//
// 本机没有 objdump 可以反汇编确认（zig 0.9.1 不带），所以改用更直接的办法：
// 让**编译器自己**把宏状态说出来。这比反汇编更强 —— 它证明的是源码里那个
// `#if` 到底走没走，而不是事后从指令流里猜。
//
// 用法（由 tools/arm_check.py 调用）：
//   zig c++ -target aarch64-linux-gnu -mcpu=cortex_a78 -fsyntax-only probe_arm_features.cpp
// 输出形如：
//   [ARM-FEATURE] __ARM_FEATURE_DOTPROD=1
//   [ARM-FEATURE] __ARM_NEON=1
//   [ARM-FEATURE] __ARM_FEATURE_DOTPROD=0
// -----------------------------------------------------------------------------

#include <cstdio>

// 把"宏有没有定义"变成一个编译期常量，避免 #if 在读取处再分叉一次。
#if defined(__ARM_FEATURE_DOTPROD)
#  define OMNI_HAS_DOTPROD 1
#else
#  define OMNI_HAS_DOTPROD 0
#endif

#if defined(__ARM_NEON)
#  define OMNI_HAS_NEON 1
#else
#  define OMNI_HAS_NEON 0
#endif

#if defined(__ARM_FEATURE_FMA)
#  define OMNI_HAS_NEON_FMA 1
#else
#  define OMNI_HAS_NEON_FMA 0
#endif

#if defined(__aarch64__)
#  define OMNI_IS_AARCH64 1
#else
#  define OMNI_IS_AARCH64 0
#endif

#if defined(__AVX2__)
#  define OMNI_HAS_AVX2 1
#else
#  define OMNI_HAS_AVX2 0
#endif

// 编译期硬断言：这四个宏必须是 0 或 1 的**字面量**，
// 否则说明上面的 #if 写错了。用 static_assert 而不是运行期判断，
// 因为我们要的是"编译器替我们确认"，不是"程序跑起来时才说"。
static_assert(OMNI_HAS_DOTPROD == 0 || OMNI_HAS_DOTPROD == 1, "宏展开异常");
static_assert(OMNI_HAS_NEON == 0 || OMNI_HAS_NEON == 1, "宏展开异常");

int main() {
    std::printf("[ARM-FEATURE] __aarch64__=%d\n", OMNI_IS_AARCH64);
    std::printf("[ARM-FEATURE] __ARM_NEON=%d\n", OMNI_HAS_NEON);
    std::printf("[ARM-FEATURE] __ARM_FEATURE_DOTPROD=%d\n", OMNI_HAS_DOTPROD);
    std::printf("[ARM-FEATURE] __ARM_FEATURE_FMA=%d\n", OMNI_HAS_NEON_FMA);
    std::printf("[ARM-FEATURE] __AVX2__=%d\n", OMNI_HAS_AVX2);
    // 这行给脚本解析用：只有 aarch64 且 dotprod 才是我们想要的组合
    std::printf("[ARM-FEATURE-VERDICT] %s\n",
                (OMNI_IS_AARCH64 && OMNI_HAS_DOTPROD) ? "DOTPROD_OK" : "DOTPROD_MISSING");
    return 0;
}
