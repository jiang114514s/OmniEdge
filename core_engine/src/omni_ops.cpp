// core_engine/src/omni_ops.cpp
#include "omni/omni_ops.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// ---------------------------------------------------------------------------
// SIMD 分支：x86 走 AVX2，ARM 走 NEON，两条都是实测路径（NEON 从 v0.7 起就有）。
// 判据是编译期宏；运行时还有一道 omni_simd_selfcheck 对拍，对不上永久退回标量。
//
// 注：v0.4~v0.6 期间这里写的是"ARM 的 NEON 留在 v0.4"，真机报告
// （docs/benchmark.md §6.3）把它当成"ARM 只有纯标量"的证据引用过 ——
// 那句话在当时是对的，现在是过期的，改掉以免继续误导。
// ---------------------------------------------------------------------------
#if defined(__AVX2__)
#include <immintrin.h>
#endif

// ARM 的 NEON：手机端唯一能用的向量指令集（x86 的 AVX2 在 ARM 上不存在）。
// 真机报告（docs/device-report/）指出"ARM 分支没有 NEON"是 2~6 tok/s 的主因，
// 因此在 v0.7 补上。数值语义与标量版一致：仍按 block 顺序累加。
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define OMNI_NEON 1
#endif

namespace omni {
namespace {

inline int nearest_int(float v) {
    // 与 numpy.rint 相同：四舍六入五成双（避免 -0.5/0.5 的偏置）
    const float f = std::floor(v);
    const float diff = v - f;
    if (diff > 0.5f) return static_cast<int>(f) + 1;
    if (diff < 0.5f) return static_cast<int>(f);
    return (static_cast<int>(f) % 2 == 0) ? static_cast<int>(f) : static_cast<int>(f) + 1;
}

}  // namespace

// ---------------------------------------------------------------------------
// 量化：与 converter/convert.py:quantize_q4_0 一一对应
//   d = max(|x|) / -8 ; q = clip(rint(x/d), -8, 7) ; 存 q+8 的低/高半字节
// ---------------------------------------------------------------------------
void quantize_row_q4_0(const float* x, block_q4_0* dst, int64_t n) {
    const int64_t nb = n / kQK;
    for (int64_t i = 0; i < nb; ++i) {
        const float* xb = x + i * kQK;
        float amax = 0.0f;
        for (int j = 0; j < kQK; ++j) amax = std::max(amax, std::fabs(xb[j]));
        if (amax < 1e-8f) amax = 1e-8f;
        const float d = -amax / 8.0f;
        const float id = 1.0f / d;
        dst[i].d = fp32_to_fp16(d);
        uint8_t* qs = dst[i].qs;
        std::memset(qs, 0, 16);
        for (int j = 0; j < kQK; ++j) {
            int q = nearest_int(xb[j] * id);
            q = std::min(7, std::max(-8, q));
            const uint8_t qu = static_cast<uint8_t>(q + 8);
            if (j < 16) qs[j] |= qu;
            else qs[j - 16] |= static_cast<uint8_t>(qu << 4);
        }
    }
}

void dequantize_row_q4_0(const block_q4_0* src, float* dst, int64_t n) {
    const int64_t nb = n / kQK;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        const uint8_t* qs = src[i].qs;
        for (int j = 0; j < 16; ++j) {
            dst[i * kQK + j]        = (static_cast<int>(qs[j] & 0x0F) - 8) * d;
            dst[i * kQK + j + 16]   = (static_cast<int>((qs[j] >> 4) & 0x0F) - 8) * d;
        }
    }
}

void quantize_row_q8_0(const float* x, block_q8_0* dst, int64_t n) {
    const int64_t nb = n / kQK;
    for (int64_t i = 0; i < nb; ++i) {
        const float* xb = x + i * kQK;
        float amax = 0.0f;
        for (int j = 0; j < kQK; ++j) amax = std::max(amax, std::fabs(xb[j]));
        amax = std::max(amax, 1e-8f);
        const float d = amax / 127.0f;
        const float id = 1.0f / d;
        dst[i].d = fp32_to_fp16(d);
        for (int j = 0; j < kQK; ++j) {
            int q = nearest_int(xb[j] * id);
            dst[i].qs[j] = static_cast<int8_t>(std::min(127, std::max(-127, q)));
        }
    }
}

void dequantize_row_q8_0(const block_q8_0* src, float* dst, int64_t n) {
    const int64_t nb = n / kQK;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        for (int j = 0; j < kQK; ++j) dst[i * kQK + j] = src[i].qs[j] * d;
    }
}

// ---------------------------------------------------------------------------
// fp16 -> fp32 的 65536 项查表（v0.11.0-dev.9）
//
// 为什么要有它：`vec_dot_q4_0` 每个 block 都要把 `w[i].d`（fp16 的 scale）转成 float。
// 4864x896 那一层有 4864*28 = 136192 次转换，实测单独拿出来要 0.201 ms，
// 而整个内核只要 0.678 ms —— **占 29.6%**（tools/probe_fp16.cpp）。
//
// 改成查表后同样 13.6 万次只要 0.152 ms，省 7.2% 的内核时间。
// 不是猜的：`tools/probe_fp16.cpp` 实测 scalar 1.5 ns/call vs table 1.1 ns/call。
//
// 数值上**完全等价**：表项就是 `fp16_to_fp32(i)` 的返回值，逐项预计算，没有任何近似。
// 表 256 KB，一次性构造（首次使用时），只读，多线程安全（magic static 由实现保证）。
//
// 代价：256 KB 常驻会挤 L2。所以带编译期开关，并用 perf_probe 复测过净效果 ——
// 若哪天在别的机器上净效果为负，定义 `OMNI_NO_FP16_LUT` 即可回到纯标量转换。
// ---------------------------------------------------------------------------
#if !defined(OMNI_NO_FP16_LUT)
namespace {
struct Fp16Lut {
    float v[65536];
    Fp16Lut() {
        for (int i = 0; i < 65536; ++i) v[i] = fp16_to_fp32(static_cast<uint16_t>(i));
    }
};
inline const Fp16Lut& fp16_lut() {
    static const Fp16Lut t;   // magic static：线程安全的惰性初始化，只建一次
    return t;
}
inline float fp16_scale(uint16_t h) { return fp16_lut().v[h]; }
}  // namespace
#else
inline float fp16_scale(uint16_t h) { return fp16_to_fp32(h); }
#endif

// ---------------------------------------------------------------------------
// 点积：dequant 后立即乘加，避免中间 buffer（寄存器内完成）。
// ---------------------------------------------------------------------------
#if defined(__AVX2__)
// AVX2 版 Q4_0 点积：一次处理 32 个权重（1 个 block）。
// 关键是把"解包半字节 -> 减 8 -> 转 float -> 乘加"全部放进寄存器，避免中间数组。
// 数值语义与标量版一致：仍按 block 顺序累加，只是 block 内用 8 路并行。
static float vec_dot_q4_0_avx2(const block_q4_0* w, const float* x, int64_t n) {
    const int64_t nb = n / kQK;
    const __m256i mask = _mm256_set1_epi32(0x0F);
    const __m256i eight = _mm256_set1_epi32(8);

    // 4 条独立累加链 + 每块内部再拆两条部分和。
    //
    // 改之前是"单累加器 + 每块一条 4 长的 fmadd 链"，实测 4.7 ns/块（≈14 周期），
    // 而 4 条 fmadd 的吞吐只要 4 个周期 —— 也就是说 70% 的时间在等延迟，不在算。
    // 拆成 4 个 block 并行后，每块的 4 条依赖链互相重叠，才真正跑满吞吐。
    // 代价：累加顺序不再是严格的 0,1,2,...,31 顺序，详见 docs/parity.md 的说明。
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    auto one_block = [&](int64_t i, __m256& acc) {
        const float d = fp16_scale(w[i].d);   // v0.11.0-dev.9: 查表替代标量转换（见 fp16_scale 注释）
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[i].qs));
        // 直接零扩展成 4 组 int32：bytes[0..7] / bytes[8..15]，各取低/高半字节。
        // 早先的写法先转 u16 再 extract+convert，多两条 shuffle，实测慢 30%。
        const __m256i b0 = _mm256_cvtepu8_epi32(raw);
        const __m256i b1 = _mm256_cvtepu8_epi32(_mm_srli_si128(raw, 8));
        const __m256i lo0 = _mm256_and_si256(b0, mask);
        const __m256i lo1 = _mm256_and_si256(b1, mask);
        const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi32(b0, 4), mask);
        const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi32(b1, 4), mask);

        const float* xb = x + i * kQK;
        __m256 sa = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_sub_epi32(lo0, eight)), _mm256_loadu_ps(xb));
        sa = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(hi0, eight)),
                             _mm256_loadu_ps(xb + 16), sa);
        __m256 sb = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_sub_epi32(lo1, eight)), _mm256_loadu_ps(xb + 8));
        sb = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(hi1, eight)),
                             _mm256_loadu_ps(xb + 24), sb);
        acc = _mm256_fmadd_ps(_mm256_add_ps(sa, sb), _mm256_set1_ps(d), acc);
    };

    int64_t i = 0;
    for (; i + 4 <= nb; i += 4) {
        one_block(i + 0, acc0);
        one_block(i + 1, acc1);
        one_block(i + 2, acc2);
        one_block(i + 3, acc3);
    }
    for (; i < nb; ++i) one_block(i, acc0);

    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}
#endif

// 全局开关：万一向量内核在某个 SoC 上算出错值，可以在运行时退回标量。
// 为什么需要它：NEON 代码只能在开发机上交叉编译，真机行为没法在这里验证。
// 与其"赌它对"，不如在加载模型时做一次对拍（见 omni_simd_selfcheck）。
static bool g_force_scalar = false;

static float vec_dot_q4_0_scalar(const block_q4_0* w, const float* x, int64_t n);
static float vec_dot_q8_0_scalar(const block_q8_0* w, const float* x, int64_t n);

#if defined(OMNI_NEON)
// 4 个 u8（半字节已拆好）-> 4 个 float（减 8）
static inline float32x4_t q4_nibbles_to_f32(uint16x4_t nib) {
    const uint32x4_t u32 = vmovl_u16(nib);
    return vsubq_f32(vcvtq_f32_u32(u32), vdupq_n_f32(8.0f));
}

static inline float omni_hadd_f32x4(float32x4_t v) {
#if defined(__aarch64__)
    return vaddvq_f32(v);
#else
    float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    return vget_lane_f32(vpadd_f32(s, s), 0);
#endif
}

static float vec_dot_q4_0_neon(const block_q4_0* w, const float* x, int64_t n) {
    const int64_t nb = n / kQK;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int64_t i = 0; i < nb; ++i) {
        const uint8x16_t q = vld1q_u8(w[i].qs);
        const uint8x16_t lo = vandq_u8(q, vdupq_n_u8(0x0F));
        const uint8x16_t hi = vshrq_n_u8(q, 4);
        const float* xb = x + i * kQK;
        const float32x4_t d4 = vdupq_n_f32(fp16_scale(w[i].d));

        // 低半字节 -> x[0..15]
        const uint16x8_t lo_a = vmovl_u8(vget_low_u8(lo));       // 低 8 个
        const uint16x8_t lo_b = vmovl_u8(vget_high_u8(lo));      // 高 8 个
        float32x4_t s0 = vmulq_f32(q4_nibbles_to_f32(vget_low_u16(lo_a)), vld1q_f32(xb));
        s0 = vmlaq_f32(s0, q4_nibbles_to_f32(vget_high_u16(lo_a)), vld1q_f32(xb + 4));
        s0 = vmlaq_f32(s0, q4_nibbles_to_f32(vget_low_u16(lo_b)), vld1q_f32(xb + 8));
        s0 = vmlaq_f32(s0, q4_nibbles_to_f32(vget_high_u16(lo_b)), vld1q_f32(xb + 12));

        // 高半字节 -> x[16..31]
        const uint16x8_t hi_a = vmovl_u8(vget_low_u8(hi));
        const uint16x8_t hi_b = vmovl_u8(vget_high_u8(hi));
        float32x4_t s1 = vmulq_f32(q4_nibbles_to_f32(vget_low_u16(hi_a)), vld1q_f32(xb + 16));
        s1 = vmlaq_f32(s1, q4_nibbles_to_f32(vget_high_u16(hi_a)), vld1q_f32(xb + 20));
        s1 = vmlaq_f32(s1, q4_nibbles_to_f32(vget_low_u16(hi_b)), vld1q_f32(xb + 24));
        s1 = vmlaq_f32(s1, q4_nibbles_to_f32(vget_high_u16(hi_b)), vld1q_f32(xb + 28));

        acc0 = vmlaq_f32(acc0, s0, d4);
        acc1 = vmlaq_f32(acc1, s1, d4);
    }
    return omni_hadd_f32x4(vaddq_f32(acc0, acc1));
}

static float vec_dot_q8_0_neon(const block_q8_0* w, const float* x, int64_t n) {
    const int64_t nb = n / kQK;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int64_t i = 0; i < nb; ++i) {
        const int8x16_t q0 = vld1q_s8(w[i].qs);
        const int8x16_t q1 = vld1q_s8(w[i].qs + 16);
        const float* xb = x + i * kQK;
        const float32x4_t d4 = vdupq_n_f32(fp16_scale(w[i].d));

        const int16x8_t q0l = vmovl_s8(vget_low_s8(q0));
        const int16x8_t q0h = vmovl_s8(vget_high_s8(q0));
        const int16x8_t q1l = vmovl_s8(vget_low_s8(q1));
        const int16x8_t q1h = vmovl_s8(vget_high_s8(q1));

        float32x4_t s = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0l))), vld1q_f32(xb));
        s = vmlaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0l))), vld1q_f32(xb + 4));
        s = vmlaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0h))), vld1q_f32(xb + 8));
        s = vmlaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0h))), vld1q_f32(xb + 12));
        s = vmlaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1l))), vld1q_f32(xb + 16));
        s = vmlaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1l))), vld1q_f32(xb + 20));
        s = vmlaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1h))), vld1q_f32(xb + 24));
        s = vmlaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1h))), vld1q_f32(xb + 28));

        acc = vmlaq_f32(acc, s, d4);
    }
    return omni_hadd_f32x4(acc);
}
#endif

float vec_dot_q4_0(const block_q4_0* w, const float* x, int64_t n) {
#if defined(OMNI_NEON)
    if (!g_force_scalar) return vec_dot_q4_0_neon(w, x, n);
#elif defined(__AVX2__)
    if (!g_force_scalar) return vec_dot_q4_0_avx2(w, x, n);
#endif
    return vec_dot_q4_0_scalar(w, x, n);
}

static float vec_dot_q4_0_scalar(const block_q4_0* w, const float* x, int64_t n) {
    const int64_t nb = n / kQK;
    float sum = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(w[i].d);
        const uint8_t* qs = w[i].qs;
        const float* xb = x + i * kQK;
        // 严格按"权重下标 0..31"的自然顺序累加：先低半字节（0..15），再高半字节（16..31）。
        // 这个顺序与 numpy 参考实现一致，也是 parity 测试能逐位对齐的前提。
        float acc = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float w0 = (static_cast<int>(qs[j] & 0x0F) - 8) * d;
            acc += w0 * xb[j];
        }
        for (int j = 0; j < 16; ++j) {
            const float w1 = (static_cast<int>((qs[j] >> 4) & 0x0F) - 8) * d;
            acc += w1 * xb[j + 16];
        }
        sum += acc;
    }
    return sum;
}

#if defined(__AVX2__)
// Q8_0 的 AVX2 点积。别小看它：tied embedding 时输出层就是 embed（q8_0），
// 也就是每 token 都要做一次 151936×896 的 q8 点积 —— 实测它占总时间的近一半。
//
// v0.11.0-dev.10：**拆成 4 条独立累加链**。
//
// 改之前是单累加器：每个 block 内 4 条 fmadd 依次依赖（q0→q1→q2→q3→acc），
// 每条都要等上一条的延迟（Skylake 上 vfmadd 延迟约 4 周期、吞吐 0.5/周期）。
// 也就是说 5 条指令要 20 个周期才走完，而吞吐只要求 10 个周期 —— **一半时间在等**。
// 这和 vec_dot_q4_0 当初遇到的问题完全同形（见那个函数上方的注释）。
//
// 拆成 4 条链后，4 个 block 的依赖链互相重叠，延迟被藏起来。
// 代价：累加顺序从"逐 block 串行"变成"4 组分组求和再合并"，
// 浮点结果会有末位差异 —— 这是**已知且可接受**的，
// `test_prefill_parity` 的 max|diff| 会守着它（改动前后都必须 <= 1e-4 量级）。
static float vec_dot_q8_0_avx2(const block_q8_0* w, const float* x, int64_t n) {
    const int64_t nb = n / kQK;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    auto one_block = [&](int64_t i, __m256& acc) {
        const float d = fp16_scale(w[i].d);   // v0.11.0-dev.9: 查表（同 vec_dot_q4_0）
        const __m256i q0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
            reinterpret_cast<const __m128i*>(w[i].qs)));                 // q[0..7]
        const __m256i q1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
            reinterpret_cast<const __m128i*>(w[i].qs + 8)));             // q[8..15]
        const __m256i q2 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
            reinterpret_cast<const __m128i*>(w[i].qs + 16)));            // q[16..23]
        const __m256i q3 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
            reinterpret_cast<const __m128i*>(w[i].qs + 24)));            // q[24..31]
        const float* xb = x + i * kQK;
        __m256 sum = _mm256_mul_ps(_mm256_cvtepi32_ps(q0), _mm256_loadu_ps(xb));
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q1), _mm256_loadu_ps(xb + 8), sum);
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q2), _mm256_loadu_ps(xb + 16), sum);
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q3), _mm256_loadu_ps(xb + 24), sum);
        acc = _mm256_fmadd_ps(sum, _mm256_set1_ps(d), acc);
    };

    int64_t i = 0;
    for (; i + 3 < nb; i += 4) {
        one_block(i,     acc0);
        one_block(i + 1, acc1);
        one_block(i + 2, acc2);
        one_block(i + 3, acc3);
    }
    for (; i < nb; ++i) one_block(i, acc0);

    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}
#endif

float vec_dot_q8_0(const block_q8_0* w, const float* x, int64_t n) {
#if defined(OMNI_NEON)
    if (!g_force_scalar) return vec_dot_q8_0_neon(w, x, n);
#elif defined(__AVX2__)
    if (!g_force_scalar) return vec_dot_q8_0_avx2(w, x, n);
#endif
    return vec_dot_q8_0_scalar(w, x, n);
}

static float vec_dot_q8_0_scalar(const block_q8_0* w, const float* x, int64_t n) {
    const int64_t nb = n / kQK;
    float sum = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(w[i].d);
        const int8_t* qs = w[i].qs;
        const float* xb = x + i * kQK;
        float acc = 0.0f;
        for (int j = 0; j < kQK; ++j) acc += qs[j] * xb[j];
        sum += acc * d;
    }
    return sum;
}

#if defined(__AVX2__)
// 4 行一批的 kernel：x 的加载被 4 个输出行共享，循环/指针开销摊薄 4 倍。
// 这是 v0.4 的第二个优化点 —— 单行 SIMD 只到 2.2x，瓶颈在"每行一次的簿记"。
static void matmul_q4_0_8rows(const block_q4_0* w, int64_t n_rows, int64_t n_cols,
                              const float* x, float* y) {
    const int64_t nb = n_cols / kQK;
    const int64_t stride = nb;
    const __m256i mask = _mm256_set1_epi16(0x0F);
    const __m256i eight = _mm256_set1_epi32(8);

    auto widen = [](__m256i v, int half) {
        __m128i part = half == 0 ? _mm256_castsi256_si128(v) : _mm256_extracti128_si256(v, 1);
        return _mm256_cvtepi16_epi32(part);
    };

    int64_t r = 0;
    for (; r + 8 <= n_rows; r += 8) {
        __m256 accs[8];
        for (int k = 0; k < 8; ++k) accs[k] = _mm256_setzero_ps();
        const block_q4_0* base_rows[8];
        for (int k = 0; k < 8; ++k) base_rows[k] = w + (r + k) * stride;

        for (int64_t i = 0; i < nb; ++i) {
            const __m256 x_lo0 = _mm256_loadu_ps(x + i * kQK);
            const __m256 x_lo1 = _mm256_loadu_ps(x + i * kQK + 8);
            const __m256 x_hi0 = _mm256_loadu_ps(x + i * kQK + 16);
            const __m256 x_hi1 = _mm256_loadu_ps(x + i * kQK + 24);

            for (int k = 0; k < 8; ++k) {
                const block_q4_0* rowp = base_rows[k] + i;
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rowp->qs));
                const __m256i bytes = _mm256_cvtepu8_epi16(raw);
                const __m256i lo16 = _mm256_and_si256(bytes, mask);
                const __m256i hi16 = _mm256_srli_epi16(bytes, 4);
                __m256 s = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(widen(lo16, 0), eight)), x_lo0);
                s = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(widen(lo16, 1), eight)), x_lo1, s);
                s = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(widen(hi16, 0), eight)), x_hi0, s);
                s = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(widen(hi16, 1), eight)), x_hi1, s);
                accs[k] = _mm256_fmadd_ps(s, _mm256_set1_ps(fp16_scale(rowp->d)), accs[k]);
            }
        }

        auto horadd = [](__m256 v) {
            __m128 lo = _mm256_castps256_ps128(v);
            __m128 hi = _mm256_extractf128_ps(v, 1);
            lo = _mm_add_ps(lo, hi);
            lo = _mm_hadd_ps(lo, lo);
            lo = _mm_hadd_ps(lo, lo);
            return _mm_cvtss_f32(lo);
        };
        for (int k = 0; k < 8; ++k) y[r + k] = horadd(accs[k]);
    }
    for (; r < n_rows; ++r) {
        y[r] = vec_dot_q4_0_avx2(w + r * stride, x, n_cols);
    }
}
#endif

// ---------------------------------------------------------------------------
// 运行时自检：向量内核 vs 标量内核的数值对拍。
//
// 为什么必须有：NEON 代码只可能在开发机上交叉编译，真正的执行发生在用户手机上。
// 与其祈祷对齐，不如在 load 时用一组确定性数据对拍一次；对不上就永久退回标量
// （慢但正确），并把结论写进日志。
// ---------------------------------------------------------------------------
// ===========================================================================
// 整数点积：Q4_0 权重 × Q8_0 激活
//
// 为什么这条路径值得单独写一整套：浮点路径每个权重都要
//   解包 → 减 8 → cvtepi32_ps → fmadd
// 四步。整数路径用 maddubs / vdotq 一条指令吃 32 个 MAC，只在每个 block
// 结束时乘一次 dw·dx。ARM 上 vdotq_s32 是 4 个 int32 通道各吃 4 对 int8，
// 一条指令 16 个 MAC —— 这就是 llama.cpp 在手机 CPU 上的核心手段。
//
// 偏置：半字节是 0..15 的无偏值，真值是 (q-8)。所以
//   Σ (q-8)·qx = Σ q·qx − 8·Σ qx
// 后一项按 block 预先算好（xsum），每块只多一次标量乘减。
// ===========================================================================
namespace {

int g_int_dot_mode = -1;          // -1 未定 / 0 关 / 1 开
bool g_int_dot_broken = false;    // 自检发现整数内核算错时置真

}  // namespace

// 内核派发计数：见 omni_ops.h 的说明。原子、无锁、恒定开销。
namespace {
std::atomic<uint64_t> g_kernel_calls[kKernelCount] = {{0}, {0}};
}  // namespace

uint64_t kernel_call_count(int which) {
    if (which < 0 || which >= kKernelCount) return 0;
    return g_kernel_calls[which].load(std::memory_order_relaxed);
}

void kernel_stats_reset() {
    for (int i = 0; i < kKernelCount; ++i)
        g_kernel_calls[i].store(0, std::memory_order_relaxed);
}

bool int_dot_enabled() {
    if (g_int_dot_mode < 0) {
        const char* e = std::getenv("OMNI_INT_DOT");
        if (e) {
            const bool off = (e[0] == '0' || e[0] == 'n' || e[0] == 'N' || e[0] == 'f' || e[0] == 'F');
            g_int_dot_mode = off ? 0 : 1;
        } else {
            // 缺省值按架构定，不是"图省事"：
            //
            // x86 AVX2 实测（本机，真实 0.5B，单线程 decode）：
            //   float 单行点积 13.19 tok/s vs 整数 4 行 11.39 tok/s —— 整数路径慢 14%。
            //   逐形状看（docs/benchmark.md §5）：cols=896 的 FFN/注意力投影上整数慢 5~17%，
            //   只有 cols=151936 那种超宽行整数才快 20%。因为 AVX2 的 vfmaddps
            //   吞吐是 8 个 MAC/指令，整数 maddubs 也才 16 个，还要额外做 i32→f32 转换，
            //   换算下来没有净收益。
            //
            // ARM 不一样：NEON 浮点 vmlaq 是 4 个 MAC/指令，而 vdotq_s32 是 16 个 ——
            //   才是这条路径真正的主场。所以只在编译期确认有 dotprod 时才默认开。
            //   没有 dotprod 的 aarch64 只能走 vmull+vpadal（8 个 MAC/指令），
            //   收益不明显但也不亏，交给人用 OMNI_INT_DOT=1 自己决定。
#if defined(__ARM_FEATURE_DOTPROD)
            g_int_dot_mode = 1;
#else
            g_int_dot_mode = 0;
#endif
        }
    }
    return g_int_dot_mode == 1 && !g_int_dot_broken;
}

void set_int_dot(bool on) { g_int_dot_mode = on ? 1 : 0; }

// x 量化成 Q8_0，同时把每块的 Σ qx 算出来（整数路径要用来补 -8 偏置）。
// 注意：这里存进 block 的 d 是 fp16 舍入后的值，后续必须用 fp16_to_fp32 取回，
// 否则与 dequantize 的语义差一个 fp16 尾数 —— 这种错在随机数上测不出来，
// 只有真模型跑几十个 token 后才会显形。
void quantize_row_q8_0_sums(const float* x, block_q8_0* dst, int32_t* sums, int64_t n) {
    const int64_t nb = n / kQK;
    for (int64_t i = 0; i < nb; ++i) {
        const float* xb = x + i * kQK;
        float amax = 0.0f;
        for (int j = 0; j < kQK; ++j) amax = std::max(amax, std::fabs(xb[j]));
        amax = std::max(amax, 1e-8f);
        const float d = amax / 127.0f;
        const float id = 1.0f / d;
        dst[i].d = fp32_to_fp16(d);
        int32_t s = 0;
        for (int j = 0; j < kQK; ++j) {
            int q = nearest_int(xb[j] * id);
            q = std::min(127, std::max(-127, q));
            dst[i].qs[j] = static_cast<int8_t>(q);
            s += q;
        }
        sums[i] = s;
    }
}

static float vec_dot_q4_0_q8_0_scalar(const block_q4_0* w, const block_q8_0* xq,
                                      const int32_t* xsum, int64_t n) {
    const int64_t nb = n / kQK;
    float sum = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        const int8_t* qs = xq[i].qs;
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) {
            isum += static_cast<int32_t>(w[i].qs[j] & 0x0F) * qs[j];
            isum += static_cast<int32_t>((w[i].qs[j] >> 4) & 0x0F) * qs[j + 16];
        }
        isum -= 8 * xsum[i];
        sum += fp16_to_fp32(w[i].d) * fp16_to_fp32(xq[i].d) * static_cast<float>(isum);
    }
    return sum;
}

#if defined(__AVX2__)
static inline float omni_hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

// 把 16 字节半字节按"低半字节在前、高半字节在后"摊成 32 个 0..15 的 u8 ——
// 这个顺序正好与 block_q8_0.qs 的 32 个 int8 一一对应，所以两边都能直接 load。
static inline __m256i omni_q4_nibbles_to_u8(__m128i raw) {
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    return _mm256_set_m128i(hi, lo);
}

static float vec_dot_q4_0_q8_0_avx2(const block_q4_0* w, const block_q8_0* xq,
                                    const int32_t* xsum, int64_t n) {
    const int64_t nb = n / kQK;
    const __m256i ones = _mm256_set1_epi16(1);

    // 4 条独立累加器。
    //
    // 这条不是"为了好看"：单累加器版本实测比浮点路径还慢（0.82ms vs 0.71ms / 4864×896）。
    // 原因是 vfmadd 延迟 4 周期，而每块的计算（load → and/shr → maddubs → madd → cvt）
    // 只有 ~6 周期吞吐，于是 acc 的那条链把流水线卡死了。
    // 拆成 4 条链后每块之间互不依赖，吞吐才跑满。
    // 教训：整数内核指令数少 ≠ 更快，吞吐型和延迟型是两回事。
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    float corr0 = 0.0f, corr1 = 0.0f, corr2 = 0.0f, corr3 = 0.0f;

    auto one_block = [&](int64_t i, __m256& acc, float& corr) {
        const __m256i a = omni_q4_nibbles_to_u8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[i].qs)));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[i].qs));
        // a 无符号 0..15、b 有符号 int8 → maddubs 正好是 u8×i8。
        // 一对最多 15×127×2 = 3810，塞得进 i16，不会溢出。
        const __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), ones);
        // v0.11.0-dev.29: 这里原先直接调 fp16_to_fp32，查表没覆盖到 int8 路径。
        //
        // 影响有多大：`OMNI_NO_FP16_LUT` 只关掉 vec_dot_q4_0 / vec_dot_q8_0
        // （浮点路径）的查表，而 x86 上 Q4_0×Q8_0 走的是本函数。于是
        // A/B 实测收益从早期记录的 +12% 掉到 +4% —— 不是机器变慢，
        // 是**热路径换了、查表没跟上**。查出这一点花了三次独立 A/B：
        //   +2.92% / +1.67% / +4.07%，全部 WEAK，与 +12% 严重不符。
        const float dwx = fp16_scale(w[i].d) * fp16_scale(xq[i].d);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(dwx), acc);
        corr -= 8.0f * dwx * static_cast<float>(xsum[i]);
    };

    int64_t i = 0;
    for (; i + 4 <= nb; i += 4) {
        one_block(i + 0, acc0, corr0);
        one_block(i + 1, acc1, corr1);
        one_block(i + 2, acc2, corr2);
        one_block(i + 3, acc3, corr3);
    }
    for (; i < nb; ++i) one_block(i, acc0, corr0);

    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    return omni_hsum256_ps(acc0) + ((corr0 + corr1) + (corr2 + corr3));
}

// 4 行一批：xq 的 load 与 xsum 被 4 个输出行共享。
static void matmul_q4_0_q8_avx2(const block_q4_0* w, int64_t n_rows, int64_t n_cols,
                                const block_q8_0* xq, const int32_t* xsum, float* y) {
    const int64_t nb = n_cols / kQK;
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);

    int64_t r = 0;
    for (; r + 4 <= n_rows; r += 4) {
        __m256 acc[4];
        float corr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < 4; ++k) acc[k] = _mm256_setzero_ps();
        const block_q4_0* rows[4];
        for (int k = 0; k < 4; ++k) rows[k] = w + (r + k) * nb;

        for (int64_t i = 0; i < nb; ++i) {
            const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[i].qs));
            const float dx = fp16_scale(xq[i].d);   // 查表（同 vec_dot_q4_0_q8_0_avx2）
            const float xs = static_cast<float>(xsum[i]);
            for (int k = 0; k < 4; ++k) {
                const block_q4_0* p = rows[k] + i;
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p->qs));
                const __m128i lo = _mm_and_si128(raw, mask);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
                const __m256i a = _mm256_set_m128i(hi, lo);
                const __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), ones);
                const float dwx = fp16_scale(p->d) * dx;   // 查表
                acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(dwx), acc[k]);
                corr[k] -= 8.0f * dwx * xs;
            }
        }
        for (int k = 0; k < 4; ++k) y[r + k] = omni_hsum256_ps(acc[k]) + corr[k];
    }
    for (; r < n_rows; ++r) y[r] = vec_dot_q4_0_q8_0_avx2(w + r * nb, xq, xsum, n_cols);
}
#endif  // __AVX2__

#if defined(OMNI_NEON)
static float vec_dot_q4_0_q8_0_neon(const block_q4_0* w, const block_q8_0* xq,
                                    const int32_t* xsum, int64_t n) {
    const int64_t nb = n / kQK;
    float sum = 0.0f;
    const uint8x16_t mask = vdupq_n_u8(0x0F);

    for (int64_t i = 0; i < nb; ++i) {
        const uint8x16_t q = vld1q_u8(w[i].qs);
        const int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(q, mask));
        const int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(q, 4));
        const uint8_t* xp = reinterpret_cast<const uint8_t*>(xq[i].qs);
        const int8x16_t xl = vreinterpretq_s8_u8(vld1q_u8(xp));
        const int8x16_t xh = vreinterpretq_s8_u8(vld1q_u8(xp + 16));

#if defined(__ARM_FEATURE_DOTPROD)
        // ARMv8.2-A dotprod：一条指令 4 通道 × 4 对 int8
        int32x4_t acc = vdupq_n_s32(0);
        acc = vdotq_s32(acc, lo, xl);
        acc = vdotq_s32(acc, hi, xh);
        const int32_t isum = vaddvq_s32(acc) - 8 * xsum[i];
        sum += fp16_scale(w[i].d) * fp16_scale(xq[i].d) * static_cast<float>(isum);
#else
        // 无 dotprod 的通用 aarch64：vmull 成 i16 再 vpadal 累加
        int32x4_t acc = vdupq_n_s32(0);
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(lo), vget_low_s8(xl)));
        acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(lo), vget_high_s8(xl)));
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(hi), vget_low_s8(xh)));
        acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(hi), vget_high_s8(xh)));
        const int32_t isum = vaddvq_s32(acc) - 8 * xsum[i];
        sum += fp16_scale(w[i].d) * fp16_scale(xq[i].d) * static_cast<float>(isum);
#endif
    }
    return sum;
}
#endif  // OMNI_NEON

float vec_dot_q4_0_q8_0(const block_q4_0* w, const block_q8_0* xq,
                        const int32_t* xsum, int64_t n) {
#if defined(OMNI_NEON)
    if (!g_force_scalar) return vec_dot_q4_0_q8_0_neon(w, xq, xsum, n);
#elif defined(__AVX2__)
    if (!g_force_scalar) return vec_dot_q4_0_q8_0_avx2(w, xq, xsum, n);
#endif
    return vec_dot_q4_0_q8_0_scalar(w, xq, xsum, n);
}

void matmul_q4_0_q8(const block_q4_0* w, int64_t n_rows, int64_t n_cols,
                    const block_q8_0* xq, const int32_t* xsum, float* y) {
#if defined(OMNI_NEON) && defined(__ARM_FEATURE_DOTPROD) && defined(__aarch64__)
    if (!g_force_scalar && n_rows>=4) {
        const int64_t blocks=n_cols/kQK;
        int64_t r=0;
        // Four independent accumulators; same per-row block order and correction.
        for (;r+3<n_rows;r+=4) {
            float sums[4]={};
            for (int64_t i=0;i<blocks;++i) {
                const auto xl=vld1q_s8(xq[i].qs), xh=vld1q_s8(xq[i].qs+16);
                const float dx=fp16_scale(xq[i].d);
                const int bias=8*xsum[i];
                for (int k=0;k<4;++k) {
                    const auto& t=w[(r+k)*blocks+i];
                    auto q=vld1q_u8(t.qs);
                    auto lo=vreinterpretq_s8_u8(vandq_u8(q,vdupq_n_u8(15)));
                    auto hi=vreinterpretq_s8_u8(vshrq_n_u8(q,4));
                    auto acc=vdotq_s32(vdupq_n_s32(0),lo,xl);
                    int d=vaddvq_s32(vdotq_s32(acc,hi,xh))-bias;
                    sums[k]+=fp16_scale(t.d)*dx*static_cast<float>(d);
                }
            }
            for (int k=0;k<4;++k) y[r+k]=sums[k];
        }
        for (;r<n_rows;++r) y[r]=vec_dot_q4_0_q8_0_neon(w+r*blocks,xq,xsum,n_cols);
        return;
    }
#endif
    // 行内串行、行间由调用方并行 —— 与 float 版本同样的确定性约定。
#if defined(__AVX2__)
    if (!g_force_scalar) {
        matmul_q4_0_q8_avx2(w, n_rows, n_cols, xq, xsum, y);
        return;
    }
#endif
    const int64_t nb = n_cols / kQK;
    for (int64_t r = 0; r < n_rows; ++r) {
        y[r] = vec_dot_q4_0_q8_0(w + r * nb, xq, xsum, n_cols);
    }
}

// ---------------------------------------------------------------------------
// 分块 top-k（"不物化整行 logits"）
// ---------------------------------------------------------------------------
namespace {

// 行块内跑一遍点积，同时维护块内 top-k。
//
// 两条容易写错、且都真实错过的地方：
//   1) 块内必须保留 k 个候选，不能只留最大值 —— 全局前 5 可能全落在同一块里，
//      只留 1 个就会丢 4 个（chunk=2048 上必然复现）。
//   2) 候选必须**带着值一起存**。只存下标、事后重算来比值是不行的：
//      归并时要比的是"那一次点积算出来的值"，重算会得到相同的位模式，
//      但跨块比较时就拿不到块内当时的真正排位了（chunk=128 顺序错就是这么来的）。
//
// 排序键：值降序；值相等时下标升序（= 并列取最小下标，与全量扫描"严格大于才更新"一致）。
void run_block_topk(const void* w, DType dtype, int64_t row0, int64_t rows, int64_t n_cols,
                    const float* x, float* out_logits, int k,
                    float* bval, int32_t* bidx, int& bhave) {
    const int64_t nb = n_cols / kQK;
    for (int64_t i = 0; i < rows; ++i) {
        const int64_t r = row0 + i;
        float v;
        switch (dtype) {
            case DType::Q4_0: {
                const auto* p = static_cast<const block_q4_0*>(w) + r * nb;
                v = vec_dot_q4_0(p, x, n_cols);
            } break;
            case DType::Q8_0: {
                const auto* p = static_cast<const block_q8_0*>(w) + r * nb;
                v = vec_dot_q8_0(p, x, n_cols);
            } break;
            case DType::F16: {
                const auto* p = static_cast<const uint16_t*>(w) + r * n_cols;
                float acc = 0.0f;
                for (int64_t j = 0; j < n_cols; ++j) acc += fp16_to_fp32(p[j]) * x[j];
                v = acc;
            } break;
            case DType::F32:
            default: {
                const auto* p = static_cast<const float*>(w) + r * n_cols;
                v = dot_f32(p, x, n_cols);
            } break;
        }
        if (out_logits) out_logits[r] = v;
        if (!bval || !bidx) continue;
        const int32_t ri = static_cast<int32_t>(r);
        int pos = (bhave < k) ? bhave : (k - 1);
        while (pos > 0) {
            const bool better = (v > bval[pos - 1]) || (v == bval[pos - 1] && ri < bidx[pos - 1]);
            if (!better) break;
            bval[pos] = bval[pos - 1];
            bidx[pos] = bidx[pos - 1];
            --pos;
        }
        if (bhave < k) {
            bval[pos] = v;
            bidx[pos] = ri;
            ++bhave;
        } else if ((v > bval[k - 1]) || (v == bval[k - 1] && ri < bidx[k - 1])) {
            bval[pos] = v;
            bidx[pos] = ri;
        }
    }
}

}  // namespace

void matmul_topk_parallel(const void* w, DType dtype, int64_t n_rows, int64_t n_cols,
                          const float* x, int chunk_rows, int k,
                          float* top_values, int32_t* top_indices, int* top_count,
                          ThreadPool* pool) {
    if (n_rows <= 0) return;
    if (chunk_rows < 1) chunk_rows = 1;
    if (chunk_rows > n_rows) chunk_rows = static_cast<int>(n_rows);
    if (k > 64) k = 64;

    // 分块版必须是**并行**的：单线程只有 1.7 GB/s，而对面的全量路径用 8 线程能到 18 GB/s，
    // 差 10 倍。第一版忘了并行，实测 chunked 只有 5.3~6.1 tok/s vs full 13.4~15.4（慢 2.4 倍），
    // 与"少写 608 KB/token"的机制预期完全相反 —— 这就是它被发现的方式。
    int64_t n_block = (n_rows + chunk_rows - 1) / chunk_rows;
    const bool par = pool && n_block > 1;
    if (!par) n_block = 1;

    // 每块一份 (k 值, k 下标) 的局部结果。相对整行 logits（vocab*4 = 608 KB），
    // n_block*k*8 字节（默认 74*5*8 = 3 KB）可以忽略。
    std::vector<float> bvals(static_cast<size_t>(n_block) * static_cast<size_t>(k));
    std::vector<int32_t> bidxs(static_cast<size_t>(n_block) * static_cast<size_t>(k));
    std::vector<int> bcount(static_cast<size_t>(n_block), 0);

    auto do_blocks = [&](int64_t b0, int64_t b1) {
        for (int64_t bi = b0; bi < b1; ++bi) {
            const int64_t r0 = bi * chunk_rows;
            const int64_t rows = std::min<int64_t>(chunk_rows, n_rows - r0);
            run_block_topk(w, dtype, r0, rows, n_cols, x, nullptr, k,
                           bvals.data() + bi * k, bidxs.data() + bi * k, bcount[static_cast<size_t>(bi)]);
        }
    };
    if (par) {
        pool->parallel_for(n_block, do_blocks);
    } else {
        do_blocks(0, n_block);
    }

    // 归并必须**按块号顺序**做（k 路归并是逐次两两合并，顺序影响并列候选的先后）。
    // 块的遍历顺序与全量扫描一致 → "并列取最小下标"这条语义在块边界处不会失守。
    float tv[64];
    int32_t ti[64];
    int have = 0;
    for (int64_t bi = 0; bi < n_block; ++bi) {
        const float* bv = bvals.data() + bi * k;
        const int32_t* bidx = bidxs.data() + bi * k;
        const int bhave = bcount[static_cast<size_t>(bi)];
        int a = 0, b = 0, out = 0;
        float nv[64];
        int32_t ni[64];
        while (out < k && (a < have || b < bhave)) {
            bool take_a;
            if (a >= have) take_a = false;
            else if (b >= bhave) take_a = true;
            else take_a = (tv[a] > bv[b]) || (tv[a] == bv[b] && ti[a] < bidx[b]);
            if (take_a) { nv[out] = tv[a]; ni[out] = ti[a]; ++a; }
            else        { nv[out] = bv[b]; ni[out] = bidx[b]; ++b; }
            ++out;
        }
        for (int i = 0; i < out; ++i) { tv[i] = nv[i]; ti[i] = ni[i]; }
        have = out;
    }
    if (top_values && top_indices) {
        for (int i = 0; i < k; ++i) {
            if (i < have) { top_values[i] = tv[i]; top_indices[i] = ti[i]; }
            else          { top_values[i] = 0.0f;  top_indices[i] = -1; }
        }
    }
    if (top_count) *top_count = have;
}

void matmul_topk(const void* w, DType dtype, int64_t n_rows, int64_t n_cols,
                 const float* x, int chunk_rows,
                 float* logits_out, int k, float* top_values, int32_t* top_indices) {
    if (n_rows <= 0) return;
    if (chunk_rows < 1) chunk_rows = 1;
    if (chunk_rows > n_rows) chunk_rows = static_cast<int>(n_rows);
    if (k > 64) k = 64;   // 超过 64 不打算支持：调用方要的永远是 1~20

    float tv[64];
    int32_t ti[64];
    float bv[64];
    int32_t bi[64];
    int have = 0;

    // 块的遍历顺序必须与全量扫描一致（r 从 0 到 n_rows-1），
    // 否则"并列取最小下标"这条语义会在块边界处失守。
    for (int64_t r0 = 0; r0 < n_rows; r0 += chunk_rows) {
        const int64_t rows = std::min<int64_t>(chunk_rows, n_rows - r0);
        int bhave = 0;
        const bool want = (top_values != nullptr && top_indices != nullptr);
        run_block_topk(w, dtype, r0, rows, n_cols, x, logits_out,
                       want ? k : 0, want ? bv : nullptr, want ? bi : nullptr, bhave);
        if (!want) continue;

        // k 路归并：两段有序表取前 k。比较键 = (值降序, 下标升序)。
        int a = 0, b = 0, out = 0;
        float nv[64];
        int32_t ni[64];
        while (out < k && (a < have || b < bhave)) {
            bool take_a;
            if (a >= have) take_a = false;
            else if (b >= bhave) take_a = true;
            else take_a = (tv[a] > bv[b]) || (tv[a] == bv[b] && ti[a] < bi[b]);
            if (take_a) { nv[out] = tv[a]; ni[out] = ti[a]; ++a; }
            else        { nv[out] = bv[b]; ni[out] = bi[b]; ++b; }
            ++out;
        }
        for (int i = 0; i < out; ++i) { tv[i] = nv[i]; ti[i] = ni[i]; }
        have = out;
    }

    if (top_values && top_indices) {
        for (int i = 0; i < k; ++i) {
            if (i < have) { top_values[i] = tv[i]; top_indices[i] = ti[i]; }
            else          { top_values[i] = 0.0f;  top_indices[i] = -1; }
        }
    }
}

bool omni_simd_selfcheck(std::string* detail) {
    block_q4_0 w4[2]{};
    block_q8_0 w8[2]{};
    float x[kQK * 2];
    for (int i = 0; i < kQK * 2; ++i) x[i] = std::sin(0.37f * static_cast<float>(i)) * 0.5f;
    for (int b = 0; b < 2; ++b) {
        w4[b].d = fp32_to_fp16(0.05f + 0.01f * static_cast<float>(b));
        w8[b].d = fp32_to_fp16(0.02f + 0.005f * static_cast<float>(b));
        for (int j = 0; j < 16; ++j) {
            const int lo = (j * 7 + b * 3) & 0x0F;
            const int hi = (j * 5 + b * 5) & 0x0F;
            w4[b].qs[j] = static_cast<uint8_t>(lo | (hi << 4));
        }
        for (int j = 0; j < 32; ++j) w8[b].qs[j] = static_cast<int8_t>((j * 11 + b) % 251 - 125);
    }
    const float a4 = vec_dot_q4_0(w4, x, 2 * kQK);
    const float s4 = vec_dot_q4_0_scalar(w4, x, 2 * kQK);
    const float a8 = vec_dot_q8_0(w8, x, 2 * kQK);
    const float s8 = vec_dot_q8_0_scalar(w8, x, 2 * kQK);
    const float tol = 1e-3f * (1.0f + std::fabs(s4) + std::fabs(s8));
    const bool ok = std::fabs(a4 - s4) < tol && std::fabs(a8 - s8) < tol;

    // ---- 整数点积自检 ----
    // 必须在 g_force_scalar 被置真之前跑，否则调度器会直接给标量实现，
    // 两边恒等 —— 那就等于没测。
    block_q8_0 xq[2]{};
    int32_t xsum[2]{};
    quantize_row_q8_0_sums(x, xq, xsum, 2 * kQK);
    const float qi = vec_dot_q4_0_q8_0(w4, xq, xsum, 2 * kQK);
    const float qs_ref = vec_dot_q4_0_q8_0_scalar(w4, xq, xsum, 2 * kQK);
    const bool ok_i = std::fabs(qi - qs_ref) < 1e-3f * (1.0f + std::fabs(qs_ref));
    if (!ok_i) g_int_dot_broken = true;

    if (!ok) g_force_scalar = true;
    if (detail) {
        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      "simd selfcheck %s: q4 %.6f vs %.6f, q8 %.6f vs %.6f, "
                      "int %s %.6f vs %.6f (vs float %.6f)%.*s",
                      ok ? "PASS" : "FAIL", a4, s4, a8, s8,
                      ok_i ? "PASS" : "FAIL", qi, qs_ref, s4,
                      !ok ? 24 : 0, !ok ? " -> 已退回标量内核" : "");
        *detail = buf;
    }
    return ok && ok_i;
}

void matmul_q4_0(const block_q4_0* w, int64_t n_rows, int64_t n_cols,
                 const float* x, float* y) {
    // 行内严格串行；行间并行由调用方（线程池）切分。
    //
    // 计数：bench 用它断言"批路径真的被走过"。只有输出相等的判据抓不到
    // "批路径退化成逐行循环但结果碰巧对"——那种情况下耗时会很好看，
    // 而测的根本不是批处理。
#if defined(__AVX2__)
    g_kernel_calls[kKernelQ4Batch8].fetch_add(1, std::memory_order_relaxed);
    matmul_q4_0_8rows(w, n_rows, n_cols, x, y);
#else
    g_kernel_calls[kKernelQ4RowDot].fetch_add(1, std::memory_order_relaxed);
    for (int64_t r = 0; r < n_rows; ++r) {
        y[r] = vec_dot_q4_0(w + r * (n_cols / kQK), x, n_cols);
    }
#endif
}

void rms_norm(const float* x, const float* weight, float* out, int64_t n, float eps) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float scale = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + eps));
    for (int64_t i = 0; i < n; ++i) out[i] = x[i] * scale * weight[i];
}

void rope_apply(float* q, float* k, int64_t n_head, int64_t n_kv_head,
                int64_t head_dim, int pos, float theta) {
    // Qwen2 / Llama 用的是 **rotate_half（NeoX 风格）**：第 i 维与第 i+head_dim/2 维配对旋转，
    // 不是"相邻两维成对"（那是 GPT-J 风格）。
    // 这里踩过一个很难查的坑：写成 GPT-J 风格时，前几个 token 的 logits 仍然"看起来正常"，
    // 但整句输出会退化成乱码 —— 而 C++ 与 numpy 参考实现同时错，parity 测试照样通过。
    // 教训：parity 只能证明"两边一致"，不能证明"语义正确"；真实文本输出必须单独验。
    const int64_t half = head_dim / 2;
    // 诊断开关（OMNI_SWEEP）：只在排查"某族模型输出异常"时用，默认关闭；关着时走同一条原路径。
    //   1 = 交错配对（GPT-J 风格）   7 = 完全不施加 RoPE
    static const int g_mode = []() {
        const char* s = std::getenv("OMNI_SWEEP");
        return s ? std::atoi(s) : 0;
    }();
    if (g_mode == 7) return;
    for (int64_t h = 0; h < n_head; ++h) {
        float* v = q + h * head_dim;
        for (int64_t i = 0; i < half; ++i) {
            const float freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
            const float ang = static_cast<float>(pos) * freq;
            const float c = std::cos(ang), s = std::sin(ang);
            const int64_t a0 = (g_mode == 1) ? (2 * i) : i;
            const int64_t a1 = (g_mode == 1) ? (2 * i + 1) : (i + half);
            const float x0 = v[a0], x1 = v[a1];
            v[a0] = x0 * c - x1 * s;
            v[a1] = x0 * s + x1 * c;
        }
    }    for (int64_t h = 0; h < n_kv_head; ++h) {
        float* v = k + h * head_dim;
        for (int64_t i = 0; i < half; ++i) {
            const float freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
            const float ang = static_cast<float>(pos) * freq;
            const float c = std::cos(ang), s = std::sin(ang);
            const float x0 = v[i], x1 = v[i + half];
            v[i]        = x0 * c - x1 * s;
            v[i + half] = x0 * s + x1 * c;
        }
    }
}

// -----------------------------------------------------------------------------
// RoPE 查表版。
//
// 动机：rope_apply 在 decode 时每层要跑 n_head + n_kv_head 次，每次每对维度都调一遍
// pow / cos / sin。24 层 × 16 个 head × 4096 位置 —— 这些三角函数的结果只取决于
// (pos, i)，与 q/k 的数值毫无关系，完全可以预先算好。
//
// 关键约束：**必须与 rope_apply 逐位一致**。所以这里连算式顺序都不改：
// 仍然是 freq = 1/pow(theta, 2i/d)，ang = pos * freq，再 cos/sin。
// 预先算只是把这三步搬到循环外，浮点结果不会变（同样的输入、同样的指令、同样的顺序）。
// 早期版本试过把 freq 提成"整体 1/pow"再乘，那会改变舍入 —— 被逐位对拍挡下来了。
// -----------------------------------------------------------------------------
void rope_precompute(int64_t head_dim, int64_t max_pos, float theta,
                     float* cos_tab, float* sin_tab) {
    const int64_t half = head_dim / 2;
    for (int64_t p = 0; p < max_pos; ++p) {
        float* c_row = cos_tab + p * half;
        float* s_row = sin_tab + p * half;
        for (int64_t i = 0; i < half; ++i) {
            // 与 rope_apply 里那一行完全同一个表达式，一个字都别简化
            const float freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
            const float ang = static_cast<float>(p) * freq;
            c_row[i] = std::cos(ang);
            s_row[i] = std::sin(ang);
        }
    }
}

void rope_apply_table(float* q, float* k, int64_t n_head, int64_t n_kv_head,
                      int64_t head_dim, int pos,
                      const float* cos_tab, const float* sin_tab) {
    const int64_t half = head_dim / 2;
    const float* c_row = cos_tab + static_cast<int64_t>(pos) * half;
    const float* s_row = sin_tab + static_cast<int64_t>(pos) * half;
    for (int64_t h = 0; h < n_head + n_kv_head; ++h) {
        // q 有 n_head 个，k 有 n_kv_head 个，两者 head_dim 相同 → 一次循环走完
        float* v = (h < n_head) ? (q + h * head_dim) : (k + (h - n_head) * head_dim);
        for (int64_t i = 0; i < half; ++i) {
            const float c = c_row[i], s = s_row[i];
            const float x0 = v[i], x1 = v[i + half];
            v[i]        = x0 * c - x1 * s;
            v[i + half] = x0 * s + x1 * c;
        }
    }
}

#if defined(__AVX2__)
// Cephes 的 exp 多项式，8 lane。系数与原实现逐位对齐 —— 这条链路的次序错了会让
// exp(x) 变成 exp(x)+1（真实发生过一次，靠 numpy parity 才发现）。
//
// 关键次序（不要"整理"成更好看的形式）：
//   z = fx - tmp*f1 - tmp*f2      Cephes 的两个 fnmadd 都按 -f2 展开
//   y = (y*z2 + z) + 1            先乘加再 +1，顺序写反结果差 1
static inline __m256 omni_exp_ps256(__m256 fx) {
    const __m256 exp_hi = _mm256_set1_ps(88.3762626647949f);
    const __m256 exp_lo = _mm256_set1_ps(-88.3762626647949f);
    fx = _mm256_min_ps(fx, exp_hi);
    fx = _mm256_max_ps(fx, exp_lo);

    const __m256 f1 = _mm256_set1_ps(0.693359375f);
    const __m256 f2 = _mm256_set1_ps(-2.12194440e-4f);
    __m256 tmp = _mm256_mul_ps(fx, _mm256_set1_ps(1.44269504088896341f));
    tmp = _mm256_floor_ps(_mm256_add_ps(tmp, _mm256_set1_ps(0.5f)));

    __m256 z = _mm256_fnmadd_ps(tmp, f1, fx);
    z = _mm256_fnmadd_ps(tmp, f2, z);

    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_mul_ps(y, z);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_mul_ps(y, z);
    y = _mm256_add_ps(y, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_mul_ps(y, z);
    y = _mm256_add_ps(y, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_mul_ps(y, z);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_mul_ps(y, z);
    y = _mm256_add_ps(y, _mm256_set1_ps(5.0000001201E-1f));

    const __m256 z2 = _mm256_mul_ps(z, z);
    y = _mm256_add_ps(_mm256_mul_ps(y, z2), z);   // y*z2 + z
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));   // 再 +1（顺序不能反）

    __m256i e = _mm256_cvtps_epi32(tmp);
    e = _mm256_slli_epi32(_mm256_add_epi32(e, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}
#endif

float omni_exp_approx(float x) {
#if defined(__AVX2__)
    alignas(32) float out[8];
    _mm256_store_ps(out, omni_exp_ps256(_mm256_set1_ps(x)));
    return out[0];
#else
    // 非 AVX2 平台直接给高精度 exp：这个导出只用于精度自检，
    // 与内核走不同实现这件事在这里是明确的，不是隐藏的。
    return std::exp(x);
#endif
}

void swiglu(const float* gate, const float* up, float* out, int64_t n) {
#if defined(__AVX2__)
    if (!g_force_scalar) {
        int64_t i = 0;
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 sign = _mm256_set1_ps(-0.0f);
        for (; i + 8 <= n; i += 8) {
            const __m256 g = _mm256_loadu_ps(gate + i);
            // silu(g) = g / (1 + exp(-g))
            const __m256 e = omni_exp_ps256(_mm256_xor_ps(g, sign));
            const __m256 silu = _mm256_div_ps(g, _mm256_add_ps(one, e));
            _mm256_storeu_ps(out + i, _mm256_mul_ps(silu, _mm256_loadu_ps(up + i)));
        }
        for (; i < n; ++i) {
            const float g = gate[i];
            out[i] = (g / (1.0f + std::exp(-g))) * up[i];
        }
        return;
    }
#endif
    for (int64_t i = 0; i < n; ++i) {
        const float g = gate[i];
        const float silu = g / (1.0f + std::exp(-g));
        out[i] = silu * up[i];
    }
}

void softmax_inplace(float* x, int64_t n) {
    float mx = x[0];
    for (int64_t i = 1; i < n; ++i) mx = std::max(mx, x[i]);
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }
    const float inv = static_cast<float>(1.0 / sum);
    for (int64_t i = 0; i < n; ++i) x[i] *= inv;
}

#if defined(OMNI_NEON)
// NEON 版 float 点积。这条路以前**只有 AVX2**，ARM 上直接落到标量 ——
// 而批量 prefill 的内层循环走的就是 dot_f32，所以 ARM 的 prefill 一直没吃上向量化。
static float dot_f32_neon(const float* a, const float* b, int64_t n) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vmlaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vmlaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float s = omni_hadd_f32x4(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}
#endif

float dot_f32(const float* a, const float* b, int64_t n) {
#if defined(OMNI_NEON)
    return dot_f32_neon(a, b, n);
#elif defined(__AVX2__)
    // 批量 prefill 的内层循环就走这里（权重行已解成 float），所以它必须是 SIMD 的。
    // 只做标量版时，批量 prefill 反而比逐 token 慢 —— 因为丢掉了 Q4 kernel 的向量化。
    __m256 acc = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    float s = _mm_cvtss_f32(lo);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (int64_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
#endif
}

void vec_scale(float* x, float s, int64_t n) {
    for (int64_t i = 0; i < n; ++i) x[i] *= s;
}

void vec_add(float* dst, const float* src, int64_t n) {
    for (int64_t i = 0; i < n; ++i) dst[i] += src[i];
}

}  // namespace omni
