// core_engine/src/omni_ops.cpp
#include "omni/omni_ops.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

// ---------------------------------------------------------------------------
// SIMD 分支：x86 用 AVX2（本机实测路径），ARM 的 NEON 留在 v0.4。
// 判据很简单：编译时定义了 __AVX2__ 就走向量路径，否则退回标量（结果一致，只是慢）。
// ---------------------------------------------------------------------------
#if defined(__AVX2__)
#include <immintrin.h>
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
    __m256 acc = _mm256_setzero_ps();

    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(w[i].d);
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
        __m256 sum = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_sub_epi32(lo0, eight)), _mm256_loadu_ps(xb));
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(lo1, eight)),
                              _mm256_loadu_ps(xb + 8), sum);
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(hi0, eight)),
                              _mm256_loadu_ps(xb + 16), sum);
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(hi1, eight)),
                              _mm256_loadu_ps(xb + 24), sum);
        acc = _mm256_fmadd_ps(sum, _mm256_set1_ps(d), acc);
    }

    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}
#endif

float vec_dot_q4_0(const block_q4_0* w, const float* x, int64_t n) {
#if defined(__AVX2__)
    return vec_dot_q4_0_avx2(w, x, n);
#else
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
#endif
}

#if defined(__AVX2__)
// Q8_0 的 AVX2 点积。别小看它：tied embedding 时输出层就是 embed（q8_0），
// 也就是每 token 都要做一次 151936×896 的 q8 点积 —— 实测它占总时间的近一半。
static float vec_dot_q8_0_avx2(const block_q8_0* w, const float* x, int64_t n) {
    const int64_t nb = n / kQK;
    __m256 acc = _mm256_setzero_ps();
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(w[i].d);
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
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}
#endif

float vec_dot_q8_0(const block_q8_0* w, const float* x, int64_t n) {
#if defined(__AVX2__)
    return vec_dot_q8_0_avx2(w, x, n);
#else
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
#endif
}

#if defined(__AVX2__)
// 4 行一批的 kernel：x 的加载被 4 个输出行共享，循环/指针开销摊薄 4 倍。
// 这是 v0.4 的第二个优化点 —— 单行 SIMD 只到 2.2x，瓶颈在"每行一次的簿记"。
static void matmul_q4_0_4rows(const block_q4_0* w, int64_t n_rows, int64_t n_cols,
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
    for (; r + 4 <= n_rows; r += 4) {
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        const block_q4_0* w0 = w + (r + 0) * stride;
        const block_q4_0* w1 = w + (r + 1) * stride;
        const block_q4_0* w2 = w + (r + 2) * stride;
        const block_q4_0* w3 = w + (r + 3) * stride;

        for (int64_t i = 0; i < nb; ++i) {
            const __m256 x_lo0 = _mm256_loadu_ps(x + i * kQK);
            const __m256 x_lo1 = _mm256_loadu_ps(x + i * kQK + 8);
            const __m256 x_hi0 = _mm256_loadu_ps(x + i * kQK + 16);
            const __m256 x_hi1 = _mm256_loadu_ps(x + i * kQK + 24);

            const block_q4_0* rows[4] = {w0 + i, w1 + i, w2 + i, w3 + i};
            __m256 accs[4] = {acc0, acc1, acc2, acc3};
            for (int k = 0; k < 4; ++k) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[k]->qs));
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
                accs[k] = _mm256_fmadd_ps(s, _mm256_set1_ps(fp16_to_fp32(rows[k]->d)), accs[k]);
            }
            acc0 = accs[0]; acc1 = accs[1]; acc2 = accs[2]; acc3 = accs[3];
        }

        auto horadd = [](__m256 v) {
            __m128 lo = _mm256_castps256_ps128(v);
            __m128 hi = _mm256_extractf128_ps(v, 1);
            lo = _mm_add_ps(lo, hi);
            lo = _mm_hadd_ps(lo, lo);
            lo = _mm_hadd_ps(lo, lo);
            return _mm_cvtss_f32(lo);
        };
        y[r + 0] = horadd(acc0);
        y[r + 1] = horadd(acc1);
        y[r + 2] = horadd(acc2);
        y[r + 3] = horadd(acc3);
    }
    for (; r < n_rows; ++r) {
        y[r] = vec_dot_q4_0_avx2(w + r * stride, x, n_cols);
    }
}
#endif

void matmul_q4_0(const block_q4_0* w, int64_t n_rows, int64_t n_cols,
                 const float* x, float* y) {
    // 行内严格串行；行间并行由调用方（线程池）切分。
#if defined(__AVX2__)
    matmul_q4_0_4rows(w, n_rows, n_cols, x, y);
#else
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
    for (int64_t h = 0; h < n_head; ++h) {
        float* v = q + h * head_dim;
        for (int64_t i = 0; i < half; ++i) {
            const float freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
            const float ang = static_cast<float>(pos) * freq;
            const float c = std::cos(ang), s = std::sin(ang);
            const float x0 = v[i], x1 = v[i + half];
            v[i]        = x0 * c - x1 * s;
            v[i + half] = x0 * s + x1 * c;
        }
    }
    for (int64_t h = 0; h < n_kv_head; ++h) {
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

void swiglu(const float* gate, const float* up, float* out, int64_t n) {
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

float dot_f32(const float* a, const float* b, int64_t n) {
#if defined(__AVX2__)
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
