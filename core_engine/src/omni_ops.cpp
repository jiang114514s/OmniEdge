// core_engine/src/omni_ops.cpp
#include "omni/omni_ops.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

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
float vec_dot_q4_0(const block_q4_0* w, const float* x, int64_t n) {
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

float vec_dot_q8_0(const block_q8_0* w, const float* x, int64_t n) {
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

void matmul_q4_0(const block_q4_0* w, int64_t n_rows, int64_t n_cols,
                 const float* x, float* y) {
    // 行内严格串行；行间并行由调用方（线程池）切分。
    for (int64_t r = 0; r < n_rows; ++r) {
        y[r] = vec_dot_q4_0(w + r * (n_cols / kQK), x, n_cols);
    }
}

void rms_norm(const float* x, const float* weight, float* out, int64_t n, float eps) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float scale = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + eps));
    for (int64_t i = 0; i < n; ++i) out[i] = x[i] * scale * weight[i];
}

void rope_apply(float* q, float* k, int64_t n_head, int64_t n_kv_head,
                int64_t head_dim, int pos, float theta) {
    // 交替式 RoPE（Qwen2 使用 rotate_half：相邻两维成对旋转的等价写法）
    for (int64_t h = 0; h < n_head; ++h) {
        float* v = q + h * head_dim;
        for (int64_t i = 0; i < head_dim / 2; ++i) {
            const float freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
            const float ang = static_cast<float>(pos) * freq;
            const float c = std::cos(ang), s = std::sin(ang);
            const float x0 = v[2 * i], x1 = v[2 * i + 1];
            v[2 * i]     = x0 * c - x1 * s;
            v[2 * i + 1] = x0 * s + x1 * c;
        }
    }
    for (int64_t h = 0; h < n_kv_head; ++h) {
        float* v = k + h * head_dim;
        for (int64_t i = 0; i < head_dim / 2; ++i) {
            const float freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
            const float ang = static_cast<float>(pos) * freq;
            const float c = std::cos(ang), s = std::sin(ang);
            const float x0 = v[2 * i], x1 = v[2 * i + 1];
            v[2 * i]     = x0 * c - x1 * s;
            v[2 * i + 1] = x0 * s + x1 * c;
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
    float s = 0.0f;
    for (int64_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

void vec_scale(float* x, float s, int64_t n) {
    for (int64_t i = 0; i < n; ++i) x[i] *= s;
}

void vec_add(float* dst, const float* src, int64_t n) {
    for (int64_t i = 0; i < n; ++i) dst[i] += src[i];
}

}  // namespace omni
