// core_engine/include/omni/omni_ops.h
// -----------------------------------------------------------------------------
// 算子层：Q4_0/Q8_0 反量化、点积、矩阵乘、RMSNorm、RoPE、SwiGLU、softmax。
//
// 数值约定（重要）：
//   * 点积按 32 元素块顺序累加到 float 累加器，禁止 FMA 重排
//     （编译时加 -ffp-contract=off，NEON 用 vaddvq_f32 纵向归约）。
//   * 因此同一份 .omniex 在 Android/PC/Colab 上得到同一结果。
// -----------------------------------------------------------------------------
#pragma once

#include <string>

#include "omni/omni_types.h"

namespace omni {

// ---- 量化 / 反量化（参考实现，供测试与 CPU 兜底路径使用）
void quantize_row_q4_0(const float* x, block_q4_0* dst, int64_t n);
void dequantize_row_q4_0(const block_q4_0* src, float* dst, int64_t n);
void quantize_row_q8_0(const float* x, block_q8_0* dst, int64_t n);
void dequantize_row_q8_0(const block_q8_0* src, float* dst, int64_t n);

// ---- 点积：y = sum(x[i] * (q4_0)w[i])
float vec_dot_q4_0(const block_q4_0* w, const float* x, int64_t n);
float vec_dot_q8_0(const block_q8_0* w, const float* x, int64_t n);

// ---- 整数点积：Q4_0 权重 × Q8_0 激活（v0.11 的主提速路径）
//
// 浮点路径每个权重都要 cvt+fmadd；整数路径用 maddubs / vdotq 一条指令吃 32 个 MAC，
// 每块只乘一次 dw*dx。代价是激活多了一次 Q8_0 量化（相对误差 ≈ 1/254 量级）。
//
//   y = Σ_b dw_b·dx_b·( Σ_j q4_j·qx_j − 8·Σ_j qx_j )
//
// 语义差异说明：这条路径**不与浮点路径逐位一致**，属于"可接受的量化误差"。
// 需要严格对齐 Python 参考实现时把 OMNI_INT_DOT 设为 0（见 int_dot_enabled）。
void quantize_row_q8_0_sums(const float* x, block_q8_0* dst, int32_t* sums, int64_t n);
float vec_dot_q4_0_q8_0(const block_q4_0* w, const block_q8_0* xq,
                        const int32_t* xsum, int64_t n);

// ---- 整数点积的整行矩阵乘：y[r] = vec_dot_q4_0_q8_0(w + r*nb, xq, xsum, n_cols)
void matmul_q4_0_q8(const block_q4_0* w, int64_t n_rows, int64_t n_cols,
                    const block_q8_0* xq, const int32_t* xsum, float* y);

// ---- 整数点积开关（默认开）。OMNI_INT_DOT=0 关闭，用于与 Python 参考实现逐位对拍。
bool int_dot_enabled();
void set_int_dot(bool on);

// ---- 矩阵乘：y = W x。W 为 [n_rows, n_cols] 行主序的 Q4_0 数据。
// n_rows 按行切分给线程池，每行内部严格串行（保证数值确定性）。
void matmul_q4_0(const block_q4_0* w, int64_t n_rows, int64_t n_cols,
                 const float* x, float* y);

// ---- RMSNorm（in-place 不安全：x 与 out 可相同，但内部先算 rms）
void rms_norm(const float* x, const float* weight, float* out, int64_t n, float eps);

// ---- RoPE。pos 为绝对位置；theta 为基频（Qwen2.5 = 1e6）。
void rope_apply(float* q, float* k, int64_t n_head, int64_t n_kv_head,
                int64_t head_dim, int pos, float theta);

// ---- SwiGLU: out = silu(gate) * up
void swiglu(const float* gate, const float* up, float* out, int64_t n);

// ---- 运行时自检：向量内核与标量内核数值对拍
//   x86 上是 AVX2 vs 标量，ARM 上是 NEON vs 标量；失败时自动退回标量并返回 false。
//   在 Qwen2Runner::load 里调用一次（结果会打印到日志）。
bool omni_simd_selfcheck(std::string* detail = nullptr);

// ---- 数值工具
void softmax_inplace(float* x, int64_t n);
float dot_f32(const float* a, const float* b, int64_t n);
void vec_scale(float* x, float s, int64_t n);
void vec_add(float* dst, const float* src, int64_t n);

}  // namespace omni
