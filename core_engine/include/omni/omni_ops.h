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

#include "omni/omni_thread_pool.h"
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

// ---------------------------------------------------------------------------
// 分块 top-k：边算边取，不物化整行 logits（v0.11 roadmap 第 3 条）
// ---------------------------------------------------------------------------
//
// 为什么要有：lm_head 是 151936x896 —— 每 token 算完要写 608 KB 的 logits 数组，
// decode 时这是除权重之外最大的一笔内存流量，而采样只需要最大的那 5 个。
// 分块版每块只保留 k 个候选（几十字节），全量写回量从 vocab*4 字节降到 0。
//
// 语义保证（硬要求，测试见 core_engine/tests/test_kernel_correctness.cpp 的 G 组）：
//   * top-k 的**取值**与"用同一条点积内核逐行算出的整行 logits"上的 top-k 一致；
//   * 并列时取**最小下标**（与全量扫描"严格大于才更新"的语义一致）；
//   * 结果按 (-值, 下标) 降序。
//
// 注意（负结果，别踩第二次）：不要拿"整行 matmul 的输出"当参考去做逐位对比。
// 真实 0.5B 模型上实测 chunk=128 时出现过"集合相同、顺序不同"：
// 不同块里数学上相等、浮点上差几个 ulp 的候选先后不定。分块版只对
// **同一条点积内核**的逐行结果逐位一致；跨内核比较只能在"集合"层面比。
//
// 激活用浮点 x（与 dot_row 语义相同）。不接 Q8_0 激活是刻意的：再量化一次会引入
// 与 matmul 路径不同的舍入，等于凭空多一处数值分歧。
//
//   chunk_rows 行块大小（1 = 逐行）；logits_out 非空时顺便写满整行；
//   k <= 64，不够的位置填 0 / -1。
void matmul_topk(const void* w, DType dtype, int64_t n_rows, int64_t n_cols,
                 const float* x, int chunk_rows,
                 float* logits_out, int k, float* top_values, int32_t* top_indices);

// 并行版：行块之间并行（每块一份 k 值/k 下标局部结果，最后按块号顺序 k 路归并）。
//
// **这是 lm_head 真正该走的入口**：分块版的收益只有并行之后才成立。
// 单线程量级是 1.7 GB/s，而全量路径用 8 线程能到 18 GB/s —— 差 10 倍，
// 少写 608 KB/token 省下的流量根本补不上。实测（真实 0.5B，同轮交替，CPU 74%）：
//   全量 logits + 外部 argmax：13.4~15.4 tok/s
//   分块 top-k 单线程        ： 5.3~6.1 tok/s   ← 第一版就是这样，慢 2.4 倍
// 归并放在最后串行做（n_block 个块，O(n_block*k)）；块号顺序保证并列语义不退。
void matmul_topk_parallel(const void* w, DType dtype, int64_t n_rows, int64_t n_cols,
                          const float* x, int chunk_rows, int k,
                          float* top_values, int32_t* top_indices, int* top_count,
                          ThreadPool* pool);

// ---- 整数点积开关（默认开）。OMNI_INT_DOT=0 关闭，用于与 Python 参考实现逐位对拍。
bool int_dot_enabled();

// ---- 内核派发计数（诊断 / 闸门用）
//
// 为什么需要它：bench 只有"输出相等"这一条判据是不够的 ——
// 如果 batch 路径悄悄退化成逐 token 循环，结果照样对、耗时还很好看，
// 但你测的根本不是批处理。所以 bench 必须在计时前断言
// "批内核确实被调用过"（matmul_q4_0 的批入口计数 >= 1）。
//
// 计数是原子 fetch_add，每条 matmul 一次；在生产路径上可以忽略，
// 换来的是"这条路径真的被走过"可被机械验证。
enum KernelId { kKernelQ4Batch8 = 0, kKernelQ4RowDot = 1, kKernelCount = 2 };
uint64_t kernel_call_count(int which);
void kernel_stats_reset();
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

// ---- RoPE 查表版：把每个位置、每一对 (i, i+head_dim/2) 的 cos/sin 预先算好，
// decode / prefill 每层每个 head 直接查，不再重算 pow/cos/sin。
//
// 表的布局是 [max_pos][head_dim/2]，行优先。cos_tab / sin_tab 各需
// max_pos * (head_dim/2) 个 float。
//
// 数值契约：rope_apply_table 与 rope_apply 必须**逐位一致**。两者用的是同一条算式
//   freq = 1 / pow(theta, 2i/head_dim);  ang = pos * freq;  c = cos(ang);  s = sin(ang)
// 并且旋转式与累加顺序也完全相同 —— rope_precompute 只是把 cos/sin 从循环里提出来，
// 不改变任何浮点运算的结果。这条由 tests/test_ops.cpp 的逐位对拍守住。
void rope_precompute(int64_t head_dim, int64_t max_pos, float theta,
                     float* cos_tab, float* sin_tab);

void rope_apply_table(float* q, float* k, int64_t n_head, int64_t n_kv_head,
                      int64_t head_dim, int pos,
                      const float* cos_tab, const float* sin_tab);

// ---- SwiGLU: out = silu(gate) * up
void swiglu(const float* gate, const float* up, float* out, int64_t n);

// 测试导出：AVX2 的 Cephes 多项式 exp（只取 8 lane 的第 0 条）。
// 存在的理由：swiglu 的性能来自这条近似，而"近似"必须被量化地钉住 ——
// tests/test_exp_accuracy.cpp 用它做相对误差断言（系数写错会让 exp(x) 变 exp(x)+1，
// 那是真实发生过的 bug，靠 numpy parity 才发现，代价太大）。
float omni_exp_approx(float x);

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
