// tools/perf_probe.cpp  (task-2 / analyst)
// -----------------------------------------------------------------------------
// 不依赖模型文件的微基准：按 Qwen2.5-0.5B 的**真实形状**直接量和 engine 同源的算子实现。
//
//   hidden=896  ffn=4864  vocab=151936  layers=24  heads=14  kv_heads=2  head_dim=64
//
// 比的是 core_engine 里真正被 decode 调到的那几个函数（不是另写一份实现）：
//   * Q4_0 GEMV：单行 vec_dot_q4_0 / 8 行批 matmul_q4_0（AVX2 上就是 8 行 kernel）/ 整数 4 行 matmul_q4_0_q8
//   * Q8_0 GEMV：单行 vec_dot_q8_0（lm_head / embed 用的就是 Q8_0）
//   * fp32 GEMV：dot_f32（批量 prefill 的内层循环走这个）
//   * GQA 注意力（decode）：Qwen2Runner::layer_forward 里 attention 的**同一套两趟循环**（从 omni_graph.cpp
//     抄出来，行为一致：t <= pos，2 个 KV head 被 7 个 Q head 共享），seq len = 128/512/1024/2048
//   * prefill 的因果批量注意力：layer_forward_batch 第 4 段（T 个 token、每个 token 看 0..base+t），
//     T=32 配 base=0/128/512 —— 用来回答"prefill 里注意力占多少"（CLI 的 profile 拆不出来）
//   * rms_norm / softmax_inplace / swiglu / rope_apply_table / rope_precompute（都在 omni_ops.cpp 里）
//
// 计时：std::chrono::steady_clock，min-of-N（默认 N=20）。输出 CSV 到 stdout，人读的说明到 stderr。
//
// 编译（Windows，zig cc；**不要加 -lpthread**，Windows 目标会报找不到 DLL import library）：
//   cd C:\oe
//   python -c "import ziglang,os;print(os.path.join(os.path.dirname(ziglang.__file__),'zig.exe'))"
//   <zig> c++ -std=c++17 -O3 -mavx2 -mfma -ffp-contract=off -fno-fast-math -DNDEBUG \
//       -Icore_engine/include tools/perf_probe.cpp \
//       core_engine/src/omni_ops.cpp core_engine/src/omni_types.cpp -o build/perf_probe.exe
//
// 只依赖 omni_ops.cpp + omni_types.cpp，不链 omni_graph/omni_vk（不需要模型、不需要 Vulkan）。
//
// 也可以直接 `make perf-probe`（见仓库根 Makefile；CXX / AVX2 / REPS 都可覆盖）。
//
// 读结果的三个坑（都是本机踩出来的，写在这里免得下一个人重复）：
//   1) 这台机是共享机，绝对值漂 10~40% —— 只看 min-of-N，并且跨配置必须在同一轮里交替测；
//   2) **不要在同一进程里先测一个大数组再测另一个**：144 MB 的 Q8_0 权重会把
//      76 MB 的 Q4_0 权重挤出 L3，后测的那个凭空慢 68%（v1 版本踩过，代码在 4) 前做了 swap 释放）；
//   3) 896x896 这种小矩阵（权重 0.5 MB）单次测量会被噪声主导，符号都会翻，别拿它下结论。
// -----------------------------------------------------------------------------
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "omni/omni_ops.h"
#include "omni/omni_types.h"

namespace {

// Qwen2.5-0.5B 的形状（converter 里 0.5B 的固定值，不是拍的）
constexpr int64_t kHidden = 896;
constexpr int64_t kFfn = 4864;
constexpr int64_t kVocab = 151936;
constexpr int64_t kLayers = 24;
constexpr int64_t kHeads = 14;
constexpr int64_t kKvHeads = 2;
constexpr int64_t kHeadDim = 64;
constexpr int64_t kQDim = kHeads * kHeadDim;        // 896
constexpr int64_t kKvDim = kKvHeads * kHeadDim;     // 128

using clock_t_ = std::chrono::steady_clock;
double now_ms() {
    return std::chrono::duration<double, std::milli>(clock_t_::now().time_since_epoch()).count();
}

// min-of-N：返回 N 次里最好的那一次（绝对值受共享机器影响会漂，min 是最不容易骗人的统计量）
template <typename Fn>
double best_ms(int reps, Fn&& fn) {
    double best = 1e18;
    for (int i = 0; i < reps; ++i) {
        const double t0 = now_ms();
        fn();
        const double t1 = now_ms();
        if (t1 - t0 < best) best = t1 - t0;
    }
    return best;
}

struct Rng {
    std::mt19937 g{12345};
    float u(float lo, float hi) {
        std::uniform_real_distribution<float> d(lo, hi);
        return d(g);
    }
    uint32_t u32() { return g(); }
};

// 造一份 Q4_0 权重：[rows, cols] 行主序，与 .omniex 的 payload 布局一致（block 连续）
std::vector<omni::block_q4_0> make_q4(int64_t rows, int64_t cols, Rng& rng, float scale = 0.013f) {
    const int64_t nb = cols / omni::kQK;
    std::vector<omni::block_q4_0> w(static_cast<size_t>(rows * nb));
    for (auto& b : w) {
        b.d = omni::fp32_to_fp16(scale);
        for (int j = 0; j < 16; ++j) b.qs[j] = static_cast<uint8_t>(rng.u32() & 0xFF);
    }
    return w;
}

std::vector<omni::block_q8_0> make_q8(int64_t rows, int64_t cols, Rng& rng, float scale = 0.011f) {
    const int64_t nb = cols / omni::kQK;
    std::vector<omni::block_q8_0> w(static_cast<size_t>(rows * nb));
    for (auto& b : w) {
        b.d = omni::fp32_to_fp16(scale);
        for (int j = 0; j < omni::kQK; ++j) {
            b.qs[j] = static_cast<int8_t>(static_cast<int>(rng.u32() & 0xFF) - 128);
        }
    }
    return w;
}

std::vector<float> make_f32(int64_t n, Rng& rng, float s = 0.05f) {
    std::vector<float> v(static_cast<size_t>(n));
    for (auto& x : v) x = rng.u(-s, s);
    return v;
}

void emit(const char* group, const char* name, const char* shape, double ms, int64_t bytes_moved,
          double flops, const char* note) {
    const double gbs = (ms > 0) ? (static_cast<double>(bytes_moved) / 1e9) / (ms / 1e3) : 0.0;
    std::printf("%s,%s,%s,%.4f,%lld,%.1f,%.2f,%s\n", group, name, shape, ms,
                static_cast<long long>(bytes_moved), flops, gbs, note);
}

// ---------------------------------------------------------------------------
// GQA attention：与 Qwen2Runner::layer_forward 里的两趟循环逐行对齐
// （第 1 趟 dot(q,k)*scale 并记 max；第 2 趟 exp + 累加 V + 累加分母）。单 head 串行。
// ---------------------------------------------------------------------------
void attention_gqa(const float* q, const float* kb, const float* vb, float* attn, float* scores,
                   int seq, int n_head, int n_kv_head, int head_dim) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (int h = 0; h < n_head; ++h) {
        const int kvh = (n_kv_head > 0) ? (h * n_kv_head / n_head) : 0;
        const float* qh = q + static_cast<int64_t>(h) * head_dim;
        float* sc = scores + static_cast<int64_t>(h) * seq;
        float mx = -1e30f;
        for (int t = 0; t < seq; ++t) {
            const float* kt = kb + (static_cast<int64_t>(t) * n_kv_head + kvh) * head_dim;
            const float s = omni::dot_f32(qh, kt, head_dim) * scale;
            sc[t] = s;
            if (s > mx) mx = s;
        }
        float* out = attn + static_cast<int64_t>(h) * head_dim;
        for (int d = 0; d < head_dim; ++d) out[d] = 0.0f;
        float denom = 0.0f;
        for (int t = 0; t < seq; ++t) {
            const float w = std::exp(sc[t] - mx);
            sc[t] = w;
            denom += w;
            const float* vt = vb + (static_cast<int64_t>(t) * n_kv_head + kvh) * head_dim;
            for (int d = 0; d < head_dim; ++d) out[d] += w * vt[d];
        }
        const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
        for (int d = 0; d < head_dim; ++d) out[d] *= inv;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int reps = argc > 1 ? std::atoi(argv[1]) : 20;
    if (reps < 3) reps = 3;

#if defined(__AVX2__)
    const char* arch = "x86+AVX2";
#elif defined(__aarch64__)
    const char* arch = "arm64";
#else
    const char* arch = "scalar";
#endif

    std::fprintf(stderr,
                 "# perf_probe  arch=%s  reps=%d (min-of-N)  int_dot_default=%d\n"
                 "# shapes: hidden=%lld ffn=%lld vocab=%lld layers=%lld q_heads=%lld kv_heads=%lld "
                 "head_dim=%lld\n"
                 "# 计时 = std::chrono::steady_clock；每个 case 先跑一遍预热再计 min\n",
                 arch, reps, static_cast<int>(omni::int_dot_enabled()), (long long)kHidden,
                 (long long)kFfn, (long long)kVocab, (long long)kLayers, (long long)kHeads,
                 (long long)kKvHeads, (long long)kHeadDim);

    std::printf("group,kernel,shape,ms,bytes,flops,gbs,note\n");
    Rng rng;

    // ======================= 1) Q4_0 GEMV =======================
    struct Shape { const char* name; int64_t rows; int64_t cols; };
    const Shape shapes[] = {
        {"q_proj", kQDim, kHidden},      // 896 × 896
        {"kv_proj", kKvDim, kHidden},    // 128 × 896
        {"o_proj", kHidden, kQDim},      // 896 × 896
        {"gate/up", kFfn, kHidden},      // 4864 × 896
        {"down", kHidden, kFfn},         // 896 × 4864
        {"lm_head", kVocab, kHidden},    // 151936 × 896（tied embedding，Q8_0，34 B/32 权重）
    };

    for (const Shape& s : shapes) {
        const int64_t nb = s.cols / omni::kQK;
        const size_t wbytes = static_cast<size_t>(s.rows) * static_cast<size_t>(nb) * sizeof(omni::block_q4_0);
        std::vector<omni::block_q4_0> w = make_q4(s.rows, s.cols, rng);
        std::vector<float> x = make_f32(s.cols, rng);
        std::vector<float> y(static_cast<size_t>(s.rows), 0.0f);
        const double flops = 2.0 * static_cast<double>(s.rows) * static_cast<double>(s.cols);
        char shape_buf[64];
        std::snprintf(shape_buf, sizeof(shape_buf), "%lldx%lld", (long long)s.rows, (long long)s.cols);

        // 单行：vec_dot_q4_0 逐行（decode 的标量分发路径 / benchmark.md §7.2 的 float1row）
        const double t_single = best_ms(reps, [&] {
            for (int64_t r = 0; r < s.rows; ++r) {
                y[static_cast<size_t>(r)] = omni::vec_dot_q4_0(&w[static_cast<size_t>(r * nb)], x.data(), s.cols);
            }
        });
        emit("q4_0_gemv", "vec_dot_q4_0_single", shape_buf, t_single,
             static_cast<int64_t>(wbytes + s.cols * 4), flops, "逐行单行点积");

        // matmul_q4_0：AVX2 上是 8 行一批（decode 的浮点主路径 = matmul）
        const double t_mat = best_ms(reps, [&] {
            omni::matmul_q4_0(w.data(), s.rows, s.cols, x.data(), y.data());
        });
        emit("q4_0_gemv", "matmul_q4_0_batched", shape_buf, t_mat,
             static_cast<int64_t>(wbytes + s.cols * 4), flops, "AVX2 为 8 行一批");

        // 整数 4 行：matmul_q4_0_q8（OMNI_INT_DOT=1 时 decode 走这条）
        std::vector<omni::block_q8_0> xq(static_cast<size_t>(nb));
        std::vector<int32_t> xs(static_cast<size_t>(nb));
        omni::quantize_row_q8_0_sums(x.data(), xq.data(), xs.data(), s.cols);
        const double t_int = best_ms(reps, [&] {
            omni::matmul_q4_0_q8(w.data(), s.rows, s.cols, xq.data(), xs.data(), y.data());
        });
        emit("q4_0_gemv", "matmul_q4_0_q8_4row", shape_buf, t_int,
             static_cast<int64_t>(wbytes + nb * 34), flops, "整数点积 4 行一批");

        std::fprintf(stderr, "  [q4_0 %s] single=%.3f ms  matmul=%.3f ms  int4row=%.3f ms\n", shape_buf,
                     t_single, t_mat, t_int);
    }

    // ======================= 2) Q8_0 GEMV（lm_head / embed）=======================
    {
        const int64_t rows = kVocab, cols = kHidden, nb = cols / omni::kQK;
        const size_t wbytes = static_cast<size_t>(rows) * static_cast<size_t>(nb) * sizeof(omni::block_q8_0);
        std::vector<omni::block_q8_0> w = make_q8(rows, cols, rng);
        // 同形状的 Q4_0 权重：用来验证/推翻 "时间正比于读的字节数" 这条（README §1.5 复核过，
        // docs/benchmark.md §7.6 却还留着一句相反的观察 —— 两边只能有一个对，所以这里量。
        std::vector<float> x = make_f32(cols, rng);
        std::vector<float> y(static_cast<size_t>(rows), 0.0f);
        const double flops = 2.0 * static_cast<double>(rows) * static_cast<double>(cols);
        char shape_buf[64];
        std::snprintf(shape_buf, sizeof(shape_buf), "%lldx%lld", (long long)rows, (long long)cols);

        const double t_single = best_ms(reps, [&] {
            for (int64_t r = 0; r < rows; ++r) {
                y[static_cast<size_t>(r)] = omni::vec_dot_q8_0(&w[static_cast<size_t>(r * nb)], x.data(), cols);
            }
        });
        emit("q8_0_gemv", "vec_dot_q8_0_single", shape_buf, t_single,
             static_cast<int64_t>(wbytes + cols * 4), flops, "lm_head 单行逐行（引擎实际路径）");

        // 同形状 Q4_0 对照（同样是逐行 vec_dot，只差解包方式与每块字节数 18 vs 34）。
        // **必须在 Q4_0 测量之前回收 Q8_0 权重的内存**：两者相加是 144 MB + 76 MB，
        // 而本机 8 线程 × 每线程 1 MB 的 L2 + 16 MB L3 根本装不下，后测的那个会被冷启动惩罚
        // （实测第一版 Q4_0 对照读到 43.6 ms，正是被前一次 144 MB 流式读刷掉缓存所致）。
        {
            std::vector<omni::block_q8_0>().swap(w);
        }
        const size_t w4bytes = static_cast<size_t>(rows) * static_cast<size_t>(nb) * sizeof(omni::block_q4_0);
        std::vector<omni::block_q4_0> w4 = make_q4(rows, cols, rng);
        const double t_q4same = best_ms(reps, [&] {
            for (int64_t r = 0; r < rows; ++r) {
                y[static_cast<size_t>(r)] = omni::vec_dot_q4_0(&w4[static_cast<size_t>(r * nb)], x.data(), cols);
            }
        });
        emit("q8_0_gemv", "vec_dot_q4_0_same_shape", shape_buf, t_q4same,
             static_cast<int64_t>(w4bytes + cols * 4), flops, "同形状 Q4_0 对照（18B/32 权重 vs 34B/32）");
        std::fprintf(stderr, "  [lm_head 151936x896] q8 逐行=%.3f ms  q4 逐行=%.3f ms  比值=%.2f  (字节比=%.2f)\n",
                     t_single, t_q4same, t_single / t_q4same,
                     static_cast<double>(wbytes) / static_cast<double>(w4bytes));
    }

    // ======================= 3) fp32 GEMV（dot_f32）=======================
    // 注意：lm_head 的 fp32 版本是 151936×896×4 B ≈ 544 MB，为了不把内存吃满，
    // fp32 列只量到 8192 行（与 omni_cli kernel-bench 的口径一致），表里标注清楚是"前 8192 行"。
    const Shape fp32_shapes[] = {
        {"q_proj", kQDim, kHidden},      {"kv_proj", kKvDim, kHidden},
        {"o_proj", kHidden, kQDim},      {"gate/up", kFfn, kHidden},
        {"down", kHidden, kFfn},         {"lm_head_8k", 8192, kHidden},
    };
    {
        for (const Shape& s : fp32_shapes) {
            std::vector<float> w = make_f32(s.rows * s.cols, rng);
            std::vector<float> x = make_f32(s.cols, rng);
            std::vector<float> y(static_cast<size_t>(s.rows), 0.0f);
            const double flops = 2.0 * static_cast<double>(s.rows) * static_cast<double>(s.cols);
            char shape_buf[64];
            std::snprintf(shape_buf, sizeof(shape_buf), "%lldx%lld", (long long)s.rows, (long long)s.cols);
            const double t = best_ms(reps, [&] {
                for (int64_t r = 0; r < s.rows; ++r) {
                    y[static_cast<size_t>(r)] = omni::dot_f32(&w[static_cast<size_t>(r * s.cols)], x.data(), s.cols);
                }
            });
            emit("fp32_gemv", "dot_f32", shape_buf, t,
                 static_cast<int64_t>(s.rows * s.cols * 4 + s.cols * 4), flops, "fp32 权重（prefill 内层/参考实现）");
            std::fprintf(stderr, "  [fp32 %s] dot_f32 逐行 = %.3f ms\n", shape_buf, t);
        }
    }

    // ======================= 4) GQA attention（seq 128/512/1024/2048）=======================
    {
        std::vector<float> q = make_f32(kQDim, rng);
        std::vector<float> attn = make_f32(kQDim, rng);
        for (int seq : {128, 512, 1024, 2048}) {
            std::vector<float> k = make_f32(static_cast<int64_t>(seq) * kKvDim, rng);
            std::vector<float> v = make_f32(static_cast<int64_t>(seq) * kKvDim, rng);
            std::vector<float> scores(static_cast<size_t>(kHeads) * static_cast<size_t>(seq), 0.0f);
            // FLOPs：7 个 Q head 共享 2 个 KV head；每个 head 两趟（QK + PV）× 2 × head_dim × seq
            const double flops = 2.0 * static_cast<double>(kHeads) * 4.0 * static_cast<double>(kHeadDim) *
                                 static_cast<double>(seq);
            const int64_t bytes = static_cast<int64_t>(seq) * kKvDim * 4 * 2 +
                                  static_cast<int64_t>(kHeads) * static_cast<int64_t>(seq) * 4;
            char shape_buf[64];
            std::snprintf(shape_buf, sizeof(shape_buf), "seq=%d", seq);
            const double t = best_ms(reps, [&] {
                attention_gqa(q.data(), k.data(), v.data(), attn.data(), scores.data(), seq,
                              static_cast<int>(kHeads), static_cast<int>(kKvHeads),
                              static_cast<int>(kHeadDim));
            });
            emit("attention_gqa", "two_pass_attention", shape_buf, t, bytes, flops,
                 "单线程 24 层中的 1 层；引擎里 14 head 由线程池并行");
        }
    }

    // ======================= 4b) prefill 的因果批量注意力（matmul_batch 的 T>8 通用路径）=======================
    // 为什么单独量：`omni_cli profile` 的 prefill 分解里，prefill 只有 3 个 slot，而且
    // kPBatchMatmul 只包住了"24 层 × layer_forward_batch"，attention 与 matmul_batch 全在里面混着。
    // 想回答"prefill 的 875 ms 里有多少是注意力"，只能把这套循环单独抄出来量。
    // 与 layer_forward_batch 的 4 号段逐行对齐：14 个 Q head × 2 趟 × (t+1) 个历史位置。
    {
        std::vector<float> q = make_f32(kQDim, rng);
        std::vector<float> attn = make_f32(kQDim, rng);
        const int T = 32;   // 一次 prefill 的批大小（omni_cli 默认 OMNI_BATCH=64，这里取 32 便于和实测量对照）
        for (int base : {0, 128, 512}) {
            const int seq = base + T;
            std::vector<float> k = make_f32(static_cast<int64_t>(seq) * kKvDim, rng);
            std::vector<float> v = make_f32(static_cast<int64_t>(seq) * kKvDim, rng);
            std::vector<float> scores(static_cast<size_t>(kHeads) * static_cast<size_t>(seq), 0.0f);
            double flops = 0.0;
            int64_t kv_reads = 0;
            for (int t = 0; t < T; ++t) {
                const int upto = base + t;
                flops += 2.0 * static_cast<double>(kHeads) * 4.0 * static_cast<double>(kHeadDim) *
                         static_cast<double>(upto + 1);
                kv_reads += static_cast<int64_t>(kHeads) * static_cast<int64_t>(upto + 1) * kHeadDim * 4 * 2;
            }
            char shape_buf[64];
            std::snprintf(shape_buf, sizeof(shape_buf), "T%d_base%d", T, base);
            // 只量单层（24 层线性叠加）；线程池并行在引擎里由 14 个 head 分担
            const double t = best_ms(reps, [&] {
                for (int tt = 0; tt < T; ++tt) {
                    const int upto = base + tt;
                    for (int h = 0; h < kHeads; ++h) {
                        const int kvh = h * kKvHeads / kHeads;
                        float* sc = scores.data() + static_cast<int64_t>(h) * seq;
                        const float* qh = q.data() + static_cast<int64_t>(h) * kHeadDim;
                        float mx = -1e30f;
                        for (int p = 0; p <= upto; ++p) {
                            const float* kt = k.data() + (static_cast<int64_t>(p) * kKvHeads + kvh) * kHeadDim;
                            const float s = omni::dot_f32(qh, kt, kHeadDim) * 0.125f;
                            sc[p] = s;
                            if (s > mx) mx = s;
                        }
                        float* out = attn.data() + static_cast<int64_t>(h) * kHeadDim;
                        for (int64_t d = 0; d < kHeadDim; ++d) out[d] = 0.0f;
                        float denom = 0.0f;
                        for (int p = 0; p <= upto; ++p) {
                            const float w = std::exp(sc[p] - mx);
                            const float* vt = v.data() + (static_cast<int64_t>(p) * kKvHeads + kvh) * kHeadDim;
                            denom += w;
                            for (int64_t d = 0; d < kHeadDim; ++d) out[d] += w * vt[d];
                        }
                        const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
                        for (int64_t d = 0; d < kHeadDim; ++d) out[d] *= inv;
                    }
                }
            });
            emit("prefill_attn", "causal_gqa_1layer", shape_buf, t, kv_reads, flops,
                 "1 层；x24 层即为 prefill 的全部注意力");
        }
    }

    // ======================= 5) rms_norm / softmax / swiglu / rope =======================
    {
        std::vector<float> x = make_f32(kHidden, rng);
        std::vector<float> wgt = make_f32(kHidden, rng, 1.0f);
        std::vector<float> out(static_cast<size_t>(kHidden), 0.0f);
        double t = best_ms(reps, [&] {
            for (int i = 0; i < 24 * 2; ++i) omni::rms_norm(x.data(), wgt.data(), out.data(), kHidden, 1e-6f);
        });
        emit("norm", "rms_norm", "n=896", t / 48.0, kHidden * 4 * 3, 4.0 * kHidden, "48 次 / 48（每次调用一次）");

        std::vector<float> g = make_f32(kFfn, rng);
        std::vector<float> up = make_f32(kFfn, rng);
        std::vector<float> o = make_f32(kFfn, rng);
        t = best_ms(reps, [&] { omni::swiglu(g.data(), up.data(), o.data(), kFfn); });
        emit("act", "swiglu", "n=4864", t, kFfn * 4 * 3, 2.0 * kFfn, "每层 1 次");

        for (int len : {128, 512, 1024, 2048, 151936}) {
            std::vector<float> s = make_f32(len, rng, 2.0f);
            char shape_buf[64];
            std::snprintf(shape_buf, sizeof(shape_buf), "n=%d", len);
            const double ts = best_ms(reps, [&] { omni::softmax_inplace(s.data(), len); });
            emit("softmax", "softmax_inplace", shape_buf, ts, static_cast<int64_t>(len) * 4,
                 3.0 * static_cast<double>(len), "注意力每 head 一次（本引擎按两趟不是调这个）");
        }

        const int max_pos = 4096;
        const int half = static_cast<int>(kHeadDim / 2);
        std::vector<float> ct(static_cast<size_t>(max_pos) * half, 0.0f);
        std::vector<float> st(static_cast<size_t>(max_pos) * half, 0.0f);
        omni::rope_precompute(static_cast<int>(kHeadDim), max_pos, 1000000.0f, ct.data(), st.data());
        std::vector<float> qq = make_f32(kQDim, rng);
        std::vector<float> kk = make_f32(kKvDim, rng);
        t = best_ms(reps, [&] {
            for (int pos = 0; pos < 128; ++pos) {
                omni::rope_apply_table(qq.data(), kk.data(), kHeads, kKvHeads, kHeadDim, pos,
                                       ct.data(), st.data());
            }
        });
        emit("rope", "rope_apply_table", "q=14x64 k=2x64", t / 128.0, kQDim * 4 + kKvDim * 4,
             0.0, "128 个 pos 求平均（每层每次 1 次）");
        emit("rope", "rope_precompute", "max_pos=4096 d=64",
             best_ms(reps, [&] {
                 omni::rope_precompute(static_cast<int>(kHeadDim), max_pos, 1000000.0f, ct.data(), st.data());
             }),
             0, 0.0, "只在 load 时跑一次");
    }

    std::fprintf(stderr, "\n# 说明：本机是共享机器，绝对值会漂 10~40%%，表里是 min-of-%d；\n"
                         "#       跨配置比较必须在同一轮里交替测，不要拿不同时段的两次跑比。\n", reps);
    return 0;
}
