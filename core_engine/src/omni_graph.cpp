// core_engine/src/omni_graph.cpp
#include "omni/omni_graph.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "omni/omni_ops.h"
#include "omni/omni_proc.h"

namespace omni {

// 诊断开关（OMNI_SWEEP）：只在排查"某族模型输出异常"时用，默认关闭（不设环境变量即 0）。
static int sweep_mode() {
    static const int m = []() {
        const char* s = std::getenv("OMNI_SWEEP");
        return s ? std::atoi(s) : 0;
    }();
    return m;
}
namespace {

constexpr int kAttnQ = 0, kAttnK = 1, kAttnV = 2, kAttnO = 3;
constexpr int kAttnNorm = 4, kFfnNorm = 5, kFfnGate = 6, kFfnUp = 7, kFfnDown = 8;
constexpr int kLayerTensors = 9;
constexpr int kBiasQ = 0, kBiasK = 1, kBiasV = 2;
constexpr int kLayerBiases = 3;

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

// 从一份已经算好的 logits 里取 top-k：按 (-值, 下标) 降序，并列取最小下标。
// 只在 GPU 混合路径上用到（那条路径本来就产出整份 logits）；
// 纯 CPU 走 matmul_topk 的分块路径，不物化整行。
void topk_scan_logits(const float* v, int n, int k, float* out_val, int32_t* out_idx) {
    if (k > 64) k = 64;
    int have = 0;
    for (int i = 0; i < n; ++i) {
        int pos = have;
        while (pos > 0) {
            const bool better = (v[i] > out_val[pos - 1]) ||
                                (v[i] == out_val[pos - 1] && i < out_idx[pos - 1]);
            if (!better) break;
            if (pos < k) {
                out_val[pos] = out_val[pos - 1];
                out_idx[pos] = out_idx[pos - 1];
            }
            --pos;
        }
        if (pos < k) {
            out_val[pos] = v[i];
            out_idx[pos] = i;
            if (have < k) ++have;
        }
    }
    for (int i = have; i < k; ++i) {
        out_val[i] = 0.0f;
        out_idx[i] = -1;
    }
}

}  // namespace

bool Qwen2Runner::load(const std::string& path, int n_threads, int max_tokens,
                       std::string* err) {
    // 进程级测量基线：RSS 用来验证 mmap 没有把权重 copy 成两份，
    // 缺页基线用来验证 madvise(MADV_WILLNEED) 的预取效果（均在 Linux/Android 上有效）
    stats_.rss_before_kb = proc_rss_kb();
    minflt_at_prefill_ = proc_minflt();
    if (!file_.open(path, err)) return false;
    const OmniHeader& h = file_.header();
    n_layer_ = static_cast<int>(h.n_layer);
    n_head_ = static_cast<int>(h.n_head);
    n_kv_head_ = static_cast<int>(h.n_kv_head);
    head_dim_ = static_cast<int>(h.head_dim);
    hidden_ = static_cast<int>(h.hidden);
    vocab_size_ = static_cast<int>(h.vocab_size);
    rope_theta_ = h.rope_theta;
    max_tokens_ = max_tokens;

    // RMSNorm eps 从 META 读（不同家族不同）。解析失败就保持 1e-6，绝不因为
    // 一个字段缺失让已经能跑的模型变差。
    {
        const std::string& meta = file_.meta_json();
        const size_t p = meta.find("\"rms_eps\":");
        if (p != std::string::npos) {
            const char* s = meta.c_str() + p + 10;
            char* end = nullptr;
            const double v = std::strtod(s, &end);
            if (end != s && v > 0.0) rms_eps_ = static_cast<float>(v);
        }
    }

    // 向量内核自检：NEON/AVX2 在本机是否算出正确的值（对不上就退回标量）
    {
        std::string simd_detail;
        const bool simd_ok = omni_simd_selfcheck(&simd_detail);
        // 诊断信息走 stderr：stdout 留给数据（logits / IDS），脚本解析才不会被污染
        if (verbose_) std::fprintf(stderr, "[omni] %s\n", simd_detail.c_str());
        (void)simd_ok;
    }

    pool_ = std::make_unique<ThreadPool>(n_threads, true);   // 注意：这里会绑定大核
    kv_.init(n_layer_, n_kv_head_, head_dim_, max_tokens_);

    if (!ensure_tensor("tok_embeddings.weight", &emb_, err)) return false;
    if (!ensure_tensor("output_norm.weight", &out_norm_, err)) return false;
    // tied embedding：没有独立 output.weight 时复用 embedding
    if (!ensure_tensor("output.weight", &out_w_, err)) {
        if (err) err->clear();
        out_w_ = emb_;
    }

    layer_w_.assign(static_cast<size_t>(n_layer_) * kLayerTensors, TensorView{});
    static const char* kNames[kLayerTensors] = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_o.weight",
        "attn_norm.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight",
        "ffn_down.weight",
    };
    for (int l = 0; l < n_layer_; ++l) {
        for (int t = 0; t < kLayerTensors; ++t) {
            const std::string name = "blk." + std::to_string(l) + "." + kNames[t];
            TensorView& slot = layer_w_[static_cast<size_t>(l) * kLayerTensors + t];
            if (!ensure_tensor(name.c_str(), &slot, err)) return false;
        }
    }

    // bias 是可选的：Qwen2 的 q/k/v 有 bias，Llama 没有。
    // 缺了它不会崩，但注意力会整体偏移 —— 表现是"输出像另一种语言"，非常难查。
    layer_b_.assign(static_cast<size_t>(n_layer_) * kLayerBiases, TensorView{});
    static const char* kBiasNames[kLayerBiases] = {"attn_q.bias", "attn_k.bias", "attn_v.bias"};
    for (int l = 0; l < n_layer_; ++l) {
        for (int t = 0; t < kLayerBiases; ++t) {
            const std::string name = "blk." + std::to_string(l) + "." + kBiasNames[t];
            const TensorView* found = file_.find(name);
            if (found) layer_b_[static_cast<size_t>(l) * kLayerBiases + t] = *found;
        }
    }
    ffn_dim_ = static_cast<int>(layer_w_[kFfnGate].n_elem / static_cast<uint64_t>(hidden_));

    // 一次性分配激活缓冲（注意别和上面 OmniHeader& h 重名 —— 交叉编译时踩过）
    const size_t n_hidden = static_cast<size_t>(hidden_);
    const size_t n_q = static_cast<size_t>(n_head_) * head_dim_;
    const size_t n_kv = static_cast<size_t>(n_kv_head_) * head_dim_;
    const size_t n_ffn = static_cast<size_t>(ffn_dim_);
    auto mk = [](size_t n) { return std::unique_ptr<float[]>(new float[n]); };
    buffers_.push_back(mk(n_hidden)); x_ = buffers_.back().get();
    buffers_.push_back(mk(n_hidden)); xn_ = buffers_.back().get();
    buffers_.push_back(mk(n_q)); q_ = buffers_.back().get();
    buffers_.push_back(mk(n_kv)); k_ = buffers_.back().get();
    buffers_.push_back(mk(n_kv)); v_ = buffers_.back().get();
    buffers_.push_back(mk(n_q)); attn_ = buffers_.back().get();
    buffers_.push_back(mk(n_hidden)); proj_ = buffers_.back().get();
    buffers_.push_back(mk(n_ffn)); gate_ = buffers_.back().get();
    buffers_.push_back(mk(n_ffn)); up_ = buffers_.back().get();
    buffers_.push_back(mk(n_hidden)); ffn_ = buffers_.back().get();
    buffers_.push_back(mk(static_cast<size_t>(vocab_size_))); logits_ = buffers_.back().get();
    // 每个 head 独占一段 scores，避免 head 并行时踩同一块缓冲（数据竞争）
    buffers_.push_back(mk(static_cast<size_t>(max_tokens_) * static_cast<size_t>(n_head_)));
    scores_ = buffers_.back().get();

    // 批量 prefill 用的大缓冲：按 kBatchAlloc 一次性预留（set_batch_cap 只在这个范围内调）
    if (batch_cap_ > kBatchAlloc) batch_cap_ = kBatchAlloc;
    const size_t cap = static_cast<size_t>(kBatchAlloc);
    bx_.resize(cap * n_hidden);
    bxn_.resize(cap * n_hidden);
    bq_.resize(cap * n_q);
    bk_.resize(cap * n_kv);
    bv_.resize(cap * n_kv);
    battn_.resize(cap * n_q);
    bproj_.resize(cap * n_hidden);
    bg_.resize(cap * n_ffn);
    bu_.resize(cap * n_ffn);
    bffn_.resize(cap * n_hidden);
    // load 结束时的 RSS：与 rss_before_kb 的差值应 ≈ 模型文件大小（mmap 只记账、不复制）
    stats_.rss_after_kb = proc_rss_kb();
    return true;
}

void Qwen2Runner::layer_forward_batch(int layer, int base_pos, int T) {
    const int64_t H = hidden_;
    const int64_t Q = static_cast<int64_t>(n_head_) * head_dim_;
    const int64_t KV = static_cast<int64_t>(n_kv_head_) * head_dim_;
    const int64_t F = ffn_dim_;
    TensorView* L = &layer_w_[static_cast<size_t>(layer) * kLayerTensors];

    const TensorView* bq = &layer_b_[static_cast<size_t>(layer) * kLayerBiases + kBiasQ];
    const TensorView* bk = &layer_b_[static_cast<size_t>(layer) * kLayerBiases + kBiasK];
    const TensorView* bv = &layer_b_[static_cast<size_t>(layer) * kLayerBiases + kBiasV];

    // 1. 逐 token 的 RMSNorm（可批量，但这里 H 小、占比低，先保持简单）
    for (int t = 0; t < T; ++t) {
        rms_norm(bx_.data() + t * H, static_cast<const float*>(L[kAttnNorm].data),
                 bxn_.data() + t * H, H, rms_eps_);
    }

    // 2. QKV 投影：一次读权重，服务 T 个 token
    //
    // v0.11.0-dev.31: T==1 时改走 matmul_group（与 layer_forward 一致）。
    //
    // 为什么：§9.32 实测 prefill(T=1) 比 decode(1) 慢 27.1%（134.70 vs 105.99 ms），
    // 且差值在 prefix=32/128/512 下稳定（+23.4% / +14.6% / +18.4%），
    // 说明与 attention 无关，是每层固定开销 × 24 层。
    //
    // 排除了两个猜测（都有实测）：
    //   线程池派发   0.00-0.10 µs/次 × 168 次 = 最坏 0.017 ms   —— 不是
    //   QKV 重复量化 1.6 µs × 3 × 24 = 0.115 ms              —— 不是
    //
    // 剩下的是 kernel 选择：这里是 3 次独立 matmul_batch（896/128/128 行），
    // 而 layer_forward 用 matmul_group 把三块按张量分组、1152 行一次派发。
    // k/v 只有 128 行，4 线程下每线程 32 行，摊不薄启动开销。
    //
    // 数值语义：两条路径都按行输出、行内串行累加，结果逐位相同
    // （test_kernel_correctness / test_prefill_parity 会验证）。
#if defined(OMNI_NO_T1_GROUP)
    const bool t1_group = false;   // A/B 对照：强制回到旧路径
#else
    const bool t1_group = true;
#endif
    if (T == 1 && t1_group) {
        const TensorView* ws[3] = {&L[kAttnQ], &L[kAttnK], &L[kAttnV]};
        const int64_t rows[3] = {Q, KV, KV};
        float* ys[3] = {bq_.data(), bk_.data(), bv_.data()};
        matmul_group(ws, rows, 3, bxn_.data(), ys, H);
    } else {
        matmul_batch(L[kAttnQ], bxn_.data(), bq_.data(), T, Q, H);
        matmul_batch(L[kAttnK], bxn_.data(), bk_.data(), T, KV, H);
        matmul_batch(L[kAttnV], bxn_.data(), bv_.data(), T, KV, H);
    }

    // 3. bias + RoPE + 写 KV
    for (int t = 0; t < T; ++t) {
        float* q = bq_.data() + t * Q;
        float* k = bk_.data() + t * KV;
        float* v = bv_.data() + t * KV;
        if (bq->data) vec_add(q, static_cast<const float*>(bq->data), Q);
        if (bk->data) vec_add(k, static_cast<const float*>(bk->data), KV);
        if (bv->data) vec_add(v, static_cast<const float*>(bv->data), KV);
        rope_apply(q, k, n_head_, n_kv_head_, head_dim_, base_pos + t, rope_theta_);
        kv_.write(layer, base_pos + t, k, v);
    }

    // 4. 因果注意力：第 t 个 token 只能看 0..base_pos+t
    const float scale = (sweep_mode() == 3) ? (1.0f / std::sqrt(static_cast<float>(hidden_))) : (1.0f / std::sqrt(static_cast<float>(head_dim_)));
    float* attn = battn_.data();
    for (int t = 0; t < T; ++t) {
        const int upto = base_pos + t;

        for (int h = 0; h < n_head_; ++h) {
            const int kvh = (n_kv_head_ > 0) ? (h * n_kv_head_ / n_head_) : 0;
            float* sc = scores_ + static_cast<size_t>(h) * static_cast<size_t>(max_tokens_);
            const float* qh = bq_.data() + t * Q + static_cast<int64_t>(h) * head_dim_;
            float mx = -1e30f;
            for (int p = 0; p <= upto; ++p) {
                const float* kt = kv_.k_ptr(layer, p) + static_cast<size_t>(kvh) * head_dim_;
                const float s = dot_f32(qh, kt, head_dim_) * scale;
                sc[p] = s;
                if (s > mx) mx = s;
            }
            float* out = attn + t * Q + static_cast<int64_t>(h) * head_dim_;
            for (int64_t d = 0; d < head_dim_; ++d) out[d] = 0.0f;
            float denom = 0.0f;
            for (int p = 0; p <= upto; ++p) {
                const float w = std::exp(sc[p] - mx);
                sc[p] = w;
                denom += w;
                const float* vt = kv_.v_ptr(layer, p) + static_cast<size_t>(kvh) * head_dim_;
                for (int64_t d = 0; d < head_dim_; ++d) out[d] += w * vt[d];
            }
            const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
            for (int64_t d = 0; d < head_dim_; ++d) out[d] *= inv;

        }
    }

    // 5. 输出投影 + 残差
    matmul_batch(L[kAttnO], attn, bproj_.data(), T, H, Q);
    for (int t = 0; t < T; ++t) vec_add(bx_.data() + t * H, bproj_.data() + t * H, H);

    // 6. FFN
    for (int t = 0; t < T; ++t) {
        rms_norm(bx_.data() + t * H, static_cast<const float*>(L[kFfnNorm].data),
                 bxn_.data() + t * H, H, rms_eps_);
    }
    // gate/up 同理：T==1 时合成一次派发（4864 行 ×2 = 9728 行一次，而非两次）
    if (T == 1 && t1_group) {
        const TensorView* ws[2] = {&L[kFfnGate], &L[kFfnUp]};
        const int64_t rows[2] = {F, F};
        float* ys[2] = {bg_.data(), bu_.data()};
        matmul_group(ws, rows, 2, bxn_.data(), ys, H);
    } else {
        matmul_batch(L[kFfnGate], bxn_.data(), bg_.data(), T, F, H);
        matmul_batch(L[kFfnUp], bxn_.data(), bu_.data(), T, F, H);
    }
    for (int t = 0; t < T; ++t) swiglu(bg_.data() + t * F, bu_.data() + t * F, bg_.data() + t * F, F);
    matmul_batch(L[kFfnDown], bg_.data(), bffn_.data(), T, H, F);
    for (int t = 0; t < T; ++t) vec_add(bx_.data() + t * H, bffn_.data() + t * H, H);
}

bool Qwen2Runner::enable_gpu(AccelBackend* backend, std::string* err) {
    if (!backend) {
        if (err) *err = "backend 为空";
        return false;
    }
    // 这里不再要求 zero-copy：Adreno 等驱动不支持 external memory host 时，
    // backend 会自动退成"权重一次性上传"，GPU 仍然能用（只是多 350MB 显存）。
    if (!backend->info().zero_copy_capable && verbose_) {
        std::fprintf(stderr, "[omni] 本设备不支持零拷贝导入，权重将一次性上传到显存（+%.0f MB）\n",
                     static_cast<double>(out_w_.nbytes) / 1e6);
    }
    hybrid_ = std::make_unique<HybridExecutor>(pool_.get(), backend, 0.75);
    // 统一走 HybridExecutor::bind（不要在这里直接调 backend->import_weights：
    // 两条路径各自演化就会像 bind 那样漏掉出参，而且单测覆盖不到）
    const size_t bytes = out_w_.nbytes;
    int handle = -1;
    std::string why;
    if (!hybrid_->bind(out_w_.data, bytes, &handle, &why)) {
        if (err) *err = "导入输出层权重失败：" + why;
        hybrid_.reset();
        return false;
    }
    out_w_handle_ = handle;
    return true;
}

bool Qwen2Runner::ensure_tensor(const char* name, TensorView* out, std::string* err) {
    const TensorView* t = file_.find(name);
    if (!t) {
        if (err) *err = std::string("缺少张量: ") + name;
        return false;
    }
    *out = *t;
    return true;
}

// 把一行量化权重解成 float（供批量 matmul 复用：一次解包，服务 T 个 token）
static void dequant_row_into(const TensorView& w, int64_t row, int64_t cols, float* out) {
    switch (w.dtype) {
        case DType::Q4_0: {
            const auto* p = static_cast<const block_q4_0*>(w.data) + row * (cols / kQK);
            dequantize_row_q4_0(p, out, cols);
            break;
        }
        case DType::Q8_0: {
            const auto* p = static_cast<const block_q8_0*>(w.data) + row * (cols / kQK);
            dequantize_row_q8_0(p, out, cols);
            break;
        }
        case DType::F16: {
            const auto* p = static_cast<const uint16_t*>(w.data) + row * cols;
            for (int64_t i = 0; i < cols; ++i) out[i] = fp16_to_fp32(p[i]);
            break;
        }
        default: {
            const auto* p = static_cast<const float*>(w.data) + row * cols;
            std::memcpy(out, p, sizeof(float) * static_cast<size_t>(cols));
            break;
        }
    }
}

#if defined(__AVX2__)
// Q4_0 的"多 token 融合"kernel：每个权重 block 只解包一次，立刻服务 T 个 token，
// 中间不落 rowbuf。相比"先 dequantize_row 再 dot_f32"，省掉了每行 896 个 float 的写+读。
// 并行粒度仍然是行（行之间无依赖），线程内一次处理 4 行以摊销循环开销。
// 【指针约定 —— 改这个函数前必须先读这段】
// 这个函数用 **绝对行号**：内部按 `w + (row_offset + r) * nb` 取权重，
// 所以调用方必须传 **张量起始指针**（wbase），而不是 `wbase + begin*nb`。
//
// 紧挨着的 matmul_batch_q4_int_avx2 恰好相反：它内部按 `w + r * nb` 取，
// 所以调用方要传已经偏移过的 `wbase + begin*nb`。
//
// 两个相邻 kernel 用相反的约定，是个容易踩的坑（曾经差点把 int8 路径写成
// 双重偏移，症状会是"开了 OMNI_INT_DOT 输出变成乱码、但不开时一切正常"）。
// 这里把两种约定都写死在注释里，改动任一调用点时请一并核对。
static void matmul_batch_q4_avx2(const block_q4_0* w, int64_t row_offset, int64_t n_rows,
                                 int64_t rows_global, int64_t cols,
                                 const float* X, float* Y, int64_t T) {
    const int64_t nb = cols / kQK;
    const __m256i mask = _mm256_set1_epi16(0x0F);
    const __m256i eight = _mm256_set1_epi32(8);

    auto widen = [](__m256i v, int half) {
        __m128i part = half == 0 ? _mm256_castsi256_si128(v) : _mm256_extracti128_si256(v, 1);
        return _mm256_cvtepi16_epi32(part);
    };
    auto horadd = [](__m256 v) {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        lo = _mm_add_ps(lo, hi);
        lo = _mm_hadd_ps(lo, lo);
        lo = _mm_hadd_ps(lo, lo);
        return _mm_cvtss_f32(lo);
    };

    for (int64_t r = 0; r < n_rows; ++r) {
        const int64_t global_r = row_offset + r;
        const block_q4_0* wp = w + global_r * nb;
        __m256 acc[8];
        for (int t = 0; t < T; ++t) acc[t] = _mm256_setzero_ps();

        for (int64_t i = 0; i < nb; ++i) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp[i].qs));
            const __m256i bytes = _mm256_cvtepu8_epi16(raw);
            const __m256i lo16 = _mm256_and_si256(bytes, mask);
            const __m256i hi16 = _mm256_srli_epi16(bytes, 4);
            const __m256 w0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(widen(lo16, 0), eight));
            const __m256 w1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(widen(lo16, 1), eight));
            const __m256 w2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(widen(hi16, 0), eight));
            const __m256 w3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(widen(hi16, 1), eight));
            const __m256 dv = _mm256_set1_ps(fp16_to_fp32(wp[i].d));

            for (int64_t t = 0; t < T; ++t) {
                const float* xb = X + t * cols + i * kQK;
                __m256 s = _mm256_mul_ps(w0, _mm256_loadu_ps(xb));
                s = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), s);
                s = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), s);
                s = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), s);
                acc[t] = _mm256_fmadd_ps(s, dv, acc[t]);
            }
        }
        for (int64_t t = 0; t < T; ++t) Y[t * rows_global + global_r] = horadd(acc[t]);
    }
}
#endif

// ---------------------------------------------------------------------------
// 整数版的多 token 融合 kernel。
//
// 与浮点版的区别只有一处，但很关键：权重不再"解包成 float"，而是保持 0..15 的
// u8；x 侧是 Q8_0 的 int8。两者一个 maddubs 就是 16 个 MAC，比浮点版的
// （解包 → cvtepi32_ps → fmadd）×4 少了三分之二的指令。
// 每个 block 仍然只 load 一次权重，服务 T 个 token。
// ---------------------------------------------------------------------------
#if defined(__AVX2__)
static inline float omni_hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

// 【指针约定】与上面的 matmul_batch_q4_avx2 **相反**：本函数内部按 `w + r * nb` 取权重，
// 即把传进来的 w 当作"本次要算的第一行"。所以调用方必须传 `wbase + begin * nb`。
// 行号只用于写回 Y（`row_offset + r`）。改动时请与上面的注释一起核对。
static void matmul_batch_q4_int_avx2(const block_q4_0* w, int64_t row_offset, int64_t n_rows,
                                     int64_t rows_global, int64_t cols,
                                     const block_q8_0* XQ, const int32_t* XS,
                                     float* Y, int64_t T) {
    const int64_t nb = cols / kQK;
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);

    for (int64_t r = 0; r < n_rows; ++r) {
        const block_q4_0* wp = w + r * nb;
        __m256 acc[8];
        float corr[8];
        for (int t = 0; t < T; ++t) {
            acc[t] = _mm256_setzero_ps();
            corr[t] = 0.0f;
        }
        for (int64_t i = 0; i < nb; ++i) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp[i].qs));
            const __m128i lo = _mm_and_si128(raw, mask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
            const __m256i a = _mm256_set_m128i(hi, lo);
            const float dw = fp16_to_fp32(wp[i].d);
            for (int t = 0; t < T; ++t) {
                const block_q8_0* xb = XQ + t * nb + i;
                const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb->qs));
                const __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), ones);
                const float dwx = dw * fp16_to_fp32(xb->d);
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(dwx), acc[t]);
                corr[t] -= 8.0f * dwx * static_cast<float>(XS[t * nb + i]);
            }
        }
        for (int t = 0; t < T; ++t) {
            Y[t * rows_global + row_offset + r] = omni_hsum256(acc[t]) + corr[t];
        }
    }
}
#else
// 没有 AVX2 的机器（ARM 走这条）：不融合，逐行逐 token 调整数点积。
// 比浮点通用路径仍然快，因为省掉了 dequantize_row 的写+读。
static void matmul_batch_q4_int_generic(const block_q4_0* w, int64_t row_offset, int64_t n_rows,
                                       int64_t rows_global, int64_t cols,
                                       const block_q8_0* XQ, const int32_t* XS,
                                       float* Y, int64_t T) {
    const int64_t nb = cols / kQK;
    for (int64_t r = 0; r < n_rows; ++r) {
        const block_q4_0* wp = w + r * nb;
        for (int64_t t = 0; t < T; ++t) {
            Y[t * rows_global + row_offset + r] =
                vec_dot_q4_0_q8_0(wp, XQ + t * nb, XS + t * nb, cols);
        }
    }
}
#endif

void Qwen2Runner::matmul_batch(const TensorView& w, const float* X, float* Y,
                               int64_t T, int64_t rows, int64_t cols) const {
    // 计数口径（docs/ci-gates.md 原则 3）：T==1 时"批"和"逐行"本来就是同一件事，
    // 不计；T>=2 时三条路径分别记：整数批路径 / AVX2 融合路径 = batch，
    // 落到最后的通用实现 = serial（它内部是逐行 dequant + dot）。
    // 成员是 mutable，才能在 const 方法里累加。
    if (T >= 2) {
        if (w.dtype == DType::Q4_0 && T <= 8 && int_dot_enabled() && (cols % kQK) == 0) {
            ++stats_.batch_gemv_calls;
        } else if (w.dtype == DType::Q4_0 && T <= 8) {
#if defined(__AVX2__)
            ++stats_.batch_gemv_calls;
#else
            ++stats_.serial_gemv_calls;
#endif
        } else {
            ++stats_.serial_gemv_calls;
        }
    }

    // ---- 整数路径优先（prefill 也吃这条）----
    if (w.dtype == DType::Q4_0 && T <= 8 && int_dot_enabled() && (cols % kQK) == 0) {
        const int64_t nb = cols / kQK;
        static thread_local std::vector<block_q8_0> t_q8;
        static thread_local std::vector<int32_t> t_qsum;
        if (static_cast<int64_t>(t_q8.size()) < T * nb) {
            t_q8.resize(static_cast<size_t>(T * nb));
            t_qsum.resize(static_cast<size_t>(T * nb));
        }
        for (int64_t t = 0; t < T; ++t) {
            quantize_row_q8_0_sums(X + t * cols, t_q8.data() + t * nb,
                                   t_qsum.data() + t * nb, cols);
        }
        const block_q8_0* XQ = t_q8.data();
        const int32_t* XS = t_qsum.data();
        const block_q4_0* wbase = static_cast<const block_q4_0*>(w.data);
        pool_->parallel_for(rows, [wbase, nb, rows, cols, XQ, XS, Y, T](int64_t begin, int64_t end) {
#if defined(__AVX2__)
            matmul_batch_q4_int_avx2(wbase + begin * nb, begin, end - begin, rows, cols,
                                     XQ, XS, Y, T);
#else
            matmul_batch_q4_int_generic(wbase + begin * nb, begin, end - begin, rows, cols,
                                        XQ, XS, Y, T);
#endif
        });
        return;
    }
#if defined(__AVX2__)
    // 融合路径只处理"T<=8 且权重是 Q4_0"的常见情形；其它情况走通用实现（正确性优先）
    if (w.dtype == DType::Q4_0 && T <= 8) {
        const block_q4_0* wbase = static_cast<const block_q4_0*>(w.data);
        pool_->parallel_for(rows, [wbase, rows, cols, X, Y, T](int64_t begin, int64_t end) {
            matmul_batch_q4_avx2(wbase, begin, end - begin, rows, cols, X, Y, T);
        });
        return;
    }
#endif
    const TensorView* wt = &w;
    pool_->parallel_for(rows, [wt, X, Y, T, rows, cols](int64_t begin, int64_t end) {
        // 每个线程一段行，段内复用同一块 rowbuf（只解包一次权重）
        static thread_local std::vector<float> rowbuf;
        if (rowbuf.size()<static_cast<size_t>(cols)) rowbuf.resize(static_cast<size_t>(cols));
        for (int64_t r = begin; r < end; ++r) {
            dequant_row_into(*wt, r, cols, rowbuf.data());
            for (int64_t t = 0; t < T; ++t) {
                Y[t * rows + r] = dot_f32(rowbuf.data(), X + t * cols, cols);
            }
        }
    });
}

float Qwen2Runner::dot_row(const TensorView& w, int64_t row, int64_t cols,
                           const float* x) const {
    switch (w.dtype) {
        case DType::Q4_0: {
            const auto* p = static_cast<const block_q4_0*>(w.data) + row * (cols / kQK);
            return vec_dot_q4_0(p, x, cols);
        }
        case DType::Q8_0: {
            const auto* p = static_cast<const block_q8_0*>(w.data) + row * (cols / kQK);
            return vec_dot_q8_0(p, x, cols);
        }
        case DType::F16: {
            const auto* p = static_cast<const uint16_t*>(w.data) + row * cols;
            float acc = 0.0f;
            for (int64_t i = 0; i < cols; ++i) acc += fp16_to_fp32(p[i]) * x[i];
            return acc;
        }
        case DType::F32:
        default: {
            const auto* p = static_cast<const float*>(w.data) + row * cols;
            return dot_f32(p, x, cols);
        }
    }
}

void Qwen2Runner::matmul(const TensorView& w, const float* x, float* y,
                         int64_t rows, int64_t cols) const {
    // 行间并行；每行内部串行 → 结果确定（同输入同输出，跨平台可复现）
    float* out = y;
    const TensorView* wt = &w;
    const float* xt = x;
    const int64_t nb = cols / kQK;
    static thread_local std::vector<block_q8_0> t_q8;
    static thread_local std::vector<int32_t> t_qsum;
    const bool use_int = int_dot_enabled() && nb > 0 && (cols % kQK) == 0 &&
                         w.dtype == DType::Q4_0;
    if (use_int) {
        if (static_cast<int64_t>(t_q8.size()) < nb) {
            t_q8.resize(static_cast<size_t>(nb));
            t_qsum.resize(static_cast<size_t>(nb));
        }
        quantize_row_q8_0_sums(xt, t_q8.data(), t_qsum.data(), cols);
        // 注意：t_q8 是 thread_local，工作线程里那份是空的 ——
        // 必须把本线程算好的指针捕获进 lambda，不能让子线程自己去取。
        const block_q8_0* xq = t_q8.data();
        const int32_t* xs = t_qsum.data();
        const block_q4_0* wbase = static_cast<const block_q4_0*>(wt->data);
        pool_->parallel_for(rows, [wbase, xq, xs, out, cols, nb](int64_t begin, int64_t end) {
            matmul_q4_0_q8(wbase + begin * nb, end - begin, cols, xq, xs, out + begin);
        });
        return;
    }
    pool_->parallel_for(rows, [this, wt, xt, out, cols](int64_t begin, int64_t end) {
        for (int64_t r = begin; r < end; ++r) out[r] = dot_row(*wt, r, cols, xt);
    });
}

void Qwen2Runner::matmul_group(const TensorView* const* ws, const int64_t* rows_each, int n,
                               const float* x, float* const* ys, int64_t cols) const {
    int64_t total = 0;
    for (int i = 0; i < n; ++i) total += rows_each[i];

    // ---- 整数激活路径（decode 每 token 都走这里）----
    // 一次量化、全部输出行共享：q/k/v 三块 + gate/up 两块各自是一次 matmul_group，
    // 所以每个 token 只量化 2 次（hidden 一份给 qkv，一份给 ffn）。
    const int64_t nb = cols / kQK;
    static thread_local std::vector<block_q8_0> t_q8;
    static thread_local std::vector<int32_t> t_qsum;
    const bool use_int = int_dot_enabled() && nb > 0 && (cols % kQK) == 0;
    const block_q8_0* xq = nullptr;
    const int32_t* xs = nullptr;
    if (use_int) {
        if (static_cast<int64_t>(t_q8.size()) < nb) {
            t_q8.resize(static_cast<size_t>(nb));
            t_qsum.resize(static_cast<size_t>(nb));
        }
        quantize_row_q8_0_sums(x, t_q8.data(), t_qsum.data(), cols);
        xq = t_q8.data();
        xs = t_qsum.data();
    }

    // 分发粒度：4 行一组。
    //
    // 为什么不是 1 行：整数 4 行 kernel 把 xq 的 32 字节 load 和 d 的转换摊给 4 个输出行，
    // 单行版本在这台机器上反而比浮点慢（实测 0.87 vs 0.71 ms / 4864×896）——
    // 单行时每块两次 fp16→f32 的转换占了三分之一的时间。
    //
    // 【注意：上面这条理由的"大头"已经不成立了】
    // 那两次 fp16→f32 在 v0.11.0-dev.9 已换成 65536 项查表（见 omni_ops.cpp 的 fp16_scale，
    // 实测内核 -15%~-24%）。所以必须重新标定 —— 已经标过：
    //   tools/probe_batchrows.cpp，查表版内核，4864×896
    //     1 行 0.709 ms / 2 行 0.732 / 4 行 0.663 / 8 行 0.640 / 16 行 0.657 / 32 行 0.648
    //   8 行只比 4 行快 3.5%~4%，不构成改动理由。
    // 结论：**仍然维持 4 行**。但别再用"fp16 转换占三分之一"来论证，
    // 那个数字属于查表之前，现在是错的。
    //
    // 为什么按张量边界切：q/k/v 的 4 行组刚好不会跨张量（896/128/128 都是 4 的倍数），
    // 但这属于"格式巧合"，不能当契约用。所以这里显式按张量剩余行数截断，
    // 截不齐的尾巴退回单行 —— 换一个 head_dim 不是 4 倍数的模型也不会算错。
    pool_->parallel_for(total, [&](int64_t begin, int64_t end) {
        int64_t r = begin;
        while (r < end) {
            int which = 0;
            int64_t base = 0;
            for (int i = 0; i < n; ++i) {
                if (r < base + rows_each[i]) break;
                base += rows_each[i];
                ++which;
            }
            const int64_t rr = r - base;
            const int64_t avail = std::min(end - r, rows_each[which] - rr);
            const bool is_q4 = ws[which]->dtype == DType::Q4_0;
            if (use_int && is_q4 && avail >= 4) {
                const int64_t groups = avail / 4;
                matmul_q4_0_q8(static_cast<const block_q4_0*>(ws[which]->data) + rr * nb,
                               groups * 4, cols, xq, xs, ys[which] + rr);
                r += groups * 4;
            } else if (use_int && is_q4) {
                const auto* p = static_cast<const block_q4_0*>(ws[which]->data) + rr * nb;
                ys[which][rr] = vec_dot_q4_0_q8_0(p, xq, xs, cols);
                r += 1;
            } else {
                ys[which][rr] = dot_row(*ws[which], rr, cols, x);
                r += 1;
            }
        }
    });
}

void Qwen2Runner::layer_forward(int layer, int pos) {
    TensorView* L = &layer_w_[static_cast<size_t>(layer) * kLayerTensors];
    // 诊断开关（OMNI_SWEEP），与 omni_ops.cpp 里的同名开关配套。默认关闭（不设环境变量即 0），
    // 关着时下面的分支全部退回原表达式，走的是同一条路径：
    //   2 = eps 固定 1e-6   3 = attn scale 用 1/sqrt(hidden)   4 = gate/up 互换
    //   6 = 位置从 1 开始
    const int g_mode = sweep_mode();

    const float eps_use = (g_mode == 2) ? 1e-6f : rms_eps_;
    const int pos_use = (g_mode == 6) ? (pos + 1) : pos;

    // ---- 1. Attention 前 norm
    rms_norm(x_, static_cast<const float*>(L[kAttnNorm].data), xn_, hidden_, eps_use);

    // ---- 2. QKV 投影（+ 可选 bias）：三次 GEMV 合成一次并行派发
    {
        const TensorView* ws[3] = {&L[kAttnQ], &L[kAttnK], &L[kAttnV]};
        const int64_t rows[3] = {n_head_ * head_dim_, n_kv_head_ * head_dim_,
                                 n_kv_head_ * head_dim_};
        float* ys[3] = {q_, k_, v_};
        matmul_group(ws, rows, 3, xn_, ys, hidden_);
    }
    {
        const TensorView* bq = &layer_b_[static_cast<size_t>(layer) * kLayerBiases + kBiasQ];
        const TensorView* bk = &layer_b_[static_cast<size_t>(layer) * kLayerBiases + kBiasK];
        const TensorView* bv = &layer_b_[static_cast<size_t>(layer) * kLayerBiases + kBiasV];
        if (bq->data) vec_add(q_, static_cast<const float*>(bq->data), bq->n_elem);
        if (bk->data) vec_add(k_, static_cast<const float*>(bk->data), bk->n_elem);
        if (bv->data) vec_add(v_, static_cast<const float*>(bv->data), bv->n_elem);
    }

    // ---- 3. RoPE（位置编码必须在写 KV 之前）
    rope_apply(q_, k_, n_head_, n_kv_head_, head_dim_, pos_use, rope_theta_);

    // ---- 4. 写 KV 页
    kv_.write(layer, pos, k_, v_);

    // ---- 5. Attention：每个 head 独立，head 之间并行
    const float scale = (sweep_mode() == 3) ? (1.0f / std::sqrt(static_cast<float>(hidden_))) : (1.0f / std::sqrt(static_cast<float>(head_dim_)));
    const int64_t hd = head_dim_;
    float* attn = attn_;
    float* qv = q_;
    KvCache* kvp = &kv_;
    float* scores_base = scores_;
    const int scores_stride = max_tokens_;
    pool_->parallel_for(n_head_, [&](int64_t begin, int64_t end) {
        for (int64_t hh = begin; hh < end; ++hh) {
            const int h = static_cast<int>(hh);
            const int kvh = (n_kv_head_ > 0) ? (h * n_kv_head_ / n_head_) : 0;
            const float* qh = qv + h * hd;
            float* sc = scores_base + static_cast<size_t>(h) * static_cast<size_t>(scores_stride);
            // 两趟 attention（原来是 4 趟：算分 → 求 max → exp/求和 → 归一化）：
            //   第 1 趟：算分数并顺手记录 max
            //   第 2 趟：exp（用 max 稳定）+ 累加 V + 累加分母
            // 省掉 softmax 的两次全量遍历，长上下文时收益随 pos 线性增长。
            float mx = -1e30f;
            for (int t = 0; t <= pos; ++t) {
                const float* kt = kvp->k_ptr(layer, t) + static_cast<size_t>(kvh) * hd;
                const float s = dot_f32(qh, kt, hd) * scale;
                sc[t] = s;
                if (s > mx) mx = s;
            }
            float* out = attn + h * hd;
            for (int64_t d = 0; d < hd; ++d) out[d] = 0.0f;
            float denom = 0.0f;
            for (int t = 0; t <= pos; ++t) {
                const float w = std::exp(sc[t] - mx);
                sc[t] = w;
                denom += w;
                const float* vt = kvp->v_ptr(layer, t) + static_cast<size_t>(kvh) * hd;
                for (int64_t d = 0; d < hd; ++d) out[d] += w * vt[d];
            }
            const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
            for (int64_t d = 0; d < hd; ++d) out[d] *= inv;
        }
    });

    // ---- 6. 输出投影 + 残差
    matmul(L[kAttnO], attn_, proj_, hidden_, n_head_ * head_dim_);
    vec_add(x_, proj_, hidden_);

    // ---- 7. FFN 前 norm
    rms_norm(x_, static_cast<const float*>(L[kFfnNorm].data), xn_, hidden_, eps_use);

    // ---- 8. SwiGLU：gate/up 合成一次派发 → 激活 → down
    {
        const TensorView* ws[2] = {&L[kFfnGate], &L[kFfnUp]};
        const int64_t rows[2] = {ffn_dim_, ffn_dim_};
        float* ys[2] = {gate_, up_};
        matmul_group(ws, rows, 2, xn_, ys, hidden_);
    }
    if (g_mode == 4) swiglu(up_, gate_, gate_, ffn_dim_); else swiglu(gate_, up_, gate_, ffn_dim_);
    matmul(L[kFfnDown], gate_, ffn_, hidden_, ffn_dim_);
    vec_add(x_, ffn_, hidden_);
}

bool Qwen2Runner::forward(int32_t token, int pos, std::vector<float>* logits) {
    return forward_impl(token, pos, logits, 0, nullptr, nullptr);
}

bool Qwen2Runner::decode_topk(int32_t token, int pos, int k, float* values, int32_t* indices) {
    if (k <= 0 || !values || !indices) return false;
    return forward_impl(token, pos, nullptr, k, values, indices);
}

bool Qwen2Runner::forward_impl(int32_t token, int pos, std::vector<float>* logits, int k,
                              float* top_values, int32_t* top_indices) {
    // 词嵌入查表（embed 可能是 Q8_0/Q4_0/f16/f32，统一反量化到 x_）
    const int64_t row = token;
    const int64_t cols = hidden_;
    if (emb_.dtype == DType::Q4_0) {
        const auto* p = static_cast<const block_q4_0*>(emb_.data) + row * (cols / kQK);
        dequantize_row_q4_0(p, x_, cols);
    } else if (emb_.dtype == DType::Q8_0) {
        const auto* p = static_cast<const block_q8_0*>(emb_.data) + row * (cols / kQK);
        dequantize_row_q8_0(p, x_, cols);
    } else if (emb_.dtype == DType::F16) {
        const auto* p = static_cast<const uint16_t*>(emb_.data) + row * cols;
        for (int64_t i = 0; i < cols; ++i) x_[i] = fp16_to_fp32(p[i]);
    } else {
        const auto* p = static_cast<const float*>(emb_.data) + row * cols;
        std::memcpy(x_, p, sizeof(float) * static_cast<size_t>(cols));
    }

    // 按层预取。注意：试过"提前一层预取下一层的 ffn_gate"，实测 decode 14.1 → 13.1 tok/s，
    // 反而更慢（madvise(WILLNEED) 把还没用的页拉进来，挤掉了当前层的缓存）。
    // 所以只预取**当前层**的 attn_q —— 这里保留的是一个被量过的决定，不是"看起来合理"。
    for (int l = 0; l < n_layer_; ++l) {
        file_.prefetch(layer_w_[static_cast<size_t>(l) * kLayerTensors + kAttnQ]);
        layer_forward(l, pos);
    }

    rms_norm(x_, static_cast<const float*>(out_norm_.data), xn_, hidden_, rms_eps_);
    // 输出层是最大的一次 GEMV（151936×896），有 GPU 就交给混合执行器：GPU 跑前 75% 行，
    // CPU 线程池同时跑剩下的行，最后合并。没有 GPU 时退化为普通 matmul。
    if (hybrid_ && out_w_handle_ >= 0) {
        // GPU 混合路径的产物就是整份 logits；分块 top-k 只服务于纯 CPU 的采样路径，
        // 所以这里仍然写出 logits_，再从 logits_ 上取 top-k。
        hybrid_->gemv(out_w_handle_, out_w_.data, out_w_.dtype, xn_, logits_,
                      vocab_size_, hidden_);
        if (k > 0) topk_scan_logits(logits_, vocab_size_, k, top_values, top_indices);
    } else if (k > 0) {
        // 分块：每块算 chunk 行，只保留 k 个候选。**不** 传 logits_ 当整行输出
        // —— 传了就等于把"不物化整行"这件事取消了。
        // 并行分块：块间并行、归并按块号顺序。语义与 matmul_topk 完全相同。
        int have = 0;
        matmul_topk_parallel(out_w_.data, out_w_.dtype, vocab_size_, hidden_, xn_,
                             topk_chunk_rows_, k, top_values, top_indices, &have, pool_.get());
        for (int i = have; i < k; ++i) { top_values[i] = 0.0f; top_indices[i] = -1; }
    } else {
        matmul(out_w_, xn_, logits_, vocab_size_, hidden_);
    }
    if (logits) logits->assign(logits_, logits_ + vocab_size_);
    return true;
}

bool Qwen2Runner::prefill(const int32_t* tokens, int n_tokens, std::vector<float>* logits,
                         int start_pos) {
    const double t0 = now_ms();
    if (n_tokens <= 0) return false;
    if (start_pos < 0 || start_pos > n_tokens) return false;

    // 按 batch_cap_ 分块跑：一次 T 个 token，权重只读一遍
    int done = start_pos;
    while (done < n_tokens) {
        const int T = std::min(batch_cap_, n_tokens - done);
        // 1. 词嵌入（逐 token 查表；q8/q4 都要反量化到 bx_）
        for (int t = 0; t < T; ++t) {
            const int32_t tok = tokens[done + t];
            float* dst = bx_.data() + static_cast<size_t>(t) * hidden_;
            if (emb_.dtype == DType::Q4_0) {
                dequantize_row_q4_0(static_cast<const block_q4_0*>(emb_.data) +
                                        static_cast<int64_t>(tok) * (hidden_ / kQK),
                                    dst, hidden_);
            } else if (emb_.dtype == DType::Q8_0) {
                dequantize_row_q8_0(static_cast<const block_q8_0*>(emb_.data) +
                                        static_cast<int64_t>(tok) * (hidden_ / kQK),
                                    dst, hidden_);
            } else if (emb_.dtype == DType::F16) {
                const auto* p = static_cast<const uint16_t*>(emb_.data) +
                                static_cast<int64_t>(tok) * hidden_;
                for (int64_t i = 0; i < hidden_; ++i) dst[i] = fp16_to_fp32(p[i]);
            } else {
                const auto* p = static_cast<const float*>(emb_.data) +
                                static_cast<int64_t>(tok) * hidden_;
                std::memcpy(dst, p, sizeof(float) * static_cast<size_t>(hidden_));
            }
        }

        for (int l = 0; l < n_layer_; ++l) {
            file_.prefetch(layer_w_[static_cast<size_t>(l) * kLayerTensors + kAttnQ]);
            layer_forward_batch(l, done, T);
        }

        // 2. 只有最后一个 token 需要 logits
        const float* last = bx_.data() + static_cast<size_t>(T - 1) * hidden_;
        rms_norm(last, static_cast<const float*>(out_norm_.data), xn_, hidden_, rms_eps_);
        matmul(out_w_, xn_, logits_, vocab_size_, hidden_);
        if (logits) logits->assign(logits_, logits_ + vocab_size_);

        done += T;
    }

    stats_.prefill_ms = now_ms() - t0;
    stats_.prefill_tokens = n_tokens - start_pos;
    stats_.kv_pages_peak = kv_.pages_peak();
    // TTFT 的起点：这一轮 generate 开始喂 prompt 的时刻
    ttft_start_ms_ = t0;
    // 第一次 prefill 期间的次缺页：验证 madvise(MADV_WILLNEED) 有没有生效
    if (stats_.minflt_delta == 0 && minflt_at_prefill_ != 0) {
        const uint64_t now_flt = proc_minflt();
        if (now_flt >= minflt_at_prefill_) stats_.minflt_delta = now_flt - minflt_at_prefill_;
    }
    return true;
}

bool Qwen2Runner::decode(int32_t token, int pos, std::vector<float>* logits) {
    const double t0 = now_ms();
    if (!forward(token, pos, logits)) return false;
    const double t1 = now_ms();
    stats_.decode_ms += t1 - t0;
    stats_.decode_tokens += 1;
    stats_.kv_pages_peak = kv_.pages_peak();
    // TTFT 的终点：第一个 token 的 logits 算完（= prefill + 第一次 decode）
    if (!stats_.ttft_measured && ttft_start_ms_ > 0.0) {
        stats_.first_token_ms = t1 - ttft_start_ms_;
        stats_.ttft_measured = true;
    }
    return true;
}

}  // namespace omni
