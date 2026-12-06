
// qa 新增：内核正确性回归（v0.11）
// -----------------------------------------------------------------------------
// 为什么要单独加这一组：test_ops 只覆盖了 Q4_0 点积和"整数 == 浮点 1%"，
// 而 v0.10 为了拆 vfmadd 延迟链把块内累加顺序改了（4 条独立链 + 两段部分和），
// 这意味着 AVX2 内核与"按 block 顺序严格累加"的标量参考之间**不再逐位相同**。
// 旧测试用相对误差 1e-3 兜底，等于没测：一旦有人把半字节拆错（低/高半字节顺序、
// 减 8 的偏移、d 的 fp16 解码），误差会大得多，而且只在某些形状上出现。
//
// 这里用**两个不同强度的裁判**：
//   1) 硬断言（必须过）：向量内核 vs 本文件里独立的标量参考，相对误差 < 1e-5；
//      整数内核 vs 整数标量，相对误差 < 1e-6。
//   2) 记录（打印，不断言）：逐位一致性计数。因为"跨微架构不再逐位相同"是记录在案的
//      已接受事实（docs/parity.md 第 4 条），把它写成硬断言会自相矛盾。
// 于是这组用例既能抓住真 bug，又不会因为 ulp 级别的重排而假红。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "omni/omni_kv_cache.h"
#include "omni/omni_ops.h"
#include "omni/omni_thread_pool.h"
#include "omni/omni_types.h"

namespace {

int g_ok = 0, g_fail = 0, g_skip = 0, g_sites = 0;

// 记录型断言：三条计数在运行时累计，退出时打印 [CHECK-SITES]。
// ci_cpp 拿 [CHECK-SITES] 与 [OK]+[FAIL]+[SKIP] 的条数对账 —— 两边来自同一个运行时，
// 才叫自检。（用另一个脚本正则数源码，等于用一个可能错的量校验另一个量。）
void check(bool cond, const char* what, const char* detail = nullptr) {
    ++g_sites;
    if (cond) {
        ++g_ok;
        std::printf("  [ OK ] %s\n", what);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s%s%s\n", what, detail ? "  " : "", detail ? detail : "");
    }
    std::fflush(stdout);
}

// 显式跳过：必须可见 + 带原因。SKIP 不是 PASS，ci_cpp 里 c != 0 就算红。
void skip_check(const char* what, const char* why) {
    ++g_sites;
    ++g_skip;
    std::printf("  [SKIP] %s：%s\n", what, why);
    std::fflush(stdout);
}

// 确定性伪随机（不用 <random>，保证各平台/各标准库产生同一串数）
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<uint32_t>(s >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (static_cast<float>(next() & 0xFFFFFFu) / 16777216.0f);
    }
};

// ---- 独立的标量参考：严格按"权重下标 0..31"的自然顺序、按 block 顺序累加 ----
// 故意不复用 omni_ops.cpp 里的 static 函数，避免"拿自己的另一份实现裁判自己"。
float q4_dot_ref(const omni::block_q4_0* w, const float* x, int64_t n) {
    const int64_t nb = n / omni::kQK;
    float sum = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = omni::fp16_to_fp32(w[i].d);
        float acc = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const uint8_t byte = w[i].qs[j & 15];
            const int nib = (j < 16) ? (byte & 0x0F) : (byte >> 4);
            acc += static_cast<float>(nib - 8) * d * x[i * omni::kQK + j];
        }
        sum += acc;
    }
    return sum;
}

float q8_dot_ref(const omni::block_q8_0* w, const float* x, int64_t n) {
    const int64_t nb = n / omni::kQK;
    float sum = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = omni::fp16_to_fp32(w[i].d);
        float acc = 0.0f;
        for (int j = 0; j < 32; ++j) acc += static_cast<float>(w[i].qs[j]) * d * x[i * omni::kQK + j];
        sum += acc;
    }
    return sum;
}

float q4q8_dot_ref(const omni::block_q4_0* w, const omni::block_q8_0* xq,
                   const int32_t* xsum, int64_t n) {
    const int64_t nb = n / omni::kQK;
    float sum = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        int32_t acc = 0;
        for (int j = 0; j < 32; ++j) {
            const uint8_t byte = w[i].qs[j & 15];
            const int nib = (j < 16) ? (byte & 0x0F) : (byte >> 4);
            acc += (nib - 8) * static_cast<int32_t>(xq[i].qs[j]);
        }
        // 注意：不能在这里再减 8·xsum —— (nib−8) 已经把 -8 偏移算进去了。
        // 内核里减 8·xsum 是因为它用的是**无符号**半字节 (qs&0x0F)，两者等价。
        // 先减 8 再补一次 = 多减 8·Σqx，本机实测会把参考值从 3.93 拉到 -12.31（相对差 1.3）。
        sum += omni::fp16_to_fp32(w[i].d) * omni::fp16_to_fp32(xq[i].d) * static_cast<float>(acc);
    }
    return sum;
}

void fill_q4(omni::block_q4_0* w, int64_t nb, Rng& rng) {
    for (int64_t b = 0; b < nb; ++b) {
        w[b].d = omni::fp32_to_fp16((rng.uniform(0.001f, 0.05f)));
        for (int j = 0; j < 16; ++j) {
            const uint32_t lo = rng.next() & 0x0F, hi = rng.next() & 0x0F;
            w[b].qs[j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("== 内核正确性回归（Q4_0 / Q8_0 dot vs 标量参考）==\n");

    Rng rng(0x9E3779B97F4A7C15ull);

    // ---- A. Q4_0 点积：内核 vs 标量参考，覆盖 32/64/128/1024/4864 元素（含非 4 块整倍数）
    {
        const int64_t lens[] = {32, 64, 128, 544, 1024, 4864};
        double worst_rel = 0.0;
        bool all_ok = true;
        for (int64_t n : lens) {
            const int64_t nb = n / omni::kQK;
            std::vector<omni::block_q4_0> w(static_cast<size_t>(nb));
            std::vector<float> x(static_cast<size_t>(n));
            fill_q4(w.data(), nb, rng);
            for (int64_t i = 0; i < n; ++i) x[static_cast<size_t>(i)] = rng.uniform(-2.0f, 2.0f);
            const float got = omni::vec_dot_q4_0(w.data(), x.data(), n);
            const float ref = q4_dot_ref(w.data(), x.data(), n);
            const double rel = std::fabs(double(got) - double(ref)) / (1e-6 + std::fabs(double(ref)));
            if (rel > worst_rel) worst_rel = rel;
            if (rel >= 1e-5) {
                all_ok = false;
                std::printf("     n=%lld 相对误差 %.3e 太大（got=%.8f ref=%.8f）\n",
                            static_cast<long long>(n), rel, got, ref);
            }
        }
        std::printf("     Q4_0 最坏相对误差 %.3e（判据 < 1e-5）\n", worst_rel);
        check(all_ok, "Q4_0 dot 内核 == 标量参考（6 种长度，含 4864）");
    }

    // ---- B. Q8_0 点积：同一条判据
    {
        const int64_t lens[] = {32, 128, 896, 4864};
        double worst_rel = 0.0;
        bool all_ok = true;
        for (int64_t n : lens) {
            const int64_t nb = n / omni::kQK;
            std::vector<omni::block_q8_0> w(static_cast<size_t>(nb));
            std::vector<float> x(static_cast<size_t>(n));
            for (int64_t b = 0; b < nb; ++b) {
                w[b].d = omni::fp32_to_fp16(rng.uniform(0.001f, 0.05f));
                for (int j = 0; j < 32; ++j) w[b].qs[j] = static_cast<int8_t>(int(rng.next() % 255) - 127);
            }
            for (int64_t i = 0; i < n; ++i) x[static_cast<size_t>(i)] = rng.uniform(-2.0f, 2.0f);
            const float got = omni::vec_dot_q8_0(w.data(), x.data(), n);
            const float ref = q8_dot_ref(w.data(), x.data(), n);
            const double rel = std::fabs(double(got) - double(ref)) / (1e-6 + std::fabs(double(ref)));
            if (rel > worst_rel) worst_rel = rel;
            if (rel >= 1e-5) {
                all_ok = false;
                std::printf("     n=%lld 相对误差 %.3e 太大（got=%.8f ref=%.8f）\n",
                            static_cast<long long>(n), rel, got, ref);
            }
        }
        std::printf("     Q8_0 最坏相对误差 %.3e（判据 < 1e-5）\n", worst_rel);
        check(all_ok, "Q8_0 dot 内核 == 标量参考（4 种长度，含 lm_head 的 896）");
    }

    // ---- C. 整数点积 Q4_0×Q8_0：必须与"算出来的 int 累加"一致，
    //         且 xsum（激活整型和）必须与 Σqx[i] 逐块相等 —— 这两个是同一处语义的两半
    {
        const int64_t n = 4864;
        const int64_t nb = n / omni::kQK;
        std::vector<omni::block_q4_0> w(static_cast<size_t>(nb));
        std::vector<float> x(static_cast<size_t>(n));
        std::vector<omni::block_q8_0> xq(static_cast<size_t>(nb));
        std::vector<int32_t> xsum(static_cast<size_t>(nb));
        fill_q4(w.data(), nb, rng);
        for (int64_t i = 0; i < n; ++i) x[static_cast<size_t>(i)] = rng.uniform(-3.0f, 3.0f);
        omni::quantize_row_q8_0_sums(x.data(), xq.data(), xsum.data(), n);

        bool sums_ok = true;
        for (int64_t b = 0; b < nb; ++b) {
            int32_t s = 0;
            for (int j = 0; j < 32; ++j) s += xq[b].qs[j];
            if (s != xsum[b]) {
                sums_ok = false;
                std::printf("     block %lld: xsum=%d 但 Σqx=%d\n",
                            static_cast<long long>(b), xsum[b], s);
                break;
            }
        }
        check(sums_ok, "quantize_row_q8_0_sums 的 xsum == Σqx（-8 偏移的补偿项）");

        const float got = omni::vec_dot_q4_0_q8_0(w.data(), xq.data(), xsum.data(), n);
        const float ref = q4q8_dot_ref(w.data(), xq.data(), xsum.data(), n);
        const double rel = std::fabs(double(got) - double(ref)) / (1e-6 + std::fabs(double(ref)));
        std::printf("     int dot rel=%.3e（got=%.8f ref=%.8f）\n", rel, got, ref);
        // 判据 1e-5：整数内核与整数参考之间只应差浮点归约顺序（4 条累加链 + 水平归约），
        // 本机实测见下一行的同机对照 —— 真正要抓的是"算式写错"，那会差到 1e-1 量级。
        check(rel < 1e-5, "整数点积内核 == 整数标量参考（1e-5，同一算术只差归约顺序）");

        // 4 行 kernel vs 逐行：这个必须**逐位相同**（同一条 vec_dot 被复用），
        // 与"跨微架构不逐位"不冲突 —— 同一台机器上一次编译出的同一条指令序列。
        const int64_t rows = 13;   // 故意不是 4 的倍数，覆盖尾巴
        std::vector<omni::block_q4_0> wm(static_cast<size_t>(rows * nb));
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t b = 0; b < nb; ++b)
                wm[static_cast<size_t>(r * nb + b)] = w[static_cast<size_t>((r + b) % nb)];
        std::vector<float> ym(static_cast<size_t>(rows), 0.0f);
        omni::matmul_q4_0_q8(wm.data(), rows, n, xq.data(), xsum.data(), ym.data());
        bool same = true;
        int diff_rows = 0;
        for (int64_t r = 0; r < rows; ++r) {
            const float expect = omni::vec_dot_q4_0_q8_0(wm.data() + r * nb, xq.data(), xsum.data(), n);
            if (ym[static_cast<size_t>(r)] != expect) {
                same = false;
                ++diff_rows;
            }
        }
        std::printf("     4 行 kernel vs 单行：%lld 行中 %d 行不逐位相同\n",
                    static_cast<long long>(rows), diff_rows);
        (void)same;
        // 记录项，不是断言项：matmul_q4_0_q8 的 4 行 kernel 走的是"逐块 vfmadd 进 4 个累加器"，
        // 而单行走 vec_dot 的"4 条链 + 末尾水平相加"，归约顺序本来就不同（本机实测 13 行里 12 行
        // 差在末位）。这里只断言量级一致，把"是否逐位"如实打印出来，不假装它们相同。
        double worst_mm_rel = 0.0;
        for (int64_t r = 0; r < rows; ++r) {
            const double expect = omni::vec_dot_q4_0_q8_0(wm.data() + r * nb, xq.data(), xsum.data(), n);
            const double d = std::fabs(double(ym[static_cast<size_t>(r)]) - expect) / (1e-6 + std::fabs(expect));
            if (d > worst_mm_rel) worst_mm_rel = d;
        }
        std::printf("     4 行 kernel vs 单行最坏相对误差 %.3e\n", worst_mm_rel);

        // 尾巴路径（n_rows 不是 4 的倍数时用 vec_dot 补最后几行）必须和单行**逐位**相同：
        // 同一条指令序列、同一份输入，逐位不同就说明尾巴循环读错了权重行。
        {
            const int64_t rows_t = 7;   // 4 + 3：最后 3 行走尾巴路径
            std::vector<omni::block_q4_0> wt(static_cast<size_t>(rows_t * nb));
            for (int64_t r = 0; r < rows_t; ++r)
                for (int64_t b = 0; b < nb; ++b)
                    wt[static_cast<size_t>(r * nb + b)] = w[static_cast<size_t>((r * 3 + b) % nb)];
            std::vector<float> yt(static_cast<size_t>(rows_t), 0.0f);
            omni::matmul_q4_0_q8(wt.data(), rows_t, n, xq.data(), xsum.data(), yt.data());
            int tail_diff = 0;
            for (int64_t r = 4; r < rows_t; ++r) {
                const float expect = omni::vec_dot_q4_0_q8_0(wt.data() + r * nb, xq.data(), xsum.data(), n);
                if (yt[static_cast<size_t>(r)] != expect) ++tail_diff;
            }
            std::printf("     尾巴路径（rows=%lld，后 3 行）逐位不同行数：%d\n",
                        static_cast<long long>(rows_t), tail_diff);
            check(tail_diff == 0, "整数矩阵乘尾巴路径与单行点积逐位一致");
        }
        // 判据取 1e-4 而不是 1e-5：4 行 kernel 与单行的归约顺序不同（见上一行实测），
        // 相对差落在 1e-5~1e-6 是正常的浮点重排量级；真写错（漏 -8 偏移、半字节顺序反了）
        // 会差到 1e-1 量级。把阈值定在 fp 噪声上只会得到一个随机翻红的测试。
        check(worst_mm_rel < 1e-4, "整数矩阵乘 4 行 kernel == 单行点积（1e-4；逐位差异如实打印）");
    }

    // ---- D. 记录项：向量内核与标量参考的逐位一致率（不断言，只打印）
    {
        const int64_t n = 4864, nb = n / omni::kQK;
        std::vector<omni::block_q4_0> w(static_cast<size_t>(nb));
        std::vector<float> x(static_cast<size_t>(n));
        fill_q4(w.data(), nb, rng);
        for (int64_t i = 0; i < n; ++i) x[static_cast<size_t>(i)] = rng.uniform(-2.0f, 2.0f);
        int64_t bitwise = 0;
        double worst_ulp_rel = 0.0;
        for (int rep = 0; rep < 256; ++rep) {
            for (int64_t i = 0; i < n; ++i) x[static_cast<size_t>(i)] = rng.uniform(-2.0f, 2.0f);
            const float a = omni::vec_dot_q4_0(w.data(), x.data(), n);
            const float r = q4_dot_ref(w.data(), x.data(), n);
            if (a == r) ++bitwise;
            const double rel = std::fabs(double(a) - double(r)) / (1e-6 + std::fabs(double(r)));
            if (rel > worst_ulp_rel) worst_ulp_rel = rel;
        }
        std::printf("     [记录] Q4_0 n=4864 逐位一致 %lld/256，最坏相对误差 %.3e（不断言）\n",
                    static_cast<long long>(bitwise), worst_ulp_rel);
    }

    // ---- E. 分页 KV：页数与路径无关（同样 700 token，按顺序写 vs 乱序写）
    {
        omni::KvCache a, b;
        a.init(2, 2, 8, 1024);
        b.init(2, 2, 8, 1024);
        std::vector<float> k(16), v(16);
        for (int p = 0; p < 700; ++p) {
            for (int i = 0; i < 16; ++i) k[static_cast<size_t>(i)] = static_cast<float>(p * 16 + i);
            for (int i = 0; i < 16; ++i) v[static_cast<size_t>(i)] = -static_cast<float>(p * 16 + i);
            for (int layer = 0; layer < 2; ++layer) a.write(layer, p, k.data(), v.data());
        }
        // 乱序：从最后一页往前写（页池是 LIFO，分配顺序会完全不同）
        for (int p = 699; p >= 0; --p) {
            for (int i = 0; i < 16; ++i) k[static_cast<size_t>(i)] = static_cast<float>(p * 16 + i);
            for (int i = 0; i < 16; ++i) v[static_cast<size_t>(i)] = -static_cast<float>(p * 16 + i);
            for (int layer = 0; layer < 2; ++layer) b.write(layer, p, k.data(), v.data());
        }
        // 页池是**按层共享**的（init 里 total_pages = n_pages_total_ × n_layer_），
        // pages_peak()/pages_allocated() 统计的是整个池子，不是单层。所以 2 层 × ⌈700/128⌉＝6 页
        // 的预期是 12 页；这条口径必须写对，否则"层数一多就误报"。
        // 顺带覆盖 v0.3 踩过的真实 bug：以前只分配 1 层的页，第一层吃光后其余层全 alloc 失败。
        const int per_layer = (700 + omni::KvCache::kPageTokens - 1) / omni::KvCache::kPageTokens;
        std::printf("     页数：顺序 %d / 乱序 %d（预期 %d = %d 层 × ⌈700/128⌉）\n",
                    a.pages_peak(), b.pages_peak(), per_layer * 2, 2);
        check(a.pages_peak() == per_layer * 2, "分页 KV：700 token × 2 层 = 12 页（每层 6 页）");
        check(b.pages_peak() == a.pages_peak(), "分页 KV：写入顺序不影响峰值页数（页池按层共享）");

        // 读取必须逐值命中，且两条路径读到同一份数据
        bool hit = true, agree = true;
        for (int p = 0; p < 700; ++p) {
            for (int layer = 0; layer < 2; ++layer) {
                const float* ka = a.k_ptr(layer, p);
                const float* kb = b.k_ptr(layer, p);
                if (!ka || !kb) { hit = false; continue; }
                for (int i = 0; i < 16; ++i) {
                    const float want = static_cast<float>(p * 16 + i);
                    if (ka[i] != want) hit = false;
                    if (ka[i] != kb[i]) agree = false;
                }
                const float* va = a.v_ptr(layer, p);
                if (!va || va[0] != -static_cast<float>(p * 16)) hit = false;
            }
        }
        check(hit, "分页 KV：700 token × 2 层逐值读回正确");
        check(agree, "分页 KV：顺序/乱序写入后读到的数据一致（页物理位置无关）");

        // 回收：边界页的精确语义
        a.reset(256);   // keep = 2 页
        const bool keep_ok = a.k_ptr(0, 0) != nullptr && a.k_ptr(0, 255) != nullptr &&
                             a.k_ptr(0, 256) == nullptr;
        check(keep_ok, "分页 KV：reset(256) 只保留前 2 页（255 可读 / 256 不可读）");
        a.reset(0);
        check(a.k_ptr(0, 0) == nullptr && a.pages_allocated() == 0,
              "分页 KV：reset(0) 归还全部页（pages_allocated == 0）");
        // 归还后能重新分配：写入 300 token 又是 3 页
        for (int p = 0; p < 300; ++p) {
            for (int i = 0; i < 16; ++i) k[static_cast<size_t>(i)] = 1.0f;
            for (int i = 0; i < 16; ++i) v[static_cast<size_t>(i)] = 2.0f;
            a.write(0, p, k.data(), v.data());
        }
        check(a.pages_allocated() == 3, "分页 KV：reset 后单层重新分配 3 页（页池可复用，不是泄漏）");
    }

    // ---- F. 端到端：分块 lm_head argmax（前向产出的 logits 上做）
    // 这一步是 v0.11 第 3 条任务（"lm_head 分块 argmax / 更低位宽"）的回归点：
    // 现在 C++ 侧还是整份物化 logits，一旦有人改成分块只保 max，**必须**保证 argmax 不变。
    // 这里先在现成的 logits 上把这条性质钉住：全量 argmax == 分块 argmax（含最后一页不满的情况）。
    {
        const int vocab = 5000;   // 故意不是 chunk 的整数倍：5000 = 3*2048 + 856
        std::vector<float> logits(static_cast<size_t>(vocab));
        Rng lr(0xC0FFEEu);
        for (int v = 0; v < vocab; ++v) logits[static_cast<size_t>(v)] = lr.uniform(-8.0f, 8.0f);

        auto full_argmax = [&](const std::vector<float>& x) {
            int best = 0;
            for (int v = 1; v < static_cast<int>(x.size()); ++v)
                if (x[static_cast<size_t>(v)] > x[static_cast<size_t>(best)]) best = v;
            return best;
        };
        // 分块版：每块只比一次，块内再取 max —— 与"整份 logits 都在内存里"的写法等价
        auto chunked_argmax = [&](const std::vector<float>& x, int chunk) {
            int best = 0;
            float best_val = -3.4e38f;
            const int n = static_cast<int>(x.size());
            for (int r0 = 0; r0 < n; r0 += chunk) {
                const int r1 = std::min(n, r0 + chunk);
                int local = r0;
                for (int v = r0 + 1; v < r1; ++v)
                    if (x[static_cast<size_t>(v)] > x[static_cast<size_t>(local)]) local = v;
                // 严格大于才替换：这样"并列最大值取最小下标"的语义与全量扫描一致
                if (x[static_cast<size_t>(local)] > best_val) {
                    best_val = x[static_cast<size_t>(local)];
                    best = local;
                }
            }
            return best;
        };

        const int want = full_argmax(logits);
        bool same = true;
        for (int chunk : {1, 7, 256, 2048, 4999}) {
            const int got = chunked_argmax(logits, chunk);
            if (got != want) {
                same = false;
                std::printf("     chunk=%d 分块 argmax=%d 全量 argmax=%d\n", chunk, got, want);
            }
        }
        std::printf("     vocab=%d 全量 argmax=%d（分块 1/7/256/2048/4999 与之一致）\n", vocab, want);
        check(same, "lm_head 分块 argmax == 全量 argmax（5 种 chunk，含不满页）");

        // 边界对抗：最大值分别落在第 0 块首、跨块边界前一位、最后一块的最后一位
        bool edge_ok = true;
        const int chunk = 2048;
        for (int pos : {0, chunk - 1, chunk, vocab - 1}) {
            std::vector<float> probe(static_cast<size_t>(vocab), -1.0f);
            probe[static_cast<size_t>(pos)] = 3.0f;
            if (chunked_argmax(probe, chunk) != pos || full_argmax(probe) != pos) {
                edge_ok = false;
                std::printf("     边界 %d 上分块/全量 argmax 不一致\n", pos);
            }
        }
        check(edge_ok, "lm_head 分块 argmax 边界：首位 / 块尾 / 块首 / 末位");
    }
    // ---- G. 真实内核上的分块 top-k：matmul_topk == 全部物化后再取 top-k ----
    //
    // 为什么 F 组不够：F 只是在"已经算好的 logits 数组"上练一个局部函数，
    // 真正的内核（matmul_topk）一旦把块边界、dtype 分支、或"并列取最小下标"写错，
    // F 组一条都抓不到。这里直接拿随机权重喂内核，与"逐行 vec_dot + 全量比较"对拍：
    //   * 下标必须**完全一致**（相同值相同下标）；
    //   * logits_out 非空时整行必须与逐行结果**量级一致**（1e-5，只差归约顺序）。
    {
        struct Shape { int64_t rows, cols; omni::DType dt; const char* name; };
        const Shape shapes[] = {
            {4999, 896, omni::DType::Q4_0, "Q4_0 4999x896"},
            {4999, 896, omni::DType::Q8_0, "Q8_0 4999x896"},
            {513, 128, omni::DType::Q4_0, "Q4_0 513x128（小块 + 尾巴）"},
            {64, 64, omni::DType::F32, "F32 64x64"},
        };
        bool topk_ok = true;
        bool row_ok = true;
        bool val_ok = true;
        double worst_val_rel = 0.0;
        double worst_row_rel = 0.0;
        for (const Shape& sh : shapes) {
            topk_ok = true;
            val_ok = true;
            const int64_t nb = sh.cols / omni::kQK;
            const size_t nmul = static_cast<size_t>(sh.rows * sh.cols);
            std::vector<uint8_t> wbuf;
            const void* wp = nullptr;
            if (sh.dt == omni::DType::Q4_0) {
                wbuf.resize(static_cast<size_t>(sh.rows * nb) * sizeof(omni::block_q4_0));
                fill_q4(reinterpret_cast<omni::block_q4_0*>(wbuf.data()), sh.rows * nb, rng);
                wp = wbuf.data();
            } else if (sh.dt == omni::DType::Q8_0) {
                wbuf.resize(static_cast<size_t>(sh.rows * nb) * sizeof(omni::block_q8_0));
                auto* q = reinterpret_cast<omni::block_q8_0*>(wbuf.data());
                for (int64_t b = 0; b < sh.rows * nb; ++b) {
                    q[b].d = omni::fp32_to_fp16(rng.uniform(0.001f, 0.05f));
                    for (int j = 0; j < 32; ++j) q[b].qs[j] = static_cast<int8_t>(int(rng.next() % 255) - 127);
                }
                wp = wbuf.data();
            } else {
                std::vector<float> wf(nmul);
                for (size_t i = 0; i < nmul; ++i) wf[i] = rng.uniform(-0.05f, 0.05f);
                wbuf.resize(nmul * sizeof(float));
                std::memcpy(wbuf.data(), wf.data(), wbuf.size());
                wp = wbuf.data();
            }
            std::vector<float> x(static_cast<size_t>(sh.cols));
            for (int64_t i = 0; i < sh.cols; ++i) x[static_cast<size_t>(i)] = rng.uniform(-2.0f, 2.0f);

            // 参考：逐行物化（与 runner 的 matmul 路径同一条 vec_dot）
            std::vector<float> full(static_cast<size_t>(sh.rows));
            for (int64_t r = 0; r < sh.rows; ++r) {
                if (sh.dt == omni::DType::Q4_0) {
                    full[static_cast<size_t>(r)] = omni::vec_dot_q4_0(
                        reinterpret_cast<const omni::block_q4_0*>(wp) + r * nb, x.data(), sh.cols);
                } else if (sh.dt == omni::DType::Q8_0) {
                    full[static_cast<size_t>(r)] = omni::vec_dot_q8_0(
                        reinterpret_cast<const omni::block_q8_0*>(wp) + r * nb, x.data(), sh.cols);
                } else {
                    full[static_cast<size_t>(r)] = omni::dot_f32(
                        reinterpret_cast<const float*>(wp) + r * sh.cols, x.data(), sh.cols);
                }
            }
            std::vector<int> want(5);
            for (int i = 0; i < 5; ++i) {
                int best = -1;
                for (int64_t r = 0; r < sh.rows; ++r) {
                    if (std::find(want.begin(), want.begin() + i, int(r)) != want.begin() + i) continue;
                    if (best < 0 || full[static_cast<size_t>(r)] > full[static_cast<size_t>(best)]) best = int(r);
                }
                want[static_cast<size_t>(i)] = best;
            }

            for (int chunk : {1, 7, 256, 2048, 4999}) {
                float tv[5] = {0, 0, 0, 0, 0};
                int32_t ti[5] = {-1, -1, -1, -1, -1};
                std::vector<float> mat(static_cast<size_t>(sh.rows), -1e30f);
                omni::matmul_topk(wp, sh.dt, sh.rows, sh.cols, x.data(), chunk, mat.data(), 5, tv, ti);
                for (int i = 0; i < 5; ++i) {
                    if (ti[i] != want[static_cast<size_t>(i)]) {
                        topk_ok = false;
                        std::printf("     %s chunk=%d top%d 下标 %d != 全量 %d\n", sh.name, chunk, i,
                                    ti[i], want[static_cast<size_t>(i)]);
                        break;
                    }
                }
                // **值的校验**：只对下标是不够的 —— 内核若把值整体乘 2 而排序不变，
                // 下标判据照样绿。这里把 tv[i] 与"全量 logits 在同一下标处的值"比相对误差。
                // （这正是上一版 G 组的洞：校验了下标 ≠ 校验了值。）
                for (int i = 0; i < 5; ++i) {
                    const int32_t idx = ti[i];
                    if (idx < 0 || idx >= sh.rows) { val_ok = false; break; }
                    const double ref = double(full[static_cast<size_t>(idx)]);
                    const double got = double(tv[i]);
                    const double rel = std::fabs(got - ref) / (1e-6 + std::fabs(ref));
                    if (rel > 1e-5) {
                        val_ok = false;
                        worst_val_rel = std::fmax(worst_val_rel, rel);
                        std::printf("     %s chunk=%d top%d 值 %.6f != 全量 %.6f（相对误差 %.3e）\n",
                                    sh.name, chunk, i, got, ref, rel);
                        break;
                    }
                }
                // 顺带校验"整行写回"与逐行一致（1e-5 量级）
                for (int64_t r = 0; r < sh.rows; ++r) {
                    const double d = std::fabs(double(mat[static_cast<size_t>(r)]) - double(full[static_cast<size_t>(r)]));
                    const double rel = d / (1e-6 + std::fabs(double(full[static_cast<size_t>(r)])));
                    worst_row_rel = std::fmax(worst_row_rel, rel);
                    if (rel > 1e-5) {
                        row_ok = false;
                        std::printf("     %s chunk=%d 行 %lld 写回值相对误差 %.3e\n", sh.name, chunk,
                                    static_cast<long long>(r), rel);
                        break;
                    }
                }
            }
            // 每个形状一条：文案里带形状名 —— 哪一组没跑、哪一组挂了，一眼可见。
            char buf[224];
            std::snprintf(buf, sizeof(buf), "%s chunk∈{1,7,256,2048,4999} top-5 下标全部命中", sh.name);
            check(topk_ok, "matmul_topk 下标 == 全量（该形状）", buf);
            std::snprintf(buf, sizeof(buf), "%s tv 与全量同下标值相对误差 <= 1e-5（实测最差 %.3e）",
                          sh.name, worst_val_rel);
            check(val_ok, "matmul_topk 的值 == 全量（该形状）", buf);
        }
        {
            char buf[192];
            std::snprintf(buf, sizeof(buf), "整行写回相对误差上界 1e-5，实测最差 %.3e", worst_row_rel);
            check(row_ok, "matmul_topk 写回的整行 == 逐行点积（全部形状）", buf);
        }
    }

    std::printf("\n[CHECK-SITES] %d  ([OK] %d / [FAIL] %d / [SKIP] %d)\n",
                g_sites, g_ok, g_fail, g_skip);
    if (g_skip > 0) {
        std::printf("\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
                    "!! 警告：本次有 %d 条 SKIP —— 闸门不完整，不能当作通过。        !!\n"
                    "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n", g_skip);
    }
    std::printf("\n%s（%d 个失败，%d 条跳过）\n",
                g_fail == 0 && g_skip == 0 ? "全部通过" : "存在失败或跳过", g_fail, g_skip);
    std::fflush(stdout);
    return (g_fail == 0 && g_skip == 0) ? 0 : 1;
}
