// tools/probe_zeropoint.cpp —— 用"零点外提"省掉 4 条 sub_epi32，实测值不值得
//
// 当前 vec_dot_q4_0 每个 block 做：
//   lo0/hi0/lo1/hi1 = (半字节) - 8        <- 4 条 vpsubd
// 每块 32 个权重，共 27 条指令左右，这 4 条占 ~15%。
//
// 数学上 sum((q-8)*x) == sum(q*x) - 8*sum(x)，而 sum(x) 每行只算一次（x 每层不变）。
// 所以可以：
//   1) 不再减 8
//   2) 末尾 acc = (acc - 8*sx) * d      <- 注意 d 是每块不同的，所以要在块内减
//
// 关键难点：d 是每个 block 不同的 scale。展开：
//   sum_j (q_j-8)*x_j*d  =  d*sum_j q_j*x_j - 8*d*sum_j x_j
// 所以每块都要一条 "acc -= 8*d*sx_block"，而 sx_block 是 896 分 32 段的和，
// 共 28 个值，可以每层预计算一次。
//
// 本探针把这个"每块多一条 fma 但省四条 sub"的交换量出来。
#include <cstdio>
#include <chrono>
#include <vector>
#include <cstdlib>
#include <immintrin.h>
#include <cstring>

#include "omni/omni_types.h"
#include "omni/omni_ops.h"

using namespace omni;

static double now_ms() {
    using namespace std::chrono;
    return duration_cast<duration<double, std::milli>>(
               steady_clock::now().time_since_epoch()).count();
}

#if !defined(OMNI_NO_FP16_LUT)
namespace {
struct L { float v[65536]; L(){ for(int i=0;i<65536;++i) v[i]=fp16_to_fp32((uint16_t)i);} };
inline float fscale(uint16_t h){ static const L t; return t.v[h]; }
}
#else
inline float fscale(uint16_t h){ return fp16_to_fp32(h); }
#endif

// (A) 现状：每块减 8
static float dot_current(const block_q4_0* w, const float* x, int64_t n) {
    const int64_t nb = n / kQK;
    const __m256i mask = _mm256_set1_epi32(0x0F);
    const __m256i eight = _mm256_set1_epi32(8);
    __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps(),
           a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
    auto one = [&](int64_t i, __m256& acc) {
        const float d = fscale(w[i].d);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[i].qs));
        const __m256i b0 = _mm256_cvtepu8_epi32(raw);
        const __m256i b1 = _mm256_cvtepu8_epi32(_mm_srli_si128(raw, 8));
        const __m256i lo0 = _mm256_and_si256(b0, mask);
        const __m256i lo1 = _mm256_and_si256(b1, mask);
        const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi32(b0, 4), mask);
        const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi32(b1, 4), mask);
        const float* xb = x + i * kQK;
        __m256 sa = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(lo0, eight)), _mm256_loadu_ps(xb));
        sa = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(hi0, eight)), _mm256_loadu_ps(xb+16), sa);
        __m256 sb = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(lo1, eight)), _mm256_loadu_ps(xb+8));
        sb = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(hi1, eight)), _mm256_loadu_ps(xb+24), sb);
        acc = _mm256_fmadd_ps(_mm256_add_ps(sa, sb), _mm256_set1_ps(d), acc);
    };
    int64_t i = 0;
    for (; i + 4 <= nb; i += 4) { one(i,a0); one(i+1,a1); one(i+2,a2); one(i+3,a3); }
    for (; i < nb; ++i) one(i,a0);
    a0 = _mm256_add_ps(_mm256_add_ps(a0,a1), _mm256_add_ps(a2,a3));
    __m128 lo = _mm256_castps256_ps128(a0), hi = _mm256_extractf128_ps(a0,1);
    lo = _mm_add_ps(lo,hi); lo = _mm_hadd_ps(lo,lo); lo = _mm_hadd_ps(lo,lo);
    return _mm_cvtss_f32(lo);
}

// (B) 零点外提：不减 8，末尾按块补 -8*d*sx_block
static float dot_zeropoint(const block_q4_0* w, const float* x, int64_t n,
                           const float* sx_block) {
    const int64_t nb = n / kQK;
    const __m256i mask = _mm256_set1_epi32(0x0F);
    __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps(),
           a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
    auto one = [&](int64_t i, __m256& acc) {
        const float d = fscale(w[i].d);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[i].qs));
        const __m256i b0 = _mm256_cvtepu8_epi32(raw);
        const __m256i b1 = _mm256_cvtepu8_epi32(_mm_srli_si128(raw, 8));
        const __m256i lo0 = _mm256_and_si256(b0, mask);
        const __m256i lo1 = _mm256_and_si256(b1, mask);
        const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi32(b0, 4), mask);
        const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi32(b1, 4), mask);
        const float* xb = x + i * kQK;
        // 少 4 条 vpsubd
        __m256 sa = _mm256_mul_ps(_mm256_cvtepi32_ps(lo0), _mm256_loadu_ps(xb));
        sa = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi0), _mm256_loadu_ps(xb+16), sa);
        __m256 sb = _mm256_mul_ps(_mm256_cvtepi32_ps(lo1), _mm256_loadu_ps(xb+8));
        sb = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi1), _mm256_loadu_ps(xb+24), sb);
        // 多 1 条：减去 8*d*sum(x in this block)
        const __m256 corr = _mm256_set1_ps(8.0f * d * sx_block[i]);
        acc = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_add_ps(sa, sb), corr),
                              _mm256_set1_ps(d), acc);
    };
    int64_t i = 0;
    for (; i + 4 <= nb; i += 4) { one(i,a0); one(i+1,a1); one(i+2,a2); one(i+3,a3); }
    for (; i < nb; ++i) one(i,a0);
    a0 = _mm256_add_ps(_mm256_add_ps(a0,a1), _mm256_add_ps(a2,a3));
    __m128 lo = _mm256_castps256_ps128(a0), hi = _mm256_extractf128_ps(a0,1);
    lo = _mm_add_ps(lo,hi); lo = _mm_hadd_ps(lo,lo); lo = _mm_hadd_ps(lo,lo);
    return _mm_cvtss_f32(lo);
}

int main(int argc, char** argv) {
    const int64_t rows = argc > 1 ? std::atoll(argv[1]) : 4864;
    const int64_t cols = argc > 2 ? std::atoll(argv[2]) : 896;
    const int reps     = argc > 3 ? std::atoi(argv[3]) : 200;
    const int64_t nb = cols / kQK;

    std::vector<block_q4_0> w(static_cast<size_t>(rows*nb));
    for (auto& b : w) {
        for (int i=0;i<16;++i) b.qs[i] = static_cast<uint8_t>(0x37 + i);
        b.d = static_cast<uint16_t>(0x3000);
    }
    std::vector<float> x(static_cast<size_t>(cols));
    for (int64_t i=0;i<cols;++i) x[static_cast<size_t>(i)] = 0.01f * (float)((i%13)-6);
    // 每 block 的 sum(x)
    std::vector<float> sx(static_cast<size_t>(nb), 0.0f);
    for (int64_t i=0;i<nb;++i) {
        float t=0; for (int j=0;j<kQK;++j) t += x[static_cast<size_t>(i*kQK+j)];
        sx[static_cast<size_t>(i)] = t;
    }

    std::vector<float> y(static_cast<size_t>(rows));
    auto bench = [&](bool zero) {
        auto one = [&]() {
            for (int64_t r=0;r<rows;++r)
                y[static_cast<size_t>(r)] = zero
                    ? dot_zeropoint(w.data()+r*nb, x.data(), cols, sx.data())
                    : dot_current(w.data()+r*nb, x.data(), cols);
        };
        for (int i=0;i<10;++i) one();
        double best=1e18;
        for (int i=0;i<reps;++i){ double a=now_ms(); one(); double dt=now_ms()-a; if(dt<best)best=dt; }
        return best;
    };

    const double tc = bench(false);
    const double tz = bench(true);
    std::printf("# q4_0 %lldx%lld, LUT kernel\n", (long long)rows, (long long)cols);
    std::printf("  current  (4x vpsubd) : %8.3f ms   %.1f ns/block\n", tc, tc*1e6/(rows*nb));
    std::printf("  zeropoint(0x vpsubd) : %8.3f ms   %.1f ns/block\n", tz, tz*1e6/(rows*nb));
    std::printf("  speedup              : %.3fx  (%.1f%%)\n", tc/tz, 100.0*(tc-tz)/tc);
    std::printf("\n  NOTE 4 条独立链的顺序不同，两个函数结果会有末位差异；\n");
    std::printf("       本探针只验证速度，正确性由 test_ops 的逐位对拍负责。\n");
    return 0;
}
