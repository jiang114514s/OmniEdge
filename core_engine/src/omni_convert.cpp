// core_engine/src/omni_convert.cpp
// -----------------------------------------------------------------------------
// GGUF -> .omniex 的纯 C++ 实现。见 omni_convert.h 的动机说明。
//
// 反量化的**权威定义是 llama.cpp 的 dequantize_row_* 系列**。本文件逐行对照
// ggml-quants.c 实现，不做"看起来合理"的改写 —— 曾经在 Python 侧踩过：
// Q4_0 的 nibble 被写成奇偶交错（实际是前半/后半），相对误差 1.19，
// 而模型照样加载、照样出 token，只是权重整体错位。这类错误不会报错。
//
// 校验手段（三道）：
//   1. tools/verify_gguf_dequant.py  —— Python 侧往返测试（独立编码器 vs 解码器）
//   2. tools/omni_convert.cpp + tests/run_all.py —— C++ 与 Python 产出对比
//   3. 转出来的 .omniex 必须能被 Qwen2Runner::load 成功加载并推理
// -----------------------------------------------------------------------------
#include "omni/omni_convert.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <unordered_set>
#include <vector>

#include "omni/omni_ops.h"
#include "omni/omni_types.h"

namespace omni {
namespace {

// .omniex 规范里写死的数值编码。若 omni_types.h 改了枚举值，这里编译期就炸，
// 不会等到运行时写出一个读不懂的文件。
static_assert(static_cast<uint32_t>(DType::F32) == 0, ".omniex 规定 F32 = 0");
static_assert(static_cast<uint32_t>(DType::F16) == 1, ".omniex 规定 F16 = 1");
static_assert(static_cast<uint32_t>(DType::Q4_0) == 2, ".omniex 规定 Q4_0 = 2");
static_assert(static_cast<uint32_t>(DType::Q8_0) == 3, ".omniex 规定 Q8_0 = 3");
static_assert(sizeof(block_q4_0) == 18, "Q4_0 block 必须是 18 字节");
static_assert(sizeof(block_q8_0) == 34, "Q8_0 block 必须是 34 字节");

// .omniex 布局常量（与 converter/OMNIEX_SPEC.md 一致）
// 对齐值直接用 omni_types.h 的 kAlign（= 64），两边必须同一个数；
// 这里不重复定义，免得哪天有人只改了其中一处。
constexpr int64_t kHeaderBytes = 256;
constexpr int64_t kEntryBytes = 64;

// role 取值
enum : uint32_t {
    kRoleUnknown = 0, kRoleEmbed = 1, kRoleLmHead = 2, kRoleAttnQ = 3, kRoleAttnK = 4,
    kRoleAttnV = 5, kRoleAttnO = 6, kRoleAttnNorm = 7, kRoleFfnNorm = 8,
    kRoleFfnGate = 9, kRoleFfnUp = 10, kRoleFfnDown = 11, kRoleOutputNorm = 12,
};

// ---------------------------------------------------------------------------
// SHA-256（只用于 meta 里的 payload_sha256 字段）
// ---------------------------------------------------------------------------
class Sha256 {
  public:
    Sha256() { reset(); }

    void reset() {
        static const uint32_t kInit[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                          0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        std::memcpy(h_, kInit, sizeof(h_));
        len_ = 0;
        buf_len_ = 0;
    }

    void update(const void* data, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        len_ += n;
        while (n > 0) {
            const size_t take = (buf_len_ + n <= 64) ? n : (64 - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            n -= take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
    }

    std::string hex() {
        const uint64_t total_bits = len_ * 8;
        const uint8_t pad = 0x80;
        update(&pad, 1);
        const uint8_t zero = 0;
        while (buf_len_ != 56) update(&zero, 1);
        uint8_t bits[8];
        for (int i = 0; i < 8; ++i) bits[i] = uint8_t(total_bits >> (56 - 8 * i));
        std::memcpy(buf_ + 56, bits, 8);
        compress(buf_);
        buf_len_ = 0;
        char out[65];
        for (int i = 0; i < 8; ++i) std::snprintf(out + i * 8, 9, "%08x", h_[i]);
        out[64] = '\0';
        return std::string(out);
    }

  private:
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t* blk) {
        static const uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
            0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
            0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
            0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
            0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
            0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[i * 4]) << 24) | (uint32_t(blk[i * 4 + 1]) << 16) |
                   (uint32_t(blk[i * 4 + 2]) << 8) | uint32_t(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    uint32_t h_[8];
    uint64_t len_ = 0;
    uint8_t buf_[64];
    size_t buf_len_ = 0;
};

// ---------------------------------------------------------------------------
// fp16 -> fp32（含次正规数 / inf / nan）
// ---------------------------------------------------------------------------
float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    uint32_t out;
    if (exp == 0) {
        if (frac == 0) {
            out = sign << 31;
        } else {
            uint32_t e = 127 - 15 + 1;
            uint32_t f = frac;
            while ((f & 0x400u) == 0) {
                f <<= 1;
                --e;
            }
            f &= 0x3FFu;
            out = (sign << 31) | (e << 23) | (f << 13);
        }
    } else if (exp == 0x1F) {
        out = (sign << 31) | 0x7F800000u | (frac << 13);
    } else {
        out = (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13);
    }
    float r;
    std::memcpy(&r, &out, 4);
    return r;
}

float bf16_to_fp32(uint16_t h) {
    const uint32_t out = uint32_t(h) << 16;
    float r;
    std::memcpy(&r, &out, 4);
    return r;
}

// ---------------------------------------------------------------------------
// GGML 类型表
// ---------------------------------------------------------------------------
struct BlockSpec {
    int blk;
    int bsz;
    const char* name;
};

bool ggml_block_spec(int t, BlockSpec* s) {
    switch (t) {
        case 0:  *s = {1, 4, "F32"}; return true;
        case 1:  *s = {1, 2, "F16"}; return true;
        case 2:  *s = {32, 18, "Q4_0"}; return true;
        case 3:  *s = {32, 20, "Q4_1"}; return true;
        case 6:  *s = {32, 22, "Q5_0"}; return true;
        case 7:  *s = {32, 24, "Q5_1"}; return true;
        case 8:  *s = {32, 34, "Q8_0"}; return true;
        case 9:  *s = {32, 36, "Q8_1"}; return true;
        case 10: *s = {256, 84, "Q2_K"}; return true;
        case 11: *s = {256, 110, "Q3_K"}; return true;
        case 12: *s = {256, 144, "Q4_K"}; return true;
        case 13: *s = {256, 176, "Q5_K"}; return true;
        case 14: *s = {256, 210, "Q6_K"}; return true;
        case 15: *s = {256, 292, "Q8_K"}; return true;
        case 30: *s = {1, 2, "BF16"}; return true;
        default: return false;
    }
}

bool passthrough_dtype(int ggml_type, DType* dt) {
    switch (ggml_type) {
        case 0: *dt = DType::F32; return true;
        case 1: *dt = DType::F16; return true;
        case 2: *dt = DType::Q4_0; return true;
        case 8: *dt = DType::Q8_0; return true;
        default: return false;
    }
}

// ---------------------------------------------------------------------------
// 反量化：逐行对照 llama.cpp ggml-quants.c
// ---------------------------------------------------------------------------
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | uint8_t((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | uint8_t((q[j] >> 6) << 4);
    }
}

void deq_q4_0(const uint8_t* src, int64_t nb, float* y) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = src + i * 18;
        uint16_t dh;
        std::memcpy(&dh, b, 2);
        const float d = fp16_to_fp32(dh);
        const uint8_t* qs = b + 2;
        for (int j = 0; j < 16; ++j) y[j] = float(int(qs[j] & 0x0F) - 8) * d;
        for (int j = 0; j < 16; ++j) y[j + 16] = float(int(qs[j] >> 4) - 8) * d;
        y += 32;
    }
}

void deq_q4_1(const uint8_t* src, int64_t nb, float* y) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = src + i * 20;
        uint16_t dh, mh;
        std::memcpy(&dh, b, 2);
        std::memcpy(&mh, b + 2, 2);
        const float d = fp16_to_fp32(dh), m = fp16_to_fp32(mh);
        const uint8_t* qs = b + 4;
        for (int j = 0; j < 16; ++j) y[j] = float(qs[j] & 0x0F) * d + m;
        for (int j = 0; j < 16; ++j) y[j + 16] = float(qs[j] >> 4) * d + m;
        y += 32;
    }
}

void deq_q5_0(const uint8_t* src, int64_t nb, float* y) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = src + i * 22;
        uint16_t dh;
        std::memcpy(&dh, b, 2);
        const float d = fp16_to_fp32(dh);
        uint32_t qh;
        std::memcpy(&qh, b + 2, 4);
        const uint8_t* qs = b + 6;
        for (int j = 0; j < 16; ++j) {
            const int x0 = int(qs[j] & 0x0F) + ((qh & (1u << j)) ? 16 : 0);
            const int x1 = int(qs[j] >> 4) + ((qh & (1u << (j + 16))) ? 16 : 0);
            y[j] = float(x0 - 16) * d;
            y[j + 16] = float(x1 - 16) * d;
        }
        y += 32;
    }
}

void deq_q5_1(const uint8_t* src, int64_t nb, float* y) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = src + i * 24;
        uint16_t dh, mh;
        std::memcpy(&dh, b, 2);
        std::memcpy(&mh, b + 2, 2);
        const float d = fp16_to_fp32(dh), m = fp16_to_fp32(mh);
        uint32_t qh;
        std::memcpy(&qh, b + 4, 4);
        const uint8_t* qs = b + 8;
        for (int j = 0; j < 16; ++j) {
            const int x0 = int(qs[j] & 0x0F) + ((qh & (1u << j)) ? 16 : 0);
            const int x1 = int(qs[j] >> 4) + ((qh & (1u << (j + 16))) ? 16 : 0);
            y[j] = float(x0) * d + m;
            y[j + 16] = float(x1) * d + m;
        }
        y += 32;
    }
}

void deq_q8_0(const uint8_t* src, int64_t nb, float* y) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = src + i * 34;
        uint16_t dh;
        std::memcpy(&dh, b, 2);
        const float d = fp16_to_fp32(dh);
        const int8_t* qs = reinterpret_cast<const int8_t*>(b + 2);
        for (int j = 0; j < 32; ++j) y[j] = float(qs[j]) * d;
        y += 32;
    }
}

void deq_q8_1(const uint8_t* src, int64_t nb, float* y) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = src + i * 36;
        uint16_t dh;
        std::memcpy(&dh, b, 2);
        const float d = fp16_to_fp32(dh);
        const int8_t* qs = reinterpret_cast<const int8_t*>(b + 4);  // +2 处是 sum
        for (int j = 0; j < 32; ++j) y[j] = float(qs[j]) * d;
        y += 32;
    }
}

void deq_q2_k(const uint8_t* src, int64_t nb, float* y) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = src + i * 84;
        const uint8_t* scales = b;
        const uint8_t* q = b + 16;
        uint16_t dh, dmh;
        std::memcpy(&dh, b + 80, 2);
        std::memcpy(&dmh, b + 82, 2);
        const float d = fp16_to_fp32(dh), dmin = fp16_to_fp32(dmh);
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = scales[is++];
                float dl = d * float(sc & 0xF), ml = dmin * float(sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * float((q[l] >> shift) & 3) - ml;
                sc = scales[is++];
                dl = d * float(sc & 0xF);
                ml = dmin * float(sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * float((q[l + 16] >> shift) & 3) - ml;
                shift += 2;
            }
            q += 32;
        }
    }
}

void deq_q3_k(const uint8_t* src, int64_t nb, float* y) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = src + i * 110;
        const uint8_t* hm = b;
        const uint8_t* q = b + 32;
        const uint8_t* sraw = b + 96;
        uint16_t dh;
        std::memcpy(&dh, b + 108, 2);
        const float d_all = fp16_to_fp32(dh);

        const uint32_t kmask1 = 0x03030303u;
        const uint32_t kmask2 = 0x0f0f0f0fu;
        uint32_t aux[4] = {0, 0, 0, 0};
        std::memcpy(aux, sraw, 12);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* scales = reinterpret_cast<const int8_t*>(aux);

        uint8_t m = 1;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * float(int(scales[is++]) - 32);
                for (int l = 0; l < 16; ++l)
                    *y++ = dl * float(int((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                dl = d_all * float(int(scales[is++]) - 32);
                for (int l = 0; l < 16; ++l)
                    *y++ = dl * float(int((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                shift += 2;
                m = uint8_t(m << 1);
            }
            q += 32;
        }
    }
}

void deq_q4_k(const uint8_t* src, int64_t nb, float* y) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = src + i * 144;
        uint16_t dh, dmh;
        std::memcpy(&dh, b, 2);
        std::memcpy(&dmh, b + 2, 2);
        const float d = fp16_to_fp32(dh), dmin = fp16_to_fp32(dmh);
        const uint8_t* scales = b + 4;
        const uint8_t* q = b + 16;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            const float d1 = d * float(sc), m1 = dmin * float(m);
            get_scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * float(sc), m2 = dmin * float(m);
            for (int l = 0; l < 32; ++l) *y++ = d1 * float(q[l] & 0x0F) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * float(q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

void deq_q5_k(const uint8_t* src, int64_t nb, float* y) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = src + i * 176;
        uint16_t dh, dmh;
        std::memcpy(&dh, b, 2);
        std::memcpy(&dmh, b + 2, 2);
        const float d = fp16_to_fp32(dh), dmin = fp16_to_fp32(dmh);
        const uint8_t* scales = b + 4;
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            const float d1 = d * float(sc), m1 = dmin * float(m);
            get_scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * float(sc), m2 = dmin * float(m);
            // qh 的索引是 l（0..31），位掩码 u1/u2 每 64 元素左移 2 位。
            // 不是"按元素线性排 bit" —— Python 第一版这么写过，是静默错误。
            for (int l = 0; l < 32; ++l)
                *y++ = d1 * float(int(ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l)
                *y++ = d2 * float(int(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 = uint8_t(u1 << 2);
            u2 = uint8_t(u2 << 2);
        }
    }
}

void deq_q6_k(const uint8_t* src, int64_t nb, float* y) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = src + i * 210;
        const uint8_t* ql = b;
        const uint8_t* qh = b + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
        uint16_t dh;
        std::memcpy(&dh, b + 208, 2);
        const float d = fp16_to_fp32(dh);
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = int((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = int((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * float(sc[is + 0]) * float(q1);
                y[l + 32] = d * float(sc[is + 2]) * float(q2);
                y[l + 64] = d * float(sc[is + 4]) * float(q3);
                y[l + 96] = d * float(sc[is + 6]) * float(q4);
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void deq_q8_k(const uint8_t* src, int64_t nb, float* y) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = src + i * 292;
        float d;
        std::memcpy(&d, b, 4);
        const int8_t* qs = reinterpret_cast<const int8_t*>(b + 4);
        for (int j = 0; j < 256; ++j) y[j] = d * float(qs[j]);
        y += 256;
    }
}

void deq_bf16(const uint8_t* src, int64_t nb, float* y) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(src);
    for (int64_t i = 0; i < nb; ++i) y[i] = bf16_to_fp32(h[i]);
}

void deq_f16(const uint8_t* src, int64_t nb, float* y) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(src);
    for (int64_t i = 0; i < nb; ++i) y[i] = fp16_to_fp32(h[i]);
}

bool dequantize(int ggml_type, const uint8_t* src, int64_t n_elem, float* y) {
    BlockSpec s;
    if (!ggml_block_spec(ggml_type, &s)) return false;
    if (s.blk != 1 && (n_elem % s.blk) != 0) return false;
    const int64_t nb = n_elem / s.blk;
    switch (ggml_type) {
        case 0:  std::memcpy(y, src, size_t(n_elem) * 4); return true;
        case 1:  deq_f16(src, n_elem, y); return true;
        case 2:  deq_q4_0(src, nb, y); return true;
        case 3:  deq_q4_1(src, nb, y); return true;
        case 6:  deq_q5_0(src, nb, y); return true;
        case 7:  deq_q5_1(src, nb, y); return true;
        case 8:  deq_q8_0(src, nb, y); return true;
        case 9:  deq_q8_1(src, nb, y); return true;
        case 10: deq_q2_k(src, nb, y); return true;
        case 11: deq_q3_k(src, nb, y); return true;
        case 12: deq_q4_k(src, nb, y); return true;
        case 13: deq_q5_k(src, nb, y); return true;
        case 14: deq_q6_k(src, nb, y); return true;
        case 15: deq_q8_k(src, nb, y); return true;
        case 30: deq_bf16(src, n_elem, y); return true;
        default: return false;
    }
}

// ---------------------------------------------------------------------------
// GGUF 读取器（流式）
// ---------------------------------------------------------------------------
struct KvValue {
    uint32_t vtype = 0;
    bool is_array = false;
    bool b = false;
    uint32_t u32 = 0;
    uint64_t u64 = 0;
    float f32 = 0.0f;
    std::string s;
    // 数组内容。GGUF 里只有 tokenizer.ggml.tokens（字符串数组）和
    // tokenizer.ggml.token_type（int32 数组）需要保留，其余数组读完即丢。
    std::vector<std::string> strs;
    std::vector<int32_t> ints;
};

class GgufReader {
  public:
    ~GgufReader() { close(); }

    bool open(const char* path, std::string* err) {
        f_ = std::fopen(path, "rb");
        if (!f_) {
            *err = std::string("无法打开 GGUF 文件：") + path;
            return false;
        }
        std::fseek(f_, 0, SEEK_END);
        size_ = static_cast<int64_t>(std::ftell(f_));
        std::fseek(f_, 0, SEEK_SET);
        return true;
    }

    void close() {
        if (f_) {
            std::fclose(f_);
            f_ = nullptr;
        }
    }

    int64_t size() const { return size_; }
    bool read_bytes(void* dst, size_t n) { return std::fread(dst, 1, n, f_) == n; }
    bool skip(int64_t n) { return std::fseek(f_, long(n), SEEK_CUR) == 0; }
    bool seek(int64_t pos) { return std::fseek(f_, long(pos), SEEK_SET) == 0; }
    int64_t tell() const { return static_cast<int64_t>(std::ftell(f_)); }
    bool u32(uint32_t* v) { return read_bytes(v, 4); }
    bool u64(uint64_t* v) { return read_bytes(v, 8); }

    bool str(std::string* s) {
        uint64_t n = 0;
        if (!u64(&n)) return false;
        if (n > (1u << 20)) return false;   // 名字/模板级字符串，1 MB 足够
        s->assign(size_t(n), '\0');
        if (n && !read_bytes(&(*s)[0], size_t(n))) return false;
        return true;
    }

    // 读一个 kv 值。数组只跳过不物化（词表可能有 15 万项）。
    bool read_value(uint32_t vtype, KvValue* out) {
        out->vtype = vtype;
        out->is_array = false;
        switch (vtype) {
            case 0: case 1: case 7: {
                uint8_t b = 0;
                if (!read_bytes(&b, 1)) return false;
                out->u32 = b;
                out->b = (b != 0);
                return true;
            }
            case 2: case 3: {
                uint16_t b = 0;
                if (!read_bytes(&b, 2)) return false;
                out->u32 = b;
                return true;
            }
            case 4: case 5:
                return u32(&out->u32);
            case 6:
                return read_bytes(&out->f32, 4);
            case 8:
                return str(&out->s);
            case 10: case 11:
                return u64(&out->u64);
            case 12: {
                double d = 0;
                return read_bytes(&d, 8);
            }
            case 9: {
                out->is_array = true;
                uint32_t atype = 0;
                uint64_t alen = 0;
                if (!u32(&atype) || !u64(&alen)) return false;
                if (alen > (1ull << 32)) return false;
                for (uint64_t i = 0; i < alen; ++i) {
                    int64_t unit = 0;
                    switch (atype) {
                        case 0: case 1: case 7: unit = 1; break;
                        case 2: case 3: unit = 2; break;
                        case 4: case 5: {
                            // token_type 这类 int32 数组要留下来（判断哪些是特殊
                            // token 靠它）。读掉 4 字节后 continue，不再走 skip。
                            int32_t iv = 0;
                            if (!read_bytes(&iv, 4)) return false;
                            if (alen <= (1ull << 21)) out->ints.push_back(iv);
                            continue;
                        }
                        case 6: unit = 4; break;
                        case 10: case 11: case 12: unit = 8; break;
                        case 8: {
                            std::string tmp;
                            if (!str(&tmp)) return false;
                            // 词表与 merges 都是字符串数组，必须留下来
                            // （否则 .omniex 里就没有分词器了，见 omni_convert.h）。
                            // 上限 2M 条：GGUF 损坏时不要把内存吃光。
                            if (alen <= (1ull << 21)) out->strs.push_back(std::move(tmp));
                            break;
                        }
                        default:
                            return false;
                    }
                    if (unit && !skip(unit)) return false;
                }
                return true;
            }
            default:
                return false;
        }
    }

  private:
    FILE* f_ = nullptr;
    int64_t size_ = 0;
};

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;
    int64_t n_elem = 0;
    int64_t src_nbytes = 0;
};

int64_t align_up(int64_t v, int64_t a) {
    if (a <= 1) return v;
    return (v + a - 1) / a * a;
}

bool parse_header(GgufReader* rd, GgufInfo* info, std::vector<TensorInfo>* tensors,
                  int64_t* data_start, std::string* err) {
    char magic[4] = {0, 0, 0, 0};
    if (!rd->read_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        *err = "不是 GGUF 文件（magic 不匹配）";
        return false;
    }
    uint32_t ver = 0;
    if (!rd->u32(&ver)) { *err = "读取 GGUF 版本失败"; return false; }
    if (ver < 2) {
        *err = "GGUF 版本 " + std::to_string(ver) + " 太旧（需要 >= 2）";
        return false;
    }
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd->u64(&n_tensors) || !rd->u64(&n_kv)) { *err = "读取 GGUF 计数失败"; return false; }
    if (n_tensors == 0 || n_tensors > 100000 || n_kv > 100000) {
        *err = "GGUF 计数异常";
        return false;
    }

    std::string arch = "qwen2";
    uint32_t align = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        if (!rd->str(&key)) { *err = "读取 GGUF kv key 失败"; return false; }
        uint32_t vtype = 0;
        if (!rd->u32(&vtype)) { *err = "读取 GGUF kv 类型失败"; return false; }
        KvValue v;
        if (!rd->read_value(vtype, &v)) {
            *err = "解析 GGUF kv 失败，key=" + key;
            return false;
        }
        if (key == "general.architecture" && !v.s.empty()) {
            arch = v.s;
        } else if (key == "general.name") {
            info->name = v.s;
        } else if (key == "general.alignment" && v.u32 > 0) {
            align = v.u32;
        } else if (key == "tokenizer.ggml.tokens") {
            info->tokens = std::move(v.strs);
        } else if (key == "tokenizer.ggml.merges") {
            info->merges = std::move(v.strs);
        } else if (key == "tokenizer.ggml.token_type") {
            info->token_types = std::move(v.ints);
        } else if (key == "tokenizer.ggml.model") {
            info->tokenizer_model = v.s;
        } else if (key == "tokenizer.ggml.bos_token_id") {
            info->bos_id = int(v.u32);
        } else if (key == "tokenizer.ggml.eos_token_id") {
            info->eos_id = int(v.u32);
        } else if (key == "tokenizer.ggml.padding_token_id") {
            info->pad_id = int(v.u32);
        } else if (key == "tokenizer.ggml.pre") {
            info->tokenizer_pre = v.s;
        } else if (key == "tokenizer.chat_template") {
            info->chat_template = v.s;
        }
        // 结构参数：<arch>.<field>
        const size_t dot = key.find('.');
        if (dot == std::string::npos || v.is_array) continue;
        const std::string suffix = key.substr(dot + 1);
        if (suffix == "embedding_length")         info->hidden = int(v.u32);
        else if (suffix == "block_count")         info->n_layer = int(v.u32);
        else if (suffix == "attention.head_count") info->n_head = int(v.u32);
        else if (suffix == "attention.head_count_kv") info->n_kv_head = int(v.u32);
        else if (suffix == "attention.key_length") info->head_dim = int(v.u32);
        else if (suffix == "feed_forward_length") info->ffn = int(v.u32);
        else if (suffix == "vocab_size")          info->vocab = int(v.u32);
        else if (suffix == "rope.freq_base")      info->rope_theta = v.f32;
        else if (suffix == "attention.layer_norm_rms_epsilon") info->rms_eps = v.f32;
        else if (suffix == "tie_word_embeddings") info->tied_embeddings = v.b;
    }
    info->arch = arch;
    info->n_tensors = int(n_tensors);
    info->file_bytes = rd->size();

    // 张量目录
    tensors->reserve(size_t(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo t;
        if (!rd->str(&t.name)) { *err = "读取张量名失败"; return false; }
        uint32_t nd = 0;
        if (!rd->u32(&nd) || nd == 0 || nd > 4) { *err = "张量 " + t.name + " 维度数异常"; return false; }
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            if (!rd->u64(&t.dims[d])) { *err = "读取张量维度失败"; return false; }
        }
        if (!rd->u32(&t.type) || !rd->u64(&t.offset)) {
            *err = "读取张量信息失败：" + t.name;
            return false;
        }
        int64_t n = 1;
        for (uint32_t d = 0; d < nd; ++d) n *= int64_t(t.dims[d]);
        t.n_elem = n;
        BlockSpec spec;
        if (!ggml_block_spec(int(t.type), &spec)) {
            *err = "张量 " + t.name + " 的类型 " + std::to_string(t.type) + " 不支持";
            return false;
        }
        t.src_nbytes = (n + spec.blk - 1) / spec.blk * spec.bsz;
        // qwen3：每层多一对 QK-RMSNorm（attn_q_norm / attn_k_norm）。
        // 引擎不应用它 → 输出必然跑偏，所以这里只负责"发现"，由 arch 门禁决定要不要拦。
        if (t.name.find("attn_q_norm") != std::string::npos ||
            t.name.find("attn_k_norm") != std::string::npos) {
            info->has_qk_norm = true;
        }
        tensors->push_back(t);
    }
    *data_start = align_up(rd->tell(), int64_t(align));
    if (info->vocab == 0 && !info->tokens.empty()) {
        info->vocab = int(info->tokens.size());
    }
    if (info->vocab == 0) {
        for (const auto& t : *tensors) {
            if (t.name == "token_embd.weight" || t.name == "tok_embeddings.weight") {
                if (!t.dims.empty()) info->vocab = int(t.dims[0]);
                break;
            }
        }
    }
    if (info->head_dim == 0 && info->n_head > 0) {
        info->head_dim = info->hidden / info->n_head;
    }
    if (info->n_kv_head <= 0) info->n_kv_head = info->n_head;

    // 类型分布摘要
    {
        std::vector<std::pair<std::string, int>> counts;
        for (const auto& t : *tensors) {
            BlockSpec spec;
            ggml_block_spec(int(t.type), &spec);
            bool found = false;
            for (auto& c : counts) {
                if (c.first == spec.name) {
                    c.second++;
                    found = true;
                    break;
                }
            }
            if (!found) counts.push_back({spec.name, 1});
        }
        std::string s;
        for (size_t i = 0; i < counts.size(); ++i) {
            if (i) s += ", ";
            s += counts[i].first + "=" + std::to_string(counts[i].second);
        }
        info->type_summary = s;
    }

    if (info->n_layer <= 0 || info->hidden <= 0 || info->n_head <= 0) {
        *err = "GGUF 缺少结构参数（block_count / embedding_length / attention.head_count）";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// 名字映射 / 角色
// ---------------------------------------------------------------------------
uint32_t role_of(const std::string& oname) {
    if (oname == "tok_embeddings.weight") return kRoleEmbed;
    if (oname == "output.weight") return kRoleLmHead;
    if (oname == "output_norm.weight") return kRoleOutputNorm;
    const size_t p = oname.find('.');
    if (p == std::string::npos) return kRoleUnknown;
    const std::string part = oname.substr(p + 1, oname.rfind('.') - p - 1);
    if (part == "attn_q") return kRoleAttnQ;
    if (part == "attn_k") return kRoleAttnK;
    if (part == "attn_v") return kRoleAttnV;
    if (part == "attn_o") return kRoleAttnO;
    if (part == "attn_norm") return kRoleAttnNorm;
    if (part == "ffn_norm") return kRoleFfnNorm;
    if (part == "ffn_gate") return kRoleFfnGate;
    if (part == "ffn_up") return kRoleFfnUp;
    if (part == "ffn_down") return kRoleFfnDown;
    return kRoleUnknown;
}

// 把任意字节串变成合法 JSON 字符串。
//
// 为什么要做 UTF-8 校验：GGUF 的词表里含 byte-fallback token（例如单个 0x80），
// 这些字节本身不是合法 UTF-8。原样抄进 META 会让 Android 的 org.json 在解析
// **整个 META** 时抛异常，于是 Tokenizer.fromMeta 返回 null、退化成逐字节模式
// —— 表现就是"模型能加载、能吐 token，但输出全是乱码"。
// 非法字节统一替换成 U+FFFD（EF BF BD），至少保证 META 可解析。
std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '"':  o += "\\\""; ++i; continue;
            case '\\': o += "\\\\"; ++i; continue;
            case '\n': o += "\\n";  ++i; continue;
            case '\r': o += "\\r";  ++i; continue;
            case '\t': o += "\\t";  ++i; continue;
            default: break;
        }
        if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            o += buf;
            ++i;
            continue;
        }
        if (c < 0x80) {
            o += char(c);
            ++i;
            continue;
        }
        size_t len = 0;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        bool ok = (len > 0) && (i + len <= n);
        if (ok) {
            for (size_t k = 1; k < len; ++k) {
                if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) { ok = false; break; }
            }
        }
        if (ok) {
            o.append(s, i, len);
            i += len;
        } else {
            o += "\xEF\xBF\xBD";
            ++i;
        }
    }
    return o;
}

// 带引号的 JSON 字符串字面量。
// 注意 json_escape 只做转义、不加引号（老的调用点都自己拼 "..."），
// 拼 vocab 的键时如果忘了加引号，产出的就是 {tok0:0} —— 整个 META 变成
// 非法 JSON，Android 侧 org.json 直接抛异常，分词器静默退化。
std::string json_str(const std::string& s) { return "\"" + json_escape(s) + "\""; }

std::string utc_now() {    std::time_t t = std::time(nullptr);
    std::tm tmv;
#if defined(_WIN32)
    gmtime_s(&tmv, &t);
#else
    gmtime_r(&t, &tmv);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tmv);
    return std::string(buf);
}

struct PlanItem {
    std::string oname;
    uint32_t role = 0;
    DType out_dtype = DType::Q4_0;
    int64_t n_elem = 0;
    int64_t out_nbytes = 0;
    int64_t src_offset = 0;      // 相对 data_start
    int64_t src_nbytes = 0;
    uint32_t ggml_type = 0;
    bool requant = false;
};

int64_t encoded_nbytes(DType dt, int64_t n_elem) {
    switch (dt) {
        case DType::F32: return n_elem * 4;
        case DType::F16: return n_elem * 2;
        case DType::Q4_0: return (n_elem / 32) * 18;
        case DType::Q8_0: return (n_elem / 32) * 34;
    }
    return 0;
}

}  // namespace

// ---------------------------------------------------------------------------
// 公开 API
// ---------------------------------------------------------------------------
std::string map_tensor_name(const std::string& gguf_name) {
    // embedding：GGUF 叫 token_embd.weight，引擎找 tok_embeddings.weight
    if (gguf_name == "token_embd.weight") return "tok_embeddings.weight";
    // 层内 attn_output -> attn_o
    if (gguf_name.compare(0, 4, "blk.") == 0) {
        const size_t p = gguf_name.find(".attn_output.");
        if (p != std::string::npos) {
            return gguf_name.substr(0, p) + ".attn_o." + gguf_name.substr(p + 13);
        }
    }
    return gguf_name;
}

void expected_tensor_names(int n_layer, std::string* out_names) {
    out_names->clear();
    *out_names += "tok_embeddings.weight\n";
    *out_names += "output_norm.weight\n";
    *out_names += "output.weight\n";   // tied 时允许缺失
    static const char* kParts[9] = {"attn_q", "attn_k", "attn_v", "attn_o", "attn_norm",
                                    "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"};
    for (int l = 0; l < n_layer; ++l) {
        for (const char* p : kParts) {
            *out_names += "blk." + std::to_string(l) + "." + p + ".weight\n";
        }
    }
}

// ---------------------------------------------------------------------------
// 架构门禁：引擎到底能"算对"哪些架构。
//
// 为什么必须有这一层（这是"换个模型就说梦话"的根因之一）：
//   引擎实现的是一套**具体**结构 —— token_embd + 每层
//   attn_q/k/v/o + attn_norm + ffn_norm + SwiGLU(ffn_gate/up/down)
//   + RMSNorm + RoPE。只要某个模型和这套结构有差别，算子照样跑完、
//   数字照样出来，只是**语义错了**，用户看到的就是"说梦话"。
//   更糟的是张量名可能刚好凑齐（gemma 就有 attn_norm/ffn_norm/ffn_gate/up/down），
//   于是"缺少张量"的自检也拦不住它。
//
// 所以这里显式列出白名单；不在名单里的一律拒绝，并把原因说清楚。
// 这比"先跑起来再说"诚实：宁可当场报错，也不产出一个能加载但胡说的模型。
// ---------------------------------------------------------------------------
bool arch_supported(const GgufInfo& info, std::string* why) {
    if (why) why->clear();
    const std::string& a = info.arch;
    auto refuse = [&](const std::string& msg) {
        if (why) *why = msg;
        return false;
    };

    if (a == "qwen2" || a == "llama") {
        // llama 系（含 llama-3.x、mistral 的大多数转换产物）：结构就是引擎实现的那一套。
        // 注意 tokenizer 另有一道门禁（SentencePiece 类分词器 App 侧不支持）。
        return true;
    }
    if (a == "qwen3") {
        if (!info.has_qk_norm) return refuse("qwen3 里没找到 attn_q_norm/attn_k_norm，文件结构异常");
        return refuse("qwen3 的每层多了 QK-RMSNorm（对 q/k 按 head_dim 归一化），"
                      "引擎还没有这个算子。缺了它不会报错，只会输出错——所以先拦住。"
                      "可以用 qwen2.5 系列，或等这个算子补上");
    }
    if (a == "gemma" || a == "gemma2" || a == "gemma3") {
        return refuse("gemma 系用 GeGLU 而不是 SwiGLU，还多了 pre_ffn_norm/post_attention_norm 与"
                      "embedding 缩放（gemma2 另有 attention softcapping）。"
                      "名字能对上，数学不一样，直接跑会胡说");
    }
    if (a == "phi3" || a == "phi2") {
        return refuse("phi 系的 qkv 是融合张量（attn_qkv），部分版本还用 partial RoPE，"
                      "与引擎的张量布局不一致");
    }
    if (a == "deepseek2" || a == "deepseek3") {
        return refuse("DeepSeek 用 MLA（低秩 KV 压缩），引擎的 KV cache 布局不适用");
    }
    if (a == "glm4" || a == "chatglm" || a == "internlm2" || a == "baichuan") {
        return refuse("该架构的 norm / FFN 结构与引擎实现不同（名字像、数学不一样）");
    }
    return refuse("未验证过的架构 \"" + a + "\"：引擎只实现了 llama / qwen2 这一套结构。"
                  "硬转出来会是「能加载但胡说」的模型，所以这里直接拦下");
}

bool probe_gguf(const char* gguf_path, GgufInfo* out, std::string* err) {
    if (!gguf_path || !out || !err) return false;
    GgufReader rd;
    if (!rd.open(gguf_path, err)) return false;
    std::vector<TensorInfo> tensors;
    int64_t data_start = 0;
    GgufInfo info;
    if (!parse_header(&rd, &info, &tensors, &data_start, err)) return false;
    *out = info;
    return true;
}

bool convert_gguf(const char* gguf_path, const char* omniex_path,
                  ConvertTarget target, ConvertResult* out, std::string* err,
                  ConvertProgress cb, void* user, bool verbose) {
    if (!gguf_path || !omniex_path || !out || !err) return false;
    err->clear();

    GgufReader rd;
    if (!rd.open(gguf_path, err)) return false;
    std::vector<TensorInfo> tensors;
    int64_t data_start = 0;
    GgufInfo info;
    if (!parse_header(&rd, &info, &tensors, &data_start, err)) return false;

    // 架构门禁：不支持就当场失败，而不是产出一个"能加载但胡说"的 .omniex
    {
        std::string why;
        if (!arch_supported(info, &why)) {
            *err = "架构不支持（" + info.arch + "）：" + why;
            return false;
        }
    }

    // ---- 规划：决定每张量的输出类型与字节数 ----
    std::vector<PlanItem> plan;
    plan.reserve(tensors.size());
    for (const auto& t : tensors) {
        PlanItem p;
        p.oname = map_tensor_name(t.name);
        p.role = role_of(p.oname);
        p.n_elem = t.n_elem;
        p.src_offset = int64_t(t.offset);
        p.src_nbytes = t.src_nbytes;
        p.ggml_type = t.type;
        DType pass;
        if (passthrough_dtype(int(t.type), &pass)) {
            p.out_dtype = pass;
            p.requant = false;
        } else {
            if ((t.n_elem % 32) != 0) {
                *err = "张量 " + t.name + " 元素数 " + std::to_string(t.n_elem) +
                       " 不是 32 的倍数，无法重编码为 Q4_0/Q8_0";
                return false;
            }
            p.out_dtype = (target == ConvertTarget::kQ8_0) ? DType::Q8_0 : DType::Q4_0;
            p.requant = true;
        }
        p.out_nbytes = encoded_nbytes(p.out_dtype, p.n_elem);
        if (p.out_nbytes <= 0) {
            *err = "张量 " + t.name + " 的输出字节数计算失败";
            return false;
        }
        plan.push_back(p);
    }

    // ---- 自检：引擎会找的名字一个都不能缺 ----
    {
        std::unordered_set<std::string> have;
        for (const auto& p : plan) have.insert(p.oname);
        std::string all;
        expected_tensor_names(info.n_layer, &all);
        std::vector<std::string> missing;
        size_t pos = 0;
        while (pos < all.size()) {
            size_t nl = all.find('\n', pos);
            if (nl == std::string::npos) nl = all.size();
            const std::string nm = all.substr(pos, nl - pos);
            if (!nm.empty() && have.find(nm) == have.end()) missing.push_back(nm);
            pos = nl + 1;
        }
        // output.weight 在 tied 时可以缺失（引擎会复用 embedding）
        if (missing.size() == 1 && missing[0] == "output.weight") missing.clear();
        if (!missing.empty()) {
            *err = "缺少引擎需要的张量：" + missing[0];
            if (missing.size() > 1) *err += "（共 " + std::to_string(missing.size()) + " 个）";
            return false;
        }
    }

    // ---- 规划 meta 与布局 ----
    const int n = int(plan.size());
    const int64_t dir_offset = int64_t(kHeaderBytes);  // meta 紧随 header
    // meta 先按占位 sha 生成一次，用于算长度；payload 算完再重写
    auto build_meta = [&](const std::string& sha) {
        std::string m;
        m += "{\"arch\":\"" + json_escape(info.arch) + "\"";
        m += ",\"source\":\"" + json_escape(gguf_path) + "\"";
        m += ",\"source_format\":\"gguf\"";
        m += ",\"created\":\"" + utc_now() + "\"";
        m += ",\"quant\":{\"default\":\"";
        m += (target == ConvertTarget::kQ8_0 ? "q8_0" : "q4_0");
        m += "\",\"embed\":\"q8_0\",\"lm_head\":\"q8_0\",\"norm\":\"f32\"}";
        char num[64];
        std::snprintf(num, sizeof(num), "%.9g", double(info.rope_theta));
        m += ",\"rope_theta\":" + std::string(num);
        m += ",\"tied_embeddings\":";
        m += info.tied_embeddings ? "true" : "false";
        // ---- 影响"换个模型还能不能说人话"的字段 ----
        //
        // rms_eps：引擎的 RMSNorm 以前写死 1e-6，只对 qwen 系成立（llama-2/3 是 1e-5）。
        // pre：llama.cpp 的预切分方言（qwen2 / llama3 / gpt2 ...），决定切分正则。
        // chat_template：GGUF 里的 Jinja 原文 —— 这个模型到底怎么对话，权威答案在这里，
        //   而不在"我们记得的家族名"里。App 侧据此挑模板，挑不到就明确报错。
        {
            char eps[64];
            std::snprintf(eps, sizeof(eps), "%.9g", double(info.rms_eps));
            m += ",\"rms_eps\":" + std::string(eps);
        }
        if (!info.tokenizer_pre.empty()) {
            m += ",\"tokenizer_pre\":\"" + json_escape(info.tokenizer_pre) + "\"";
        }
        if (!info.chat_template.empty()) {
            m += ",\"chat_template\":" + json_str(info.chat_template);
        }
        if (info.has_qk_norm) {
            m += ",\"qk_norm\":true";
        }
        // ---- 分词器 ----
        //
        // 形状必须与 android_app 的 Tokenizer.fromMeta 对齐：
        //   {"tokenizer":{"json":{"model":{"vocab":{tok:id,...},"merges":[...]},
        //                          "added_tokens":[{"content":...,"id":...}]}}}
        // 以前这里只写了一个 vocab 数字，App 解析不到词表就会静默退化到
        // "每个字节一个 token" 的占位分词器 —— 模型能加载、能出 token，输出是乱码。
        m += ",\"tokenizer\":{\"vocab\":";
        m += std::to_string(info.tokens.empty() ? size_t(info.vocab) : info.tokens.size());
        m += ",\"model_type\":\"";
        m += json_escape(info.tokenizer_model.empty() ? std::string("gpt2") : info.tokenizer_model);
        m += "\"";
        if (!info.tokens.empty()) {
            m += ",\"json\":{\"model\":{\"type\":\"BPE\",\"vocab\":{";
            for (size_t i = 0; i < info.tokens.size(); ++i) {
                if (i) m += ",";
                m += json_str(info.tokens[i]);
                m += ":";
                m += std::to_string(i);
            }
            m += "}";
            if (!info.merges.empty()) {
                m += ",\"merges\":[";
                for (size_t i = 0; i < info.merges.size(); ++i) {
                    if (i) m += ",";
                    m += json_str(info.merges[i]);
                }
                m += "]";
            }
            m += "}";
            // added_tokens：GGUF 的 token_type 里 2=control、3=user_defined 就是特殊 token
            std::string added;
            int n_added = 0;
            if (info.token_types.size() == info.tokens.size()) {
                for (size_t i = 0; i < info.tokens.size(); ++i) {
                    const int tt = info.token_types[i];
                    if (tt != 2 && tt != 3) continue;
                    if (n_added++) added += ",";
                    added += "{\"content\":" + json_str(info.tokens[i]) +
                             ",\"id\":" + std::to_string(i) + "}";
                }
            } else {
                auto add_id = [&](int id) {
                    if (id < 0 || size_t(id) >= info.tokens.size()) return;
                    if (n_added++) added += ",";
                    added += "{\"content\":" + json_str(info.tokens[size_t(id)]) +
                             ",\"id\":" + std::to_string(id) + "}";
                };
                add_id(info.bos_id);
                add_id(info.eos_id);
                add_id(info.pad_id);
            }
            if (n_added) m += ",\"added_tokens\":[" + added + "]";
            m += "}";
        }
        // 特殊 token id 另外平铺一份：JNI 的 parse_eos_from_meta 直接找
        // "eos_token_id"，它是终止生成的依据，不能只藏在 added_tokens 里。
        {
            bool first_sp = true;
            auto sp = [&](const char* k, int v) {
                if (v < 0) return;
                m += first_sp ? ",\"special_tokens\":{" : ",";
                first_sp = false;
                m += std::string("\"") + k + "\":" + std::to_string(v);
            };
            sp("bos_token_id", info.bos_id);
            sp("eos_token_id", info.eos_id);
            sp("pad_token_id", info.pad_id);
            if (!first_sp) m += "}";
        }
        m += "}";
        m += ",\"gguf\":{\"architecture\":\"" + json_escape(info.arch) + "\"";
        m += ",\"name\":\"" + json_escape(info.name) + "\"";
        m += ",\"type_summary\":\"" + json_escape(info.type_summary) + "\"}";
        m += ",\"requantized_tensors\":" + std::to_string(
                 [&] { int c = 0; for (const auto& p : plan) if (p.requant) ++c; return c; }());
        m += ",\"payload_sha256\":\"" + sha + "\"";
        m += "}";
        return m;
    };
    std::string meta_ph = build_meta(std::string(64, '0'));
    const int64_t meta_len = int64_t(meta_ph.size());
    const int64_t dir_len = int64_t(kEntryBytes) * n;
    const int64_t data_offset = align_up(dir_offset + meta_len + dir_len, int64_t(kAlign));

    // ---- 写文件（先 payload，再回填 header/meta/dir）----
    const std::string tmp_path = std::string(omniex_path) + ".part";
    FILE* w = std::fopen(tmp_path.c_str(), "wb+");
    if (!w) {
        *err = std::string("无法创建输出文件：") + tmp_path;
        return false;
    }

    Sha256 sha;
    std::vector<int64_t> offsets(size_t(n), 0);
    std::vector<uint8_t> srcbuf;
    std::vector<float> fbuf;
    std::vector<block_q4_0> q4buf;
    std::vector<block_q8_0> q8buf;
    int64_t pos = data_offset;
    int n_pass = 0, n_req = 0;
    bool ok = true;

    if (std::fseek(w, long(data_offset), SEEK_SET) != 0) {
        std::fclose(w);
        *err = "输出文件无法定位到 data_offset";
        return false;
    }

    for (int i = 0; i < n && ok; ++i) {
        const PlanItem& p = plan[i];
        const TensorInfo& t = tensors[size_t(i)];
        offsets[size_t(i)] = pos;

        // 读源数据
        if (!rd.seek(data_start + p.src_offset)) {
            *err = "读取张量失败（seek）：" + t.name;
            ok = false;
            break;
        }
        srcbuf.resize(size_t(p.src_nbytes));
        if (!rd.read_bytes(srcbuf.data(), size_t(p.src_nbytes))) {
            *err = "读取张量失败（read）：" + t.name + "，需要 " +
                   std::to_string(p.src_nbytes) + " 字节（文件可能被截断）";
            ok = false;
            break;
        }

        // 转换
        const uint8_t* payload = srcbuf.data();
        int64_t payload_bytes = p.src_nbytes;
        if (p.requant) {
            fbuf.resize(size_t(p.n_elem));
            if (!dequantize(int(p.ggml_type), srcbuf.data(), p.n_elem, fbuf.data())) {
                *err = "反量化失败：" + t.name;
                ok = false;
                break;
            }
            if (p.out_dtype == DType::Q8_0) {
                q8buf.resize(size_t(p.n_elem / 32));
                quantize_row_q8_0(fbuf.data(), q8buf.data(), p.n_elem);
                payload = reinterpret_cast<const uint8_t*>(q8buf.data());
                payload_bytes = int64_t(q8buf.size() * sizeof(block_q8_0));
            } else {
                q4buf.resize(size_t(p.n_elem / 32));
                quantize_row_q4_0(fbuf.data(), q4buf.data(), p.n_elem);
                payload = reinterpret_cast<const uint8_t*>(q4buf.data());
                payload_bytes = int64_t(q4buf.size() * sizeof(block_q4_0));
            }
            if (payload_bytes != p.out_nbytes) {
                *err = "内部错误：" + t.name + " 编码长度 " + std::to_string(payload_bytes) +
                       " != 规划的 " + std::to_string(p.out_nbytes);
                ok = false;
                break;
            }
            ++n_req;
        } else {
            ++n_pass;
        }

        // 写 + 哈希
        if (std::fwrite(payload, 1, size_t(payload_bytes), w) != size_t(payload_bytes)) {
            *err = "写输出文件失败（磁盘满？）：" + p.oname;
            ok = false;
            break;
        }
        sha.update(payload, size_t(payload_bytes));
        pos += payload_bytes;
        const int64_t pad = align_up(pos, int64_t(kAlign)) - pos;
        if (pad > 0) {
            static const uint8_t zeros[64] = {0};
            if (std::fwrite(zeros, 1, size_t(pad), w) != size_t(pad)) {
                *err = "写对齐填充失败";
                ok = false;
                break;
            }
            pos += pad;
        }

        if (cb && ((i + 1) % 4 == 0 || i + 1 == n)) cb("转换张量", i + 1, n, user);
        if (verbose && ((i + 1) % 32 == 0 || i + 1 == n)) {
            std::printf("[convert]   %d/%d  %s\n", i + 1, n, p.oname.c_str());
        }
    }

    if (!ok) {
        std::fclose(w);
        std::remove(tmp_path.c_str());
        return false;
    }

    // ---- 回填 header / meta / dir ----
    const std::string sha_hex = sha.hex();
    const std::string meta = build_meta(sha_hex);
    uint8_t head[kHeaderBytes];
    std::memset(head, 0, sizeof(head));
    std::memcpy(head, "OMNIEX\0\1", 8);
    auto put32 = [&](size_t off, uint32_t v) { std::memcpy(head + off, &v, 4); };
    auto put64 = [&](size_t off, uint64_t v) { std::memcpy(head + off, &v, 8); };
    put32(8, 1);                                          // version
    put32(12, 0b011u);                                    // flags: meta + quantized
    put32(16, info.arch == "llama" ? 2u : (info.arch == "qwen2" ? 1u : 3u));
    put32(20, uint32_t(info.n_layer));
    put32(24, uint32_t(info.n_head));
    put32(28, uint32_t(info.n_kv_head));
    put32(32, uint32_t(info.head_dim));
    put32(36, uint32_t(info.hidden));
    put32(40, uint32_t(n));
    put32(44, 0);
    put64(48, uint64_t(meta.size()));
    put64(56, uint64_t(kHeaderBytes));
    put64(64, uint64_t(data_offset));
    {
        const float rt = info.rope_theta;
        std::memcpy(head + 72, &rt, 4);
        put32(76, uint32_t(info.vocab));
    }

    bool back_ok = true;
    if (std::fseek(w, 0, SEEK_SET) != 0) back_ok = false;
    if (back_ok && std::fwrite(head, 1, sizeof(head), w) != sizeof(head)) back_ok = false;
    if (back_ok && std::fwrite(meta.data(), 1, meta.size(), w) != meta.size()) back_ok = false;

    if (back_ok) {
        // 目录条目
        std::vector<uint8_t> dir(size_t(dir_len), 0);
        for (int i = 0; i < n; ++i) {
            const PlanItem& p = plan[i];
            uint8_t* e = dir.data() + size_t(kEntryBytes) * size_t(i);
            const std::string nm = p.oname.size() > 27 ? p.oname.substr(0, 27) : p.oname;
            std::memcpy(e, nm.data(), nm.size());
            auto w32 = [&](size_t off, uint32_t v) { std::memcpy(e + off, &v, 4); };
            auto w64 = [&](size_t off, uint64_t v) { std::memcpy(e + off, &v, 8); };
            w32(28, static_cast<uint32_t>(p.out_dtype));
            w32(32, p.role);
            w64(36, uint64_t(p.n_elem));
            w64(44, uint64_t(offsets[size_t(i)]));
            w64(52, uint64_t(p.out_nbytes));
            const uint16_t gs = (p.out_dtype == DType::Q4_0 || p.out_dtype == DType::Q8_0) ? 32 : 0;
            std::memcpy(e + 60, &gs, 2);
            std::memcpy(e + 62, "\0\0", 2);
        }
        if (std::fseek(w, long(dir_offset + meta_len), SEEK_SET) != 0) back_ok = false;
        if (back_ok && std::fwrite(dir.data(), 1, dir.size(), w) != dir.size()) back_ok = false;
    }

    if (std::fclose(w) != 0) back_ok = false;
    if (!back_ok) {
        std::remove(tmp_path.c_str());
        *err = "回填 header/meta/directory 失败";
        return false;
    }

    // 原子替换
    std::remove(omniex_path);
    if (std::rename(tmp_path.c_str(), omniex_path) != 0) {
        std::remove(tmp_path.c_str());
        *err = std::string("重命名失败：") + omniex_path;
        return false;
    }

    out->n_tensors = n;
    out->n_passthrough = n_pass;
    out->n_requantized = n_req;
    out->out_bytes = pos;
    out->arch = info.arch;
    out->type_summary = info.type_summary;
    if (cb) cb("完成", n, n, user);
    return true;
}

}  // namespace omni
