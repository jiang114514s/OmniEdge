// core_engine/include/omni/omni_types.h
// -----------------------------------------------------------------------------
// OmniEdge 基础类型：量化 block 布局、fp16 转换、对齐分配。
// 这个文件是"数值语义的宪法"：Python 侧 convert.py 与 desktop_train 必须与之逐位一致。
// 没有任何第三方依赖，可单独拿去跑单元测试。
// -----------------------------------------------------------------------------
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>

namespace omni {

constexpr int kQK = 32;              // 量化分组大小（Q4_0/Q8_0 固定 32）
constexpr int kAlign = 64;           // payload 对齐，与 .omniex 一致

enum class DType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 3,
};

enum class Role : uint32_t {
    Unknown = 0, Embed = 1, LmHead = 2, AttnQ = 3, AttnK = 4, AttnV = 5,
    AttnO = 6, AttnNorm = 7, FfnNorm = 8, FfnGate = 9, FfnUp = 10,
    FfnDown = 11, OutputNorm = 12,
};

// Q4_0: 32 个权重 -> 18 字节。d 为 fp16 位模式（与 llama.cpp 内存布局一致）。
struct block_q4_0 {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 必须是 18 字节，否则 .omniex 布局不兼容");

// Q8_0: 32 个权重 -> 34 字节。
struct block_q8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 必须是 34 字节");

// ---------------------------------------------------------------------------
// fp16 <-> fp32（不依赖 _cvtss_sh，纯整数位运算，ARM/x86 通吃）
// ---------------------------------------------------------------------------
inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) {
            f = sign;                                  // +/-0
        } else {                                       // subnormal
            int e = -1;
            uint32_t m = man;
            do { ++e; m <<= 1; } while ((m & 0x400u) == 0);
            f = sign | ((127 - 15 - e) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (man << 13);          // inf / nan
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline uint16_t fp32_to_fp16(float v) {
    uint32_t f;
    std::memcpy(&f, &v, sizeof(f));
    const uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = f & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);          // 下溢按 0 处理（量化 scale 不会这么小）
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (man >> 13));
}

// ---------------------------------------------------------------------------
// 对齐分配：decode 热路径不能出现 malloc 抖动，所以 arena 一次分配、切块使用。
// ---------------------------------------------------------------------------
void* aligned_alloc_bytes(size_t bytes, size_t align = kAlign);
void aligned_free(void* ptr);

class Arena {
public:
    explicit Arena(size_t bytes);
    ~Arena();
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

    void* alloc(size_t bytes, size_t align = kAlign);
    void reset() { used_ = 0; }
    size_t used() const { return used_; }
    size_t capacity() const { return cap_; }

private:
    uint8_t* base_ = nullptr;
    size_t cap_ = 0;
    size_t used_ = 0;
};

}  // namespace omni
