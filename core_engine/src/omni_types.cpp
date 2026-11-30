// core_engine/src/omni_types.cpp
#include "omni/omni_types.h"

#include <cstdlib>

// Windows 上（MSVC 和 MinGW 都一样）用 _aligned_malloc/_aligned_free：
// MinGW 不提供 posix_memalign，这正是第一次交叉编译时才暴露的问题。
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace omni {

void* aligned_alloc_bytes(size_t bytes, size_t align) {
#if defined(_WIN32)
    return _aligned_malloc(bytes, align);
#else
    const size_t n = (bytes + align - 1) / align * align;
    void* p = nullptr;
    if (posix_memalign(&p, align, n) != 0) return nullptr;
    return p;
#endif
}

void aligned_free(void* ptr) {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

Arena::Arena(size_t bytes) {
    cap_ = (bytes + kAlign - 1) / kAlign * kAlign;
    base_ = static_cast<uint8_t*>(aligned_alloc_bytes(cap_, kAlign));
}

Arena::~Arena() { aligned_free(base_); }

void* Arena::alloc(size_t bytes, size_t align) {
    // 对齐要针对"返回的绝对地址"，不能只对齐 offset：
    // base_ 只保证 kAlign(64) 对齐，所以请求 128 对齐时 off 必须补上 base_ 的余量。
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base_);
    const size_t misalign = static_cast<size_t>((align - ((base_addr + used_) % align)) % align);
    const size_t off = used_ + misalign;
    if (off + bytes > cap_) return nullptr;      // 调用方应据此打印 "arena 不足" 并调大预算
    used_ = off + bytes;
    return base_ + off;
}

}  // namespace omni
