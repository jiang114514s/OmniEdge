// core_engine/src/omni_types.cpp
#include "omni/omni_types.h"

#include <cstdlib>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace omni {

void* aligned_alloc_bytes(size_t bytes, size_t align) {
#if defined(_MSC_VER)
    return _aligned_malloc(bytes, align);
#else
    const size_t n = (bytes + align - 1) / align * align;
    void* p = nullptr;
    if (posix_memalign(&p, align, n) != 0) return nullptr;
    return p;
#endif
}

void aligned_free(void* ptr) {
#if defined(_MSC_VER)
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
    const size_t off = (used_ + align - 1) / align * align;
    if (off + bytes > cap_) return nullptr;      // 调用方应据此打印 "arena 不足" 并调大预算
    used_ = off + bytes;
    return base_ + off;
}

}  // namespace omni
