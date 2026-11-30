// core_engine/include/omni/omni_loader.h
// -----------------------------------------------------------------------------
// .omniex 加载器：mmap 零拷贝 + 目录解析。
//
// 关键点：
//   * 不做 "加载模型" 这一步：整个文件 mmap 成只读页，张量指针 = base + offset。
//   * 冷启动用 madvise(MADV_WILLNEED) 分段预取，避免一次性卡住主线程。
//   * Windows 走 CreateFileMapping（桌面端调试用），行为与 POSIX 分支一致。
// -----------------------------------------------------------------------------
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "omni/omni_types.h"

namespace omni {

struct OmniHeader {
    uint32_t version = 0;
    uint32_t flags = 0;
    uint32_t arch_id = 0;
    uint32_t n_layer = 0;
    uint32_t n_head = 0;
    uint32_t n_kv_head = 0;
    uint32_t head_dim = 0;
    uint32_t hidden = 0;
    uint32_t n_tensors = 0;
    uint64_t meta_len = 0;
    uint64_t meta_offset = 0;
    uint64_t data_offset = 0;
    float rope_theta = 0.0f;
    uint32_t vocab_size = 0;
};

struct TensorView {
    std::string name;
    DType dtype = DType::F32;
    Role role = Role::Unknown;
    uint64_t n_elem = 0;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    uint16_t group_size = 0;
    const void* data = nullptr;      // base + offset
};

class OmniFile {
public:
    OmniFile() = default;
    ~OmniFile();
    OmniFile(const OmniFile&) = delete;
    OmniFile& operator=(const OmniFile&) = delete;

    bool open(const std::string& path, std::string* err);
    void close();

    const OmniHeader& header() const { return header_; }
    const std::vector<TensorView>& tensors() const { return tensors_; }
    const TensorView* find(const std::string& name) const;
    const char* meta_json() const { return meta_; }
    uint64_t meta_size() const { return header_.meta_len; }
    size_t file_size() const { return size_; }

    // 预取某张量所在页（prefill 前按层预取，比一次性 POPULATE 更平滑）
    void prefetch(const TensorView& t) const;

private:
    bool parse(std::string* err);

    OmniHeader header_;
    std::vector<TensorView> tensors_;
    const char* meta_ = nullptr;
    void* map_ = nullptr;
    size_t size_ = 0;
#if defined(_WIN32)
    void* file_handle_ = nullptr;
    void* map_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

const char* dtype_name(DType t);
const char* role_name(Role r);

}  // namespace omni
