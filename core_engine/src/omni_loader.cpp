// core_engine/src/omni_loader.cpp
#include "omni/omni_loader.h"

#include <cstdio>
#include <cstring>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace omni {
namespace {

constexpr size_t kHeaderSize = 256;
constexpr size_t kEntrySize = 64;

template <typename T>
T read_at(const uint8_t* base, size_t off) {
    T v;
    std::memcpy(&v, base + off, sizeof(T));
    return v;
}

}  // namespace

const char* dtype_name(DType t) {
    switch (t) {
        case DType::F32: return "f32";
        case DType::F16: return "f16";
        case DType::Q4_0: return "q4_0";
        case DType::Q8_0: return "q8_0";
    }
    return "?";
}

const char* role_name(Role r) {
    switch (r) {
        case Role::Embed: return "embed";
        case Role::LmHead: return "lm_head";
        case Role::AttnQ: return "attn_q";
        case Role::AttnK: return "attn_k";
        case Role::AttnV: return "attn_v";
        case Role::AttnO: return "attn_o";
        case Role::AttnNorm: return "attn_norm";
        case Role::FfnNorm: return "ffn_norm";
        case Role::FfnGate: return "ffn_gate";
        case Role::FfnUp: return "ffn_up";
        case Role::FfnDown: return "ffn_down";
        case Role::OutputNorm: return "output_norm";
        default: return "unknown";
    }
}

OmniFile::~OmniFile() { close(); }

bool OmniFile::open(const std::string& path, std::string* err) {
    close();
#if defined(_WIN32)
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        if (err) *err = "打不开文件: " + path;
        return false;
    }
    LARGE_INTEGER li;
    GetFileSizeEx(fh, &li);
    size_ = static_cast<size_t>(li.QuadPart);
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        CloseHandle(fh);
        if (err) *err = "CreateFileMapping 失败";
        return false;
    }
    map_ = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!map_) {
        CloseHandle(mh);
        CloseHandle(fh);
        if (err) *err = "MapViewOfFile 失败";
        return false;
    }
    file_handle_ = fh;
    map_handle_ = mh;
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "打不开文件: " + path;
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        ::close(fd);
        if (err) *err = "fstat 失败";
        return false;
    }
    size_ = static_cast<size_t>(st.st_size);
    void* m = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) {
        ::close(fd);
        if (err) *err = "mmap 失败";
        return false;
    }
    map_ = m;
    fd_ = fd;
    // 先只预取 header，payload 按层懒加载（见 prefetch）
    ::madvise(map_, kHeaderSize, MADV_WILLNEED);
#endif
    return parse(err);
}

void OmniFile::close() {
#if defined(_WIN32)
    if (map_) { UnmapViewOfFile(map_); map_ = nullptr; }
    if (map_handle_) { CloseHandle(static_cast<HANDLE>(map_handle_)); map_handle_ = nullptr; }
    if (file_handle_) { CloseHandle(static_cast<HANDLE>(file_handle_)); file_handle_ = nullptr; }
#else
    if (map_) { ::munmap(map_, size_); map_ = nullptr; }
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
    size_ = 0;
    tensors_.clear();
    meta_ = nullptr;
    header_ = OmniHeader{};
}

bool OmniFile::parse(std::string* err) {
    const auto* base = static_cast<const uint8_t*>(map_);
    if (size_ < kHeaderSize) {
        if (err) *err = "文件小于 256 字节";
        return false;
    }
    if (std::memcmp(base, "OMNIEX", 6) != 0 || base[6] != 0x00 || base[7] != 0x01) {
        if (err) *err = "magic 不匹配（不是 .omniex v1 文件）";
        return false;
    }
    header_.version = read_at<uint32_t>(base, 8);
    header_.flags = read_at<uint32_t>(base, 12);
    header_.arch_id = read_at<uint32_t>(base, 16);
    header_.n_layer = read_at<uint32_t>(base, 20);
    header_.n_head = read_at<uint32_t>(base, 24);
    header_.n_kv_head = read_at<uint32_t>(base, 28);
    header_.head_dim = read_at<uint32_t>(base, 32);
    header_.hidden = read_at<uint32_t>(base, 36);
    header_.n_tensors = read_at<uint32_t>(base, 40);
    header_.meta_len = read_at<uint64_t>(base, 48);
    header_.meta_offset = read_at<uint64_t>(base, 56);
    header_.data_offset = read_at<uint64_t>(base, 64);
    header_.rope_theta = read_at<float>(base, 72);
    header_.vocab_size = read_at<uint32_t>(base, 76);

    if (header_.meta_offset + header_.meta_len > size_) {
        if (err) *err = "META 越界";
        return false;
    }
    meta_ = reinterpret_cast<const char*>(base + header_.meta_offset);

    const size_t dir_off = kHeaderSize + static_cast<size_t>(header_.meta_len);
    if (dir_off + static_cast<size_t>(header_.n_tensors) * kEntrySize > size_) {
        if (err) *err = "张量目录越界";
        return false;
    }

    tensors_.reserve(header_.n_tensors);
    for (uint32_t i = 0; i < header_.n_tensors; ++i) {
        const uint8_t* e = base + dir_off + static_cast<size_t>(i) * kEntrySize;
        TensorView tv;
        char name[29];
        std::memcpy(name, e, 28);
        name[28] = '\0';
        tv.name = name;
        tv.dtype = static_cast<DType>(read_at<uint32_t>(e, 28));
        tv.role = static_cast<Role>(read_at<uint32_t>(e, 32));
        tv.n_elem = read_at<uint64_t>(e, 36);
        tv.offset = read_at<uint64_t>(e, 44);
        tv.nbytes = read_at<uint64_t>(e, 52);
        tv.group_size = read_at<uint16_t>(e, 60);
        if (tv.offset + tv.nbytes > size_) {
            if (err) *err = "张量越界: " + tv.name;
            return false;
        }
        tv.data = base + tv.offset;
        tensors_.push_back(std::move(tv));
    }
    return true;
}

const TensorView* OmniFile::find(const std::string& name) const {
    for (const auto& t : tensors_) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

void OmniFile::prefetch(const TensorView& t) const {
#if defined(_WIN32)
    if (map_) {
        // Windows 下用 PrefetchVirtualMemory（Win8+）效果等价于 MADV_WILLNEED
        WIN32_MEMORY_RANGE_ENTRY range;
        range.VirtualAddress = const_cast<void*>(t.data);
        range.NumberOfBytes = static_cast<SIZE_T>(t.nbytes);
        PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
    }
#else
    if (map_ && t.nbytes > 0) {
        ::madvise(const_cast<void*>(t.data), static_cast<size_t>(t.nbytes), MADV_WILLNEED);
    }
#endif
}

}  // namespace omni
