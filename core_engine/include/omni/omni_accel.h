// core_engine/include/omni/omni_accel.h
// -----------------------------------------------------------------------------
// 加速后端抽象（Vulkan / Mock / 无）。
//
// 设计目标（对应"CPU + Vulkan 混合推理"）：
//   1. **零拷贝**：权重由 CPU 侧 mmap 进地址空间，Vulkan 通过
//      VK_EXT_external_memory_host 把同一块物理页导入成 VkBuffer，GPU 直接读。
//      CPU 与 GPU 之间不做任何 copy（不 upload、不 readback）。
//   2. **只卸载大矩阵乘**：算子编排、KV 管理、RoPE、softmax 全留在 CPU；
//      只有 rows × cols 足够大的 GEMV 才值得过一次队列提交（有 ~50~200us 开销）。
//   3. **可退化**：没有 Vulkan / 没有 .spv / 设备不支持外部内存时，自动退回 CPU，
//      不让调用方崩，也不改变数值语义（同一份 Q4_0 解包逻辑）。
// -----------------------------------------------------------------------------
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "omni/omni_types.h"

namespace omni {

struct AccelInfo {
    std::string device;              // 设备名（Vulkan 下是 VkPhysicalDeviceProperties.deviceName）
    std::string api;                 // "vulkan 1.1" / "mock" / "none"
    bool uma = false;                // 统一内存（手机 SoC 通常 true）
    bool external_host_memory = false;   // 支持 VK_EXT_external_memory_host
    bool zero_copy_capable = false;      // 真的能零拷贝（external_host_memory 且驱动接受导入）
    uint64_t min_host_align = 0;     // minImportedHostPointerAlignment（导入指针必须对齐）
    uint64_t device_local_bytes = 0;
};

class AccelBackend {
public:
    virtual ~AccelBackend() = default;

    // 初始化。失败时返回 false 并写 err（调用方应退化为纯 CPU）。
    virtual bool init(std::string* err) = 0;

    virtual const AccelInfo& info() const = 0;

    // 零拷贝导入：host_ptr 必须是页对齐的 mmap 地址（.omniex 的 payload 天然 64B 对齐，
    // 但导入要求通常是 4KB/64KB 页对齐，所以加载器需要按 min_host_align 取整）。
    // 成功时 *handle 可用于后续 matvec；失败返回 false（调用方退化为 CPU）。
    virtual bool import_weights(const void* host_ptr, size_t bytes, int* handle,
                                std::string* err) = 0;

    virtual void release_weights(int handle) = 0;

    // 异步提交一个 GEMV：y[rows] = W[rows, cols] · x[cols]（W 已导入）。
    // 不等待完成；结果在 finish() 之后可读。x / y 由调用方保证生命周期。
    virtual bool matvec_async(int handle, DType dtype, const float* x, float* y,
                              int64_t rows, int64_t cols, std::string* err) = 0;

    virtual bool finish(std::string* err) = 0;

    virtual double last_op_ms() const = 0;

    // 权重经 staging **上传**到 device-local 的累计字节数。
    //
    // 这条接口存在的唯一目的，是让"零拷贝"这个卖点变成可测断言而不是口头承诺：
    //   * 走 VK_EXT_external_memory_host 零拷贝导入时，它必须恒为 0；
    //   * 没有该扩展（例如 Adreno 740）走兜底路径时，它必须恰好等于权重字节数，
    //     而且只在初始化时发生一次（推理期不再搬）。
    // 单测 test_hybrid 对 mock 后端的两种模式都断言了这两条。
    virtual uint64_t weights_uploaded_bytes() const { return 0; }
};

// 工厂：有 Vulkan 时返回真实后端；否则返回 nullptr（调用方退化）。
std::unique_ptr<AccelBackend> make_vulkan_backend();

// 测试用：把"GPU 工作"交给 CPU 执行，但完整保留调度/分片/异步语义，
// 用来在没有 GPU 的机器上验证混合调度不会算错、不会死锁。
//
// zero_copy = true  ：info().zero_copy_capable = true，直接从 host 指针读，weights_uploaded_bytes() == 0
// zero_copy = false ：模拟 Adreno 740 那种"不支持 VK_EXT_external_memory_host"的设备，
//                     import 时把权重复制一份（等价于 device-local + staging），
//                     weights_uploaded_bytes() == 该权重的字节数
// 两种模式的**数值结果必须与纯 CPU 一致**，test_hybrid 会断言。
std::unique_ptr<AccelBackend> make_mock_backend(bool zero_copy = true);

// ---------------------------------------------------------------------------
// host 指针对齐（纯函数，可单测）
//
// vkGetMemoryHostPointerPropertiesEXT 要求导入的指针按 minImportedHostPointerAlignment
// 对齐（真机常见 4 KB ~ 64 KB），而 .omniex 的 payload 只保证 64 B 对齐。
//
// 做法不是"不对齐就放弃零拷贝"，而是**向上取整**：
//   aligned = (ptr + align - 1) / align * align
//   shift   = aligned - ptr
//   bytes   = 原 bytes + shift          （保证覆盖到最后 1 字节）
// 导入 aligned 这段，然后 descriptor 里用 offset = shift，
// 于是 shader 里的 index 0 仍然对应原始数据的起点 —— 这一点必须做对，
// 否则每个权重都会整体错位 shift 个字节，输出直接变垃圾。
//
// 这个函数单独拎出来的原因：它错了会静默出错数值，而本机没有 Vulkan 无法端到端验证，
// 所以至少把算术用单测钉死（test_hybrid）。
// ---------------------------------------------------------------------------
struct HostImport {
    uintptr_t aligned_ptr = 0;
    uint64_t shift = 0;         // 原始指针 → aligned_ptr 的偏移，descriptor offset 必须等于它
    uint64_t aligned_bytes = 0; // 需要导入的字节数（原 bytes + shift）
    bool ok = false;
};
HostImport align_host_import(const void* ptr, uint64_t bytes, uint64_t align);

// 把 rows 切成 CPU / GPU 两段（纯函数，可单测）。
struct SplitPlan {
    int64_t gpu_rows = 0;
    int64_t cpu_rows = 0;
};
SplitPlan plan_split(int64_t rows, int64_t cols, double gpu_share, int64_t min_gpu_rows);

}  // namespace omni
