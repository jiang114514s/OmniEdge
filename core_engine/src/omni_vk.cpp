// core_engine/src/omni_vk.cpp
// -----------------------------------------------------------------------------
// 真实 Vulkan 后端：把 .omniex 的 Q4_0/Q8_0 权重**零拷贝**导入 GPU，执行 GEMV。
//
// 关键设计（手机 UMA 场景）：
//   1. 权重指针来自 CPU 侧 mmap（omni_loader 的 TensorView::data），本身就在内存里。
//      用 VK_EXT_external_memory_host 把这块 host 内存直接导入成 VkBuffer，
//      GPU 通过同一组物理页读 —— 没有任何 upload / readback。
//   2. 激活 x 与输出 y 用 host-visible + host-coherent 的持久映射内存，
//      CPU 直接写、GPU 直接读（UMA 上就是同一块 DDR）。
//   3. 一次 matvec = 一次 command buffer 提交 + 一个 fence；finish() 只等 fence，
//      不 memcpy 结果（结果本来就在 CPU 可读的映射内存里）。
//
// 编译条件：CMake 找到 Vulkan 时定义 OMNI_HAVE_VULKAN（Android NDK 自带 vulkan 头）。
// 没有 Vulkan 的机器上这个文件不参与编译，make_vulkan_backend() 返回 nullptr，
// 上层自动退回 CPU —— 这是"不崩、不卡壳"的保证。
// -----------------------------------------------------------------------------
#if defined(OMNI_HAVE_VULKAN)

#include <vulkan/vulkan.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "omni/omni_accel.h"

namespace omni {
namespace {

constexpr int kMaxRowsPerDispatch = 65535;

// ---------------------------------------------------------------------------
// Android 可移植性修复：Vulkan 扩展函数必须动态获取
//
// 问题：libvulkan.so 在 Android 上是 **loader**，只导出极少数入口函数
//      （vkGetInstanceProcAddr / vkCreateInstance / vkEnumerateInstanceVersion / vkGetDeviceProcAddr）。
//      直接链接调用 vkGetMemoryHostPointerPropertiesEXT 会在链接期报
//      "undefined reference to vkGetMemoryHostPointerPropertiesEXT"。
//      实测（OnePlus PKG110 / Android 15 / libvulkan.so 211 KB）：
//        vkGetInstanceProcAddr                    FOUND
//        vkCreateInstance                         FOUND
//        vkGetDeviceProcAddr                      FOUND
//        vkGetMemoryHostPointerPropertiesEXT      missing   ← loader 不导出该符号
//
// 修复：拿到 VkDevice 后用 vkGetDeviceProcAddr 取扩展函数指针；
//      取不到就明确报错并退回 CPU（上层已有回退逻辑），不崩。
// ---------------------------------------------------------------------------
using PFN_omni_GetMemoryHostPointerPropertiesEXT =
    VkResult (*)(VkDevice, VkExternalMemoryHandleTypeFlagBits, const void*,
                 VkMemoryHostPointerPropertiesEXT*);

static PFN_omni_GetMemoryHostPointerPropertiesEXT load_host_ptr_props(VkDevice dev) {
    if (!dev) return nullptr;
    const auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(vkGetDeviceProcAddr);
    if (!gdpa) return nullptr;
    return reinterpret_cast<PFN_omni_GetMemoryHostPointerPropertiesEXT>(
        gdpa(dev, "vkGetMemoryHostPointerPropertiesEXT"));
}

#ifdef OMNI_EMBED_SPV
#include "omni_spv.inc"
#else
std::string shader_path(const char* name) {
    const char* dir = std::getenv("OMNI_SHADER_DIR");
    std::string base = dir && *dir ? dir : "core_engine/shaders";
    return base + "/" + name;
}

std::vector<uint32_t> read_spirv(const std::string& path, std::string* err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err) *err = "打不开 shader: " + path + "（先跑 core_engine/shaders/build.sh）";
        return {};
    }
    const std::streamsize n = f.tellg();
    if(n<20 || n%4!=0 || n>16*1024*1024){if(err)*err="invalid shader length";return {};}
    f.seekg(0);
    std::vector<uint32_t> code(static_cast<size_t>(n) / 4);
    f.read(reinterpret_cast<char*>(code.data()), n);
    if (!f || code.front()!=0x07230203u) {
        if (err) *err = "SPIR-V 长度不合法: " + path;
        return {};
    }
    return code;
}

#endif
class VulkanBackend final : public AccelBackend {
public:
    ~VulkanBackend() override { destroy(); }

    bool init(std::string* err) override {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "OmniEdge";
        app.apiVersion = VK_API_VERSION_1_1;

        // 注意：VK_EXT_external_memory_host 是 **device 扩展**，不是实例扩展。
        // 早期版本在实例层枚举/启用它，结果在 Android 上永远命中不到 → 直接判定"不支持"。
        // 现在实例层不启用任何扩展（1.1 已含需要的 core 功能），到物理设备上再查。
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo = &app;
        ci.enabledExtensionCount = 0;
        ci.ppEnabledExtensionNames = nullptr;
        if (vkCreateInstance(&ci, nullptr, &instance_) != VK_SUCCESS) {
            if (err) *err = "vkCreateInstance 失败";
            return false;
        }

        uint32_t dev_count = 0;
        vkEnumeratePhysicalDevices(instance_, &dev_count, nullptr);
        if (dev_count == 0) {
            if (err) *err = "没有 Vulkan 物理设备";
            return false;
        }
        std::vector<VkPhysicalDevice> devs(dev_count);
        vkEnumeratePhysicalDevices(instance_, &dev_count, devs.data());
        phys_ = devs[0];
        vkGetPhysicalDeviceProperties(phys_, &props_);

        // 找一个支持 compute 的队列族
        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qf_count, qfs.data());
        queue_family_ = UINT32_MAX;
        for (uint32_t i = 0; i < qf_count; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                queue_family_ = i;
                break;
            }
        }
        if (queue_family_ == UINT32_MAX) {
            if (err) *err = "没有 compute 队列";
            return false;
        }

        // 在**物理设备**上查 VK_EXT_external_memory_host（Adreno 740 实测没有这个扩展，
        // 所以这里不能当成硬性前提：没有它就走"一次性上传"兜底，仍然能上 GPU）。
        uint32_t de_count = 0;
        vkEnumerateDeviceExtensionProperties(phys_, nullptr, &de_count, nullptr);
        std::vector<VkExtensionProperties> device_exts(de_count);
        vkEnumerateDeviceExtensionProperties(phys_, nullptr, &de_count, device_exts.data());
        bool has_host_ptr = false;
        for (auto& e : device_exts) {
            if (std::strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) {
                has_host_ptr = true;
            }
        }
        info_.external_host_memory = has_host_ptr;
        info_.zero_copy_capable = has_host_ptr;
        if (!has_host_ptr) {
            std::fprintf(stderr, "[omni] 设备无 VK_EXT_external_memory_host -> 权重走一次性上传（非零拷贝）\n");
        }

        const char* dev_exts[] = {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME};
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = queue_family_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = has_host_ptr ? 1u : 0u;
        dci.ppEnabledExtensionNames = has_host_ptr ? dev_exts : nullptr;
        if (vkCreateDevice(phys_, &dci, nullptr, &device_) != VK_SUCCESS) {
            if (err) *err = "vkCreateDevice 失败";
            return false;
        }
        vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

        VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_props{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props2.pNext = &host_props;
        // 关键：vkGetPhysicalDeviceProperties2 是 Vulkan **1.1** 的入口，而
        // android-26 的 libvulkan.so 只导出 1.0 的符号（实测：api 26 的 .so 里
        // 该符号 defined=0，api 31+ 才有 1）。minSdk=26 的 APK 直接链接它会
        // 在链接期报 "undefined symbol: vkGetPhysicalDeviceProperties2"。
        // 跟 vkGetMemoryHostPointerPropertiesEXT 一样，用 vkGetInstanceProcAddr
        // 在运行时取；取不到就退回 1.0 的 vkGetPhysicalDeviceProperties，
        // min_host_align 保持默认（0 = 不支持零拷贝导入，上层已有回退）。
        using PFN_omni_GetPhysicalDeviceProperties2 =
            void (*)(VkPhysicalDevice, VkPhysicalDeviceProperties2*);
        PFN_omni_GetPhysicalDeviceProperties2 pfn_props2 = nullptr;
        if (const auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(vkGetInstanceProcAddr)) {
            pfn_props2 = reinterpret_cast<PFN_omni_GetPhysicalDeviceProperties2>(
                gipa(instance_, "vkGetPhysicalDeviceProperties2"));
        }
        if (pfn_props2) {
            pfn_props2(phys_, &props2);
        } else {
            // Vulkan 1.0 设备：vkGetPhysicalDeviceProperties 的 1.0 结果已经在上面的
            // props_ 里，这里不需要再查；host_props 保持零初始化（min_host_align=0）。
        }
        info_.min_host_align = host_props.minImportedHostPointerAlignment;

        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys_, &mp);
        for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
            if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                info_.device_local_bytes = mp.memoryHeaps[i].size;
            }
        }
        info_.device = props_.deviceName;
        info_.api = "vulkan " + std::to_string(VK_VERSION_MAJOR(props_.apiVersion)) + "." +
                    std::to_string(VK_VERSION_MINOR(props_.apiVersion));
        // UMA 判定：设备本地堆与主机可见堆是同一块（手机 SoC 的典型形态）
        info_.uma = (mp.memoryHeapCount == 1);

        // 描述符布局：0=权重，1=x，2=y（全部 storage buffer）
        VkDescriptorSetLayoutBinding binds[3]{};
        for (int i = 0; i < 3; ++i) {
            binds[i].binding = static_cast<uint32_t>(i);
            binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 3;
        dl.pBindings = binds;
        if (vkCreateDescriptorSetLayout(device_, &dl, nullptr, &set_layout_) != VK_SUCCESS) {
            if (err) *err = "创建 descriptor layout 失败";
            return false;
        }
        VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * 16};
        VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pci.maxSets = 16;
        pci.poolSizeCount = 1;
        pci.pPoolSizes = &pool_size;
        vkCreateDescriptorPool(device_, &pci, nullptr, &pool_);

        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &set_layout_;
        VkPushConstantRange push{};
        push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push.size = 16;                       // rows, cols, row_offset, dtype
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &push;
        vkCreatePipelineLayout(device_, &pl, nullptr, &pipe_layout_);

        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cp.queueFamilyIndex = queue_family_;
        cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vkCreateCommandPool(device_, &cp, nullptr, &cmd_pool_);

        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        vkCreateFence(device_, &fi, nullptr, &fence_);

        ready_ = true;
        return true;
    }

    const AccelInfo& info() const override { return info_; }

    bool import_weights(const void* host_ptr, size_t bytes, int* handle,
                        std::string* err) override {
        if (!ready_) {
            if (err) *err = "backend 未初始化";
            return false;
        }
        // 没有 VK_EXT_external_memory_host（Adreno 740 就是这样）时，退回"一次性上传"：
        // 仍然是 GPU 计算，只是不再零拷贝，代价是显存里多一份权重。
        if (!info_.zero_copy_capable) {
            return upload_weights(host_ptr, bytes, handle, err);
        }
        // 对齐：向上取整而不是"不满足就放弃零拷贝"（详见 omni_accel.h: align_host_import）。
        // shift 会作为 descriptor 的 buffer offset 用，shader 的 index 0 才对得上原始数据。
        const uint64_t align = info_.min_host_align ? info_.min_host_align : 4096;
        const HostImport hi = align_host_import(host_ptr, bytes, align);
        if (!hi.ok) {
            if (err) *err = "host 指针为空或字节数为 0";
            return false;
        }
        const void* aligned_host = reinterpret_cast<const void*>(hi.aligned_ptr);
        const size_t aligned_bytes = static_cast<size_t>(hi.aligned_bytes);
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
        VkMemoryHostPointerPropertiesEXT props{
            VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        auto pfn_get_props = load_host_ptr_props(device_);
        if (!pfn_get_props) {
            if (err) *err = "设备未提供 vkGetMemoryHostPointerPropertiesEXT（loader 只导出核心入口，需动态获取）";
            return false;
        }
        if (pfn_get_props(device_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                          aligned_host, &props) != VK_SUCCESS) {
            if (err) *err = "vkGetMemoryHostPointerPropertiesEXT 失败";
            return false;
        }

        Buffer buf;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = aligned_bytes;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device_, &bi, nullptr, &buf.buffer) != VK_SUCCESS) {
            if (err) *err = "vkCreateBuffer 失败";
            return false;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, buf.buffer, &req);

        VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        import.pHostPointer = const_cast<void*>(aligned_host);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.pNext = &import;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = 0;
        // 选一个"知道这块 host 指针合法"的内存类型
        for (uint32_t i = 0; i < 32; ++i) {
            if (req.memoryTypeBits & (1u << i)) {
                ai.memoryTypeIndex = i;
                break;
            }
        }
        if (vkAllocateMemory(device_, &ai, nullptr, &buf.memory) != VK_SUCCESS) {
            vkDestroyBuffer(device_, buf.buffer, nullptr);
            if (err) *err = "导入 host 内存失败（vkAllocateMemory）";
            return false;
        }
        vkBindBufferMemory(device_, buf.buffer, buf.memory, 0);
        buf.bytes = bytes;
        buf.desc_offset = hi.shift;      // shader index 0 == 原始数据起点

        std::lock_guard<std::mutex> lk(mu_);
        const int id = next_handle_++;
        weights_[id] = buf;
        *handle = id;
        return true;
    }

    // 兜底路径：分配 device-local 缓冲 + staging 拷贝一次（vkCmdCopyBuffer），
    // 之后每个 token 都不再搬权重。UMA 上这块"显存"其实就是同一块 DDR 的另一段，
    // 所以额外的 350 MB 通常来自内存压缩/驱动预留，真机实测要盯一下内存占用。
    bool upload_weights(const void* host_ptr, size_t bytes, int* handle, std::string* err) {
        Buffer buf;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device_, &bi, nullptr, &buf.buffer) != VK_SUCCESS) {
            if (err) *err = "vkCreateBuffer 失败（上传路径）";
            return false;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, buf.buffer, &req);

        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys_, &mp);
        uint32_t type_idx = UINT32_MAX;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                type_idx = i;
                break;
            }
        }
        if (type_idx==UINT32_MAX) {
            vkDestroyBuffer(device_,buf.buffer,nullptr);
            if (err) *err="no compatible device memory";
            return false;
        }
        HostBuffer stage{};
        VkCommandBuffer cmd{};
        auto cleanup=[&](bool ok){
            if(cmd) vkFreeCommandBuffers(device_,cmd_pool_,1,&cmd);
            if(stage.mapped) vkUnmapMemory(device_,stage.memory);
            if(stage.buffer) vkDestroyBuffer(device_,stage.buffer,nullptr);
            if(stage.memory) vkFreeMemory(device_,stage.memory,nullptr);
            if(!ok){
                vkDestroyBuffer(device_,buf.buffer,nullptr);
                if(buf.memory) vkFreeMemory(device_,buf.memory,nullptr);
                if(err) *err="Vulkan weight upload failed";
            }
            return ok;
        };
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize=req.size; ai.memoryTypeIndex=type_idx;
        if(vkAllocateMemory(device_,&ai,nullptr,&buf.memory)!=VK_SUCCESS ||
           vkBindBufferMemory(device_,buf.buffer,buf.memory,0)!=VK_SUCCESS) return cleanup(false);
        // On coherent UMA write directly into the final allocation. No staging copy.
        const auto need=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        void* dst=nullptr;
        if((mp.memoryTypes[type_idx].propertyFlags & need)==need &&
           vkMapMemory(device_,buf.memory,0,VK_WHOLE_SIZE,0,&dst)==VK_SUCCESS){
            std::memcpy(dst,host_ptr,bytes);
            vkUnmapMemory(device_,buf.memory);
            std::fprintf(stderr,"[omni] upload=direct bytes=%zu\n",bytes);
        } else {
            VkBufferCreateInfo sc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            sc.size=bytes; sc.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            if(vkCreateBuffer(device_,&sc,nullptr,&stage.buffer)!=VK_SUCCESS) return cleanup(false);
            vkGetBufferMemoryRequirements(device_,stage.buffer,&req);
            ai.memoryTypeIndex=UINT32_MAX; ai.allocationSize=req.size;
            for(uint32_t i=0;i<mp.memoryTypeCount;++i)
                if((req.memoryTypeBits&(1u<<i)) && (mp.memoryTypes[i].propertyFlags&need)==need){ai.memoryTypeIndex=i;break;}
            if(ai.memoryTypeIndex==UINT32_MAX || vkAllocateMemory(device_,&ai,nullptr,&stage.memory)!=VK_SUCCESS ||
               vkBindBufferMemory(device_,stage.buffer,stage.memory,0)!=VK_SUCCESS ||
               vkMapMemory(device_,stage.memory,0,VK_WHOLE_SIZE,0,&stage.mapped)!=VK_SUCCESS) return cleanup(false);
            std::memcpy(stage.mapped,host_ptr,bytes);
            VkCommandBufferAllocateInfo cb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            cb.commandPool=cmd_pool_; cb.commandBufferCount=1; cb.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            if(vkAllocateCommandBuffers(device_,&cb,&cmd)!=VK_SUCCESS || vkBeginCommandBuffer(cmd,&begin)!=VK_SUCCESS) return cleanup(false);
            VkBufferCopy copy{0,0,bytes}; vkCmdCopyBuffer(cmd,stage.buffer,buf.buffer,1,&copy);
            VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT; barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1; si.pCommandBuffers=&cmd;
            if(vkEndCommandBuffer(cmd)!=VK_SUCCESS || vkQueueSubmit(queue_,1,&si,VK_NULL_HANDLE)!=VK_SUCCESS || vkQueueWaitIdle(queue_)!=VK_SUCCESS) return cleanup(false);
            cleanup(true);
            std::fprintf(stderr,"[omni] upload=staging bytes=%zu\n",bytes);
        }
        buf.bytes = bytes;
        buf.zero_copy = false;
        uploaded_bytes_ += bytes;      // 供单测断言"非零拷贝路径确实上传过、且只上传一次"
        std::lock_guard<std::mutex> lk(mu_);
        const int id = next_handle_++;
        weights_[id] = buf;
        *handle = id;
        return true;
    }

    void release_weights(int handle) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = weights_.find(handle);
        if (it == weights_.end()) return;
        vkDestroyBuffer(device_, it->second.buffer, nullptr);
        vkFreeMemory(device_, it->second.memory, nullptr);
        weights_.erase(it);
    }

    bool matvec_async(int handle, DType dtype, const float* x, float* y,
                      int64_t rows, int64_t cols, std::string* err) override {
        if (!ready_) {
            if (err) *err = "backend 未初始化";
            return false;
        }
        // Single outstanding dispatch: recycle only after finish waited on its fence.
        if (pending_.cmd || vkResetDescriptorPool(device_, pool_, 0) != VK_SUCCESS) {
            if (err) *err = "descriptor pool busy or reset failed";
            return false;
        }
        Buffer w;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = weights_.find(handle);
            if (it == weights_.end()) {
                if (err) *err = "未知权重句柄";
                return false;
            }
            w = it->second;
        }
        // 激活/输出用 host-visible 映射内存（UMA 上就是同一块 DDR）
        HostBuffer* hx = acquire_host_buffer(&host_x_, static_cast<size_t>(cols) * sizeof(float));
        HostBuffer* hy = acquire_host_buffer(&host_y_, static_cast<size_t>(rows) * sizeof(float));
        if (!hx || !hy) {
            if (err) *err = "申请 host-visible 缓冲失败";
            return false;
        }
        std::memcpy(hx->mapped, x, static_cast<size_t>(cols) * sizeof(float));

        VkDescriptorSetAllocateInfo ds{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ds.descriptorPool = pool_;
        ds.descriptorSetCount = 1;
        ds.pSetLayouts = &set_layout_;
        VkDescriptorSet set{};
        if (vkAllocateDescriptorSets(device_, &ds, &set) != VK_SUCCESS) {
            if (err) *err = "vkAllocateDescriptorSets 失败";
            return false;
        }
        VkDescriptorBufferInfo infos[3] = {{w.buffer, w.desc_offset, VK_WHOLE_SIZE},
                                          {hx->buffer, 0, VK_WHOLE_SIZE},
                                          {hy->buffer, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet writes[3]{};
        for (int i = 0; i < 3; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(device_, 3, writes, 0, nullptr);

        VkCommandBufferAllocateInfo cb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cb.commandPool = cmd_pool_;
        cb.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cb.commandBufferCount = 1;
        VkCommandBuffer cmd{};
        if (vkAllocateCommandBuffers(device_, &cb, &cmd) != VK_SUCCESS) {
            if (err) *err = "分配 command buffer 失败";
            return false;
        }
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        const auto pipe=pipeline_for(dtype,err);
        if (!pipe || vkBeginCommandBuffer(cmd,&bi)!=VK_SUCCESS) {
            vkFreeCommandBuffers(device_,cmd_pool_,1,&cmd);
            return false;
        }
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &set, 0, nullptr);
        struct Push {
            int32_t rows;
            int32_t cols;
            int32_t row_offset;
            int32_t dtype;
        } push{static_cast<int32_t>(rows), static_cast<int32_t>(cols), 0,
               static_cast<int32_t>(dtype)};
        vkCmdPushConstants(cmd, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &push);
        vkCmdDispatch(cmd, static_cast<uint32_t>((rows + 63) / 64), 1, 1);
        vkEndCommandBuffer(cmd);

        vkResetFences(device_, 1, &fence_);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        if (vkQueueSubmit(queue_, 1, &si, fence_) != VK_SUCCESS) {
            if (err) *err = "vkQueueSubmit 失败";
            return false;
        }
        pending_ = {cmd, set, hy, y, rows};
        return true;
    }

    bool finish(std::string* err) override {
        if (!pending_.cmd) return true;
        if (vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            if (err) *err = "vkWaitForFences 失败";
            return false;
        }
        // 结果在 host-visible 映射内存里，直接交给调用方的 y（不经过显存回读）
        std::memcpy(pending_.out, pending_.y->mapped,
                    static_cast<size_t>(pending_.rows) * sizeof(float));
        vkFreeCommandBuffers(device_, cmd_pool_, 1, &pending_.cmd);
        pending_ = Pending{};
        return true;
    }

    double last_op_ms() const override { return last_ms_; }
    uint64_t weights_uploaded_bytes() const override { return uploaded_bytes_; }

private:
    struct Buffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        size_t bytes = 0;
        bool zero_copy = true;
        // 零拷贝导入时为了满足 minImportedHostPointerAlignment 做的向上取整偏移，
        // descriptor 的 buffer offset 必须等于它，否则整个权重会错位。
        uint64_t desc_offset = 0;
    };
    struct HostBuffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        void* mapped = nullptr;
        size_t bytes = 0;
    };
    struct Pending {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
        HostBuffer* y = nullptr;
        float* out = nullptr;
        int64_t rows = 0;
    };

    HostBuffer* acquire_host_buffer(HostBuffer* slot, size_t bytes) {
        if (slot->buffer && slot->bytes >= bytes) return slot;
        if (slot->buffer) {
            vkDestroyBuffer(device_, slot->buffer, nullptr);
            if (slot->memory) vkFreeMemory(device_, slot->memory, nullptr);
            *slot=HostBuffer{};
        }
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if (vkCreateBuffer(device_, &bi, nullptr, &slot->buffer) != VK_SUCCESS) return nullptr;
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, slot->buffer, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = UINT32_MAX;
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys_, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                (mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                    (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
                ai.memoryTypeIndex = i;
                break;
            }
        }
        if (ai.memoryTypeIndex == UINT32_MAX) return nullptr;
        if (vkAllocateMemory(device_, &ai, nullptr, &slot->memory) != VK_SUCCESS) return nullptr;
        if (vkBindBufferMemory(device_, slot->buffer, slot->memory, 0)!=VK_SUCCESS ||
            vkMapMemory(device_, slot->memory, 0, VK_WHOLE_SIZE, 0, &slot->mapped)!=VK_SUCCESS) return nullptr;
        slot->bytes = bytes;
        return slot;
    }

    VkPipeline pipeline_for(DType dtype, std::string* err) {
        if (dtype!=DType::Q4_0 && dtype!=DType::Q8_0) return VK_NULL_HANDLE;
        auto& pipeline_=pipes_[dtype==DType::Q8_0 ? 1 : 0];
        if (pipeline_) return pipeline_;
#ifdef OMNI_EMBED_SPV
        const auto code = dtype==DType::Q8_0 ? std::vector<uint32_t>(spv8,spv8+sizeof(spv8)/4) : std::vector<uint32_t>(spv4,spv4+sizeof(spv4)/4);
#else
        const char* name = dtype == DType::Q8_0 ? "q8_0_matvec.spv" : "q4_0_matvec.spv";
        const std::string path = shader_path(name);
        std::vector<uint32_t> code = read_spirv(path, err);
#endif
        if (code.empty()) return VK_NULL_HANDLE;
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = code.size() * 4;
        sm.pCode = code.data();
        VkShaderModule mod{};
        if (vkCreateShaderModule(device_, &sm, nullptr, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        ci.layout = pipe_layout_;
        const VkResult r = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline_);
        vkDestroyShaderModule(device_, mod, nullptr);
        if (r != VK_SUCCESS) {
            if (err) *err = "创建 compute pipeline 失败";
            return VK_NULL_HANDLE;
        }

        return pipeline_;
    }

    void destroy() {
        if (device_) {
            vkDeviceWaitIdle(device_);
            for (auto& kv : weights_) {
                vkDestroyBuffer(device_, kv.second.buffer, nullptr);
                vkFreeMemory(device_, kv.second.memory, nullptr);
            }
            weights_.clear();
            for (HostBuffer* hb : {&host_x_, &host_y_}) {
                if (hb->buffer) vkDestroyBuffer(device_, hb->buffer, nullptr);
                if (hb->memory) vkFreeMemory(device_, hb->memory, nullptr);
            }
            for (auto pipe:pipes_) if(pipe) vkDestroyPipeline(device_,pipe,nullptr);
            if (pipe_layout_) vkDestroyPipelineLayout(device_, pipe_layout_, nullptr);
            if (set_layout_) vkDestroyDescriptorSetLayout(device_, set_layout_, nullptr);
            if (pool_) vkDestroyDescriptorPool(device_, pool_, nullptr);
            if (cmd_pool_) vkDestroyCommandPool(device_, cmd_pool_, nullptr);
            if (fence_) vkDestroyFence(device_, fence_, nullptr);
            vkDestroyDevice(device_, nullptr);
        }
        if (instance_) vkDestroyInstance(instance_, nullptr);
    }

    AccelInfo info_;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props_{};
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = UINT32_MAX;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline pipes_[2]{};
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    bool ready_ = false;

    HostBuffer host_x_, host_y_;
    Pending pending_;
    double last_ms_ = 0.0;
    std::mutex mu_;
    std::map<int, Buffer> weights_;
    int next_handle_ = 1;
    uint64_t uploaded_bytes_ = 0;
};

}  // namespace

std::unique_ptr<AccelBackend> make_vulkan_backend() {
    auto b = std::make_unique<VulkanBackend>();
    return b;
}

}  // namespace omni
#endif  // OMNI_HAVE_VULKAN