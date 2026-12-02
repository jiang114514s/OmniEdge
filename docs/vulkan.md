# CPU + Vulkan 混合推理

> 目标：**大矩阵乘交给 GPU，算子编排留在 CPU，权重一次都不搬**。

## 1. 为什么必须零拷贝

手机上是 UMA（CPU 与 GPU 共享同一块 DDR）。一张 351 MB 的 `.omniex`：

| 做法 | 每 token 的额外开销 |
|---|---|
| 传统：CPU 读权重 → 上传到 GPU buffer | 0.35 GB × 2（读+写）× 每秒 token 数 |
| **本项目：mmap 的页直接导入 VkBuffer** | **0** |

所以 Vulkan 后端的第一原则：**权重永远不 copy**。实现路径：

```
mmap(.omniex payload)
   │  (omni_loader: TensorView::data 指向文件映射页)
   ▼
vkGetMemoryHostPointerPropertiesEXT      // 问驱动：这块 host 指针能不能当显存用
   ▼
VkImportMemoryHostPointerInfoEXT         // 把 host 页导入成 VkDeviceMemory
   ▼
vkBindBufferMemory(buffer, imported)     // VkBuffer 直接指向同一组物理页
```

要求：指针按 `minImportedHostPointerAlignment` 对齐（真机常见 4KB~64KB），而
`.omniex` 的 payload 只保证 64 B 对齐。做法是**向上取整 + 用 descriptor offset 补回起点**：

```cpp
HostImport hi = align_host_import(host_ptr, bytes, align);   // 纯函数，有单测
// hi.aligned_ptr / hi.shift / hi.aligned_bytes
bi.size = hi.aligned_bytes;                 // 多导入 shift 个字节，保证覆盖到最后 1 字节
import.pHostPointer = hi.aligned_ptr;
infos[0] = {w.buffer, hi.shift, VK_WHOLE_SIZE};   // ← 这一行不能漏
```

最后那行是关键：descriptor 的 `offset` 必须等于 `shift`，shader 里的 index 0 才对得上原始数据起点。
漏掉它不会报错，只会让**每个权重整体错位**、输出变成垃圾 —— 这种错没有异常、没有日志，
所以 `align_host_import` 的算术在 `test_hybrid` 里被单独钉了 5 条断言
（取整、shift 范围、字节数、已对齐时 shift=0、空指针失败）。

## 2. 谁算 GPU、谁算 CPU

| 算子 | 位置 | 原因 |
|---|---|---|
| 输出层 GEMV（151936×896） | **GPU + CPU 并行** | 单次最大，值得一次队列提交 |
| FFN / 注意力投影（896×896、4864×896） | **CPU（未导入）** | 目前**只有输出层被 `import_weights`**。
"可切 GPU" 是没实现的说法，已改：要切就得给每层的 FFN 权重各建一个 VkBuffer + 一次导入，
按当前 256 行的提交阈值判断，小矩阵过队列反而更慢 |
| RoPE / RMSNorm / softmax / KV 页管理 | CPU | 逻辑重、数据量小，过 GPU 反而慢 |
| 采样 | CPU | 同上 |

分片规则在 `omni::plan_split()` 里（纯函数，有单测）：

```
gpu_rows = clamp(rows × share, >= 256)
cpu_rows = rows - gpu_rows      // 至少留 1 行给 CPU，防止 GPU 段单点失败
rows < 256 -> 全 CPU（提交开销比计算还贵）
```

## 3. 为什么要"自动标定 share"

固定 0.75 是赌 GPU 比 CPU 快 3 倍。但手机 GPU 与 CPU 的吞吐比从 0.3 到 5 都有。
实测反例（本机用 mock 后端模拟"弱 GPU"）：固定 0.75 时 decode **12.6 → 9.9 tok/s**（变慢），
因为 GPU 段成了瓶颈。

所以 `HybridExecutor::calibrate()` 在第一次调用时各跑一小段（≤256 行）并计时：

```
share = r_gpu / (r_gpu + r_cpu)      // r = rows / ms
```

标定后同一台机器恢复到 **12.6 tok/s**（与纯 CPU 持平，说明调度本身没有引入损耗）。

## 4. 不会卡壳的三条保证

1. **没有 Vulkan → 自动 CPU**：`make_vulkan_backend()` 在未编译 Vulkan 时返回 `nullptr`，
   `enable_gpu()` 返回 false，`gemv()` 走 CPU 分支。全程不抛异常、不改结果。
2. **运行期失败 → 一次回退**：提交失败或 fence 超时，立刻用 CPU 补齐这段，并把 `disabled_` 置真
   （不再每层试错）。测试 `test_hybrid` 里用 `FailingBackend` 覆盖了这个分支。
3. **结果正确性优先**：GPU 段失败后 CPU 重算，最终 y 必须与纯 CPU 一致
   （单测断言 `max|diff| < 1e-3`；**不是逐元素相等** —— 一行由谁算会变，结果语义不会变）。

## 5. 编译与运行

```bash
# 主机（有 Vulkan SDK 才会编进真后端）
cmake -B build -DOMNI_BUILD_TESTS=ON core_engine && cmake --build build -j

# shader（NDK 自带 glslangValidator）
bash core_engine/shaders/build.sh

# 跑
OMNI_VK=1    ./build/omni_cli bench models/qwen2.5-0.5b-int4.omniex 32 16
OMNI_VK=mock ./build/omni_cli bench models/qwen2.5-0.5b-int4.omniex 32 16   # 无 GPU 时验证调度
```

真机上把 `libvulkan.so` 与 `.spv` 放到约定目录即可（见 `docs/android.md`）。

## 6. 已验证 / 未验证

| 项 | 状态 |
|---|---|
| 分片逻辑边界（阈值/极端 share/0 行） | ✅ 6 条单测 |
| mock 后端端到端（导入 → 提交 → 合并） | ✅ 与纯 CPU `max|diff| = 2.9e-06`（早先这里写 "= 0"，那是四舍五入后的口头值，改为实际断言值） |
| **零拷贝路径**：一个字节都不上传 | ✅ `weights_uploaded_bytes() == 0` |
| **上传兜底路径**：只上传一次、结果仍对 | ✅ `weights_uploaded_bytes() == 权重字节数`，且读的是**副本**（真的复制了一份，不是仍读原指针） |
| host 指针对齐算术（向上取整 + shift） | ✅ 5 条单测（`align_host_import`） |
| GPU 失败自动回退 | ✅ 单测覆盖（`FailingBackend`） |
| 自动标定 | ✅ 断言 `calibrated()` 为真、`gpu_share ∈ (0.05, 0.95]`；mock 下从 9.9 恢复到 12.6 tok/s |
| **真实 Vulkan 执行** | ⏳ 需要设备（本机无 Vulkan loader / 无 GPU） |

> 本机没有 Vulkan 运行环境，所以"GPU 真实吞吐"这一栏空着。跑通后请把
> `OMNI_VK=1 omni_cli bench ...` 的输出补进 `docs/benchmark.md`。

## 7. 真机 bring-up 踩到的三个坑（dev.6 修）

这一节值得单独写，因为**三个 bug 全都能编译通过、全都在第一台真机上才炸**，
而且不是同一个原因。

### 7.1 主机指针扩展查错了层级

`VK_EXT_external_memory_host` 是 **device** 扩展。原来写成：

```cpp
// 错：问的是 instance
vkEnumerateInstanceExtensionProperties(nullptr, &n, props);
has_host_ptr = contains(props, "VK_EXT_external_memory_host");   // 永远 false
```

instance 层根本不可能返回这个名字，所以代码"永远认为设备不支持零拷贝"，
零拷贝路径一次都没进去过。正确做法是先拿一个 `VkPhysicalDevice`，
再 `vkEnumerateDeviceExtensionProperties(phys, ...)`，只有命中才
`enabledExtensionNames[] = {"VK_EXT_external_memory_host"}`。

### 7.2 `vkGetMemoryHostPointerPropertiesEXT` 不在 `libvulkan.so` 的导出表里

Android 的 loader 只导出核心函数和设备级 dispatch 入口。这个扩展函数属于
**device-level**，必须：

```cpp
auto pfn = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
        vkGetDeviceProcAddr(dev, "vkGetMemoryHostPointerPropertiesEXT"));
if (!pfn) { /* 判定不支持零拷贝，不要崩 */ }
```

直接声明并链接符号的结果是：链接期过（libvulkan 里有弱符号），
运行期拿到空指针 → 段错误。

### 7.3 没有零拷贝 ≠ 不能用 GPU

Adreno 740（SM8550）就属于这种。dev.5 的逻辑是"不支持导入 → 放弃 GPU"，
等于把一台能跑的机器判死。dev.6 加了 `upload_weights()`：

```
不支持 host import
   ▼
VkBuffer(DEVICE_LOCAL)  +  一块 HOST_VISIBLE|HOST_COHERENT staging
   ▼
vkCmdCopyBuffer(staging -> device)   // 仅初始化时一次
   ▼
推理期：直接 bind 已上传的 buffer，仍然零拷贝
```

代价是首次加载多一次 351 MB 的拷贝（一次性，约 100–300 ms 量级），
收益是**每 token 少 700 MB 的权重搬运**——这笔账在任何 UMA 机器上都划算。

判断顺序因此变成三级：

| 设备能力 | 走的路径 | 每 token 权重搬运 |
|---|---|---|
| 有 `VK_EXT_external_memory_host` + 对齐达标 | 直接导入 mmap 页 | 0 |
| 无该扩展 | device-local + staging 一次上传 | 0 |
| 无 Vulkan / 提交失败 | CPU | 0（本来就在内存里） |

三条路的结果必须一致 —— `test_hybrid` 对三条路**各有一条断言**（各 `max|diff| < 1e-3`），
另外还断言了"该零拷贝时上传字节数为 0、该上传时上传字节数恰好等于权重字节数"。
这三条以前只有前两条被真正测过（上传路径是照代码"推断"的），v0.11 补齐。
