cmake_minimum_required(VERSION 3.22)
project(omni_engine CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(OMNI_BUILD_TESTS "构建 omni_engine 单元测试" ON)

option(OMNI_ENABLE_VULKAN "启用 Vulkan 后端（需要 Vulkan SDK / NDK 头）" ON)

add_library(omni_engine STATIC
  src/omni_ops.cpp
  src/omni_types.cpp
  src/omni_affinity.cpp
  src/omni_thread_pool.cpp
  src/omni_kv_cache.cpp
  src/omni_loader.cpp
  src/omni_graph.cpp
  src/omni_accel.cpp
  src/omni_hybrid.cpp
  src/omni_proc.cpp
)

# Vulkan：找到就用真后端，找不到就不定义 OMNI_HAVE_VULKAN，
# omni_vk.cpp 整份不编译，make_vulkan_backend() 返回 nullptr，上层自动退回 CPU。
if(OMNI_ENABLE_VULKAN)
  find_package(Vulkan QUIET)
endif()
if(OMNI_ENABLE_VULKAN AND Vulkan_FOUND)
  message(STATUS "Vulkan found: ${Vulkan_LIBRARIES} -> 启用 GPU 后端")
  target_sources(omni_engine PRIVATE src/omni_vk.cpp)
  target_compile_definitions(omni_engine PUBLIC OMNI_HAVE_VULKAN=1)
  target_link_libraries(omni_engine PUBLIC Vulkan::Vulkan)
else()
  message(STATUS "Vulkan not found -> 仅 CPU（GPU 路径编译为空实现）")
endif()

target_include_directories(omni_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# -ffp-contract=off 是硬要求：禁止编译器把 a*b+c 合并成 FMA，
# 否则累加顺序变化 → 手机与 Colab 的 logits 对不上（见 ARCHITECTURE.md §4）。
if(MSVC)
  target_compile_options(omni_engine PRIVATE /O2 /fp:precise)
else()
  target_compile_options(omni_engine PRIVATE -O3 -ffp-contract=off -fno-fast-math -Wall -Wextra)
endif()

option(OMNI_ARM_DOTPROD "Require ARMv8.2+dotprod (target-specific builds)" OFF)
option(OMNI_X86_AVX2 "Require AVX2/FMA on x86" ON)
if(ANDROID AND ANDROID_ABI STREQUAL "armeabi-v7a")
  target_compile_options(omni_engine PRIVATE -mfpu=neon)
elseif(OMNI_ARM_DOTPROD AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  target_compile_options(omni_engine PRIVATE -march=armv8.2-a+dotprod)
elseif(OMNI_X86_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
  target_compile_definitions(omni_engine PUBLIC OMNI_ENGINE_AVX2=1)
  if(MSVC)
    target_compile_options(omni_engine PRIVATE /arch:AVX2)
  else()
    target_compile_options(omni_engine PRIVATE -mavx2 -mfma)
  endif()
endif()
find_package(Threads REQUIRED)
target_link_libraries(omni_engine PUBLIC Threads::Threads)
if(OMNI_BUILD_TESTS)
  add_executable(test_edge tests/test_edge.cpp)
  target_link_libraries(test_edge PRIVATE omni_engine)
  add_executable(test_ops tests/test_ops.cpp)
  target_link_libraries(test_ops PRIVATE omni_engine)

  # 批量 prefill 与逐 token 解码的一致性（需要模型文件，CI 里用 tiny 模型跑）
  add_executable(test_prefill_parity tests/test_prefill_parity.cpp)
  target_link_libraries(test_prefill_parity PRIVATE omni_engine)

  # CPU/Vulkan 混合调度的分片逻辑 + mock 后端正确性（不需要 GPU）
  add_executable(test_hybrid tests/test_hybrid.cpp)
  target_link_libraries(test_hybrid PRIVATE omni_engine)

  # 内核正确性（Q4_0/Q8_0 dot vs 标量参考、4 行整数 kernel、分页 KV、分块 top-k）
  # 与 exp 近似精度。这两个是 scripts/ci_cpp.py 编译的同一批文件；
  # cmake 这条路径以前漏了它们，而 Linux CI 只走 cmake —— 等于 CI 里从没跑过。
  add_executable(test_kernel_correctness tests/test_kernel_correctness.cpp)
  target_link_libraries(test_kernel_correctness PRIVATE omni_engine)

  add_executable(test_exp_accuracy tests/test_exp_accuracy.cpp)
  target_link_libraries(test_exp_accuracy PRIVATE omni_engine)

  # lm_head 分块 top-k 的端到端回归（需要模型文件，CI 里跑 tiny）
  add_executable(test_lmhead_topk tests/test_lmhead_topk.cpp)
  target_link_libraries(test_lmhead_topk PRIVATE omni_engine)

  enable_testing()
  add_test(NAME omni_ops COMMAND test_ops)
  add_test(NAME edge_pool COMMAND test_edge)
  add_test(NAME hybrid_mock COMMAND test_hybrid)
  add_test(NAME kernel_correctness COMMAND test_kernel_correctness)
  add_test(NAME exp_accuracy COMMAND test_exp_accuracy)
endif()

option(OMNI_BUILD_CLI "Build portable inference CLI" ON)
if(OMNI_BUILD_CLI)
  add_executable(omni_cli ../tools/omni_cli.cpp)
  target_link_libraries(omni_cli PRIVATE omni_engine)
endif()
