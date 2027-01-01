# android_app/app/src/main/cpp/CMakeLists.txt
#
# 目标：产出一个 libomni_jni.so，包含：
#   * core_engine 的全部算子（直接编源码，不依赖预编译库）
#   * JNI 胶水 + Android 特有的 CPU 拓扑探测
#
# 可选：把仓库根的 core_engine 换成你的 llama.cpp checkout 做对照
#   cmake -DOMNI_LLAMA_DIR=$HOME/llama.cpp ..
cmake_minimum_required(VERSION 3.22)
project(omni_jni CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# android_app/app/src/main/cpp -> 上五级 = 仓库根
get_filename_component(OMNI_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../" ABSOLUTE)
message(STATUS "OmniEdge repo root: ${OMNI_REPO_ROOT}")

add_library(omni_jni SHARED
    omni_jni.cpp
    cpu_affinity.cpp
    ${OMNI_REPO_ROOT}/core_engine/src/omni_ops.cpp
    ${OMNI_REPO_ROOT}/core_engine/src/omni_types.cpp
    ${OMNI_REPO_ROOT}/core_engine/src/omni_affinity.cpp
    ${OMNI_REPO_ROOT}/core_engine/src/omni_thread_pool.cpp
    ${OMNI_REPO_ROOT}/core_engine/src/omni_kv_cache.cpp
    ${OMNI_REPO_ROOT}/core_engine/src/omni_loader.cpp
    ${OMNI_REPO_ROOT}/core_engine/src/omni_graph.cpp
    # 下面三个文件以前**漏了**：omni_graph.cpp 从 v0.9 起就 include 了 omni_hybrid.h
    # 并 new HybridExecutor，v0.11 又加了 omni_proc.h（RSS/缺页/落核），
    # 但 Android 这份 CMakeLists 只列到 omni_graph.cpp —— 真机 gradle 构建会缺符号。
    ${OMNI_REPO_ROOT}/core_engine/src/omni_accel.cpp
    ${OMNI_REPO_ROOT}/core_engine/src/omni_hybrid.cpp
    ${OMNI_REPO_ROOT}/core_engine/src/omni_proc.cpp
    # GGUF -> .omniex 转换器。手机上"把模型放进去就能用"全靠它：
    # Python 版 converter/gguf_import.py 在 Android 上没有解释器可跑。
    # 这份清单以前没有它，JNI 的 nativeConvert 会直接缺符号。
    ${OMNI_REPO_ROOT}/core_engine/src/omni_convert.cpp
)

target_include_directories(omni_jni PRIVATE
    ${OMNI_REPO_ROOT}/core_engine/include
)

option(OMNI_ANDROID_VULKAN "Include embedded Vulkan backend (runtime opt-in)" ON)
if(OMNI_ANDROID_VULKAN)
    find_library(OMNI_VULKAN_LIB vulkan REQUIRED)
    target_sources(omni_jni PRIVATE ${OMNI_REPO_ROOT}/core_engine/src/omni_vk.cpp)
    target_compile_definitions(omni_jni PRIVATE OMNI_HAVE_VULKAN=1 OMNI_EMBED_SPV=1)
    target_link_libraries(omni_jni PRIVATE ${OMNI_VULKAN_LIB})
endif()
target_compile_options(omni_jni PRIVATE
    -O3
    -ffp-contract=off
    -fno-fast-math
    -funroll-loops
    -Wall
)

option(OMNI_ARM_DOTPROD "Require ARMv8.2 dotprod device" OFF)
if(ANDROID_ABI STREQUAL "armeabi-v7a")
    target_compile_options(omni_jni PRIVATE -mfpu=neon)
elseif(OMNI_ARM_DOTPROD AND ANDROID_ABI STREQUAL "arm64-v8a")
    target_compile_options(omni_jni PRIVATE -march=armv8.2-a+dotprod)
endif()
# 可选：接入 llama.cpp（对照实现 / 真实 tokenizer）
set(OMNI_LLAMA_DIR "" CACHE PATH "llama.cpp checkout 路径（可选）")
if(OMNI_LLAMA_DIR AND EXISTS "${OMNI_LLAMA_DIR}/CMakeLists.txt")
    message(STATUS "启用 llama.cpp 对照后端: ${OMNI_LLAMA_DIR}")
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    add_subdirectory(${OMNI_LLAMA_DIR} ${CMAKE_CURRENT_BINARY_DIR}/llama.cpp)
    target_link_libraries(omni_jni PRIVATE llama ggml)
    target_compile_definitions(omni_jni PRIVATE OMNI_HAVE_LLAMA=1)
endif()

target_link_libraries(omni_jni PRIVATE log android)
