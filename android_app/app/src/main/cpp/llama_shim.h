// android_app/app/src/main/cpp/llama_shim.h
// -----------------------------------------------------------------------------
// llama.cpp C API 的"弱依赖"注入点。
//
// 目的：让本仓库在没有 llama.cpp 源码时也能编译通过（走内置 .omniex 引擎），
// 而当你会话里已经有 llama.cpp 时（-DOMNI_LLAMA_DIR=...），自动切到成熟实现。
//
// 用法（CMake 里已写好条件分支）：
//   cmake -DOMNI_LLAMA_DIR=$HOME/llama.cpp ...
//   -> 定义 OMNI_HAVE_LLAMA，并 #include <llama.h> 使用真实头文件
// -----------------------------------------------------------------------------
#pragma once

#if defined(OMNI_HAVE_LLAMA)
#include <llama.h>
#else
// 仅为文档目的保留签名；没有 OMNI_HAVE_LLAMA 时不会被调用。
struct llama_model;
struct llama_context;
struct llama_vocab;
#endif
