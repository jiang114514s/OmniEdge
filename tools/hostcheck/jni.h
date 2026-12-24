// tools/hostcheck/jni.h
// -----------------------------------------------------------------------------
// 主机端"假 jni.h"：只为在**没有 Android NDK** 的机器上做语法检查。
//
// 为什么值得做：JNI 的签名错误（jstring vs jbyteArray、jobject vs jclass）
// 在 Android 上是"编译通过、运行崩溃"，而这类错误完全可以靠主机端 -fsyntax-only 抓出来。
//
// 只实现 omni_jni.cpp 实际用到的那些成员，签名与官方 jni.h 保持一致。
// -----------------------------------------------------------------------------
#pragma once

#include <cstddef>
#include <cstdint>

typedef int8_t jbyte;
typedef int16_t jshort;
typedef int32_t jint;
typedef int64_t jlong;
typedef float jfloat;
typedef double jdouble;
typedef uint8_t jboolean;
typedef jint jsize;

#define JNI_FALSE 0
#define JNI_TRUE 1

#ifdef _WIN32
#define JNIEXPORT __declspec(dllexport)
#define JNICALL __stdcall
#else
#define JNIEXPORT __attribute__((visibility("default")))
#define JNICALL
#endif

class _jobject {};
class _jclass : public _jobject {};
class _jstring : public _jobject {};
class _jarray : public _jobject {};
class _jintArray : public _jarray {};
class _jbyteArray : public _jarray {};
class _jthrowable : public _jobject {};

typedef _jobject* jobject;
typedef _jclass* jclass;
typedef _jstring* jstring;
typedef _jarray* jarray;
typedef _jintArray* jintArray;
typedef _jbyteArray* jbyteArray;
typedef _jthrowable* jthrowable;
typedef void* jmethodID;
typedef void* jfieldID;

struct JNIEnv;
struct JavaVM;

// 注意：真正的 jni.h 里这些是"成员函数指针"，JNIEnv* 由 this 隐式传入，
// 所以签名里**不该**再写 JNIEnv*（第一次写桩写错了，编译器会立刻指出来）。
struct JNIEnv {
    // 字符串
    const char* (JNICALL* GetStringUTFChars)(jstring, jboolean*);
    void (JNICALL* ReleaseStringUTFChars)(jstring, const char*);
    jstring (JNICALL* NewStringUTF)(const char*);
    // 类 / 方法
    jclass (JNICALL* GetObjectClass)(jobject);
    jmethodID (JNICALL* GetMethodID)(jclass, const char*, const char*);
    // 局部引用释放：omni_jni.cpp 里对 FindClass 得到的 jclass 和 jstring 用完就删，
    // 官方 jni.h 里就是 void DeleteLocalRef(jobject)，Android 上属于正确用法。
    void (JNICALL* DeleteLocalRef)(jobject);
    // 调用
    void (JNICALL* CallVoidMethod)(jobject, jmethodID, ...);
    jboolean (JNICALL* ExceptionCheck)();
    void (JNICALL* ExceptionClear)();
    // 数组
    jsize (JNICALL* GetArrayLength)(jarray);
    void (JNICALL* GetIntArrayRegion)(jintArray, jsize, jsize, jint*);
    jbyteArray (JNICALL* NewByteArray)(jsize);
    void (JNICALL* SetByteArrayRegion)(jbyteArray, jsize, jsize, const jbyte*);
};

struct JavaVM {
    jint (JNICALL* AttachCurrentThread)(JavaVM*, void**, void*);
};
