# JNI 相关的类一律不许混淆 / 裁剪。
#
# 为什么这条这么严：C++ 侧是按**符号名**找函数的
#   Java_com_omniedge_demo_OmniConvert_nativeConvert
# 而这个符号名由「包名 + 类名 + 方法名」拼出来。R8 一旦把 OmniConvert 改名成
# a.b.c，JNI 就找不到实现，App 在真机上会抛 UnsatisfiedLinkError —— 而且
# 只在 release 包里复现，debug 包一切正常，是最难查的那类问题。
# omni_jni.cpp 里还通过 GetMethodID 按名字找 onProgress / onToken，
# 所以这两个接口的方法名也必须保住。

-keep class com.omniedge.demo.OmniEngine { *; }
-keep class com.omniedge.demo.OmniConvert { *; }
-keep class com.omniedge.demo.OmniEngine$TokenCallback { *; }
-keep class com.omniedge.demo.OmniEngine$TokenSink { *; }
-keep class com.omniedge.demo.OmniEngine$Params { *; }
-keep class com.omniedge.demo.OmniConvert$Progress { *; }
-keep class com.omniedge.demo.OmniConvert$Probe { *; }
-keep class com.omniedge.demo.OmniConvert$Outcome { *; }
-keep class com.omniedge.demo.Tokenizer { *; }

# 兜底：任何类的 native 方法连同宿主类名都保留
-keepclasseswithmembernames class * {
    native <methods>;
}
