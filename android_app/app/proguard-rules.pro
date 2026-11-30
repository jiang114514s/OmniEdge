# JNI 方法名不能被混淆（native 侧按名字查找）
-keepclasseswithmembernames class com.omniedge.demo.OmniEngine {
    native <methods>;
}
-keep class com.omniedge.demo.OmniEngine$TokenCallback { *; }
