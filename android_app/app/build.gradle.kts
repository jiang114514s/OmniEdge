// android_app/app/build.gradle.kts
plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.omniedge.demo"
    compileSdk = 34
    ndkVersion = "26.1.10909125"

    defaultConfig {
        applicationId = "com.omniedge.demo"
        minSdk = 26            // 26+ 才有稳定的 sched_setaffinity 与 mmap MAP_POPULATE
        targetSdk = 34
        versionCode = 3
        versionName = "0.2.1"

        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a")
        }

        externalNativeBuild {
            cmake {
                // -O3 + 关掉 FMA 重排：保证手机与 Colab 的 logits 一致
                cppFlags += listOf("-std=c++17", "-O3", "-ffp-contract=off", "-fno-fast-math")
                arguments += listOf("-DANDROID_STL=c++_shared")
                // -PomniLlamaDir=/path/to/llama.cpp → 转成 CMake 的 OMNI_LLAMA_DIR
                // （docs/android.md 里写了这个开关，但以前 gradle 侧根本没接线）
                (project.findProperty("omniLlamaDir") as String?)?.let { dir ->
                    arguments += "-DOMNI_LLAMA_DIR=$dir"
                }
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
            // 调试版保留符号，方便 simpleperf / perfetto 抓热点。
            // 注意：不要在这里写 packagingOptions.jniLibs...（AGP 8 的 DSL 路径变了，
            // 写错会直接构建失败；这项对性能没有影响，索性去掉）。
        }
        release {
            isMinifyEnabled = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}

dependencies {
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
}
