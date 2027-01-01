# OnePlus PKG110 / SM8550 / Adreno 740, Android 15
main df8df495f56f48ba10aeb1e36f4af3adf2fb9740 (dev.56 commit, CHANGELOG dev.55)
原始 tar SHA256 945288233e3ebaf6a887a9cdac680174a03c437331fecf96309416543005af73
Qwen2.5-0.5B Q4_0 SHA256 a825c994dd6c4d56cdbcc8cb787bcde3c7b40ee9fc7aa69168cc6a21d469f8bf (不含权重)
clang++ -O3 -march=armv8.2-a+dotprod；4 threads, bench MODEL 32 64。ab.log: old=dev.5 fixed, new=HEAD, float=HEAD OMNI_INT_DOT=0。未锁频，不与历史冷机峰值直接比较。
原版 5 次标定 + 11 次成功后描述符池耗尽，diag.log 为增加错误日志后的复现。修复为无 pending 时重置池；仅输出层混合，不是全 GPU。
使用随包 SPIR-V，OMNI_SHADER_DIR 指向 core_engine/shaders；CPU 不设置 OMNI_VK，混合设为 1。插桩文件代替 omni_graph.cpp 另编，OE_TRACE=1；最后一组 OE_CHECK 指定输出文件。第16步 CPU/混合各151936项 float32，max abs 3.57628e-6，top5 一致。
原版 test_ops 26/26、kernel_correctness 24/24。breakdown.log 为原版，缺 tied 输出层；工具补丁未复测。下表为直接计时而非串行微基准估算。
日志 | tok/s | 输出层耗时/解码耗时 | 最后计数
---|---:|---:|---
cpu | 5.61 | 17.65% | HEAD k=0 ms=30.8557 calls=0 failures=0 rows=0
fixed | 5.62 | 16.58% | HEAD k=0 ms=28.8514 calls=64 failures=0 rows=532416
c2 | 6.42 | 20.89% | HEAD k=0 ms=27.3905 calls=0 failures=0 rows=0
g2 | 6.95 | 18.04% | HEAD k=0 ms=21.8631 calls=64 failures=0 rows=805568
c3 | 6.09 | 17.95% | HEAD k=0 ms=28.7439 calls=0 failures=0 rows=0
g3 | 6.14 | 17.32% | HEAD k=0 ms=28.5579 calls=64 failures=0 rows=503744
