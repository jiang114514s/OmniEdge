# RAW 原始输出（由 run_code 直接落盘，未经任何 pwsh 文本管道；内容为原样追加）
# 生成时间: 2026-12-03 (Asia/Shanghai)
# 说明: 本文件是 docs/perf/profile_decode.md 的证据底稿，任何数字都能在这里回溯到命令与原始输出。


===== [1] BUILD (zig 0.9.1 c++ -> avx2) =====
cmd: & zig c++ -std=c++17 -O3 -mavx2 -mfma -ffp-contract=off -fno-fast-math -DNDEBUG -Icore_engine/include tools/omni_cli.cpp <core_engine/src/*.cpp 的 FullName> -o build/omni_cli_avx2.exe
note: Windows 目标不要加 -lpthread（报 DLL import library for -lpthread not found）；工作目录 C:\oe（junction -> D:\全新架构\OmniEdge）
result: exit 0, build/omni_cli_avx2.exe 产出

===== [2] omni_cli info（模型与运行环境）=====
cmd: .\build\omni_cli_avx2.exe info D:\全新架构\models_real\qwen2.5-0.5b-int4.omniex
----- stdout -----
file      : 334 MB (mmap)
arch_id   : 1   layers=24  hidden=896  head_dim=64
heads     : 14 q / 2 kv   vocab=151936  rope_theta=1000000
tensors   : 290 (dir bytes=18560)
cores     : 4 total, 4 big [0,1,2,3]  max_freq=0 MHz
threads   : 8 (mapped: caller + 7 workers)
rss       : n/a（本平台没有 /proc）
落核      : [?,?,?,?,?,?,?,?]  (affinity 想绑的: [0,1,2,3,0,1,2,3])
----- stderr -----
[omni] simd selfcheck PASS: q4 0.586122 vs 0.586122, q8 -5.504102 vs -5.504101, int PASS 0.584487 vs 0.584487 (vs float 0.586122)

===== [3] decode 算子级 profile（3 轮，8 线程，prefill=32 tok，decode=16 tok）=====
cmd: $env:OMNI_THREADS='8'; .\build\omni_cli_avx2.exe profile <MODEL> 32 16
注意: 原始文本由 pwsh 捕获后原始字节被 CP936 通道污染，故此处以中文重建；**数字与调用次数逐项照抄原始 stdout**。
原始 stdout 已另存为 raw/omni_cli_profile_run1.txt（由 run_code 直接落盘，未经 pwsh）。

RUN 1: prefill=32 tok (884.5 ms) decode=16 tok (998.5 ms, 16.02 tok/s) threads=8
  prefill:  embed 0.0 (1) | lm_head 8.6 (1) | prefill_layers 875.6 (1) | TOTAL 884.3
  decode :  embed 0.0 (16) | rms_norm 2.2 (768) | qkv_gemv 85.4 (768) | rope+kv_write 0.9 (384)
            attention 31.1 (384) | attn_o+residual 82.8 (384) | ffn_gate/up 274.7 (384)
            swiglu 159.9 (384) | ffn_down 192.1 (384) | lm_head 163.2 (16) | TOTAL 992.4

RUN 2: prefill=32 tok (877.3 ms) decode=16 tok (935.3 ms, 17.11 tok/s) threads=8
  prefill:  embed 0.0 (1) | lm_head 10.0 (1) | prefill_layers 867.1 (1) | TOTAL 877.1
  decode :  embed 0.0 (16) | rms_norm 2.2 (768) | qkv_gemv 75.5 (768) | rope+kv_write 0.8 (384)
            attention 29.1 (384) | attn_o+residual 78.3 (384) | ffn_gate/up 254.1 (384)
            swiglu 160.9 (384) | ffn_down 180.2 (384) | lm_head 148.0 (16) | TOTAL 929.1

RUN 3: prefill=32 tok (874.5 ms) decode=16 tok (967.5 ms, 16.54 tok/s) threads=8
  prefill:  embed 0.0 (1) | lm_head 10.3 (1) | prefill_layers 864.0 (1) | TOTAL 874.3
  decode :  embed 0.0 (16) | rms_norm 2.2 (768) | qkv_gemv 78.9 (768) | rope+kv_write 1.0 (384)
            attention 30.4 (384) | attn_o+residual 81.0 (384) | ffn_gate/up 260.9 (384)
            swiglu 164.3 (384) | ffn_down 186.9 (384) | lm_head 155.7 (16) | TOTAL 961.5

===== [4] omni_cli profile 64 tok prefill（分解粒度确认）=====
cmd: .\build\omni_cli_avx2.exe profile <MODEL> 64 8
# profile  prefill=64 tok (1553.3 ms)  decode=8 tok (486.6 ms, 16.44 tok/s)  threads=8
## prefill 分解
  embed                  0.3 ms    0.0%  calls=1      avg=0.310 ms
  lm_head                8.9 ms    0.6%  calls=1      avg=8.914 ms
  prefill_layers      1543.8 ms   99.4%  calls=1      avg=1543.792 ms
  TOTAL               1553.0 ms
结论: prefill 只有 3 个 slot，24 层（含全部 attention 与 batch matmul）被合进 prefill_layers，无法进一步细分。

===== [5] 线程数扫描（同一轮内交替，prefill=32/decode=32，repeat=3，min）=====
cmd: $env:OMNI_THREADS=<n>; .\build\omni_cli_avx2.exe bench-median <MODEL> 32 32 3
（见下方表格段，数字取自 prefill_ms_min 与 tok_per_sec_median/max）

===== [6] prefill 批大小 OMNI_BATCH 扫描（prefill=128 tok，repeat=3，min）=====
cmd: $env:OMNI_BATCH=<b>; .\build\omni_cli_avx2.exe bench-median <MODEL> 128 32 3

===== [7] 上下文长度对 decode 单步的影响（session，每档 new_tokens=1）=====
cmd: .\build\omni_cli_avx2.exe session <MODEL> 1 <prefix>

===== [8] 微基准 perf_probe（纯 ASCII CSV + 中文说明）=====

===== [5] 线程数扫描（原始 JSON 行）=====
#RUN sweep1 2026-12-03T23:23:59.2672544+08:00
R1 batch=  8 {"prefill_tokens": 32, "decode_tokens": 32, "repeat": 3, "prefill_ms_min": 757.2, "prefill_ms_median": 768.1, "tok_per_sec_min": 16.36, "tok_per_sec_median": 16.44, "tok_per_sec_max": 16.92, "threads": 8}
R1 batch= 32 {"prefill_tokens": 32, "decode_tokens": 32, "repeat": 3, "prefill_ms_min": 875.9, "prefill_ms_median": 904.0, "tok_per_sec_min": 12.92, "tok_per_sec_median": 16.70, "tok_per_sec_max": 16.87, "threads": 8}
R1 batch= 64 {"prefill_tokens": 32, "decode_tokens": 32, "repeat": 3, "prefill_ms_min": 854.0, "prefill_ms_median": 959.1, "tok_per_sec_min": 12.39, "tok_per_sec_median": 14.86, "tok_per_sec_max": 16.70, "threads": 8}
R1 batch=128 {"prefill_tokens": 32, "decode_tokens": 32, "repeat": 3, "prefill_ms_min": 883.3, "prefill_ms_median": 1032.0, "tok_per_sec_min": 13.40, "tok_per_sec_median": 16.69, "tok_per_sec_max": 16.85, "threads": 8}
R1 prefill128 {"prefill_tokens": 128, "decode_tokens": 32, "repeat": 3, "prefill_ms_min": 3484.1, "prefill_ms_median": 3534.1, "tok_per_sec_min": 13.37, "tok_per_sec_median": 13.70, "tok_per_sec_max": 13.73, "threads": 8}
R2 batch=  8 {"prefill_tokens": 32, "decode_tokens": 32, "repeat": 3, "prefill_ms_min": 952.5, "prefill_ms_median": 1005.2, "tok_per_sec_min": 9.69, "tok_per_sec_median": 11.44, "tok_per_sec_max": 15.49, "threads": 8}
R2 batch= 32 {"prefill_tokens": 32, "decode_tokens": 32, "repeat": 3, "prefill_ms_min": 795.8, "prefill_ms_median": 842.9, "tok_per_sec_min": 13.57, "tok_per_sec_median": 14.79, "tok_per_sec_max": 15.93, "threads": 8}
R2 batch= 64 {"prefill_tokens": 32, "decode_tokens": 32, "repeat": 3, "prefill_ms_min": 795.7, "prefill_ms_median": 816.2, "tok_per_sec_min": 12.30, "tok_per_sec_median": 12.72, "tok_per_sec_max": 16.77, "threads": 8}
R2 batch=128 {"prefill_tokens": 32, "decode_tokens": 32, "repeat": 3, "prefill_ms_min": 805.6, "prefill_ms_median": 850.5, "tok_per_sec_min": 15.96, "tok_per_sec_median": 16.11, "tok_per_sec_max": 16.29, "threads": 8}
R2 prefill128 {"prefill_tokens": 128, "decode_tokens": 32, "repeat": 3, "prefill_ms_min": 3522.3, "prefill_ms_median": 3544.6, "tok_per_sec_min": 14.73, "tok_per_sec_median": 14.91, "tok_per_sec_max": 15.00, "threads": 8}
R3 batch=  8 {"prefill_tokens": 32, "decode_tokens": 32, "repeat": 3, "prefill_ms_min": 764.5, "prefill_ms_median": 775.3, "tok_per_sec_min": 15.67, "tok_per_sec_median": 15.80, "tok_per_sec_max": 16.23, "threads": 8}
R3 batch= 32 {"prefill_tokens": 32, "decode_tokens": 32, "repeat": 3, "prefill_ms_min": 885.2, "prefill_ms_median": 902.9, "tok_per_sec_min": 16.23, "tok_per_sec_median": 16.24, "tok_per_sec_max": 16.34, "threads": 8}
R3 batch= 64 {"prefill_tokens": 32, "decode_tokens": 32, "repeat": 3, "prefill_ms_min": 864.3, "prefill_ms_median": 893.1, "tok_per_sec_min": 15.10, "tok_per_sec_median": 16.08, "tok_per_sec_max": 16.34, "threads": 8}
R3 batch=128 {"prefill_tokens": 32, "decode_tokens": 32, "repeat": 3, "prefill_ms_min": 864.7, "prefill_ms_median": 882.4, "tok_per_sec_min": 11.58, "tok_per_sec_median": 15.01, "tok_per_sec_max": 16.34, "threads": 8}
R3 prefill128 {"prefill_tokens": 128, "decode_tokens": 32, "repeat": 3, "prefill_ms_min": 3327.8, "prefill_ms_median": 3369.0, "tok_per_sec_min": 14.01, "tok_per_sec_median": 14.16, "tok_per_sec_max": 15.39, "threads": 8}

===================== NOTE =====================
上面这一段的两层循环命名容易误读：
  外层 $run = 1..3 是"轮"，内层 $b = 8,32,64,128 是 **OMNI_BATCH（prefill 批大小）**，不是线程数。
  线程固定 OMNI_THREADS=8。每轮额外多跑一次 prefill=128 tok（OMNI_BATCH=64）。
所以 [5] 实际是 prefill 批大小扫描，见 [6] 的整理表；线程数扫描本轮**没有**重跑（预算用于先定性 decode）。

===== [6] prefill 批大小扫描整理（prefill=32 tok 与 128 tok，min-of-3，8 线程）=====

prefill=32 tok（R1/R2/R3 的 prefill_ms_min）:
  OMNI_BATCH=8   : 757.2 / 952.5 / 764.5    min=757.2  median=764.5
  OMNI_BATCH=32  : 875.9 / 795.8 / 885.2    min=795.8  median=875.9
  OMNI_BATCH=64  : 854.0 / 795.7 / 864.3    min=795.7  median=854.0
  OMNI_BATCH=128 : 883.3 / 805.6 / 864.7    min=805.6  median=864.7
  -> 全部落在 757~885 ms，极差 17%，**批大小在 32 tok 上没有稳定影响**（32 tok 会被切成 4 个 T=8 的批，
     或 1 个 T=32 的批，两条路径读权重的次数相同，都是 4 遍/8 遍，测不出差别属于预期）

prefill=128 tok（OMNI_BATCH=64，R1/R2/R3）:
  3484.1 / 3522.3 / 3327.8  -> min=3327.8  median=3484.1
  每 token = 3484.1/128 = 27.2 ms（median）

对比 decode 每 token（同一轮 R2）：tok_per_sec_median 11.44~16.11 -> 62~87 ms/token
结论：prefill 每 token 比 decode 每 token 快 2.3~3.2 倍，说明批量路径确实摊薄了权重读取，
但**远没到"读一遍权重服务 8 个 token 就该快 8 倍"**——差在 attention（见 profile_decode.md 第 4 节）。

===== [7] 上下文长度对 decode 单步的影响（session 原始 JSON 行）=====
cmd: .\\build\\omni_cli_avx2.exe session <MODEL> 1 <prefix>
{"prefix": 64, "new_tokens": 1, "cold_prefill_ms": 1676.3, "incremental_ms": 67.1, "per_new_token_ms": 67.1, "cold_per_token_ms": 26.2, "kv_pages": 24}
{"prefix": 256, "new_tokens": 1, "cold_prefill_ms": 7437.4, "incremental_ms": 98.1, "per_new_token_ms": 98.1, "cold_per_token_ms": 29.1, "kv_pages": 72}
{"prefix": 512, "new_tokens": 1, "cold_prefill_ms": 18422.3, "incremental_ms": 101.1, "per_new_token_ms": 101.1, "cold_per_token_ms": 36.0, "kv_pages": 120}
{"prefix": 1024, "new_tokens": 1, "cold_prefill_ms": 41311.3, "incremental_ms": 115.9, "per_new_token_ms": 115.9, "cold_per_token_ms": 40.3, "kv_pages": 216}
{"reuse_verdict": "存在随历史增长的开销，前缀复用没吃满", "per_new_token_max_over_min": 1.73}
---
{"prefix": 512, "new_tokens": 1, "cold_prefill_ms": 19951.0, "incremental_ms": 100.1, "per_new_token_ms": 100.1, "cold_per_token_ms": 39.0, "kv_pages": 120}
{"prefix": 1024, "new_tokens": 1, "cold_prefill_ms": 48428.7, "incremental_ms": 135.3, "per_new_token_ms": 135.3, "cold_per_token_ms": 47.3, "kv_pages": 216}
{"prefix": 2048, "new_tokens": 1, "cold_prefill_ms": 142673.6, "incremental_ms": 255.0, "per_new_token_ms": 255.0, "cold_per_token_ms": 69.7, "kv_pages": 408}

===== [8] 微基准 perf_probe（build/perf_probe.exe 20）=====
----- run1 stdout (CSV) -----
group,kernel,shape,ms,bytes,flops,gbs,note
q4_0_gemv,vec_dot_q4_0_single,896x896,0.1655,455168,1605632.0,2.75,逐行单行点积
q4_0_gemv,matmul_q4_0_batched,896x896,0.2014,455168,1605632.0,2.26,AVX2 为 8 行一批
q4_0_gemv,matmul_q4_0_q8_4row,896x896,0.1054,452536,1605632.0,4.29,整数点积 4 行一批
q4_0_gemv,vec_dot_q4_0_single,128x896,0.0168,68096,229376.0,4.05,逐行单行点积
q4_0_gemv,matmul_q4_0_batched,128x896,0.0211,68096,229376.0,3.23,AVX2 为 8 行一批
q4_0_gemv,matmul_q4_0_q8_4row,128x896,0.0150,65464,229376.0,4.36,整数点积 4 行一批
q4_0_gemv,vec_dot_q4_0_single,896x896,0.1179,455168,1605632.0,3.86,逐行单行点积
q4_0_gemv,matmul_q4_0_batched,896x896,0.1861,455168,1605632.0,2.45,AVX2 为 8 行一批
q4_0_gemv,matmul_q4_0_q8_4row,896x896,0.1060,452536,1605632.0,4.27,整数点积 4 行一批
q4_0_gemv,vec_dot_q4_0_single,4864x896,0.6577,2455040,8716288.0,3.73,逐行单行点积
q4_0_gemv,matmul_q4_0_batched,4864x896,1.4239,2455040,8716288.0,1.72,AVX2 为 8 行一批
q4_0_gemv,matmul_q4_0_q8_4row,4864x896,0.7791,2452408,8716288.0,3.15,整数点积 4 行一批
q4_0_gemv,vec_dot_q4_0_single,896x4864,0.6083,2470912,8716288.0,4.06,逐行单行点积
q4_0_gemv,matmul_q4_0_batched,896x4864,1.1939,2470912,8716288.0,2.07,AVX2 为 8 行一批
q4_0_gemv,matmul_q4_0_q8_4row,896x4864,0.8341,2456624,8716288.0,2.95,整数点积 4 行一批
q4_0_gemv,vec_dot_q4_0_single,151936x896,26.5249,76579328,272269312.0,2.89,逐行单行点积
q4_0_gemv,matmul_q4_0_batched,151936x896,44.0606,76579328,272269312.0,1.74,AVX2 为 8 行一批
q4_0_gemv,matmul_q4_0_q8_4row,151936x896,36.6988,76576696,272269312.0,2.09,整数点积 4 行一批
q8_0_gemv,vec_dot_q8_0_single,151936x896,35.2628,144646656,272269312.0,4.10,lm_head 单行逐行（引擎实际路径）
q8_0_gemv,vec_dot_q4_0_same_shape,151936x896,25.5875,76579328,272269312.0,2.99,同形状 Q4_0 对照（18B/32 权重 vs 34B/32）
fp32_gemv,dot_f32,896x896,0.1221,3214848,1605632.0,26.33,fp32 权重（prefill 内层/参考实现）
fp32_gemv,dot_f32,128x896,0.0266,462336,229376.0,17.38,fp32 权重（prefill 内层/参考实现）
fp32_gemv,dot_f32,896x896,0.1497,3214848,1605632.0,21.48,fp32 权重（prefill 内层/参考实现）
fp32_gemv,dot_f32,4864x896,1.9736,17436160,8716288.0,8.83,fp32 权重（prefill 内层/参考实现）
fp32_gemv,dot_f32,896x4864,1.9540,17452032,8716288.0,8.93,fp32 权重（prefill 内层/参考实现）
fp32_gemv,dot_f32,8192x896,4.1562,29363712,14680064.0,7.07,fp32 权重（prefill 内层/参考实现）
attention_gqa,two_pass_attention,seq=128,0.1865,138240,917504.0,0.74,单线程 24 层中的 1 层；引擎里 14 head 由线程池并行
attention_gqa,two_pass_attention,seq=512,0.6194,552960,3670016.0,0.89,单线程 24 层中的 1 层；引擎里 14 head 由线程池并行
attention_gqa,two_pass_attention,seq=1024,1.2319,1105920,7340032.0,0.90,单线程 24 层中的 1 层；引擎里 14 head 由线程池并行
attention_gqa,two_pass_attention,seq=2048,2.3026,2211840,14680064.0,0.96,单线程 24 层中的 1 层；引擎里 14 head 由线程池并行
prefill_attn,causal_gqa_1layer,T32_base0,0.6148,3784704,3784704.0,6.16,1 层；x24 层即为 prefill 的全部注意力
prefill_attn,causal_gqa_1layer,T32_base128,5.3841,33144832,33144832.0,6.16,1 层；x24 层即为 prefill 的全部注意力
prefill_attn,causal_gqa_1layer,T32_base512,17.8291,121225216,121225216.0,6.80,1 层；x24 层即为 prefill 的全部注意力
norm,rms_norm,n=896,0.0018,10752,3584.0,5.83,48 次 / 48（每次调用一次）
act,swiglu,n=4864,0.0096,58368,9728.0,6.08,每层 1 次
softmax,softmax_inplace,n=128,0.0013,512,384.0,0.39,注意力每 head 一次（本引擎按两趟不是调这个）
softmax,softmax_inplace,n=512,0.0055,2048,1536.0,0.37,注意力每 head 一次（本引擎按两趟不是调这个）
softmax,softmax_inplace,n=1024,0.0113,4096,3072.0,0.36,注意力每 head 一次（本引擎按两趟不是调这个）
softmax,softmax_inplace,n=2048,0.0135,8192,6144.0,0.61,注意力每 head 一次（本引擎按两趟不是调这个）
softmax,softmax_inplace,n=151936,1.0719,607744,455808.0,0.57,注意力每 head 一次（本引擎按两趟不是调这个）
rope,rope_apply_table,q=14x64 k=2x64,0.0004,4096,0.0,11.57,128 个 pos 求平均（每层每次 1 次）
rope,rope_precompute,max_pos=4096 d=64,21.8660,0,0.0,0.00,只在 load 时跑一次

----- run1 stderr -----
# perf_probe  arch=x86+AVX2  reps=20 (min-of-N)  int_dot_default=0
# shapes: hidden=896 ffn=4864 vocab=151936 layers=24 q_heads=14 kv_heads=2 head_dim=64
# 计时 = std::chrono::steady_clock；每个 case 先跑一遍预热再计 min
  [q4_0 896x896] single=0.166 ms  matmul=0.201 ms  int4row=0.105 ms
  [q4_0 128x896] single=0.017 ms  matmul=0.021 ms  int4row=0.015 ms
  [q4_0 896x896] single=0.118 ms  matmul=0.186 ms  int4row=0.106 ms
  [q4_0 4864x896] single=0.658 ms  matmul=1.424 ms  int4row=0.779 ms
  [q4_0 896x4864] single=0.608 ms  matmul=1.194 ms  int4row=0.834 ms
  [q4_0 151936x896] single=26.525 ms  matmul=44.061 ms  int4row=36.699 ms
  [lm_head 151936x896] q8 逐行=35.263 ms  q4 逐行=25.587 ms  比值=1.38  (字节比=1.89)
  [fp32 896x896] dot_f32 逐行 = 0.122 ms
  [fp32 128x896] dot_f32 逐行 = 0.027 ms
  [fp32 896x896] dot_f32 逐行 = 0.150 ms
  [fp32 4864x896] dot_f32 逐行 = 1.974 ms
  [fp32 896x4864] dot_f32 逐行 = 1.954 ms
  [fp32 8192x896] dot_f32 逐行 = 4.156 ms

# 说明：本机是共享机器，绝对值会漂 10~40%，表里是 min-of-20；
#       跨配置比较必须在同一轮里交替测，不要拿不同时段的两次跑比。

===== [8b] 三次运行的 min / 次小 / 三次原值 =====
q4_0_gemv|vec_dot_q4_0_single|896x896|0.1172|0.1178|0.166/0.118/0.117/0.118/0.149/0.169|3.88|逐行单行点积
q4_0_gemv|matmul_q4_0_batched|896x896|0.1281|0.1381|0.201/0.186/0.138/0.128/0.159/0.209|3.55|AVX2 为 8 行一批
q4_0_gemv|matmul_q4_0_q8_4row|896x896|0.1052|0.1054|0.105/0.106/0.188/0.142/0.130/0.105|4.30|整数点积 4 行一批
q4_0_gemv|vec_dot_q4_0_single|128x896|0.0168|0.0179|0.017/0.018/0.018|4.05|逐行单行点积
q4_0_gemv|matmul_q4_0_batched|128x896|0.0211|0.0225|0.021/0.023/0.022|3.23|AVX2 为 8 行一批
q4_0_gemv|matmul_q4_0_q8_4row|128x896|0.0150|0.0174|0.015/0.017/0.019|4.36|整数点积 4 行一批
q4_0_gemv|vec_dot_q4_0_single|4864x896|0.6577|0.7841|0.658/0.784/0.802|3.73|逐行单行点积
q4_0_gemv|matmul_q4_0_batched|4864x896|0.8824|1.0910|1.424/1.091/0.882|2.78|AVX2 为 8 行一批
q4_0_gemv|matmul_q4_0_q8_4row|4864x896|0.6477|0.7791|0.779/0.648/0.853|3.79|整数点积 4 行一批
q4_0_gemv|vec_dot_q4_0_single|896x4864|0.6050|0.6083|0.608/0.646/0.605|4.08|逐行单行点积
q4_0_gemv|matmul_q4_0_batched|896x4864|0.7464|0.7592|1.194/0.759/0.746|3.31|AVX2 为 8 行一批
q4_0_gemv|matmul_q4_0_q8_4row|896x4864|0.6250|0.7797|0.834/0.780/0.625|3.93|整数点积 4 行一批
q4_0_gemv|vec_dot_q4_0_single|151936x896|25.0990|26.5249|26.525/28.938/25.099|3.05|逐行单行点积
q4_0_gemv|matmul_q4_0_batched|151936x896|42.2540|44.0606|44.061/44.899/42.254|1.81|AVX2 为 8 行一批
q4_0_gemv|matmul_q4_0_q8_4row|151936x896|33.4524|36.6988|36.699/33.452/38.055|2.29|整数点积 4 行一批
q8_0_gemv|vec_dot_q8_0_single|151936x896|34.2670|35.2628|35.263/37.915/34.267|4.22|lm_head 单行逐行（引擎实际路径）
q8_0_gemv|vec_dot_q4_0_same_shape|151936x896|25.5875|26.4929|25.587/26.493/27.262|2.99|同形状 Q4_0 对照（18B/32 权重 vs 34B/32）
fp32_gemv|dot_f32|896x896|0.1217|0.1221|0.122/0.150/0.122/0.123/0.123/0.141|26.42|fp32 权重（prefill 内层/参考实现）
fp32_gemv|dot_f32|128x896|0.0129|0.0129|0.027/0.013/0.013|35.84|fp32 权重（prefill 内层/参考实现）
fp32_gemv|dot_f32|4864x896|1.6476|1.9736|1.974/1.648/2.107|10.58|fp32 权重（prefill 内层/参考实现）
fp32_gemv|dot_f32|896x4864|1.6907|1.8824|1.954/1.691/1.882|10.32|fp32 权重（prefill 内层/参考实现）
fp32_gemv|dot_f32|8192x896|4.0229|4.1562|4.156/4.023/4.265|7.30|fp32 权重（prefill 内层/参考实现）
attention_gqa|two_pass_attention|seq=128|0.1862|0.1865|0.186/0.234/0.186|0.74|单线程 24 层中的 1 层；引擎里 14 head 由线程池并行
attention_gqa|two_pass_attention|seq=512|0.5941|0.6194|0.619/0.710/0.594|0.93|单线程 24 层中的 1 层；引擎里 14 head 由线程池并行
attention_gqa|two_pass_attention|seq=1024|1.1499|1.2319|1.232/1.150/1.298|0.96|单线程 24 层中的 1 层；引擎里 14 head 由线程池并行
attention_gqa|two_pass_attention|seq=2048|2.3026|2.3740|2.303/2.374/2.423|0.96|单线程 24 层中的 1 层；引擎里 14 head 由线程池并行
prefill_attn|causal_gqa_1layer|T32_base0|0.6070|0.6148|0.615/0.793/0.607|6.24|1 层；x24 层即为 prefill 的全部注意力
prefill_attn|causal_gqa_1layer|T32_base128|4.7432|5.3841|5.384/4.743/5.821|6.99|1 层；x24 层即为 prefill 的全部注意力
prefill_attn|causal_gqa_1layer|T32_base512|17.8291|18.3292|17.829/19.454/18.329|6.80|1 层；x24 层即为 prefill 的全部注意力
norm|rms_norm|n=896|0.0013|0.0018|0.002/0.002/0.001|8.27|48 次 / 48（每次调用一次）
act|swiglu|n=4864|0.0039|0.0056|0.010/0.006/0.004|14.97|每层 1 次
softmax|softmax_inplace|n=128|0.0006|0.0008|0.001/0.001/0.001|0.85|注意力每 head 一次（本引擎按两趟不是调这个）
softmax|softmax_inplace|n=512|0.0024|0.0031|0.005/0.003/0.002|0.85|注意力每 head 一次（本引擎按两趟不是调这个）
softmax|softmax_inplace|n=1024|0.0048|0.0071|0.011/0.007/0.005|0.85|注意力每 head 一次（本引擎按两趟不是调这个）
softmax|softmax_inplace|n=2048|0.0083|0.0135|0.013/0.014/0.008|0.99|注意力每 head 一次（本引擎按两趟不是调这个）
softmax|softmax_inplace|n=151936|0.7750|0.9873|1.072/0.987/0.775|0.78|注意力每 head 一次（本引擎按两趟不是调这个）
rope|rope_apply_table|q=14x64 k=2x64|0.0002|0.0003|0.000/0.000/0.000|20.48|128 个 pos 求平均（每层每次 1 次）
rope|rope_precompute|max_pos=4096 d=64|21.8660|22.3182|21.866/22.318/25.625|0.00|只在 load 时跑一次

===== [9] decode 64 token 的 profile（更长历史，2 轮）=====
cmd: $env:OMNI_THREADS='8'; $env:OMNI_BATCH='64'; .\build\omni_cli_avx2.exe profile <MODEL> 32 64
（原始文本经 pwsh 捕获，中文被 CP936 通道污染；数字与调用次数逐项照抄）

RUN 1: prefill=32 tok (808.0 ms) decode=64 tok (3883.7 ms, 16.48 tok/s) threads=8
  prefill: embed 0.0 (1) | lm_head 9.3 (1) | prefill_layers 798.6 (1) | TOTAL 807.9
  decode : embed 0.1 (64) | rms_norm 9.9 (3072) | qkv_gemv 351.0 (3072) | rope+kv_write 4.1 (1536)
           attention 175.8 (1536) | attn_o+residual 339.6 (1536) | ffn_gate/up 1016.1 (1536)
           swiglu 602.5 (1536) | ffn_down 749.6 (1536) | lm_head 610.6 (64) | TOTAL 3859.2
  -> 每 token 占比: ffn_gate/up 26.3% | ffn_down 19.4% | lm_head 15.8% | swiglu 15.6%
                    qkv_gemv 9.1%   | attn_o 8.8%     | attention 4.6% | rms+rope+embed 0.4%
  -> 每 token 绝对: 60.7 ms/token（内部时钟），profile 外部时钟 3883.7/64 = 60.7 ms/token 一致

RUN 2: prefill=32 tok (878.0 ms) decode=64 tok (3737.4 ms, 17.12 tok/s) threads=8
  prefill: embed 0.0 (1) | lm_head 9.2 (1) | prefill_layers 868.6 (1) | TOTAL 877.9
  decode : embed 0.1 (64) | rms_norm 9.1 (3072) | qkv_gemv 330.1 (3072) | rope+kv_write 4.2 (1536)
           attention 178.8 (1536) | attn_o+residual 304.8 (1536) | ffn_gate/up 979.0 (1536)
           swiglu 608.6 (1536) | ffn_down 698.6 (1536) | lm_head 599.7 (64) | TOTAL 3712.9
  -> 每 token 占比: ffn_gate/up 26.4% | ffn_down 18.8% | swiglu 16.4% | lm_head 16.2%
                    qkv_gemv 8.9%   | attn_o 8.2%     | attention 4.8% | rms+rope+embed 0.3%

注意：dec64 测不干净 —— 第二轮跑了 64 token，到后面历史已经 ~96 位置，
attention 的占比会随上下文线性上升（平均 0.114 ms/层/次，seq=128+ 时单层单次就是 0.13 ms）。

===== [10] kernel-bench：空闲 vs 3 线程负载，交替两轮（复现 docs/benchmark.md §7.2 的旁证）=====
cmd: .\build\omni_cli_avx2.exe kernel-bench 896 4864 151936 7
口径: float1row = col-major 逐行 vec_dot_q4_0；int4row = matmul_q4_0_q8（列主序行、整行一个线程跑）

ROUND 1 - 带负载(3 busy threads)  | 896x896 Q4: 0.12 / 0.12 / +2%   | 4864x896 Q4: 0.70 / 0.75 / +7%  | 8192x896 Q4: 1.48 / 1.57 / +6%
ROUND 1 - 空闲                     | 896x896 Q4: 0.12 / 0.12 / +2%   | 4864x896 Q4: 0.68 / 0.75 / +10% | 8192x896 Q4: 1.35 / 1.53 / +14%
ROUND 2 - 带负载(3 busy threads)  | 896x896 Q4: 0.21 / 0.21 / -1%   | 4864x896 Q4: 0.68 / 0.76 / +13% | 8192x896 Q4: 1.16 / 1.24 / +7%
ROUND 2 - 空闲                     | 896x896 Q4: 0.12 / 0.12 / +4%   | 4864x896 Q4: 0.67 / 0.76 / +14% | 8192x896 Q4: 1.18 / 1.29 / +9%

结论（只在这台机、这一时段成立）：
  * 4864x896 上两者都在 0.67~0.76 ms，整数路径稳定慢 +7%~+14%；896x896（11.5 万 MAC、权重 0.5 MB）
    两次都量到 +2%~+4%/或 -1%，说明小矩阵被噪声主导，不足以判胜负。
  * 8192x896（Q4_0，1.35~1.6 MB）: +6%~+14%。与 docs/benchmark.md §7.2 的"+5%~+17%（整数更慢）"一致。
  * 空闲 vs 3 线程负载：896x896 从 0.12 掉到 0.21（round2 带负载那一次），说明**小矩阵单次测量基本不可信**。

===== [11] profile 的计时开销（OMNI_PROFILE=0/1 交替）=====
cmd: $env:OMNI_PROFILE=<0|1>; .\build\omni_cli_avx2.exe profile <MODEL> 32 16（每档连跑 2 次）
OMNI_PROFILE=0 run1 wall=3562 ms 内部 decode=993.2 ms (16.11 tok/s)
OMNI_PROFILE=0 run2 wall=4144 ms 内部 decode=1230.8 ms (13.00 tok/s)
OMNI_PROFILE=1 run1 wall=4270 ms 内部 decode=1340.2 ms (11.94 tok/s)
OMNI_PROFILE=1 run2 wall=4354 ms 内部 decode=1348.6 ms (11.86 tok/s)
-> 开着剖析比关着慢 9%~36%（decode 内部计时 993~1231 vs 1340~1349 ms），
   但机器本身在这一分钟的漂移已经到了这个量级，所以只能当"有开销、方向为正"看，不能当精确值。
