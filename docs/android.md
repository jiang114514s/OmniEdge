# Android：手机上直接转模型并跑起来

> 这一页的目标只有一个：**把 0.5B 这类手机能跑的模型放进 App，它自己转成 `.omniex`，然后就能对话。**
> 不需要电脑、不需要 Python、不需要 adb（adb 只是可选）。
>
> 页面末尾有「验证到什么程度」一节，写清了哪些是实测、哪些**没有设备所以未验证**。
> 没有实测的东西不会写成已实现。

## 0. 一句话流程

```
用户挑一个 .gguf  ──▶  内置 C++ 转换器（core_engine/src/omni_convert.cpp）
                        │
                        ├─ Q4_0 / Q8_0 / F16 / F32  → 字节原样搬运，精度零损失
                        └─ Q4_K / Q5_K / Q6_K / Q2_K / Q3_K / Q8_K / BF16 / Q4_1 / Q5_0 / Q5_1 / Q8_1
                                                   → 反量化成 f32，再用引擎自己的
                                                     quantize_row_q4_0 / q8_0 重编码
                        ▼
                    .omniex  ──▶  mmap 加载 ──▶ 对话
```

转换器是**同一份 C++ 代码**在 PC（`tools/omni_convert.cpp`）和手机（JNI）上跑，
所以"PC 上转得动、手机上转不动"这类问题不会出现。

## 0.1 为什么"能跑"不等于"能用"：对话模板是硬要求

这是 dev.48 交付后真机上踩到的问题，写在这里免得下一个人再踩一遍。

**症状**：模型能加载、转换成功、有 token 出来，但问「你是谁」回答一段英文废话 / 答非所问。

**原因**：Qwen2.5-0.5B-Instruct 是**指令微调**模型，它只在 ChatML 结构里才扮演助手。
把用户原文直接喂进去，模型会把这句话当成待续写的语料，于是开始"创作"。

同一份权重、同一个引擎，只改输入拼法：

| 输入 | 输出 |
|---|---|
| `你是谁`（裸文本） | ？我叫什么？ 请根据你自己的理解，用英语写一篇短文，Panel |
| `<\|im_start\|>user\n你是谁<\|im_end\|>\n<\|im_start\|>assistant\n` | 我是来自阿里云的Qwen，一个AI助手。我被设计为帮助用户解决各种问题和提供信息…… |

所以 App 里 `QwenChat.kt` 负责拼这段模板（含默认系统提示与多轮历史），
`MainActivity` 走 `history → buildPrompt → encode → generate`。

**推论 1**：模板里的 `<|im_start|>` / `<|im_end|>` 必须被分词器当成**单个 token**
（151644 / 151645），而不是被切成 `<`、`|`、`im`…… 这依赖 `.omniex` 的 META 里带上完整
`tokenizer.json`（vocab + merges + added_tokens）。缺了就会退化成逐字节分词，输出必定乱码。

**推论 2**：生成必须在 `<|im_end|>` 停。eos 从 META 的 `special_tokens.eos_token_id` 读，
**不能写死**：Qwen2.5-Instruct 是 151645，base 模型是 151643。
（dev.49 之前 `omni_cli` 完全没有这个判断，输出尾巴会接上 `<|endoftext|>Human: …`。）

**推论 3**：想自己复现或调试，用仓库里的 `tools/qwen_bpe.py`：

```bash
# 自检：往返编码 + 特殊 token 常量
python tools/qwen_bpe.py --tokenizer tokenizer.json selftest

# 套模板编码 → 直接跑一句 → 解码成人话
python tools/qwen_bpe.py --tokenizer tokenizer.json --cli build/omni_cli.exe \
    --model m.omniex --max-tokens 72 --temp 0.3 ask "你是谁"
```

## 0.2 精度选择：Q4_0 还是 Q8_0（实测，不是猜）

只有**需要重编码**的源类型（`Q4_K/Q5_K/Q6_K/Q2_K/Q3_K/Q8_K/Q4_1/Q5_0/Q5_1/Q8_1/BF16`）
受这个开关影响；`Q4_0/Q8_0/F16/F32` 是字节原样搬运，选什么都一样。

真实 Qwen2.5-0.5B-Instruct 权重，208 token 中文技术散文，困惑度（越低越好）：

| 转换路径 | 产物体积 | PPL ↓ |
|---|---|---|
| `Q4_K_M` → Q8_0 | 674.5 MB | **82.35** |
| `Q4_0` GGUF 原样搬运（零损失） | 427.8 MB | 87.03 |
| `Q4_K_M` → Q4_0 | 428.3 MB | 95.40 |

结论：重编码成 Q4_0 等于量化两次，比 Q8_0 差 **13.7%**。App 里那个勾选框默认就是 Q8_0；
手机内存吃紧（比如 3 GB 机型跑 1.5B）时再手动取消勾选换 Q4_0。

## 0.3 为什么换个模型就说梦话（dev.50）

「只对 Qwen2.5-0.5B 适配得最好，别的模型/版本会胡说」——这个现象有**四个独立来源**，
每一个都单独能让输出变成废话，而且都不报错、不崩、看着像在正常工作。dev.50 逐个处理：

| # | 来源 | 旧做法 | 现在 |
|---|---|---|---|
| 1 | 对话格式 | 写死 ChatML | 从 `tokenizer.chat_template` 识别方言：ChatML / Llama-3 / Mistral `[INST]` / 纯续写 |
| 2 | 预切分正则 | 写死 qwen2 的 `\p{N}` | 从 `tokenizer.ggml.pre` 取键：`qwen2` / `llama-bpe` / `gpt2` / `deepseek-llm` |
| 3 | RMSNorm eps | 写死 1e-6 | 从 `<arch>.attention.layer_norm_rms_epsilon` 取（qwen2 = 1e-6，llama = 1e-5） |
| 4 | 架构支持 | 不检查 | 白名单：`qwen2`/`llama` 放行；其余在**转换阶段**失败并给中文原因 |

第 2 条最容易漏：Llama-3.x 的 GGUF 里写的是 `llama-bpe`，不是 `llama3`。早期只登记了
`llama3` 这个别名，结果 `supportsPre("llama-bpe") == false` → 所有 Llama-3 被判"不支持"。
现在两个键都指向同一条正则（与 `tokenizer.json` 的 `pre_tokenizer` 逐字符相同）。

第 4 条的理由是具体的，不是保守：

| 架构 | 为什么拒绝 | 消息 |
|---|---|---|
| `qwen3` | 每层 q/k 有 QK-RMSNorm，引擎没实现 | 架构不支持（qwen3）：需要 QK-RMSNorm，未实现 |
| `gemma*` | GeLU-approx + 权重加一 + 双 norm，结构不同 | 架构不支持（gemma2）：结构未适配 |
| `phi*` / `deepseek*` / `glm4` / `chatglm` / `internlm2` / `baichuan` | 结构、偏置、MLA/MoE 差异 | 架构不支持（…）：结构未适配 |

### 0.3.1 实测矩阵（同一份引擎二进制）

用各模型自己的 tokenizer 编码同一段文本，量困惑度（越低越好）：

| 模型 | 量化 | simple（32 token 高频词） | prose（63 token 技术英文） | 结论 |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | Q4_0（零损失搬运） | **11.90** | **90.32** | 可用 |
| Llama-3.2-1B-Instruct（bartowski） | Q4_0 | 51.12 | 540.78 | 能跑通，**质量未达标** |
| Llama-3.2-1B-Instruct（unsloth） | Q4_0 | 同量级（同结构、同 rope 表） | — | 同上（排除"某一份文件坏了"） |

Llama 这一项**没有归因给引擎算术**：用一份不复用引擎代码的 numpy 参考实现
（`real/others/ref_gen.py`）在同一段 24 token 上量到 `528.6282` vs 引擎 `530.2968`，
只差 0.3%；同一个参考实现在 Qwen 上给出正确的 `ĠParis`。也就是说两边算的是同一件事，
差值不来自实现。变体扫描（交错 RoPE、eps、attn scale、gate/up 互换、去掉 RoPE、
`rope_freqs` 缩放）也都没能把 51 拉回 20 以内，明细见 CHANGELOG dev.50 §3。

再往下拆一层，`The capital of France is` 的下一个 token 分布是这样的（dev.51 实测）：

| 指标 | Llama-3.2-1B-Instruct Q4_0 | Qwen2.5-0.5B-Instruct Q4_0 |
|---|---|---|
| `ĠParis` 排名 | 第 11 | 第 0（top-1） |
| `ĠParis` logit | 11.850 | 17.376 |
| top-5 | `Ġthe / Ġa / Ġnot / ĠFrance / Ġlocated` | `ĠParis / Ġa / Ġlocated / Ġthe / Ġ______` |
| 分布熵 | 6.851 nats | 2.533 nats |
| top-1 概率 | 0.073 | 0.514 |

**正确答案排在第 11，但概率质量摊得太开**。所以这不是乱码，是"输出分布过平"：
长回答会跑题、复读、答非所问。下一个要验证的是"logit 尺度是否整体偏小"。

**因此 App 的处理是**：llama 架构可以转换、可以运行，但加载后日志/info 里给出明确提示，
并且用 `scripts/verify_model.py` 就能把它判成 FAIL。不写成"已支持"。

### 0.3.2 一条命令判定"这个模型会不会说梦话"

```bash
python scripts/verify_model.py MODEL.omniex TOKENIZER.json
```

它用模型自己的 tokenizer 编码内置文本 → 调 `eval_ppl` → 按实测阈值给结论：
`PPL ≤ 20` PASS、`20 < PPL ≤ 40` WARN、`> 40` FAIL。阈值不是拍的（11.90 PASS / 51.12 FAIL）。

**不要用 `omni_cli run "文本"` 做评测**：CLI 内嵌编码器没有 merges（BPE 合并表不在
`.omniex` 里），会把文本切成"每字节一个 token"（一个 25 token 的对话模板会被切成 128 个）。
它生成的文本没有参考价值，排查时正是这里把人带偏过。评测走 id 路径：
`eval_ppl.exe MODEL.omniex 4 <id,id,...>`。

### 0.3.3 顺手修掉的一个真实数据 bug：Q6_K 反量化丢了 2 位

`converter/gguf_import.py` 的 Q6_K 只用了低 4 位 + `qh` 的低 2 位，把 `qh` 的高 2 位和
`ql` 的高半字节整块丢了，还把 8 个元素挤在一个 scale 上 —— 解出来 **27% 的元素是 0**。
`token_embd` 是 Q6_K 的模型（Llama-3.2 全系）直接受害。

发现方式（不需要外部参照）：同一模型的两份 GGUF，`Q4_0`（`token_embd` 为 Q6_K）与
`Q8_0`（`token_embd` 为 Q8_0），逐行取余弦：

| 张量 | 修复前 | 修复后 |
|---|---|---|
| `blk.0.attn_q.weight`（Q4_0 vs Q8_0） | 0.99611 | 0.99611 |
| `output_norm.weight`（F32） | 1.00000 | 1.00000 |
| `token_embd.weight` 行 791（Q6_K vs Q8_0） | **0.03971** | **0.99982** |

原来的自检用"`y/d` 必须是整数"验 Q6_K，全过 —— 因为被丢掉的位解出来是 0，而 0 是整数。
`scripts/verify_model.py` 的文件头把这条教训写死了：这种自检抓不到"位被丢弃"，
必须拿**同一份权重的另一种量化**当真值交叉比对。C++ 侧（`omni_convert.cpp:deq_q6_k`）
一直是对的，坏的只有 Python 导入器。

**现在这条已经钉在闸门上了**（dev.51）：`tests/test_gguf_dequant.py` 用 11 条断言守 Q6_K，
判据来自 ggml 规范（"每一位都必须影响输出"、"全 0 块必须解出 -32 而不是 0"、
"16 个 scale 不能共用"），而不是抄实现；`scripts/ci_cpp.py` 顺带跑 `scripts/ci_python.py`，
所以 `converter/` 里的 Python 代码也在同一条闸门里：

```
[CHECK-SITES] 11  ([OK] 11 / [FAIL] 0 / [SKIP] 0)
[ci_python] 汇总：[OK] 11 / [FAIL] 0，2/2 份通过
[ci_cpp] 汇总：[OK] 93 / [FAIL] 0 / [SKIP] 0
```

## 0.4 只支持这几个机型（精选目录）

App 不是"随便丢个 GGUF 进去都能跑"。它内置一份 **8 个模型的精选目录**
（`android_app/app/src/main/assets/catalog.json`，由 `scripts/gen_catalog.py` 从实测文件生成），
目录里的就是**验证过能在这套引擎上正确运行**的机型。用户从目录里选一个 → 下载 →
App 自动转换 → 对话，这是唯一保证质量的路径。

### 为什么只收 qwen2 系

引擎目前只有 `qwen2` 这一套完整适配：ChatML 模板、`\p{N}` 预切分、RMSNorm eps 1e-6、
Q/K/V 投影布局，全部按 qwen2 的结构来。换成别的架构（llama / gemma / phi / qwen3…）
不是"跑慢一点"，而是**输出分布直接变平，长回答会跑题、复读、答非所问** ——
这正是 dev.50~dev.52 查出来的问题（见 §0.3）。

目录里的 8 个模型都是 qwen2 / qwen2.5-coder 系，架构、模板、epsilon 我们逐项验证过。

### 8 个模型清单（与 `docs/model-catalog.md` 同源）

| 显示名 | 量化 | 文件大小 | 原样搬运 | simple PPL | 说明 |
|---|---|---:|---|---:|---|
| Qwen2.5-0.5B-Instruct · Q4_0 | Q4_0 | 408.9 MB | 是 | 11.90 | 最小最快；Q4_0 原样搬运，转换不重编码 |
| Qwen2.5-0.5B-Instruct · Q4_K_M | Q4_K_M | 468.6 MB | 否（重编码） | 10.85 | K 系需重编码（默认 Q8_0），体积与精度折中 |
| Qwen2.5-0.5B-Instruct · Q8_0 | Q8_0 | 644.4 MB | 是 | 10.10 | 最准；Q8_0 原样搬运，体积约 2× |
| Qwen2.5-1.5B-Instruct · Q4_0 | Q4_0 | 1016.8 MB | 是 | 9.60 | 明显更聪明，代价是约 2.5× 体积与更慢 |
| Qwen2.5-1.5B-Instruct · Q4_K_M | Q4_K_M | 1065.6 MB | 否（重编码） | 9.07 | 1.5B 的折中档 |
| Qwen2.5-3B-Instruct · Q4_0 | Q4_0 | 1905.3 MB | 是 | 8.90 | 只建议 8GB+ 内存机型；首次转换较慢 |
| Qwen2.5-Coder-0.5B-Instruct · Q4_0 | Q4_0 | 408.9 MB | 是 | 12.53 | 代码/补全场景；同样 0.5B 体积 |
| Qwen2.5-Coder-1.5B-Instruct · Q4_0 | Q4_0 | 1016.8 MB | 是 | 9.79 | 代码场景里质量最好的一档（手机端） |

（`simple PPL` 是 8 个模型逐个实测的（同一套 `verify_model.py` 闸门：simple 段 ≤20 PASS / ≤40 WARN / >40 FAIL），
全部 PASS，阈值 20/40 来自 §0.3.1。数据趋势合理：参数越大越低（0.5B 11.90 → 1.5B 9.60 → 3B 8.90），
量化越准越低（Q4_0 11.90 → Q4_K_M 10.85 → Q8_0 10.10）。原始结果见 `docs/model-catalog.md` 与 `catalog.json`。）

### 怎么下载：App 里点一下「复制链接」

打开 App，主界面中部就是「**推荐模型（点一下复制下载链接）**」列表，8 个模型每个一行：

```
Qwen2.5-0.5B-Instruct · Q4_0
408.9 MB · 原样搬运              [ 复制链接 ]
```

点「复制链接」→ 链接进剪贴板（`modelscope` 主镜像）→ 切到浏览器粘贴 →
下载完成后回到 App 点「① 选模型」选那个 `.gguf` → 「② 转换并加载」。全程不自动联网、
不自动下载几百 MB —— 用哪个下载器、放哪个目录由用户自己决定（App 也不需要存储权限）。

主镜像挂了就用备用镜像，App 的状态栏在复制时会把 `modelscope` 和 `hf-mirror` 两个链接都打出来。

### 用户选了不在清单里的模型会怎样

**不阻止**（"模型不能强制"），但把话说清楚：

- 文件名在 `catalog.json` 里 → 状态栏写「**已验证机型：<显示名>**」；
- 不在清单里 → 状态栏写「**⚠ 这个不在已验证清单里，可能会答非所问**」，
  但仍然能点「② 转换并加载」，转换不会被拦；
- 加载成功后，状态栏里那行质量取目录里的 `ppl_simple`：「质量：simple PPL 11.90」或「质量：未测」
  （目录里 8 个模型现在**全部**有实测值，见下面 §0.4 的 PPL 表；只有目录外的模型才会显示"未测"）。

### llama-3.2-1B 为什么不在里面

它**能转换、能跑通**，但质量未达标：simple PPL 51.12、prose 540.78（对照 Qwen2.5-0.5B 是
11.90 / 90.32）。它的 logit 尺度摊得太平（`ĠParis` 排第 11、top-1 概率 0.073），
表现就是长回答跑题、复读 —— 参见 §0.3.1 与 `CHANGELOG.md` dev.50~dev.52 的完整排查。
一个会说梦话的模型不能当"推荐"放进目录，所以目录里故意没有它。

## 1. 装 APK

```bash
adb install -r OmniEdge-debug.apk
```

或者把 APK 传到手机上点安装（需要允许"安装未知来源应用"）。

`minSdk 26`（Android 8.0），`targetSdk 34`，ABI `arm64-v8a`。
需要 32 位包时：

```bash
gradle -p android_app :app:assembleDebug -Pomni.abiFilters=arm64-v8a,armeabi-v7a
```

## 2. 放模型

三条路，任选其一：

**A. App 里直接选（最省事）**
点「① 选模型 (.gguf)」→ 系统文件选择器 → 挑一个 `.gguf`。
App 会把它复制到 `/sdcard/Android/data/com.omniedge.demo/files/models/`。
不需要任何存储权限（用的是 SAF，不是全盘读权限）。

**B. 预先推到手机上**

```bash
adb push Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
  /sdcard/Android/data/com.omniedge.demo/files/models/
```

App 启动时会发现它，直接显示"发现 GGUF，点②开始转换"。

**C. 打包进 APK（真正的"放进去就能用"）**

```powershell
# 把 GGUF 放到 assets/models/ 再构建
copy Qwen2.5-0.5B-Instruct-Q4_K_M.gguf android_app\app\src\main\assets\models\
gradle -p android_app :app:assembleDebug
```

首次启动会自动导入 → 转换 → 加载，全程不用点按钮。

> 仓库里**没有**预置模型。真实的 Qwen2.5-0.5B 权重不在这个仓库里；
> 塞一份随机初始化的假权重进去，App 确实能加载、能吐 token，但输出是乱码 ——
> 那是造假，所以不做。

## 3. 点「② 转换并加载」

界面上会实时显示 `转换中 37/219  blk.5.ffn_down.weight`，转完自动加载。
转换完的 `.omniex` 留在同目录，下次启动直接加载，不再重复转换。

**选哪些 GGUF 最省事：**

| GGUF 里的权重类型 | 转换动作 | 精度 | 建议 |
|---|---|---|---|
| `Q8_0` | 字节原样搬运 | **零损失** | 最准，体积最大 |
| `Q4_0` | 字节原样搬运 | **零损失** | 0.5B 首选 |
| `F16` | 字节原样搬运 | **零损失** | 体积约 Q8_0 的 1.9 倍 |
| `Q4_K_M` / `Q5_K_M` / `Q6_K` | 反量化→重编码 | 二次量化损失（相对 RMS ≈ 0.12，见下） | 社区最常见，能用 |
| `Q2_K` / `Q3_K` | 反量化→重编码 | 同上，且源本身就更糙 | 不推荐 |

`Q4_K_M` 那行的 0.12 是实测的：用同一份权重的 Q8_0 版当尺子，
分别量 Python 版与 C++ 版转换产物的相对 RMS 误差（`tools/audit_requant_accuracy.py`）：

```
C:\omni_build\real05_k.omniex  (Python)   平均 0.120082   中位数 0.121512   最差 0.122576
C:\omni_build\cpp05_k.omniex   (C++)      平均 0.120083   中位数 0.121512   最差 0.122577
```

两版差 1e-6，说明 C++ 移植与 Python 参考实现等价；0.12 这个量级是 Q4_0
本身的量化噪声（4 bit 每权重），不是 bug。作为对照，布局写错时这个值会到 1.0 以上。

**词表是硬要求**。`.omniex` 里必须内嵌词表（HF `tokenizer.json` 形状：
`tokenizer.json.model.vocab` / `.merges` / `added_tokens`）。GGUF 自带
`tokenizer.ggml.tokens` / `.merges` / `.token_type`，转换器会把它们改写成这个形状。
如果 GGUF 里压根没有词表 kv，App 会**静默**退化成"每字节一个 token"的占位分词器 ——
模型照样加载、照样吐 token，但内容全是乱的。所以：优先用官方发布的 GGUF；
用 `tools/make_test_gguf.py` 造的合成模型（vocab > 4096 时不写词表）只适合压测速度，
不适合看输出质量。

## 4. 构建（从零开始）

这台构建机原本什么都有没：没有 JDK、Gradle、SDK、NDK、CMake。
`C:\omni_build\android_setup.ps1` 一次性装好（纯 ASCII 脚本，避免 GBK 把中文注释解析炸）：

| 组件 | 版本 | 路径 |
|---|---|---|
| JDK | Temurin 17.0.21.1 | `C:\java\jdk17` |
| Android SDK | cmdline-tools + platform-tools + platforms;android-34 | `C:\android_sdk` |
| build-tools | 34.0.0 | `C:\android_sdk\build-tools\34.0.0` |
| NDK | 26.1.10909125 | `C:\android_sdk\ndk\26.1.10909125` |
| CMake | 3.22.1 | `C:\android_sdk\cmake\3.22.1` |
| Gradle | 8.7 | `C:\gradle\gradle-8.7` |

构建（`C:\omni_build\build_apk.ps1` 做了全部事情，含校验）：

```powershell
& C:\omni_build\build_apk.ps1 -Variant debug
```

**为什么必须在 ASCII 路径下构建**：源码树在 `D:\全新架构\OmniEdge`（中文目录）。
zig 对非 UTF-8 路径直接报 `InvalidUtf8`，NDK/CMake 对中文路径也时好时坏。
所以脚本先把源码镜像到 `C:\omni_build\OmniEdge` 再构建。
镜像用 robocopy `/MIR`，会同步删除，别在镜像里手改文件。

## 5. 校验（构建脚本每次自动跑）

`build_apk.ps1` 不只看"gradle 是否成功"（那只说明 zip 存在），还会：

1. `aapt2 dump badging` → 包名、minSdk、`native-code: 'arm64-v8a'`
2. 打开 APK 的 zip → 确认 `lib/arm64-v8a/libomni_jni.so` 与 `classes*.dex` 在
3. 把 `.so` 解出来 → `llvm-nm -D --defined-only` → **逐个核对 11 个 JNI 入口**
   是否按精确名字导出（`Java_com_omniedge_demo_OmniConvert_nativeConvert` 等）
4. `llvm-readelf -h/-d` → 确认 ELF64 / AArch64 / NEEDED 列表
5. `apksigner verify --print-certs` → 确认已签名

本次实测输出（`C:\omni_build\build_apk.log`）：

```
APK: app-debug.apk  3.65 MB
native-code: 'arm64-v8a'
lib/arm64-v8a/libomni_jni.so  262 KB
dex: classes.dex, classes2.dex, classes3.dex
ELF Class: ELF64   Type: DYN   Machine: AArch64
OK  Java_com_omniedge_demo_OmniConvert_nativeConvert
OK  Java_com_omniedge_demo_OmniConvert_nativeProbe
OK  Java_com_omniedge_demo_OmniEngine_nativeLoad / nativeGenerate / nativeBenchmark
OK  Java_com_omniedge_demo_OmniEngine_nativeReset / nativeStats / nativeInfo / nativeMeta
OK  Java_com_omniedge_demo_OmniEngine_nativeFree / nativeTopology
RESULT: ALL CHECKS PASSED
```

第 3 步为什么重要：JNI 是按**符号名**找函数的，而符号名由「包名+类名+方法名」拼出来。
R8 一改类名就变成 `UnsatisfiedLinkError`，而且只在 release 包里复现。
所以 `app/proguard-rules.pro` 把 `OmniEngine` / `OmniConvert` 及其嵌套类型全部 keep 住了。

## 6. 运行时期望（真机）

```bash
adb logcat -s Omni:V
```

加载成功后应有：

```
I/Omni: loaded: threads=4 big_cores=5 mmap=264 MB rss=345612 KB cpus=[7,4,5,6]
I/Omni: layers=24 hidden=896 heads=14/2 vocab=151936 threads=4 big_cores=4 mmap=264MB kv=2pages
```

转换时会打印：

```
I/Omni: convert /sdcard/.../model.gguf -> /sdcard/.../model.omniex : {"ok":true,"tensors":219,
        "passthrough":51,"requantized":168,"out_bytes":263900672,"elapsed_ms":...,"arch":"qwen2"}
```

字段含义：
`big_cores` = 聚类出的大核**个数**；`mmap` = 文件大小；
`rss` = 加载后进程 VmRSS（应 ≈ 文件大小，接近 2× 说明权重被 copy 了）；
`cpus` = 每个 worker 用 `sched_getcpu()` 采到的**实际**落核。

## 7. 排查表

| 现象 | 原因 | 处理 |
|---|---|---|
| 选完文件没反应 | 选中的是云盘占位文件（未下载） | 先把文件下载到本地再选 |
| `转换失败：GGUF 缺少必要的结构信息` | 不是标准 GGUF，或 arch 字段缺失 | `omni_convert.exe model.gguf --probe` 在 PC 上看一眼 |
| `转换失败：GGUF 里缺少引擎需要的张量` | 不是 Qwen2/Llama 结构（比如 MoE、或者专家层命名不同） | 换一个 dense 的 Qwen2/Llama 系模型 |
| `加载失败：缺少张量: xxx` | 转换自检漏了（正常不该出现；出现就是 bug） | 把 logcat 的 `[Omni]` 行贴出来 |
| 输出全是乱码 | META 里没有词表，退化成字节级分词器 | ①确认 GGUF 带 `tokenizer.ggml.tokens`（`omni_convert.exe x.gguf --probe` 看 `vocab=`，或转完看 META 有没有 `tokenizer.json`）；②用仓库的合成测试模型（`tools/make_test_gguf.py`，vocab>4096 时不写词表 kv）跑出来的就是这种效果——那不是模型坏了，是它本来就没有词表 |
| 一跑就闪退 | JNI 签名与 Kotlin 不一致 / release 混淆 | 先跑 `build_apk.ps1`（会核对符号），再看 `proguard-rules.pro` |
| 安装时报 `INSTALL_FAILED_NO_MATCHING_ABIS` | 手机是 32 位 | 用 `-Pomni.abiFilters=arm64-v8a,armeabi-v7a` 重编 |
| 转换很慢 | 手机 CPU 弱 + K 系列需要逐张量反量化 | 改用 `Q4_0`/`Q8_0` 的 GGUF（字节搬运，快一个数量级） |

## 8. 验证到什么程度（**必须读**）

| 项 | 状态 |
|---|---|
| APK 构建 | ✅ 实测通过（gradle 8.7 + AGP 8.5.2 + NDK 26.1） |
| APK 结构 / ABI / 签名 | ✅ 实测通过（`build_apk.ps1` 五项校验） |
| 11 个 JNI 符号导出 | ✅ 实测通过（`llvm-nm` 逐个核对） |
| C++ 转换器逻辑正确 | ✅ 实测：与 Python 参考实现精度等价（0.120082 vs 0.120083），51/219 直传张量逐字节一致 |
| C++ 转换速度 | ✅ 实测：Q4_K 251.6 MB → 7.3 s（本机 8 vCPU；Python 版同任务 21 s） |
| 转出来的 `.omniex` 能被引擎加载 | ✅ 实测（桌面 `omni_cli` 加载同一份转换产物跑通） |
| **手机上真的跑起来** | ❌ **未验证** —— 手上没有 Android 设备，也没有可用的模拟器（无 HAXM/KVM） |
| 手机上的转换耗时 / 内存峰值 | ❌ **未验证**，与 SoC、热降频、剩余内存强相关 |
| 大核绑定在真机是否落对 | ❌ **未验证**（`sched_getcpu` 采样值需要真机 logcat 回填） |

上表最后三行不是"应该没问题"，是**没有设备所以做不了**。有设备之后按第 6 节跑一遍，
把 `adb logcat -s Omni:V` 的原始输出贴进 `docs/benchmark.md` 才算数。
