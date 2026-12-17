# 精选机型目录（手机端）

> 由 `scripts/gen_catalog.py` 生成，`size_bytes` 来自磁盘上的真实文件，不是手写。
> 只收 **qwen2 系**（引擎实现了的架构）。llama-3.2-1B 质量未达标，故意不在目录里。

## 支持清单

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

## 下载链接

### Qwen2.5-0.5B-Instruct · Q4_0

- 大小：408.9 MB（428730208 字节）
- modelscope：https://modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/master/qwen2.5-0.5b-instruct-q4_0.gguf
- hf-mirror：https://hf-mirror.com/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf

### Qwen2.5-0.5B-Instruct · Q4_K_M

- 大小：468.6 MB（491400032 字节）
- modelscope：https://modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/master/qwen2.5-0.5b-instruct-q4_k_m.gguf
- hf-mirror：https://hf-mirror.com/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf

### Qwen2.5-0.5B-Instruct · Q8_0

- 大小：644.4 MB（675710816 字节）
- modelscope：https://modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/master/qwen2.5-0.5b-instruct-q8_0.gguf
- hf-mirror：https://hf-mirror.com/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf

### Qwen2.5-1.5B-Instruct · Q4_0

- 大小：1016.8 MB（1066227232 字节）
- modelscope：https://modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/master/qwen2.5-1.5b-instruct-q4_0.gguf
- hf-mirror：https://hf-mirror.com/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_0.gguf

### Qwen2.5-1.5B-Instruct · Q4_K_M

- 大小：1065.6 MB（1117320736 字节）
- modelscope：https://modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/master/qwen2.5-1.5b-instruct-q4_k_m.gguf
- hf-mirror：https://hf-mirror.com/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf

### Qwen2.5-3B-Instruct · Q4_0

- 大小：1905.3 MB（1997879712 字节）
- modelscope：https://modelscope.cn/models/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/master/qwen2.5-3b-instruct-q4_0.gguf
- hf-mirror：https://hf-mirror.com/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_0.gguf

### Qwen2.5-Coder-0.5B-Instruct · Q4_0

- 大小：408.9 MB（428730240 字节）
- modelscope：https://modelscope.cn/models/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/master/qwen2.5-coder-0.5b-instruct-q4_0.gguf
- hf-mirror：https://hf-mirror.com/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-0.5b-instruct-q4_0.gguf

### Qwen2.5-Coder-1.5B-Instruct · Q4_0

- 大小：1016.8 MB（1066227264 字节）
- modelscope：https://modelscope.cn/models/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/master/qwen2.5-coder-1.5b-instruct-q4_0.gguf
- hf-mirror：https://hf-mirror.com/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-1.5b-instruct-q4_0.gguf

## 用法

1. 手机上点开上面的链接下载 `.gguf`；
2. 用「① 选模型」选中它，点「② 转换并加载」；
3. 直接对话（模板 / 分词方言 / eps 都从 GGUF 自己读，不用手配）。

或者 App 内「推荐模型」列表里点一下按钮，链接会复制到剪贴板，浏览器粘贴即可。
