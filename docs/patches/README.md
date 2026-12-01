# docs/patches —— 历史补丁存档

这里的两个文件是**真机修复过程**的原始记录（OnePlus PKG110 / SM8550）：

| 文件 | 内容 |
|---|---|
| `omni_affinity.fixed.cpp` | 修复后的完整实现（当时直接替换仓库文件） |
| `topology-fix-notes.cpp` | 修复函数 + 设计注释的独立片段 |

**当前状态**：这些逻辑已经并入 `core_engine/src/omni_affinity.cpp`（v0.7.0），
并额外抽出了可单测的纯函数 `select_performance_cores()`。
保留这里是为了留下"怎么发现问题"的证据链，不是让大家去用这两个文件。

对应的问题复盘见 `docs/device-report/DEVICE_REPORT.md`。
