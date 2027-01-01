package com.omniedge.demo

import android.util.Log
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

/**
 * OmniEngine：Kotlin 侧对 JNI 的薄封装。
 *
 * 分工：
 *   Kotlin  -> 文本 <-> token id（Tokenizer）、线程调度、UI 回调
 *   C++     -> mmap + 大核线程池 + Q4 算子 + KV Cache + 采样
 *
 * 模型走 mmap：native init 不做 "读进内存"，所以 load() 是毫秒级；
 * 真正的缺页成本摊在 prefill 的按层预取里（见 core_engine/src/omni_loader.cpp）。
 */
class OmniEngine(private val modelPath: String) {

    /** 对外回调：拿到的是已经完成 UTF-8 解码的字符串片段。 */
    fun interface TokenCallback {
        fun onToken(piece: String)
    }

    /** JNI 回调接口（必须是 public，native 侧按类名查找）。 */
    fun interface TokenSink {
        fun onToken(id: Int)
    }

    data class Params(
        val maxTokens: Int = 256,
        val temperature: Float = 0.7f,
        val topK: Int = 40,
        val topP: Float = 0.9f,
        val nThreads: Int = 0,          // 0 = 按大核拓扑自动决定
        val maxContext: Int = 2048,
        val useVulkan: Boolean = false
    )

    @Volatile private var handle: Long = 0L
    private val busy = AtomicBoolean(false)
    private var tokenizer: Tokenizer? = null
    private var loadInfo: String = ""
    /** META 解读结果：架构、分词方言、对话模板、eps —— 决定"这个模型到底能不能正确跑" */
    var meta: ModelMeta? = null
        private set
    /** 对话模板。加载后一定有值（认不出就是 PLAIN 续写模式，并带说明）。 */
    var chatSpec: ChatTemplate.Spec? = null
        private set

    val isReady: Boolean get() = handle != 0L

    /** 分词器词表大小。256 表示退化成"每字节一个 token"的占位实现。 */
    val tokenizerSize: Int get() = tokenizer?.size() ?: 0

    /**
     * 是不是**真的**分词器。
     *
     * 为什么要把这个单独暴露出来：从 GGUF 转出来的模型如果 META 里没有词表，
     * 分词器会静默退化成 byteLevel(256)。这时模型照样加载、照样吐 token，
     * 但输入被拆成裸字节、输出是一串重复 id —— 用户看到的就是"胡说八道"。
     * 静默降级比报错更坏，所以上层拿它来挡住生成并明确提示。
     */
    val hasRealTokenizer: Boolean get() = tokenizerSize > 256

    fun load(params: Params = Params()): String {
        check(handle == 0L) { "已经加载过了，先 close()" }
        val file = File(modelPath)
        require(file.exists()) { "模型不存在: " + modelPath }

        handle = nativeLoad(modelPath, params.nThreads, params.maxContext, params.useVulkan)
        check(handle != 0L) { "nativeLoad 失败，看 logcat 的 [Omni] 行" }

        val metaBytes = nativeMeta(handle)
        val metaJson = if (metaBytes == null) "{}" else String(metaBytes, Charsets.UTF_8)
        val m = ModelMeta.parse(metaJson)
        meta = m
        tokenizer = Tokenizer.fromMeta(metaJson) ?: Tokenizer.byteLevel(256)
        chatSpec = ChatTemplate.detect(m.chatTemplate) { t -> tokenizer?.has(t) == true }
        loadInfo = nativeInfo(handle) + " tokenizer=" + (tokenizer?.size() ?: 0) +
            " arch=" + m.arch + " pre=" + (m.tokenizerPre.ifEmpty { "?" }) +
            " 模板=" + (chatSpec?.note ?: "-")
        val why = m.unsupportedReason()
        if (why != null) {
            // 不抛异常（权重是好的，BENCH 还能跑），但把话说清楚，由上层决定要不要挡住生成
            loadInfo += "\n⚠ 这个模型当前无法正确运行：\n" + why
            Log.w(TAG, "model unsupported: " + why)
        } else if (!hasRealTokenizer) {
            loadInfo += "\n⚠ 分词器缺失：已退化成逐字节模式，输出一定是乱码。" +
                "请用这个版本的 App 重新转换 .gguf。"
            Log.w(TAG, "tokenizer fallback engaged: size=" + tokenizerSize)
        }
        Log.i(TAG, loadInfo)
        return loadInfo
    }

    /** 能不能正确生成。返回 null 表示可以，否则是原因。 */
    fun runnableReason(): String? {
        val m = meta ?: return "META 解析失败"
        val why = m.unsupportedReason()
        if (why != null) return why
        if (!hasRealTokenizer) return "分词器缺失（当前 $tokenizerSize），生成结果一定是乱码"
        return null
    }

    fun generate(prompt: String, params: Params, callback: TokenCallback?): String {
        val h = handle
        require(h != 0L) { "模型未加载" }
        check(busy.compareAndSet(false, true)) { "上一次生成还没结束" }

        val tk = tokenizer ?: Tokenizer.byteLevel(256)
        val ids = tk.encode(prompt)
        val pending = ByteArrayOutputStream(256)
        val text = StringBuilder()
        val lock = Any()

        try {
            val ok = nativeGenerate(h, ids, params.maxTokens, params.temperature,
                                    params.topK, params.topP) { id ->
                val bytes = tk.tokenBytes(id)
                if (bytes != null && bytes.isNotEmpty()) {
                    synchronized(lock) {
                        pending.write(bytes)
                        val decoded = takeCompleteUtf8(pending)
                        if (decoded.isNotEmpty()) {
                            text.append(decoded)
                            callback?.onToken(decoded)
                        }
                    }
                }
            }
            if (!ok) Log.w(TAG, "nativeGenerate 返回 false（上下文用尽或 EOS）")
            return synchronized(lock) { text.toString() }
        } finally {
            busy.set(false)
        }
    }

    /**
     * 增量 UTF-8 解码：一个中文字符可能被拆进两个 token（3 字节跨包），
     * 所以只输出"已经完整的字符"，不完整的前缀留在 buffer 里等下一包。
     *
     * 返回本次可以安全解码的字符串，并把未消费的字节留在 buf 里。
     */
    private fun takeCompleteUtf8(buf: ByteArrayOutputStream): String {
        val all = buf.toByteArray()
        if (all.isEmpty()) return ""
        val end = completeUtf8Prefix(all)
        if (end <= 0) return ""
        buf.reset()
        if (end < all.size) buf.write(all, end, all.size - end)
        return String(all, 0, end, Charsets.UTF_8)
    }

    /** 返回 all 中"从 0 开始完整字符"的长度；尾部被截断的多字节字符留在下一轮。 */
    private fun completeUtf8Prefix(all: ByteArray): Int {
        var i = all.size - 1
        var back = 0
        while (i >= 0 && back < 3) {
            val v = all[i].toInt() and 0xFF
            if (v and 0xC0 == 0x80) { i--; back++; continue }      // 续字节
            val need = when {
                v and 0x80 == 0x00 -> 1
                v and 0xE0 == 0xC0 -> 2
                v and 0xF0 == 0xE0 -> 3
                v and 0xF8 == 0xF0 -> 4
                else -> 1
            }
            return if (all.size - i < need) i else all.size
        }
        return all.size
    }

    fun benchmark(): String {
        val h = handle
        require(h != 0L) { "模型未加载" }
        val json = nativeBenchmark(h, 8, 32)
        Log.i(TAG, "benchmark: " + json)
        return json
    }

    /** 多轮对话：保留前缀 KV 页，只算新增 token（TTFT 不随历史增长）。 */
    fun resetContext(keepPrefixTokens: Int = 0) {
        val h = handle
        if (h != 0L) nativeReset(h, keepPrefixTokens)
    }

    fun stats(): String {
        val h = handle
        return if (h == 0L) "{}" else nativeStats(h)
    }

    fun info(): String = loadInfo

    fun topology(): String = nativeTopology()

    fun close() {
        val h = handle
        handle = 0L
        tokenizer = null
        if (h != 0L) nativeFree(h)
    }

    companion object {
        private const val TAG = "Omni"

        init {
            System.loadLibrary("omni_jni")
        }

        fun defaultModelPath(context: android.content.Context): String {
            val dir = context.getExternalFilesDir(null) ?: context.filesDir
            return File(dir, "qwen2.5-0.5b-int4.omniex").absolutePath
        }
    }

    // ---------------- JNI ----------------
    private external fun nativeLoad(path: String, nThreads: Int, maxContext: Int, useVulkan: Boolean): Long
    private external fun nativeGenerate(
        handle: Long, tokens: IntArray, maxTokens: Int,
        temperature: Float, topK: Int, topP: Float, sink: TokenSink
    ): Boolean
    private external fun nativeBenchmark(handle: Long, warmup: Int, steps: Int): String
    private external fun nativeReset(handle: Long, keepPrefix: Int)
    private external fun nativeStats(handle: Long): String
    private external fun nativeInfo(handle: Long): String
    private external fun nativeMeta(handle: Long): ByteArray?
    private external fun nativeTopology(): String
    private external fun nativeFree(handle: Long)
}
