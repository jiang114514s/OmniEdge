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
        val maxContext: Int = 2048
    )

    @Volatile private var handle: Long = 0L
    private val busy = AtomicBoolean(false)
    private var tokenizer: Tokenizer? = null
    private var loadInfo: String = ""

    val isReady: Boolean get() = handle != 0L

    fun load(params: Params = Params()): String {
        check(handle == 0L) { "已经加载过了，先 close()" }
        val file = File(modelPath)
        require(file.exists()) { "模型不存在: " + modelPath }

        handle = nativeLoad(modelPath, params.nThreads, params.maxContext)
        check(handle != 0L) { "nativeLoad 失败，看 logcat 的 [Omni] 行" }

        val metaBytes = nativeMeta(handle)
        val metaJson = if (metaBytes == null) "{}" else String(metaBytes, Charsets.UTF_8)
        tokenizer = Tokenizer.fromMeta(metaJson) ?: Tokenizer.byteLevel(256)
        loadInfo = nativeInfo(handle) + " tokenizer=" + (tokenizer?.size() ?: 0)
        Log.i(TAG, loadInfo)
        return loadInfo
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
    private external fun nativeLoad(path: String, nThreads: Int, maxContext: Int): Long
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
