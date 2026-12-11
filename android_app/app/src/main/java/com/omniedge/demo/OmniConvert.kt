package com.omniedge.demo

import android.content.Context
import android.util.Log
import org.json.JSONObject
import java.io.File

/**
 * OmniConvert：GGUF -> .omniex 的 Kotlin 侧入口。
 *
 * 为什么单独一个 object，而不是挂在 OmniEngine 上：
 *   转换和"加载推理"是两件互不依赖的事。转换时还没有引擎实例，把它塞进
 *   OmniEngine 会逼着 UI 先 new 一个假引擎。这里做成 object，JNI 符号就是
 *   Java_com_omniedge_demo_OmniConvert_nativeXxx，干净。
 *
 * 真正的干活代码在 C++（core_engine/src/omni_convert.cpp），与桌面端
 * tools/omni_convert.cpp 是**同一份**实现 —— 同一份代码在两处跑，
 * 转换结果可交叉验证，不会出现"PC 上转得动、手机上转不动"。
 */
object OmniConvert {

    private const val TAG = "Omni"

    init {
        System.loadLibrary("omni_jni")
    }

    /** 进度回调：done/total 是张量计数，stage 是阶段名（可读中文）。 */
    fun interface Progress {
        fun onProgress(done: Int, total: Int, stage: String)
    }

    /** GGUF 头部信息（不读权重，毫秒级返回）。 */
    data class Probe(
        val arch: String,
        val name: String,
        val layers: Int,
        val hidden: Int,
        val heads: Int,
        val kvHeads: Int,
        val headDim: Int,
        val ffn: Int,
        val vocab: Int,
        val ropeTheta: Float,
        val tied: Boolean,
        val tensors: Int,
        val fileBytes: Long,
        val types: String
    ) {
        /** 一句话摘要，直接显示在界面上。 */
        fun summary(): String = buildString {
            append(arch).append(" · ").append(layers).append(" 层 · hidden ")
            append(hidden).append(" · ").append(heads).append('/').append(kvHeads)
            append(" 头 · vocab ").append(vocab)
            append("\n类型: ").append(types)
            append("\n大小: ").append(String.format("%.1f MB", fileBytes / 1048576.0))
            append(" · 张量 ").append(tensors)
        }
    }

    /** 转换结果。ok=false 时 error 是可直接展示给用户的中文原因。 */
    data class Outcome(
        val ok: Boolean,
        val error: String,
        val tensors: Int,
        val passthrough: Int,
        val requantized: Int,
        val outBytes: Long,
        val elapsedMs: Long,
        val arch: String,
        val types: String
    )

    /** 只解析头部。失败抛 IllegalArgumentException（带中文原因）。 */
    fun probe(path: String): Probe {
        val json = JSONObject(nativeProbe(path))
        if (!json.optBoolean("ok", false)) {
            throw IllegalArgumentException(json.optString("error", "GGUF 解析失败"))
        }
        return Probe(
            arch = json.optString("arch"),
            name = json.optString("name"),
            layers = json.optInt("layers"),
            hidden = json.optInt("hidden"),
            heads = json.optInt("heads"),
            kvHeads = json.optInt("kv_heads"),
            headDim = json.optInt("head_dim"),
            ffn = json.optInt("ffn"),
            vocab = json.optInt("vocab"),
            ropeTheta = json.optDouble("rope_theta", 1000000.0).toFloat(),
            tied = json.optBoolean("tied"),
            tensors = json.optInt("tensors"),
            fileBytes = json.optLong("file_bytes"),
            types = json.optString("types")
        )
    }

    /**
     * 执行转换。**这是阻塞调用**，必须在后台线程跑（0.5B 大约 10~40 秒，
     * 视权重类型与手机算力而定）。progress 可为 null。
     *
     * preferQ8=true 时 K 系列张量重编码成 Q8_0（更准、体积约 1.9 倍）。
     * Q4_0/Q8_0/F16/F32 的 GGUF 无论怎么设都是原样搬运，零精度损失。
     */
    fun convert(inPath: String, outPath: String, preferQ8: Boolean,
                progress: Progress? = null): Outcome {
        val t0 = System.currentTimeMillis()
        val json = JSONObject(nativeConvert(inPath, outPath, preferQ8, progress))
        val ok = json.optBoolean("ok", false)
        val outcome = Outcome(
            ok = ok,
            error = json.optString("error"),
            tensors = json.optInt("tensors"),
            passthrough = json.optInt("passthrough"),
            requantized = json.optInt("requantized"),
            outBytes = json.optLong("out_bytes"),
            elapsedMs = json.optLong("elapsed_ms", System.currentTimeMillis() - t0),
            arch = json.optString("arch"),
            types = json.optString("types")
        )
        if (ok) {
            Log.i(TAG, "convert ok: ${outcome.tensors} tensors " +
                "(direct ${outcome.passthrough}, requant ${outcome.requantized}), " +
                "${outcome.outBytes / 1048576} MB, ${outcome.elapsedMs} ms")
        } else {
            Log.e(TAG, "convert failed: ${outcome.error}")
        }
        return outcome
    }

    // ---------------- 文件目录约定 ----------------
    //
    // 全部放在 App 私有外部目录（/sdcard/Android/data/com.omniedge.demo/files/models）：
    //   * 不申请任何存储权限（Android 10+ 分区存储下这是唯一免权限的落点）
    //   * adb push / 文件管理器都能看到，便于把大模型预先拷进去
    //   * 卸载 App 时一起清掉，不留垃圾

    fun modelsDir(context: Context): File {
        val base = context.getExternalFilesDir(null) ?: context.filesDir
        return File(base, "models").apply { mkdirs() }
    }

    fun targetFor(gguf: File, context: Context): File {
        val stem = gguf.name.substringBeforeLast('.')
        return File(modelsDir(context), "$stem.omniex")
    }

    fun listConverted(context: Context): List<File> =
        modelsDir(context).listFiles { f -> f.isFile && f.name.endsWith(".omniex") }
            ?.sortedByDescending { it.lastModified() } ?: emptyList()

    fun listGguf(context: Context): List<File> =
        modelsDir(context).listFiles { f -> f.isFile && f.name.endsWith(".gguf") }
            ?.sortedByDescending { it.lastModified() } ?: emptyList()

    // ---------------- JNI ----------------
    // 注意：这两个 native 方法名必须与 C++ 里的符号精确对应：
    //   Java_com_omniedge_demo_OmniConvert_nativeProbe
    //   Java_com_omniedge_demo_OmniConvert_nativeConvert
    private external fun nativeProbe(path: String): String
    private external fun nativeConvert(
        inPath: String, outPath: String, preferQ8: Boolean, sink: Progress?
    ): String
}
