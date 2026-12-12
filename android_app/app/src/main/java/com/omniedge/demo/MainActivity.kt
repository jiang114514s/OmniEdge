package com.omniedge.demo

import android.app.Activity
import android.content.Intent
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.text.method.ScrollingMovementMethod
import android.util.Log
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import java.io.File
import kotlin.concurrent.thread

/**
 * OmniEdge 手机端主界面。
 *
 * 用户视角只做三件事：
 *   1. 点「选模型」挑一个手机能跑的模型（.gguf，比如 Qwen2.5-0.5B-Instruct-Q4_K_M）
 *   2. 点「转换」——App 自己把它转成 .omniex（不需要电脑、不需要 Python）
 *   3. 转完自动加载，直接对话
 *
 * 界面全部代码构建（无 XML 布局），理由与之前一致：少一棵 View 树、
 * 少一个渲染线程抢大核，测引擎时更干净。
 */
class MainActivity : AppCompatActivity() {

    private lateinit var pickBtn: Button
    private lateinit var convertBtn: Button
    private lateinit var runBtn: Button
    private lateinit var benchBtn: Button
    private lateinit var input: EditText
    private lateinit var output: TextView
    private lateinit var status: TextView
    private lateinit var q8Box: CheckBox

    private var engine: OmniEngine? = null
    private var pendingGguf: File? = null      // 已选好、还没转的 GGUF
    private var preferQ8 = false               // K 系列重编码成 Q8_0？
    private val history = mutableListOf<ChatTemplate.Turn>()   // 对话历史（ChatML 用）

    companion object {
        private const val REQ_PICK_GGUF = 1001
        private const val TAG = "Omni"
        /** 保留最近 6 条消息（3 轮）。每轮都要重新 prefill，历史越长越慢。 */
        private const val MAX_HISTORY_TURNS = 6
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val pad = (16 * resources.displayMetrics.density).toInt()
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
        }

        status = TextView(this).apply {
            text = "准备就绪"
            textSize = 12f
            typeface = Typeface.MONOSPACE
            setTextIsSelectable(true)
        }
        root.addView(status, lp())

        val row1 = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        pickBtn = Button(this).apply { text = "① 选模型 (.gguf)" }
        convertBtn = Button(this).apply { text = "② 转换并加载" }
        row1.addView(pickBtn, lp(weight = 1f))
        row1.addView(convertBtn, lp(weight = 1f))
        root.addView(row1, lp())

        // Q8_0 vs Q4_0：只对"必须重编码"的源类型（Q4_K/Q5_K/Q6_K/Q2_K/Q3_K/Q8_K…）有意义。
        // Q4_0 / Q8_0 / F16 / F32 的 GGUF 是字节原样搬运，这个开关对它没有影响。
        // 默认勾选：真实权重上实测困惑度差别明显（见 CHANGELOG），而 0.5B 多花的一百多 MB
        // 在手机上不是问题 —— 以前默认 Q4_0 是只想着体积和速度，代价是模型变笨。
        q8Box = CheckBox(this).apply {
            text = "重编码时用 Q8_0（更准，体积约 2×；不勾则用 Q4_0 更省内存）"
            textSize = 12f
            isChecked = true
        }
        root.addView(q8Box, lp())
        preferQ8 = q8Box.isChecked

        input = EditText(this).apply {
            hint = "输入 prompt，例如：用一句话解释什么是 mmap"
            textSize = 15f
            setSingleLine(false)
            minLines = 2
        }
        root.addView(input, lp())

        val row2 = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        runBtn = Button(this).apply { text = "RUN" }
        benchBtn = Button(this).apply { text = "BENCH" }
        row2.addView(runBtn, lp(weight = 1f))
        row2.addView(benchBtn, lp(weight = 1f))
        root.addView(row2, lp())

        output = TextView(this).apply {
            textSize = 15f
            typeface = Typeface.MONOSPACE
            movementMethod = ScrollingMovementMethod()
            setTextIsSelectable(true)
        }
        root.addView(ScrollView(this).apply { addView(output) },
            lp(width = ViewGroup.LayoutParams.MATCH_PARENT, weight = 1f))

        setContentView(root)

        pickBtn.setOnClickListener { pickGguf() }
        convertBtn.setOnClickListener { convertAndLoad() }
        runBtn.setOnClickListener { runGeneration() }
        benchBtn.setOnClickListener { runBenchmark() }

        bootstrap()
    }

    // ------------------------------------------------------------------
    // 启动：优先加载已经转好的模型；没有就提示用户选一个
    // ------------------------------------------------------------------
    private fun bootstrap() {
        val converted = OmniConvert.listConverted(this)
        if (converted.isNotEmpty()) {
            status.text = "发现已转换模型 ${converted.size} 个，正在加载最新一个…\n" +
                converted.first().name
            loadModel(converted.first())
            return
        }
        val ggufs = OmniConvert.listGguf(this)
        if (ggufs.isNotEmpty()) {
            pendingGguf = ggufs.first()
            status.text = "发现 GGUF：${ggufs.first().name}\n点「② 转换并加载」开始转换"
            return
        }
        // 打包进 APK 的内置模型：assets/models/*.gguf
        // 这样"把模型放进 App，打开就能用"是真的能一键走通，不需要 adb、
        // 不需要文件管理器、也不需要电脑。
        val bundled = bundledGgufs()
        if (bundled.isNotEmpty()) {
            status.text = "首次启动：正在导入内置模型 ${bundled.first()}…"
            thread(name = "omni-bundled") {
                try {
                    val f = importBundled(bundled.first())
                    pendingGguf = f
                    runOnUiThread {
                        status.text = "内置模型已就位：${f.name}\n开始转换…"
                        convertAndLoad()
                    }
                } catch (t: Throwable) {
                    Log.e(TAG, "bundled import failed", t)
                    runOnUiThread {
                        status.text = "内置模型导入失败：" + (t.message ?: t.toString())
                    }
                }
            }
            return
        }
        status.text = "还没有模型。点「① 选模型」挑一个 .gguf 文件。\n" +
            "推荐 Qwen2.5-0.5B-Instruct 的 Q4_K_M / Q8_0（手机能跑的 0.5B 级别）\n" +
            "也可以把 GGUF 直接放到：\n" + OmniConvert.modelsDir(this)
    }

    /** APK 里 assets/models/ 下的 .gguf 列表。 */
    private fun bundledGgufs(): List<String> = try {
        assets.list("models")?.filter { it.endsWith(".gguf", ignoreCase = true) }
            ?.sorted() ?: emptyList()
    } catch (t: Throwable) {
        emptyList()
    }

    /** 把内置模型拷到私有目录（已经拷过就复用，避免每次启动重写几百 MB）。 */
    private fun importBundled(name: String): File {
        val dst = File(OmniConvert.modelsDir(this), name)
        if (dst.exists() && dst.length() > 0) return dst
        assets.open("models/$name").use { ins ->
            dst.outputStream().use { outs -> ins.copyTo(outs, 1 shl 20) }
        }
        return dst
    }

    // ------------------------------------------------------------------
    // ① 选模型：系统文件选择器（SAF）
    //
    // 用 SAF 而不是申请 READ_EXTERNAL_STORAGE：Android 10 起分区存储，
    // 申请全盘读权限既难看又会被商店拦；SAF 让用户自己指一个文件，
    // 我们只拿到那一个 Uri 的读权限，用完就复制进私有目录。
    // ------------------------------------------------------------------
    private fun pickGguf() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            // 有些机型对 application/octet-stream 过滤太严，同时给 */*
            type = "*/*"
        }
        startActivityForResult(intent, REQ_PICK_GGUF)
    }

    @Deprecated("用 startActivityForResult 是为了不额外引 activity-ktx 依赖")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != REQ_PICK_GGUF || resultCode != Activity.RESULT_OK) return
        val uri: Uri = data?.data ?: return
        status.text = "正在导入…"
        thread(name = "omni-import") {
            try {
                val file = copyToModels(uri)
                pendingGguf = file
                val probe = OmniConvert.probe(file.absolutePath)
                runOnUiThread {
                    status.text = "已导入 ${file.name}\n${probe.summary()}\n" +
                        "点「② 转换并加载」"
                    output.text = ""
                }
            } catch (t: Throwable) {
                Log.e(TAG, "import failed", t)
                runOnUiThread { status.text = "导入失败：" + (t.message ?: t.toString()) }
            }
        }
    }

    private fun copyToModels(uri: Uri): File {
        val name = queryDisplayName(uri) ?: ("imported-" + System.currentTimeMillis() + ".gguf")
        val dir = OmniConvert.modelsDir(this)
        val dst = File(dir, name)
        // 已经拷过同样大小的文件就复用，别重复写 250MB
        val resolver = contentResolver
        resolver.openInputStream(uri).use { ins ->
            requireNotNull(ins) { "打不开这个文件（可能是云盘占位文件）" }
            if (dst.exists() && dst.length() > 0) return dst
            dst.outputStream().use { outs -> ins.copyTo(outs, 1 shl 20) }
        }
        return dst
    }

    private fun queryDisplayName(uri: Uri): String? {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { c ->
                if (c.moveToFirst()) {
                    val idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (idx >= 0) return c.getString(idx)
                }
            }
        return uri.lastPathSegment?.substringAfterLast('/')
    }

    // ------------------------------------------------------------------
    // ② 转换并加载
    // ------------------------------------------------------------------
    private fun convertAndLoad() {
        val gguf = pendingGguf
        if (gguf == null) {
            status.text = "先点「① 选模型」选一个 .gguf 文件"
            return
        }
        val out = OmniConvert.targetFor(gguf, this)
        preferQ8 = q8Box.isChecked    // 每次转换都读一次，别让用户改了开关却没生效

        convertBtn.isEnabled = false
        pickBtn.isEnabled = false
        runBtn.isEnabled = false
        status.text = "开始转换 ${gguf.name}…"

        thread(name = "omni-convert") {
            val t0 = System.currentTimeMillis()
            val outcome = try {
                OmniConvert.convert(gguf.absolutePath, out.absolutePath, preferQ8) { d, t, stage ->
                    if (d == t || d % 8 == 0) {
                        runOnUiThread { status.text = "转换中 ${d}/${t}  $stage" }
                    }
                }
            } catch (t: Throwable) {
                Log.e(TAG, "convert threw", t)
                runOnUiThread {
                    status.text = "转换异常：" + (t.message ?: t.toString())
                    convertBtn.isEnabled = true
                    pickBtn.isEnabled = true
                }
                return@thread
            }

            if (!outcome.ok) {
                runOnUiThread {
                    status.text = "转换失败：" + outcome.error +
                        "\n（gguf: ${gguf.name}）"
                    convertBtn.isEnabled = true
                    pickBtn.isEnabled = true
                }
                return@thread
            }

            val wall = System.currentTimeMillis() - t0
            runOnUiThread {
                status.text = "转换完成 ${wall} ms\n" +
                    "张量 ${outcome.tensors}（原样搬运 ${outcome.passthrough}，" +
                    "重编码 ${outcome.requantized}）\n" +
                    "输出 ${"%.1f".format(outcome.outBytes / 1048576.0)} MB → ${out.name}\n" +
                    "正在加载…"
            }
            loadModel(out)
        }
    }

    // ------------------------------------------------------------------
    // 加载引擎
    // ------------------------------------------------------------------
    private fun loadModel(file: File) {
        thread(name = "omni-load") {
            try {
                engine?.close()
                engine = null
                val eng = OmniEngine(file.absolutePath)
                val info = eng.load()
                engine = eng
                history.clear()
                runOnUiThread {
                    status.text = info
                    output.text = ""
                    convertBtn.isEnabled = true
                    pickBtn.isEnabled = true
                    runBtn.isEnabled = true
                    // 旧版 App（词表修复之前）转出来的 .omniex 里没有 tokenizer，
                    // 加载能成功但生成必然是乱码。发现这种情况就自动用同名 .gguf 重转一次，
                    // 不让用户自己去猜"为什么它胡说"。
                    if (!eng.hasRealTokenizer) maybeReconvert(file)
                }
            } catch (t: Throwable) {
                Log.e(TAG, "load failed", t)
                runOnUiThread {
                    status.text = "加载失败：" + (t.message ?: t.toString())
                    convertBtn.isEnabled = true
                    pickBtn.isEnabled = true
                }
            }
        }
    }

    /** 当前 .omniex 缺词表时，找同名 .gguf 重新转换。找不到就只报错，不假装没事。 */
    private fun maybeReconvert(loaded: File) {
        val gguf = OmniConvert.listGguf(this).firstOrNull {
            OmniConvert.targetFor(it, this).absolutePath == loaded.absolutePath
        }
        if (gguf == null) {
            status.text = status.text.toString() +
                "\n\n没有找到对应的 .gguf 源文件，无法自动重转。" +
                "请点「① 选模型」重新选一次。"
            return
        }
        status.text = status.text.toString() + "\n\n检测到旧格式产物，正用 ${gguf.name} 重新转换…"
        pendingGguf = gguf
        convertAndLoad()
    }

    private fun runGeneration() {
        val eng = engine
        if (eng == null) {
            status.text = "还没有加载模型"
            return
        }
        // 模型与分词器是否真的能"说人话"。不能就挡住并说明，绝不先跑起来再胡说。
        val why = eng.runnableReason()
        if (why != null) {
            status.text = "这个模型当前无法正确运行：\n" + why +
                "\n\n（BENCH 仍可跑：它只测吞吐，不看语义。）"
            return
        }

        val userText = input.text.toString().ifBlank { "你好" }
        history.add(ChatTemplate.Turn("user", userText))
        ChatTemplate.trim(history, MAX_HISTORY_TURNS)
        // 关键：模板来自模型自己的 chat_template（ChatML / Llama-3 / [INST] / 续写），
        // 不是写死的家族假设。用错模板的模型不会报错，只会答非所问。
        val spec = eng.chatSpec ?: ChatTemplate.detect(null) { false }
        val prompt = ChatTemplate.build(spec, history)

        runBtn.isEnabled = false
        output.text = ""
        status.text = "生成中…"
        eng.resetContext(0)

        thread(name = "omni-gen") {
            val t0 = System.currentTimeMillis()
            var firstTokenAt = 0L
            val text = eng.generate(prompt, OmniEngine.Params(maxTokens = 128)) { piece ->
                if (firstTokenAt == 0L) firstTokenAt = System.currentTimeMillis()
                runOnUiThread { output.append(piece) }
            }
            val total = System.currentTimeMillis() - t0
            val ttft = if (firstTokenAt == 0L) 0 else firstTokenAt - t0
            val answer = text.trim()
            if (answer.isNotEmpty()) {
                history.add(ChatTemplate.Turn("assistant", answer))
                ChatTemplate.trim(history, MAX_HISTORY_TURNS)
            }
            runOnUiThread {
                input.setText("")
                status.text = eng.stats() +
                    "\nTTFT $ttft ms / 总 $total ms / 字数 ${text.length}" +
                    " / 历史 ${history.size} 条（prompt ${prompt.length} 字符）"
                runBtn.isEnabled = true
            }
        }
    }

    private fun runBenchmark() {
        val eng = engine
        if (eng == null) {
            status.text = "还没有加载模型"
            return
        }
        benchBtn.isEnabled = false
        thread(name = "omni-bench") {
            val json = eng.benchmark()
            runOnUiThread {
                status.text = json
                benchBtn.isEnabled = true
            }
        }
    }

    override fun onDestroy() {
        engine?.close()
        engine = null
        super.onDestroy()
    }

    private fun lp(
        width: Int = ViewGroup.LayoutParams.MATCH_PARENT,
        height: Int = ViewGroup.LayoutParams.WRAP_CONTENT,
        weight: Float = 0f
    ): LinearLayout.LayoutParams = LinearLayout.LayoutParams(width, height, weight).apply {
        gravity = Gravity.START
        topMargin = (6 * resources.displayMetrics.density).toInt()
    }
}
