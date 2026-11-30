package com.omniedge.demo

import android.graphics.Typeface
import android.os.Bundle
import android.text.method.ScrollingMovementMethod
import android.util.Log
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import kotlin.concurrent.thread

/**
 * 极简 Demo：一个输入框 + 一个按钮 + 一块输出。
 *
 * 没有 Compose / 没有 XML 布局 —— 故意的：
 *   1. 让"推理引擎"成为仓库里唯一需要读的东西；
 *   2. 少一个渲染线程抢 CPU，benchmark 更干净（我们只有 4 个大核）。
 *
 * 运行前把模型推到：
 *   adb push qwen2.5-0.5b-int4.omniex /sdcard/Android/data/com.omniedge.demo/files/
 */
class MainActivity : AppCompatActivity() {

    private lateinit var input: EditText
    private lateinit var runBtn: Button
    private lateinit var benchBtn: Button
    private lateinit var output: TextView
    private lateinit var status: TextView

    private var engine: OmniEngine? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val pad = (16 * resources.displayMetrics.density).toInt()
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
        }

        status = TextView(this).apply {
            text = "初始化中…"
            textSize = 12f
            typeface = Typeface.MONOSPACE
        }
        root.addView(status, lp(height = ViewGroup.LayoutParams.WRAP_CONTENT))

        input = EditText(this).apply {
            hint = "输入 prompt，例如：用一句话解释什么是 mmap"
            textSize = 15f
            setSingleLine(false)
            minLines = 2
        }
        root.addView(input, lp(height = ViewGroup.LayoutParams.WRAP_CONTENT))

        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        runBtn = Button(this).apply { text = "RUN" }
        benchBtn = Button(this).apply { text = "BENCH" }
        row.addView(runBtn, lp(width = 0, weight = 1f))
        row.addView(benchBtn, lp(width = 0, weight = 1f))
        root.addView(row, lp(height = ViewGroup.LayoutParams.WRAP_CONTENT))

        output = TextView(this).apply {
            textSize = 15f
            typeface = Typeface.MONOSPACE
            movementMethod = ScrollingMovementMethod()
            setTextIsSelectable(true)
        }
        val scroll = ScrollView(this).apply { addView(output) }
        root.addView(scroll, lp(width = ViewGroup.LayoutParams.MATCH_PARENT, weight = 1f))

        setContentView(root)

        thread(name = "omni-init") {
            try {
                val path = OmniEngine.defaultModelPath(this)
                val eng = OmniEngine(path)
                val info = eng.load()
                engine = eng
                runOnUiThread { status.text = info }
            } catch (t: Throwable) {
                Log.e("Omni", "init failed", t)
                runOnUiThread {
                    status.text = "加载失败：" + t.message +
                        "\n把模型 push 到 " + OmniEngine.defaultModelPath(this)
                }
            }
        }

        runBtn.setOnClickListener { runGeneration() }
        benchBtn.setOnClickListener { runBenchmark() }
    }

    private fun runGeneration() {
        val eng = engine ?: return
        val prompt = input.text.toString().ifBlank { "你好" }
        runBtn.isEnabled = false
        output.text = ""
        status.text = "生成中…"
        // 每次 RUN 都当独立请求：清空 KV 页（多轮对话请用 resetContext(keepPrefixTokens)）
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
            runOnUiThread {
                status.text = eng.stats() + "\nTTFT " + ttft + " ms / 总 " + total + " ms / 字数 " + text.length
                runBtn.isEnabled = true
            }
        }
    }

    private fun runBenchmark() {
        val eng = engine ?: return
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
