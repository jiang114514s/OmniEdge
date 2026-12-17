package com.omniedge.demo

import android.content.Context
import android.util.Log
import org.json.JSONObject

/**
 * 精选机型目录（assets/catalog.json）。
 *
 * 为什么要有这个：之前的 App 是"你自己去找一个 GGUF 来"，用户根本不知道该下哪个、
 * 下完也不知道放哪。现在目录里就写着：
 *   - 哪几个模型是**验证过能跑**的（qwen2 系，引擎实现了的架构）；
 *   - 每个模型的真实文件大小（给"剩余空间够不够"用）；
 *   - 两个镜像的下载链接（点一下复制到剪贴板，浏览器粘贴即可）。
 *
 * 目录是 `scripts/gen_catalog.py` 从实测文件生成的，`size_bytes` 来自磁盘，
 * 不是手写的 —— 手写的数字迟早会跟真实文件对不上。
 *
 * 注意：目录里**没有** llama-3.2-1B。它在这套引擎上质量未达标（见 CHANGELOG
 * dev.50~dev.52），放进去等于把"会说梦话的模型"当推荐。宁可不支持。
 */
object Catalog {

    data class Entry(
        val id: String,
        val name: String,
        val family: String,
        val params: String,
        val quant: String,
        val file: String,
        val repo: String,
        val sizeBytes: Long,
        val sizeMb: Double,
        val passthrough: Boolean,
        val pplSimple: Double?,
        val note: String,
        val urls: List<Pair<String, String>>,   // (mirror, url)
    ) {
        fun sizeText(): String = "%.1f MB".format(sizeMb)
        fun primaryUrl(): String = urls.firstOrNull()?.second ?: ""
    }

    @Volatile private var cached: List<Entry>? = null

    /** 读 assets/catalog.json。读不到就返回空表（App 仍能用手动选模型的老路）。 */
    fun load(context: Context): List<Entry> {
        cached?.let { return it }
        val list = try {
            val text = context.assets.open("catalog.json").use { it.readBytes().toString(Charsets.UTF_8) }
            parse(text)
        } catch (t: Throwable) {
            Log.e("Omni", "catalog load failed", t)
            emptyList()
        }
        cached = list
        return list
    }

    fun parse(jsonText: String): List<Entry> {
        val root = runCatching { JSONObject(jsonText) }.getOrNull() ?: return emptyList()
        val arr = root.optJSONArray("models") ?: return emptyList()
        val out = ArrayList<Entry>(arr.length())
        for (i in 0 until arr.length()) {
            val o = arr.optJSONObject(i) ?: continue
            val urls = ArrayList<Pair<String, String>>()
            val ua = o.optJSONArray("urls")
            if (ua != null) {
                for (j in 0 until ua.length()) {
                    val u = ua.optJSONObject(j) ?: continue
                    urls.add(u.optString("mirror") to u.optString("url"))
                }
            }
            out.add(
                Entry(
                    id = o.optString("id"),
                    name = o.optString("name"),
                    family = o.optString("family"),
                    params = o.optString("params"),
                    quant = o.optString("quant"),
                    file = o.optString("file"),
                    repo = o.optString("repo"),
                    sizeBytes = o.optLong("size_bytes"),
                    sizeMb = o.optDouble("size_mb", 0.0),
                    passthrough = o.optBoolean("passthrough"),
                    pplSimple = if (o.has("ppl_simple") && !o.isNull("ppl_simple")) o.optDouble("ppl_simple") else null,
                    note = o.optString("note"),
                    urls = urls,
                )
            )
        }
        return out
    }

    /** 目录里有没有这个文件名（用户选中的 GGUF 是不是"验证过"的那几个之一）。 */
    fun findByFile(context: Context, fileName: String): Entry? =
        load(context).firstOrNull { it.file.equals(fileName, ignoreCase = true) }
}
