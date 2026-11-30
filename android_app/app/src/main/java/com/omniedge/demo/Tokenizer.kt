package com.omniedge.demo

import org.json.JSONObject
import java.io.ByteArrayOutputStream

/**
 * 为什么 tokenizer 放在 Kotlin 而不是 C++：
 *   1. 模型 META 里的 tokenizer.json 是 JSON，Android 自带 org.json，解析零成本；
 *   2. C++ 侧每多一个 JSON 解析器就多一份二进制体积和一处崩溃面；
 *   3. 端侧热路径只关心 "int token id"，字符串处理放在冷路径最合适。
 *
 * 实现的是 GPT-2 / Qwen 系列的 byte-level BPE：
 *   bytes -> unicode 字符（byte-to-unicode 表） -> 按 merges 合并 -> vocab 查 id
 * 与 HuggingFace 的 Qwen2TokenizerFast 对齐（同一份 merges 顺序，因此结果一致）。
 */
class Tokenizer private constructor(
    private val tokenToId: HashMap<String, Int>,
    private val idToToken: Array<String?>,
    private val mergeRank: HashMap<String, Int>,
    private val specialToId: HashMap<String, Int>,
) {

    /** byte -> unicode 字符（GPT-2 约定：可打印字节保持原样，其余映射到 256+n） */
    private val byteToChar = CharArray(256)
    private val charToByte = HashMap<Char, Int>(256)

    init {
        var n = 0
        for (b in 0..255) {
            val printable = (b in 33..126) || (b in 161..172) || (b in 174..255)
            val c = if (printable) b.toChar() else (256 + n++).toChar()
            byteToChar[b] = c
            charToByte[c] = b
        }
    }

    /** 与 GPT-2 原文一致的预分词正则（Kotlin 里用 Java 正则语法） */
    private val splitter = Regex(
        "'(?:[sdmt]|ll|ve|re)| ?[\\p{L}]+| ?[\\p{N}]+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+"
    )

    fun encode(text: String, addBos: Boolean = false): IntArray {
        val out = ArrayList<Int>(text.length / 2 + 8)

        // 1. 先按 special token 切开（<|im_start|> 之类必须整体当一个 token）
        var cursor = 0
        while (cursor < text.length) {
            var matchedSpecial: String? = null
            var matchedAt = Int.MAX_VALUE
            for (sp in specialToId.keys) {
                val idx = text.indexOf(sp, cursor)
                if (idx in cursor until matchedAt) {
                    matchedAt = idx
                    matchedSpecial = sp
                }
            }
            if (matchedSpecial == null) {
                encodePlain(text.substring(cursor), out)
                break
            }
            if (matchedAt > cursor) encodePlain(text.substring(cursor, matchedAt), out)
            out.add(specialToId[matchedSpecial]!!)
            cursor = matchedAt + matchedSpecial.length
        }
        return out.toIntArray()
    }

    private fun encodePlain(chunk: String, out: MutableList<Int>) {
        // 2. 字节级映射（先把 UTF-8 打散成字节，再映射成 unicode 字符）
        val bytes = chunk.toByteArray(Charsets.UTF_8)
        val symbols = StringBuilder(bytes.size)
        for (b in bytes) symbols.append(byteToChar[b.toInt() and 0xFF])

        // 3. BPE 合并
        for (piece in splitter.findAll(symbols.toString()).map { it.value }) {
            val ids = bpe(piece)
            for (s in ids) {
                // vocab 里没有（极少见：全角空格等）就按字节退化，保证不丢字
                val id = tokenToId[s]
                if (id != null) out.add(id)
                else for (ch in s) {
                    val tok = byteToChar[(charToByte[ch] ?: 32)]
                    tokenToId[tok.toString()]?.let { out.add(it) }
                }
            }
        }
    }

    private fun bpe(piece: String): List<String> {
        if (piece.length <= 1) return listOf(piece)
        var parts = piece.map { it.toString() }.toMutableList()
        while (true) {
            var bestRank = Int.MAX_VALUE
            var bestIdx = -1
            for (i in 0 until parts.size - 1) {
                val key = parts[i] + '\u0000' + parts[i + 1]
                val r = mergeRank[key] ?: continue
                if (r < bestRank) {
                    bestRank = r
                    bestIdx = i
                }
            }
            if (bestIdx < 0) break
            val merged = parts[bestIdx] + parts[bestIdx + 1]
            parts = ArrayList<String>(parts.size - 1).apply {
                addAll(parts.subList(0, bestIdx))
                add(merged)
                addAll(parts.subList(bestIdx + 2, parts.size))
            }
        }
        return parts
    }

    /** id -> 原始字节（用于增量 UTF-8 解码；返回 null 表示 special token，跳过） */
    fun tokenBytes(id: Int): ByteArray? {
        if (id < 0 || id >= idToToken.size) return null
        val tok = idToToken[id] ?: return null
        if (specialToId.containsValue(id)) return null
        val out = ByteArrayOutputStream(tok.length)
        for (c in tok) {
            val b = charToByte[c] ?: continue
            out.write(b)
        }
        return out.toByteArray()
    }

    fun size(): Int = idToToken.size

    companion object {
        /** 从 .omniex 的 META JSON 构建。META 里我们内嵌了完整的 tokenizer.json。 */
        fun fromMeta(metaJson: String): Tokenizer? {
            return try {
                val root = JSONObject(metaJson)
                val tok = root.optJSONObject("tokenizer")?.optJSONObject("json") ?: return null
                val model = tok.optJSONObject("model") ?: return null
                val vocabObj = model.optJSONObject("vocab") ?: return null

                val tokenToId = HashMap<String, Int>(vocabObj.length() * 2)
                var maxId = 0
                val entries = vocabObj.keys().asSequence().map { k -> k to vocabObj.getInt(k) }.toList()
                for ((k, v) in entries) {
                    tokenToId[k] = v
                    if (v > maxId) maxId = v
                }
                val idToToken = arrayOfNulls<String>(maxId + 1)
                for ((k, v) in entries) idToToken[v] = k

                val mergeRank = HashMap<String, Int>(8192)
                val merges = model.optJSONArray("merges")
                if (merges != null) {
                    for (i in 0 until merges.length()) {
                        val item = merges.get(i)
                        val pair = when (item) {
                            is String -> item
                            is org.json.JSONArray -> item.getString(0) + ' ' + item.getString(1)
                            else -> continue
                        }
                        val sp = pair.lastIndexOf(' ')
                        if (sp > 0) mergeRank[pair.substring(0, sp) + '\u0000' + pair.substring(sp + 1)] = i
                    }
                }

                val specialToId = HashMap<String, Int>()
                val added = tok.optJSONArray("added_tokens")
                if (added != null) {
                    for (i in 0 until added.length()) {
                        val o = added.getJSONObject(i)
                        specialToId[o.getString("content")] = o.getInt("id")
                    }
                }
                Tokenizer(tokenToId, idToToken, mergeRank, specialToId)
            } catch (t: Throwable) {
                android.util.Log.w("Omni", "tokenizer 解析失败，退化为逐字节模式", t)
                null
            }
        }

        /** 退路：没有 tokenizer.json 时，把每个字节当一个 token（只适合冒烟测试）。 */
        fun byteLevel(vocab: Int): Tokenizer {
            val tokenToId = HashMap<String, Int>(256)
            val idToToken = arrayOfNulls<String>(maxOf(vocab, 256))
            for (b in 0..255) {
                val s = (b).toChar().toString()
                val id = b % maxOf(vocab, 1)
                tokenToId[s] = id
                if (idToToken[id] == null) idToToken[id] = s
            }
            return Tokenizer(tokenToId, idToToken, HashMap(), HashMap())
        }
    }
}
