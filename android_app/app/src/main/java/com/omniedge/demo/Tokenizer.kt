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
    /** 预切分方言（qwen2 / llama3 / gpt2 / deepseek-llm），决定 [splitter] 用哪条正则 */
    private val pre: String,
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

    /**
     * 预切分正则：**必须按模型的方言选**，不能用一套打天下。
     *
     * 这里的差别不是"风格问题"，而是会改变 token id：
     *   gpt2   ` ?\p{N}+`     —— "123" 是**一个**片段
     *   qwen2  `\p{N}`        —— "1"、"2"、"3" 各自成片段
     *   llama3 `\p{N}{1,3}`   —— 每三位一组
     * 片段不同 → BPE 合并起点不同 → id 与训练时不一致 → 输出跑偏（还不报错）。
     *
     * 第一版写死的是 gpt2 那一条，对 Qwen2.5-0.5B 恰好影响很小（短 prompt 里数字少），
     * 于是"看起来能用"；换个模型、或者 prompt 里带数字就会原形毕露。
     */
    private val splitter: Regex = Regex(preRegex(pre))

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

    /** 词表里有没有这个 token（整体、不被切开）。对话模板要用它确认控制符是单 token。 */
    fun has(token: String): Boolean = specialToId.containsKey(token) || tokenToId.containsKey(token)

    companion object {
        /**
         * llama.cpp 的预切分方言 -> 正则。这些字符串来自各家族 HF tokenizer.json 的
         * pre_tokenizer（Java/Kotlin 正则语法与之兼容：\p{L}、\p{N}、(?!\S) 都支持）。
         */
        private val PRE_REGEX = mapOf(
            "qwen2" to "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
            "llama3" to "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
            // Llama-3.x 的 GGUF 里 tokenizer.ggml.pre 写的是 "llama-bpe"，不是 "llama3"。
            // 这一条必须与 llama3 完全相同，否则 supportsPre() 会把所有 Llama-3 判成不支持。
            "llama-bpe" to "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
            "gpt2" to "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+",
            "deepseek-llm" to "[\\r\\n]|\\s?[A-Za-z]+|\\s?[0-9]+|\\s?[^\\sA-Za-z0-9]+",
        )

        fun supportedPre(): List<String> = PRE_REGEX.keys.toList()

        /** 方言名是否已实现。空串（老产物没这个字段）按 qwen2 处理 —— 那是我们最早的默认。 */
        fun supportsPre(pre: String): Boolean = pre.isEmpty() || PRE_REGEX.containsKey(pre)

        fun preRegex(pre: String): String =
            PRE_REGEX[pre] ?: PRE_REGEX.getValue("qwen2")

        private fun preOf(root: JSONObject): String {
            val p = root.optString("tokenizer_pre", "")
            return if (PRE_REGEX.containsKey(p)) p else "qwen2"
        }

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
                Tokenizer(tokenToId, idToToken, mergeRank, specialToId, preOf(root))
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
            return Tokenizer(tokenToId, idToToken, HashMap(), HashMap(), "qwen2")
        }
    }
}
