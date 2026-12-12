package com.omniedge.demo

import org.json.JSONObject

/**
 * `.omniex` 的 META 解读。
 *
 * 为什么要有这一层：以前 App 假定"模型 = Qwen2.5"，把三件事写成常量 ——
 * 切分正则、对话模板、RMSNorm eps。换个模型（Qwen3 / Llama-3 / Mistral / Gemma）
 * 每一项都可能不成立，而**任何一项不成立都不会报错**，只会让模型开始说梦话。
 * 所以这里把"这个模型到底是什么"读出来，交给上层做判断：
 *   - 能确认支持 → 用对的参数跑；
 *   - 不能确认 → 明确报错，而不是先跑起来再胡说。
 */
class ModelMeta private constructor(
    val arch: String,
    /** GGUF 的 tokenizer.ggml.pre：决定预切分正则（qwen2 / llama3 / gpt2 / ...） */
    val tokenizerPre: String,
    /** GGUF 的 tokenizer.ggml.model："gpt2" 才是我们实现的字节级 BPE；"llama" 是 SentencePiece */
    val tokenizerModel: String,
    /** tokenizer.chat_template 原文（Jinja）。这是"这个模型怎么对话"的权威答案。 */
    val chatTemplate: String?,
    val rmsEps: Double,
    val hasVocab: Boolean,
    val vocabSize: Int,
    val eosId: Int,
    val bosId: Int,
    val qkNorm: Boolean,
) {
    /** App 侧能真正跑起来的条件。返回 null 表示可以跑，否则是给人看的原因。 */
    fun unsupportedReason(): String? {
        if (!hasVocab) {
            return "META 里没有词表（tokenizer.json.model.vocab）。\n" +
                "这个 .omniex 多半是旧版 App 转出来的，请重新转换。"
        }
        if (tokenizerModel != "gpt2") {
            return "分词器类型是 \"$tokenizerModel\"（SentencePiece 系），" +
                "本 App 只实现了字节级 BPE（gpt2 / llama3 这类）。\n" +
                "用错分词器不会报错，只会输出乱码 —— 所以先挡住。"
        }
        if (!Tokenizer.supportsPre(tokenizerPre)) {
            return "预切分方言 \"$tokenizerPre\" 还没有对应的正则实现，切出来的 token id " +
                "会和模型训练时不一致。\n目前支持：${Tokenizer.supportedPre().joinToString(" / ")}"
        }
        if (qkNorm) {
            return "这是 qwen3 结构（每层多了 QK-RMSNorm），引擎还没有这个算子。\n" +
                "请用 qwen2.5 系列，或等算子补上。"
        }
        if (arch !in SUPPORTED_ARCH) {
            return "架构 \"$arch\" 不在已验证清单（${SUPPORTED_ARCH.joinToString(" / ")}）。"
        }
        return null
    }

    companion object {
        val SUPPORTED_ARCH = listOf("qwen2", "llama")

        fun parse(metaJson: String): ModelMeta {
            val root = runCatching { JSONObject(metaJson) }.getOrNull()
                ?: return ModelMeta("unknown", "", "", null, 1e-6, false, 0, -1, -1, false)

            val tok = root.optJSONObject("tokenizer")
            val tj = tok?.optJSONObject("json")
            val vocabObj = tj?.optJSONObject("model")?.optJSONObject("vocab")
            val vocabSize = vocabObj?.length() ?: 0

            val specials = tok?.optJSONObject("special_tokens")
            val eos = specials?.optInt("eos_token_id", -1) ?: -1
            val bos = specials?.optInt("bos_token_id", -1) ?: -1

            val ct = root.optString("chat_template", "")
            return ModelMeta(
                arch = root.optString("arch", "unknown"),
                tokenizerPre = root.optString("tokenizer_pre", ""),
                tokenizerModel = tok?.optString("model_type", "gpt2") ?: "gpt2",
                chatTemplate = if (ct.isBlank()) null else ct,
                rmsEps = root.optDouble("rms_eps", 1e-6),
                hasVocab = vocabSize > 1000,
                vocabSize = vocabSize,
                eosId = eos,
                bosId = bos,
                qkNorm = root.optBoolean("qk_norm", false),
            )
        }
    }
}
