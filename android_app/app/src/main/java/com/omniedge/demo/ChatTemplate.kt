package com.omniedge.demo

/**
 * 对话模板：按 GGUF 里的 `tokenizer.chat_template` 判断方言，而不是按"家族名"猜。
 *
 * 为什么这点很关键（真实踩过的坑）：
 *   第一版把 ChatML 写死在代码里，对 Qwen2.5-0.5B 刚好对，于是"看起来能用"。
 *   但换任何别的指令模型 —— Llama-3.x 要 `<|start_header_id|>`、Mistral 要 `[INST]`、
 *   Gemma 要 `<start_of_turn>` —— 模板继续用 ChatML，模型就不知道自己在演助手，
 *   输出会变成"梦话"。而这一切**都不会报错**。
 *
 * 所以：模板来自模型自己带的 Jinja 文本（GGUF 里就有），我们只做两件事 ——
 *   1. 认出它是哪种方言（靠模板文本里出现的控制 token）；
 *   2. 确认这些控制 token 在词表里是**单个 token**（否则拼出来的 prompt 会被切碎，
 *      效果同样跑偏）。
 * 认不出来就明确拒绝，不猜。
 */
object ChatTemplate {

    /** 一条对话消息 */
    data class Turn(val role: String, val content: String)

    /** 方言 + 生成用的模板 */
    data class Spec(
        val dialect: Dialect,
        val raw: String?,           // 原始 Jinja（留档；不执行）
        val note: String,           // 给人看的解释
        /**
         * prompt 最前面要补的 BOS 字面量。
         *
         * Llama-3 的 chat_template 第一行就是 `{{- bos_token }}`，也就是必须以
         * `<|begin_of_text|>` 开头；Qwen 系的模板没有 BOS（`tokenizer.ggml.add_bos_token=False`）。
         * 漏掉 BOS 不会崩，只会让模型"起手不稳"—— 这种偏差最难查，所以按词表判断有没有。
         */
        val bosLiteral: String? = null,
    )

    enum class Dialect { CHATML, LLAMA3, MISTRAL, PLAIN }

    private const val DEFAULT_SYSTEM =
        "You are a helpful assistant."

    /**
     * 判断方言。`vocabHas` 用来确认控制 token 在词表里存在且是单个 token。
     *
     * 返回的 Spec 一定是可用的；判断不出来时给 PLAIN，并在 note 里说清楚"这是续写模式"。
     */
    fun detect(chatTemplate: String?, vocabHas: (String) -> Boolean): Spec {
        val t = chatTemplate.orEmpty()

        // 1) ChatML：Qwen2/2.5、InternLM、Yi、GLM 的一些转换产物都用它
        if (t.contains("<|im_start|>") && vocabHas("<|im_start|>")) {
            return Spec(Dialect.CHATML, t, "ChatML（<|im_start|>…<|im_end|>）")
        }
        // 2) Llama-3.x：模板首行是 {{- bos_token }}，必须补 <|begin_of_text|>
        if (t.contains("<|start_header_id|>") && vocabHas("<|start_header_id|>")) {
            val bos = if (vocabHas("<|begin_of_text|>")) "<|begin_of_text|>" else null
            return Spec(
                Dialect.LLAMA3, t,
                "Llama-3（<|start_header_id|>…<|eot_id|>）" + if (bos != null) " + BOS" else "",
                bos,
            )
        }
        // 3) Mistral / Llama-2 的 [INST] 风格
        if (t.contains("[INST]")) {
            return Spec(Dialect.MISTRAL, t, "Mistral / Llama-2（[INST]…[/INST]）")
        }
        // 4) 认不出来（基座模型、或我们不认识的方言）
        //
        // 注意这里有个坑：旧版 App 转出来的 .omniex 里**没有** chat_template
        // （那时候还没写这个字段）。如果直接按"没有模板 → 续写"处理，
        // 已经装好的用户会突然从"能对话"退回"答非所问"。
        // 所以再看一眼词表：控制符在词表里，就说明这个模型确实是那个方言，
        // 只是 META 少了原文 —— 按方言走，并提示重新转换。
        val legacy = if (t.isBlank()) {
            when {
                vocabHas("<|im_start|>") -> Spec(
                    Dialect.CHATML, null,
                    "META 里没有 chat_template，但词表有 <|im_start|> → 按 ChatML 处理" +
                        "（旧版转出来的产物，重新转换一次会带上权威模板）"
                )
                vocabHas("<|start_header_id|>") -> Spec(
                    Dialect.LLAMA3, null,
                    "META 里没有 chat_template，但词表有 <|start_header_id|> → 按 Llama-3 处理" +
                        "（旧版产物，建议重新转换）",
                    if (vocabHas("<|begin_of_text|>")) "<|begin_of_text|>" else null,
                )
                else -> null
            }
        } else null
        if (legacy != null) return legacy

        return Spec(
            Dialect.PLAIN, t,
            if (t.isBlank())
                "这个模型没有 chat_template（多半是基座模型）。会按「续写」处理："
                + "你输入的文字会被当成文章开头，而不是提问。"
            else
                "认不出 chat_template 的方言，按续写处理。可看 logcat 里的模板原文。"
        )
    }

    /** 拼一次 prefill 用的完整 prompt */
    fun build(spec: Spec, turns: List<Turn>, system: String = DEFAULT_SYSTEM): String {
        val sys = system.ifBlank { DEFAULT_SYSTEM }
        val body = when (spec.dialect) {
            Dialect.CHATML -> buildChatML(turns, sys)
            Dialect.LLAMA3 -> buildLlama3(turns, sys)
            Dialect.MISTRAL -> buildMistral(turns, sys)
            Dialect.PLAIN -> buildPlain(turns)
        }
        // BOS：Llama-3 的 chat_template 第一行就是 {{- bos_token }}
        val bos = spec.bosLiteral
        return if (bos != null && !body.startsWith(bos)) bos + body else body
    }

    private fun buildChatML(turns: List<Turn>, system: String): String {
        val sb = StringBuilder(256)
        if (system.isNotBlank()) {
            sb.append("<|im_start|>system\n").append(system).append("<|im_end|>\n")
        }
        for (t in turns) {
            sb.append("<|im_start|>").append(t.role).append('\n')
                .append(t.content).append("<|im_end|>\n")
        }
        sb.append("<|im_start|>assistant\n")
        return sb.toString()
    }

    private fun buildLlama3(turns: List<Turn>, system: String): String {
        // Llama-3 的格式：<|start_header_id|>role<|end_header_id|>\n\n内容<|eot_id|>
        // 官方模板还会在 system 里注入两行日期；照抄（缺了不影响语法，但官方微调时
        // 一直带着它，模型对"当前时间"的预期来自这里）。
        val sb = StringBuilder(256)
        if (system.isNotBlank()) {
            val today = java.text.SimpleDateFormat("dd MMM yyyy", java.util.Locale.US)
                .format(java.util.Date())
            sb.append("<|start_header_id|>system<|end_header_id|>\n\n")
                .append("Cutting Knowledge Date: December 2023\n")
                .append("Today Date: ").append(today).append("\n\n")
                .append(system).append("<|eot_id|>")
        }
        for (t in turns) {
            sb.append("<|start_header_id|>").append(t.role).append("<|end_header_id|>\n\n")
                .append(t.content).append("<|eot_id|>")
        }
        sb.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return sb.toString()
    }

    private fun buildMistral(turns: List<Turn>, system: String): String {
        // 简化处理：把 system 并进第一条 user，之后每轮 [INST]…[/INST]
        val sb = StringBuilder(256)
        var first = true
        for (t in turns) {
            when (t.role) {
                "user" -> {
                    sb.append("[INST] ")
                    if (first && system.isNotBlank()) sb.append(system).append("\n\n")
                    sb.append(t.content).append(" [/INST]")
                    first = false
                }
                "assistant" -> sb.append(' ').append(t.content).append("</s>")
                else -> {}
            }
        }
        return sb.toString()
    }

    private fun buildPlain(turns: List<Turn>): String {
        // 续写模式：只取最后一条用户输入，原样喂进去（不做任何包装）
        val last = turns.lastOrNull { it.role == "user" } ?: turns.lastOrNull()
        return last?.content.orEmpty()
    }

    /** 只保留最近 [maxTurns] 条，避免上下文爆掉（每轮都要重新 prefill） */
    fun trim(turns: MutableList<Turn>, maxTurns: Int) {
        while (turns.size > maxTurns) turns.removeAt(0)
    }
}
