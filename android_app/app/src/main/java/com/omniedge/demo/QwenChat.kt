package com.omniedge.demo

/**
 * Qwen2.5 的对话模板（ChatML）。
 *
 * 为什么这是必需项，而不是"效果调优"：
 *   Qwen2.5-0.5B-Instruct 是指令微调模型，它只在 ChatML 结构里才表现为"助手"。
 *   把用户原文直接喂进去，模型会当成待续写的语料。实测（同一份权重、同一个引擎）：
 *
 *     未套模板  输入 "你是谁"
 *       输出：？我叫什么？ 请根据你自己的理解，用英语写一篇短文，Panel
 *
 *     套上模板  输入 "你是谁"
 *       输出：我是阿里云开发的模型，叫通义千问。如果您有其他想了解的事项，欢迎提问
 *
 *   前者的症状就是"答非所问 / 说起英文段子"——看着像模型坏了，
 *   其实是少了 <|im_start|> 这些控制 token，模型根本不知道自己在扮演助手。
 *
 * 格式（与 HuggingFace 的 Qwen2.5 chat_template 一致）：
 *
 *   <|im_start|>system\n{system}<|im_end|>\n
 *   <|im_start|>user\n{user}<|im_end|>\n
 *   <|im_start|>assistant\n
 *
 * 注意结尾的 "<|im_start|>assistant\n" 是"生成提示"：不写它，模型会接着写
 * "<|im_end|>" 或者干脆自己编一个新角色。
 */
object QwenChat {
    const val IM_START = "<|im_start|>"
    const val IM_END = "<|im_end|>"

    /** Qwen2.5 在没有 system 时用的默认系统提示（官方 tokenizer_config 里就是这句）。 */
    const val DEFAULT_SYSTEM =
        "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

    data class Turn(val role: String, val content: String)

    /**
     * 把多轮对话拼成一次 prefill 的完整 prompt。
     *
     * @param turns 按时间顺序的对话（只含 user / assistant）
     * @param system 系统提示；传空串表示不加 system 段
     */
    fun buildPrompt(turns: List<Turn>, system: String = DEFAULT_SYSTEM): String {
        val sb = StringBuilder(256)
        if (system.isNotBlank()) {
            sb.append(IM_START).append("system\n").append(system).append(IM_END).append('\n')
        }
        for (t in turns) {
            sb.append(IM_START).append(t.role).append('\n')
                .append(t.content).append(IM_END).append('\n')
        }
        sb.append(IM_START).append("assistant\n")
        return sb.toString()
    }

    /**
     * 只保留最近 [maxTurns] 条消息（成对裁剪），避免上下文爆掉。
     *
     * 0.5B 模型的上下文窗口是 32k，但手机内存和 prefill 时间才是瓶颈：
     * 每轮都要把整段历史重新 prefill 一遍，历史越长越慢，所以按轮数截断。
     */
    fun trim(turns: MutableList<Turn>, maxTurns: Int) {
        while (turns.size > maxTurns) {
            turns.removeAt(0)
        }
    }
}
