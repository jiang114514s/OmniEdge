// core_engine/include/omni/omni_kv_cache.h
// -----------------------------------------------------------------------------
// 分页 KV Cache（PagedAttention 的极简版）。
//
// 为什么不用一维线性 buffer：
//   * 多轮对话里，历史前缀不变，线性 buffer 每次 reset 都要重算 prefill；
//   * 分页后"保留前缀 + 追加新页"是 O(新增 token)，TTFT 不再随历史长度增长；
//   * 空闲页可回收（v0.3 的淘汰策略挂在这里）。
//
// 【v0.11.0-dev.53 起：页池是一整块连续内存】
// 以前每个 Page 是一条独立的 std::vector<float>（k/v 各一条），page_pool_ 里
// 存 unique_ptr<Page>，table_[layer][page] 存裸指针。每次 k_ptr()/v_ptr() 要：
//   查 table_（一次指针解引用）→ 取 Page* → 取 pg->k.data() → 加偏移。
// attention 内层循环每个历史 token 调两次（k_ptr + v_ptr），26 层 × 每层在
// decode 时都要扫过 0..pos 全部历史 —— 这是每 token 都会走的热路径。
//
// 现在页池是**单块分配**：k 和 v 各自一条大 vector，页 p 的数据在
//   base + p * kPageTokens * per_token
// table_ 记的是"这个 (layer, page) 映射到页池的哪个 index"（-1 = 未分配），
// 不再是指针。好处不只是 init 快 —— k_ptr() 不再需要解引用 Page*，attention
// 内层循环里每个历史 token 都少一次间接寻址。
//
// 数值上完全等价：同样的数据、同样的写入顺序、同样的地址布局（只是把分散的小块
// 合并成一块）。跨平台可复现性不受影响。
// -----------------------------------------------------------------------------
#pragma once

#include <cstdint>
#include <vector>

namespace omni {

class KvCache {
public:
    static constexpr int kPageTokens = 128;

    KvCache() = default;

    // n_layer: 层数; n_kv_head: KV 头数(GQA); head_dim: 每头维度
    void init(int n_layer, int n_kv_head, int head_dim, int max_tokens = 8192);

    // 写入一个 token 的 K/V（每个 KV 头各 head_dim 个 float）。
    void write(int layer, int pos, const float* k_heads, const float* v_heads);

    // 读取某层某位置的 K/V 指针（连续 head 维）。
    const float* k_ptr(int layer, int pos) const;
    const float* v_ptr(int layer, int pos) const;

    // 软重置：保留前 keep_prefix 个 token 的页（多轮对话复用），其余页归还池子。
    void reset(int keep_prefix = 0);

    // 当前分配了多少页 / 峰值。
    int pages_allocated() const { return page_pool_size_ - free_pages_; }
    int pages_peak() const { return peak_pages_; }
    size_t bytes() const;

private:
    // table_[layer][page] = 页池 index（>=0）或 -1（未分配）。
    using Slot = int32_t;

    int page_for(int layer, int page_idx);
    int alloc_page();
    void free_page(int pg);

    int n_layer_ = 0, n_kv_head_ = 0, head_dim_ = 0, max_tokens_ = 0;
    int n_pages_total_ = 0;    // 每层的页数
    int page_pool_size_ = 0;   // 层数 × 每层页数（页池总页数）
    int free_pages_ = 0;
    int peak_pages_ = 0;
    int filled_tokens_ = 0;

    // 页池的连续存储：页 index p 的数据在 base + p * page_stride_
    std::vector<float> k_pool_;
    std::vector<float> v_pool_;
    size_t page_stride_ = 0;   // 一页的 float 个数 = kPageTokens * n_kv_head * head_dim

    std::vector<int> free_list_;              // 空闲页的 index
    std::vector<std::vector<Slot>> table_;    // table_[layer][page] -> 页池 index
};

}  // namespace omni
