// core_engine/include/omni/omni_kv_cache.h
// -----------------------------------------------------------------------------
// 分页 KV Cache（PagedAttention 的极简版）。
//
// 为什么不用一维线性 buffer：
//   * 多轮对话里，历史前缀不变，线性 buffer 每次 reset 都要重算 prefill；
//   * 分页后"保留前缀 + 追加新页"是 O(新增 token)，TTFT 不再随历史长度增长；
//   * 空闲页可回收（v0.3 的淘汰策略挂在这里）。
// -----------------------------------------------------------------------------
#pragma once

#include <cstdint>
#include <memory>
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
    int pages_allocated() const { return static_cast<int>(page_pool_.size()) - free_pages_; }
    int pages_peak() const { return peak_pages_; }
    size_t bytes() const;

private:
    struct Page {
        std::vector<float> k;   // kPageTokens * head_dim
        std::vector<float> v;
    };

    Page* page_for(int layer, int page_idx);
    Page* alloc_page();
    void free_page(Page* pg);

    int n_layer_ = 0, n_kv_head_ = 0, head_dim_ = 0, max_tokens_ = 0;
    int n_pages_total_ = 0;
    int free_pages_ = 0;
    int peak_pages_ = 0;
    int filled_tokens_ = 0;
    std::vector<std::unique_ptr<Page>> page_pool_;
    std::vector<Page*> free_list_;
    // table_[layer][page_idx] -> Page*
    std::vector<std::vector<Page*>> table_;
};

}  // namespace omni
