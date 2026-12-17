// core_engine/src/omni_kv_cache.cpp
#include "omni/omni_kv_cache.h"

#include <cstring>

namespace omni {

void KvCache::init(int n_layer, int n_kv_head, int head_dim, int max_tokens) {
    n_layer_ = n_layer;
    n_kv_head_ = n_kv_head;
    head_dim_ = head_dim;
    max_tokens_ = max_tokens;
    // 注意：n_pages_total_ 是"每层的页数"。页池总量必须是 层数 × 每层页数，
    // 否则第一层把页吃光后，后面 23 层全部 alloc 失败（表现为"推理只有第一层有 KV"）。
    n_pages_total_ = (max_tokens + kPageTokens - 1) / kPageTokens + 1;
    page_pool_size_ = n_pages_total_ * n_layer_;

    // 一页 = kPageTokens 个 token × (n_kv_head × head_dim) 个 float。
    // 这里踩过一个真实的踩踏式 bug：只按 head_dim 分配、却按 n_kv_head*head_dim 写，
    // 越界 8 个 float 把堆写花，症状是"跑到后面某次 malloc 直接挂住"。
    page_stride_ = static_cast<size_t>(kPageTokens) * static_cast<size_t>(n_kv_head_) *
                   static_cast<size_t>(head_dim_);

    // 单块分配：以前是 page_pool_size_ 条独立 vector（每条 k/v 各一条 = 2×总页数 次
    // 小分配），现在两条大 vector。k_ptr() 也因此不再需要解引用 Page*。
    const size_t total_floats = static_cast<size_t>(page_pool_size_) * page_stride_;
    k_pool_.assign(total_floats, 0.0f);
    v_pool_.assign(total_floats, 0.0f);

    free_list_.clear();
    free_list_.reserve(static_cast<size_t>(page_pool_size_));
    // 倒序压栈：alloc_page() 从 back() 取，先头就会拿到 index 0（LIFO）。
    for (int i = page_pool_size_ - 1; i >= 0; --i) free_list_.push_back(i);

    free_pages_ = page_pool_size_;
    peak_pages_ = 0;
    filled_tokens_ = 0;
    table_.assign(static_cast<size_t>(n_layer_),
                  std::vector<Slot>(static_cast<size_t>(n_pages_total_), Slot{-1}));
}

int KvCache::alloc_page() {
    if (free_list_.empty()) return -1;              // 调用方应扩 max_tokens 或做淘汰
    const int idx = free_list_.back();
    free_list_.pop_back();
    --free_pages_;
    const int used = page_pool_size_ - free_pages_;
    if (used > peak_pages_) peak_pages_ = used;
    return idx;
}

void KvCache::free_page(int pg) {
    if (pg < 0) return;
    free_list_.push_back(pg);
    ++free_pages_;
}

int KvCache::page_for(int layer, int page_idx) {
    if (layer < 0 || layer >= n_layer_ || page_idx < 0 || page_idx >= n_pages_total_) return -1;
    Slot& slot = table_[static_cast<size_t>(layer)][static_cast<size_t>(page_idx)];
    if (slot < 0) {
        const int idx = alloc_page();
        if (idx < 0) return -1;
        slot = idx;
    }
    return slot;
}

void KvCache::write(int layer, int pos, const float* k_heads, const float* v_heads) {
    const int page_idx = pos / kPageTokens;
    const int slot = pos % kPageTokens;
    const int pg = page_for(layer, page_idx);
    if (pg < 0) return;
    const size_t row = static_cast<size_t>(pg) * page_stride_ +
                       static_cast<size_t>(slot) * static_cast<size_t>(head_dim_) *
                           static_cast<size_t>(n_kv_head_);
    const size_t bytes = sizeof(float) * static_cast<size_t>(head_dim_) *
                         static_cast<size_t>(n_kv_head_);
    std::memcpy(k_pool_.data() + row, k_heads, bytes);
    std::memcpy(v_pool_.data() + row, v_heads, bytes);
    if (pos + 1 > filled_tokens_) filled_tokens_ = pos + 1;
}

const float* KvCache::k_ptr(int layer, int pos) const {
    const int page_idx = pos / kPageTokens;
    const int slot = pos % kPageTokens;
    if (layer < 0 || layer >= n_layer_ || page_idx >= n_pages_total_) return nullptr;
    const int pg = table_[static_cast<size_t>(layer)][static_cast<size_t>(page_idx)];
    if (pg < 0) return nullptr;                     // 未写入过（越界读保护）
    return k_pool_.data() + static_cast<size_t>(pg) * page_stride_ +
           static_cast<size_t>(slot) * static_cast<size_t>(head_dim_) *
               static_cast<size_t>(n_kv_head_);
}

const float* KvCache::v_ptr(int layer, int pos) const {
    const int page_idx = pos / kPageTokens;
    const int slot = pos % kPageTokens;
    if (layer < 0 || layer >= n_layer_ || page_idx >= n_pages_total_) return nullptr;
    const int pg = table_[static_cast<size_t>(layer)][static_cast<size_t>(page_idx)];
    if (pg < 0) return nullptr;
    return v_pool_.data() + static_cast<size_t>(pg) * page_stride_ +
           static_cast<size_t>(slot) * static_cast<size_t>(head_dim_) *
               static_cast<size_t>(n_kv_head_);
}

void KvCache::reset(int keep_prefix) {
    const int keep_pages = keep_prefix / kPageTokens;
    for (int layer = 0; layer < n_layer_; ++layer) {
        for (int p = keep_pages; p < n_pages_total_; ++p) {
            Slot& slot = table_[static_cast<size_t>(layer)][static_cast<size_t>(p)];
            if (slot >= 0) {
                free_page(slot);
                slot = -1;
            }
        }
    }
    filled_tokens_ = keep_pages * kPageTokens;
}

size_t KvCache::bytes() const {
    return 2u * static_cast<size_t>(page_pool_size_) * page_stride_ * sizeof(float);
}

}  // namespace omni
