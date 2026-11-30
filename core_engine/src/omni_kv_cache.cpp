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
    const int total_pages = n_pages_total_ * n_layer_;

    // 一次性把页池分配好（避免 decode 时 malloc 抖动）。
    page_pool_.clear();
    free_list_.clear();
    page_pool_.reserve(static_cast<size_t>(total_pages));
    // 每页容量 = PAGE_TOKENS × (n_kv_head × head_dim)。
    // 这里踩过一个真实的踩踏式 bug：只按 head_dim 分配、却按 n_kv_head*head_dim 写，
    // 越界 8 个 float 把堆写花，症状是"跑到后面某次 malloc 直接挂住"。
    const size_t per_token = static_cast<size_t>(head_dim_) * static_cast<size_t>(n_kv_head_);
    for (int i = 0; i < total_pages; ++i) {
        auto pg = std::unique_ptr<Page>(new Page());
        pg->k.assign(static_cast<size_t>(kPageTokens) * per_token, 0.0f);
        pg->v.assign(static_cast<size_t>(kPageTokens) * per_token, 0.0f);
        page_pool_.push_back(std::move(pg));
        free_list_.push_back(page_pool_.back().get());
    }
    free_pages_ = total_pages;
    peak_pages_ = 0;
    filled_tokens_ = 0;
    table_.assign(static_cast<size_t>(n_layer_),
                  std::vector<Page*>(static_cast<size_t>(n_pages_total_), nullptr));
}

KvCache::Page* KvCache::alloc_page() {
    if (free_list_.empty()) return nullptr;         // 调用方应扩 max_tokens 或做淘汰
    Page* pg = free_list_.back();
    free_list_.pop_back();
    --free_pages_;
    const int used = static_cast<int>(page_pool_.size()) - free_pages_;
    if (used > peak_pages_) peak_pages_ = used;
    return pg;
}

void KvCache::free_page(Page* pg) {
    if (!pg) return;
    free_list_.push_back(pg);
    ++free_pages_;
}

KvCache::Page* KvCache::page_for(int layer, int page_idx) {
    if (layer < 0 || layer >= n_layer_ || page_idx < 0 || page_idx >= n_pages_total_) return nullptr;
    Page*& slot = table_[static_cast<size_t>(layer)][static_cast<size_t>(page_idx)];
    if (!slot) slot = alloc_page();
    return slot;
}

void KvCache::write(int layer, int pos, const float* k_heads, const float* v_heads) {
    const int page_idx = pos / kPageTokens;
    const int slot = pos % kPageTokens;
    Page* pg = page_for(layer, page_idx);
    if (!pg) return;
    const size_t row = static_cast<size_t>(slot) * static_cast<size_t>(head_dim_) *
                       static_cast<size_t>(n_kv_head_);
    std::memcpy(pg->k.data() + row, k_heads, sizeof(float) * head_dim_ * n_kv_head_);
    std::memcpy(pg->v.data() + row, v_heads, sizeof(float) * head_dim_ * n_kv_head_);
    if (pos + 1 > filled_tokens_) filled_tokens_ = pos + 1;
}

const float* KvCache::k_ptr(int layer, int pos) const {
    const int page_idx = pos / kPageTokens;
    const int slot = pos % kPageTokens;
    if (layer < 0 || layer >= n_layer_ || page_idx >= n_pages_total_) return nullptr;
    Page* pg = table_[static_cast<size_t>(layer)][static_cast<size_t>(page_idx)];
    if (!pg) return nullptr;                        // 未写入过（越界读保护）
    return pg->k.data() + static_cast<size_t>(slot) * static_cast<size_t>(head_dim_) *
                              static_cast<size_t>(n_kv_head_);
}

const float* KvCache::v_ptr(int layer, int pos) const {
    const int page_idx = pos / kPageTokens;
    const int slot = pos % kPageTokens;
    if (layer < 0 || layer >= n_layer_ || page_idx >= n_pages_total_) return nullptr;
    Page* pg = table_[static_cast<size_t>(layer)][static_cast<size_t>(page_idx)];
    if (!pg) return nullptr;
    return pg->v.data() + static_cast<size_t>(slot) * static_cast<size_t>(head_dim_) *
                              static_cast<size_t>(n_kv_head_);
}

void KvCache::reset(int keep_prefix) {
    const int keep_pages = keep_prefix / kPageTokens;
    for (int layer = 0; layer < n_layer_; ++layer) {
        for (int p = keep_pages; p < n_pages_total_; ++p) {
            Page*& slot = table_[static_cast<size_t>(layer)][static_cast<size_t>(p)];
            if (slot) {
                free_page(slot);
                slot = nullptr;
            }
        }
    }
    filled_tokens_ = keep_pages * kPageTokens;
}

size_t KvCache::bytes() const {
    return page_pool_.size() * 2u * static_cast<size_t>(kPageTokens) * static_cast<size_t>(head_dim_) *
           static_cast<size_t>(n_kv_head_) * sizeof(float);
}

}  // namespace omni
