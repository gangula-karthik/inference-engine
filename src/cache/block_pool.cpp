#include "cache/block_pool.h"
#include <stdexcept>

BlockPool::BlockPool(int n_kv, int head_dim, int block_tokens, int global_visits,
                     size_t max_bytes)
    : block_tokens_(block_tokens),
      block_bytes_(static_cast<size_t>(global_visits) * 2 * n_kv * head_dim *
                   block_tokens * 2) {
    const size_t n = block_bytes_ > 0 ? max_bytes / block_bytes_ : 0;
    if (n > UINT16_MAX + size_t(1))
        throw std::length_error("block pool exceeds 65536 uint16 block ids");
    in_use_.assign(n, 0);
    free_.reserve(n);
    for (size_t i = n; i-- > 0;) free_.push_back(static_cast<uint16_t>(i));
}

int BlockPool::Acquire() {
    if (free_.empty()) return -1;
    const int id = free_.back();
    free_.pop_back();
    in_use_[id] = 1;
    return id;
}

void BlockPool::Release(int id) {
    if (id < 0 || id >= static_cast<int>(in_use_.size()) || !in_use_[id]) return;
    in_use_[id] = 0;
    free_.push_back(static_cast<uint16_t>(id));
}

size_t BlockPool::FreeBlocks() const {
    return free_.size();
}

size_t BlockPool::UsedBlocks() const {
    return in_use_.size() - free_.size();
}

size_t BlockPool::BlockBytes() const {
    return block_bytes_;
}

int BlockPool::BlockTokens() const {
    return block_tokens_;
}
