#include "cache/block_pool.h"

namespace {

uint64_t Mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

}  // namespace

uint64_t HashTokens(uint64_t prev_hash, const TokenId* ids, size_t n) {
    uint64_t h = Mix64(prev_hash ^ 0x517CC1B727220A95ull);
    for (size_t i = 0; i < n; ++i) {
        h = Mix64(h ^ static_cast<uint64_t>(static_cast<int64_t>(ids[i])));
    }
    return h == 0 ? 1 : h;
}

BlockPool::BlockPool(int n_kv, int head_dim, int block_tokens, int global_visits,
                     size_t max_bytes)
    : n_kv_(n_kv),
      head_dim_(head_dim),
      block_tokens_(block_tokens),
      global_visits_(global_visits),
      max_bytes_(max_bytes),
      block_bytes_(static_cast<size_t>(global_visits) * 2 * n_kv * head_dim *
                   block_tokens * 2) {
    const size_t n = block_bytes_ > 0 ? max_bytes_ / block_bytes_ : 0;
    blocks_.resize(n);
    for (size_t i = 0; i < n; ++i) free_.push_back(static_cast<uint16_t>(i));
}

int BlockPool::Acquire() {
    if (free_.empty()) return -1;
    const int id = free_.back();
    free_.pop_back();
    blocks_[id].hash = 0;
    blocks_[id].refs = 1;
    return id;
}

void BlockPool::Retain(int id) {
    if (id >= 0 && id < static_cast<int>(blocks_.size())) ++blocks_[id].refs;
}

void BlockPool::Release(int id) {
    if (id < 0 || id >= static_cast<int>(blocks_.size())) return;
    if (--blocks_[id].refs > 0) return;
    DropHash(id);
    blocks_[id].kv = EmptyArray();
    blocks_[id].refs = 0;
    free_.push_back(static_cast<uint16_t>(id));
}

int BlockPool::FindHashed(uint64_t hash) const {
    auto it = hash_index_.find(hash);
    return it == hash_index_.end() ? -1 : it->second;
}

void BlockPool::IndexHash(uint64_t hash, int id) {
    if (id < 0 || hash == 0) return;
    blocks_[id].hash = hash;
    hash_index_[hash] = id;
}

void BlockPool::DropHash(int id) {
    if (id < 0 || blocks_[id].hash == 0) return;
    auto it = hash_index_.find(blocks_[id].hash);
    if (it != hash_index_.end() && it->second == id) hash_index_.erase(it);
    blocks_[id].hash = 0;
}

mx::array& BlockPool::kv(int id) {
    return blocks_[id].kv;
}

uint64_t BlockPool::Hash(int id) const {
    return blocks_[id].hash;
}

size_t BlockPool::FreeBlocks() const {
    return free_.size();
}

size_t BlockPool::UsedBlocks() const {
    return blocks_.size() - free_.size();
}

size_t BlockPool::BlockBytes() const {
    return block_bytes_;
}

int BlockPool::BlockTokens() const {
    return block_tokens_;
}
