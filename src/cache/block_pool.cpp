#include "cache/block_pool.h"
#include <cstring>

namespace {

uint64_t Mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

uint64_t HashBytes(uint64_t seed, const void* data, size_t n) {
    auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = Mix64(h ^ w);
    }
    if (i < n) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, n - i);
        h = Mix64(h ^ w);
    }
    return h;
}

}  // namespace

uint64_t HashBlock(uint64_t prev_hash, const mx::array& k, const mx::array& v) {
    mx::array ke = k;
    mx::array ve = v;
    ke.eval();
    ve.eval();
    uint64_t h = Mix64(prev_hash ^ 0x517CC1B727220A95ull);
    h = HashBytes(h, ke.data<uint8_t>(), ke.nbytes());
    h = HashBytes(h, ve.data<uint8_t>(), ve.nbytes());
    return h == 0 ? 1 : h;
}

BlockPool::BlockPool(int n_kv, int head_dim, int block_tokens, size_t max_bytes)
    : n_kv_(n_kv),
      head_dim_(head_dim),
      block_tokens_(block_tokens),
      max_bytes_(max_bytes),
      block_bytes_(2 * static_cast<size_t>(n_kv) * head_dim * block_tokens * 2) {
    const size_t n = block_bytes_ > 0 ? max_bytes_ / block_bytes_ : 0;
    blocks_.assign(n, Block{});
    for (auto& b : blocks_) free_.push_back(&b);
}

Block* BlockPool::Acquire() {
    if (free_.empty()) return nullptr;
    Block* b = free_.front();
    free_.pop_front();
    b->tokens = 0;
    b->hash = 0;
    b->refs = 1;
    return b;
}

void BlockPool::Retain(Block* block) {
    if (block) ++block->refs;
}

void BlockPool::Release(Block* block) {
    if (!block || --block->refs > 0) return;
    DropHash(block);
    block->k = EmptyArray();
    block->v = EmptyArray();
    block->tokens = 0;
    block->refs = 0;
    free_.push_back(block);
}

Block* BlockPool::FindHashed(uint64_t hash) const {
    auto it = hash_index_.find(hash);
    return it == hash_index_.end() ? nullptr : it->second;
}

void BlockPool::IndexHash(uint64_t hash, Block* block) {
    if (!block || hash == 0) return;
    block->hash = hash;
    hash_index_[hash] = block;
}

void BlockPool::DropHash(Block* block) {
    if (!block || block->hash == 0) return;
    auto it = hash_index_.find(block->hash);
    if (it != hash_index_.end() && it->second == block) hash_index_.erase(it);
    block->hash = 0;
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
