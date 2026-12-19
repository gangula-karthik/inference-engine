#pragma once
#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>
#include "mlx/mlx.h"

namespace mx = mlx::core;

constexpr int kConvStatesPerVisit = 4;

inline mx::array EmptyArray() {
    return mx::array({}, mx::bfloat16);
}

struct Block {
    mx::array k;
    mx::array v;
    int tokens = 0;
    uint64_t hash = 0;
    int refs = 0;

    Block() : k(EmptyArray()), v(EmptyArray()) {}
};

uint64_t HashBlock(uint64_t prev_hash, const mx::array& k, const mx::array& v);

class BlockPool {
public:
    BlockPool(int n_kv, int head_dim, int block_tokens, size_t max_bytes);
    Block* Acquire();
    void Release(Block* block);
    void Retain(Block* block);
    Block* FindHashed(uint64_t hash) const;
    void IndexHash(uint64_t hash, Block* block);
    void DropHash(Block* block);
    size_t FreeBlocks() const;
    size_t UsedBlocks() const;
    size_t BlockBytes() const;
    int BlockTokens() const;

private:
    int n_kv_;
    int head_dim_;
    int block_tokens_;
    size_t max_bytes_;
    size_t block_bytes_;
    std::list<Block> blocks_;
    std::list<Block*> free_;
    std::unordered_map<uint64_t, Block*> hash_index_;
};
