#pragma once
#include <cstdint>
#include <unordered_map>
#include <vector>
#include "core/types.h"
#include "mlx/mlx.h"

namespace mx = mlx::core;

constexpr int kConvStatesPerVisit = 4;

inline mx::array EmptyArray() {
    return mx::array({}, mx::bfloat16);
}

struct SuperBlock {
    mx::array kv;
    uint64_t hash = 0;
    int refs = 0;

    SuperBlock() : kv(EmptyArray()) {}
};

uint64_t HashTokens(uint64_t prev_hash, const TokenId* ids, size_t n);

class BlockPool {
public:
    BlockPool(int n_kv, int head_dim, int block_tokens, int global_visits,
              size_t max_bytes);
    int Acquire();
    void Release(int id);
    void Retain(int id);
    int FindHashed(uint64_t hash) const;
    void IndexHash(uint64_t hash, int id);
    void DropHash(int id);
    mx::array& kv(int id);
    uint64_t Hash(int id) const;
    size_t FreeBlocks() const;
    size_t UsedBlocks() const;
    size_t BlockBytes() const;
    int BlockTokens() const;

private:
    int n_kv_;
    int head_dim_;
    int block_tokens_;
    int global_visits_;
    size_t max_bytes_;
    size_t block_bytes_;
    std::vector<SuperBlock> blocks_;
    std::vector<uint16_t> free_;
    std::unordered_map<uint64_t, int> hash_index_;
};
