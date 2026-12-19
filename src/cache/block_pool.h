#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include "mlx/mlx.h"

namespace mx = mlx::core;

constexpr int kConvStatesPerVisit = 4;

inline mx::array EmptyArray() {
    return mx::array({}, mx::bfloat16);
}

// Admission budget for KV memory. Each block stands for block_tokens tokens of
// K and V across every global visit (2 MiB for Inkling-2-Mini at 64 tokens);
// the sliding-window rings are charged in the same units. The pool only
// counts: the bytes live in each KVCache's rings and global slab.
class BlockPool {
public:
    BlockPool(int n_kv, int head_dim, int block_tokens, int global_visits,
              size_t max_bytes);
    int Acquire();
    void Release(int id);
    size_t FreeBlocks() const;
    size_t UsedBlocks() const;
    size_t BlockBytes() const;
    int BlockTokens() const;

private:
    int block_tokens_;
    size_t block_bytes_;
    std::vector<uint16_t> free_;
    std::vector<uint8_t> in_use_;
};
