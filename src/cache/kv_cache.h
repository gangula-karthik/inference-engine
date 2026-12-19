#pragma once
#include <memory>
#include <vector>
#include "cache/block_pool.h"
#include "core/model_config.h"
#include "mlx/mlx.h"

namespace mx = mlx::core;

struct KvPair {
    mx::array k;
    mx::array v;
};

class CacheView {
public:
    virtual ~CacheView() = default;
    virtual KvPair Append(int visit, const mx::array& k, const mx::array& v) = 0;
    virtual int Offset(int visit) const = 0;
    virtual mx::array& ConvState(int visit, int idx) = 0;
};

class KVCache : public CacheView {
public:
    KVCache(const ModelConfig& config, BlockPool& pool);
    ~KVCache() override;

    KvPair Append(int visit, const mx::array& k, const mx::array& v) override;
    int Offset(int visit) const override;
    mx::array& ConvState(int visit, int idx) override;

    void Release();
    size_t NumBlocks() const;
    uint64_t PrefixHash(int visit, int block_index) const;

private:
    struct VisitCache {
        std::vector<Block*> blocks;
        int offset = 0;
        bool sliding = false;
        uint64_t prev_hash = 0;
    };
    const ModelConfig& config_;
    BlockPool& pool_;
    std::vector<VisitCache> visits_;
    std::vector<std::vector<mx::array>> conv_states_;
};
