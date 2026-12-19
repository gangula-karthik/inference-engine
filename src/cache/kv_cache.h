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

    void Eval();
    bool OnGroupComplete(uint64_t hash);
    void Release();
    size_t NumBlocks() const;
    size_t RingBlocks() const;

private:
    struct RingVisit {
        mx::array k = EmptyArray();
        mx::array v = EmptyArray();
        int end = 0;
        long total = 0;
    };

    void ChargeRing();
    void GrowSlab(int cap, mx::Dtype dtype);
    KvPair AppendRing(RingVisit& ring, const mx::array& k, const mx::array& v);
    KvPair AppendSlab(int slot, const mx::array& k, const mx::array& v);

    const ModelConfig& config_;
    BlockPool& pool_;
    int n_kv_;
    int head_dim_;
    int ring_cap_;
    int sliding_visits_ = 0;
    int global_visits_ = 0;
    std::vector<int> order_;
    std::vector<int> global_slot_;
    std::vector<RingVisit> rings_;
    mx::array slab_k_ = EmptyArray();
    mx::array slab_v_ = EmptyArray();
    int slab_cap_ = 0;
    std::vector<long> global_totals_;
    int groups_done_ = 0;
    std::vector<int> owned_;
    std::vector<int> ring_charge_;
    bool ring_charged_ = false;
    mx::array zero_tail_ = EmptyArray();
    std::vector<std::vector<mx::array>> conv_states_;
};
