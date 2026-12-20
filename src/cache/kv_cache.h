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
    // Appends k, v (b, L, n_kv, head_dim) and returns the keys and values the
    // chunk attends over, head-major (b, n_kv, S + 1, head_dim): S history
    // and chunk rows followed by one all-zero row, the attention sink's
    // key/value. Implementations keep that row in their storage so attention
    // never copies the history to append it.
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
    void Release();

    // Prompt-end checkpoint. Chat clients resend the conversation with the
    // model's reply re-rendered (thinking stripped), so generated tokens rarely
    // match; rolling back to the end of the last prompt keeps that prompt's
    // K/V reusable. Checkpoint() is cheap: it compacts rings that are near
    // full so at least window + 1 tokens can be generated before a ring
    // overwrites the checkpointed rows.
    void Checkpoint();
    // Tokens covered by a checkpoint that can still be restored, else 0.
    size_t CheckpointTokens() const;
    // Restores the checkpoint, dropping everything appended since.
    bool Rollback();
    size_t NumBlocks() const;
    size_t RingBlocks() const;
    size_t SlabBlocks() const;
    static size_t RingBlocksFor(const ModelConfig& config, const BlockPool& pool);

private:
    struct RingVisit {
        mx::array k = EmptyArray();
        mx::array v = EmptyArray();
        int end = 0;
        long total = 0;
        uint64_t epoch = 0;  // bumped whenever rows move (compaction, restart)
    };
    struct RingMark {
        int end;
        long total;
        uint64_t epoch;
    };

    void ChargeRing();
    void ChargeSlab(int cap);
    void GrowSlab(int cap, mx::Dtype dtype);
    KvPair AppendRing(RingVisit& ring, const mx::array& k, const mx::array& v);
    void CompactRing(RingVisit& ring, int keep);
    void ZeroRows(mx::array& buf, int dim0, int from, int to);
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
    std::vector<int> ring_slot_;
    std::vector<RingVisit> rings_;
    mx::array slab_k_ = EmptyArray();
    mx::array slab_v_ = EmptyArray();
    int slab_cap_ = 0;
    std::vector<long> global_totals_;
    std::vector<int> slab_charge_;
    std::vector<int> ring_charge_;
    bool ring_charged_ = false;
    mx::array zero_tail_ = EmptyArray();
    std::vector<std::vector<mx::array>> conv_states_;
    long mark_tokens_ = -1;
    std::vector<RingMark> ring_marks_;
    std::vector<long> slab_marks_;
    std::vector<std::vector<mx::array>> conv_marks_;
};
