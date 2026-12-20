#include "cache/kv_cache.h"
#include <algorithm>
#include <stdexcept>

namespace {

int RoundUp(int n, int step) {
    return (n + step - 1) / step * step;
}

}  // namespace

KVCache::KVCache(const ModelConfig& config, BlockPool& pool)
    : config_(config), pool_(pool),
      n_kv_(config.num_key_value_heads), head_dim_(config.head_dim),
      ring_cap_(2 * config.sliding_window_size) {
    order_ = config.LayerIndices();
    global_slot_.assign(order_.size(), -1);
    ring_slot_.assign(order_.size(), -1);
    for (size_t v = 0; v < order_.size(); ++v) {
        if (config.LayerIsSliding(order_[v])) {
            ring_slot_[v] = sliding_visits_++;
            rings_.emplace_back();
        } else {
            global_slot_[v] = global_visits_++;
        }
    }
    global_totals_.assign(global_visits_, 0);
    conv_states_.resize(order_.size());
}

KVCache::~KVCache() {
    Release();
}

void KVCache::ChargeRing() {
    if (ring_charged_) return;
    std::vector<int> ids;
    const size_t n = RingBlocks();
    for (size_t i = 0; i < n; ++i) {
        const int id = pool_.Acquire();
        if (id < 0) {
            for (int r : ids) pool_.Release(r);
            throw std::runtime_error("KV block pool exhausted");
        }
        ids.push_back(id);
    }
    ring_charge_ = std::move(ids);
    ring_charged_ = true;
}

size_t KVCache::RingBlocksFor(const ModelConfig& config, const BlockPool& pool) {
    if (pool.BlockBytes() == 0) return 0;
    size_t sliding = 0;
    for (int l : config.LayerIndices())
        if (config.LayerIsSliding(l)) ++sliding;
    if (sliding == 0) return 0;
    const size_t bytes = sliding * 2 * size_t(config.num_key_value_heads) *
                         size_t(2 * config.sliding_window_size) *
                         size_t(config.head_dim) * 2;
    return (bytes + pool.BlockBytes() - 1) / pool.BlockBytes();
}

size_t KVCache::RingBlocks() const {
    if (pool_.BlockBytes() == 0 || sliding_visits_ == 0) return 0;
    const size_t bytes = size_t(sliding_visits_) * 2 * n_kv_ * ring_cap_ *
                         head_dim_ * 2;
    return (bytes + pool_.BlockBytes() - 1) / pool_.BlockBytes();
}

size_t KVCache::SlabBlocks() const {
    return slab_charge_.size();
}

// The slab's capacity is charged to the pool one block per BlockTokens()
// positions, so admission sees the bytes the slab really holds.
void KVCache::ChargeSlab(int cap) {
    if (pool_.BlockBytes() == 0 || pool_.BlockTokens() <= 0) return;
    const size_t want = static_cast<size_t>(cap / pool_.BlockTokens());
    std::vector<int> ids;
    while (slab_charge_.size() + ids.size() < want) {
        const int id = pool_.Acquire();
        if (id < 0) {
            for (int r : ids) pool_.Release(r);
            throw std::runtime_error("KV block pool exhausted");
        }
        ids.push_back(id);
    }
    slab_charge_.insert(slab_charge_.end(), ids.begin(), ids.end());
}

void KVCache::GrowSlab(int cap, mx::Dtype dtype) {
    ChargeSlab(cap);
    // One spare row past the logical capacity stays zero: the sink row.
    mx::array nk = mx::zeros({global_visits_, n_kv_, cap + 1, head_dim_}, dtype);
    mx::array nv = mx::zeros({global_visits_, n_kv_, cap + 1, head_dim_}, dtype);
    if (slab_k_.size() > 0) {
        nk = mx::slice_update(std::move(nk), slab_k_, {0, 0, 0, 0},
                              {global_visits_, n_kv_, slab_cap_ + 1, head_dim_});
        nv = mx::slice_update(std::move(nv), slab_v_, {0, 0, 0, 0},
                              {global_visits_, n_kv_, slab_cap_ + 1, head_dim_});
    }
    slab_k_ = std::move(nk);
    slab_v_ = std::move(nv);
    slab_cap_ = cap;
}

// Matches mlx-lm's RotatingKVCache: a chunk of L queries attends over the
// window - 1 keys before it plus its own L keys, so every query sees a full
// window. The ring keeps the last window - 1 keys in chronological order;
// attention's banded mask drops keys a given query is too far from.
KvPair KVCache::AppendRing(RingVisit& ring, const mx::array& k,
                           const mx::array& v) {
    if (k.shape(0) != 1) throw std::runtime_error("batched append unsupported");
    const int length = k.shape(1);
    const int window = config_.sliding_window_size;
    // Buffers hold ring_cap_ + 1 rows; rows at and past ring.end are always
    // zero, so the row at ring.end doubles as the attention sink row.
    const int rows = ring_cap_ + 1;
    if (ring.k.size() == 0) {
        ring.k = mx::zeros({1, n_kv_, rows, head_dim_}, k.dtype());
        ring.v = mx::zeros({1, n_kv_, rows, head_dim_}, v.dtype());
    }
    // Invariant: ring.end >= hist, and [ring.end - hist, ring.end) holds the
    // most recent hist keys.
    const int hist = static_cast<int>(std::min<long>(ring.total, window - 1));
    auto heads = [&](const mx::array& a, int from) {  // [1, L, H, D] -> [1, H, L', D]
        return mx::transpose(
            mx::slice(a, {0, from, 0, 0}, {1, length, n_kv_, head_dim_}),
            {0, 2, 1, 3});
    };
    auto recent = [&](const mx::array& buf, int n) {
        return mx::slice(buf, {0, 0, ring.end - n, 0},
                         {1, n_kv_, ring.end, head_dim_});
    };
    auto with_sink = [&](const mx::array& buf, int n) {
        return mx::slice(buf, {0, 0, ring.end - n, 0},
                         {1, n_kv_, ring.end + 1, head_dim_});
    };

    if (hist + length > ring_cap_) {
        // Chunk longer than the ring can hold next to its history (one-shot
        // prompts over window + 1 tokens): attend over history + chunk
        // directly, then restart the ring from the chunk's tail.
        auto direct = [&](const mx::array& buf, const mx::array& a) {
            mx::array sink = mx::zeros({1, n_kv_, 1, head_dim_}, a.dtype());
            if (hist == 0) return mx::concatenate({heads(a, 0), sink}, 2);
            return mx::concatenate({recent(buf, hist), heads(a, 0), sink}, 2);
        };
        KvPair out{direct(ring.k, k), direct(ring.v, v)};
        const int take = std::min(length, ring_cap_);
        auto restart = [&](const mx::array& a) {
            return mx::slice_update(
                mx::zeros({1, n_kv_, rows, head_dim_}, a.dtype()),
                heads(a, length - take), {0, 0, 0, 0},
                {1, n_kv_, take, head_dim_});
        };
        ring.k = restart(k);
        ring.v = restart(v);
        ring.end = take;
        ++ring.epoch;
        ring.total += length;
        return out;
    }

    if (ring.end + length > ring_cap_) CompactRing(ring, hist);
    auto write = [&](mx::array& buf, const mx::array& a) {
        buf = mx::slice_update(std::move(buf), heads(a, 0), {0, 0, ring.end, 0},
                               {1, n_kv_, ring.end + length, head_dim_});
    };
    write(ring.k, k);
    write(ring.v, v);
    ring.end += length;
    ring.total += length;
    return KvPair{with_sink(ring.k, hist + length), with_sink(ring.v, hist + length)};
}

// Moves the last `keep` rows to the front of a fresh, otherwise-zero buffer.
void KVCache::CompactRing(RingVisit& ring, int keep) {
    const int rows = ring_cap_ + 1;
    if (zero_tail_.size() == 0)
        zero_tail_ = mx::zeros({1, n_kv_, rows, head_dim_}, ring.k.dtype());
    auto compact = [&](const mx::array& buf) {
        return mx::concatenate(
            {mx::slice(buf, {0, 0, ring.end - keep, 0}, {1, n_kv_, ring.end, head_dim_}),
             mx::slice(zero_tail_, {0, 0, 0, 0}, {1, n_kv_, rows - keep, head_dim_})},
            2);
    };
    ring.k = compact(ring.k);
    ring.v = compact(ring.v);
    ring.end = keep;
    ++ring.epoch;
}

// Zeroes rows [from, to) of buf along axis 2 within index dim0 of axis 0,
// restoring the invariant that rows past the live end are zero.
void KVCache::ZeroRows(mx::array& buf, int dim0, int from, int to) {
    if (to <= from) return;
    buf = mx::slice_update(
        std::move(buf), mx::zeros({1, n_kv_, to - from, head_dim_}, buf.dtype()),
        {dim0, 0, from, 0}, {dim0 + 1, n_kv_, to, head_dim_});
}

void KVCache::Checkpoint() {
    const int window = config_.sliding_window_size;
    for (auto& ring : rings_) {
        if (ring.k.size() == 0) continue;
        if (ring_cap_ - ring.end < window + 1)
            CompactRing(ring, static_cast<int>(std::min<long>(ring.total, window - 1)));
    }
    ring_marks_.clear();
    for (const auto& ring : rings_) ring_marks_.push_back({ring.end, ring.total, ring.epoch});
    slab_marks_ = global_totals_;
    conv_marks_ = conv_states_;  // immutable arrays: copying handles is free
    mark_tokens_ = order_.empty() ? 0 : Offset(0);
}

size_t KVCache::CheckpointTokens() const {
    if (mark_tokens_ <= 0) return 0;
    for (size_t i = 0; i < rings_.size(); ++i)
        if (rings_[i].epoch != ring_marks_[i].epoch) return 0;
    return static_cast<size_t>(mark_tokens_);
}

bool KVCache::Rollback() {
    if (CheckpointTokens() == 0) return false;
    for (size_t i = 0; i < rings_.size(); ++i) {
        RingVisit& ring = rings_[i];
        const RingMark& mark = ring_marks_[i];
        if (ring.k.size() > 0) {
            ZeroRows(ring.k, 0, mark.end, ring.end);
            ZeroRows(ring.v, 0, mark.end, ring.end);
        }
        ring.end = mark.end;
        ring.total = mark.total;
    }
    for (int slot = 0; slot < global_visits_; ++slot) {
        if (slab_k_.size() > 0) {
            ZeroRows(slab_k_, slot, int(slab_marks_[slot]), int(global_totals_[slot]));
            ZeroRows(slab_v_, slot, int(slab_marks_[slot]), int(global_totals_[slot]));
        }
        global_totals_[slot] = slab_marks_[slot];
    }
    conv_states_ = conv_marks_;
    return true;
}

KvPair KVCache::AppendSlab(int slot, const mx::array& k, const mx::array& v) {
    if (k.shape(0) != 1) throw std::runtime_error("batched append unsupported");
    const int length = k.shape(1);
    const long needed = global_totals_[slot] + length;
    if (needed > slab_cap_) {
        const int step = pool_.BlockTokens() > 0 ? pool_.BlockTokens() : 64;
        GrowSlab(RoundUp(static_cast<int>(needed), step), k.dtype());
    }
    const int pos = static_cast<int>(global_totals_[slot]);
    auto write = [&](mx::array& slab, const mx::array& a) {
        slab = mx::slice_update(
            std::move(slab), mx::transpose(a, {0, 2, 1, 3}),
            {slot, 0, pos, 0}, {slot + 1, n_kv_, pos + length, head_dim_});
    };
    write(slab_k_, k);
    write(slab_v_, v);
    global_totals_[slot] += length;
    auto view = [&](mx::array& slab) {
        return mx::slice(slab, {slot, 0, 0, 0},
                         {slot + 1, n_kv_,
                          static_cast<int>(global_totals_[slot]) + 1, head_dim_});
    };
    return KvPair{view(slab_k_), view(slab_v_)};
}

KvPair KVCache::Append(int visit, const mx::array& k, const mx::array& v) {
    ChargeRing();
    if (visit < 0 || visit >= static_cast<int>(order_.size()))
        throw std::runtime_error("visit out of range");
    const int slot = global_slot_[visit];
    if (slot >= 0) return AppendSlab(slot, k, v);
    return AppendRing(rings_[ring_slot_[visit]], k, v);
}

int KVCache::Offset(int visit) const {
    const int slot = global_slot_.at(visit);
    if (slot >= 0) return static_cast<int>(global_totals_[slot]);
    return static_cast<int>(rings_[ring_slot_[visit]].total);
}

mx::array& KVCache::ConvState(int visit, int idx) {
    auto& states = conv_states_.at(visit);
    if (states.empty()) {
        states.assign(kConvStatesPerVisit, mx::array({}, mx::float32));
    }
    return states.at(idx);
}

void KVCache::Eval() {
    std::vector<mx::array> arrays;
    for (auto& r : rings_) {
        if (r.k.size() > 0) {
            arrays.push_back(r.k);
            arrays.push_back(r.v);
        }
    }
    if (slab_k_.size() > 0) {
        arrays.push_back(slab_k_);
        arrays.push_back(slab_v_);
    }
    for (auto& states : conv_states_)
        for (auto& a : states)
            if (a.size() > 0) arrays.push_back(a);
    if (!arrays.empty()) mx::eval(std::move(arrays));
}

void KVCache::Release() {
    for (int id : slab_charge_) pool_.Release(id);
    slab_charge_.clear();
    for (int id : ring_charge_) pool_.Release(id);
    ring_charge_.clear();
    ring_charged_ = false;
    for (auto& r : rings_) {
        r.k = EmptyArray();
        r.v = EmptyArray();
        r.end = 0;
        r.total = 0;
    }
    slab_k_ = EmptyArray();
    slab_v_ = EmptyArray();
    slab_cap_ = 0;
    global_totals_.assign(global_visits_, 0);
    mark_tokens_ = -1;
    ring_marks_.clear();
    slab_marks_.clear();
    conv_marks_.clear();
    for (auto& states : conv_states_) {
        for (auto& a : states) a = mx::array({}, mx::float32);
        states.clear();
    }
}

size_t KVCache::NumBlocks() const {
    return slab_charge_.size() + ring_charge_.size();
}
