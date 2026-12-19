#include "cache/kv_cache.h"
#include <algorithm>
#include <stdexcept>

namespace {

int NextCap(int cap) {
    if (cap < 4096) return 4096;
    if (cap < 16384) return 16384;
    if (cap < 32768) return 32768;
    return cap + 16384;
}

}  // namespace

KVCache::KVCache(const ModelConfig& config, BlockPool& pool)
    : config_(config), pool_(pool),
      n_kv_(config.num_key_value_heads), head_dim_(config.head_dim),
      ring_cap_(2 * config.sliding_window_size) {
    order_ = config.LayerIndices();
    global_slot_.assign(order_.size(), -1);
    for (size_t v = 0; v < order_.size(); ++v) {
        if (config.LayerIsSliding(order_[v])) {
            rings_.emplace_back();
            ++sliding_visits_;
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

size_t KVCache::RingBlocks() const {
    if (pool_.BlockBytes() == 0 || sliding_visits_ == 0) return 0;
    const size_t bytes = size_t(sliding_visits_) * 2 * n_kv_ * ring_cap_ *
                         head_dim_ * 2;
    return (bytes + pool_.BlockBytes() - 1) / pool_.BlockBytes();
}

void KVCache::GrowSlab(int cap, mx::Dtype dtype) {
    mx::array nk = mx::zeros({global_visits_, n_kv_, cap, head_dim_}, dtype);
    mx::array nv = mx::zeros({global_visits_, n_kv_, cap, head_dim_}, dtype);
    if (slab_k_.size() > 0) {
        nk = mx::slice_update(std::move(nk), slab_k_, {0, 0, 0, 0},
                              {global_visits_, n_kv_, slab_cap_, head_dim_});
        nv = mx::slice_update(std::move(nv), slab_v_, {0, 0, 0, 0},
                              {global_visits_, n_kv_, slab_cap_, head_dim_});
    }
    slab_k_ = std::move(nk);
    slab_v_ = std::move(nv);
    slab_cap_ = cap;
}

KvPair KVCache::AppendRing(RingVisit& ring, const mx::array& k,
                           const mx::array& v) {
    if (k.shape(0) != 1) throw std::runtime_error("batched append unsupported");
    const int length = k.shape(1);
    if (ring.k.size() == 0) {
        ring.k = mx::zeros({1, n_kv_, ring_cap_, head_dim_}, k.dtype());
        ring.v = mx::zeros({1, n_kv_, ring_cap_, head_dim_}, v.dtype());
    }
    const int window = config_.sliding_window_size;
    const int take = std::min(length, ring_cap_);
    if (ring.end + take > ring_cap_) {
        const int keep = std::min({ring.end, window, ring_cap_ - take});
        if (zero_tail_.size() == 0)
            zero_tail_ = mx::zeros({1, n_kv_, ring_cap_, head_dim_}, k.dtype());
        auto compact = [&](mx::array& buf) {
            return mx::concatenate(
                {mx::slice(buf, {0, 0, ring.end - keep, 0},
                           {1, n_kv_, ring.end, head_dim_}),
                 mx::slice(zero_tail_, {0, 0, 0, 0},
                           {1, n_kv_, ring_cap_ - keep, head_dim_})},
                2);
        };
        ring.k = compact(ring.k);
        ring.v = compact(ring.v);
        ring.end = keep;
    }
    const int src_start = length - take;
    auto write = [&](mx::array& buf, const mx::array& a) {
        buf = mx::slice_update(
            std::move(buf),
            mx::transpose(mx::slice(a, {0, src_start, 0, 0},
                                    {1, length, n_kv_, head_dim_}),
                          {0, 2, 1, 3}),
            {0, 0, ring.end, 0}, {1, n_kv_, ring.end + take, head_dim_});
    };
    write(ring.k, k);
    write(ring.v, v);
    ring.end += take;
    ring.total += length;
    const int size = static_cast<int>(std::min<long>(ring.total, window));
    auto view = [&](mx::array& buf) {
        return mx::slice(buf, {0, 0, ring.end - size, 0},
                         {1, n_kv_, ring.end, head_dim_});
    };
    return KvPair{view(ring.k), view(ring.v)};
}

KvPair KVCache::AppendSlab(int slot, const mx::array& k, const mx::array& v) {
    if (k.shape(0) != 1) throw std::runtime_error("batched append unsupported");
    const int length = k.shape(1);
    if (slab_cap_ == 0) GrowSlab(1024, k.dtype());
    while (global_totals_[slot] + length > slab_cap_)
        GrowSlab(NextCap(slab_cap_), k.dtype());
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
                         {slot + 1, n_kv_, static_cast<int>(global_totals_[slot]),
                          head_dim_});
    };
    return KvPair{view(slab_k_), view(slab_v_)};
}

KvPair KVCache::Append(int visit, const mx::array& k, const mx::array& v) {
    ChargeRing();
    if (visit < 0 || visit >= static_cast<int>(order_.size()))
        throw std::runtime_error("visit out of range");
    const int slot = global_slot_[visit];
    if (slot >= 0) return AppendSlab(slot, k, v);
    int ring_idx = 0;
    for (int i = 0; i < visit; ++i)
        if (global_slot_[i] < 0) ++ring_idx;
    return AppendRing(rings_[ring_idx], k, v);
}

int KVCache::Offset(int visit) const {
    const int slot = global_slot_.at(visit);
    if (slot >= 0) return static_cast<int>(global_totals_[slot]);
    int ring_idx = 0;
    for (int i = 0; i < visit; ++i)
        if (global_slot_[i] < 0) ++ring_idx;
    return static_cast<int>(rings_[ring_idx].total);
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

bool KVCache::OnGroupComplete(uint64_t hash) {
    if (global_visits_ == 0) return true;
    const int bt = pool_.BlockTokens();
    long min_total = global_totals_[0];
    for (long t : global_totals_) min_total = std::min(min_total, t);
    if (static_cast<long>(groups_done_ + 1) * bt > min_total) return false;
    const int g = groups_done_;
    int id = pool_.FindHashed(hash);
    if (id < 0) {
        id = pool_.Acquire();
        if (id < 0) return false;
        auto seg = [&](mx::array& slab, int slot) {
            return mx::reshape(
                mx::slice(slab, {slot, 0, g * bt, 0},
                          {slot + 1, n_kv_, (g + 1) * bt, head_dim_}),
                {1, 1, n_kv_, bt, head_dim_});
        };
        std::vector<mx::array> parts;
        parts.reserve(global_visits_);
        for (int s = 0; s < global_visits_; ++s)
            parts.push_back(mx::concatenate({seg(slab_k_, s), seg(slab_v_, s)}, 1));
        mx::array snap = mx::concatenate(std::move(parts), 0);
        snap.eval();
        pool_.kv(id) = std::move(snap);
        pool_.IndexHash(hash, id);
    } else {
        pool_.Retain(id);
    }
    owned_.push_back(id);
    groups_done_ = g + 1;
    return true;
}

void KVCache::Release() {
    for (int id : owned_) pool_.Release(id);
    owned_.clear();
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
    groups_done_ = 0;
    for (auto& states : conv_states_) {
        for (auto& a : states) a = mx::array({}, mx::float32);
        states.clear();
    }
}

size_t KVCache::NumBlocks() const {
    return owned_.size() + ring_charge_.size();
}
