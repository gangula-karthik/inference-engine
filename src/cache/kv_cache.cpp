#include "cache/kv_cache.h"
#include <algorithm>
#include <stdexcept>

namespace {

mx::array SliceTokens(const mx::array& a, int start, int stop) {
    return mx::slice(a, {0, start, 0}, {static_cast<int>(a.shape(0)), stop, static_cast<int>(a.shape(2))});
}

}  // namespace

KVCache::KVCache(const ModelConfig& config, BlockPool& pool) : config_(config), pool_(pool) {
    const std::vector<int> order = config.LayerIndices();
    visits_.resize(order.size());
    for (size_t v = 0; v < order.size(); ++v) {
        visits_[v].sliding = config.LayerIsSliding(order[v]);
    }
    conv_states_.resize(order.size());
}

KVCache::~KVCache() {
    Release();
}

KvPair KVCache::Append(int visit, const mx::array& k, const mx::array& v) {
    VisitCache& vc = visits_.at(visit);
    const int block_tokens = pool_.BlockTokens();
    const int total = static_cast<int>(k.shape(1));

    int written = 0;
    while (written < total) {
        Block* b = nullptr;
        if (!vc.blocks.empty() && vc.blocks.back()->tokens < block_tokens) {
            b = vc.blocks.back();
        } else {
            b = pool_.Acquire();
            if (!b) throw std::runtime_error("KV block pool exhausted");
            vc.blocks.push_back(b);
        }
        const int take = std::min(block_tokens - b->tokens, total - written);
        mx::array ks = SliceTokens(k, written, written + take);
        mx::array vs = SliceTokens(v, written, written + take);
        if (b->tokens == 0) {
            b->k = std::move(ks);
            b->v = std::move(vs);
        } else {
            b->k = mx::concatenate({b->k, std::move(ks)}, 1);
            b->v = mx::concatenate({b->v, std::move(vs)}, 1);
        }
        b->k.eval();
        b->v.eval();
        b->tokens += take;
        vc.offset += take;
        written += take;
        if (b->tokens == block_tokens) {
            const uint64_t h = HashBlock(vc.prev_hash, b->k, b->v);
            pool_.IndexHash(h, b);
            vc.prev_hash = h;
        }
    }

    mx::array out_k = EmptyArray();
    mx::array out_v = EmptyArray();
    if (vc.blocks.empty()) {
        out_k = k;
        out_v = v;
    } else if (vc.blocks.size() == 1) {
        out_k = vc.blocks.front()->k;
        out_v = vc.blocks.front()->v;
    } else {
        std::vector<mx::array> ks;
        std::vector<mx::array> vs;
        ks.reserve(vc.blocks.size());
        vs.reserve(vc.blocks.size());
        for (Block* b : vc.blocks) {
            ks.push_back(b->k);
            vs.push_back(b->v);
        }
        out_k = mx::concatenate(std::move(ks), 1);
        out_v = mx::concatenate(std::move(vs), 1);
    }

    if (vc.sliding) {
        const int window = config_.sliding_window_size;
        while (vc.blocks.size() >= 2 && vc.blocks.front()->tokens == block_tokens &&
               vc.offset - block_tokens >= window) {
            pool_.Release(vc.blocks.front());
            vc.blocks.erase(vc.blocks.begin());
            vc.offset -= block_tokens;
        }
    }
    return KvPair{std::move(out_k), std::move(out_v)};
}

int KVCache::Offset(int visit) const {
    return visits_.at(visit).offset;
}

mx::array& KVCache::ConvState(int visit, int idx) {
    auto& states = conv_states_.at(visit);
    if (states.empty()) {
        states.assign(kConvStatesPerVisit, mx::array({}, mx::float32));
    }
    return states.at(idx);
}

void KVCache::Release() {
    for (auto& vc : visits_) {
        for (Block* b : vc.blocks) pool_.Release(b);
        vc.blocks.clear();
        vc.offset = 0;
        vc.prev_hash = 0;
    }
    for (auto& states : conv_states_) {
        for (auto& a : states) a = mx::array({}, mx::float32);
        states.clear();
    }
}

size_t KVCache::NumBlocks() const {
    size_t n = 0;
    for (const auto& vc : visits_) n += vc.blocks.size();
    return n;
}

uint64_t KVCache::PrefixHash(int visit, int block_index) const {
    const auto& blocks = visits_.at(visit).blocks;
    if (block_index < 0 || static_cast<size_t>(block_index) >= blocks.size()) return 0;
    return blocks[block_index]->hash;
}
