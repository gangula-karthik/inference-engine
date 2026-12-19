#include <doctest/doctest.h>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "cache/block_pool.h"
#include "cache/kv_cache.h"
#include "core/model_config.h"

namespace {

constexpr int kNkv = 2;
constexpr int kHeadDim = 8;
constexpr int kWindow = 4;
constexpr int kBlockTokens = 64;
constexpr size_t kBlockBytes = 2 * kNkv * kHeadDim * kBlockTokens * 2;
constexpr int kNumLayers = 6;
constexpr int kGlobalVisit = 5;

ModelConfig MakeConfig(int window) {
    ModelConfig config;
    config.num_layers = kNumLayers;
    config.loop.core_start = kNumLayers;
    config.loop.core_end = kNumLayers;
    config.loop.num_passes = 1;
    config.num_key_value_heads = kNkv;
    config.head_dim = kHeadDim;
    config.sliding_window_size = window;
    return config;
}

ModelConfig AllSlidingConfig(int window) {
    ModelConfig config = MakeConfig(window);
    for (int i = 0; i < kNumLayers; ++i) config.local_layer_ids.push_back(i);
    return config;
}

float ValueAt(int visit, int part, int head, int pos, int dim) {
    uint64_t x = static_cast<uint64_t>(visit) * 1013 + static_cast<uint64_t>(part) * 65537 +
                 static_cast<uint64_t>(head) * 131 + static_cast<uint64_t>(pos) * 61 +
                 static_cast<uint64_t>(dim) * 3;
    return static_cast<float>(x % 251);
}

mx::array MakeKv(int visit, int part, int start_pos, int tokens) {
    std::vector<float> data(static_cast<size_t>(tokens) * kNkv * kHeadDim);
    size_t i = 0;
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < kNkv; ++h) {
            for (int d = 0; d < kHeadDim; ++d) {
                data[i++] = ValueAt(visit, part, h, start_pos + t, d);
            }
        }
    }
    return mx::array(data.begin(), {1, tokens, kNkv, kHeadDim});
}

std::vector<float> ToFloats(const mx::array& a) {
    // astype to the same dtype and single-array concatenate are no-ops on
    // strided views, so data<T>() would read linear memory. reshape to a
    // flat vector forces a contiguous copy.
    mx::array f = mx::reshape(mx::astype(a, mx::float32), {-1});
    f.eval();
    const float* p = f.data<float>();
    return std::vector<float>(p, p + f.size());
}

void CheckView(const mx::array& a, int visit, int part, int start_pos, int tokens) {
    INFO("visit=" << visit << " part=" << part << " start=" << start_pos
                 << " tokens=" << tokens << " shape=" << a.shape(0) << "," << a.shape(1)
                 << "," << a.shape(2) << "," << a.shape(3));
    REQUIRE(a.shape(0) == 1);
    REQUIRE(a.shape(1) == kNkv);
    REQUIRE(a.shape(2) == tokens);
    REQUIRE(a.shape(3) == kHeadDim);
    auto got = ToFloats(a);
    REQUIRE(got.size() == static_cast<size_t>(kNkv) * tokens * kHeadDim);
    size_t i = 0;
    for (int h = 0; h < kNkv; ++h) {
        for (int t = 0; t < tokens; ++t) {
            for (int d = 0; d < kHeadDim; ++d) {
                float want = ValueAt(visit, part, h, start_pos + t, d);
                if (got[i] != want) {
                    FAIL("view mismatch at head=" << h << " token=" << t << " dim=" << d
                                                  << " got=" << got[i] << " want=" << want);
                }
                ++i;
            }
        }
    }
}

struct AppendResult {
    mx::array k;
    mx::array v;
};

AppendResult AppendChunk(KVCache& cache, int visit, int start_pos, int tokens) {
    auto pair = cache.Append(visit, MakeKv(visit, 0, start_pos, tokens),
                             MakeKv(visit, 1, start_pos, tokens));
    return {pair.k, pair.v};
}

}  // namespace

TEST_CASE("block pool acquire and release reuse ids lifo") {
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 4 * kBlockBytes);
    REQUIRE(pool.FreeBlocks() == 4);
    REQUIRE(pool.UsedBlocks() == 0);

    int a = pool.Acquire();
    int b = pool.Acquire();
    int c = pool.Acquire();
    int d = pool.Acquire();
    REQUIRE(pool.UsedBlocks() == 4);
    REQUIRE(pool.Acquire() == -1);

    pool.Release(c);
    REQUIRE(pool.UsedBlocks() == 3);
    REQUIRE(pool.Acquire() == c);
    pool.Release(d);
    pool.Release(a);
    REQUIRE(pool.Acquire() == a);
    REQUIRE(pool.Acquire() == d);
}

TEST_CASE("block pool retain keeps block until last reference drops") {
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 2 * kBlockBytes);
    int a = pool.Acquire();
    pool.Retain(a);
    pool.Release(a);
    REQUIRE(pool.UsedBlocks() == 1);
    pool.Release(a);
    REQUIRE(pool.UsedBlocks() == 0);
    REQUIRE(pool.FreeBlocks() == 2);
}

TEST_CASE("block pool hash index finds and drops entries") {
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 2 * kBlockBytes);
    uint64_t h = 0x1234567890abcdefull;
    REQUIRE(pool.FindHashed(h) == -1);
    int a = pool.Acquire();
    pool.IndexHash(h, a);
    REQUIRE(pool.FindHashed(h) == a);
    REQUIRE(pool.Hash(a) == h);
    pool.Release(a);
    REQUIRE(pool.FindHashed(h) == -1);
    int b = pool.Acquire();
    REQUIRE(b == a);
    REQUIRE(pool.Hash(b) == 0);
}

TEST_CASE("rolling token hash is chained and discriminating") {
    std::vector<TokenId> ids;
    for (int i = 0; i < 128; ++i) ids.push_back(TokenId(1000 + i));

    uint64_t h1 = HashTokens(0, ids.data(), 64);
    uint64_t h1b = HashTokens(0, ids.data(), 64);
    REQUIRE(h1 != 0);
    REQUIRE(h1 == h1b);

    std::vector<TokenId> other = ids;
    other[63] = TokenId(other[63] + 1);
    REQUIRE(HashTokens(0, other.data(), 64) != h1);

    REQUIRE(HashTokens(h1, ids.data() + 64, 64) != h1);
    REQUIRE(HashTokens(0xfeedfaceull, ids.data(), 64) != h1);
    REQUIRE(HashTokens(0, ids.data(), 32) != HashTokens(0, ids.data() + 32, 32));
}

TEST_CASE("sliding visit returns windowed chronological history across wraps") {
    ModelConfig config = MakeConfig(kWindow);
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 8 * kBlockBytes);
    KVCache cache(config, pool);

    auto r = AppendChunk(cache, 0, 0, 3);
    CheckView(r.k, 0, 0, 0, 3);
    CheckView(r.v, 0, 1, 0, 3);
    REQUIRE(cache.Offset(0) == 3);

    r = AppendChunk(cache, 0, 3, 2);
    CheckView(r.k, 0, 0, 1, 4);
    REQUIRE(cache.Offset(0) == 5);

    r = AppendChunk(cache, 0, 5, 4);
    CheckView(r.k, 0, 0, 5, 4);
    CheckView(r.v, 0, 1, 5, 4);
    REQUIRE(cache.Offset(0) == 9);

    for (int i = 0; i < 3; ++i) {
        r = AppendChunk(cache, 0, 9 + i, 1);
        REQUIRE(cache.Offset(0) == 10 + i);
    }
    CheckView(r.k, 0, 0, 8, 4);
    CheckView(r.v, 0, 1, 8, 4);

    r = AppendChunk(cache, 0, 12, 20);
    REQUIRE(cache.Offset(0) == 32);
    CheckView(r.k, 0, 0, 28, 4);
    CheckView(r.v, 0, 1, 28, 4);

    r = AppendChunk(cache, 0, 32, 8);
    REQUIRE(cache.Offset(0) == 40);
    CheckView(r.k, 0, 0, 36, 4);
}

TEST_CASE("global visit accumulates unbounded history") {
    ModelConfig config = MakeConfig(kWindow);
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 8 * kBlockBytes);
    KVCache cache(config, pool);

    auto r = AppendChunk(cache, kGlobalVisit, 0, 3);
    CheckView(r.k, kGlobalVisit, 0, 0, 3);
    r = AppendChunk(cache, kGlobalVisit, 3, 5);
    CheckView(r.k, kGlobalVisit, 0, 0, 8);
    REQUIRE(cache.Offset(kGlobalVisit) == 8);

    r = AppendChunk(cache, kGlobalVisit, 8, 1200);
    REQUIRE(cache.Offset(kGlobalVisit) == 1208);
    CheckView(r.k, kGlobalVisit, 0, 0, 1208);
    CheckView(r.v, kGlobalVisit, 1, 0, 1208);
}

TEST_CASE("visits keep independent histories") {
    ModelConfig config = MakeConfig(kWindow);
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 8 * kBlockBytes);
    KVCache cache(config, pool);

    for (int v = 0; v < kNumLayers; ++v) {
        auto r = AppendChunk(cache, v, 0, 5);
        int expect = v == kGlobalVisit ? 5 : 4;
        CheckView(r.k, v, 0, 5 - expect, expect);
        CheckView(r.v, v, 1, 5 - expect, expect);
        REQUIRE(cache.Offset(v) == 5);
    }
}

TEST_CASE("ring blocks are charged on first append and returned on release") {
    ModelConfig config = MakeConfig(kWindow);
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 8 * kBlockBytes);
    KVCache cache(config, pool);
    const size_t ring_blocks = cache.RingBlocks();
    REQUIRE(ring_blocks > 0);
    REQUIRE(cache.NumBlocks() == 0);
    REQUIRE(pool.UsedBlocks() == 0);

    AppendChunk(cache, 0, 0, 1);
    REQUIRE(cache.NumBlocks() == ring_blocks);
    REQUIRE(pool.UsedBlocks() == ring_blocks);

    AppendChunk(cache, kGlobalVisit, 0, 1);
    REQUIRE(cache.NumBlocks() == ring_blocks);

    cache.Release();
    REQUIRE(cache.NumBlocks() == 0);
    REQUIRE(pool.UsedBlocks() == 0);
    REQUIRE(cache.Offset(0) == 0);
}

TEST_CASE("pool without global blocks never charges the ring") {
    ModelConfig config = AllSlidingConfig(kWindow);
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 0, size_t(1) << 20);
    REQUIRE(pool.BlockBytes() == 0);
    KVCache cache(config, pool);
    REQUIRE(cache.RingBlocks() == 0);

    auto r = AppendChunk(cache, 3, 0, 7);
    CheckView(r.k, 3, 0, 3, 4);
    REQUIRE(cache.NumBlocks() == 0);
    cache.OnGroupComplete(42);
    REQUIRE(cache.NumBlocks() == 0);
    cache.Release();
}

TEST_CASE("append rejects batched input") {
    ModelConfig config = MakeConfig(kWindow);
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 8 * kBlockBytes);
    KVCache cache(config, pool);
    mx::array k = mx::zeros({2, 3, kNkv, kHeadDim});
    mx::array v = mx::zeros({2, 3, kNkv, kHeadDim});
    REQUIRE_THROWS_AS(cache.Append(0, k, v), std::runtime_error);
    REQUIRE_THROWS_AS(cache.Append(kGlobalVisit, k, v), std::runtime_error);
    REQUIRE_THROWS_AS(cache.Append(-1, k, v), std::runtime_error);
    REQUIRE_THROWS_AS(cache.Append(kNumLayers, k, v), std::runtime_error);
}

TEST_CASE("ring charge failure surfaces pool exhaustion") {
    ModelConfig config = MakeConfig(kWindow);
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, kBlockBytes / 2);
    KVCache cache(config, pool);
    REQUIRE(cache.RingBlocks() > 0);
    REQUIRE_THROWS_AS(AppendChunk(cache, 0, 0, 1), std::runtime_error);
    REQUIRE(cache.NumBlocks() == 0);
    REQUIRE(pool.UsedBlocks() == 0);
}

TEST_CASE("on group complete snapshots global kv into a superblock") {
    ModelConfig config = MakeConfig(kWindow);
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 8 * kBlockBytes);
    KVCache cache(config, pool);

    std::vector<TokenId> ids;
    for (int i = 0; i < kBlockTokens; ++i) ids.push_back(TokenId(5000 + i));
    AppendChunk(cache, kGlobalVisit, 0, kBlockTokens);
    uint64_t h = HashTokens(0, ids.data(), ids.size());

    size_t used_before = pool.UsedBlocks();
    cache.OnGroupComplete(h);
    REQUIRE(pool.UsedBlocks() == used_before + 1);
    REQUIRE(cache.NumBlocks() == cache.RingBlocks() + 1);

    int id = pool.FindHashed(h);
    REQUIRE(id >= 0);
    REQUIRE(pool.Hash(id) == h);

    mx::array& snap = pool.kv(id);
    REQUIRE(snap.shape(0) == 1);
    REQUIRE(snap.shape(1) == 2);
    REQUIRE(snap.shape(2) == kNkv);
    REQUIRE(snap.shape(3) == kBlockTokens);
    REQUIRE(snap.shape(4) == kHeadDim);
    auto got = ToFloats(snap);
    size_t i = 0;
    for (int part = 0; part < 2; ++part) {
        for (int hidx = 0; hidx < kNkv; ++hidx) {
            for (int t = 0; t < kBlockTokens; ++t) {
                for (int d = 0; d < kHeadDim; ++d) {
                    REQUIRE(got[i] == ValueAt(kGlobalVisit, part, hidx, t, d));
                    ++i;
                }
            }
        }
    }
}

TEST_CASE("on group complete gates on the 64 token boundary") {
    ModelConfig config = MakeConfig(kWindow);
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 8 * kBlockBytes);
    KVCache cache(config, pool);

    std::vector<TokenId> ids;
    for (int i = 0; i < kBlockTokens; ++i) ids.push_back(TokenId(7000 + i));
    uint64_t h = HashTokens(0, ids.data(), ids.size());

    AppendChunk(cache, kGlobalVisit, 0, kBlockTokens - 1);
    cache.OnGroupComplete(h);
    REQUIRE(pool.FindHashed(h) == -1);
    REQUIRE(cache.NumBlocks() == cache.RingBlocks());

    AppendChunk(cache, kGlobalVisit, kBlockTokens - 1, 1);
    cache.OnGroupComplete(h);
    REQUIRE(pool.FindHashed(h) >= 0);

    std::vector<TokenId> ids2;
    for (int i = 0; i < kBlockTokens; ++i) ids2.push_back(TokenId(8000 + i));
    uint64_t h2 = HashTokens(h, ids2.data(), ids2.size());
    AppendChunk(cache, kGlobalVisit, kBlockTokens, kBlockTokens);
    cache.OnGroupComplete(h2);
    REQUIRE(pool.FindHashed(h2) >= 0);
    REQUIRE(pool.FindHashed(h2) != pool.FindHashed(h));
}

TEST_CASE("identical prefixes share one superblock via copy on write") {
    ModelConfig config = MakeConfig(kWindow);
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 8 * kBlockBytes);
    KVCache a(config, pool);
    KVCache b(config, pool);

    std::vector<TokenId> ids;
    for (int i = 0; i < kBlockTokens; ++i) ids.push_back(TokenId(9000 + i));
    uint64_t h = HashTokens(0, ids.data(), ids.size());

    AppendChunk(a, kGlobalVisit, 0, kBlockTokens);
    a.OnGroupComplete(h);
    int id = pool.FindHashed(h);
    REQUIRE(id >= 0);

    AppendChunk(b, kGlobalVisit, 0, kBlockTokens);
    size_t used_before = pool.UsedBlocks();
    b.OnGroupComplete(h);
    REQUIRE(pool.UsedBlocks() == used_before);
    REQUIRE(pool.FindHashed(h) == id);
    REQUIRE(a.NumBlocks() == a.RingBlocks() + 1);
    REQUIRE(b.NumBlocks() == b.RingBlocks() + 1);

    a.Release();
    REQUIRE(pool.FindHashed(h) == id);
    REQUIRE(pool.UsedBlocks() == b.NumBlocks());

    b.Release();
    REQUIRE(pool.FindHashed(h) == -1);
    REQUIRE(pool.UsedBlocks() == 0);
    REQUIRE(pool.FreeBlocks() == 8);

    int reuse1 = pool.Acquire();
    int reuse2 = pool.Acquire();
    REQUIRE(reuse2 == id);
}

TEST_CASE("distinct groups allocate distinct superblocks") {
    ModelConfig config = MakeConfig(kWindow);
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 8 * kBlockBytes);
    KVCache a(config, pool);
    KVCache b(config, pool);

    std::vector<TokenId> ids_a;
    std::vector<TokenId> ids_b;
    for (int i = 0; i < kBlockTokens; ++i) {
        ids_a.push_back(TokenId(100 + i));
        ids_b.push_back(TokenId(200 + i));
    }
    uint64_t ha = HashTokens(0, ids_a.data(), ids_a.size());
    uint64_t hb = HashTokens(0, ids_b.data(), ids_b.size());
    REQUIRE(ha != hb);

    AppendChunk(a, kGlobalVisit, 0, kBlockTokens);
    a.OnGroupComplete(ha);
    AppendChunk(b, kGlobalVisit, 0, kBlockTokens);
    b.OnGroupComplete(hb);

    REQUIRE(pool.FindHashed(ha) != pool.FindHashed(hb));
    REQUIRE(pool.UsedBlocks() == a.RingBlocks() + b.RingBlocks() + 2);
}
