#include <doctest/doctest.h>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "cache/block_pool.h"
#include "cache/kv_cache.h"
#include "core/model_config.h"

namespace {

constexpr int kNkv = 8;
constexpr int kHeadDim = 128;
constexpr int kBlockTokens = 64;
constexpr size_t kBlockBytes = 2 * kNkv * kHeadDim * kBlockTokens * 2;

ModelConfig MakeConfig() {
    ModelConfig config;
    for (int i = 0; i < config.num_layers; ++i) {
        if (i % 6 != 5) config.local_layer_ids.push_back(i);
    }
    return config;
}

float ValueAt(int visit, int part, int head, int pos, int dim) {
    uint64_t x = static_cast<uint64_t>(visit) * 1013 + static_cast<uint64_t>(part) * 65537 +
                 static_cast<uint64_t>(head) * 131 + static_cast<uint64_t>(pos) * 61 +
                 static_cast<uint64_t>(dim) * 3;
    return static_cast<float>(x % 251);
}

mx::array MakeKv(int visit, int part, int start_pos, int tokens) {
    std::vector<float> data(static_cast<size_t>(kNkv) * tokens * kHeadDim);
    size_t i = 0;
    for (int h = 0; h < kNkv; ++h) {
        for (int t = 0; t < tokens; ++t) {
            for (int d = 0; d < kHeadDim; ++d) {
                data[i++] = ValueAt(visit, part, h, start_pos + t, d);
            }
        }
    }
    mx::array a(data.begin(), {kNkv, tokens, kHeadDim});
    return mx::astype(a, mx::bfloat16);
}

std::vector<float> ToFloats(const mx::array& a) {
    mx::array f = mx::astype(a, mx::float32);
    f.eval();
    const float* p = f.data<float>();
    return std::vector<float>(p, p + f.size());
}

void CheckStream(const mx::array& a, int visit, int part, int start_pos, int tokens) {
    INFO("visit=" << visit << " part=" << part << " start=" << start_pos << " tokens=" << tokens
                 << " got_shape1=" << a.shape(1));
    REQUIRE(a.shape(0) == kNkv);
    REQUIRE(a.shape(1) == tokens);
    REQUIRE(a.shape(2) == kHeadDim);
    auto got = ToFloats(a);
    REQUIRE(got.size() == static_cast<size_t>(kNkv) * tokens * kHeadDim);
    size_t i = 0;
    for (int h = 0; h < kNkv; ++h) {
        for (int t = 0; t < tokens; ++t) {
            for (int d = 0; d < kHeadDim; ++d) {
                if (got[i] != ValueAt(visit, part, h, start_pos + t, d)) {
                    FAIL("stream mismatch at head=" << h << " token=" << t << " dim=" << d
                                                    << " got=" << got[i] << " want="
                                                    << ValueAt(visit, part, h, start_pos + t, d));
                }
                ++i;
            }
        }
    }
}

int FirstSlidingVisit(const ModelConfig& config) {
    auto order = config.LayerIndices();
    for (int v = 0; v < static_cast<int>(order.size()); ++v) {
        if (config.LayerIsSliding(order[v])) return v;
    }
    return -1;
}

int FirstGlobalVisit(const ModelConfig& config) {
    auto order = config.LayerIndices();
    for (int v = 0; v < static_cast<int>(order.size()); ++v) {
        if (!config.LayerIsSliding(order[v])) return v;
    }
    return -1;
}

}  // namespace

TEST_SUITE("cache") {

TEST_CASE("block pool alloc/free lifecycle") {
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 10 * kBlockBytes);
    CHECK(pool.BlockBytes() == kBlockBytes);
    CHECK(pool.BlockTokens() == kBlockTokens);
    CHECK(pool.FreeBlocks() == 10);
    CHECK(pool.UsedBlocks() == 0);

    std::vector<Block*> held;
    for (int i = 0; i < 6; ++i) {
        Block* b = pool.Acquire();
        REQUIRE(b != nullptr);
        held.push_back(b);
    }
    CHECK(pool.FreeBlocks() == 4);
    CHECK(pool.UsedBlocks() == 6);

    pool.Release(held[0]);
    pool.Release(held[1]);
    held.erase(held.begin(), held.begin() + 2);
    CHECK(pool.FreeBlocks() == 6);
    CHECK(pool.UsedBlocks() == 4);

    while (pool.FreeBlocks() > 0) {
        Block* b = pool.Acquire();
        REQUIRE(b != nullptr);
        held.push_back(b);
    }
    CHECK(pool.Acquire() == nullptr);
    CHECK(pool.UsedBlocks() == 10);

    for (Block* b : held) pool.Release(b);
    CHECK(pool.FreeBlocks() == 10);
    CHECK(pool.UsedBlocks() == 0);
}

TEST_CASE("block pool refcounting keeps blocks alive and hashed") {
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 4 * kBlockBytes);
    Block* b = pool.Acquire();
    REQUIRE(b != nullptr);
    pool.Retain(b);

    const uint64_t h = HashBlock(0, MakeKv(0, 0, 0, kBlockTokens), MakeKv(0, 1, 0, kBlockTokens));
    pool.IndexHash(h, b);
    CHECK(pool.FindHashed(h) == b);
    CHECK(pool.UsedBlocks() == 1);

    pool.Release(b);
    CHECK(pool.FreeBlocks() == 3);
    CHECK(pool.UsedBlocks() == 1);
    CHECK(pool.FindHashed(h) == b);

    pool.Release(b);
    CHECK(pool.FreeBlocks() == 4);
    CHECK(pool.UsedBlocks() == 0);
    CHECK(pool.FindHashed(h) == nullptr);
}

TEST_CASE("block hash is content sensitive and rolling") {
    mx::array k1 = MakeKv(0, 0, 0, kBlockTokens);
    mx::array v1 = MakeKv(0, 1, 0, kBlockTokens);
    mx::array k2 = MakeKv(0, 0, 0, kBlockTokens);
    mx::array v2 = MakeKv(0, 1, 0, kBlockTokens);
    mx::array k3 = MakeKv(0, 0, 1, kBlockTokens);
    mx::array v3 = MakeKv(0, 2, 0, kBlockTokens);

    CHECK(HashBlock(0, k1, v1) == HashBlock(0, k2, v2));
    CHECK(HashBlock(0, k1, v1) != HashBlock(0, k3, v1));
    CHECK(HashBlock(0, k1, v1) != HashBlock(0, k1, v3));
    CHECK(HashBlock(0, k1, v1) != HashBlock(111, k1, v1));
    CHECK(HashBlock(111, k1, v1) != HashBlock(222, k1, v1));
    CHECK(HashBlock(0, k1, v1) != 0);
}

TEST_CASE("append partial block then complete it") {
    auto config = MakeConfig();
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 8 * kBlockBytes);
    KVCache cache(config, pool);
    const int visit = 0;

    CHECK(cache.Offset(visit) == 0);
    CHECK(cache.NumBlocks() == 0);

    auto r = cache.Append(visit, MakeKv(visit, 0, 0, 10), MakeKv(visit, 1, 0, 10));
    CHECK(cache.Offset(visit) == 10);
    CHECK(r.k.shape(0) == kNkv);
    CHECK(r.k.shape(1) == 10);
    CHECK(r.k.shape(2) == kHeadDim);
    CHECK(r.k.dtype() == mx::bfloat16);
    CheckStream(r.k, visit, 0, 0, 10);
    CheckStream(r.v, visit, 1, 0, 10);
    CHECK(cache.NumBlocks() == 1);
    CHECK(pool.UsedBlocks() == 1);
    CHECK(cache.PrefixHash(visit, 0) == 0);

    r = cache.Append(visit, MakeKv(visit, 0, 10, 54), MakeKv(visit, 1, 10, 54));
    CHECK(cache.Offset(visit) == 64);
    CHECK(r.k.shape(1) == 64);
    CheckStream(r.k, visit, 0, 0, 64);
    CheckStream(r.v, visit, 1, 0, 64);
    CHECK(cache.NumBlocks() == 1);
    const uint64_t h = cache.PrefixHash(visit, 0);
    REQUIRE(h != 0);
    CHECK(h == HashBlock(0, MakeKv(visit, 0, 0, 64), MakeKv(visit, 1, 0, 64)));
    CHECK(pool.FindHashed(h) != nullptr);
}

TEST_CASE("append across many blocks in mixed chunks") {
    auto config = MakeConfig();
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 8 * kBlockBytes);
    KVCache cache(config, pool);
    const int visit = 0;

    const std::vector<int> chunks = {64, 100, 1, 200, 37};
    int pos = 0;
    for (int t : chunks) {
        int before = cache.Offset(visit);
        auto r = cache.Append(visit, MakeKv(visit, 0, pos, t), MakeKv(visit, 1, pos, t));
        pos += t;
        CHECK(cache.Offset(visit) == pos);
        CHECK(r.k.shape(1) == before + t);
        CheckStream(r.k, visit, 0, 0, pos);
        CheckStream(r.v, visit, 1, 0, pos);
    }

    REQUIRE(pos == 402);
    CHECK(cache.NumBlocks() == 7);
    CHECK(pool.UsedBlocks() == 7);
    for (int i = 0; i < 6; ++i) {
        CHECK(cache.PrefixHash(visit, i) != 0);
    }
    CHECK(cache.PrefixHash(visit, 6) == 0);
    for (int i = 0; i < 6; ++i) {
        for (int j = i + 1; j < 6; ++j) {
            CHECK(cache.PrefixHash(visit, i) != cache.PrefixHash(visit, j));
        }
    }
    CHECK(cache.PrefixHash(visit, -1) == 0);
    CHECK(cache.PrefixHash(visit, 7) == 0);
}

TEST_CASE("append zero tokens is a no-op") {
    auto config = MakeConfig();
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 8 * kBlockBytes);
    KVCache cache(config, pool);
    const int visit = 0;

    auto r = cache.Append(visit, MakeKv(visit, 0, 0, 0), MakeKv(visit, 1, 0, 0));
    CHECK(cache.Offset(visit) == 0);
    CHECK(r.k.shape(1) == 0);
    CHECK(cache.NumBlocks() == 0);

    cache.Append(visit, MakeKv(visit, 0, 0, 30), MakeKv(visit, 1, 0, 30));
    r = cache.Append(visit, MakeKv(visit, 0, 30, 0), MakeKv(visit, 1, 30, 0));
    CHECK(cache.Offset(visit) == 30);
    CHECK(r.k.shape(1) == 30);
    CheckStream(r.k, visit, 0, 0, 30);
}

TEST_CASE("visits are isolated from each other") {
    auto config = MakeConfig();
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 8 * kBlockBytes);
    KVCache cache(config, pool);

    cache.Append(0, MakeKv(0, 0, 0, 100), MakeKv(0, 1, 0, 100));
    cache.Append(1, MakeKv(1, 0, 0, 40), MakeKv(1, 1, 0, 40));

    CHECK(cache.Offset(0) == 100);
    CHECK(cache.Offset(1) == 40);
    CHECK(cache.NumBlocks() == 2 + 1);
    CHECK(cache.PrefixHash(0, 0) != cache.PrefixHash(1, 0));

    auto r = cache.Append(1, MakeKv(1, 0, 40, 24), MakeKv(1, 1, 40, 24));
    CHECK(cache.Offset(0) == 100);
    CHECK(r.k.shape(1) == 64);
    CheckStream(r.k, 1, 0, 0, 64);
}

TEST_CASE("conv states persist and are cleared on release") {
    auto config = MakeConfig();
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 8 * kBlockBytes);
    KVCache cache(config, pool);
    CacheView& view = cache;
    const int visit = 0;

    for (int i = 0; i < kConvStatesPerVisit; ++i) {
        CHECK(view.ConvState(visit, i).size() == 0);
    }

    mx::array& s = view.ConvState(visit, 2);
    s = mx::zeros({4, 64}, mx::float32);
    s.eval();
    float* p = s.data<float>();
    p[0] = 7.0f;
    p[255] = 9.0f;

    cache.Append(visit, MakeKv(visit, 0, 0, 10), MakeKv(visit, 1, 0, 10));

    mx::array& again = view.ConvState(visit, 2);
    REQUIRE(again.shape(0) == 4);
    REQUIRE(again.shape(1) == 64);
    again.eval();
    const float* q = again.data<float>();
    CHECK(q[0] == 7.0f);
    CHECK(q[255] == 9.0f);

    mx::array& other = view.ConvState(visit, 0);
    CHECK(other.size() == 0);

    cache.Release();
    CHECK(cache.ConvState(visit, 2).size() == 0);
}

TEST_CASE("sliding visit releases oldest blocks beyond window") {
    auto config = MakeConfig();
    const int visit = FirstSlidingVisit(config);
    REQUIRE(visit >= 0);
    REQUIRE(config.sliding_window_size == 1024);

    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 64 * kBlockBytes);
    const size_t free_start = pool.FreeBlocks();
    KVCache cache(config, pool);

    cache.Append(visit, MakeKv(visit, 0, 0, 1024), MakeKv(visit, 1, 0, 1024));
    CHECK(cache.Offset(visit) == 1024);
    CHECK(pool.UsedBlocks() == 16);

    auto r = cache.Append(visit, MakeKv(visit, 0, 1024, 23), MakeKv(visit, 1, 1024, 23));
    CHECK(pool.UsedBlocks() == 17);
    CHECK(r.k.shape(1) == 1047);
    cache.Append(visit, MakeKv(visit, 0, 1047, 41), MakeKv(visit, 1, 1047, 41));
    CHECK(cache.Offset(visit) == 1024);
    CHECK(pool.UsedBlocks() == 16);

    auto r2 = cache.Append(visit, MakeKv(visit, 0, 1088, 1), MakeKv(visit, 1, 1088, 1));
    CHECK(cache.Offset(visit) == 1025);
    CHECK(pool.UsedBlocks() == 17);
    CHECK(pool.FreeBlocks() == free_start - 17);
    CHECK(r2.k.shape(1) == 1025);
    CheckStream(r2.k, visit, 0, 64, 1025);
    CheckStream(r2.v, visit, 1, 64, 1025);
    CHECK(cache.PrefixHash(visit, 0) != 0);
}

TEST_CASE("sliding visit holds until window plus one block of slack") {
    auto config = MakeConfig();
    const int visit = FirstSlidingVisit(config);
    REQUIRE(visit >= 0);

    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 64 * kBlockBytes);
    KVCache cache(config, pool);

    cache.Append(visit, MakeKv(visit, 0, 0, 1087), MakeKv(visit, 1, 0, 1087));
    CHECK(cache.Offset(visit) == 1087);
    CHECK(pool.UsedBlocks() == 17);

    cache.Append(visit, MakeKv(visit, 0, 1087, 1), MakeKv(visit, 1, 1087, 1));
    CHECK(cache.Offset(visit) == 1024);
    CHECK(pool.UsedBlocks() == 16);
}

TEST_CASE("global visit never releases blocks") {
    auto config = MakeConfig();
    const int visit = FirstGlobalVisit(config);
    REQUIRE(visit >= 0);

    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 64 * kBlockBytes);
    const size_t free_start = pool.FreeBlocks();
    KVCache cache(config, pool);

    cache.Append(visit, MakeKv(visit, 0, 0, 2048), MakeKv(visit, 1, 0, 2048));
    CHECK(cache.Offset(visit) == 2048);
    CHECK(pool.UsedBlocks() == 32);
    CHECK(pool.FreeBlocks() == free_start - 32);

    auto r = cache.Append(visit, MakeKv(visit, 0, 2048, 1), MakeKv(visit, 1, 2048, 1));
    CHECK(cache.Offset(visit) == 2049);
    CHECK(r.k.shape(1) == 2049);
    CheckStream(r.k, visit, 0, 0, 2049);
}

TEST_CASE("preemption release frees everything") {
    auto config = MakeConfig();
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 64 * kBlockBytes);
    const size_t free_start = pool.FreeBlocks();
    KVCache cache(config, pool);

    const int sv = FirstSlidingVisit(config);
    const int gv = FirstGlobalVisit(config);
    cache.Append(0, MakeKv(0, 0, 0, 100), MakeKv(0, 1, 0, 100));
    cache.Append(sv, MakeKv(sv, 0, 0, 200), MakeKv(sv, 1, 0, 200));
    cache.Append(gv, MakeKv(gv, 0, 0, 64), MakeKv(gv, 1, 0, 64));
    cache.ConvState(0, 0) = mx::zeros({4, 8}, mx::float32);
    REQUIRE(cache.NumBlocks() > 0);
    REQUIRE(pool.FreeBlocks() < free_start);

    cache.Release();

    CHECK(cache.NumBlocks() == 0);
    CHECK(pool.FreeBlocks() == free_start);
    CHECK(pool.UsedBlocks() == 0);
    CHECK(cache.Offset(0) == 0);
    CHECK(cache.Offset(sv) == 0);
    CHECK(cache.Offset(gv) == 0);
    CHECK(cache.PrefixHash(0, 0) == 0);
    CHECK(cache.ConvState(0, 0).size() == 0);
    CHECK(pool.FindHashed(cache.PrefixHash(0, 0)) == nullptr);

    auto r = cache.Append(0, MakeKv(0, 0, 0, 10), MakeKv(0, 1, 0, 10));
    CHECK(r.k.shape(1) == 10);
    CheckStream(r.k, 0, 0, 0, 10);
}

TEST_CASE("shared prefix blocks survive session release via retain") {
    auto config = MakeConfig();
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 16 * kBlockBytes);
    KVCache session_a(config, pool);

    session_a.Append(0, MakeKv(0, 0, 0, 128), MakeKv(0, 1, 0, 128));
    const uint64_t h0 = session_a.PrefixHash(0, 0);
    const uint64_t h1 = session_a.PrefixHash(0, 1);
    REQUIRE(h0 != 0);
    REQUIRE(h1 != 0);

    Block* shared = pool.FindHashed(h1);
    REQUIRE(shared != nullptr);
    pool.Retain(shared);

    session_a.Release();
    CHECK(pool.FreeBlocks() == 15);
    CHECK(pool.UsedBlocks() == 1);
    CHECK(pool.FindHashed(h0) == nullptr);
    CHECK(pool.FindHashed(h1) == shared);

    pool.Release(shared);
    CHECK(pool.FreeBlocks() == 16);
    CHECK(pool.FindHashed(h1) == nullptr);
}

TEST_CASE("pool exhaustion throws") {
    auto config = MakeConfig();
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 2 * kBlockBytes);
    KVCache cache(config, pool);
    const int visit = 0;

    cache.Append(visit, MakeKv(visit, 0, 0, 128), MakeKv(visit, 1, 0, 128));
    CHECK(pool.UsedBlocks() == 2);
    CHECK_THROWS_AS(
        cache.Append(visit, MakeKv(visit, 0, 128, 1), MakeKv(visit, 1, 128, 1)),
        std::runtime_error);

    cache.Release();
    CHECK(pool.FreeBlocks() == 2);
    auto r = cache.Append(visit, MakeKv(visit, 0, 0, 10), MakeKv(visit, 1, 0, 10));
    CheckStream(r.k, visit, 0, 0, 10);
}

TEST_CASE("cache works through the CacheView interface") {
    auto config = MakeConfig();
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 8 * kBlockBytes);
    KVCache cache(config, pool);
    CacheView& view = cache;

    auto r = view.Append(0, MakeKv(0, 0, 0, 65), MakeKv(0, 1, 0, 65));
    CHECK(view.Offset(0) == 65);
    CHECK(r.k.shape(1) == 65);
    CheckStream(r.k, 0, 0, 0, 65);
    view.ConvState(0, 1) = mx::zeros({2, 2}, mx::float32);
    CHECK(view.ConvState(0, 1).shape(0) == 2);
}

TEST_CASE("every visit of the looped model has its own stream") {
    auto config = MakeConfig();
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 64 * kBlockBytes);
    KVCache cache(config, pool);

    const int num_visits = config.NumVisits();
    REQUIRE(num_visits == static_cast<int>(config.LayerIndices().size()));

    for (int v = 0; v < num_visits; ++v) {
        auto r = cache.Append(v, MakeKv(v, 0, 0, 1), MakeKv(v, 1, 0, 1));
        CHECK(cache.Offset(v) == 1);
        CheckStream(r.k, v, 0, 0, 1);
    }
    CHECK(cache.NumBlocks() == static_cast<size_t>(num_visits));
    CHECK(pool.UsedBlocks() == static_cast<size_t>(num_visits));

    for (int v = 0; v < num_visits; ++v) {
        auto r = cache.Append(v, MakeKv(v, 0, 1, 1), MakeKv(v, 1, 1, 1));
        CHECK(cache.Offset(v) == 2);
        CHECK(r.k.shape(1) == 2);
        CheckStream(r.k, v, 0, 0, 2);
    }
    CHECK(cache.NumBlocks() == static_cast<size_t>(num_visits));
}

TEST_CASE("two sessions on one pool do not collide") {
    auto config = MakeConfig();
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 8 * kBlockBytes);
    KVCache a(config, pool);
    KVCache b(config, pool);

    a.Append(0, MakeKv(0, 0, 0, 70), MakeKv(0, 1, 0, 70));
    b.Append(0, MakeKv(0, 0, 0, 20), MakeKv(0, 1, 0, 20));

    CHECK(a.Offset(0) == 70);
    CHECK(b.Offset(0) == 20);
    CHECK(a.NumBlocks() == 2);
    CHECK(b.NumBlocks() == 1);
    CHECK(pool.UsedBlocks() == 3);

    auto ra = a.Append(0, MakeKv(0, 0, 70, 1), MakeKv(0, 1, 70, 1));
    CheckStream(ra.k, 0, 0, 0, 71);
    CHECK(b.Offset(0) == 20);

    a.Release();
    CHECK(b.Offset(0) == 20);
    CHECK(pool.UsedBlocks() == 1);
}

}  // TEST_SUITE
