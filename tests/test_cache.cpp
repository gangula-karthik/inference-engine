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

// Views are (1, n_kv, tokens + 1, head_dim): the expected history followed by
// the all-zero attention sink row.
void CheckView(const mx::array& a, int visit, int part, int start_pos, int tokens) {
    INFO("visit=" << visit << " part=" << part << " start=" << start_pos
                 << " tokens=" << tokens << " shape=" << a.shape(0) << "," << a.shape(1)
                 << "," << a.shape(2) << "," << a.shape(3));
    REQUIRE(a.shape(0) == 1);
    REQUIRE(a.shape(1) == kNkv);
    REQUIRE(a.shape(2) == tokens + 1);
    REQUIRE(a.shape(3) == kHeadDim);
    auto got = ToFloats(a);
    REQUIRE(got.size() == static_cast<size_t>(kNkv) * (tokens + 1) * kHeadDim);
    size_t i = 0;
    for (int h = 0; h < kNkv; ++h) {
        for (int t = 0; t <= tokens; ++t) {
            for (int d = 0; d < kHeadDim; ++d) {
                float want = t < tokens ? ValueAt(visit, part, h, start_pos + t, d) : 0.0f;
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

TEST_CASE("block pool ignores double release and foreign ids") {
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 2 * kBlockBytes);
    int a = pool.Acquire();
    pool.Release(a);
    pool.Release(a);
    pool.Release(-1);
    pool.Release(99);
    REQUIRE(pool.FreeBlocks() == 2);
    REQUIRE(pool.UsedBlocks() == 0);
}

// A chunk of L queries sees min(total, window - 1) earlier keys plus its own L
// keys (mlx-lm RotatingKVCache semantics), so every query has a full window.
TEST_CASE("sliding visit gives every query in a chunk a full window") {
    ModelConfig config = MakeConfig(kWindow);  // window 4, ring capacity 8
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 8 * kBlockBytes);
    KVCache cache(config, pool);

    auto r = AppendChunk(cache, 0, 0, 3);
    CheckView(r.k, 0, 0, 0, 3);
    CheckView(r.v, 0, 1, 0, 3);
    REQUIRE(cache.Offset(0) == 3);

    r = AppendChunk(cache, 0, 3, 2);
    CheckView(r.k, 0, 0, 0, 5);
    REQUIRE(cache.Offset(0) == 5);

    // Compaction keeps window - 1 keys.
    r = AppendChunk(cache, 0, 5, 4);
    CheckView(r.k, 0, 0, 2, 7);
    CheckView(r.v, 0, 1, 2, 7);
    REQUIRE(cache.Offset(0) == 9);

    // Single-token decode sees exactly the window.
    const int starts[] = {6, 7, 8};
    for (int i = 0; i < 3; ++i) {
        r = AppendChunk(cache, 0, 9 + i, 1);
        REQUIRE(cache.Offset(0) == 10 + i);
        CheckView(r.k, 0, 0, starts[i], 4);
    }
    CheckView(r.v, 0, 1, 8, 4);

    // Chunks too long for the ring take the direct path.
    r = AppendChunk(cache, 0, 12, 20);
    REQUIRE(cache.Offset(0) == 32);
    CheckView(r.k, 0, 0, 9, 23);
    CheckView(r.v, 0, 1, 9, 23);

    r = AppendChunk(cache, 0, 32, 8);
    REQUIRE(cache.Offset(0) == 40);
    CheckView(r.k, 0, 0, 29, 11);

    // The ring resumes cleanly after the direct path.
    r = AppendChunk(cache, 0, 40, 1);
    CheckView(r.k, 0, 0, 37, 4);
    r = AppendChunk(cache, 0, 41, 5);
    CheckView(r.k, 0, 0, 38, 8);
    CheckView(r.v, 0, 1, 38, 8);
    REQUIRE(cache.Offset(0) == 46);
}

TEST_CASE("global visit accumulates unbounded history") {
    ModelConfig config = MakeConfig(kWindow);
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 64 * kBlockBytes);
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
        CheckView(r.k, v, 0, 0, 5);
        CheckView(r.v, v, 1, 0, 5);
        r = AppendChunk(cache, v, 5, 2);
        int start = v == kGlobalVisit ? 0 : 5 - (kWindow - 1);
        CheckView(r.k, v, 0, start, 7 - start);
        CheckView(r.v, v, 1, start, 7 - start);
        REQUIRE(cache.Offset(v) == 7);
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
    REQUIRE(cache.SlabBlocks() == 1);
    REQUIRE(cache.NumBlocks() == ring_blocks + 1);
    REQUIRE(pool.UsedBlocks() == ring_blocks + 1);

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
    CheckView(r.k, 3, 0, 0, 7);
    r = AppendChunk(cache, 3, 7, 1);
    CheckView(r.k, 3, 0, 4, 4);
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

TEST_CASE("global slab is charged one block per block of capacity") {
    ModelConfig config = MakeConfig(kWindow);
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 64 * kBlockBytes);
    KVCache cache(config, pool);
    const size_t ring = cache.RingBlocks();

    AppendChunk(cache, kGlobalVisit, 0, 1);
    REQUIRE(cache.SlabBlocks() == 1);
    AppendChunk(cache, kGlobalVisit, 1, kBlockTokens - 1);
    REQUIRE(cache.SlabBlocks() == 1);
    AppendChunk(cache, kGlobalVisit, kBlockTokens, 1);
    REQUIRE(cache.SlabBlocks() == 2);
    auto r = AppendChunk(cache, kGlobalVisit, kBlockTokens + 1, 128);
    REQUIRE(cache.SlabBlocks() == 4);  // 193 tokens -> 256 positions
    REQUIRE(pool.UsedBlocks() == ring + 4);
    CheckView(r.k, kGlobalVisit, 0, 0, kBlockTokens + 129);
    CheckView(r.v, kGlobalVisit, 1, 0, kBlockTokens + 129);

    cache.Release();
    REQUIRE(cache.SlabBlocks() == 0);
    REQUIRE(pool.UsedBlocks() == 0);
}

TEST_CASE("slab growth failure surfaces pool exhaustion and keeps history") {
    ModelConfig config = MakeConfig(kWindow);
    size_t ring = 0;
    {
        BlockPool probe(kNkv, kHeadDim, kBlockTokens, 1, 8 * kBlockBytes);
        ring = KVCache(config, probe).RingBlocks();
    }
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, (ring + 1) * kBlockBytes);
    KVCache cache(config, pool);

    AppendChunk(cache, kGlobalVisit, 0, kBlockTokens);
    REQUIRE(pool.FreeBlocks() == 0);
    REQUIRE_THROWS_AS(AppendChunk(cache, kGlobalVisit, kBlockTokens, 1),
                      std::runtime_error);
    REQUIRE(cache.SlabBlocks() == 1);
    REQUIRE(cache.Offset(kGlobalVisit) == kBlockTokens);

    cache.Release();
    REQUIRE(pool.UsedBlocks() == 0);
    REQUIRE(pool.FreeBlocks() == ring + 1);
}

TEST_CASE("rollback restores the checkpointed history and zero sink rows") {
    ModelConfig config = MakeConfig(kWindow);  // window 4, ring capacity 8
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 64 * kBlockBytes);
    KVCache cache(config, pool);
    for (int v = 0; v < kNumLayers; ++v) AppendChunk(cache, v, 0, 6);
    cache.Checkpoint();
    REQUIRE(cache.CheckpointTokens() == 6);

    // Generate 3 tokens: fits in the ring without compaction.
    for (int t = 6; t < 9; ++t)
        for (int v = 0; v < kNumLayers; ++v) AppendChunk(cache, v, t, 1);
    REQUIRE(cache.CheckpointTokens() == 6);
    REQUIRE(cache.Rollback());
    REQUIRE(cache.Offset(0) == 6);
    REQUIRE(cache.Offset(kGlobalVisit) == 6);

    // New tokens continue from position 6 with the original history intact.
    auto r = AppendChunk(cache, 0, 6, 1);
    CheckView(r.k, 0, 0, 3, 4);
    r = AppendChunk(cache, kGlobalVisit, 6, 2);
    CheckView(r.k, kGlobalVisit, 0, 0, 8);
    CheckView(r.v, kGlobalVisit, 1, 0, 8);
}

TEST_CASE("a ring compaction after the checkpoint invalidates it") {
    ModelConfig config = MakeConfig(kWindow);
    BlockPool pool(kNkv, kHeadDim, kBlockTokens, 1, 64 * kBlockBytes);
    KVCache cache(config, pool);
    AppendChunk(cache, 0, 0, 2);
    cache.Checkpoint();
    REQUIRE(cache.CheckpointTokens() == 2);
    // 8 - 2 = 6 free rows; the seventh generated token compacts the ring.
    for (int t = 2; t < 8; ++t) AppendChunk(cache, 0, t, 1);
    REQUIRE(cache.CheckpointTokens() == 2);
    AppendChunk(cache, 0, 8, 1);
    REQUIRE(cache.CheckpointTokens() == 0);
    REQUIRE_FALSE(cache.Rollback());
    cache.Release();
    REQUIRE(pool.UsedBlocks() == 0);
}
