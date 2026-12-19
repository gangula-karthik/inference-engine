// Chunked-prefill parity probe: prefills a token-id file in fixed-size chunks
// (the engine's scheduler uses 128) and writes the last position's logits as
// raw float32, for comparison against tests/oracle/probe_window.py.
//
//   parity_probe MODEL_DIR IDS_FILE CHUNK OUT.f32 [SPLIT DECODE]
//
// With SPLIT and DECODE: prefill ids[0:SPLIT], checkpoint, greedily decode
// DECODE tokens, roll back, then prefill ids[SPLIT:]. DECODE 0 is the control
// with identical chunking; matching logits mean rollback restores the cache
// exactly.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "cache/block_pool.h"
#include "cache/kv_cache.h"
#include "core/model_config.h"
#include "model/model.h"

int main(int argc, char** argv) {
    if (argc != 5 && argc != 7) {
        std::fprintf(stderr,
                     "usage: parity_probe MODEL_DIR IDS_FILE CHUNK OUT.f32 [SPLIT DECODE]\n");
        return 2;
    }
    const std::string model_dir = argv[1];
    const int chunk = std::max(1, std::atoi(argv[3]));

    std::vector<TokenId> ids;
    {
        std::ifstream in(argv[2]);
        TokenId id;
        while (in >> id) ids.push_back(id);
    }
    if (ids.empty()) {
        std::fprintf(stderr, "no token ids in %s\n", argv[2]);
        return 1;
    }

    auto config = ModelConfig::Load(model_dir + "/config.json");
    InklingModel model(config, Weights::Load(model_dir));
    int global_visits = 0;
    for (int l : config.LayerIndices())
        if (!config.LayerIsSliding(l)) ++global_visits;
    BlockPool pool(config.num_key_value_heads, config.head_dim, 64, global_visits,
                   12ull << 30);
    KVCache cache(config, pool);

    mx::array logits = mx::array(0.0f);
    auto prefill = [&](size_t from, size_t to) {
        for (size_t start = from; start < to; start += size_t(chunk)) {
            const size_t end = std::min(to, start + size_t(chunk));
            logits = model.Forward(
                std::vector<TokenId>(ids.begin() + start, ids.begin() + end), cache);
            mx::eval(logits);
            cache.Eval();
        }
    };
    if (argc == 7) {
        const size_t split = std::min(ids.size() - 1, size_t(std::atol(argv[5])));
        const int decode = std::atoi(argv[6]);
        prefill(0, split);
        cache.Checkpoint();
        TokenId next = mx::argmax(logits).item<TokenId>();
        for (int i = 0; i < decode; ++i) {
            logits = model.Forward({next}, cache);
            next = mx::argmax(logits).item<TokenId>();
        }
        if (!cache.Rollback()) {
            std::fprintf(stderr, "rollback failed\n");
            return 1;
        }
        prefill(split, ids.size());
    } else {
        prefill(0, ids.size());
    }
    mx::array flat = mx::reshape(mx::astype(logits, mx::float32), {-1});
    mx::eval(flat);
    std::ofstream out(argv[4], std::ios::binary);
    out.write(reinterpret_cast<const char*>(flat.data<float>()),
              std::streamsize(flat.size() * sizeof(float)));
    std::printf("tokens=%zu chunk=%d argmax=%d\n", ids.size(), chunk,
                mx::argmax(flat).item<int>());
    return 0;
}
