#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "cache/block_pool.h"
#include "cache/kv_cache.h"
#include "core/model_config.h"
#include "mlx/backend/metal/allocator.h"
#include "model/model.h"

namespace mx = mlx::core;

namespace {

double Secs(std::chrono::steady_clock::time_point a,
           std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

std::vector<TokenId> ReadIds(const std::string& path) {
    std::ifstream in(path);
    std::vector<TokenId> ids;
    TokenId id;
    while (in >> id) ids.push_back(id);
    return ids;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir = argc > 1 ? argv[1] : "models/Inkling-2-Mini-MLX-4bit";
    int decode_steps = argc > 2 ? std::atoi(argv[2]) : 20;

    auto t_load0 = std::chrono::steady_clock::now();
    auto config = ModelConfig::Load(model_dir + "/config.json");
    auto weights = Weights::Load(model_dir);
    auto model = std::make_unique<InklingModel>(config, std::move(weights));
    auto t_load1 = std::chrono::steady_clock::now();
    std::printf("weights load: %.2f s\n", Secs(t_load0, t_load1));

    size_t block_bytes = 2 * config.num_key_value_heads * config.head_dim * 64 * 2;
    size_t total_blocks = (12ull << 30) / block_bytes;
    BlockPool pool(config.num_key_value_heads, config.head_dim, 64,
                   total_blocks * block_bytes);
    KVCache cache(config, pool);

    auto& alloc = mlx::core::metal::allocator();
    auto report = [&](const char* phase) {
        std::printf(
            "%-14s active=%6.2f GB cache=%6.2f GB peak=%6.2f GB limit=%6.2f GB over=%d\n",
            phase, alloc.get_active_memory() / 1e9, alloc.get_cache_memory() / 1e9,
            alloc.get_peak_memory() / 1e9, alloc.get_memory_limit() / 1e9,
            alloc.over_memory_limit());
        std::fflush(stdout);
    };

    std::vector<TokenId> ids = ReadIds("tests/oracle/golden_ids.txt");
    if (ids.empty()) {
        std::fprintf(stderr, "run from repo root: tests/oracle/golden_ids.txt missing\n");
        return 1;
    }

    report("after load");
    auto t0 = std::chrono::steady_clock::now();
    mx::array logits = model->Forward(ids, cache);
    mx::eval(logits);
    auto t1 = std::chrono::steady_clock::now();
    report("after prefill");
    std::printf("prefill: %zu tokens in %.2f s\n", ids.size(), Secs(t0, t1));

    TokenId next = mx::argmax(logits).item<TokenId>();
    double decode_total = 0;
    for (int step = 0; step < decode_steps && next != 200006; ++step) {
        auto s0 = std::chrono::steady_clock::now();
        logits = model->Forward({next}, cache);
        mx::eval(logits);
        auto s1 = std::chrono::steady_clock::now();
        double dt = Secs(s0, s1);
        decode_total += dt;
        next = mx::argmax(logits).item<TokenId>();
        std::printf("step %2d: %6.3f s token=%d", step, dt, next);
        std::printf("  [active=%.2f GB cache=%.2f GB peak=%.2f GB over=%d]\n",
                    alloc.get_active_memory() / 1e9, alloc.get_cache_memory() / 1e9,
                    alloc.get_peak_memory() / 1e9, alloc.over_memory_limit());
        std::fflush(stdout);
    }
    std::printf("decode: %d steps in %.2f s\n", decode_steps, decode_total);
    if (decode_steps > 0)
        std::printf("throughput: %.2f tok/s\n", decode_steps / decode_total);
    return 0;
}
