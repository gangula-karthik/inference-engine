// Batch-parity and throughput probe. Two identical sets of B sessions are
// prefilled with the same prompts; set A then decodes one sequence at a time,
// set B in one packed ForwardBatch step per token. Reports the largest logit
// difference between the two and the per-step times.
//
//   batch_probe MODEL_DIR [BATCH] [STEPS] [PROMPT_LEN]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "cache/block_pool.h"
#include "cache/kv_cache.h"
#include "core/model_config.h"
#include "model/model.h"

namespace {

double Seconds(std::chrono::steady_clock::time_point a) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
}

float MaxAbsDiff(const mx::array& a, const mx::array& b) {
    return mx::max(mx::abs(mx::subtract(mx::astype(a, mx::float32),
                                        mx::astype(b, mx::float32))))
        .item<float>();
}

}  // namespace

int main(int argc, char** argv) {
    const std::string model_dir = argc > 1 ? argv[1] : "models/Inkling-2-Mini-MLX-4bit";
    const int batch = argc > 2 ? std::max(1, std::atoi(argv[2])) : 4;
    const int steps = argc > 3 ? std::max(1, std::atoi(argv[3])) : 8;
    const int prompt_len = argc > 4 ? std::max(1, std::atoi(argv[4])) : 20;

    auto config = ModelConfig::Load(model_dir + "/config.json");
    InklingModel model(config, Weights::Load(model_dir));
    int global_visits = 0;
    for (int l : config.LayerIndices())
        if (!config.LayerIsSliding(l)) ++global_visits;
    BlockPool pool(config.num_key_value_heads, config.head_dim, 64, global_visits,
                   12ull << 30);

    std::vector<std::unique_ptr<KVCache>> solo, packed;
    std::vector<TokenId> next(batch);
    for (int i = 0; i < batch; ++i) {
        // Distinct prompts of different lengths (ids from the ordinary vocab).
        std::vector<TokenId> prompt;
        for (int t = 0; t < prompt_len + 7 * i; ++t) prompt.push_back(TokenId(1000 + 37 * i + 11 * t));
        solo.push_back(std::make_unique<KVCache>(config, pool));
        packed.push_back(std::make_unique<KVCache>(config, pool));
        mx::array a = model.Forward(prompt, *solo.back());
        mx::array b = model.Forward(prompt, *packed.back());
        next[i] = mx::argmax(a).item<TokenId>();
        std::printf("seq %d: prompt %zu tokens, prefill diff %.4f\n", i, prompt.size(),
                    MaxAbsDiff(a, b));
    }

    float worst = 0.0f;
    double solo_s = 0.0, packed_s = 0.0;
    for (int step = 0; step < steps; ++step) {
        std::vector<std::vector<TokenId>> tokens(batch);
        for (int i = 0; i < batch; ++i) tokens[i] = {next[i]};
        // Step 1 mixes a 16-token prefill chunk into the batch for sequence 0.
        if (step == 1)
            for (int t = 0; t < 15; ++t) tokens[0].push_back(TokenId(5000 + t));

        auto t0 = std::chrono::steady_clock::now();
        std::vector<mx::array> a;
        for (int i = 0; i < batch; ++i) {
            a.push_back(model.Forward(tokens[i], *solo[i]));
            mx::eval(a.back());
        }
        solo_s += Seconds(t0);

        std::vector<SequenceInput> inputs;
        for (int i = 0; i < batch; ++i) inputs.push_back({&tokens[i], packed[i].get()});
        t0 = std::chrono::steady_clock::now();
        std::vector<mx::array> b = model.ForwardBatch(inputs);
        mx::eval(b);
        double step_s = Seconds(t0);
        packed_s += step_s;

        float step_worst = 0.0f;
        int flips = 0;
        for (int i = 0; i < batch; ++i) {
            step_worst = std::max(step_worst, MaxAbsDiff(a[i], b[i]));
            TokenId ta = mx::argmax(a[i]).item<TokenId>();
            if (ta != mx::argmax(b[i]).item<TokenId>()) ++flips;
            next[i] = ta;  // both sets continue with set A's tokens
        }
        worst = std::max(worst, step_worst);
        std::printf("step %d: packed %.3f s, max|dlogit| %.4f, argmax flips %d\n",
                    step, step_s, step_worst, flips);
    }
    std::printf("batch %d, %d steps: one-at-a-time %.3f s/step, packed %.3f s/step "
                "(%.2fx); worst max|dlogit| %.4f\n",
                batch, steps, solo_s / steps, packed_s / steps,
                packed_s > 0 ? solo_s / packed_s : 0.0, worst);
    return 0;
}
