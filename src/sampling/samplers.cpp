#include "sampling/sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

namespace {

constexpr float kMaxLogit = 1e30f;

std::vector<float> ToFloat32(const mx::array& logits) {
    mx::array x = mx::astype(logits, mx::float32);
    mx::eval(x);
    const float* p = x.data<float>();
    return std::vector<float>(p, p + x.size());
}

TokenId Argmax(const std::vector<float>& v) {
    TokenId best = 0;
    for (size_t i = 1; i < v.size(); ++i)
        if (v[i] > v[best]) best = static_cast<TokenId>(i);
    return best;
}

class GreedySampler : public ISampler {
public:
    TokenId Sample(const mx::array& logits) override {
        return Argmax(ToFloat32(logits));
    }
};

class StochasticSampler : public ISampler {
public:
    StochasticSampler(const SamplingParams& params, std::optional<uint32_t> seed)
        : params_(params), rng_(seed.value_or(std::random_device{}())) {}

    TokenId Sample(const mx::array& logits) override {
        std::vector<float> v = ToFloat32(logits);
        if (v.empty()) return -1;
        if (params_.top_k == 1) return Argmax(v);

        for (float& x : v) {
            x /= params_.temperature;
            x = std::min(kMaxLogit, std::max(-kMaxLogit, x));
        }

        std::vector<int> order(v.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&v](int a, int b) { return v[a] > v[b]; });
        if (params_.top_k > 0 && static_cast<size_t>(params_.top_k) < order.size())
            order.resize(static_cast<size_t>(params_.top_k));

        float max_logit = v[order.front()];
        std::vector<double> probs(order.size());
        double z = 0.0;
        for (size_t i = 0; i < order.size(); ++i) {
            probs[i] = std::exp(static_cast<double>(v[order[i]] - max_logit));
            z += probs[i];
        }
        for (double& p : probs) p /= z;

        if (params_.top_p < 1.0f) {
            double cum = 0.0;
            size_t keep = 0;
            while (keep < order.size()) {
                cum += probs[keep];
                ++keep;
                if (cum >= params_.top_p) break;
            }
            order.resize(keep);
            probs.resize(keep);
        }

        double total = 0.0;
        for (double p : probs) total += p;
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        double r = uni(rng_) * total;
        double acc = 0.0;
        for (size_t i = 0; i + 1 < order.size(); ++i) {
            acc += probs[i];
            if (r < acc) return static_cast<TokenId>(order[i]);
        }
        return static_cast<TokenId>(order.back());
    }

private:
    SamplingParams params_;
    std::mt19937 rng_;
};

}  // namespace

std::unique_ptr<ISampler> MakeSampler(const SamplingParams& params,
                                      std::optional<uint32_t> seed) {
    if (params.temperature <= 0.0f) return std::make_unique<GreedySampler>();
    return std::make_unique<StochasticSampler>(params, seed);
}
