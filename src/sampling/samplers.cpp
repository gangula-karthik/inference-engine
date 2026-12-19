#include "sampling/sampler.h"

#include <random>
#include <vector>

namespace {

constexpr float kMaxLogit = 1e30f;

// Sampling runs on the GPU; only the chosen token id (4 bytes) is read back,
// instead of copying the 201K-entry logit vector to the host and sorting it.
TokenId Argmax(const mx::array& logits) {
    return mx::argmax(mx::astype(logits, mx::float32)).item<TokenId>();
}

class GreedySampler : public ISampler {
public:
    TokenId Sample(const mx::array& logits) override { return Argmax(logits); }
};

class StochasticSampler : public ISampler {
public:
    StochasticSampler(const SamplingParams& params, std::optional<uint32_t> seed)
        : params_(params), rng_(seed.value_or(std::random_device{}())) {}

    TokenId Sample(const mx::array& logits) override {
        if (logits.size() == 0) return -1;
        if (params_.top_k == 1) return Argmax(logits);

        mx::array x = mx::clip(
            mx::divide(mx::reshape(mx::astype(logits, mx::float32), {-1}),
                       mx::array(params_.temperature, mx::float32)),
            mx::array(-kMaxLogit, mx::float32), mx::array(kMaxLogit, mx::float32));

        // Descending order; ties keep the lower index first.
        mx::array order = mx::argsort(mx::negative(x));
        const int vocab = x.size();
        int keep = vocab;
        if (params_.top_k > 0 && params_.top_k < vocab) keep = params_.top_k;
        order = mx::slice(order, {0}, {keep});
        mx::array probs = mx::softmax(mx::take(x, order, 0), std::vector<int>{-1});

        if (params_.top_p < 1.0f) {
            // Keep the smallest prefix whose mass reaches top_p (always >= 1).
            mx::array before = mx::subtract(mx::cumsum(probs, 0), probs);
            mx::array in_nucleus = mx::logical_or(
                mx::less(before, mx::array(params_.top_p, mx::float32)),
                mx::equal(mx::arange(keep), mx::array(0)));
            probs = mx::where(in_nucleus, probs, mx::zeros_like(probs));
        }

        // Inverse-CDF draw with a host RNG so seeded runs are reproducible.
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        mx::array cdf = mx::cumsum(probs, 0);
        mx::array target = mx::multiply(mx::array(uni(rng_), mx::float32),
                                        mx::slice(cdf, {keep - 1}, {keep}));
        mx::array kept = mx::sum(mx::greater(probs, mx::array(0.0f, mx::float32)));
        mx::array pos = mx::minimum(
            mx::sum(mx::less_equal(cdf, target)),
            mx::subtract(kept, mx::array(1, mx::int32)));
        return mx::take(order, pos, 0).item<TokenId>();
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
