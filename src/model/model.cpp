#include "model/model.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "model/attention.h"
#include "model/linear.h"
#include "model/moe.h"
#include "model/ops.h"
#include "model/sconv.h"

namespace {

const char* kModelPrefix = "language_model.model.";

}  // namespace

namespace fwd {

mx::array AttentionResidual(const std::vector<mx::array>& states,
                            const mx::array& query, bool normalize_values) {
    mx::array st = mx::astype(mx::stack(states, -2), mx::float32);
    mx::array keys = RmsNormNoGamma(st, 1e-6);
    const int width = static_cast<int>(st.shape(-1));
    mx::array q = query.ndim() == 1 ? mx::reshape(query, mx::Shape{1, -1})
                                    : query;
    mx::array scores = mx::matmul(keys, mx::transpose(q, {1, 0}));
    scores = mx::multiply(
        scores,
        mx::array(static_cast<float>(
                      std::pow(static_cast<double>(width), -0.5)),
                  mx::float32));
    mx::array weights =
        mx::transpose(mx::softmax(scores, std::vector<int>{-2}), {0, 1, 3, 2});
    return mx::matmul(weights, normalize_values ? keys : st);
}

}  // namespace fwd

InklingModel::InklingModel(const ModelConfig& config, Weights weights)
    : config_(config),
      weights_(std::move(weights)),
      captured_pre_norm_(mx::array(0.0f)) {
    attn_layers_.reserve(config_.num_layers);
    moe_layers_.reserve(config_.num_layers);
    for (int i = 0; i < config_.num_layers; ++i) {
        attn_layers_.push_back(std::make_unique<Attention>(config_, weights_, i));
        moe_layers_.push_back(std::make_unique<SparseMoE>(config_, weights_, i));
    }
}

InklingModel::~InklingModel() = default;

mx::array InklingModel::MessageController_(const std::string& prefix,
                                           const mx::array& x,
                                           const mx::array& message) const {
    const mx::array& down = weights_.Get(prefix + "down_weight");
    const mx::array& forget_w = weights_.Get(prefix + "forget_weight");
    const mx::array& gain_w = weights_.Get(prefix + "gain_weight");
    const double eps = config_.rms_norm_eps;
    mx::array pair = mx::concatenate(
        {fwd::RmsNormNoGamma(x, eps), fwd::RmsNormNoGamma(message, eps)}, -1);
    mx::array hidden = mx::astype(
        mx::matmul(mx::astype(pair, down.dtype()), mx::transpose(down, {1, 0})),
        mx::float32);
    // (1 - tanh(f)) * x + tanh(g) * message, fused by compile.
    static auto update = mx::compile([](const std::vector<mx::array>& in) {
        mx::array forget = mx::tanh(in[0]);
        mx::array gain = mx::tanh(in[1]);
        return std::vector<mx::array>{mx::add(
            mx::multiply(mx::subtract(mx::array(1.0f, mx::float32), forget), in[2]),
            mx::multiply(gain, in[3]))};
    });
    return update({mx::matmul(hidden, mx::transpose(forget_w, {1, 0})),
                   mx::matmul(hidden, mx::transpose(gain_w, {1, 0})), x, message})[0];
}

mx::array InklingModel::DecoderLayer_(int layer_idx, int visit,
                                      const mx::array& x,
                                      std::vector<mx::array>& blocks,
                                      const std::vector<Segment>& segs,
                                      const mx::array* messages) const {
    const std::string base =
        std::string(kModelPrefix) + "layers." + std::to_string(layer_idx) + ".";
    const bool is_sliding = config_.LayerIsSliding(layer_idx);
    const bool is_boundary =
        layer_idx % config_.n_layers_per_attn_res_block == 0;
    const int nq = is_sliding ? 1 : 3;
    const double eps = config_.rms_norm_eps;
    const mx::Dtype dtype = x.dtype();

    mx::array mixed = mx::expand_dims(x, -2);
    if (layer_idx > 0) {
        std::vector<mx::array> states = blocks;
        states.push_back(x);
        mixed = fwd::AttentionResidual(
            states, weights_.Get(base + "attention_input.query"),
            config_.attn_res_normalize_values);
    }

    std::vector<mx::array> qkv;
    if (is_sliding && messages == nullptr) {
        mx::array normed = mx::astype(
            fwd::RmsNorm(mx::take(mixed, 0, -2),
                         weights_.Get(base + "input_layernorm.weight"), eps),
            dtype);
        qkv = {normed, normed, normed};
    } else {
        static const char* kControllers[3] = {"attn", "k", "v"};
        for (int i = 0; i < 3; ++i) {
            mx::array part = mx::take(mixed, std::min(i, nq - 1), -2);
            if (messages != nullptr) {
                part = MessageController_(base + "controllers." +
                                              std::string(kControllers[i]) + ".",
                                          part, mx::take(*messages, i, -2));
            }
            const char* norm = is_sliding
                ? "input_layernorm"
                : (i == 0 ? "q_input_layernorm"
                          : (i == 1 ? "k_input_layernorm" : "v_input_layernorm"));
            qkv.push_back(mx::astype(
                fwd::RmsNorm(part, weights_.Get(base + norm + ".weight"), eps),
                dtype));
        }
    }
    mx::array q_in = qkv[0], k_in = qkv[1], v_in = qkv[2];

    mx::array attn_out =
        attn_layers_[layer_idx]->Forward(q_in, k_in, v_in, segs, visit);
    mx::array attn_conv = ForEachSegment(segs, [&](const Segment& s) {
        return ShortConvolution(Rows(attn_out, s),
                                weights_.Get(base + "attn_sconv.conv.weight"),
                                *s.cache, visit, 2);
    });
    mx::array residual =
        is_boundary
            ? mx::astype(attn_conv, mx::float32)
            : mx::add(mx::astype(attn_conv, mx::float32),
                      mx::astype(x, mx::float32));
    if (is_boundary) blocks.push_back(x);

    std::vector<mx::array> mlp_states = blocks;
    mlp_states.push_back(residual);
    // Layer 0 has no mlp_input.query in the checkpoint; the oracle keeps the
    // module's default zero query there.
    mx::array mlp_query =
        weights_.Has(base + "mlp_input.query")
            ? weights_.Get(base + "mlp_input.query")
            : mx::zeros(mx::Shape{config_.hidden_size}, mx::float32);
    mx::array hidden = mx::take(
        fwd::AttentionResidual(mlp_states, mlp_query,
                               config_.attn_res_normalize_values),
        0, -2);
    if (messages != nullptr) {
        hidden = MessageController_(base + "controllers.mlp.", hidden,
                                    mx::take(*messages, 3, -2));
    }
    mx::array moe_out = moe_layers_[layer_idx]->Forward(mx::astype(
        fwd::RmsNorm(hidden,
                     weights_.Get(base + "post_attention_layernorm.weight"), eps),
        dtype));
    mx::array mlp_conv = ForEachSegment(segs, [&](const Segment& s) {
        return ShortConvolution(Rows(moe_out, s),
                                weights_.Get(base + "mlp_sconv.conv.weight"),
                                *s.cache, visit, 3);
    });
    return mx::astype(mx::add(residual, mx::astype(mlp_conv, mx::float32)),
                      dtype);
}

mx::array InklingModel::Forward(const std::vector<TokenId>& tokens,
                                CacheView& cache) {
    return ForwardBatch({SequenceInput{&tokens, &cache}}).front();
}

std::vector<mx::array> InklingModel::ForwardBatch(
    const std::vector<SequenceInput>& batch) {
    std::vector<int32_t> ids;
    std::vector<Segment> segs;
    for (const SequenceInput& in : batch) {
        const int start = static_cast<int>(ids.size());
        ids.insert(ids.end(), in.tokens->begin(), in.tokens->end());
        segs.push_back({start, static_cast<int>(in.tokens->size()), in.cache});
    }
    const int length = static_cast<int>(ids.size());
    mx::array input_ids =
        mx::reshape(mx::array(ids.data(), mx::Shape{length}, mx::int32),
                    mx::Shape{1, length});
    const std::string mp = kModelPrefix;

    mx::array x = fwd::RmsNorm(
        QEmbedding(weights_, mp + "embed_tokens", input_ids),
        weights_.Get(mp + "embed_norm.weight"), config_.rms_norm_eps);

    const std::vector<int> indices = config_.LayerIndices();
    std::vector<mx::array> blocks;
    std::vector<mx::array> prelude_blocks;
    mx::array prelude = x;
    bool has_bank = false;
    std::vector<mx::array> bank_states;

    captured_inputs_.clear();
    for (int visit = 0; visit < static_cast<int>(indices.size()); ++visit) {
        const int index = indices[visit];
        if (index == config_.loop.core_start) {
            if (visit == index) {
                prelude = x;
                prelude_blocks = blocks;
            } else {
                bank_states.assign(blocks.begin() + prelude_blocks.size() + 1,
                                   blocks.end());
                bank_states.push_back(x);
                has_bank = true;
                x = prelude;
                blocks = prelude_blocks;
            }
        }

        mx::array messages = x;
        bool has_messages = false;
        if (has_bank && index < config_.loop.core_end) {
            mx::array query = mx::take(
                weights_.Get(mp + "message_queries"),
                index - config_.loop.core_start, 0);
            mx::array bank = fwd::RmsNormNoGamma(
                mx::astype(mx::stack(bank_states, -2), mx::float32), 1e-6);
            mx::array scores =
                mx::matmul(query, mx::transpose(bank, {0, 1, 3, 2}));
            scores = mx::multiply(
                scores,
                mx::array(static_cast<float>(std::pow(
                              static_cast<double>(config_.hidden_size), -0.5)),
                          mx::float32));
            messages = mx::matmul(
                mx::softmax(scores, std::vector<int>{-1}), bank);
            has_messages = true;
        }

        if (capture_) captured_inputs_.push_back(x);
        x = DecoderLayer_(index, visit, x, blocks, segs,
                          has_messages ? &messages : nullptr);
    }

    std::vector<mx::array> final_states = blocks;
    final_states.push_back(x);
    mx::array h = mx::take(
        fwd::AttentionResidual(
            final_states, weights_.Get(mp + "final_input.query"),
            config_.attn_res_normalize_values),
        0, -2);
    captured_pre_norm_ = h;
    // Only each sequence's last position is returned: norm and project those
    // rows alone instead of every prefill token (201K-wide lm_head per row).
    if (segs.size() == 1) {
        h = mx::slice(h, {0, length - 1, 0}, {h.shape(0), length, h.shape(2)});
    } else {
        std::vector<int32_t> last;
        for (const Segment& s : segs) last.push_back(s.start + s.length - 1);
        h = mx::take(h, mx::array(last.data(), {static_cast<int>(last.size())}, mx::int32),
                     1);
    }

    mx::array normalized =
        fwd::RmsNorm(h, weights_.Get(mp + "norm.weight"), config_.rms_norm_eps);
    mx::array h32 = mx::astype(
        mx::astype(normalized, weights_.Get(mp + "embed_norm.weight").dtype()),
        mx::float32);
    // fp32 rows through the packed 4-bit head, like the oracle's fast path
    // (quantized affine head on FP32 rows); the head is never dequantized.
    mx::array logits = QLinear(weights_, "language_model.lm_head", h32);
    logits = fwd::Softcap(logits, config_.final_logit_softcapping);
    std::vector<mx::array> out;
    for (int i = 0; i < static_cast<int>(segs.size()); ++i) {
        out.push_back(mx::reshape(
            mx::slice(logits, {0, i, 0}, {1, i + 1, config_.unpadded_vocab_size}),
            mx::Shape{config_.unpadded_vocab_size}));
    }
    return out;
}
