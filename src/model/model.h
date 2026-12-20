#pragma once
#include <memory>
#include <string>
#include <vector>
#include "cache/kv_cache.h"
#include "core/model_config.h"
#include "core/types.h"
#include "model/segments.h"
#include "model/weights.h"

class Attention;
class SparseMoE;

// One sequence in a batched step: the tokens to run and the cache they extend.
struct SequenceInput {
    const std::vector<TokenId>* tokens;
    CacheView* cache;
};

class IModel {
public:
    virtual ~IModel() = default;
    // Last-position logits (vocab,) for one sequence.
    virtual mx::array Forward(const std::vector<TokenId>& tokens, CacheView& cache) = 0;
    // Last-position logits for each sequence, computed in one step. The
    // default runs them one at a time.
    virtual std::vector<mx::array> ForwardBatch(const std::vector<SequenceInput>& batch) {
        std::vector<mx::array> out;
        out.reserve(batch.size());
        for (const SequenceInput& in : batch) out.push_back(Forward(*in.tokens, *in.cache));
        return out;
    }
};

class InklingModel : public IModel {
public:
    InklingModel(const ModelConfig& config, Weights weights);
    ~InklingModel() override;
    InklingModel(const InklingModel&) = delete;
    InklingModel& operator=(const InklingModel&) = delete;
    InklingModel(InklingModel&&) = delete;
    InklingModel& operator=(InklingModel&&) = delete;

    mx::array Forward(const std::vector<TokenId>& tokens, CacheView& cache) override;
    // Packs every sequence's tokens into one (1, N) batch: shared weights are
    // read once per step, and only attention and short-conv state are split
    // per sequence.
    std::vector<mx::array> ForwardBatch(const std::vector<SequenceInput>& batch) override;

    // Test-only capture hooks: the input of every layer visit and the final
    // pre-norm hidden state. Enable with SetCapture(true) before Forward.
    void SetCapture(bool on) { capture_ = on; }
    const std::vector<mx::array>& CapturedVisitInputs() const {
        return captured_inputs_;
    }
    const mx::array& CapturedPreNorm() const { return captured_pre_norm_; }

private:
    mx::array DecoderLayer_(int layer_idx, int visit, const mx::array& x,
                            std::vector<mx::array>& blocks,
                            const std::vector<Segment>& segs,
                            const mx::array* messages) const;
    mx::array MessageController_(const std::string& prefix, const mx::array& x,
                                 const mx::array& message) const;

    ModelConfig config_;
    Weights weights_;
    std::vector<std::unique_ptr<Attention>> attn_layers_;
    std::vector<std::unique_ptr<SparseMoE>> moe_layers_;
    bool capture_ = false;
    std::vector<mx::array> captured_inputs_;
    mx::array captured_pre_norm_;
};
