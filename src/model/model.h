#pragma once
#include <string>
#include <vector>
#include "cache/kv_cache.h"
#include "core/model_config.h"
#include "core/types.h"
#include "model/weights.h"

class IModel {
public:
    virtual ~IModel() = default;
    virtual mx::array Forward(const std::vector<TokenId>& tokens, CacheView& cache) = 0;
};

class InklingModel : public IModel {
public:
    InklingModel(const ModelConfig& config, Weights weights);
    mx::array Forward(const std::vector<TokenId>& tokens, CacheView& cache) override;

    // Test-only capture hooks: the input of every layer visit and the final
    // pre-norm hidden state. Enable with SetCapture(true) before Forward.
    void SetCapture(bool on) { capture_ = on; }
    const std::vector<mx::array>& CapturedVisitInputs() const {
        return captured_inputs_;
    }
    const mx::array& CapturedPreNorm() const { return captured_pre_norm_; }

private:
    mx::array DecoderLayer_(int layer_idx, int visit, const mx::array& x,
                            std::vector<mx::array>& blocks, CacheView& cache,
                            const mx::array* messages) const;
    mx::array MessageController_(const std::string& prefix, const mx::array& x,
                                 const mx::array& message) const;

    ModelConfig config_;
    Weights weights_;
    bool capture_ = false;
    std::vector<mx::array> captured_inputs_;
    mx::array captured_pre_norm_;
};
