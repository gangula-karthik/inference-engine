#pragma once
#include <string>
#include "cache/kv_cache.h"
#include "core/model_config.h"
#include "mlx/mlx.h"
#include "model/segments.h"
#include "model/weights.h"

namespace mx = mlx::core;

class Attention {
public:
    Attention(const ModelConfig& config, const Weights& weights, int layer_idx);

    // x, key_input, value_input: (b, L, hidden) already normed.
    // Returns the attention output (b, L, hidden).
    mx::array Forward(const mx::array& x, const mx::array& key_input,
                      const mx::array& value_input, CacheView& cache,
                      int visit) const;
    // Packed batch: x, key_input, value_input are (1, N, hidden) holding every
    // segment's rows; each segment attends over its own cache.
    mx::array Forward(const mx::array& x, const mx::array& key_input,
                      const mx::array& value_input,
                      const std::vector<Segment>& segs, int visit) const;

private:
    const Weights& weights_;
    std::string prefix_;
    bool is_sliding_;
    int n_heads_;
    int n_kv_;
    int head_dim_;
    int d_rel_;
    int sliding_;
    int rel_extent_;
    double qk_threshold_;
    double rel_threshold_;
    double log_floor_;
    double log_alpha_;
    double eps_;
    bool value_norm_;
};
