#pragma once
#include <string>
#include "core/model_config.h"
#include "mlx/mlx.h"
#include "model/weights.h"

namespace mx = mlx::core;

class SparseMoE {
public:
    SparseMoE(const ModelConfig& config, const Weights& weights, int layer_idx);

    // x: (b, L, hidden) already normed and cast to the compute dtype.
    // Returns the combined expert output (b, L, hidden).
    mx::array Forward(const mx::array& x) const;

private:
    const Weights& weights_;
    std::string prefix_;
    int n_experts_;
    int top_k_;
    int hidden_;
    double route_scale_;
    double gate_cap_;
    double up_cap_;
};
