#pragma once
#include <optional>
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
    // One expert projection over gathered routes: x (..., 1, in) and rhs
    // indices broadcast to (..., 1, out). Packed weights go through the fused
    // quantized gather kernel; bf16 weights through gather_mm.
    mx::array Project(const std::string& name, const mx::array& x,
                      const mx::array& indices, bool sorted) const;

    const Weights& weights_;
    std::string prefix_;
    std::string switch_;
    int n_experts_;
    int top_k_;
    int hidden_;
    double route_scale_;
    double gate_cap_;
    double up_cap_;
    mutable std::optional<mx::array> gate_f32_;
};
