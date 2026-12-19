#pragma once
#include <cstdint>
#include <memory>
#include <optional>
#include "core/types.h"
#include "mlx/mlx.h"

namespace mx = mlx::core;

class ISampler {
public:
    virtual ~ISampler() = default;
    virtual TokenId Sample(const mx::array& logits) = 0;
};

std::unique_ptr<ISampler> MakeSampler(const SamplingParams& params,
                                      std::optional<uint32_t> seed = std::nullopt);
