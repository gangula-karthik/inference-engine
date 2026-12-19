#pragma once
#include "cache/kv_cache.h"
#include "mlx/mlx.h"

namespace mx = mlx::core;

// ShortConvolution reference path. x: (b, L, C); weight: (C, k, 1).
// Keeps conv, residual add and scaling in fp32; state is fp32 (b, k-1, C).
mx::array ShortConvolution(const mx::array& x, const mx::array& weight,
                           CacheView& cache, int visit, int idx);

// DynamicShortConvolution reference path. x: (b, L, C);
// dynamic_input: (b, L, hidden); weight_proj: (num_heads * k, hidden);
// static_weight: (k, C). Output divisor sqrt(2k + 1).
mx::array DynamicShortConvolution(const mx::array& x,
                                  const mx::array& dynamic_input,
                                  const mx::array& weight_proj,
                                  const mx::array& static_weight, int num_heads,
                                  CacheView& cache, int visit, int idx);
