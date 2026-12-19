#pragma once
#include "mlx/mlx.h"

namespace mx = mlx::core;

mx::array DequantizeAffine(const mx::array& packed, const mx::array& scales,
                           const mx::array& biases, int group_size, int bits);
mx::array DequantizePacked(const mx::array& packed, int bits);
mx::array DequantizeMX(const mx::array& packed, const mx::array& scales,
                       int group_size, int bits);
