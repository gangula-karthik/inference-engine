#pragma once
#include "mlx/mlx.h"

namespace mx = mlx::core;

// One GPU stream whose command encoder lives in MLX's global map, so any
// thread that adopts it as its default can build and eval the same graphs.
mx::Stream SharedGpuStream();
