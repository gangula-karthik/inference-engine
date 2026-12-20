#pragma once
#include <map>
#include <string>
#include <vector>

#include "mlx/mlx.h"
#include "model/safetensors.h"

namespace mx = mlx::core;

// Reads each shard's contiguous tensor runs from disk into MLX-owned Metal
// buffers using a Metal IO command queue, so weights are resident before the
// first forward pass instead of faulting mmap pages in mid-decode. Returns
// false when Metal IO is unavailable or a load fails; the caller then falls
// back to the mmap path.
bool LoadResidentMetalIO(SafetensorsArchive& archive,
                         const std::vector<std::string>& names,
                         std::map<std::string, mx::array>& out);
