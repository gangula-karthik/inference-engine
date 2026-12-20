#pragma once
#include <map>
#include <string>
#include <vector>

#include "core/model_config.h"
#include "model/weights_internal.h"

// Adapter mapping the oMLX checkpoint naming/packing layout onto the engine's
// canonical tensor names.
bool IsOmlxLayout(const std::vector<std::string>& names);

std::map<std::string, mx::array> FromOmlx(
    const weights_internal::ArchivePtr& archive, const ModelConfig& cfg,
    const std::vector<std::string>& names,
    std::map<std::string, std::string>& aliases,
    weights_internal::Preloaded preloaded);
