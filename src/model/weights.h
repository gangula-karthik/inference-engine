#pragma once
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>
#include "mlx/mlx.h"
#include "model/safetensors.h"

namespace mx = mlx::core;

struct QuantInfo {
    int group_size = 0;
    int bits = 0;
    std::string mode = "none";
    bool quantized() const { return mode != "none"; }
};

class Weights {
public:
    static Weights Load(const std::string& model_dir);

    bool Has(const std::string& name) const;
    const mx::array& Get(const std::string& name) const;
    const mx::array& Raw(const std::string& name) const;
    const QuantInfo& Quant(const std::string& name) const;
    std::vector<std::string> Names() const;
    size_t BytesResident() const;

private:
    const std::string& ResolveKey(const std::string& name) const;
    std::string QuantKey(const std::string& key) const;

    mutable std::map<std::string, mx::array> tensors_;
    std::map<std::string, QuantInfo> quants_;
    std::map<std::string, std::string> aliases_;
    std::set<std::string> origins_;  // checkpoint names consumed by the loader
    std::shared_ptr<SafetensorsArchive> archive_;
    mutable size_t bytes_resident_ = 0;
};
