#include "model/weights.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "core/model_config.h"
#include "model/dequant.h"
#include "model/metal_io_loader.h"
#include "model/omlx_adapter.h"
#include "model/weights_internal.h"

namespace {

using weights_internal::EndsWith;
using weights_internal::MakeArray;
using weights_internal::StartsWith;

int InDimsFor(const ModelConfig& cfg, const std::string& path) {
  if (EndsWith(path, ".self_attn.o_proj")) return cfg.num_attention_heads * cfg.head_dim;
  if (EndsWith(path, ".self_attn.rel_proj")) return cfg.num_key_value_heads * cfg.head_dim;
  if (EndsWith(path, ".switch_mlp.down_proj")) return cfg.intermediate_size;
  return cfg.hidden_size;
}

void InferQuantization(const ModelConfig& cfg,
                       const std::map<std::string, mx::array>& tensors,
                       std::map<std::string, QuantInfo>& quants) {
  for (const auto& [name, arr] : tensors) {
    if (!EndsWith(name, ".scales")) continue;
    const std::string path = name.substr(0, name.size() - std::string(".scales").size());
    auto wit = tensors.find(path + ".weight");
    if (wit == tensors.end()) continue;
    int in_dims = InDimsFor(cfg, path);
    int bits = wit->second.shape(-1) * 32 / in_dims;
    int group = in_dims / std::max<int>(1, arr.shape(-1));
    if (bits <= 0 || group <= 0) continue;
    QuantInfo q;
    q.bits = bits;
    q.group_size = group;
    q.mode = "affine";
    if (arr.dtype() == mx::uint8) {
      if (bits == 4 && group == 16) q.mode = "nvfp4";
      else if (bits == 4 && group == 32) q.mode = "mxfp4";
      else if (bits == 8 && group == 32) q.mode = "mxfp8";
      else throw std::runtime_error("unknown packed format for " + path);
    }
    quants[path] = q;
  }
}

}  // namespace

const std::string& Weights::ResolveKey(const std::string& name) const {
  auto ait = aliases_.find(name);
  return ait != aliases_.end() ? ait->second : name;
}

std::string Weights::QuantKey(const std::string& key) const {
  constexpr const char* kWeightSuffix = ".weight";
  constexpr size_t kLen = 7;
  return EndsWith(key, kWeightSuffix) ? key.substr(0, key.size() - kLen) : key;
}

Weights Weights::Load(const std::string& model_dir) {
  Weights w;
  auto archive = std::make_shared<SafetensorsArchive>();
  if (!archive->Open(model_dir)) {
    throw std::runtime_error("cannot open safetensors archive: " + model_dir);
  }
  w.archive_ = archive;
  const ModelConfig cfg = ModelConfig::Load(model_dir + "/config.json");
  // The engine is text-only: the vision tower (0.59 GiB) is never loaded.
  std::vector<std::string> names;
  for (const auto& n : archive->Names())
    if (!StartsWith(n, "vision_tower.")) names.push_back(n);
  std::map<std::string, mx::array> resident;
  LoadResidentMetalIO(*archive, names, resident);
  const std::map<std::string, mx::array>* preloaded =
      resident.empty() ? nullptr : &resident;
  if (IsOmlxLayout(names)) {
    w.tensors_ = FromOmlx(archive, cfg, names, w.aliases_, preloaded);
    for (const auto& n : names) {
      if (!StartsWith(n, "mtp.") && !StartsWith(n, "model.mtp.")) {
        w.origins_.insert(n);
      }
    }
  } else {
    for (const auto& n : names) {
      w.tensors_.insert_or_assign(n, MakeArray(archive, preloaded, n));
    }
  }
  InferQuantization(cfg, w.tensors_, w.quants_);
  return w;
}

bool Weights::Has(const std::string& name) const {
  return tensors_.count(name) > 0 || aliases_.count(name) > 0 ||
         origins_.count(name) > 0;
}

const mx::array& Weights::Raw(const std::string& name) const {
  const std::string& key = ResolveKey(name);
  auto it = tensors_.find(key);
  if (it == tensors_.end()) throw std::runtime_error("missing tensor: " + name);
  return it->second;
}

const mx::array& Weights::Get(const std::string& name) const {
  const std::string& key = ResolveKey(name);
  auto it = tensors_.find(key);
  if (it == tensors_.end()) throw std::runtime_error("missing tensor: " + name);
  // quants_ are keyed by the parameter path without the ".weight" suffix;
  // scales/biases siblings hang off that same path.
  const std::string quant_key = QuantKey(key);
  auto qit = quants_.find(quant_key);
  if (qit != quants_.end() && qit->second.quantized() &&
      (it->second.dtype() == mx::uint32 || it->second.dtype() == mx::uint8)) {
    const QuantInfo& q = qit->second;
    auto sit = tensors_.find(quant_key + ".scales");
    if (sit == tensors_.end()) throw std::runtime_error("missing scales for " + key);
    mx::array out = [&]() {
      if (q.mode == "affine") {
        auto bit = tensors_.find(quant_key + ".biases");
        mx::array biases = bit != tensors_.end()
            ? bit->second
            : mx::zeros(sit->second.shape(), sit->second.dtype());
        return DequantizeAffine(it->second, sit->second, biases, q.group_size,
                                q.bits);
      }
      auto dequant = DequantizeMX(it->second, sit->second, q.group_size, q.bits);
      auto gs = tensors_.find(quant_key + ".weight_scale_2");
      if (gs != tensors_.end()) {
        mx::Shape gs_shape = gs->second.shape();
        while (gs_shape.size() < dequant.ndim()) gs_shape.push_back(1);
        dequant = mx::astype(
            mx::multiply(mx::astype(dequant, mx::float32),
                         mx::reshape(gs->second, gs_shape)),
            mx::bfloat16);
      }
      return dequant;
    }();
    out.eval();
    bytes_resident_ += out.nbytes();
    it->second = std::move(out);
  }
  return it->second;
}

const QuantInfo& Weights::Quant(const std::string& name) const {
  static const QuantInfo kNone;
  const std::string quant_key = QuantKey(ResolveKey(name));
  auto it = quants_.find(quant_key);
  return it != quants_.end() ? it->second : kNone;
}

std::vector<std::string> Weights::Names() const {
  std::vector<std::string> names;
  names.reserve(tensors_.size());
  for (const auto& [name, _] : tensors_) names.push_back(name);
  return names;
}

size_t Weights::BytesResident() const {
  return bytes_resident_;
}
