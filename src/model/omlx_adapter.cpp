#include "model/omlx_adapter.h"

#include <stdexcept>
#include <utility>

namespace {

using weights_internal::ArchivePtr;
using weights_internal::MakeArray;
using weights_internal::MakeRowSlice;
using weights_internal::Preloaded;
using weights_internal::Put;
using weights_internal::ReplaceAll;
using weights_internal::StartsWith;

// Even rows (part 0) or odd rows (part 1) on the second-to-last axis.
mx::array SplitInterleaved(const mx::array& full, int part) {
  const auto& shape = full.shape();
  mx::Shape reshaped(shape.begin(), shape.end() - 2);
  reshaped.push_back(shape[shape.size() - 2] / 2);
  reshaped.push_back(2);
  reshaped.push_back(shape.back());
  return mx::take(mx::reshape(full, reshaped), part,
                  static_cast<int>(reshaped.size()) - 2);
}

mx::array AppendTrailingDim(const mx::array& a) {
  auto shape = a.shape();
  shape.push_back(1);
  return mx::reshape(a, shape);
}

// mx::transpose in this MLX build reports the permuted shape but several
// consumers (take, direct reads) still see unpermuted data. Build the
// permutation from take + stack, which materialize correctly.
mx::array MoveAxisToFront(const mx::array& a, int axis) {
  int ax = axis < 0 ? static_cast<int>(a.ndim()) + axis : axis;
  std::vector<mx::array> parts;
  for (int i = 0; i < a.shape(ax); ++i) parts.push_back(mx::take(a, i, ax));
  return mx::stack(parts);
}

struct AttnSizes {
  int q;
  int kv;
  int r;
  int gate;
  int sink;
  int wp;
  explicit AttnSizes(const ModelConfig& cfg)
      : q(cfg.num_attention_heads * cfg.head_dim),
        kv(cfg.num_key_value_heads * cfg.head_dim),
        r(cfg.num_attention_heads * cfg.d_rel),
        gate(cfg.num_attention_heads * cfg.head_dim),
        sink(cfg.num_attention_heads),
        wp(cfg.num_key_value_heads * cfg.sconv_kernel_size) {}
};

std::string RenameVision(std::string sub) {
  sub = ReplaceAll(sub, "ln_pre.", "pre_layernorm.");
  sub = ReplaceAll(sub, ".ln_1.", ".layernorm_before.");
  sub = ReplaceAll(sub, ".ln_2.", ".layernorm_after.");
  sub = ReplaceAll(sub, ".ls_1.gamma", ".lambda_1");
  sub = ReplaceAll(sub, ".ls_2.gamma", ".lambda_2");
  sub = ReplaceAll(sub, ".mlp.c_fc.", ".mlp.fc1.");
  sub = ReplaceAll(sub, ".mlp.c_proj.", ".mlp.fc2.");
  return sub;
}

void AddLayerTensors(const ArchivePtr& archive, const ModelConfig& cfg, int idx,
                     const std::map<std::string, std::string>& d,
                     std::map<std::string, mx::array>& out,
                     std::map<std::string, std::string>& aliases,
                     Preloaded preloaded) {
  const AttnSizes sz(cfg);
  const std::string base = "language_model.model.layers." + std::to_string(idx) + ".";
  const std::string a = base + "self_attn.";
  auto has = [&d](const std::string& k) { return d.count(k) > 0; };
  auto get = [&archive, &d, preloaded](const std::string& k) {
    return MakeArray(archive, preloaded, d.at(k));
  };
  auto add = [&archive, &out, &aliases, &d, preloaded](const std::string& target,
                                                       const std::string& src) {
    Put(out, target, MakeArray(archive, preloaded, d.at(src)));
    aliases[d.at(src)] = target;
  };

  auto split_rows = [&](const std::string& prefix,
                        const std::vector<std::pair<std::string, int>>& parts) {
    for (const std::string& suffix : {"weight", "scales", "biases"}) {
      const std::string src = prefix + "." + suffix;
      if (!has(src)) continue;
      const std::string& orig = d.at(src);
      const TensorMeta* meta = archive->Find(orig);
      size_t total = meta->shape[0];
      size_t start = 0;
      for (const auto& [name, size] : parts) {
        if (start + static_cast<size_t>(size) > total) {
          throw std::runtime_error("row split overflow: " + src);
        }
        Put(out, name + "." + suffix,
            MakeRowSlice(archive, preloaded, orig, start, size));
        start += size;
      }
      if (start != total) throw std::runtime_error("row split mismatch: " + src);
    }
  };

  if (has("attn.in_proj.weight")) {
    split_rows("attn.in_proj", {{a + "q_proj", sz.q},
                                {a + "k_proj", sz.kv},
                                {a + "v_proj", sz.kv},
                                {a + "r_proj", sz.r},
                                {a + "gate_proj", sz.gate},
                                {a + "sink_proj", sz.sink}});
    for (const std::string& n : {"k", "v"}) {
      Put(out, a + n + "_sconv.conv.weight",
          AppendTrailingDim(get("attn." + n + "_conv")));
    }
    add(base + "input_layernorm.weight", "attn_norm.weight");
  } else {
    split_rows("attn.q_proj", {{a + "q_proj", sz.q},
                               {a + "r_proj", sz.r},
                               {a + "gate_proj", sz.gate},
                               {a + "sink_proj", sz.sink}});
    for (const std::string& n : {"k", "v"}) {
      split_rows("attn." + n + "_proj",
                 {{a + n + "_proj", sz.kv},
                  {a + n + "_sconv.weight_proj", sz.wp}});
      add(a + n + "_sconv.static_weight", "attn." + n + "_static");
    }
    for (const std::string& n : {"q", "k", "v"}) {
      add(base + n + "_input_layernorm.weight", n + "_input_norm.weight");
    }
  }
  for (const std::string& suffix : {"weight", "scales", "biases"}) {
    const std::string src = "attn.o_proj." + suffix;
    if (has(src)) add(a + "o_proj." + suffix, src);
  }
  add(a + "q_scale", "attn.q_scale");
  add(a + "rel_scale", "attn.r_scale");
  add(a + "rel_proj", "attn.rel_proj");
  Put(out, base + "attn_sconv.conv.weight", AppendTrailingDim(get("attn_conv")));
  Put(out, base + "mlp_sconv.conv.weight", AppendTrailingDim(get("mlp_conv")));
  add(base + "post_attention_layernorm.weight", "mlp_norm.weight");
  add(base + "mlp.gate_weight", "mlp.router_weight");
  add(base + "mlp.e_score_correction_bias", "mlp.router_bias");

  if (has("attn_input.query")) {
    mx::Shape target = cfg.LayerIsSliding(idx)
        ? mx::Shape{cfg.hidden_size}
        : mx::Shape{3, cfg.hidden_size};
    Put(out, base + "attention_input.query",
        mx::reshape(get("attn_input.query"), target));
  }
  if (has("mlp_input.query")) {
    Put(out, base + "mlp_input.query",
        mx::reshape(get("mlp_input.query"), {cfg.hidden_size}));
  }

  const std::string sw = base + "mlp.switch_mlp.";
  for (const std::string& suffix : {"weight", "scales", "biases"}) {
    const std::string src13 = "mlp.experts.w13." + suffix;
    if (has(src13)) {
      auto full = get(src13);
      Put(out, sw + "gate_proj." + suffix, SplitInterleaved(full, 0));
      Put(out, sw + "up_proj." + suffix, SplitInterleaved(full, 1));
    }
    const std::string src2 = "mlp.experts.w2." + suffix;
    if (has(src2)) Put(out, sw + "down_proj." + suffix, get(src2));
  }

  if (has("loop_down")) {
    auto down = get("loop_down");
    auto gain_forget = get("loop_gain_forget");
    int width = down.shape(2);
    const std::vector<std::string> inputs = {"attn", "k", "v", "mlp"};
    for (int i = 0; i < 4; ++i) {
      const std::string c = base + "controllers." + inputs[i] + ".";
      auto d_i = MoveAxisToFront(mx::take(down, i, 0), -1);
      Put(out, c + "down_weight", mx::reshape(d_i, {down.shape(3), -1}));
      auto g_i = mx::reshape(mx::take(gain_forget, i, 0),
                             {gain_forget.shape(1), 2, width});
      Put(out, c + "gain_weight", MoveAxisToFront(mx::take(g_i, 0, 1), -1));
      Put(out, c + "forget_weight", MoveAxisToFront(mx::take(g_i, 1, 1), -1));
    }
  }
}

}  // namespace

bool IsOmlxLayout(const std::vector<std::string>& names) {
  for (const auto& n : names) {
    if (n == "model.embed.weight") return true;
    if (StartsWith(n, "model.layers.") && n.find(".attn.") != std::string::npos) {
      return true;
    }
  }
  return false;
}

std::map<std::string, mx::array> FromOmlx(
    const ArchivePtr& archive, const ModelConfig& cfg,
    const std::vector<std::string>& names,
    std::map<std::string, std::string>& aliases, Preloaded preloaded) {
  std::map<std::string, mx::array> out;
  std::map<int, std::map<std::string, std::string>> layers;
  std::map<int, std::string> messages;

  for (const auto& key : names) {
    if (StartsWith(key, "mtp.") || StartsWith(key, "model.mtp.")) continue;
    if (StartsWith(key, "model.layers.")) {
      const size_t rest = std::string("model.layers.").size();
      const size_t dot = key.find('.', rest);
      int idx = std::stoi(key.substr(rest, dot - rest));
      layers[idx][key.substr(dot + 1)] = key;
    } else if (StartsWith(key, "vision_tower.")) {
      std::string sub = key.substr(std::string("vision_tower.").size());
      if (StartsWith(sub, "backbone.")) sub = sub.substr(std::string("backbone.").size());
      std::string target = "vision_tower." + RenameVision(sub);
      Put(out, target, MakeArray(archive, preloaded, key));
      aliases[key] = target;
    } else if (StartsWith(key, "lm_head.")) {
      std::string target = "language_model." + key;
      Put(out, target, MakeArray(archive, preloaded, key));
      aliases[key] = target;
    } else if (StartsWith(key, "model.embed.")) {
      std::string target =
          "language_model.model.embed_tokens." + key.substr(std::string("model.embed.").size());
      Put(out, target, MakeArray(archive, preloaded, key));
      aliases[key] = target;
    } else if (key == "model.final_input.query") {
      Put(out, "language_model.model.final_input.query",
          mx::reshape(MakeArray(archive, preloaded, key), {cfg.hidden_size}));
    } else {
      std::string target = "language_model." + key;
      Put(out, target, MakeArray(archive, preloaded, key));
      aliases[key] = target;
    }
  }

  for (const auto& [idx, d] : layers) {
    AddLayerTensors(archive, cfg, idx, d, out, aliases, preloaded);
    auto it = d.find("loop_message.query");
    if (it != d.end()) messages[idx] = it->second;
  }
  if (!messages.empty()) {
    std::vector<mx::array> queries;
    for (const auto& [idx, orig] : messages) queries.push_back(MakeArray(archive, preloaded, orig));
    Put(out, "language_model.model.message_queries", mx::stack(queries));
  }
  return out;
}
