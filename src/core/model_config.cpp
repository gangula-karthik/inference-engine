#include "core/model_config.h"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include <simdjson.h>

namespace {

void ParseLoopConfig(simdjson::ondemand::value v, LoopConfig& loop) {
  for (auto field : v.get_object()) {
    std::string_view key = field.escaped_key().value();
    auto val = field.value();
    if (key == "core_start") {
      loop.core_start = static_cast<int>(val.get_int64());
    } else if (key == "core_end") {
      loop.core_end = static_cast<int>(val.get_int64());
    } else if (key == "num_passes") {
      loop.num_passes = static_cast<int>(val.get_int64());
    }
  }
}

void ParseTextConfig(simdjson::ondemand::value v, ModelConfig& cfg) {
  for (auto field : v.get_object()) {
    std::string_view key = field.escaped_key().value();
    auto val = field.value();
    if (key == "hidden_size") {
      cfg.hidden_size = static_cast<int>(val.get_int64());
    } else if (key == "num_hidden_layers") {
      cfg.num_layers = static_cast<int>(val.get_int64());
    } else if (key == "vocab_size") {
      cfg.vocab_size = static_cast<int>(val.get_int64());
    } else if (key == "unpadded_vocab_size") {
      cfg.unpadded_vocab_size = static_cast<int>(val.get_int64());
    } else if (key == "num_attention_heads") {
      cfg.num_attention_heads = static_cast<int>(val.get_int64());
    } else if (key == "num_key_value_heads") {
      cfg.num_key_value_heads = static_cast<int>(val.get_int64());
    } else if (key == "head_dim") {
      cfg.head_dim = static_cast<int>(val.get_int64());
    } else if (key == "d_rel") {
      cfg.d_rel = static_cast<int>(val.get_int64());
    } else if (key == "rel_extent") {
      cfg.rel_extent = static_cast<int>(val.get_int64());
    } else if (key == "log_scaling_n_floor") {
      cfg.log_scaling_n_floor = val.get_double();
    } else if (key == "log_scaling_alpha") {
      cfg.log_scaling_alpha = val.get_double();
    } else if (key == "rms_norm_eps") {
      cfg.rms_norm_eps = val.get_double();
    } else if (key == "use_value_norm_no_gamma") {
      cfg.use_value_norm_no_gamma = val.get_bool();
    } else if (key == "qk_l2_clip_threshold") {
      cfg.qk_l2_clip_threshold = val.get_double();
    } else if (key == "rel_l2_clip_threshold") {
      cfg.rel_l2_clip_threshold = val.get_double();
    } else if (key == "sconv_kernel_size") {
      cfg.sconv_kernel_size = static_cast<int>(val.get_int64());
    } else if (key == "final_logit_softcapping") {
      cfg.final_logit_softcapping = val.get_double();
    } else if (key == "sliding_window_size") {
      cfg.sliding_window_size = static_cast<int>(val.get_int64());
    } else if (key == "n_layers_per_attn_res_block") {
      cfg.n_layers_per_attn_res_block = static_cast<int>(val.get_int64());
    } else if (key == "attn_res_normalize_values") {
      cfg.attn_res_normalize_values = val.get_bool();
    } else if (key == "n_routed_experts") {
      cfg.n_routed_experts = static_cast<int>(val.get_int64());
    } else if (key == "num_experts_per_tok") {
      cfg.num_experts_per_tok = static_cast<int>(val.get_int64());
    } else if (key == "intermediate_size") {
      cfg.intermediate_size = static_cast<int>(val.get_int64());
    } else if (key == "mlp_gate_softcap") {
      cfg.mlp_gate_softcap = val.get_double();
    } else if (key == "mlp_up_softcap") {
      cfg.mlp_up_softcap = val.get_double();
    } else if (key == "route_scale") {
      cfg.route_scale = val.get_double();
    } else if (key == "loop_config") {
      ParseLoopConfig(val.value(), cfg.loop);
    } else if (key == "local_layer_ids") {
      cfg.local_layer_ids.clear();
      for (auto e : val.get_array()) {
        cfg.local_layer_ids.push_back(static_cast<int>(e.get_int64()));
      }
    }
  }
}

}  // namespace

ModelConfig ModelConfig::Load(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot open config file: " + path);
  }
  std::stringstream ss;
  ss << in.rdbuf();
  std::string text = ss.str();

  simdjson::padded_string json(text);
  simdjson::ondemand::parser parser;
  simdjson::ondemand::document doc = parser.iterate(json);
  simdjson::ondemand::object root = doc.get_object();

  ModelConfig cfg;
  for (auto field : root) {
    std::string_view key = field.escaped_key().value();
    auto val = field.value();
    if (key == "eos_token_id") {
      cfg.eos_token_id = static_cast<TokenId>(val.get_int64());
    } else if (key == "text_config") {
      ParseTextConfig(val.value(), cfg);
    }
  }
  return cfg;
}

bool ModelConfig::LayerIsSliding(int layer_idx) const {
  if (!local_layer_ids.empty()) {
    return std::find(local_layer_ids.begin(), local_layer_ids.end(),
                     layer_idx) != local_layer_ids.end();
  }
  return (layer_idx + 1) % n_layers_per_attn_res_block != 0;
}

std::vector<int> ModelConfig::LayerIndices() const {
  int passes = loop.num_passes > 0 ? loop.num_passes : 1;
  int core_start = std::min(loop.core_start, num_layers);
  int core_end = std::min(std::max(loop.core_start, loop.core_end), num_layers);
  std::vector<int> indices;
  for (int i = 0; i < core_start; ++i) {
    indices.push_back(i);
  }
  for (int p = 0; p < passes; ++p) {
    for (int i = core_start; i < core_end; ++i) {
      indices.push_back(i);
    }
  }
  for (int i = core_end; i < num_layers; ++i) {
    indices.push_back(i);
  }
  return indices;
}

int ModelConfig::NumVisits() const {
  return static_cast<int>(LayerIndices().size());
}

int ModelConfig::GlobalVisits() const {
  int count = 0;
  for (int layer_idx : LayerIndices()) {
    if (!LayerIsSliding(layer_idx)) {
      ++count;
    }
  }
  return count;
}
