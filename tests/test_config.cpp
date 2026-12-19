#include <doctest/doctest.h>

#include <fstream>
#include <sstream>

#include "core/model_config.h"

namespace {

std::string WriteTempFile(const std::string& name, const std::string& content) {
  std::string path = "/tmp/opencode-test-config-" + name;
  std::ofstream out(path);
  out << content;
  return path;
}

const char* kFullConfig = R"({
  "architectures": ["Inkling2LoopForConditionalGeneration"],
  "eos_token_id": 200006,
  "text_config": {
    "hidden_size": 2304,
    "num_hidden_layers": 24,
    "vocab_size": 201024,
    "unpadded_vocab_size": 200058,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "d_rel": 16,
    "rel_extent": 1024,
    "log_scaling_n_floor": 8192,
    "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-06,
    "use_value_norm_no_gamma": true,
    "qk_l2_clip_threshold": 22.627416997969522,
    "rel_l2_clip_threshold": 8.0,
    "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
    "sconv_kernel_size": 4,
    "final_logit_softcapping": 30.0,
    "sliding_window_size": 1024,
    "n_layers_per_attn_res_block": 6,
    "attn_res_normalize_values": true,
    "n_routed_experts": 128,
    "num_experts_per_tok": 8,
    "intermediate_size": 1152,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 8.0,
    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3}
  }
})";

}  // namespace

TEST_SUITE("config") {
  TEST_CASE("load full config") {
    auto path = WriteTempFile("full.json", kFullConfig);
    auto cfg = ModelConfig::Load(path);

    CHECK(cfg.hidden_size == 2304);
    CHECK(cfg.num_layers == 24);
    CHECK(cfg.vocab_size == 201024);
    CHECK(cfg.unpadded_vocab_size == 200058);
    CHECK(cfg.num_attention_heads == 24);
    CHECK(cfg.num_key_value_heads == 8);
    CHECK(cfg.head_dim == 128);
    CHECK(cfg.d_rel == 16);
    CHECK(cfg.rel_extent == 1024);
    CHECK(cfg.log_scaling_n_floor == 8192);
    CHECK(cfg.log_scaling_alpha == doctest::Approx(0.1));
    CHECK(cfg.rms_norm_eps == doctest::Approx(1e-6));
    CHECK(cfg.use_value_norm_no_gamma);
    CHECK(cfg.qk_l2_clip_threshold == doctest::Approx(22.627416997969522));
    CHECK(cfg.rel_l2_clip_threshold == doctest::Approx(8.0));
    CHECK(cfg.sconv_kernel_size == 4);
    CHECK(cfg.final_logit_softcapping == doctest::Approx(30.0));
    CHECK(cfg.sliding_window_size == 1024);
    CHECK(cfg.n_layers_per_attn_res_block == 6);
    CHECK(cfg.attn_res_normalize_values);
    CHECK(cfg.n_routed_experts == 128);
    CHECK(cfg.num_experts_per_tok == 8);
    CHECK(cfg.intermediate_size == 1152);
    CHECK(cfg.mlp_gate_softcap == doctest::Approx(4.0));
    CHECK(cfg.mlp_up_softcap == doctest::Approx(25.0));
    CHECK(cfg.route_scale == doctest::Approx(8.0));
    CHECK(cfg.loop.core_start == 6);
    CHECK(cfg.loop.core_end == 18);
    CHECK(cfg.loop.num_passes == 3);
    CHECK(cfg.eos_token_id == 200006);
    CHECK(cfg.local_layer_ids.size() == 20);
  }

  TEST_CASE("defaults survive missing fields") {
    auto path = WriteTempFile("empty.json", R"({"text_config": {}})");
    auto cfg = ModelConfig::Load(path);
    CHECK(cfg.hidden_size == 2304);
    CHECK(cfg.num_layers == 24);
    CHECK(cfg.loop.core_start == 6);
    CHECK(cfg.loop.core_end == 18);
    CHECK(cfg.loop.num_passes == 3);
  }

  TEST_CASE("missing file throws") {
    CHECK_THROWS(ModelConfig::Load("/tmp/opencode-test-config/missing.json"));
  }

  TEST_CASE("layer_is_sliding") {
    auto path = WriteTempFile("sliding.json", kFullConfig);
    auto cfg = ModelConfig::Load(path);
    for (int i = 0; i < 24; ++i) {
      bool expected = (i != 5 && i != 11 && i != 17 && i != 23);
      CHECK(cfg.LayerIsSliding(i) == expected);
    }
  }

  TEST_CASE("layer_is_sliding fallback rule") {
    auto path = WriteTempFile("fallback.json", kFullConfig);
    auto cfg = ModelConfig::Load(path);
    cfg.local_layer_ids.clear();
    for (int i = 0; i < 24; ++i) {
      bool expected = (i + 1) % 6 != 0;
      CHECK(cfg.LayerIsSliding(i) == expected);
    }
  }

  TEST_CASE("layer visit order") {
    auto path = WriteTempFile("visits.json", kFullConfig);
    auto cfg = ModelConfig::Load(path);
    auto indices = cfg.LayerIndices();
    REQUIRE(indices.size() == 48);
    CHECK(cfg.NumVisits() == 48);

    std::vector<int> expected;
    for (int i = 0; i < 6; ++i) expected.push_back(i);
    for (int p = 0; p < 3; ++p) {
      for (int i = 6; i < 18; ++i) expected.push_back(i);
    }
    for (int i = 18; i < 24; ++i) expected.push_back(i);
    CHECK(indices == expected);
  }

  TEST_CASE("single pass loop") {
    auto path = WriteTempFile("onepass.json", kFullConfig);
    auto cfg = ModelConfig::Load(path);
    cfg.loop.num_passes = 1;
    auto indices = cfg.LayerIndices();
    CHECK(indices.size() == 24);
    for (int i = 0; i < 24; ++i) CHECK(indices[i] == i);
  }

  TEST_CASE("real oracle config parses") {
    std::string path;
    for (const std::string& candidate :
         {"oracle/config.json", "../../oracle/config.json", "../oracle/config.json"}) {
      std::ifstream f(candidate);
      if (f.good()) {
        path = candidate;
        break;
      }
    }
    if (path.empty()) return;
    auto cfg = ModelConfig::Load(path);
    CHECK(cfg.hidden_size == 2304);
    CHECK(cfg.num_layers == 24);
    CHECK(cfg.NumVisits() == 48);
    CHECK(cfg.LayerIsSliding(5) == false);
    CHECK(cfg.LayerIsSliding(0) == true);
  }
}
