#pragma once
#include <optional>
#include <string>
#include <vector>
#include "core/types.h"

struct LoopConfig {
    int core_start = 6;
    int core_end = 18;
    int num_passes = 3;
};

struct ModelConfig {
    int hidden_size = 2304;
    int num_layers = 24;
    int vocab_size = 201024;
    int unpadded_vocab_size = 200058;
    int num_attention_heads = 24;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int d_rel = 16;
    int rel_extent = 1024;
    double log_scaling_n_floor = 8192;
    double log_scaling_alpha = 0.1;
    double rms_norm_eps = 1e-6;
    bool use_value_norm_no_gamma = true;
    double qk_l2_clip_threshold = 22.627416997969522;
    double rel_l2_clip_threshold = 8.0;
    std::vector<int> local_layer_ids;
    int sconv_kernel_size = 4;
    double final_logit_softcapping = 30.0;
    int sliding_window_size = 1024;
    int n_layers_per_attn_res_block = 6;
    bool attn_res_normalize_values = true;
    int n_routed_experts = 128;
    int num_experts_per_tok = 8;
    int intermediate_size = 1152;
    double mlp_gate_softcap = 4.0;
    double mlp_up_softcap = 25.0;
    double route_scale = 8.0;
    LoopConfig loop;
    TokenId eos_token_id = 200006;

    static ModelConfig Load(const std::string& path);
    bool LayerIsSliding(int layer_idx) const;
    std::vector<int> LayerIndices() const;
    int NumVisits() const;
    int GlobalVisits() const;
};
