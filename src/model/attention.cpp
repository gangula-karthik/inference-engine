#include "model/attention.h"

#include <cmath>

#include "model/ops.h"
#include "model/sconv.h"

namespace {

// nn.Linear without bias: x @ weight.T
mx::array Linear(const mx::array& x, const mx::array& weight) {
    return mx::matmul(x, mx::transpose(weight, {1, 0}));
}

}  // namespace

Attention::Attention(const ModelConfig& config, const Weights& weights,
                     int layer_idx)
    : weights_(weights),
      prefix_("language_model.model.layers." + std::to_string(layer_idx) + "."),
      is_sliding_(config.LayerIsSliding(layer_idx)),
      n_heads_(config.num_attention_heads),
      n_kv_(config.num_key_value_heads),
      head_dim_(config.head_dim),
      d_rel_(config.d_rel),
      sliding_(is_sliding_ ? config.sliding_window_size : 0),
      rel_extent_(is_sliding_ ? sliding_ : config.rel_extent),
      qk_threshold_(config.qk_l2_clip_threshold),
      rel_threshold_(config.rel_l2_clip_threshold),
      log_floor_(config.log_scaling_n_floor),
      log_alpha_(config.log_scaling_alpha),
      eps_(config.rms_norm_eps),
      value_norm_(config.use_value_norm_no_gamma) {}

mx::array Attention::Forward(const mx::array& x, const mx::array& key_input,
                             const mx::array& value_input, CacheView& cache,
                             int visit) const {
    const int b = x.shape(0);
    const int length = x.shape(1);
    const std::string a = prefix_ + "self_attn.";
    auto w = [&](const std::string& leaf) { return weights_.Get(a + leaf); };

    mx::array k = Linear(key_input, w("k_proj.weight"));
    mx::array v = Linear(value_input, w("v_proj.weight"));
    if (is_sliding_) {
        k = ShortConvolution(k, w("k_sconv.conv.weight"), cache, visit, 0);
        v = ShortConvolution(v, w("v_sconv.conv.weight"), cache, visit, 1);
    } else {
        k = DynamicShortConvolution(k, key_input, w("k_sconv.weight_proj.weight"),
                                    w("k_sconv.static_weight"), n_kv_, cache,
                                    visit, 0);
        v = DynamicShortConvolution(v, value_input,
                                    w("v_sconv.weight_proj.weight"),
                                    w("v_sconv.static_weight"), n_kv_, cache,
                                    visit, 1);
    }

    mx::array qp = Linear(x, w("q_proj.weight"));
    mx::array rp = Linear(x, w("r_proj.weight"));
    mx::array q_scale = w("q_scale");
    mx::array rel_scale = w("rel_scale");

    mx::array q = fwd::L2Clip(
        mx::reshape(qp, {b, length, n_heads_, head_dim_}), qk_threshold_,
        &q_scale);
    k = fwd::L2Clip(mx::reshape(k, {b, length, n_kv_, head_dim_}),
                    qk_threshold_);
    v = mx::reshape(v, {b, length, n_kv_, head_dim_});
    if (value_norm_) {
        v = mx::astype(
            mx::fast::rms_norm(mx::astype(v, mx::float32), std::nullopt,
                               static_cast<float>(eps_)),
            x.dtype());
    }
    mx::array r = fwd::L2Clip(mx::reshape(rp, {b, length, n_heads_, d_rel_}),
                              rel_threshold_, &rel_scale);

    if (!is_sliding_ && log_floor_ > 0) {
        const int offset = cache.Offset(visit);
        mx::array positions =
            mx::astype(mx::add(mx::arange(length), mx::array(offset + 1)),
                       mx::float32);
        mx::array ratio = mx::divide(positions, mx::array(
                                 static_cast<float>(log_floor_),
                                 mx::float32));
        mx::array tau = mx::add(
            mx::array(1.0f, mx::float32),
            mx::multiply(mx::array(static_cast<float>(log_alpha_), mx::float32),
                         mx::log(mx::maximum(ratio,
                                             mx::array(1.0f, mx::float32)))));
        mx::array tau4 = mx::reshape(tau, {length, 1, 1});
        q = mx::astype(mx::multiply(mx::astype(q, mx::float32), tau4),
                       q.dtype());
        r = mx::astype(mx::multiply(mx::astype(r, mx::float32), tau4),
                       r.dtype());
    }

    q = mx::transpose(q, {0, 2, 1, 3});

    const int kv_channels = n_kv_ * head_dim_;
    KvPair hist = cache.Append(
        visit, mx::reshape(k, {b, length, kv_channels}),
        mx::reshape(v, {b, length, kv_channels}));
    v = mx::transpose(v, {0, 2, 1, 3});
    const int total = hist.k.shape(1);
    int size = total;
    int start = 0;
    if (is_sliding_ && total > sliding_) {
        start = total - sliding_;
        size = sliding_;
    }
    auto history = [&](const mx::array& h) {
        return mx::transpose(
            mx::reshape(
                mx::slice(h, {0, start, 0}, {b, total, kv_channels}),
                {b, size, n_kv_, head_dim_}),
            {0, 2, 1, 3});
    };
    k = history(hist.k);
    v = history(hist.v);

    // Banded additive mask (b, H, L, size), then the sink column.
    mx::array proj = mx::astype(w("rel_proj"), x.dtype());  // (d_rel, extent)
    // dist[i, j] = i + (size - length) - j
    mx::array dist = mx::subtract(
        mx::reshape(mx::add(mx::arange(length), mx::array(size - length)),
                    {length, 1}),
        mx::reshape(mx::arange(size), {1, size}));
    // Rel logits table (b, L, H, rel_extent), fp32 accumulation like the
    // kernel, rounded to the rel dtype.
    mx::array table = mx::matmul(r, proj);  // (b, L, H, extent)
    mx::array idx = mx::clip(
        dist, mx::array(0, mx::int32),
        mx::array(rel_extent_ - 1, mx::int32));
    mx::array idx4 = mx::broadcast_to(mx::reshape(idx, {1, length, 1, size}),
                                      {b, length, n_heads_, size});
    mx::array gathered = mx::take_along_axis(table, idx4, -1);
    mx::array cond = mx::less(dist, mx::array(0));
    if (sliding_ > 0) {
        cond = mx::logical_or(
            cond, mx::greater_equal(dist, mx::array(sliding_)));
    }
    mx::array cond4 = mx::broadcast_to(mx::reshape(cond, {1, length, 1, size}),
                                       {b, length, n_heads_, size});
    mx::array near4 = mx::broadcast_to(
        mx::reshape(mx::less(dist, mx::array(rel_extent_)),
                    {1, length, 1, size}),
        {b, length, n_heads_, size});
    mx::array values = mx::where(near4, gathered, mx::zeros({}, table.dtype()));
    mx::array mask = mx::where(cond4, mx::array(-1e30f, table.dtype()), values);
    mask = mx::transpose(mask, {0, 2, 1, 3});  // (b, H, L, size)

    mx::array sinks = mx::reshape(
        mx::transpose(Linear(x, w("sink_proj.weight")), {0, 2, 1}),
        {b, n_heads_, length, 1});
    mask = mx::concatenate({mask, sinks}, -1);  // (b, H, L, size + 1)

    auto zero_row = [&]() {
        return mx::zeros({b, n_kv_, 1, head_dim_}, k.dtype());
    };
    k = mx::concatenate({k, zero_row()}, 2);
    v = mx::concatenate({v, zero_row()}, 2);

    mx::array out = mx::fast::scaled_dot_product_attention(
        q, k, v, static_cast<float>(std::pow(head_dim_, -0.5)),
        /*window_size=*/-1, /*mask_mode=*/"", mask);
    out = mx::reshape(mx::transpose(out, {0, 2, 1, 3}), {b, length, -1});
    mx::array gate = Linear(x, w("gate_proj.weight"));
    out = mx::astype(
        mx::multiply(mx::astype(out, mx::float32),
                     mx::sigmoid(mx::astype(gate, mx::float32))),
        x.dtype());
    return Linear(out, w("o_proj.weight"));
}
