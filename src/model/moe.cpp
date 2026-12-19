#include "model/moe.h"

#include <vector>

namespace {

// nvfp4 global scales: gather_qmm takes the per-expert absmax factor, which is
// weight_scale_2 * (448 * 6) (fp8 e4m3 max times fp4 e2m1 max), as the
// reference's ScaledQuantizedSwitchLinear passes it.
constexpr float kNvfp4AbsmaxFactor = 2688.0f;

// Routes are sorted by expert once there are at least this many (b * L * k),
// matching mlx-vlm's SwitchGLU; below it the unsorted kernel is used. The two
// paths round differently, so the threshold is part of reference parity.
constexpr int kSortThreshold = 64;

mx::array SoftcappedSwiGLU(const mx::array& up, const mx::array& gate,
                           float gate_cap, float up_cap) {
    // tanh(g/gc)*gc * sigmoid(g) * tanh(u/uc)*uc in fp32, fused by compile.
    static auto act = mx::compile([](const std::vector<mx::array>& in) {
        mx::array g = mx::astype(in[1], mx::float32);
        mx::array u = mx::astype(in[0], mx::float32);
        const mx::array& gc = in[2];
        const mx::array& uc = in[3];
        mx::array out = mx::multiply(
            mx::multiply(mx::multiply(mx::tanh(mx::divide(g, gc)), gc), mx::sigmoid(g)),
            mx::multiply(mx::tanh(mx::divide(u, uc)), uc));
        return std::vector<mx::array>{mx::astype(out, in[1].dtype())};
    });
    return act({up, gate, mx::array(gate_cap, mx::float32),
                mx::array(up_cap, mx::float32)})[0];
}

}  // namespace

SparseMoE::SparseMoE(const ModelConfig& config, const Weights& weights,
                     int layer_idx)
    : weights_(weights),
      prefix_("language_model.model.layers." + std::to_string(layer_idx) + "."),
      switch_(prefix_ + "mlp.switch_mlp."),
      n_experts_(config.n_routed_experts),
      top_k_(config.num_experts_per_tok),
      hidden_(config.hidden_size),
      route_scale_(config.route_scale),
      gate_cap_(config.mlp_gate_softcap),
      up_cap_(config.mlp_up_softcap) {}

static bool GatherQmmSupports(const QuantInfo& q) {
    if (q.mode == "affine")
        return (q.group_size == 32 || q.group_size == 64 || q.group_size == 128) &&
               (q.bits >= 2 && q.bits <= 8 && q.bits != 7);
    if (q.mode == "nvfp4") return q.group_size == 16 && q.bits == 4;
    if (q.mode == "mxfp4") return q.group_size == 32 && q.bits == 4;
    if (q.mode == "mxfp8") return q.group_size == 32 && q.bits == 8;
    return false;
}

mx::array SparseMoE::Project(const std::string& name, const mx::array& x,
                             const mx::array& indices, bool sorted) const {
    const std::string path = switch_ + name;
    const mx::array& w = weights_.Raw(path + ".weight");
    const QuantInfo& q = weights_.Quant(path);
    const bool packed_w = w.dtype() == mx::uint32 || w.dtype() == mx::uint8;
    if (!q.quantized() || !packed_w || !GatherQmmSupports(q)) {
        // bf16 experts, or a packing the fused kernel lacks: Get() dequantizes
        // (and caches) the whole expert stack once.
        const mx::array& dense = weights_.Get(path + ".weight");
        return mx::gather_mm(x, mx::swapaxes(dense, -1, -2), std::nullopt,
                             indices, sorted);
    }
    mx::array packed = w.dtype() == mx::uint32 ? w : mx::view(w, mx::uint32);
    const mx::array& scales = weights_.Get(path + ".scales");
    std::optional<mx::array> biases;
    if (q.mode == "affine" && weights_.Has(path + ".biases"))
        biases = weights_.Get(path + ".biases");
    std::optional<mx::array> expert_scale;
    if (q.mode == "nvfp4" && weights_.Has(path + ".weight_scale_2")) {
        expert_scale = mx::broadcast_to(
            mx::reshape(mx::astype(weights_.Get(path + ".weight_scale_2"),
                                   mx::float32),
                        {-1}),
            {n_experts_});
    }
    if (expert_scale && mx::default_device() == mx::Device::cpu) {
        // gather_qmm's global_scale is GPU-only: scale each route's output by
        // its expert's factor instead (rounds once more, in fp32).
        mx::array out = mx::gather_qmm(x, packed, scales, biases, std::nullopt,
                                       indices, true, q.group_size, q.bits,
                                       q.mode, std::nullopt, sorted);
        mx::array per_route = mx::take(*expert_scale, indices, 0);
        mx::Shape shape = per_route.shape();
        shape.push_back(1);
        shape.push_back(1);
        return mx::astype(
            mx::multiply(mx::astype(out, mx::float32), mx::reshape(per_route, shape)),
            out.dtype());
    }
    std::optional<mx::array> global_scale;
    if (expert_scale)
        global_scale = mx::multiply(*expert_scale,
                                    mx::array(kNvfp4AbsmaxFactor, mx::float32));
    return mx::gather_qmm(x, packed, scales, biases, std::nullopt, indices,
                          /*transpose=*/true, q.group_size, q.bits, q.mode,
                          global_scale, sorted);
}

mx::array SparseMoE::Forward(const mx::array& x) const {
    const int b = x.shape(0);
    const int length = x.shape(1);
    const int rows = b * length;

    // Router: sigmoid(x.f32 @ gate.f32.T), top-k by score + correction bias,
    // weights renormalized over the chosen k and scaled. All on the GPU.
    if (!gate_f32_)
        gate_f32_ = mx::astype(weights_.Get(prefix_ + "mlp.gate_weight"), mx::float32);
    const mx::array& bias = weights_.Get(prefix_ + "mlp.e_score_correction_bias");
    mx::array scores = mx::sigmoid(mx::matmul(
        mx::astype(x, mx::float32), mx::transpose(*gate_f32_, {1, 0})));  // (b, L, E)
    mx::array indices = mx::slice(
        mx::argpartition(mx::negative(mx::add(scores, bias)), top_k_ - 1, -1),
        {0, 0, 0}, {b, length, top_k_});                                   // (b, L, k)
    mx::array route_w = mx::take_along_axis(scores, indices, -1);
    route_w = mx::multiply(
        mx::divide(route_w, mx::add(mx::sum(route_w, std::vector<int>{-1}, true),
                                    mx::array(1e-20f, mx::float32))),
        mx::array(static_cast<float>(route_scale_), mx::float32));

    // SwitchGLU over (row, route) pairs.
    mx::array xe = mx::expand_dims(x, {-2, -3});                           // (b, L, 1, 1, H)
    mx::array idx = mx::astype(indices, mx::uint32);
    const bool sorted = rows * top_k_ >= kSortThreshold;
    std::optional<mx::array> inv_order;
    if (sorted) {
        mx::array flat = mx::reshape(idx, {-1});
        mx::array order = mx::argsort(flat);
        inv_order = mx::argsort(order);
        xe = mx::take(mx::reshape(xe, {rows, 1, hidden_}),
                      mx::floor_divide(order, mx::array(top_k_, mx::uint32)), 0);
        idx = mx::take(flat, order, 0);                                    // (rows*k)
    }
    mx::array up = Project("up_proj", xe, idx, sorted);
    mx::array gate = Project("gate_proj", xe, idx, sorted);
    mx::array act = SoftcappedSwiGLU(up, gate, static_cast<float>(gate_cap_),
                                     static_cast<float>(up_cap_));
    mx::array out = Project("down_proj", act, idx, sorted);
    if (sorted) out = mx::take(out, *inv_order, 0);                        // (rows*k, 1, H)
    out = mx::reshape(out, {b, length, top_k_, hidden_});

    // Combine routes in fp32, as the reference does.
    mx::array combined = mx::sum(
        mx::multiply(mx::astype(out, mx::float32), mx::expand_dims(route_w, -1)),
        std::vector<int>{-2});
    return mx::astype(combined, out.dtype());
}
