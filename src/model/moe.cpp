#include "model/moe.h"

#include <cmath>
#include <cstdint>
#include <vector>

#include "model/dequant.h"

SparseMoE::SparseMoE(const ModelConfig& config, const Weights& weights,
                     int layer_idx)
    : weights_(weights),
      prefix_("language_model.model.layers." + std::to_string(layer_idx) + "."),
      n_experts_(config.n_routed_experts),
      top_k_(config.num_experts_per_tok),
      hidden_(config.hidden_size),
      route_scale_(config.route_scale),
      gate_cap_(config.mlp_gate_softcap),
      up_cap_(config.mlp_up_softcap) {}

mx::array SparseMoE::Forward(const mx::array& x) const {
    const int b = x.shape(0);
    const int length = x.shape(1);
    const int rows = b * length;
    mx::array flat_x = mx::reshape(x, {rows, hidden_});
    const std::string sw = prefix_ + "mlp.switch_mlp.";

    // Router: sigmoid(x.f32 @ gate_weight.f32.T), fp32 throughout.
    mx::array gate_w = weights_.Get(prefix_ + "mlp.gate_weight");        // (E, H)
    mx::array gate_bias = weights_.Get(prefix_ + "mlp.e_score_correction_bias");
    gate_w.eval();
    gate_bias.eval();
    mx::array scores = mx::sigmoid(mx::matmul(
        mx::astype(flat_x, mx::float32),
        mx::transpose(mx::astype(gate_w, mx::float32), {1, 0})));        // (N, E)
    // argpartition returns the full (N, E) ranking; slice() below yields a
    // 2-D strided view whose raw data() cannot be read flat, so the CPU
    // grouping reads the contiguous full output with an explicit stride.
    mx::array ranked = mx::argpartition(
        mx::negative(mx::add(scores, gate_bias)), top_k_ - 1, -1);         // (N, E)
    mx::array indices = mx::slice(ranked, {0, 0}, {rows, top_k_});         // (N, k)
    mx::array route_w = mx::take_along_axis(scores, indices, -1);        // (N, k)
    route_w = mx::multiply(
        mx::divide(route_w,
                   mx::add(mx::sum(route_w, std::vector<int>{-1}, true),
                           mx::array(1e-20f, mx::float32))),
        mx::array(static_cast<float>(route_scale_), mx::float32));

    // Group the (row, slot) routes by expert on the CPU.
    ranked.eval();
    const int slots = rows * top_k_;
    const uint32_t* ranked_data = ranked.data<uint32_t>();
    std::vector<std::vector<int32_t>> expert_slots(n_experts_);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < top_k_; ++k) {
            expert_slots[ranked_data[r * n_experts_ + k]].push_back(
                r * top_k_ + k);
        }
    }
    std::vector<int32_t> all_pos;
    std::vector<int32_t> all_rows;
    all_pos.reserve(slots);
    all_rows.reserve(slots);
    for (int e = 0; e < n_experts_; ++e) {
        for (int32_t s : expert_slots[e]) {
            all_pos.push_back(s);
            all_rows.push_back(s / top_k_);
        }
    }
    const bool any_route = !all_pos.empty();
    mx::array pos_arr = mx::array(all_pos.data(),
                                  {static_cast<int>(all_pos.size())},
                                  mx::int32);
    mx::array row_arr = mx::array(all_rows.data(),
                                  {static_cast<int>(all_rows.size())},
                                  mx::int32);
    mx::array flat_w = mx::reshape(route_w, {slots});

    if (!any_route) {
        return mx::zeros_like(x);
    }

    // Per-expert weights: unquantized (bf16) tensors are sliced directly;
    // packed ones are dequantized one expert at a time.
    const mx::array& gate_packed = weights_.Raw(sw + "gate_proj.weight");
    const mx::array& up_packed = weights_.Raw(sw + "up_proj.weight");
    const mx::array& down_packed = weights_.Raw(sw + "down_proj.weight");
    const bool packed_quant =
        gate_packed.dtype() == mx::uint32 || gate_packed.dtype() == mx::uint8;
    const QuantInfo& q13 = weights_.Quant(sw + "gate_proj");
    const QuantInfo& q2 = weights_.Quant(sw + "down_proj");

    mx::array out = mx::zeros({rows, hidden_}, mx::float32);
    int cursor = 0;
    for (int e = 0; e < n_experts_; ++e) {
        const int n = static_cast<int>(expert_slots[e].size());
        if (n == 0) continue;
        mx::array xe = mx::take(flat_x, mx::slice(
            row_arr, {cursor}, {cursor + n}), 0);                        // (n, H)

        std::vector<mx::array> w;
        if (!packed_quant) {
            w = {mx::take(gate_packed, e, 0), mx::take(up_packed, e, 0),
                 mx::take(down_packed, e, 0)};
        } else {
            auto dequant = [&](const mx::array& packed, const std::string& path,
                               const QuantInfo& q) {
                mx::array packed_e = mx::take(packed, e, 0);
                const mx::array& scales = weights_.Get(path + ".scales");
                mx::array scales_e = mx::take(scales, e, 0);
                mx::array biases_e =
                    weights_.Has(path + ".biases")
                        ? mx::take(weights_.Get(path + ".biases"), e, 0)
                        : mx::zeros(scales_e.shape(), scales_e.dtype());
                mx::array out = (q.mode == "affine")
                    ? DequantizeAffine(packed_e, scales_e, biases_e,
                                       q.group_size, q.bits)
                    : DequantizeMX(packed_e, scales_e, q.group_size, q.bits);
                if (weights_.Has(path + ".weight_scale_2")) {
                    const mx::array& gs = weights_.Get(path + ".weight_scale_2");
                    mx::array gs_e = gs.ndim() > 0 ? mx::take(gs, e, 0) : gs;
                    out = mx::astype(
                        mx::multiply(mx::astype(out, mx::float32), gs_e),
                        x.dtype());
                }
                return mx::astype(out, x.dtype());
            };
            w = {dequant(gate_packed, sw + "gate_proj", q13),
                 dequant(up_packed, sw + "up_proj", q13),
                 dequant(down_packed, sw + "down_proj", q2)};
        }
        mx::array wg = w[0], wu = w[1], wd = w[2];

        mx::array g = mx::matmul(xe, mx::transpose(wg, {1, 0}));         // (n, I)
        mx::array u = mx::matmul(xe, mx::transpose(wu, {1, 0}));         // (n, I)
        // SoftcappedSwiGLU: tanh(gate/cap)*cap*sigmoid(gate)*tanh(up/cap)*cap
        mx::array gf = mx::astype(g, mx::float32);
        mx::array uf = mx::astype(u, mx::float32);
        mx::array act = mx::astype(
            mx::multiply(
                mx::multiply(
                    mx::multiply(
                        mx::tanh(mx::divide(
                            gf, mx::array(static_cast<float>(gate_cap_),
                                          mx::float32))),
                        mx::array(static_cast<float>(gate_cap_),
                                  mx::float32)),
                    mx::sigmoid(gf)),
                mx::multiply(
                    mx::tanh(mx::divide(
                        uf, mx::array(static_cast<float>(up_cap_),
                                      mx::float32))),
                    mx::array(static_cast<float>(up_cap_), mx::float32))),
            g.dtype());
        mx::array y = mx::matmul(act, mx::transpose(wd, {1, 0}));        // (n, H)

        // Weighted scatter-add of this expert's rows (fp32 accumulation).
        mx::array w_e = mx::take(flat_w, mx::slice(
            pos_arr, {cursor}, {cursor + n}), 0);                        // (n,)
        mx::array r_e = mx::slice(row_arr, {cursor}, {cursor + n});
        mx::array idx2 = mx::broadcast_to(mx::reshape(r_e, {n, 1}),
                                          {n, hidden_});
        mx::array updates = mx::multiply(mx::astype(y, mx::float32),
                                         mx::reshape(w_e, {n, 1}));
        out = mx::scatter_add_axis(out, idx2, updates, 0);
        cursor += n;
    }

    return mx::reshape(mx::astype(out, x.dtype()), {b, length, hidden_});
}
