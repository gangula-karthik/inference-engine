#pragma once
#include <cmath>
#include <vector>
#include "mlx/mlx.h"

namespace mx = mlx::core;

namespace fwd {

// l2_clip(x, threshold, scale=None):
//   xf = x.astype(f32); if scale: xf *= scale.astype(f32)
//   norm = sqrt(sum(square(xf), -1, keepdims))
//   (xf * minimum(threshold / (norm + 1e-6), 1.0)).astype(x.dtype)
inline mx::array L2Clip(const mx::array& x, double threshold,
                        const mx::array* scale = nullptr) {
    // Compiled once into a fused kernel; the threshold is an input so one
    // compiled function serves every call site.
    static auto clip = mx::compile([](const std::vector<mx::array>& in) {
        const mx::array& xf = in[0];
        mx::array norm = mx::sqrt(mx::sum(mx::square(xf), -1, true));
        mx::array factor = mx::minimum(
            mx::divide(in[1], mx::add(norm, mx::array(1e-6f, mx::float32))),
            mx::array(1.0f, mx::float32));
        return std::vector<mx::array>{mx::multiply(xf, factor)};
    });
    const mx::Dtype dtype = x.dtype();
    mx::array xf = mx::astype(x, mx::float32);
    if (scale != nullptr) xf = mx::multiply(xf, mx::astype(*scale, mx::float32));
    return mx::astype(
        clip({xf, mx::array(static_cast<float>(threshold), mx::float32)})[0], dtype);
}

// tanh(logits / cap) * cap
inline mx::array Softcap(const mx::array& logits, double cap) {
    return mx::multiply(
        mx::tanh(mx::divide(logits, mx::array(static_cast<float>(cap),
                                              logits.dtype()))),
        mx::array(static_cast<float>(cap), logits.dtype()));
}

// nn.RMSNorm: mx.fast.rms_norm(x, weight, eps)
inline mx::array RmsNorm(const mx::array& x, const mx::array& weight,
                         double eps) {
    return mx::fast::rms_norm(x, weight, static_cast<float>(eps));
}

// mx.fast.rms_norm(x, None, eps)
inline mx::array RmsNormNoGamma(const mx::array& x, double eps) {
    return mx::fast::rms_norm(x, std::nullopt, static_cast<float>(eps));
}

// _attention_residual(states, query, normalize_values):
//   states: stacked (b, L, n, D); query: (nq, D) or (D,)
//   keys = fast.rms_norm(states.f32, None, 1e-6)
//   scores = (keys @ query.reshape(-1, D).T) * D ** -0.5
//   weights = softmax(scores, axis=-2).swapaxes(-1, -2)
//   return weights @ (keys if normalize_values else states)
mx::array AttentionResidual(const std::vector<mx::array>& states,
                            const mx::array& query, bool normalize_values);

}  // namespace fwd
