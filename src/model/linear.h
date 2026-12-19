#pragma once
#include <optional>
#include <string>
#include "mlx/mlx.h"
#include "model/weights.h"

namespace mx = mlx::core;

// x @ W.T for the checkpoint weight `path` (no ".weight" suffix). Packed
// weights stay packed: quantized_matmul reads the 4-bit data directly, so
// they are never dequantized into a resident bf16 copy and decode reads a
// quarter of the bytes. Dense weights use a plain matmul.
inline mx::array QLinear(const Weights& w, const std::string& path, const mx::array& x) {
    const mx::array& raw = w.Raw(path + ".weight");
    const QuantInfo& q = w.Quant(path);
    if (q.quantized() && (raw.dtype() == mx::uint32 || raw.dtype() == mx::uint8)) {
        std::optional<mx::array> biases;
        if (w.Has(path + ".biases")) biases = w.Get(path + ".biases");
        return mx::quantized_matmul(x, raw, w.Get(path + ".scales"), biases,
                                    /*transpose=*/true, q.group_size, q.bits, q.mode);
    }
    return mx::matmul(x, mx::transpose(w.Get(path + ".weight"), {1, 0}));
}

// Rows `ids` of the embedding table `path`, dequantizing only those rows
// (the same values as dequantizing the whole table, then gathering).
inline mx::array QEmbedding(const Weights& w, const std::string& path, const mx::array& ids) {
    const mx::array& raw = w.Raw(path + ".weight");
    const QuantInfo& q = w.Quant(path);
    if (q.quantized() && q.mode == "affine" &&
        (raw.dtype() == mx::uint32 || raw.dtype() == mx::uint8)) {
        const mx::array& scales = w.Get(path + ".scales");
        std::optional<mx::array> biases;
        if (w.Has(path + ".biases")) biases = mx::take(w.Get(path + ".biases"), ids, 0);
        return mx::dequantize(mx::take(raw, ids, 0), mx::take(scales, ids, 0), biases,
                              q.group_size, q.bits, q.mode);
    }
    return mx::take(w.Get(path + ".weight"), ids, 0);
}
