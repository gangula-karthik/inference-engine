#include "model/sconv.h"

#include <cmath>
#include <stdexcept>

namespace {

mx::array ConvStateOrZeros(CacheView& cache, int visit, int idx, int batch,
                           int width, int channels) {
    mx::array& slot = cache.ConvState(visit, idx);
    if (slot.size() == 0) {
        slot = mx::zeros({batch, width, channels}, mx::float32);
    }
    return slot;
}

}  // namespace

mx::array ShortConvolution(const mx::array& x, const mx::array& weight,
                           CacheView& cache, int visit, int idx) {
    const int batch = x.shape(0);
    const int length = x.shape(1);
    const int channels = x.shape(2);
    const int kernel = weight.shape(1);
    const int width = kernel - 1;

    mx::array state = ConvStateOrZeros(cache, visit, idx, batch, width, channels);
    mx::array xf = mx::astype(x, mx::float32);
    mx::array context = mx::concatenate({state, xf}, 1);
    mx::array next = mx::slice(context, {0, length, 0},
                               {batch, length + width, channels});
    next.eval();
    cache.ConvState(visit, idx) = next;

    mx::array out = mx::conv1d(context, mx::astype(weight, mx::float32),
                               /*stride=*/1, /*padding=*/0, /*dilation=*/1,
                               /*groups=*/channels);
    mx::array scaled = mx::divide(
        mx::add(out, xf),
        mx::array(std::sqrt(static_cast<double>(kernel) + 1.0), mx::float32));
    return mx::astype(scaled, x.dtype());
}

mx::array DynamicShortConvolution(const mx::array& x,
                                  const mx::array& dynamic_input,
                                  const mx::array& weight_proj,
                                  const mx::array& static_weight, int num_heads,
                                  CacheView& cache, int visit, int idx) {
    const int batch = x.shape(0);
    const int length = x.shape(1);
    const int channels = x.shape(2);
    const int kernel = static_weight.shape(0);
    const int width = kernel - 1;

    // nn.Linear: dynamic_input @ weight_proj.T -> (b, L, num_heads * k)
    mx::array dyn = mx::matmul(
        dynamic_input, mx::transpose(weight_proj, {1, 0}));

    mx::array state = ConvStateOrZeros(cache, visit, idx, batch, width, channels);
    mx::array xf = mx::astype(x, mx::float32);
    mx::array context = mx::concatenate({state, xf}, 1);
    mx::array next = mx::slice(context, {0, length, 0},
                               {batch, length + width, channels});
    next.eval();
    cache.ConvState(visit, idx) = next;

    mx::array dynamic = mx::reshape(
        mx::astype(dyn, mx::float32),
        {batch, length, num_heads, 1, kernel});
    // static_weight.T: (C, k) -> (num_heads, C/num_heads, k)
    mx::array base = mx::reshape(mx::transpose(static_weight, {1, 0}),
                                 {num_heads, channels / num_heads, kernel});
    mx::array weights = mx::add(base, dynamic);

    // weights: (b, L, num_heads, channels / num_heads, kernel)
    mx::array out = mx::zeros({batch, length, num_heads, channels / num_heads},
                              mx::float32);
    for (int lag = 0; lag < kernel; ++lag) {
        int start = kernel - 1 - lag;
        mx::array values = mx::reshape(
            mx::slice(context, {0, start, 0},
                      {batch, start + length, channels}),
            out.shape());
        mx::array tap = mx::reshape(
            mx::slice(weights,
                      {0, 0, 0, 0, lag},
                      {batch, length, num_heads,
                       channels / num_heads, lag + 1}),
            out.shape());
        out = mx::add(out, mx::multiply(values, tap));
    }
    mx::array scaled = mx::divide(
        mx::add(mx::reshape(out, x.shape()), xf),
        mx::array(std::sqrt(2.0 * static_cast<double>(kernel) + 1.0),
                  mx::float32));
    return mx::astype(scaled, x.dtype());
}
