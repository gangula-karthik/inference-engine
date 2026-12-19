#pragma once
#include <vector>
#include "cache/kv_cache.h"
#include "mlx/mlx.h"

namespace mx = mlx::core;

// A step's sequences are packed along the token axis into one (1, N, ...)
// batch: every per-token op (projections, norms, MoE, lm_head) runs once over
// all N rows, and only the stateful parts (KV append + attention, short-conv
// state) run per sequence on that sequence's rows.
struct Segment {
    int start;
    int length;
    CacheView* cache;
};

// Rows [start, start + length) of a along axis 1; the array itself when the
// segment covers all of it, so single-sequence graphs stay unsliced.
inline mx::array Rows(const mx::array& a, const Segment& s) {
    if (s.start == 0 && s.length == a.shape(1)) return a;
    mx::Shape lo(a.ndim(), 0);
    mx::Shape hi = a.shape();
    lo[1] = s.start;
    hi[1] = s.start + s.length;
    return mx::slice(a, lo, hi);
}

// Runs f on every segment and concatenates the results along axis 1.
template <typename F>
mx::array ForEachSegment(const std::vector<Segment>& segs, F&& f) {
    if (segs.size() == 1) return f(segs.front());
    std::vector<mx::array> parts;
    parts.reserve(segs.size());
    for (const Segment& s : segs) parts.push_back(f(s));
    return mx::concatenate(parts, 1);
}
