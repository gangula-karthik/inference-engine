#include "model/dequant.h"

#include <cmath>
#include <vector>

namespace {

mx::array UnpackBits(const mx::array& packed, int bits) {
  std::vector<mx::array> parts;
  for (int start = 0; start < 32; start += bits) {
    auto shifted = mx::right_shift(
        mx::left_shift(packed, mx::array(32 - (start + bits), mx::uint32)),
        mx::array(32 - bits, mx::uint32));
    parts.push_back(mx::expand_dims(shifted, -1));
  }
  return mx::concatenate(parts, -1);
}

mx::array ReshapeGroups(const mx::array& w, int group_size) {
  // w is unpacked: orig_shape + [32/bits]. Regroup as MLX does:
  // orig_shape[:-1] + [-1, group_size].
  const auto& shape = w.shape();
  mx::Shape out(shape.begin(), shape.end() - 2);
  out.push_back(-1);
  out.push_back(group_size);
  return mx::reshape(w, out);
}

mx::array Lut(const std::vector<float>& values) {
  return mx::array(values.data(), {static_cast<int>(values.size())},
                   mx::float32);
}

float DecodeE4M3(uint8_t b) {
  int exp = (b >> 3) & 0xF;
  int man = b & 0x7;
  float mag;
  if (exp == 0) {
    mag = (man / 8.0f) * 0.015625f;
  } else if (exp == 15 && man == 7) {
    mag = std::nanf("");
  } else {
    mag = (1.0f + man / 8.0f) * std::ldexp(1.0f, exp - 7);
  }
  return (b & 0x80) ? -mag : mag;
}

float DecodeE8M0(uint8_t s) {
  if (s == 0xFF) {
    return std::nanf("");
  }
  return std::ldexp(1.0f, static_cast<int>(s) - 127);
}

mx::array ByteLut(float (*decode)(uint8_t)) {
  std::vector<float> values(256);
  for (int i = 0; i < 256; ++i) {
    values[i] = decode(static_cast<uint8_t>(i));
  }
  return Lut(values);
}

mx::array Fp4Lut() {
  return Lut({0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
              -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f});
}

}  // namespace

mx::array DequantizePacked(const mx::array& packed, int bits) {
  return mx::astype(UnpackBits(packed, bits), mx::uint8);
}

mx::array DequantizeAffine(const mx::array& packed, const mx::array& scales,
                           const mx::array& biases, int group_size, int bits) {
  auto w = UnpackBits(packed, bits);
  w = ReshapeGroups(w, group_size);
  w = mx::astype(w, scales.dtype());
  w = mx::multiply(w, mx::expand_dims(scales, -1));
  w = mx::add(w, mx::expand_dims(biases, -1));
  auto out_shape = scales.shape();
  out_shape.back() = -1;
  return mx::reshape(w, out_shape);
}

mx::array DequantizeMX(const mx::array& packed, const mx::array& scales,
                       int group_size, int bits) {
  auto q = ReshapeGroups(UnpackBits(packed, bits), group_size);

  auto scale_lut = group_size == 16 ? ByteLut(DecodeE4M3) : ByteLut(DecodeE8M0);
  auto s = mx::take(scale_lut, mx::astype(scales, mx::uint32));

  mx::array values =
      bits == 4 ? mx::take(Fp4Lut(), q) : mx::take(ByteLut(DecodeE4M3), q);

  auto out = mx::multiply(values, mx::expand_dims(s, -1));
  const auto& shape = out.shape();
  mx::Shape out_shape(shape.begin(), shape.end() - 2);
  out_shape.push_back(-1);
  return mx::astype(mx::reshape(out, out_shape), mx::bfloat16);
}
