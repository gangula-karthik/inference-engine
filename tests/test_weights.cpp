#include <doctest/doctest.h>

#include <sys/stat.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>
#include <vector>

#include "core/model_config.h"
#include "model/dequant.h"
#include "model/safetensors.h"
#include "model/weights.h"

namespace mx = mlx::core;

namespace {

struct RawTensor {
  std::string dtype;
  std::vector<size_t> shape;
  std::vector<uint8_t> data;
};

std::vector<uint8_t> BytesFrom(const void* src, size_t n) {
  const auto* p = static_cast<const uint8_t*>(src);
  return std::vector<uint8_t>(p, p + n);
}

std::vector<uint8_t> F32(const std::vector<float>& v) {
  return BytesFrom(v.data(), v.size() * 4);
}

std::vector<uint8_t> BF16(const std::vector<float>& v) {
  std::vector<uint16_t> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v[i], 4);
    out[i] = static_cast<uint16_t>(bits >> 16);
  }
  return BytesFrom(out.data(), out.size() * 2);
}

std::vector<uint8_t> U32(const std::vector<uint32_t>& v) {
  return BytesFrom(v.data(), v.size() * 4);
}

std::vector<uint8_t> U8(const std::vector<uint8_t>& v) { return v; }

// Element values exactly representable in bf16: 0.25 * i + base.
std::vector<float> Ramp(size_t n, float base = 0.5f) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) {
    v[i] = base + 0.25f * static_cast<float>(i);
  }
  return v;
}

// Packs 8-bit values into uint32 words, 4 per word, element 0 in the LSB to
// match MLX unpack order (start=0 extracts the least significant bits).
std::vector<uint8_t> Pack8(const std::vector<uint8_t>& values) {
  std::vector<uint32_t> words((values.size() + 3) / 4, 0);
  for (size_t i = 0; i < values.size(); ++i) {
    words[i / 4] |= static_cast<uint32_t>(values[i]) << (8 * (i % 4));
  }
  return U32(words);
}

std::string MakeDir(const std::string& name) {
  std::string dir = "/tmp/opencode-test-weights-" + name;
  mkdir(dir.c_str(), 0755);
  return dir;
}

void WriteFileBytes(const std::string& path, const std::vector<uint8_t>& bytes) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

void WriteFileText(const std::string& path, const std::string& text) {
  std::ofstream out(path);
  out << text;
}

void WriteSafetensors(
    const std::string& path,
    const std::vector<std::pair<std::string, RawTensor>>& tensors) {
  std::ostringstream header;
  header << "{";
  uint64_t offset = 0;
  bool first = true;
  for (const auto& [name, t] : tensors) {
    if (!first) header << ",";
    first = false;
    header << "\"" << name << "\":{\"dtype\":\"" << t.dtype
           << "\",\"shape\":[";
    for (size_t i = 0; i < t.shape.size(); ++i) {
      header << (i ? "," : "") << t.shape[i];
    }
    header << "],\"data_offsets\":[" << offset << "," << offset + t.data.size()
           << "]}";
    offset += t.data.size();
  }
  header << "}";
  const std::string json = header.str();

  std::vector<uint8_t> bytes;
  const uint64_t len = json.size();
  for (int i = 0; i < 8; ++i) {
    bytes.push_back(static_cast<uint8_t>(len >> (8 * i)));
  }
  bytes.insert(bytes.end(), json.begin(), json.end());
  for (const auto& [name, t] : tensors) {
    bytes.insert(bytes.end(), t.data.begin(), t.data.end());
  }
  WriteFileBytes(path, bytes);
}

std::vector<float> ToFloats(const mx::array& a) {
  auto f = mx::astype(a, mx::float32);
  f.eval();
  const float* p = f.data<float>();
  return std::vector<float>(p, p + f.size());
}

}  // namespace

TEST_SUITE("weights") {

TEST_CASE("safetensors file round trip") {
  const std::string path = "/tmp/opencode-test-weights-single.safetensors";
  WriteSafetensors(path,
                   {{"a.weight", RawTensor{"BF16", {2, 3}, BF16({1, 2, 3, 4, 5, 6})}},
                    {"b.bias", RawTensor{"F32", {2}, F32({0.5f, -1.5f})}}});
  SafetensorsFile f;
  REQUIRE(f.Open(path));
  const TensorMeta* a = f.Find("a.weight");
  REQUIRE(a != nullptr);
  CHECK(a->dtype == "BF16");
  REQUIRE(a->shape.size() == 2);
  CHECK(a->shape[0] == 2);
  CHECK(a->shape[1] == 3);
  CHECK(f.Find("missing") == nullptr);
  const uint8_t* data = f.Data("b.bias");
  REQUIRE(data != nullptr);
  float v = 0;
  std::memcpy(&v, data, 4);
  CHECK(v == 0.5f);
  std::memcpy(&v, data + 4, 4);
  CHECK(v == -1.5f);
  CHECK(f.Tensors().size() == 2);
}

TEST_CASE("safetensors archive via index") {
  const std::string dir = MakeDir("archive");
  WriteSafetensors(dir + "/shard-a.safetensors",
                   {{"x", RawTensor{"F32", {1}, F32({1.0f})}}});
  WriteSafetensors(dir + "/shard-b.safetensors",
                   {{"y", RawTensor{"F32", {2}, F32({2.0f, 3.0f})}},
                    {"z", RawTensor{"U8", {1}, U8({7})}}});
  WriteFileText(dir + "/model.safetensors.index.json",
                R"({"weight_map": {"x": "shard-a.safetensors",)"
                R"( "y": "shard-b.safetensors", "z": "shard-b.safetensors"}})");
  SafetensorsArchive ar;
  REQUIRE(ar.Open(dir));
  REQUIRE(ar.Find("y") != nullptr);
  REQUIRE(ar.Find("y")->shape.size() == 1);
  CHECK(ar.Find("y")->shape[0] == 2);
  float v = 0;
  std::memcpy(&v, ar.Data("x"), 4);
  CHECK(v == 1.0f);
  std::memcpy(&v, ar.Data("y") + 4, 4);
  CHECK(v == 3.0f);
  CHECK(ar.Data("z")[0] == 7);
  CHECK(ar.Names().size() == 3);
  CHECK(ar.Find("nope") == nullptr);
}

TEST_CASE("safetensors archive single file") {
  const std::string dir = MakeDir("single");
  WriteSafetensors(dir + "/model.safetensors",
                   {{"only", RawTensor{"F32", {1}, F32({9.0f})}}});
  SafetensorsArchive ar;
  REQUIRE(ar.Open(dir));
  float v = 0;
  std::memcpy(&v, ar.Data("only"), 4);
  CHECK(v == 9.0f);
}

TEST_CASE("dequantize packed 4-bit") {
  // Nibbles extracted LSB-first: 0xFEDCBA98 -> 8,9,10,...,15.
  std::vector<uint32_t> words{0xFEDCBA98u};
  auto packed = mx::array(words.data(), {1}, mx::uint32);
  auto unpacked = DequantizePacked(packed, 4);
  CHECK(unpacked.dtype() == mx::uint8);
  auto v = ToFloats(unpacked);
  REQUIRE(v.size() == 8);
  for (int i = 0; i < 8; ++i) CHECK(v[i] == 8 + i);
}

TEST_CASE("dequantize affine 8-bit") {
  // Row 0 words yield [0,1,2,3,4,5,6,7] (LSB-first); row 1 [8..15].
  std::vector<uint32_t> words{0x03020100u, 0x07060504u, 0x0B0A0908u,
                              0x0F0E0D0Cu};
  auto packed = mx::array(words.data(), {2, 2}, mx::uint32);

  std::vector<float> ones(4, 1.0f), quarters(4, 0.25f);
  auto scales =
      mx::astype(mx::array(ones.data(), {2, 2}, mx::float32), mx::bfloat16);
  auto biases =
      mx::astype(mx::array(quarters.data(), {2, 2}, mx::float32), mx::bfloat16);

  auto out = DequantizeAffine(packed, scales, biases, /*group_size=*/4,
                              /*bits=*/8);
  CHECK(out.dtype() == mx::bfloat16);
  CHECK(out.shape() == mx::Shape{2, 8});
  auto v = ToFloats(out);
  REQUIRE(v.size() == 16);
  for (int i = 0; i < 16; ++i) CHECK(v[i] == i + 0.25f);
}

TEST_CASE("dequantize mx fp4 e8m0") {
  // bits=4, group=32 -> 32 values, 1 e8m0 scale. Word 0 codes 7..0
  // (LSB-first) decode to 6,4,3,2,1.5,1,0.5,0. Scale byte 128 -> 2.
  std::vector<uint32_t> words{0x01234567u, 0u, 0u, 0u};
  auto packed = mx::array(words.data(), {1, 4}, mx::uint32);
  std::vector<uint8_t> scale_bytes{128};
  auto scales = mx::array(scale_bytes.data(), {1, 1}, mx::uint8);

  auto out = DequantizeMX(packed, scales, /*group_size=*/32, /*bits=*/4);
  CHECK(out.dtype() == mx::bfloat16);
  CHECK(out.shape() == mx::Shape{1, 32});
  auto v = ToFloats(out);
  REQUIRE(v.size() == 32);
  const float expected8[8] = {12, 8, 6, 4, 3, 2, 1, 0};
  for (int i = 0; i < 8; ++i) CHECK(v[i] == expected8[i]);
  for (int i = 8; i < 32; ++i) CHECK(v[i] == 0.0f);
}

TEST_CASE("dequantize mx fp4 e4m3 scale") {
  // group=16 with e4m3 scale byte: 0x40 = 0x40 -> exp=8, man=0 -> 2^(8-7)=2.
  std::vector<uint32_t> words{0x01234567u, 0u};
  auto packed = mx::array(words.data(), {1, 2}, mx::uint32);
  std::vector<uint8_t> scale_bytes{0x40};
  auto scales = mx::array(scale_bytes.data(), {1, 1}, mx::uint8);

  auto out = DequantizeMX(packed, scales, 16, 4);
  auto v = ToFloats(out);
  REQUIRE(v.size() == 16);
  const float expected8[8] = {12, 8, 6, 4, 3, 2, 1, 0};
  for (int i = 0; i < 8; ++i) CHECK(v[i] == expected8[i]);
  for (int i = 8; i < 16; ++i) CHECK(v[i] == 0.0f);
}

const char* kMiniConfig = R"({
  "eos_token_id": 7,
  "text_config": {
    "hidden_size": 8,
    "num_hidden_layers": 4,
    "vocab_size": 16,
    "unpadded_vocab_size": 16,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 4,
    "d_rel": 2,
    "rel_extent": 16,
    "sconv_kernel_size": 4,
    "n_layers_per_attn_res_block": 2,
    "n_routed_experts": 2,
    "num_experts_per_tok": 2,
    "intermediate_size": 8,
    "local_layer_ids": [0, 2],
    "loop_config": {"core_start": 1, "core_end": 3, "num_passes": 2}
  }
})";

TEST_CASE("load sharded checkpoint with quantized experts") {
  const std::string dir = MakeDir("sharded");
  WriteFileText(dir + "/config.json", kMiniConfig);

  // Affine 8-bit experts on layer 0 (groups of 4, four values per uint32),
  // plus two unquantized tensors.
  const std::string sw = "language_model.model.layers.0.mlp.switch_mlp.";
  auto expert = [](int offset) {
    std::vector<uint8_t> q;
    for (int i = 0; i < 2 * 8 * 8; ++i) q.push_back(static_cast<uint8_t>(offset + i));
    return q;
  };
  std::vector<std::pair<std::string, RawTensor>> all;
  const std::vector<std::pair<std::string, int>> experts = {
      {"gate_proj", 0}, {"up_proj", 128}, {"down_proj", 0}};
  for (const auto& [proj, offset] : experts) {
    all.push_back({sw + proj + ".weight", {"U32", {2, 8, 2}, Pack8(expert(offset))}});
    all.push_back({sw + proj + ".scales",
                   {"BF16", {2, 8, 2}, BF16(std::vector<float>(32, 1.0f))}});
    all.push_back({sw + proj + ".biases",
                   {"BF16", {2, 8, 2}, BF16(std::vector<float>(32, 0.0f))}});
  }
  all.push_back({"language_model.model.embed_tokens.weight",
                 {"F32", {16, 8}, F32(Ramp(128))}});
  all.push_back({"language_model.model.norm.weight", {"BF16", {8}, BF16(Ramp(8))}});

  // Split across two shards with an index, like the real checkpoint.
  const size_t half = all.size() / 2;
  const std::vector<std::pair<std::string, RawTensor>> shard_a(
      all.begin(), all.begin() + half);
  const std::vector<std::pair<std::string, RawTensor>> shard_b(
      all.begin() + half, all.end());
  WriteSafetensors(dir + "/model-00001-of-00002.safetensors", shard_a);
  WriteSafetensors(dir + "/model-00002-of-00002.safetensors", shard_b);
  std::ostringstream index;
  index << R"({"weight_map": {)";
  bool first = true;
  for (const auto& shard :
       {std::make_pair(std::string("model-00001-of-00002.safetensors"), &shard_a),
        std::make_pair(std::string("model-00002-of-00002.safetensors"), &shard_b)}) {
    for (const auto& [name, t] : *shard.second) {
      if (!first) index << ",";
      first = false;
      index << "\"" << name << "\":\"" << shard.first << "\"";
    }
  }
  index << "}}";
  WriteFileText(dir + "/model.safetensors.index.json", index.str());

  auto w = Weights::Load(dir);
  CHECK(w.Names().size() == all.size());

  // Quantization is inferred from the scales: affine, 8 bits, groups of 4.
  const QuantInfo& q = w.Quant(sw + "gate_proj");
  CHECK(q.quantized());
  CHECK(q.mode == "affine");
  CHECK(q.bits == 8);
  CHECK(q.group_size == 4);
  CHECK(w.Quant(sw + "down_proj").bits == 8);
  CHECK_FALSE(w.Quant("language_model.model.embed_tokens.weight").quantized());

  // Get() dequantizes on first use and keeps the result.
  CHECK(w.BytesResident() == 0);
  auto gate = w.Get(sw + "gate_proj.weight");
  CHECK(gate.dtype() == mx::bfloat16);
  CHECK(gate.shape() == mx::Shape{2, 8, 8});
  const size_t resident_after_gate = w.BytesResident();
  CHECK(resident_after_gate == 2 * 8 * 8 * 2);  // bf16 bytes
  w.Get(sw + "gate_proj.weight");
  CHECK(w.BytesResident() == resident_after_gate);  // cached, no re-dequant

  auto gate_v = ToFloats(gate);
  auto up_v = ToFloats(w.Get(sw + "up_proj.weight"));
  auto down_v = ToFloats(w.Get(sw + "down_proj.weight"));
  REQUIRE(gate_v.size() == 128);
  REQUIRE(up_v.size() == 128);
  REQUIRE(down_v.size() == 128);
  for (size_t i = 0; i < 128; ++i) {
    CHECK(gate_v[i] == static_cast<float>(i));
    CHECK(up_v[i] == static_cast<float>(128 + i));
    CHECK(down_v[i] == static_cast<float>(i));
  }

  // Unquantized tensors pass through unchanged.
  auto embed = ToFloats(w.Get("language_model.model.embed_tokens.weight"));
  REQUIRE(embed.size() == 128);
  for (int i = 0; i < 128; ++i) CHECK(embed[i] == Ramp(128)[i]);
  CHECK(w.Get("language_model.model.norm.weight").shape() == mx::Shape{8});
}

TEST_CASE("load native layout passthrough") {
  const std::string dir = MakeDir("native");
  WriteFileText(dir + "/config.json", kMiniConfig);
  WriteSafetensors(dir + "/model.safetensors",
                   {{"language_model.model.embed_tokens.weight",
                     RawTensor{"F32", {4, 2}, F32(Ramp(8))}}});
  auto w = Weights::Load(dir);
  CHECK(w.Has("language_model.model.embed_tokens.weight"));
  CHECK_FALSE(w.Has("model.embed.weight"));
  auto v = ToFloats(w.Get("language_model.model.embed_tokens.weight"));
  REQUIRE(v.size() == 8);
  for (int i = 0; i < 8; ++i) CHECK(v[i] == Ramp(8)[i]);
}

TEST_CASE("misaligned tensor offsets") {
  // 1-byte pads force the real tensors onto offsets that violate natural
  // alignment (odd for BF16, non-multiple-of-4 for U32) as in the real
  // checkpoint. The pad count is chosen so the mmap'd pointers really are
  // misaligned regardless of header length.
  const std::string dir = MakeDir("misaligned");
  WriteFileText(dir + "/config.json", kMiniConfig);
  bool misaligned = false;
  for (int extra = 0; extra < 4 && !misaligned; ++extra) {
    // Same 4 pad bytes every time; the pad name grows by one char per try,
    // shifting the header (and thus every tensor's absolute offset) by one.
    std::string pad_name(extra + 1, 'p');
    WriteSafetensors(dir + "/model.safetensors",
                     {{pad_name, RawTensor{"U8", {4}, U8({0, 0, 0, 0})}},
                      {"v", RawTensor{"BF16", {4},
                                     BF16({1.5f, -2.5f, 3.25f, -0.5f})}},
                      {"w.weight", RawTensor{"U32", {2, 2},
                                             U32({0x03020100u, 0x07060504u,
                                                  0x0B0A0908u, 0x0F0E0D0Cu})}},
                      {"w.scales", RawTensor{"BF16", {2, 1}, BF16({1.0f, 1.0f})}},
                      {"w.biases", RawTensor{"BF16", {2, 1}, BF16({0.25f, 0.25f})}}});
    SafetensorsFile f;
    REQUIRE(f.Open(dir + "/model.safetensors"));
    misaligned = reinterpret_cast<uintptr_t>(f.Data("v")) % 2 != 0 &&
                 reinterpret_cast<uintptr_t>(f.Data("w.weight")) % 4 != 0;
  }
  REQUIRE(misaligned);

  auto w = Weights::Load(dir);

  auto v = ToFloats(w.Get("v"));
  REQUIRE(v.size() == 4);
  CHECK(v[0] == 1.5f);
  CHECK(v[1] == -2.5f);
  CHECK(v[2] == 3.25f);
  CHECK(v[3] == -0.5f);

  const auto& q = w.Quant("w");
  REQUIRE(q.quantized());
  CHECK(q.mode == "affine");
  CHECK(q.bits == 8);
  CHECK(q.group_size == 8);

  auto d = ToFloats(w.Get("w.weight"));
  REQUIRE(d.size() == 16);
  for (int i = 0; i < 16; ++i) CHECK(d[i] == i + 0.25f);
}

}  // TEST_SUITE
