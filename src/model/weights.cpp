#include "model/weights.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include "core/model_config.h"
#include "mlx/backend/metal/allocator.h"
#include "mlx/backend/metal/device.h"
#include "model/dequant.h"

namespace {

mx::Dtype DtypeFromSafetensors(const std::string& tensor, const std::string& dtype) {
  if (dtype == "F64") return mx::float64;
  if (dtype == "F32") return mx::float32;
  if (dtype == "F16") return mx::float16;
  if (dtype == "BF16") return mx::bfloat16;
  if (dtype == "I64") return mx::int64;
  if (dtype == "I32") return mx::int32;
  if (dtype == "I16") return mx::int16;
  if (dtype == "I8") return mx::int8;
  if (dtype == "U8") return mx::uint8;
  if (dtype == "U64") return mx::uint64;
  if (dtype == "U32") return mx::uint32;
  if (dtype == "U16") return mx::uint16;
  if (dtype == "BOOL") return mx::bool_;
  throw std::runtime_error("unsupported dtype " + dtype + " for " + tensor);
}

bool StartsWith(const std::string& s, const std::string& prefix) {
  return s.rfind(prefix, 0) == 0;
}

bool EndsWith(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
      s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string ReplaceAll(std::string s, const std::string& from, const std::string& to) {
  size_t pos = 0;
  while ((pos = s.find(from, pos)) != std::string::npos) {
    s.replace(pos, from.size(), to);
    pos += to.size();
  }
  return s;
}

using ArchivePtr = std::shared_ptr<SafetensorsArchive>;
using Preloaded = const std::map<std::string, mx::array>*;

// Metal-backed ops read through naturally-aligned pointers only; a tensor
// whose mmap'd bytes sit at a misaligned offset gets a lazily-made aligned
// copy instead of the zero-copy view.
mx::array MakeArrayFromBytes(const ArchivePtr& archive, const uint8_t* data,
                             mx::Shape shape, mx::Dtype dtype) {
  size_t count = 1;
  for (int d : shape) count *= static_cast<size_t>(d);
  size_t nbytes = count * dtype.size();
  size_t align = std::max<size_t>(4, dtype.size());
  if (reinterpret_cast<uintptr_t>(data) % align == 0) {
    auto keep = archive;
    return mx::array(const_cast<uint8_t*>(data), shape, dtype,
                     [keep](void*) {});
  }
  auto copy = std::shared_ptr<uint8_t>(
      new uint8_t[nbytes], std::default_delete<uint8_t[]>());
  std::memcpy(copy.get(), data, nbytes);
  auto keep = std::make_pair(archive, copy);
  return mx::array(copy.get(), shape, dtype, [keep](void*) {});
}

mx::array MakeArray(const ArchivePtr& archive, Preloaded preloaded,
                    const std::string& name) {
  if (preloaded != nullptr) {
    auto it = preloaded->find(name);
    if (it != preloaded->end()) return it->second;
  }
  const TensorMeta* meta = archive->Find(name);
  if (meta == nullptr) throw std::runtime_error("missing tensor: " + name);
  mx::Dtype dtype = DtypeFromSafetensors(name, meta->dtype);
  mx::Shape shape(meta->shape.begin(), meta->shape.end());
  return MakeArrayFromBytes(archive, archive->Data(name), std::move(shape),
                            dtype);
}

// Contiguous slice of leading rows (dim 0), zero-copy when aligned.
mx::array MakeRowSlice(const ArchivePtr& archive, Preloaded preloaded,
                       const std::string& name, size_t row_start,
                       size_t row_count) {
  if (preloaded != nullptr) {
    auto it = preloaded->find(name);
    if (it != preloaded->end()) {
      mx::Shape start(it->second.ndim(), 0);
      mx::Shape stop = it->second.shape();
      start[0] = static_cast<int>(row_start);
      stop[0] = static_cast<int>(row_start + row_count);
      return mx::slice(it->second, start, stop);
    }
  }
  const TensorMeta* meta = archive->Find(name);
  if (meta == nullptr) throw std::runtime_error("missing tensor: " + name);
  mx::Dtype dtype = DtypeFromSafetensors(name, meta->dtype);
  mx::Shape shape(meta->shape.begin(), meta->shape.end());
  size_t row_len = 1;
  for (size_t i = 1; i < meta->shape.size(); ++i) row_len *= meta->shape[i];
  const uint8_t* data =
      archive->Data(name) + row_start * row_len * dtype.size();
  shape[0] = static_cast<int>(row_count);
  return MakeArrayFromBytes(archive, data, std::move(shape), dtype);
}

// Even rows (part 0) or odd rows (part 1) on the second-to-last axis.
mx::array SplitInterleaved(const mx::array& full, int part) {
  const auto& shape = full.shape();
  mx::Shape reshaped(shape.begin(), shape.end() - 2);
  reshaped.push_back(shape[shape.size() - 2] / 2);
  reshaped.push_back(2);
  reshaped.push_back(shape.back());
  return mx::take(mx::reshape(full, reshaped), part,
                  static_cast<int>(reshaped.size()) - 2);
}

mx::array AppendTrailingDim(const mx::array& a) {
  auto shape = a.shape();
  shape.push_back(1);
  return mx::reshape(a, shape);
}

// std::map::operator[] needs a default-constructible value; mx::array is not.
void Put(std::map<std::string, mx::array>& m, const std::string& key,
         mx::array value) {
  m.insert_or_assign(key, std::move(value));
}

// mx::transpose in this MLX build reports the permuted shape but several
// consumers (take, direct reads) still see unpermuted data. Build the
// permutation from take + stack, which materialize correctly.
mx::array MoveAxisToFront(const mx::array& a, int axis) {
  int ax = axis < 0 ? static_cast<int>(a.ndim()) + axis : axis;
  std::vector<mx::array> parts;
  for (int i = 0; i < a.shape(ax); ++i) parts.push_back(mx::take(a, i, ax));
  return mx::stack(parts);
}

bool IsOmlxLayout(const std::vector<std::string>& names) {
  for (const auto& n : names) {
    if (n == "model.embed.weight") return true;
    if (StartsWith(n, "model.layers.") && n.find(".attn.") != std::string::npos) {
      return true;
    }
  }
  return false;
}

struct AttnSizes {
  int q;
  int kv;
  int r;
  int gate;
  int sink;
  int wp;
  explicit AttnSizes(const ModelConfig& cfg)
      : q(cfg.num_attention_heads * cfg.head_dim),
        kv(cfg.num_key_value_heads * cfg.head_dim),
        r(cfg.num_attention_heads * cfg.d_rel),
        gate(cfg.num_attention_heads * cfg.head_dim),
        sink(cfg.num_attention_heads),
        wp(cfg.num_key_value_heads * cfg.sconv_kernel_size) {}
};

std::string RenameVision(std::string sub) {
  sub = ReplaceAll(sub, "ln_pre.", "pre_layernorm.");
  sub = ReplaceAll(sub, ".ln_1.", ".layernorm_before.");
  sub = ReplaceAll(sub, ".ln_2.", ".layernorm_after.");
  sub = ReplaceAll(sub, ".ls_1.gamma", ".lambda_1");
  sub = ReplaceAll(sub, ".ls_2.gamma", ".lambda_2");
  sub = ReplaceAll(sub, ".mlp.c_fc.", ".mlp.fc1.");
  sub = ReplaceAll(sub, ".mlp.c_proj.", ".mlp.fc2.");
  return sub;
}

void AddLayerTensors(const ArchivePtr& archive, const ModelConfig& cfg, int idx,
                     const std::map<std::string, std::string>& d,
                     std::map<std::string, mx::array>& out,
                     std::map<std::string, std::string>& aliases,
                     Preloaded preloaded) {
  const AttnSizes sz(cfg);
  const std::string base = "language_model.model.layers." + std::to_string(idx) + ".";
  const std::string a = base + "self_attn.";
  auto has = [&d](const std::string& k) { return d.count(k) > 0; };
  auto get = [&archive, &d, preloaded](const std::string& k) { return MakeArray(archive, preloaded, d.at(k)); };
  auto add = [&archive, &out, &aliases, &d, preloaded](const std::string& target, const std::string& src) {
    Put(out, target, MakeArray(archive, preloaded, d.at(src)));
    aliases[d.at(src)] = target;
  };

  auto split_rows = [&](const std::string& prefix,
                        const std::vector<std::pair<std::string, int>>& parts) {
    for (const std::string& suffix : {"weight", "scales", "biases"}) {
      const std::string src = prefix + "." + suffix;
      if (!has(src)) continue;
      const std::string& orig = d.at(src);
      const TensorMeta* meta = archive->Find(orig);
      size_t total = meta->shape[0];
      size_t start = 0;
      for (const auto& [name, size] : parts) {
        if (start + static_cast<size_t>(size) > total) {
          throw std::runtime_error("row split overflow: " + src);
        }
        Put(out, name + "." + suffix, MakeRowSlice(archive, preloaded, orig, start, size));
        start += size;
      }
      if (start != total) throw std::runtime_error("row split mismatch: " + src);
    }
  };

  if (has("attn.in_proj.weight")) {
    split_rows("attn.in_proj", {{a + "q_proj", sz.q},
                                {a + "k_proj", sz.kv},
                                {a + "v_proj", sz.kv},
                                {a + "r_proj", sz.r},
                                {a + "gate_proj", sz.gate},
                                {a + "sink_proj", sz.sink}});
    for (const std::string& n : {"k", "v"}) {
      Put(out, a + n + "_sconv.conv.weight",
          AppendTrailingDim(get("attn." + n + "_conv")));
    }
    add(base + "input_layernorm.weight", "attn_norm.weight");
  } else {
    split_rows("attn.q_proj", {{a + "q_proj", sz.q},
                               {a + "r_proj", sz.r},
                               {a + "gate_proj", sz.gate},
                               {a + "sink_proj", sz.sink}});
    for (const std::string& n : {"k", "v"}) {
      split_rows("attn." + n + "_proj",
                 {{a + n + "_proj", sz.kv},
                  {a + n + "_sconv.weight_proj", sz.wp}});
      add(a + n + "_sconv.static_weight", "attn." + n + "_static");
    }
    for (const std::string& n : {"q", "k", "v"}) {
      add(base + n + "_input_layernorm.weight", n + "_input_norm.weight");
    }
  }
  for (const std::string& suffix : {"weight", "scales", "biases"}) {
    const std::string src = "attn.o_proj." + suffix;
    if (has(src)) add(a + "o_proj." + suffix, src);
  }
  add(a + "q_scale", "attn.q_scale");
  add(a + "rel_scale", "attn.r_scale");
  add(a + "rel_proj", "attn.rel_proj");
  Put(out, base + "attn_sconv.conv.weight", AppendTrailingDim(get("attn_conv")));
  Put(out, base + "mlp_sconv.conv.weight", AppendTrailingDim(get("mlp_conv")));
  add(base + "post_attention_layernorm.weight", "mlp_norm.weight");
  add(base + "mlp.gate_weight", "mlp.router_weight");
  add(base + "mlp.e_score_correction_bias", "mlp.router_bias");

  if (has("attn_input.query")) {
    mx::Shape target = cfg.LayerIsSliding(idx)
        ? mx::Shape{cfg.hidden_size}
        : mx::Shape{3, cfg.hidden_size};
    Put(out, base + "attention_input.query",
        mx::reshape(get("attn_input.query"), target));
  }
  if (has("mlp_input.query")) {
    Put(out, base + "mlp_input.query",
        mx::reshape(get("mlp_input.query"), {cfg.hidden_size}));
  }

  const std::string sw = base + "mlp.switch_mlp.";
  for (const std::string& suffix : {"weight", "scales", "biases"}) {
    const std::string src13 = "mlp.experts.w13." + suffix;
    if (has(src13)) {
      auto full = get(src13);
      Put(out, sw + "gate_proj." + suffix, SplitInterleaved(full, 0));
      Put(out, sw + "up_proj." + suffix, SplitInterleaved(full, 1));
    }
    const std::string src2 = "mlp.experts.w2." + suffix;
    if (has(src2)) Put(out, sw + "down_proj." + suffix, get(src2));
  }

  if (has("loop_down")) {
    auto down = get("loop_down");
    auto gain_forget = get("loop_gain_forget");
    int width = down.shape(2);
    const std::vector<std::string> inputs = {"attn", "k", "v", "mlp"};
    for (int i = 0; i < 4; ++i) {
      const std::string c = base + "controllers." + inputs[i] + ".";
      auto d_i = MoveAxisToFront(mx::take(down, i, 0), -1);
      Put(out, c + "down_weight", mx::reshape(d_i, {down.shape(3), -1}));
      auto g_i = mx::reshape(mx::take(gain_forget, i, 0),
                             {gain_forget.shape(1), 2, width});
      Put(out, c + "gain_weight", MoveAxisToFront(mx::take(g_i, 0, 1), -1));
      Put(out, c + "forget_weight", MoveAxisToFront(mx::take(g_i, 1, 1), -1));
    }
  }
}

std::map<std::string, mx::array> FromOmlx(
    const ArchivePtr& archive, const ModelConfig& cfg,
    const std::vector<std::string>& names,
    std::map<std::string, std::string>& aliases, Preloaded preloaded) {
  std::map<std::string, mx::array> out;
  std::map<int, std::map<std::string, std::string>> layers;
  std::map<int, std::string> messages;

  for (const auto& key : names) {
    if (StartsWith(key, "mtp.") || StartsWith(key, "model.mtp.")) continue;
    if (StartsWith(key, "model.layers.")) {
      const size_t rest = std::string("model.layers.").size();
      const size_t dot = key.find('.', rest);
      int idx = std::stoi(key.substr(rest, dot - rest));
      layers[idx][key.substr(dot + 1)] = key;
    } else if (StartsWith(key, "vision_tower.")) {
      std::string sub = key.substr(std::string("vision_tower.").size());
      if (StartsWith(sub, "backbone.")) sub = sub.substr(std::string("backbone.").size());
      std::string target = "vision_tower." + RenameVision(sub);
      Put(out, target, MakeArray(archive, preloaded, key));
      aliases[key] = target;
    } else if (StartsWith(key, "lm_head.")) {
      std::string target = "language_model." + key;
      Put(out, target, MakeArray(archive, preloaded, key));
      aliases[key] = target;
    } else if (StartsWith(key, "model.embed.")) {
      std::string target =
          "language_model.model.embed_tokens." + key.substr(std::string("model.embed.").size());
      Put(out, target, MakeArray(archive, preloaded, key));
      aliases[key] = target;
    } else if (key == "model.final_input.query") {
      Put(out, "language_model.model.final_input.query",
          mx::reshape(MakeArray(archive, preloaded, key), {cfg.hidden_size}));
    } else {
      std::string target = "language_model." + key;
      Put(out, target, MakeArray(archive, preloaded, key));
      aliases[key] = target;
    }
  }

  for (const auto& [idx, d] : layers) {
    AddLayerTensors(archive, cfg, idx, d, out, aliases, preloaded);
    auto it = d.find("loop_message.query");
    if (it != d.end()) messages[idx] = it->second;
  }
  if (!messages.empty()) {
    std::vector<mx::array> queries;
    for (const auto& [idx, orig] : messages) queries.push_back(MakeArray(archive, preloaded, orig));
    Put(out, "language_model.model.message_queries", mx::stack(queries));
  }
  return out;
}

int InDimsFor(const ModelConfig& cfg, const std::string& path) {
  if (EndsWith(path, ".self_attn.o_proj")) return cfg.num_attention_heads * cfg.head_dim;
  if (EndsWith(path, ".self_attn.rel_proj")) return cfg.num_key_value_heads * cfg.head_dim;
  if (EndsWith(path, ".switch_mlp.down_proj")) return cfg.intermediate_size;
  return cfg.hidden_size;
}

void InferQuantization(const ModelConfig& cfg,
                       const std::map<std::string, mx::array>& tensors,
                       std::map<std::string, QuantInfo>& quants) {
  for (const auto& [name, arr] : tensors) {
    if (!EndsWith(name, ".scales")) continue;
    const std::string path = name.substr(0, name.size() - std::string(".scales").size());
    auto wit = tensors.find(path + ".weight");
    if (wit == tensors.end()) continue;
    int in_dims = InDimsFor(cfg, path);
    int bits = wit->second.shape(-1) * 32 / in_dims;
    int group = in_dims / std::max<int>(1, arr.shape(-1));
    if (bits <= 0 || group <= 0) continue;
    QuantInfo q;
    q.bits = bits;
    q.group_size = group;
    q.mode = "affine";
    if (arr.dtype() == mx::uint8) {
      if (bits == 4 && group == 16) q.mode = "nvfp4";
      else if (bits == 4 && group == 32) q.mode = "mxfp4";
      else if (bits == 8 && group == 32) q.mode = "mxfp8";
      else throw std::runtime_error("unknown packed format for " + path);
    }
    quants[path] = q;
  }
}

struct ShardBuffer {
  ~ShardBuffer() { mx::allocator::allocator().free(buffer); }
  explicit ShardBuffer(mx::allocator::Buffer b) : buffer(b) {}
  mx::allocator::Buffer buffer;
};

using ShardPtr = std::shared_ptr<ShardBuffer>;

// View of tensor bytes inside a loaded shard buffer. Aligned tensors wrap the
// shard buffer zero-copy; the deleter only keeps the shard alive, so the
// interior pointer is never returned to the allocator pool. Misaligned
// tensors get an aligned copy in their own pool buffer.
mx::array MakeShardArray(const ShardPtr& shard, size_t byte_offset,
                         mx::Shape shape, mx::Dtype dtype) {
  size_t count = 1;
  for (int d : shape) count *= static_cast<size_t>(d);
  size_t nbytes = count * dtype.size();
  const uint8_t* data =
      static_cast<uint8_t*>(shard->buffer.raw_ptr()) + byte_offset;
  size_t align = std::max<size_t>(4, dtype.size());
  if (nbytes == 0 || reinterpret_cast<uintptr_t>(data) % align == 0) {
    mx::Strides strides(shape.size());
    size_t span = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
      strides[static_cast<size_t>(i)] = static_cast<int64_t>(span);
      span *= static_cast<size_t>(shape[i]);
    }
    mx::array::Flags flags;
    flags.contiguous = true;
    flags.row_contiguous = true;
    flags.col_contiguous =
        count <= 1 ||
        count == static_cast<size_t>(*std::max_element(shape.begin(), shape.end()));
    ShardPtr keep = shard;
    mx::array view(std::move(shape), dtype, nullptr, {});
    view.set_data(
        mx::allocator::Data(shard->buffer, [keep](mx::allocator::Buffer) {}),
        count, std::move(strides), flags, byte_offset);
    view.set_status(mx::array::Status::available);
    return view;
  }
  mx::allocator::Buffer copy = mx::allocator::allocator().malloc(nbytes);
  std::memcpy(copy.raw_ptr(), data, nbytes);
  return mx::array(
      mx::allocator::Data(copy, [](mx::allocator::Buffer b) {
        mx::allocator::allocator().free(b);
      }),
      std::move(shape), dtype);
}

// Reads each shard's contiguous tensor span from disk into one MLX-owned Metal
// buffer with a Metal IO command queue, so weights are resident before the
// first forward pass instead of faulting mmap pages in mid-decode. Returns
// false when Metal IO is unavailable or a load fails; the caller then falls
// back to the mmap path.
bool LoadResident(SafetensorsArchive& archive,
                  const std::vector<std::string>& names,
                  std::map<std::string, mx::array>& out) {
  auto pool = mx::metal::new_scoped_memory_pool();
  MTL::Device* device = mx::metal::device(mx::Device::gpu).mtl_device();
  if (device == nullptr) return false;
  NS::Error* error = nullptr;
  auto descriptor = NS::TransferPtr(MTL::IOCommandQueueDescriptor::alloc()->init());
  descriptor->setMaxCommandBufferCount(32);
  descriptor->setPriority(MTL::IOPriorityHigh);
  descriptor->setType(MTL::IOCommandQueueTypeConcurrent);
  auto queue = NS::TransferPtr(device->newIOCommandQueue(descriptor.get(), &error));
  if (queue.get() == nullptr) return false;

  std::map<size_t, std::vector<std::string>> by_file;
  for (const auto& name : names) {
    if (StartsWith(name, "mtp.") || StartsWith(name, "model.mtp.")) continue;
    size_t file = archive.FileOf(name);
    if (file < archive.FileCount()) by_file[file].push_back(name);
  }

  std::vector<NS::SharedPtr<MTL::IOCommandBuffer>> in_flight;

  std::map<size_t, ShardPtr> shards;
  auto fail = [&shards, &in_flight]() {
    for (auto& commands : in_flight) commands->waitUntilCompleted();
    in_flight.clear();
    shards.clear();
    return false;
  };
  auto drain = [&](bool all) {
    bool ok = true;
    while (!in_flight.empty() && (all || in_flight.size() >= 16)) {
      in_flight.front()->waitUntilCompleted();
      if (in_flight.front()->status() != MTL::IOStatusComplete) ok = false;
      in_flight.erase(in_flight.begin());
    }
    return ok;
  };

  // Each shard's wanted tensors are grouped into contiguous runs, one read
  // and one buffer per run. A gap of skipped tensors (the vision tower sits
  // interleaved in the last shard) larger than kMaxGap starts a new run, so
  // unwanted bytes are neither read nor kept resident; smaller gaps are read
  // through to keep the command count low.
  constexpr uint64_t kMaxGap = 16ull << 20;
  struct Run {
    size_t file;
    uint64_t begin;
    uint64_t end;
    std::vector<std::string> names;
    ShardPtr buffer;
  };
  std::vector<Run> runs;
  for (auto& [file, file_names] : by_file) {
    std::sort(file_names.begin(), file_names.end(),
              [&](const std::string& a, const std::string& b) {
                return archive.Find(a)->data_offsets.first <
                       archive.Find(b)->data_offsets.first;
              });
    for (const auto& name : file_names) {
      const TensorMeta* meta = archive.Find(name);
      const uint64_t lo = meta->data_offsets.first;
      const uint64_t hi = meta->data_offsets.second;
      if (runs.empty() || runs.back().file != file || lo > runs.back().end + kMaxGap) {
        runs.push_back({file, lo, hi, {}, nullptr});
      }
      runs.back().end = std::max(runs.back().end, hi);
      runs.back().names.push_back(name);
    }
  }

  // Metal IO loadBuffer (like macOS pread) rejects single reads > INT_MAX
  // (at or above 2 GiB), so each run is issued as 1 GiB chunks.
  constexpr uint64_t kChunk = 1ull << 30;
  const uint64_t max_buf_len = device->maxBufferLength();
  std::map<size_t, NS::SharedPtr<MTL::IOFileHandle>> handles;
  for (Run& run : runs) {
    auto hit = handles.find(run.file);
    if (hit == handles.end()) {
      error = nullptr;
      auto handle = NS::TransferPtr(device->newIOHandle(
          NS::URL::fileURLWithPath(NS::String::string(
              archive.FilePath(run.file).c_str(), NS::UTF8StringEncoding)),
          &error));
      if (handle.get() == nullptr) return fail();
      hit = handles.emplace(run.file, handle).first;
    }
    const uint64_t base = archive.DataBegin(run.file);
    const uint64_t span = run.end - run.begin;
    if (span > max_buf_len) return fail();
    run.buffer = std::make_shared<ShardBuffer>(mx::allocator::Buffer(nullptr));
    shards[shards.size()] = run.buffer;  // kept for fail() cleanup
    try {
      if (span > 0) run.buffer->buffer = mx::allocator::allocator().malloc(span);
    } catch (...) {
      return fail();
    }
    if (span > 0 && run.buffer->buffer.ptr() == nullptr) return fail();
    for (uint64_t off = 0; off < span; off += kChunk) {
      uint64_t size = std::min(kChunk, span - off);
      auto chunk = NS::RetainPtr(queue->commandBuffer());
      if (chunk.get() == nullptr) return fail();
      chunk->loadBuffer(static_cast<MTL::Buffer*>(run.buffer->buffer.ptr()), off,
                        size, hit->second.get(), base + run.begin + off);
      chunk->commit();
      in_flight.push_back(chunk);
      if (!drain(false)) return fail();
    }
  }
  if (!drain(true)) return fail();

  for (const Run& run : runs) {
    for (const auto& name : run.names) {
      const TensorMeta* meta = archive.Find(name);
      mx::Shape shape(meta->shape.begin(), meta->shape.end());
      size_t byte_offset = static_cast<size_t>(meta->data_offsets.first - run.begin);
      out.emplace(name, MakeShardArray(run.buffer, byte_offset, std::move(shape),
                                       DtypeFromSafetensors(name, meta->dtype)));
    }
  }
  return true;
}

}  // namespace

Weights Weights::Load(const std::string& model_dir) {
  Weights w;
  auto archive = std::make_shared<SafetensorsArchive>();
  if (!archive->Open(model_dir)) {
    throw std::runtime_error("cannot open safetensors archive: " + model_dir);
  }
  w.archive_ = archive;
  const ModelConfig cfg = ModelConfig::Load(model_dir + "/config.json");
  // The engine is text-only: the vision tower (0.59 GiB) is never loaded.
  std::vector<std::string> names;
  for (const auto& n : archive->Names())
    if (!StartsWith(n, "vision_tower.")) names.push_back(n);
  std::map<std::string, mx::array> resident;
  LoadResident(*archive, names, resident);
  const std::map<std::string, mx::array>* preloaded =
      resident.empty() ? nullptr : &resident;
  if (IsOmlxLayout(names)) {
    w.tensors_ = FromOmlx(archive, cfg, names, w.aliases_, preloaded);
    for (const auto& n : names) {
      if (!StartsWith(n, "mtp.") && !StartsWith(n, "model.mtp.")) {
        w.origins_.insert(n);
      }
    }
  } else {
    for (const auto& n : names) {
      w.tensors_.insert_or_assign(n, MakeArray(archive, preloaded, n));
    }
  }
  InferQuantization(cfg, w.tensors_, w.quants_);
  return w;
}

bool Weights::Has(const std::string& name) const {
  return tensors_.count(name) > 0 || aliases_.count(name) > 0 ||
         origins_.count(name) > 0;
}

const mx::array& Weights::Raw(const std::string& name) const {
  auto ait = aliases_.find(name);
  const std::string& key = ait != aliases_.end() ? ait->second : name;
  auto it = tensors_.find(key);
  if (it == tensors_.end()) throw std::runtime_error("missing tensor: " + name);
  return it->second;
}

const mx::array& Weights::Get(const std::string& name) const {
  auto ait = aliases_.find(name);
  const std::string& key = ait != aliases_.end() ? ait->second : name;
  auto it = tensors_.find(key);
  if (it == tensors_.end()) throw std::runtime_error("missing tensor: " + name);
  // quants_ are keyed by the parameter path without the ".weight" suffix;
  // scales/biases siblings hang off that same path.
  std::string quant_key = key;
  if (EndsWith(quant_key, ".weight")) {
    quant_key.resize(quant_key.size() - std::string(".weight").size());
  }
  auto qit = quants_.find(quant_key);
  if (qit != quants_.end() && qit->second.quantized() &&
      (it->second.dtype() == mx::uint32 || it->second.dtype() == mx::uint8)) {
    const QuantInfo& q = qit->second;
    auto sit = tensors_.find(quant_key + ".scales");
    if (sit == tensors_.end()) throw std::runtime_error("missing scales for " + key);
    mx::array out = [&]() {
      if (q.mode == "affine") {
        auto bit = tensors_.find(quant_key + ".biases");
        mx::array biases = bit != tensors_.end()
            ? bit->second
            : mx::zeros(sit->second.shape(), sit->second.dtype());
        return DequantizeAffine(it->second, sit->second, biases, q.group_size,
                                q.bits);
      }
      auto dequant = DequantizeMX(it->second, sit->second, q.group_size, q.bits);
      auto gs = tensors_.find(quant_key + ".weight_scale_2");
      if (gs != tensors_.end()) {
        mx::Shape gs_shape = gs->second.shape();
        while (gs_shape.size() < dequant.ndim()) gs_shape.push_back(1);
        dequant = mx::astype(
            mx::multiply(mx::astype(dequant, mx::float32),
                         mx::reshape(gs->second, gs_shape)),
            mx::bfloat16);
      }
      return dequant;
    }();
    out.eval();
    bytes_resident_ += out.nbytes();
    it->second = std::move(out);
  }
  return it->second;
}

const QuantInfo& Weights::Quant(const std::string& name) const {
  static const QuantInfo kNone;
  auto ait = aliases_.find(name);
  const std::string& key = ait != aliases_.end() ? ait->second : name;
  std::string quant_key = key;
  if (EndsWith(quant_key, ".weight")) {
    quant_key.resize(quant_key.size() - std::string(".weight").size());
  }
  auto it = quants_.find(quant_key);
  return it != quants_.end() ? it->second : kNone;
}

std::vector<std::string> Weights::Names() const {
  std::vector<std::string> names;
  names.reserve(tensors_.size());
  for (const auto& [name, _] : tensors_) names.push_back(name);
  return names;
}

size_t Weights::BytesResident() const {
  return bytes_resident_;
}
