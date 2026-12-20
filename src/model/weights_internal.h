#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "mlx/mlx.h"
#include "model/safetensors.h"

namespace mx = mlx::core;

namespace weights_internal {

using ArchivePtr = std::shared_ptr<SafetensorsArchive>;
using Preloaded = const std::map<std::string, mx::array>*;

inline bool StartsWith(const std::string& s, const std::string& prefix) {
  return s.rfind(prefix, 0) == 0;
}

inline bool EndsWith(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline std::string ReplaceAll(std::string s, const std::string& from,
                              const std::string& to) {
  size_t pos = 0;
  while ((pos = s.find(from, pos)) != std::string::npos) {
    s.replace(pos, from.size(), to);
    pos += to.size();
  }
  return s;
}

// std::map::operator[] needs a default-constructible value; mx::array is not.
inline void Put(std::map<std::string, mx::array>& m, const std::string& key,
                mx::array value) {
  m.insert_or_assign(key, std::move(value));
}

inline mx::Dtype DtypeFromSafetensors(const std::string& tensor,
                                      const std::string& dtype) {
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

// Metal-backed ops read through naturally-aligned pointers only; a tensor
// whose mmap'd bytes sit at a misaligned offset gets a lazily-made aligned
// copy instead of the zero-copy view.
inline mx::array MakeArrayFromBytes(const ArchivePtr& archive,
                                    const uint8_t* data, mx::Shape shape,
                                    mx::Dtype dtype) {
  size_t count = 1;
  for (int d : shape) count *= static_cast<size_t>(d);
  size_t nbytes = count * dtype.size();
  size_t align = std::max<size_t>(4, dtype.size());
  if (reinterpret_cast<uintptr_t>(data) % align == 0) {
    auto keep = archive;
    return mx::array(const_cast<uint8_t*>(data), shape, dtype,
                     [keep](void*) {});
  }
  auto copy = std::shared_ptr<uint8_t>(new uint8_t[nbytes],
                                       std::default_delete<uint8_t[]>());
  std::memcpy(copy.get(), data, nbytes);
  auto keep = std::make_pair(archive, copy);
  return mx::array(copy.get(), shape, dtype, [keep](void*) {});
}

inline mx::array MakeArray(const ArchivePtr& archive, Preloaded preloaded,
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
inline mx::array MakeRowSlice(const ArchivePtr& archive, Preloaded preloaded,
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

}  // namespace weights_internal
