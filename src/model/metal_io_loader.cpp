#include "model/metal_io_loader.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include "mlx/backend/metal/allocator.h"
#include "mlx/backend/metal/device.h"
#include "model/weights_internal.h"

namespace {

using weights_internal::DtypeFromSafetensors;
using weights_internal::StartsWith;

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

}  // namespace

bool LoadResidentMetalIO(SafetensorsArchive& archive,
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
  auto fail = [&runs, &in_flight]() {
    for (auto& commands : in_flight) commands->waitUntilCompleted();
    in_flight.clear();
    runs.clear();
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
