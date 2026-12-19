#include "model/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include <simdjson.h>

struct SafetensorsFile::Impl {
  int fd = -1;
  uint8_t* map = nullptr;
  size_t map_size = 0;
  uint64_t data_begin = 0;
  std::map<std::string, TensorMeta> tensors;

  ~Impl() {
    if (map != nullptr) {
      munmap(map, map_size);
    }
    if (fd >= 0) {
      close(fd);
    }
  }
};

SafetensorsFile::~SafetensorsFile() = default;

bool SafetensorsFile::Open(const std::string& path) {
  auto impl = std::make_shared<Impl>();
  impl->fd = open(path.c_str(), O_RDONLY);
  if (impl->fd < 0) {
    return false;
  }
  struct stat st;
  if (fstat(impl->fd, &st) != 0 || st.st_size < 8) {
    return false;
  }
  impl->map_size = static_cast<size_t>(st.st_size);
  void* map = mmap(nullptr, impl->map_size, PROT_READ, MAP_PRIVATE, impl->fd, 0);
  if (map == MAP_FAILED) {
    return false;
  }
  impl->map = static_cast<uint8_t*>(map);

  uint64_t header_len = 0;
  std::memcpy(&header_len, impl->map, 8);
  if (header_len == 0 || header_len > impl->map_size - 8) {
    return false;
  }

  std::vector<char> buf(header_len + simdjson::SIMDJSON_PADDING);
  std::memcpy(buf.data(), impl->map + 8, header_len);
  simdjson::ondemand::parser parser;
  simdjson::ondemand::document doc =
      parser.iterate(reinterpret_cast<uint8_t*>(buf.data()), header_len,
                     buf.size());
  simdjson::ondemand::object header = doc.get_object();
  for (auto field : header) {
    std::string_view key = field.escaped_key().value();
    if (key == "__metadata__") {
      continue;
    }
    TensorMeta meta;
    auto val = field.value();
    for (auto sub : val.get_object()) {
      std::string_view sub_key = sub.escaped_key().value();
      auto sub_val = sub.value();
      if (sub_key == "dtype") {
        meta.dtype = std::string(sub_val.get_string().value());
      } else if (sub_key == "shape") {
        for (auto dim : sub_val.get_array()) {
          meta.shape.push_back(static_cast<size_t>(dim.get_int64()));
        }
      } else if (sub_key == "data_offsets") {
        int i = 0;
        for (auto off : sub_val.get_array()) {
          if (i == 0) {
            meta.data_offsets.first = static_cast<uint64_t>(off.get_int64());
          } else {
            meta.data_offsets.second = static_cast<uint64_t>(off.get_int64());
          }
          ++i;
        }
      }
    }
    if (meta.dtype.empty()) {
      return false;
    }
    impl->tensors[std::string(key)] = std::move(meta);
  }

  impl->data_begin = 8 + header_len;
  for (const auto& [name, meta] : impl->tensors) {
    if (meta.data_offsets.second < meta.data_offsets.first ||
        impl->data_begin + meta.data_offsets.second > impl->map_size) {
      return false;
    }
  }
  impl_ = std::move(impl);
  return true;
}

const TensorMeta* SafetensorsFile::Find(const std::string& name) const {
  if (!impl_) {
    return nullptr;
  }
  auto it = impl_->tensors.find(name);
  return it == impl_->tensors.end() ? nullptr : &it->second;
}

const uint8_t* SafetensorsFile::Data(const std::string& name) const {
  const TensorMeta* meta = Find(name);
  if (meta == nullptr || !impl_) {
    return nullptr;
  }
  return impl_->map + impl_->data_begin + meta->data_offsets.first;
}

const std::map<std::string, TensorMeta>& SafetensorsFile::Tensors() const {
  static const std::map<std::string, TensorMeta> empty;
  return impl_ ? impl_->tensors : empty;
}

uint64_t SafetensorsFile::data_begin() const {
  return impl_ ? impl_->data_begin : 0;
}

bool SafetensorsArchive::Open(const std::string& dir) {
  files_.clear();
  paths_.clear();
  index_.clear();

  const std::string index_path = dir + "/model.safetensors.index.json";
  struct stat st;
  if (stat(index_path.c_str(), &st) == 0) {
    std::ifstream in(index_path, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    std::string text = ss.str();

    simdjson::padded_string json(text);
    simdjson::ondemand::parser parser;
    simdjson::ondemand::document doc = parser.iterate(json);
    simdjson::ondemand::object root = doc.get_object();

    std::map<std::string, std::map<std::string, size_t>> by_shard;
    for (auto field : root) {
      if (field.escaped_key().value() != "weight_map") {
        continue;
      }
      for (auto entry : field.value().get_object()) {
        std::string name(entry.escaped_key().value());
        std::string shard(entry.value().get_string().value());
        by_shard[shard][name] = 0;
      }
    }
    if (by_shard.empty()) {
      return false;
    }
    for (const auto& [shard, names] : by_shard) {
      SafetensorsFile file;
      if (!file.Open(dir + "/" + shard)) {
        files_.clear();
        paths_.clear();
        index_.clear();
        return false;
      }
      size_t file_idx = files_.size();
      for (const auto& [name, _] : names) {
        if (file.Find(name) == nullptr) {
          files_.clear();
          paths_.clear();
          index_.clear();
          return false;
        }
        index_[name] = file_idx;
      }
      files_.push_back(std::move(file));
      paths_.push_back(dir + "/" + shard);
    }
    return true;
  }

  SafetensorsFile file;
  if (!file.Open(dir + "/model.safetensors")) {
    return false;
  }
  for (const auto& [name, _] : file.Tensors()) {
    index_[name] = 0;
  }
  files_.push_back(std::move(file));
  paths_.push_back(dir + "/model.safetensors");
  return !index_.empty();
}

const TensorMeta* SafetensorsArchive::Find(const std::string& name) const {
  auto it = index_.find(name);
  if (it == index_.end()) {
    return nullptr;
  }
  return files_[it->second].Find(name);
}

const uint8_t* SafetensorsArchive::Data(const std::string& name) const {
  auto it = index_.find(name);
  if (it == index_.end()) {
    return nullptr;
  }
  return files_[it->second].Data(name);
}

std::vector<std::string> SafetensorsArchive::Names() const {
  std::vector<std::string> names;
  names.reserve(index_.size());
  for (const auto& [name, _] : index_) {
    names.push_back(name);
  }
  return names;
}

size_t SafetensorsArchive::FileCount() const {
  return files_.size();
}

size_t SafetensorsArchive::FileOf(const std::string& name) const {
  auto it = index_.find(name);
  return it == index_.end() ? files_.size() : it->second;
}

const std::string& SafetensorsArchive::FilePath(size_t file) const {
  return paths_[file];
}

uint64_t SafetensorsArchive::DataBegin(size_t file) const {
  return files_[file].data_begin();
}
