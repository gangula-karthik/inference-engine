#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

struct TensorMeta {
    std::string dtype;
    std::vector<size_t> shape;
    std::pair<uint64_t, uint64_t> data_offsets;
};

class SafetensorsFile {
public:
    ~SafetensorsFile();
    bool Open(const std::string& path);
    const TensorMeta* Find(const std::string& name) const;
    const uint8_t* Data(const std::string& name) const;
    const std::map<std::string, TensorMeta>& Tensors() const;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

class SafetensorsArchive {
public:
    bool Open(const std::string& dir);
    const TensorMeta* Find(const std::string& name) const;
    const uint8_t* Data(const std::string& name) const;
    std::vector<std::string> Names() const;

private:
    std::vector<SafetensorsFile> files_;
    std::map<std::string, size_t> index_;
};
