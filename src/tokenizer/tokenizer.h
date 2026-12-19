#pragma once
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "core/types.h"

class ITokenizer {
public:
    virtual ~ITokenizer() = default;
    virtual std::vector<TokenId> Encode(std::string_view text) const = 0;
    virtual std::string Decode(const std::vector<TokenId>& ids) const = 0;
    virtual TokenId EosId() const = 0;
    virtual std::optional<TokenId> AddedToken(std::string_view token) const = 0;
};

class BpeTokenizer : public ITokenizer {
public:
    bool Load(const std::string& tokenizer_json_path);
    std::vector<TokenId> Encode(std::string_view text) const override;
    std::string Decode(const std::vector<TokenId>& ids) const override;
    TokenId EosId() const override;
    std::optional<TokenId> AddedToken(std::string_view token) const override;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};
