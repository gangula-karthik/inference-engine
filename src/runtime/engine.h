#pragma once
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include "core/model_config.h"
#include "core/types.h"
#include "runtime/request.h"

class IModel;
class ITokenizer;
class ISampler;
class BlockPool;
class Session;

using SamplerFactory =
    std::function<std::unique_ptr<ISampler>(const SamplingParams&)>;

class Engine {
public:
    Engine(const ModelConfig& config, IModel& model, ITokenizer& tokenizer,
           SamplerFactory make_sampler, BlockPool& pool);
    ~Engine();

    // `prompt` is the whole conversation so far. If the session (or, with no
    // session given, any idle session) already holds K/V for a prefix of it,
    // only the remaining tokens are prefilled; otherwise the session's cache is
    // reset and the prompt is prefilled from scratch.
    RequestId Submit(const std::vector<TokenId>& prompt, const SamplingParams& params,
                     std::optional<SequenceId> session);
    std::optional<TokenEvent> Poll(RequestId request);
    void Step();
    bool HasWork() const;
    std::vector<SequenceId> IdleSessions() const;

    struct Stats {
        size_t waiting = 0;
        size_t running = 0;
        size_t blocked = 0;
        size_t sessions = 0;
        size_t pool_free_blocks = 0;
        size_t pool_used_blocks = 0;
    };
    Stats Snapshot() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
