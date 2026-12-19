#pragma once
#include <list>
#include <memory>
#include <vector>
#include "cache/block_pool.h"
#include "cache/kv_cache.h"
#include "core/model_config.h"

class Session {
public:
    Session(SequenceId id, const ModelConfig& config, BlockPool& pool);
    ~Session();
    KVCache& cache();
    const std::vector<ChatMessage>& history() const;
    void AppendHistory(ChatMessage message);
    uint64_t last_used() const;
    void Touch(uint64_t now);
    SequenceId id() const;

private:
    SequenceId id_;
    const ModelConfig& config_;
    BlockPool& pool_;
    std::unique_ptr<KVCache> cache_;
    std::vector<ChatMessage> history_;
    uint64_t last_used_ = 0;
};
