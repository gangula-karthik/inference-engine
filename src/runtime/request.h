#pragma once
#include <chrono>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "core/types.h"
#include "sampling/sampler.h"

struct TokenEvent {
    enum class Kind { Token, Done, Error };
    Kind kind = Kind::Token;
    TokenId token = -1;
    std::string text;
    std::string error;
    std::chrono::steady_clock::time_point produced_at{};
};

struct Sequence {
    RequestId request = 0;
    SequenceId session = 0;
    RequestState state = RequestState::Waiting;
    std::vector<TokenId> prompt;
    std::vector<TokenId> output;
    size_t prefill_pos = 0;
    size_t reused_tokens = 0;  // leading prompt tokens served from the session's KV
    size_t generated = 0;
    int block_tokens = 64;
    int ring_blocks = 0;
    SamplingParams params;
    std::unique_ptr<ISampler> sampler;
    std::deque<TokenEvent> events;

    size_t CachedTokens() const { return prefill_pos + output.size(); }
    size_t BlocksFor(size_t tokens) const;
    bool NeedsBlock() const;
    bool PromptDone() const;
};

inline size_t BlocksForTokens(size_t tokens, int block_tokens, int ring_blocks) {
    if (tokens == 0) return 0;
    const size_t per =
        block_tokens > 0 ? (tokens + size_t(block_tokens) - 1) / size_t(block_tokens) : 1;
    return size_t(std::max(0, ring_blocks)) + per;
}

inline size_t Sequence::BlocksFor(size_t tokens) const {
    return BlocksForTokens(tokens, block_tokens, ring_blocks);
}

inline bool Sequence::NeedsBlock() const {
    if (block_tokens <= 0) return true;
    // The last emitted token is not yet in the KV cache, so the cache holds
    // CachedTokens() - 1 tokens; a fresh block is needed when that count is an
    // exact multiple of the block size.
    return CachedTokens() >= 1 && (CachedTokens() - 1) % size_t(block_tokens) == 0;
}

inline bool Sequence::PromptDone() const { return prefill_pos >= prompt.size(); }
