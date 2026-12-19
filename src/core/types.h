#pragma once
#include <cstdint>
#include <string>
#include <vector>

using TokenId = int32_t;
using RequestId = uint64_t;
using SequenceId = uint64_t;

enum class RequestState { Waiting, Prefilling, Decoding, Idle };

struct ChatMessage {
    std::string role;
    std::string content;
};

struct SamplingParams {
    float temperature = 1.0f;
    int top_k = -1;
    float top_p = 1.0f;
    int max_tokens = 1024;
};
