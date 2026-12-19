#pragma once
#include <optional>
#include <string>
#include "core/types.h"
#include "runtime/request.h"

struct ChatCompletionRequest {
    std::vector<ChatMessage> messages;
    SamplingParams params;
    bool stream = false;
    std::string model;
};

class OaiApi {
public:
    static std::optional<ChatCompletionRequest> ParseChatCompletion(const std::string& body,
                                                                    std::string& error);
    static std::string ChatCompletionResponse(RequestId request, const std::string& model,
                                              const std::vector<TokenEvent>& events,
                                              size_t prompt_tokens = 0);
    static std::string ChunkHeader(RequestId request, const std::string& model);
    static std::string ChunkDelta(RequestId request, const std::string& model,
                                  const TokenEvent& event);
    static std::string ChunkDone(RequestId request, const std::string& model);
    static std::string ModelsResponse(const std::string& model);
    static std::string ErrorResponse(const std::string& message, const std::string& type);
    static std::string SanitizeDelta(const TokenEvent& event, std::optional<TokenId> control_token);
};
