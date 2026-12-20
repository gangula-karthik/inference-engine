#pragma once
#include <string>
#include <vector>
#include "tokenizer/tokenizer.h"

class ChatTemplate {
public:
    ChatTemplate(const ITokenizer& tokenizer, double thinking_effort = 0.9);
    std::string Render(const std::vector<ChatMessage>& messages) const;

private:
    static std::string FormatEffort(double effort);
    std::string effort_msg_;
};
