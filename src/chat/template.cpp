#include "chat/template.h"

#include <cstdlib>
#include <cstdio>
#include <stdexcept>

namespace {

constexpr const char* kSystemOpen = "<|message_system|><|content_text|>";
constexpr const char* kUserOpen = "<|message_user|><|content_text|>";
constexpr const char* kModelOpen = "<|message_model|><|content_text|>";
constexpr const char* kEndMessage = "<|end_message|>";
constexpr const char* kModelEndSampling = "<|content_model_end_sampling|>";

}  // namespace

std::string ChatTemplate::FormatEffort(double effort) {
    if (!(effort >= 0.0 && effort <= 0.99))
        throw std::invalid_argument("thinking_effort must be in [0.0, 0.99]");
    if (effort == 0.0) return "0";
    char buf[32];
    for (int prec = 1; prec <= 17; prec++) {
        std::snprintf(buf, sizeof buf, "%.*g", prec, effort);
        if (std::strtod(buf, nullptr) == effort) return buf;
    }
    return buf;
}

ChatTemplate::ChatTemplate(const ITokenizer& tokenizer, double thinking_effort)
    : thinking_effort_(thinking_effort) {
    (void)tokenizer;
    FormatEffort(thinking_effort_);
}

std::string ChatTemplate::Render(const std::vector<ChatMessage>& messages) const {
    const std::string effort_msg = std::string(kSystemOpen) + "Thinking effort level: " +
                                   FormatEffort(thinking_effort_) + kEndMessage;
    std::string out;
    bool effort_emitted = false;
    for (const ChatMessage& msg : messages) {
        const bool is_system = msg.role == "system" || msg.role == "developer";
        if (!effort_emitted && !is_system) {
            out += effort_msg;
            effort_emitted = true;
        }
        if (is_system) {
            out += kSystemOpen;
        } else if (msg.role == "user") {
            out += kUserOpen;
        } else if (msg.role == "assistant" || msg.role == "model") {
            out += kModelOpen;
        } else {
            throw std::invalid_argument("unknown message role: " + msg.role);
        }
        out += msg.content;
        out += kEndMessage;
        if (msg.role == "assistant" || msg.role == "model") out += kModelEndSampling;
    }
    if (!effort_emitted) out += effort_msg;
    return out;
}
