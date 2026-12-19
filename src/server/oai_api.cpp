#include "server/oai_api.h"

#include <cstdio>
#include <ctime>

#include <simdjson.h>

namespace {

std::string EscapeJson(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

long long UnixNow() { return static_cast<long long>(std::time(nullptr)); }

std::string IdField(RequestId request) {
    return "\"chatcmpl-" + std::to_string(request) + "\"";
}

bool ValidRole(std::string_view role) {
    return role == "system" || role == "user" || role == "assistant";
}

std::string ParseMessages(simdjson::ondemand::value messages,
                          std::vector<ChatMessage>& out, std::string& error) {
    if (messages.type() != simdjson::ondemand::json_type::array) {
        return "messages must be an array";
    }
    auto arr_result = messages.get_array();
    if (arr_result.error()) {
        return "messages must be an array";
    }
    size_t i = 0;
    for (auto elem : arr_result.value()) {
        simdjson::ondemand::value v;
        if (elem.get(v) || v.type() != simdjson::ondemand::json_type::object) {
            return "messages[" + std::to_string(i) + "] must be an object";
        }
        ChatMessage msg;
        bool have_role = false, have_content = false;
        for (auto field : v.get_object()) {
            std::string_view key;
            if (field.unescaped_key().get(key)) continue;
            if (key == "role") {
                std::string_view role;
                if (field.value().get_string(role)) {
                    return "messages[" + std::to_string(i) + "].role must be a string";
                }
                if (!ValidRole(role)) {
                    return "messages[" + std::to_string(i) + "].role must be one of system, user, assistant";
                }
                msg.role = std::string(role);
                have_role = true;
            } else if (key == "content") {
                std::string_view content;
                if (field.value().get_string(content)) {
                    return "messages[" + std::to_string(i) + "].content must be a string";
                }
                msg.content = std::string(content);
                have_content = true;
            }
        }
        if (!have_role || !have_content) {
            return "messages[" + std::to_string(i) + "] must have string role and content";
        }
        out.push_back(std::move(msg));
        ++i;
    }
    if (out.empty()) {
        return "messages must not be empty";
    }
    return "";
}

}  // namespace

std::optional<ChatCompletionRequest> OaiApi::ParseChatCompletion(const std::string& body,
                                                                 std::string& error) {
    error.clear();
    simdjson::ondemand::parser parser;
    simdjson::padded_string padded(body);
    simdjson::ondemand::document doc;
    auto iter = parser.iterate(padded);
    if (iter.error()) {
        error = "invalid JSON body";
        return std::nullopt;
    }
    doc = std::move(iter.value());
    if (doc.type() != simdjson::ondemand::json_type::object) {
        error = "request body must be a JSON object";
        return std::nullopt;
    }

    ChatCompletionRequest req;
    bool have_messages = false;
    for (auto field : doc.get_object()) {
        std::string_view key;
        if (field.unescaped_key().get(key)) {
            error = "invalid JSON body";
            return std::nullopt;
        }
        simdjson::ondemand::value v = field.value();
        if (key == "messages") {
            std::string err = ParseMessages(v, req.messages, error);
            if (!err.empty()) {
                error = err;
                return std::nullopt;
            }
            have_messages = true;
        } else if (key == "model") {
            auto model = v.get_string();
            if (model.error()) {
                error = "model must be a string";
                return std::nullopt;
            }
            req.model = std::string(model.value());
        } else if (key == "temperature") {
            auto t = v.get_double();
            if (t.error()) {
                error = "temperature must be a number";
                return std::nullopt;
            }
            req.params.temperature = static_cast<float>(t.value());
        } else if (key == "top_p") {
            auto p = v.get_double();
            if (p.error()) {
                error = "top_p must be a number";
                return std::nullopt;
            }
            req.params.top_p = static_cast<float>(p.value());
        } else if (key == "top_k") {
            auto k = v.get_int64();
            if (k.error()) {
                error = "top_k must be an integer";
                return std::nullopt;
            }
            req.params.top_k = static_cast<int>(k.value());
        } else if (key == "max_tokens") {
            auto m = v.get_int64();
            if (m.error()) {
                error = "max_tokens must be an integer";
                return std::nullopt;
            }
            req.params.max_tokens = static_cast<int>(m.value());
        } else if (key == "stream") {
            auto s = v.get_bool();
            if (s.error()) {
                error = "stream must be a boolean";
                return std::nullopt;
            }
            req.stream = s.value();
        }
    }
    if (!have_messages) {
        error = "missing required field: messages";
        return std::nullopt;
    }
    return req;
}

std::string OaiApi::ChatCompletionResponse(RequestId request, const std::string& model,
                                           const std::vector<TokenEvent>& events,
                                           size_t prompt_tokens) {
    std::string content;
    size_t completion_tokens = 0;
    for (const auto& ev : events) {
        if (ev.kind == TokenEvent::Kind::Token) {
            content += ev.text;
            ++completion_tokens;
        }
    }
    std::string out;
    out.reserve(content.size() + 256);
    out += "{\"id\": " + IdField(request);
    out += ", \"object\": \"chat.completion\"";
    out += ", \"created\": " + std::to_string(UnixNow());
    out += ", \"model\": \"" + EscapeJson(model) + "\"";
    out += ", \"choices\": [{\"index\": 0, \"message\": {\"role\": \"assistant\", \"content\": \"";
    out += EscapeJson(content);
    out += "\"}, \"finish_reason\": \"stop\"}]";
    out += ", \"usage\": {\"prompt_tokens\": " + std::to_string(prompt_tokens);
    out += ", \"completion_tokens\": " + std::to_string(completion_tokens);
    out += ", \"total_tokens\": " + std::to_string(prompt_tokens + completion_tokens);
    out += "}}";
    return out;
}

std::string OaiApi::ChunkHeader(RequestId request, const std::string& model) {
    std::string out;
    out += "data: {\"id\": " + IdField(request);
    out += ", \"object\": \"chat.completion.chunk\"";
    out += ", \"created\": " + std::to_string(UnixNow());
    out += ", \"model\": \"" + EscapeJson(model) + "\"";
    out += ", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\n";
    return out;
}

std::string OaiApi::ChunkDelta(RequestId request, const std::string& model,
                               const TokenEvent& event) {
    if (event.kind != TokenEvent::Kind::Token || event.text.empty()) return "";
    std::string out;
    out += "data: {\"id\": " + IdField(request);
    out += ", \"object\": \"chat.completion.chunk\"";
    out += ", \"created\": " + std::to_string(UnixNow());
    out += ", \"model\": \"" + EscapeJson(model) + "\"";
    out += ", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"";
    out += EscapeJson(event.text);
    out += "\"}, \"finish_reason\": null}]}\n\n";
    return out;
}

std::string OaiApi::ChunkDone(RequestId request, const std::string& model) {
    std::string out;
    out += "data: {\"id\": " + IdField(request);
    out += ", \"object\": \"chat.completion.chunk\"";
    out += ", \"created\": " + std::to_string(UnixNow());
    out += ", \"model\": \"" + EscapeJson(model) + "\"";
    out += ", \"choices\": [{\"index\": 0, \"delta\": {}, \"finish_reason\": \"stop\"}]}\n\n";
    out += "data: [DONE]\n\n";
    return out;
}

std::string OaiApi::ModelsResponse(const std::string& model) {
    return "{\"object\": \"list\", \"data\": [{\"id\": \"" + EscapeJson(model) +
           "\", \"object\": \"model\", \"created\": " + std::to_string(UnixNow()) +
           ", \"owned_by\": \"local\"}]}";
}

std::string OaiApi::ErrorResponse(const std::string& message, const std::string& type) {
    return "{\"error\": {\"message\": \"" + EscapeJson(message) + "\", \"type\": \"" +
           EscapeJson(type) + "\", \"code\": null}}";
}

std::string OaiApi::SanitizeDelta(const TokenEvent& event, std::optional<TokenId> control_token) {
    if (event.kind != TokenEvent::Kind::Token) return "";
    if (control_token && event.token == *control_token) return "";
    const std::string& s = event.text;
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (i + 1 < s.size() && s[i] == '<' && s[i + 1] == '|') {
            size_t close = s.find("|>", i + 2);
            if (close != std::string::npos) {
                i = close + 2;
                continue;
            }
        }
        out += s[i++];
    }
    return out;
}
