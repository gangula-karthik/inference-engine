#pragma once
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include "core/types.h"

class ChatTemplate;
class Engine;
class ITokenizer;

struct TextDecoder {
    std::string Push(std::string_view piece) {
        pending_.append(piece.data(), piece.size());
        std::string out;
        size_t i = 0;
        while (i < pending_.size()) {
            size_t n = SeqLen(static_cast<unsigned char>(pending_[i]));
            if (n == 0) {
                out += pending_[i++];
                continue;
            }
            if (i + n > pending_.size()) break;
            bool ok = true;
            for (size_t j = 1; j < n; ++j) {
                if ((static_cast<unsigned char>(pending_[i + j]) & 0xC0) != 0x80) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                out += pending_[i++];
                continue;
            }
            out.append(pending_, i, n);
            i += n;
        }
        pending_.erase(0, i);
        return out;
    }

    std::string Flush() {
        std::string out;
        out.swap(pending_);
        return out;
    }

    void Reset() { pending_.clear(); }
    bool Empty() const { return pending_.empty(); }

private:
    static size_t SeqLen(unsigned char b) {
        if (b < 0x80) return 1;
        if ((b & 0xE0) == 0xC0) return 2;
        if ((b & 0xF0) == 0xE0) return 3;
        if ((b & 0xF8) == 0xF0) return 4;
        return 0;
    }

    std::string pending_;
};

class Repl {
public:
    Repl(Engine& engine, ITokenizer& tokenizer);
    Repl(Engine& engine, ITokenizer& tokenizer, ChatTemplate& chat);
    void Run();

private:
    void HandleTurn(const std::string& line);
    void ResetSession();
    void PrintStats();

    Engine& engine_;
    ITokenizer& tokenizer_;
    ChatTemplate* chat_ = nullptr;
    std::unique_ptr<ChatTemplate> owned_chat_;
    std::vector<ChatMessage> history_;
    std::vector<TokenId> session_tokens_;
    std::optional<SequenceId> session_id_;
    TextDecoder decoder_;
    int last_turn_tokens_ = 0;
    double last_turn_tps_ = 0.0;
};
