#include "ui/repl.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "chat/template.h"
#include "runtime/engine.h"
#include "tokenizer/tokenizer.h"

namespace {

bool IsMarker(const std::string& s) {
    return s.size() >= 4 && s.compare(0, 2, "<|") == 0 &&
           s.compare(s.size() - 2, 2, "|>") == 0;
}

size_t CommonPrefix(const std::vector<TokenId>& a, const std::vector<TokenId>& b) {
    size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

bool Contains(const std::vector<SequenceId>& ids, SequenceId id) {
    return std::find(ids.begin(), ids.end(), id) != ids.end();
}

}  // namespace

Repl::Repl(Engine& engine, ITokenizer& tokenizer)
    : engine_(engine), tokenizer_(tokenizer) {
    owned_chat_ = std::make_unique<ChatTemplate>(tokenizer);
    chat_ = owned_chat_.get();
}

Repl::Repl(Engine& engine, ITokenizer& tokenizer, ChatTemplate& chat)
    : engine_(engine), tokenizer_(tokenizer), chat_(&chat) {}

void Repl::Run() {
    std::cout << "inkling chat — /exit quits, /new resets the session, /stats\n";
    std::string line;
    while (true) {
        std::cout << "> " << std::flush;
        if (!std::getline(std::cin, line)) break;
        if (line.empty()) continue;
        if (line == "/exit" || line == "/quit") break;
        if (line == "/new") {
            ResetSession();
            std::cout << "new session\n";
            continue;
        }
        if (line == "/stats") {
            PrintStats();
            continue;
        }
        HandleTurn(line);
    }
}

void Repl::HandleTurn(const std::string& line) {
    std::vector<SequenceId> before = engine_.IdleSessions();
    if (session_id_ && !Contains(before, *session_id_)) {
        session_id_.reset();
        session_tokens_.clear();
    }

    history_.push_back({"user", line});
    std::vector<TokenId> full = tokenizer_.Encode(chat_->Render(history_));

    std::vector<TokenId> delta;
    if (session_id_ && !session_tokens_.empty()) {
        size_t n = CommonPrefix(full, session_tokens_);
        delta.assign(full.begin() + n, full.end());
    } else {
        delta = full;
    }
    if (delta.empty()) delta = full;

    SamplingParams params;
    RequestId request = engine_.Submit(delta, params, session_id_);
    if (session_id_) {
        session_tokens_.insert(session_tokens_.end(), delta.begin(), delta.end());
    } else {
        session_tokens_ = delta;
    }

    decoder_.Reset();
    std::string turn_text;
    int generated = 0;
    auto t0 = std::chrono::steady_clock::now();
    bool timed = false;
    bool done = false;

    while (!done) {
        if (engine_.HasWork()) {
            if (!timed) {
                t0 = std::chrono::steady_clock::now();
                timed = true;
            }
            engine_.Step();
        }
        while (auto event = engine_.Poll(request)) {
            if (event->kind == TokenEvent::Kind::Error) {
                std::cout << "\n[error] " << event->error << "\n" << std::flush;
                done = true;
                break;
            }
            if (event->kind == TokenEvent::Kind::Done) {
                if (timed) {
                    double secs =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                            .count();
                    last_turn_tps_ = secs > 0.0 ? generated / secs : 0.0;
                }
                last_turn_tokens_ = generated;
                std::cout << decoder_.Flush() << "\n" << std::flush;
                if (!turn_text.empty()) history_.push_back({"model", turn_text});
                std::vector<SequenceId> after = engine_.IdleSessions();
                for (SequenceId id : after) {
                    if (!Contains(before, id)) {
                        session_id_ = id;
                        break;
                    }
                }
                done = true;
                break;
            }
            ++generated;
            session_tokens_.push_back(event->token);
            std::string piece =
                event->text.empty() ? tokenizer_.Decode({event->token}) : event->text;
            if (IsMarker(piece)) continue;
            std::string text = decoder_.Push(piece);
            if (!text.empty()) {
                turn_text += text;
                std::cout << text << std::flush;
            }
        }
        if (!done && !engine_.HasWork()) break;
    }
}

void Repl::ResetSession() {
    session_id_.reset();
    session_tokens_.clear();
    history_.clear();
    decoder_.Reset();
}

void Repl::PrintStats() {
    std::cout << "last turn: " << last_turn_tokens_ << " tokens, " << std::fixed
              << std::setprecision(1) << last_turn_tps_ << " tok/s\n";
}
