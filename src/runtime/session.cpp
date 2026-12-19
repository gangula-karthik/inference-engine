#include "runtime/session.h"

Session::Session(SequenceId id, const ModelConfig& config, BlockPool& pool)
    : id_(id), config_(config), pool_(pool), cache_(std::make_unique<KVCache>(config, pool)) {}

Session::~Session() = default;

KVCache& Session::cache() { return *cache_; }

const std::vector<ChatMessage>& Session::history() const { return history_; }

void Session::AppendHistory(ChatMessage message) { history_.push_back(std::move(message)); }

uint64_t Session::last_used() const { return last_used_; }

void Session::Touch(uint64_t now) { last_used_ = now; }

SequenceId Session::id() const { return id_; }
