#include "runtime/engine.h"
#include <algorithm>
#include <cstdio>
#include <map>
#include <unordered_map>
#include "cache/block_pool.h"
#include "cache/kv_cache.h"
#include "model/model.h"
#include "runtime/scheduler.h"
#include "runtime/session.h"
#include "sampling/sampler.h"
#include "tokenizer/tokenizer.h"

struct Engine::Impl {
    const ModelConfig& config;
    IModel& model;
    ITokenizer& tokenizer;
    SamplerFactory make_sampler;
    BlockPool& pool;
    Scheduler scheduler;
    int block_tokens;
    size_t ring_blocks = 0;
    size_t capacity_blocks;
    uint64_t next_request = 1;
    uint64_t next_session = 1;
    uint64_t step_clock = 0;

    struct SessionRecord {
        std::unique_ptr<Session> session;
        std::vector<TokenId> cached_tokens;
        uint64_t prefix_hash = 0;
        size_t groups_hashed = 0;
        int active = 0;
    };
    std::map<SequenceId, SessionRecord> sessions;
    std::unordered_map<SequenceId, std::deque<Sequence*>> blocked;

    std::deque<Sequence*> waiting;
    std::vector<Sequence*> running;
    std::map<RequestId, std::unique_ptr<Sequence>> sequences;

    static size_t RingBlocksFor(const ModelConfig& config, BlockPool& pool) {
        if (pool.BlockBytes() == 0) return 0;
        size_t sliding = 0;
        for (int l : config.LayerIndices())
            if (config.LayerIsSliding(l)) ++sliding;
        if (sliding == 0) return 0;
        size_t bytes = sliding * 2 * size_t(config.num_key_value_heads) *
                       size_t(2 * config.sliding_window_size) *
                       size_t(config.head_dim) * 2;
        return (bytes + pool.BlockBytes() - 1) / pool.BlockBytes();
    }

    Impl(const ModelConfig& c, IModel& m, ITokenizer& t, SamplerFactory s, BlockPool& p)
        : config(c), model(m), tokenizer(t), make_sampler(std::move(s)), pool(p),
          scheduler(MakeBudget()) {
        block_tokens = pool.BlockTokens() > 0 ? pool.BlockTokens() : 64;
        ring_blocks = RingBlocksFor(c, p);
        capacity_blocks = pool.BlockBytes() == 0 ? SIZE_MAX : pool.FreeBlocks() + pool.UsedBlocks();
    }

    StepBudget MakeBudget() {
        StepBudget b;
        b.block_tokens = pool.BlockTokens() > 0 ? pool.BlockTokens() : 64;
        b.ring_blocks = int(RingBlocksFor(config, pool));
        return b;
    }

    size_t BlocksFor(size_t tokens) const {
        if (tokens == 0) return 0;
        size_t per = (tokens + size_t(block_tokens) - 1) / size_t(block_tokens);
        return ring_blocks + per;
    }

    bool HasWork() const { return !waiting.empty() || !running.empty() || !blocked.empty(); }

    Sequence* Find(RequestId r) {
        auto it = sequences.find(r);
        return it == sequences.end() ? nullptr : it->second.get();
    }

    void PushEvent(Sequence* seq, TokenEvent ev) { seq->events.push_back(std::move(ev)); }

    void Finish(Sequence* seq, TokenEvent::Kind kind, TokenId token, std::string error) {
        TokenEvent ev;
        ev.kind = kind;
        ev.token = token;
        ev.error = std::move(error);
        if (kind == TokenEvent::Kind::Done && token >= 0)
            ev.text = tokenizer.Decode({token});
        PushEvent(seq, std::move(ev));
        seq->state = RequestState::Idle;
        auto it = std::find(running.begin(), running.end(), seq);
        if (it != running.end()) running.erase(it);
        SessionRecord& rec = sessions[seq->session];
        rec.active = 0;
        Unblock(seq->session);
    }

    void Unblock(SequenceId sid) {
        auto it = blocked.find(sid);
        if (it == blocked.end() || it->second.empty()) return;
        Sequence* seq = it->second.front();
        it->second.pop_front();
        if (it->second.empty()) blocked.erase(it);
        waiting.push_back(seq);
        sessions[sid].active = 1;
    }

    void EvictSession(SequenceId sid) {
        auto it = sessions.find(sid);
        if (it == sessions.end()) return;
        it->second.session->cache().Release();
        sessions.erase(it);
    }

    bool EvictLruIdle(SequenceId exclude = UINT64_MAX) {
        SequenceId victim = 0;
        bool found = false;
        uint64_t best = 0;
        for (auto& [sid, rec] : sessions) {
            if (sid == exclude || rec.active > 0) continue;
            if (!found || rec.session->last_used() < best) {
                found = true;
                best = rec.session->last_used();
                victim = sid;
            }
        }
        if (!found) return false;
        EvictSession(victim);
        return true;
    }

    void Preempt(Sequence* seq) {
        SessionRecord& rec = sessions[seq->session];
        rec.session->cache().Release();
        std::vector<TokenId> full(rec.cached_tokens);
        full.insert(full.end(), seq->prompt.begin() + seq->prefill_pos, seq->prompt.end());
        seq->prompt = std::move(full);
        rec.cached_tokens.clear();
        rec.prefix_hash = 0;
        rec.groups_hashed = 0;
        seq->output.clear();
        seq->prefill_pos = 0;
        seq->state = RequestState::Waiting;
        waiting.push_front(seq);
    }

    void PreemptNewest(Sequence* exclude) {
        for (size_t i = running.size(); i-- > 0;) {
            Sequence* victim = running[i];
            if (victim == exclude || victim->state == RequestState::Waiting) continue;
            running.erase(running.begin() + i);
            Preempt(victim);
            return;
        }
    }

    bool EnsureBlocks(size_t needed, Sequence* current) {
        while (pool.FreeBlocks() < needed && EvictLruIdle(current->session)) {}
        while (pool.FreeBlocks() < needed) {
            size_t before = running.size();
            PreemptNewest(current);
            if (running.size() == before) break;
        }
        return pool.FreeBlocks() >= needed;
    }

    void EmitToken(Sequence* seq, TokenId token) {
        SessionRecord& rec = sessions[seq->session];
        seq->output.push_back(token);
        seq->generated++;
        rec.cached_tokens.push_back(token);
        if (token == config.eos_token_id) {
            Finish(seq, TokenEvent::Kind::Done, token, "");
            return;
        }
        TokenEvent ev;
        ev.kind = TokenEvent::Kind::Token;
        ev.token = token;
        ev.text = tokenizer.Decode({token});
        PushEvent(seq, std::move(ev));
        if (seq->generated >= size_t(std::max(1, seq->params.max_tokens)))
            Finish(seq, TokenEvent::Kind::Done, -1, "");
    }

    std::optional<mx::array> RunForward(Sequence* seq, const std::vector<TokenId>& slice, size_t needed) {
        try {
            return model.Forward(slice, sessions[seq->session].session->cache());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[engine] forward failed: %s\n", e.what());
            size_t free_before = pool.FreeBlocks();
            while (pool.FreeBlocks() < needed && EvictLruIdle(seq->session)) {}
            while (pool.FreeBlocks() < needed) {
                size_t before = running.size();
                PreemptNewest(seq);
                if (running.size() == before) break;
            }
            auto it = std::find(running.begin(), running.end(), seq);
            if (it != running.end()) running.erase(it);
            if (pool.FreeBlocks() < needed && running.empty() && !EvictLruIdle(seq->session)) {
                Finish(seq, TokenEvent::Kind::Error, -1, "kv pool exhausted");
            } else if (pool.FreeBlocks() == free_before) {
                Finish(seq, TokenEvent::Kind::Error, -1, e.what());
            } else {
                Preempt(seq);
            }
            return std::nullopt;
        }
    }

    void AdvanceGroups(SessionRecord& rec) {
        if (block_tokens <= 0) return;
        const size_t bt = size_t(block_tokens);
        while ((rec.groups_hashed + 1) * bt <= rec.cached_tokens.size()) {
            const TokenId* ids = rec.cached_tokens.data() + rec.groups_hashed * bt;
            const uint64_t h = HashTokens(rec.prefix_hash, ids, bt);
            if (!rec.session->cache().OnGroupComplete(h)) break;
            rec.prefix_hash = h;
            rec.groups_hashed++;
        }
    }

    void Execute(Sequence* seq, int chunk) {
        if (seq->state != RequestState::Prefilling && seq->state != RequestState::Decoding) return;
        SessionRecord& rec = sessions[seq->session];
        size_t cached = rec.cached_tokens.size();
        size_t need;
        std::vector<TokenId> slice;
        if (seq->state == RequestState::Prefilling) {
            size_t start = seq->prefill_pos;
            size_t len = std::min(size_t(std::max(0, chunk)), seq->prompt.size() - start);
            if (len == 0) return;
            slice.assign(seq->prompt.begin() + start, seq->prompt.begin() + start + len);
            need = BlocksFor(cached + len) - BlocksFor(cached);
            if (!EnsureBlocks(need, seq)) {
                if (running.size() <= 1 && !EvictLruIdle(seq->session))
                    Finish(seq, TokenEvent::Kind::Error, -1, "kv pool exhausted");
                return;
            }
            auto logits = RunForward(seq, slice, need);
            if (!logits) return;
            seq->prefill_pos += len;
            rec.cached_tokens.insert(rec.cached_tokens.end(), slice.begin(), slice.end());
            AdvanceGroups(rec);
            if (seq->PromptDone()) {
                seq->state = RequestState::Decoding;
                EmitToken(seq, seq->sampler->Sample(*logits));
            } else {
                rec.session->cache().Eval();
            }
        } else {
            if (seq->output.empty()) return;
            slice.assign(1, seq->output.back());
            // cached includes the pending token (not yet in KV): real KV = cached - 1.
            size_t real_kv = cached > 0 ? cached - 1 : 0;
            need = BlocksFor(real_kv + 1) - BlocksFor(real_kv);
            if (!EnsureBlocks(need, seq)) {
                if (running.size() <= 1 && !EvictLruIdle(seq->session))
                    Finish(seq, TokenEvent::Kind::Error, -1, "kv pool exhausted");
                return;
            }
            auto logits = RunForward(seq, slice, need);
            if (!logits) return;
            // Hash groups before EmitToken: the pending token is not in the KV
            // slab yet, so a group ending on it must not be consumed early.
            AdvanceGroups(rec);
            EmitToken(seq, seq->sampler->Sample(*logits));
        }
    }

    void EvictWhenStarved() {
        while (!waiting.empty()) {
            Sequence* head = waiting.front();
            auto it = sessions.find(head->session);
            size_t ctx = it != sessions.end() ? it->second.cached_tokens.size() : 0;
            size_t need = BlocksFor(ctx + head->prompt.size() - head->prefill_pos) + 2;
            if (pool.FreeBlocks() >= need) break;
            if (!EvictLruIdle()) break;
        }
    }

    void Step() {
        if (!HasWork()) return;
        step_clock++;

        EvictWhenStarved();

        Scheduler::Plan plan = scheduler.PlanStep(running, waiting, pool.FreeBlocks());

        for (Sequence* victim : plan.preempted) {
            auto it = std::find(running.begin(), running.end(), victim);
            if (it != running.end()) running.erase(it);
            Preempt(victim);
        }

        for (Sequence* seq : plan.batch) {
            if (seq->state != RequestState::Waiting) continue;
            auto it = std::find(waiting.begin(), waiting.end(), seq);
            if (it != waiting.end()) waiting.erase(it);
            seq->state = seq->PromptDone() ? RequestState::Decoding : RequestState::Prefilling;
            running.push_back(seq);
        }

        for (size_t i = 0; i < plan.batch.size(); i++)
            Execute(plan.batch[i], i < plan.chunks.size() ? plan.chunks[i] : 0);

        for (Sequence* seq : running) sessions[seq->session].session->Touch(step_clock);

        EvictWhenStarved();
    }

    RequestId Submit(const std::vector<TokenId>& prompt, const SamplingParams& params,
                     std::optional<SequenceId> session) {
        RequestId rid = next_request++;
        if (prompt.empty()) {
            auto seq = std::make_unique<Sequence>();
            TokenEvent ev;
            ev.kind = TokenEvent::Kind::Error;
            ev.error = "empty prompt";
            seq->events.push_back(std::move(ev));
            seq->state = RequestState::Idle;
            sequences[rid] = std::move(seq);
            return rid;
        }
        SequenceId sid;
        bool known = session && sessions.count(*session) > 0;
        if (known) {
            sid = *session;
            sessions[sid].session->Touch(step_clock);
        } else {
            sid = session ? *session : next_session++;
            next_session = std::max(next_session, sid + 1);
            SessionRecord rec;
            rec.session = std::make_unique<Session>(sid, config, pool);
            sessions[sid] = std::move(rec);
        }
        SessionRecord& rec = sessions[sid];

        auto seq = std::make_unique<Sequence>();
        Sequence* raw = seq.get();
        seq->request = rid;
        seq->session = sid;
        seq->prompt = prompt;
        seq->params = params;
        seq->sampler = make_sampler(params);
        seq->block_tokens = block_tokens;
        seq->ring_blocks = int(ring_blocks);
        seq->last_used = step_clock;
        sequences[rid] = std::move(seq);

        size_t projected = rec.cached_tokens.size() + prompt.size();
        if (capacity_blocks != SIZE_MAX && BlocksFor(projected) + 1 > capacity_blocks) {
            TokenEvent ev;
            ev.kind = TokenEvent::Kind::Error;
            ev.error = "prompt exceeds kv pool capacity";
            PushEvent(raw, std::move(ev));
            raw->state = RequestState::Idle;
            return rid;
        }

        if (rec.active > 0) {
            blocked[sid].push_back(raw);
        } else {
            waiting.push_back(raw);
            rec.active = 1;
        }
        return rid;
    }

    std::optional<TokenEvent> Poll(RequestId request) {
        auto it = sequences.find(request);
        if (it == sequences.end()) return std::nullopt;
        Sequence* seq = it->second.get();
        if (seq->events.empty()) return std::nullopt;
        TokenEvent ev = std::move(seq->events.front());
        seq->events.pop_front();
        if ((ev.kind == TokenEvent::Kind::Done || ev.kind == TokenEvent::Kind::Error) &&
            seq->events.empty()) {
            sequences.erase(it);
        }
        return ev;
    }

    std::vector<SequenceId> IdleSessions() const {
        std::vector<std::pair<uint64_t, SequenceId>> ordered;
        for (auto& [sid, rec] : sessions)
            if (rec.active == 0) ordered.push_back({rec.session->last_used(), sid});
        std::sort(ordered.begin(), ordered.end());
        std::vector<SequenceId> ids;
        for (auto& [stamp, sid] : ordered) ids.push_back(sid);
        return ids;
    }
};

Engine::Engine(const ModelConfig& config, IModel& model, ITokenizer& tokenizer,
               SamplerFactory make_sampler, BlockPool& pool)
    : impl_(std::make_unique<Impl>(config, model, tokenizer, std::move(make_sampler), pool)) {}

Engine::~Engine() = default;

RequestId Engine::Submit(const std::vector<TokenId>& prompt, const SamplingParams& params,
                         std::optional<SequenceId> session) {
    return impl_->Submit(prompt, params, session);
}

std::optional<TokenEvent> Engine::Poll(RequestId request) { return impl_->Poll(request); }

void Engine::Step() { impl_->Step(); }

bool Engine::HasWork() const { return impl_->HasWork(); }

std::vector<SequenceId> Engine::IdleSessions() const { return impl_->IdleSessions(); }
