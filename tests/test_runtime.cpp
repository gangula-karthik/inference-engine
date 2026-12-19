#include <doctest/doctest.h>
#include <algorithm>
#include <map>
#include <set>
#include "cache/block_pool.h"
#include "cache/kv_cache.h"
#include "core/model_config.h"
#include "model/model.h"
#include "runtime/engine.h"
#include "runtime/scheduler.h"
#include "sampling/sampler.h"
#include "tokenizer/tokenizer.h"

namespace {

constexpr int kVocab = 64;

class FakeModel : public IModel {
public:
    int calls = 0;
    std::vector<std::vector<TokenId>> slices;
    int n_kv = 2;
    int head_dim = 8;
    int visits = 2;

    mx::array Forward(const std::vector<TokenId>& tokens, CacheView& cache) override {
        calls++;
        slices.push_back(tokens);
        int t = int(tokens.size());
        mx::array kv = mx::zeros({1, t, n_kv, head_dim}, mx::float32);
        for (int v = 0; v < visits; v++) cache.Append(v, kv, kv);
        TokenId next = (tokens.back() + 1) % kVocab;
        std::vector<float> logits(kVocab, 0.0f);
        logits[size_t(next)] = 1.0f;
        return mx::array(logits.begin(), mx::Shape{kVocab});
    }

    std::vector<size_t> batch_sizes;
    std::vector<mx::array> ForwardBatch(const std::vector<SequenceInput>& batch) override {
        batch_sizes.push_back(batch.size());
        return IModel::ForwardBatch(batch);
    }
};

class FakeSampler : public ISampler {
public:
    TokenId Sample(const mx::array& logits) override { return mx::argmax(logits).item<TokenId>(); }
};

class FakeTokenizer : public ITokenizer {
public:
    std::vector<TokenId> Encode(std::string_view) const override { return {}; }
    std::string Decode(const std::vector<TokenId>& ids) const override {
        std::string s;
        for (TokenId id : ids) s += std::to_string(id) + " ";
        return s;
    }
    TokenId EosId() const override { return 63; }
    std::optional<TokenId> AddedToken(std::string_view) const override { return std::nullopt; }
};

ModelConfig MakeConfig(TokenId eos) {
    ModelConfig c;
    c.num_layers = 7;
    c.loop.core_start = 1;
    c.loop.core_end = 1;
    c.loop.num_passes = 1;
    c.num_key_value_heads = 2;
    c.head_dim = 8;
    c.vocab_size = kVocab;
    c.eos_token_id = eos;
    c.sliding_window_size = 4;
    return c;
}

struct Rig {
    ModelConfig config;
    BlockPool pool;
    FakeModel model;
    FakeTokenizer tokenizer;
    Engine engine;

    Rig(size_t pool_blocks, int block_tokens, TokenId eos)
        : config(MakeConfig(eos)),
          pool(2, 8, block_tokens, 1, pool_blocks * size_t(64 * block_tokens)),
          engine(config, model, tokenizer,
                 [](const SamplingParams&) { return std::make_unique<FakeSampler>(); },
                 pool) {
        model.n_kv = 2;
        model.head_dim = 8;
        model.visits = config.NumVisits();
    }
};

std::vector<TokenId> Prompt(int len, int start) {
    std::vector<TokenId> p;
    for (int i = 0; i < len; i++) p.push_back((start + i) % kVocab);
    return p;
}

std::vector<TokenEvent> RunToDone(Engine& engine, RequestId r) {
    std::vector<TokenEvent> out;
    while (engine.HasWork()) {
        engine.Step();
        while (auto ev = engine.Poll(r)) out.push_back(*ev);
    }
    while (auto ev = engine.Poll(r)) out.push_back(*ev);
    return out;
}

std::vector<TokenId> TokenStream(const std::vector<TokenEvent>& events) {
    std::vector<TokenId> tokens;
    for (const auto& ev : events)
        if (ev.kind == TokenEvent::Kind::Token) tokens.push_back(ev.token);
    return tokens;
}

bool HasDone(const std::vector<TokenEvent>& events) {
    for (const auto& ev : events)
        if (ev.kind == TokenEvent::Kind::Done) return true;
    return false;
}

}  // namespace

TEST_SUITE("runtime") {

TEST_CASE("scheduler admits waiting sequences within budgets") {
    StepBudget b;
    b.max_sequences = 8;
    b.max_prefill_tokens = 128;
    b.block_tokens = 16;
    Scheduler sched(b);

    Sequence a, c;
    a.prompt = Prompt(50, 0);
    c.prompt = Prompt(60, 0);
    std::vector<Sequence*> running;
    std::deque<Sequence*> waiting{&a, &c};

    auto plan = sched.PlanStep(running, waiting, 100);
    REQUIRE(plan.batch.size() == 2);
    CHECK(plan.batch[0] == &a);
    CHECK(plan.batch[1] == &c);
    CHECK(plan.chunks[0] == 50);
    CHECK(plan.chunks[1] == 60);
    CHECK(plan.prefill_tokens == 110);
    CHECK(plan.preempted.empty());
    CHECK(a.state == RequestState::Waiting);
    CHECK(waiting.size() == 2);
}

TEST_CASE("scheduler caps prefill tokens across sequences") {
    StepBudget b;
    b.max_prefill_tokens = 128;
    b.block_tokens = 16;
    Scheduler sched(b);

    Sequence a, c;
    a.prompt = Prompt(100, 0);
    a.state = RequestState::Prefilling;
    c.prompt = Prompt(100, 0);
    std::vector<Sequence*> running{&a};
    std::deque<Sequence*> waiting{&c};

    auto plan = sched.PlanStep(running, waiting, 100);
    REQUIRE(plan.batch.size() == 2);
    CHECK(plan.chunks[0] == 100);
    CHECK(plan.chunks[1] == 28);
    CHECK(plan.prefill_tokens == 128);
}

TEST_CASE("scheduler splits a long prompt into one chunk per step") {
    StepBudget b;
    b.max_prefill_tokens = 128;
    b.block_tokens = 16;
    Scheduler sched(b);

    Sequence a;
    a.prompt = Prompt(300, 0);
    std::vector<Sequence*> running;
    std::deque<Sequence*> waiting{&a};

    auto plan = sched.PlanStep(running, waiting, 100);
    REQUIRE(plan.batch.size() == 1);
    CHECK(plan.chunks[0] == 128);
}

TEST_CASE("scheduler rejects admission when free blocks are short") {
    StepBudget b;
    b.block_tokens = 16;
    Scheduler sched(b);

    Sequence a;
    a.prompt = Prompt(100, 0);
    std::vector<Sequence*> running;
    std::deque<Sequence*> waiting{&a};

    auto plan = sched.PlanStep(running, waiting, 2);
    CHECK(plan.batch.empty());

    plan = sched.PlanStep(running, waiting, 10);
    REQUIRE(plan.batch.size() == 1);
    CHECK(plan.chunks[0] == 100);
}

TEST_CASE("scheduler enforces max sequences") {
    StepBudget b;
    b.block_tokens = 16;
    Scheduler sched(b);

    std::vector<Sequence*> seqs(9);
    std::vector<Sequence*> running;
    std::deque<Sequence*> waiting;
    for (auto& s : seqs) {
        s = new Sequence();
        s->prompt = Prompt(1, 0);
        waiting.push_back(s);
    }

    auto plan = sched.PlanStep(running, waiting, 1000);
    CHECK(plan.batch.size() == 8);
    CHECK(plan.prefill_tokens == 8);
    for (auto* s : seqs) delete s;
}

TEST_CASE("scheduler preempts newest running sequence on starvation") {
    StepBudget b;
    b.block_tokens = 16;
    Scheduler sched(b);

    Sequence old_seq, new_seq;
    old_seq.state = RequestState::Decoding;
    old_seq.block_tokens = 16;
    old_seq.prompt = Prompt(16, 0);
    old_seq.prefill_pos = 16;
    old_seq.output = {1};
    new_seq.state = RequestState::Decoding;
    new_seq.block_tokens = 16;
    new_seq.prompt = Prompt(16, 0);
    new_seq.prefill_pos = 16;
    new_seq.output = {1, 2};

    std::vector<Sequence*> running{&old_seq, &new_seq};
    std::deque<Sequence*> waiting;

    auto plan = sched.PlanStep(running, waiting, 0);
    CHECK(plan.preempted.size() == 1);
    CHECK(plan.preempted[0] == &new_seq);
    REQUIRE(plan.batch.size() == 1);
    CHECK(plan.batch[0] == &old_seq);
}

TEST_CASE("engine has no work when idle and poll is non blocking") {
    Rig rig(64, 16, 63);
    CHECK_FALSE(rig.engine.HasWork());
    CHECK(rig.engine.Poll(999) == std::nullopt);

    SamplingParams params;
    params.max_tokens = 2;
    RequestId r = rig.engine.Submit(Prompt(4, 0), params, std::nullopt);
    CHECK(r != 0);
    CHECK(rig.engine.HasWork());
    CHECK(rig.engine.Poll(r) == std::nullopt);

    auto events = RunToDone(rig.engine, r);
    CHECK(HasDone(events));
    CHECK_FALSE(rig.engine.HasWork());
    CHECK(rig.engine.Poll(r) == std::nullopt);
}

TEST_CASE("chunked prefill splits a 300 token prompt into 128+128+44") {
    Rig rig(64, 16, 63);
    SamplingParams params;
    params.max_tokens = 5;
    RequestId r = rig.engine.Submit(Prompt(300, 0), params, std::nullopt);

    auto events = RunToDone(rig.engine, r);
    REQUIRE(rig.model.slices.size() >= 3);
    CHECK(rig.model.slices[0].size() == 128);
    CHECK(rig.model.slices[1].size() == 128);
    CHECK(rig.model.slices[2].size() == 44);
    for (size_t i = 3; i < rig.model.slices.size(); i++)
        CHECK(rig.model.slices[i].size() == 1);

    auto tokens = TokenStream(events);
    std::vector<TokenId> expected{44, 45, 46, 47, 48};
    CHECK(tokens == expected);
    REQUIRE(events.back().kind == TokenEvent::Kind::Done);
}

TEST_CASE("eos produces a done event") {
    Rig rig(64, 16, 5);
    SamplingParams params;
    params.max_tokens = 10;
    RequestId r = rig.engine.Submit({3, 4}, params, std::nullopt);

    auto events = RunToDone(rig.engine, r);
    REQUIRE(events.size() == 1);
    CHECK(events[0].kind == TokenEvent::Kind::Done);
    CHECK(events[0].token == 5);
    auto tokens = TokenStream(events);
    CHECK(tokens.empty());
}

TEST_CASE("poll drains events in order") {
    Rig rig(64, 16, 63);
    SamplingParams params;
    params.max_tokens = 3;
    RequestId r = rig.engine.Submit({10, 11}, params, std::nullopt);

    auto events = RunToDone(rig.engine, r);
    REQUIRE(events.size() == 4);
    CHECK(events[0].kind == TokenEvent::Kind::Token);
    CHECK(events[0].token == 12);
    CHECK(events[1].token == 13);
    CHECK(events[2].token == 14);
    CHECK(events[3].kind == TokenEvent::Kind::Done);
    for (const auto& ev : events)
        if (ev.kind == TokenEvent::Kind::Token) CHECK_FALSE(ev.text.empty());
}

TEST_CASE("multiple requests interleave with correct token streams") {
    Rig rig(64, 16, 63);
    SamplingParams params;
    params.max_tokens = 3;
    RequestId r1 = rig.engine.Submit({10}, params, std::nullopt);
    RequestId r2 = rig.engine.Submit({20}, params, std::nullopt);

    std::map<RequestId, std::vector<TokenEvent>> events;
    while (rig.engine.HasWork()) {
        rig.engine.Step();
        for (RequestId r : {r1, r2})
            while (auto ev = rig.engine.Poll(r)) events[r].push_back(*ev);
    }
    for (RequestId r : {r1, r2})
        while (auto ev = rig.engine.Poll(r)) events[r].push_back(*ev);

    std::vector<TokenId> expect1{11, 12, 13};
    std::vector<TokenId> expect2{21, 22, 23};
    CHECK(TokenStream(events[r1]) == expect1);
    CHECK(TokenStream(events[r2]) == expect2);
    CHECK(HasDone(events[r1]));
    CHECK(HasDone(events[r2]));
}

TEST_CASE("session reuse prefills only the delta") {
    Rig rig(64, 16, 63);
    SamplingParams params;
    params.max_tokens = 2;
    RequestId r1 = rig.engine.Submit(Prompt(10, 0), params, SequenceId(7));
    auto events1 = RunToDone(rig.engine, r1);
    CHECK(TokenStream(events1) == std::vector<TokenId>{10, 11});

    int calls_after_first = rig.model.calls;
    REQUIRE(calls_after_first == 2);

    // The second turn resends the whole conversation. The KV holds 0..10 (11
    // was sampled last, never fed), so only 11 and the new tokens prefill.
    params.max_tokens = 1;
    std::vector<TokenId> turn2 = Prompt(10, 0);
    for (TokenId t : {10, 11, 20, 21, 22, 23, 24}) turn2.push_back(t);
    RequestId r2 = rig.engine.Submit(turn2, params, SequenceId(7));
    auto events2 = RunToDone(rig.engine, r2);

    CHECK(rig.model.calls == 3);
    REQUIRE(rig.model.slices.size() == 3);
    CHECK(rig.model.slices[2] == std::vector<TokenId>({11, 20, 21, 22, 23, 24}));
    CHECK(TokenStream(events2) == std::vector<TokenId>{25});
}

TEST_CASE("stateless submit continues the idle session holding its prefix") {
    Rig rig(64, 16, 63);
    SamplingParams params;
    params.max_tokens = 2;
    RequestId r1 = rig.engine.Submit(Prompt(10, 0), params, std::nullopt);
    RunToDone(rig.engine, r1);
    REQUIRE(rig.engine.IdleSessions().size() == 1);

    std::vector<TokenId> turn2 = Prompt(10, 0);
    for (TokenId t : {10, 11, 30}) turn2.push_back(t);
    RequestId r2 = rig.engine.Submit(turn2, params, std::nullopt);
    RunToDone(rig.engine, r2);
    CHECK(rig.engine.IdleSessions().size() == 1);
    CHECK(rig.model.slices.back().size() == 1);  // decode step after the delta
    CHECK(rig.model.slices[rig.model.slices.size() - 2] == std::vector<TokenId>({11, 30}));
}

TEST_CASE("a re-rendered reply rolls back to the prompt end and reuses the prompt") {
    Rig rig(64, 16, 63);
    SamplingParams params;
    params.max_tokens = 3;
    RequestId r1 = rig.engine.Submit(Prompt(10, 0), params, std::nullopt);
    RunToDone(rig.engine, r1);  // generated 10, 11, 12

    // The client re-renders the reply differently: only 0..9 still match.
    std::vector<TokenId> turn2 = Prompt(10, 0);
    for (TokenId t : {50, 51, 30}) turn2.push_back(t);
    params.max_tokens = 1;
    RequestId r2 = rig.engine.Submit(turn2, params, std::nullopt);
    auto events = RunToDone(rig.engine, r2);
    CHECK(rig.engine.IdleSessions().size() == 1);
    CHECK(rig.model.slices.back() == std::vector<TokenId>({50, 51, 30}));
    CHECK(TokenStream(events) == std::vector<TokenId>{31});
}

TEST_CASE("a diverged conversation resets the session and prefills in full") {
    Rig rig(64, 16, 63);
    SamplingParams params;
    params.max_tokens = 1;
    RequestId r1 = rig.engine.Submit(Prompt(10, 0), params, SequenceId(3));
    RunToDone(rig.engine, r1);

    std::vector<TokenId> other = Prompt(12, 40);
    RequestId r2 = rig.engine.Submit(other, params, SequenceId(3));
    auto events = RunToDone(rig.engine, r2);
    CHECK(rig.model.slices.back() == other);
    CHECK(TokenStream(events) == std::vector<TokenId>{52});
}

TEST_CASE("preemption restores the sequence to waiting with prompt plus output merged") {
    Rig rig(29, 4, 63);
    SamplingParams params;
    params.max_tokens = 20;
    RequestId r1 = rig.engine.Submit({0}, params, std::nullopt);
    RequestId r2 = rig.engine.Submit({20}, params, std::nullopt);

    std::map<RequestId, std::vector<TokenEvent>> events;
    while (rig.engine.HasWork()) {
        rig.engine.Step();
        for (RequestId r : {r1, r2})
            while (auto ev = rig.engine.Poll(r)) events[r].push_back(*ev);
    }
    for (RequestId r : {r1, r2})
        while (auto ev = rig.engine.Poll(r)) events[r].push_back(*ev);

    CHECK(HasDone(events[r1]));
    REQUIRE(HasDone(events[r2]));
    auto tokens = TokenStream(events[r2]);
    REQUIRE(tokens.size() == 20);
    for (size_t i = 0; i < tokens.size(); i++) CHECK(tokens[i] == TokenId(21 + i));

    bool saw_merged_prefill = false;
    for (const auto& slice : rig.model.slices)
        if (slice.size() > 1) saw_merged_prefill = true;
    CHECK(saw_merged_prefill);
}

TEST_CASE("idle sessions are evicted lru under pressure") {
    Rig rig(32, 4, 63);
    SamplingParams params;
    params.max_tokens = 4;

    RequestId r1 = rig.engine.Submit({5}, params, SequenceId(100));
    RunToDone(rig.engine, r1);
    RequestId r2 = rig.engine.Submit({7}, params, SequenceId(101));
    RunToDone(rig.engine, r2);

    auto idle = rig.engine.IdleSessions();
    REQUIRE(idle.size() == 2);
    CHECK(idle[0] == SequenceId(100));
    CHECK(idle[1] == SequenceId(101));

    params.max_tokens = 20;
    RequestId r3 = rig.engine.Submit({9}, params, std::nullopt);
    auto events = RunToDone(rig.engine, r3);
    CHECK(HasDone(events));

    idle = rig.engine.IdleSessions();
    REQUIRE(idle.size() == 2);
    std::set<SequenceId> remaining(idle.begin(), idle.end());
    CHECK(remaining.count(SequenceId(100)) == 0);
    CHECK(remaining.count(SequenceId(101)) == 1);
}

TEST_CASE("oversized prompt errors immediately") {
    Rig rig(6, 4, 63);
    SamplingParams params;
    params.max_tokens = 4;
    RequestId r = rig.engine.Submit(Prompt(40, 0), params, std::nullopt);
    CHECK_FALSE(rig.engine.HasWork());
    auto ev = rig.engine.Poll(r);
    REQUIRE(ev.has_value());
    CHECK(ev->kind == TokenEvent::Kind::Error);
    CHECK_FALSE(ev->error.empty());
}

TEST_CASE("empty prompt errors") {
    Rig rig(64, 16, 63);
    SamplingParams params;
    RequestId r = rig.engine.Submit({}, params, std::nullopt);
    auto ev = rig.engine.Poll(r);
    REQUIRE(ev.has_value());
    CHECK(ev->kind == TokenEvent::Kind::Error);
}

TEST_CASE("sequence reaching pool exhaustion alone errors") {
    Rig rig(4, 4, 63);
    SamplingParams params;
    params.max_tokens = 40;
    RequestId r = rig.engine.Submit({0}, params, std::nullopt);
    auto events = RunToDone(rig.engine, r);
    bool has_error = false;
    for (const auto& ev : events)
        if (ev.kind == TokenEvent::Kind::Error) has_error = true;
    CHECK(has_error);
}

TEST_CASE("concurrent sequences share one forward call per step") {
    Rig rig(64, 16, 63);
    SamplingParams params;
    params.max_tokens = 4;
    std::vector<RequestId> ids;
    for (int i = 0; i < 3; ++i) ids.push_back(rig.engine.Submit(Prompt(5, 10 * i), params, std::nullopt));
    std::map<RequestId, std::vector<TokenEvent>> events;
    while (rig.engine.HasWork()) {
        rig.engine.Step();
        for (RequestId r : ids)
            while (auto ev = rig.engine.Poll(r)) events[r].push_back(*ev);
    }
    for (int i = 0; i < 3; ++i) {
        TokenId first = TokenId(10 * i + 5);
        CHECK(TokenStream(events[ids[i]]) ==
              std::vector<TokenId>({first, TokenId(first + 1), TokenId(first + 2), TokenId(first + 3)}));
    }
    CHECK(std::count(rig.model.batch_sizes.begin(), rig.model.batch_sizes.end(), size_t(3)) >= 3);
}

TEST_CASE("second submit to a busy session waits for the first") {
    Rig rig(64, 16, 63);
    SamplingParams params;
    params.max_tokens = 2;
    RequestId r1 = rig.engine.Submit({10}, params, SequenceId(7));
    RequestId r2 = rig.engine.Submit({30}, params, SequenceId(7));

    std::map<RequestId, std::vector<TokenEvent>> events;
    while (rig.engine.HasWork()) {
        rig.engine.Step();
        for (RequestId r : {r1, r2})
            while (auto ev = rig.engine.Poll(r)) events[r].push_back(*ev);
    }
    for (RequestId r : {r1, r2})
        while (auto ev = rig.engine.Poll(r)) events[r].push_back(*ev);

    CHECK(TokenStream(events[r1]) == std::vector<TokenId>({11, 12}));
    CHECK(TokenStream(events[r2]) == std::vector<TokenId>({31, 32}));
    CHECK(HasDone(events[r1]));
    CHECK(HasDone(events[r2]));
}

}  // TEST_SUITE
