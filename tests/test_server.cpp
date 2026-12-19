#include <doctest/doctest.h>

#include <simdjson.h>

#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include "core/types.h"
#include "runtime/request.h"
#include "server/oai_api.h"

#ifdef SERVER_TEST_FAKE_ENGINE
#include <httplib.h>
#include "chat/template.h"
#include "runtime/engine.h"
#include "server/server.h"
#endif

#ifdef SERVER_TEST_FAKE_ENGINE
Engine* MakeFakeEngine();
#endif

namespace {

TokenEvent Tok(const std::string& text, TokenId id = 1) {
    TokenEvent ev;
    ev.kind = TokenEvent::Kind::Token;
    ev.token = id;
    ev.text = text;
    return ev;
}

TokenEvent Done() {
    TokenEvent ev;
    ev.kind = TokenEvent::Kind::Done;
    return ev;
}

TokenEvent Err(const std::string& msg) {
    TokenEvent ev;
    ev.kind = TokenEvent::Kind::Error;
    ev.error = msg;
    return ev;
}

std::string OkBody() {
    return R"({"model": "inkling-2-mini", "messages": [)"
           R"({"role": "system", "content": "be brief"}, )"
           R"({"role": "user", "content": "hi"}], )"
           R"("temperature": 0.5, "top_p": 0.9, "top_k": 40, "max_tokens": 77, )"
           R"("stream": true, "unknown_field": {"nested": [1, 2]}})";
}

simdjson::ondemand::parser& Parser() {
    static simdjson::ondemand::parser p;
    return p;
}

}  // namespace

TEST_SUITE("server") {

TEST_CASE("ParseChatCompletion: full body with all params") {
    std::string err;
    auto req = OaiApi::ParseChatCompletion(OkBody(), err);
    REQUIRE(req.has_value());
    CHECK(err.empty());
    CHECK(req->model == "inkling-2-mini");
    REQUIRE(req->messages.size() == 2);
    CHECK(req->messages[0].role == "system");
    CHECK(req->messages[0].content == "be brief");
    CHECK(req->messages[1].role == "user");
    CHECK(req->messages[1].content == "hi");
    CHECK(req->params.temperature == 0.5f);
    CHECK(req->params.top_p == 0.9f);
    CHECK(req->params.top_k == 40);
    CHECK(req->params.max_tokens == 77);
    CHECK(req->stream == true);
}

TEST_CASE("ParseChatCompletion: defaults and field order independence") {
    std::string err;
    auto req = OaiApi::ParseChatCompletion(
        R"({"messages": [{"content": "hello", "role": "user"}], "temperature": 0.5})", err);
    REQUIRE(req.has_value());
    CHECK(req->params.temperature == 0.5f);
    CHECK(req->params.top_p == 1.0f);
    CHECK(req->params.top_k == -1);
    CHECK(req->params.max_tokens == 1024);
    CHECK(req->stream == false);
    CHECK(req->messages[0].content == "hello");
}

TEST_CASE("ParseChatCompletion: assistant role accepted, multiple messages") {
    std::string err;
    auto req = OaiApi::ParseChatCompletion(
        R"({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]})",
        err);
    REQUIRE(req.has_value());
    REQUIRE(req->messages.size() == 3);
    CHECK(req->messages[1].role == "assistant");
}

TEST_CASE("ParseChatCompletion: rejects bad JSON") {
    std::string err;
    auto req = OaiApi::ParseChatCompletion("{not json", err);
    CHECK_FALSE(req.has_value());
    CHECK_FALSE(err.empty());
}

TEST_CASE("ParseChatCompletion: rejects non-object body") {
    std::string err;
    CHECK_FALSE(OaiApi::ParseChatCompletion("[1, 2]", err).has_value());
    CHECK_FALSE(OaiApi::ParseChatCompletion("\"hello\"", err).has_value());
    CHECK_FALSE(OaiApi::ParseChatCompletion("42", err).has_value());
}

TEST_CASE("ParseChatCompletion: rejects messages not an array") {
    std::string err;
    CHECK_FALSE(OaiApi::ParseChatCompletion(R"({"messages": "hi"})", err).has_value());
    CHECK_FALSE(OaiApi::ParseChatCompletion(R"({"messages": {"role": "user"}})", err).has_value());
}

TEST_CASE("ParseChatCompletion: rejects missing messages") {
    std::string err;
    CHECK_FALSE(OaiApi::ParseChatCompletion(R"({"model": "x"})", err).has_value());
}

TEST_CASE("ParseChatCompletion: rejects empty messages") {
    std::string err;
    CHECK_FALSE(OaiApi::ParseChatCompletion(R"({"messages": []})", err).has_value());
}

TEST_CASE("ParseChatCompletion: rejects missing role or content") {
    std::string err;
    CHECK_FALSE(OaiApi::ParseChatCompletion(R"({"messages": [{"content": "x"}]})", err).has_value());
    CHECK_FALSE(OaiApi::ParseChatCompletion(R"({"messages": [{"role": "user"}]})", err).has_value());
}

TEST_CASE("ParseChatCompletion: rejects bad role") {
    std::string err;
    CHECK_FALSE(
        OaiApi::ParseChatCompletion(R"({"messages": [{"role": "tool", "content": "x"}]})", err)
            .has_value());
    CHECK_FALSE(
        OaiApi::ParseChatCompletion(R"({"messages": [{"role": "User", "content": "x"}]})", err)
            .has_value());
}

TEST_CASE("ParseChatCompletion: rejects non-string role/content") {
    std::string err;
    CHECK_FALSE(
        OaiApi::ParseChatCompletion(R"({"messages": [{"role": 3, "content": "x"}]})", err)
            .has_value());
    CHECK_FALSE(
        OaiApi::ParseChatCompletion(R"({"messages": [{"role": "user", "content": 7}]})", err)
            .has_value());
}

TEST_CASE("ParseChatCompletion: rejects wrong param types") {
    std::string err;
    CHECK_FALSE(OaiApi::ParseChatCompletion(
        R"({"messages": [{"role": "user", "content": "x"}], "temperature": "hot"})", err)
        .has_value());
    CHECK_FALSE(OaiApi::ParseChatCompletion(
        R"({"messages": [{"role": "user", "content": "x"}], "stream": "yes"})", err)
        .has_value());
    CHECK_FALSE(OaiApi::ParseChatCompletion(
        R"({"messages": [{"role": "user", "content": "x"}], "max_tokens": 1.5})", err)
        .has_value());
}

TEST_CASE("ParseChatCompletion: empty content string is valid") {
    std::string err;
    auto req = OaiApi::ParseChatCompletion(R"({"messages": [{"role": "user", "content": ""}]})", err);
    REQUIRE(req.has_value());
    CHECK(req->messages[0].content.empty());
}

TEST_CASE("ChatCompletionResponse: exact shape") {
    std::vector<TokenEvent> events{Tok("Hello"), Tok(" world"), Done()};
    std::string json = OaiApi::ChatCompletionResponse(42, "inkling-2-mini", events, 3);
    simdjson::padded_string padded(json);
    auto doc = Parser().iterate(padded);
    REQUIRE_FALSE(doc.error());
    REQUIRE(doc["id"].get_string().value() == "chatcmpl-42");
    REQUIRE(doc["object"].get_string().value() == "chat.completion");
    int64_t created = 0;
    REQUIRE_FALSE(doc["created"].get_int64().get(created));
    CHECK(created > 0);
    REQUIRE(doc["model"].get_string().value() == "inkling-2-mini");
    size_t choices_n = 0;
    for (auto c : doc["choices"].get_array())
        if (!c.error()) ++choices_n;
    REQUIRE(choices_n == 1);
    REQUIRE(doc["choices"].at(0)["index"].get_int64().value() == 0);
    REQUIRE(doc["choices"].at(0)["finish_reason"].get_string().value() == "stop");
    REQUIRE(doc["choices"].at(0)["message"]["role"].get_string().value() == "assistant");
    REQUIRE(doc["choices"].at(0)["message"]["content"].get_string().value() == "Hello world");
    REQUIRE(doc["usage"]["prompt_tokens"].get_int64().value() == 3);
    REQUIRE(doc["usage"]["completion_tokens"].get_int64().value() == 2);
    REQUIRE(doc["usage"]["total_tokens"].get_int64().value() == 5);
}

TEST_CASE("ChatCompletionResponse: error events excluded from content") {
    std::vector<TokenEvent> events{Tok("a"), Err("boom"), Done()};
    std::string json = OaiApi::ChatCompletionResponse(1, "m", events, 1);
    simdjson::padded_string padded(json);
    auto doc = Parser().iterate(padded);
    REQUIRE_FALSE(doc.error());
    CHECK(doc["choices"].at(0)["message"]["content"].get_string().value() == "a");
    CHECK(doc["usage"]["completion_tokens"].get_int64().value() == 1);
}

TEST_CASE("ChunkHeader: SSE framing and role delta") {
    std::string chunk = OaiApi::ChunkHeader(7, "inkling-2-mini");
    CHECK(chunk.rfind("data: ", 0) == 0);
    CHECK(chunk.substr(chunk.size() - 2) == "\n\n");
    std::string payload = chunk.substr(6, chunk.size() - 8);
    simdjson::padded_string padded(payload);
    auto doc = Parser().iterate(padded);
    REQUIRE_FALSE(doc.error());
    REQUIRE(doc["id"].get_string().value() == "chatcmpl-7");
    REQUIRE(doc["object"].get_string().value() == "chat.completion.chunk");
    REQUIRE(doc["model"].get_string().value() == "inkling-2-mini");
    REQUIRE(doc["choices"].at(0)["index"].get_int64().value() == 0);
    REQUIRE(doc["choices"].at(0)["delta"]["role"].get_string().value() == "assistant");
    REQUIRE(doc["choices"].at(0)["delta"]["content"].get_string().value() == "");
    CHECK(doc["choices"].at(0)["finish_reason"].is_null().value());
}

TEST_CASE("ChunkDelta: SSE framing and content delta") {
    std::string chunk = OaiApi::ChunkDelta(9, "m", Tok("hi\nthere"));
    CHECK(chunk.rfind("data: ", 0) == 0);
    CHECK(chunk.substr(chunk.size() - 2) == "\n\n");
    std::string payload = chunk.substr(6, chunk.size() - 8);
    simdjson::padded_string padded(payload);
    auto doc = Parser().iterate(padded);
    REQUIRE_FALSE(doc.error());
    REQUIRE(doc["object"].get_string().value() == "chat.completion.chunk");
    REQUIRE(doc["choices"].at(0)["delta"]["content"].get_string().value() == "hi\nthere");
    CHECK(doc["choices"].at(0)["finish_reason"].is_null().value());
}

TEST_CASE("ChunkDelta: empty for non-token or empty events") {
    CHECK(OaiApi::ChunkDelta(1, "m", Done()).empty());
    CHECK(OaiApi::ChunkDelta(1, "m", Err("x")).empty());
    CHECK(OaiApi::ChunkDelta(1, "m", Tok("")).empty());
}

TEST_CASE("ChunkDone: empty delta, stop reason, [DONE] terminal") {
    std::string out = OaiApi::ChunkDone(5, "m");
    size_t first_end = out.find("\n\n");
    REQUIRE(first_end != std::string::npos);
    std::string payload = out.substr(6, first_end - 6);
    CHECK(out.substr(first_end + 2) == "data: [DONE]\n\n");
    simdjson::padded_string padded(payload);
    auto doc = Parser().iterate(padded);
    REQUIRE_FALSE(doc.error());
    REQUIRE(doc["object"].get_string().value() == "chat.completion.chunk");
    size_t delta_n = 0;
    for (auto f : doc["choices"].at(0)["delta"].get_object())
        if (!f.error()) ++delta_n;
    REQUIRE(delta_n == 0);
    REQUIRE(doc["choices"].at(0)["finish_reason"].get_string().value() == "stop");
}

TEST_CASE("ModelsResponse: exact shape") {
    std::string json = OaiApi::ModelsResponse("inkling-2-mini");
    simdjson::padded_string padded(json);
    auto doc = Parser().iterate(padded);
    REQUIRE_FALSE(doc.error());
    REQUIRE(doc["object"].get_string().value() == "list");
    size_t data_n = 0;
    for (auto m : doc["data"].get_array())
        if (!m.error()) ++data_n;
    REQUIRE(data_n == 1);
    REQUIRE(doc["data"].at(0)["id"].get_string().value() == "inkling-2-mini");
    REQUIRE(doc["data"].at(0)["object"].get_string().value() == "model");
    int64_t created = 0;
    REQUIRE_FALSE(doc["data"].at(0)["created"].get_int64().get(created));
    CHECK(created > 0);
    REQUIRE(doc["data"].at(0)["owned_by"].get_string().value() == "local");
}

TEST_CASE("ErrorResponse: exact shape") {
    std::string json = OaiApi::ErrorResponse("bad thing \"happened\"", "invalid_request_error");
    simdjson::padded_string padded(json);
    auto doc = Parser().iterate(padded);
    REQUIRE_FALSE(doc.error());
    REQUIRE(doc["error"]["message"].get_string().value() == "bad thing \"happened\"");
    REQUIRE(doc["error"]["type"].get_string().value() == "invalid_request_error");
    CHECK(doc["error"]["code"].is_null().value());
}

TEST_CASE("String escaping: quotes, backslash, control chars, unicode passthrough") {
    std::vector<TokenEvent> events;
    TokenEvent ev;
    ev.kind = TokenEvent::Kind::Token;
    ev.text = "a\"b\\c\nd\te\bf\fg\rh";
    events.push_back(ev);
    std::string json = OaiApi::ChatCompletionResponse(1, "m", events, 0);
    simdjson::padded_string padded(json);
    auto doc = Parser().iterate(padded);
    REQUIRE_FALSE(doc.error());
    REQUIRE(doc["choices"].at(0)["message"]["content"].get_string().value() ==
            "a\"b\\c\nd\te\bf\fg\rh");

    std::string utf8 = "\xc3\xa9\xe2\x9c\x93\xf0\x9f\x98\x80";
    events[0].text = utf8;
    json = OaiApi::ChatCompletionResponse(1, "m", events, 0);
    simdjson::padded_string padded2(json);
    auto doc2 = Parser().iterate(padded2);
    REQUIRE_FALSE(doc2.error());
    CHECK(doc2["choices"].at(0)["message"]["content"].get_string().value() == utf8);
}

TEST_CASE("SanitizeDelta: skips control token by id") {
    CHECK(OaiApi::SanitizeDelta(Tok("secret", 77), TokenId(77)).empty());
    CHECK(OaiApi::SanitizeDelta(Tok("text", 5), TokenId(77)) == "text");
    CHECK(OaiApi::SanitizeDelta(Tok("text", 5), std::nullopt) == "text");
}

TEST_CASE("SanitizeDelta: strips marker spans, keeps rest") {
    CHECK(OaiApi::SanitizeDelta(Tok("<|content_thinking|>"), std::nullopt) == "");
    CHECK(OaiApi::SanitizeDelta(Tok("a<|end|>b"), std::nullopt) == "ab");
    CHECK(OaiApi::SanitizeDelta(Tok("<|a|><|b|>"), std::nullopt) == "");
    CHECK(OaiApi::SanitizeDelta(Tok("plain <| partial"), std::nullopt) == "plain <| partial");
    CHECK(OaiApi::SanitizeDelta(Done(), std::nullopt) == "");
    CHECK(OaiApi::SanitizeDelta(Err("x"), std::nullopt) == "");
}

}  // TEST_SUITE

#ifdef SERVER_TEST_FAKE_ENGINE

namespace {

struct FakeTokenizer : ITokenizer {
    std::vector<TokenId> Encode(std::string_view text) const override {
        std::vector<TokenId> ids;
        for (unsigned char c : text) ids.push_back(c + 1);
        return ids;
    }
    std::string Decode(const std::vector<TokenId>& ids) const override {
        std::string s;
        for (auto id : ids)
            if (id > 0) s += static_cast<char>(id - 1);
        return s;
    }
    TokenId EosId() const override { return 0; }
    std::optional<TokenId> AddedToken(std::string_view token) const override {
        if (token == "<|content_thinking|>") return 999;
        return std::nullopt;
    }
};

std::string Rendered(const std::vector<ChatMessage>& messages) {
    std::string out;
    for (const auto& m : messages) out += m.role + ": " + m.content + "\n";
    return out;
}

struct ServerFixture {
    static inline std::vector<Engine*> engines;
    static inline std::vector<FakeTokenizer*> toks;
    static inline std::vector<Server*> servers;

    FakeTokenizer* tok = nullptr;
    Engine* engine = nullptr;
    Server* server = nullptr;
    std::string host = "127.0.0.1";
    int port = 0;

    bool Start() {
        static std::atomic<int> port_counter{0};
        tok = new FakeTokenizer();
        engine = MakeFakeEngine();
        engines.emplace_back(engine);
        toks.emplace_back(tok);
        for (int attempt = 0; attempt < 5; ++attempt) {
            port = 20000 + (getpid() % 20000) + (port_counter++ * 7) + attempt;
            server = new Server(*engine, *tok, "inkling-2-mini", port);
            servers.emplace_back(server);
            std::thread([s = server] { s->Run(); }).detach();
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            httplib::Client cli(host, port);
            cli.set_connection_timeout(2);
            if (auto res = cli.Get("/health")) return true;
        }
        return false;
    }

    httplib::Client Client() {
        httplib::Client cli(host, port);
        cli.set_connection_timeout(5);
        cli.set_read_timeout(10);
        return cli;
    }
};

}  // namespace

TEST_SUITE("server") {

TEST_CASE("Server integration: health, models, 404, 405" * doctest::may_fail()) {
    ServerFixture fx;
    REQUIRE(fx.Start());

    auto cli = fx.Client();

    auto health = cli.Get("/health");
    REQUIRE(health);
    CHECK(health->status == 200);
    CHECK(health->body == "{\"status\": \"ok\"}");

    auto models = cli.Get("/v1/models");
    REQUIRE(models);
    CHECK(models->status == 200);
    simdjson::padded_string padded(models->body);
    auto doc = Parser().iterate(padded);
    REQUIRE_FALSE(doc.error());
    REQUIRE(doc["data"].at(0)["id"].get_string().value() == "inkling-2-mini");

    auto missing = cli.Get("/v1/nope");
    REQUIRE(missing);
    CHECK(missing->status == 404);

    auto wrong = cli.Get("/v1/chat/completions");
    REQUIRE(wrong);
    CHECK(wrong->status == 405);

    auto wrong2 = cli.Post("/v1/models", R"({})", "application/json");
    REQUIRE(wrong2);
    CHECK(wrong2->status == 405);
}

TEST_CASE("Server integration: non-stream chat completion" * doctest::may_fail()) {
    ServerFixture fx;
    REQUIRE(fx.Start());

    std::string body = R"({"model": "inkling-2-mini", "messages": )"
                       R"([{"role": "user", "content": "hello"}], "max_tokens": 3})";
    auto res = fx.Client().Post("/v1/chat/completions", body, "application/json");
    REQUIRE(res);
    CHECK(res->status == 200);

    std::string expected = Rendered({{"user", "hello"}});
    std::string expected_content = expected.substr(0, 3);
    simdjson::padded_string padded(res->body);
    auto doc = Parser().iterate(padded);
    REQUIRE_FALSE(doc.error());
    CHECK(doc["object"].get_string().value() == "chat.completion");
    CHECK(doc["model"].get_string().value() == "inkling-2-mini");
    CHECK(doc["id"].get_string().value().rfind("chatcmpl-", 0) == 0);
    CHECK(doc["choices"].at(0)["message"]["role"].get_string().value() == "assistant");
    CHECK(doc["choices"].at(0)["message"]["content"].get_string().value() == expected_content);
    CHECK(doc["choices"].at(0)["finish_reason"].get_string().value() == "stop");
    CHECK(doc["usage"]["prompt_tokens"].get_int64().value() ==
          static_cast<int64_t>(expected.size()));
    CHECK(doc["usage"]["completion_tokens"].get_int64().value() == 3);
    CHECK(doc["usage"]["total_tokens"].get_int64().value() ==
          static_cast<int64_t>(expected.size()) + 3);
}

TEST_CASE("Server integration: SSE streaming" * doctest::may_fail()) {
    ServerFixture fx;
    REQUIRE(fx.Start());

    std::string body = R"({"messages": [{"role": "user", "content": "abc"}], )"
                       R"("max_tokens": 3, "stream": true})";
    auto res = fx.Client().Post("/v1/chat/completions", body, "application/json");
    REQUIRE(res);
    CHECK(res->status == 200);
    CHECK(res->get_header_value("Content-Type").rfind("text/event-stream", 0) == 0);

    const std::string& sse = res->body;
    CHECK(sse.rfind("data: [DONE]\n\n") == sse.size() - 14);
    size_t pos = 0;
    std::vector<std::string> events;
    while (pos < sse.size()) {
        size_t end = sse.find("\n\n", pos);
        if (end == std::string::npos) break;
        std::string ev = sse.substr(pos, end - pos);
        if (!ev.empty()) events.push_back(ev);
        pos = end + 2;
    }
    REQUIRE(events.size() == 6);  // role delta + 3 tokens + stop chunk + [DONE]
    CHECK(events[0].substr(0, 6) == "data: ");
    CHECK(events[0].find("\"delta\": {\"role\": \"assistant\"") != std::string::npos);
    CHECK(events[1].find("\"content\": \"u\"") != std::string::npos);
    CHECK(events[2].find("\"content\": \"s\"") != std::string::npos);
    CHECK(events[3].find("\"content\": \"e\"") != std::string::npos);
    CHECK(events[4].find("\"finish_reason\": \"stop\"") != std::string::npos);
    CHECK(events[4].find("\"delta\": {}") != std::string::npos);
    CHECK(events[5] == "data: [DONE]");
}

TEST_CASE("Server integration: parse error returns 400" * doctest::may_fail()) {
    ServerFixture fx;
    REQUIRE(fx.Start());

    auto res = fx.Client().Post("/v1/chat/completions", "{bad json", "application/json");
    REQUIRE(res);
    CHECK(res->status == 400);
    simdjson::padded_string padded(res->body);
    auto doc = Parser().iterate(padded);
    REQUIRE_FALSE(doc.error());
    CHECK(doc["error"]["type"].get_string().value() == "invalid_request_error");
}

TEST_CASE("Server integration: control markers stripped from output" * doctest::may_fail()) {
    ServerFixture fx;
    REQUIRE(fx.Start());

    std::string body = R"({"messages": [{"role": "user", "content": "please think hard"}], )"
                       R"("max_tokens": 100})";
    auto res = fx.Client().Post("/v1/chat/completions", body, "application/json");
    REQUIRE(res);
    CHECK(res->status == 200);
    simdjson::padded_string padded(res->body);
    auto doc = Parser().iterate(padded);
    REQUIRE_FALSE(doc.error());
    CHECK(res->body.find("content_thinking") == std::string::npos);
    CHECK(doc["choices"].at(0)["message"]["content"].get_string().value() ==
          "user: please think hard\n");
}

}  // TEST_SUITE

#endif  // SERVER_TEST_FAKE_ENGINE
