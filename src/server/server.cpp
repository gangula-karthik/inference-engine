#include "server/server.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include <httplib.h>

#include "chat/template.h"
#include "core/gpu_stream.h"
#include "runtime/engine.h"
#include "server/metrics.h"
#include "server/oai_api.h"
#include "tokenizer/tokenizer.h"

Server::Server(Engine& engine, ITokenizer& tokenizer, const std::string& model_name, int port)
    : Server(tokenizer, model_name, port, std::make_shared<EngineSlot>()) {
    slot_->engine = &engine;
    slot_->ready.store(true);
}

Server::Server(ITokenizer& tokenizer, const std::string& model_name, int port,
               std::shared_ptr<EngineSlot> slot)
    : tokenizer_(tokenizer), model_name_(model_name), port_(port), slot_(std::move(slot)) {}

void Server::Run() {
    httplib::Server svr;

    std::mutex engine_mutex;
    std::condition_variable work_cv;
    std::condition_variable step_cv;
    uint64_t step_epoch = 0;
    std::atomic<bool> stopping{false};
    const std::optional<TokenId> thinking_id = tokenizer_.AddedToken("<|content_thinking|>");
    const ChatTemplate tmpl(tokenizer_);

    auto ready = [this] { return slot_->ready.load(); };
    auto engine = [this] { return slot_->engine; };

    using Clock = std::chrono::steady_clock;
    auto elapsed = [](Clock::time_point from) {
        return std::chrono::duration<double>(Clock::now() - from).count();
    };
    Metrics metrics;
    struct TokenTiming {
        Clock::time_point submitted;
        Clock::time_point last_token;
        bool first = true;
        size_t tokens = 0;

        // `produced` is stamped by the engine when the token was generated, so
        // ITL reflects the real per-token cadence even when the HTTP handler
        // drains several buffered events back to back.
        void OnToken(Metrics& m, Clock::time_point produced) {
            if (first) {
                m.Ttft(std::chrono::duration<double>(produced - submitted).count());
                first = false;
            } else {
                m.Itl(std::chrono::duration<double>(produced - last_token).count());
            }
            last_token = produced;
            ++tokens;
        }
    };

    std::thread worker([&] {
        mx::set_default_stream(SharedGpuStream());
        std::unique_lock<std::mutex> lk(engine_mutex);
        while (true) {
            work_cv.wait(lk, [&] { return stopping.load() || (ready() && engine()->HasWork()); });
            if (stopping.load()) return;
            const auto step_start = Clock::now();
            engine()->Step();
            metrics.Step(std::chrono::duration<double>(Clock::now() - step_start).count());
            ++step_epoch;
            step_cv.notify_all();
            lk.unlock();
            std::this_thread::yield();
            lk.lock();
        }
    });
    struct Joiner {
        std::thread& t;
        ~Joiner() { t.join(); }
    } joiner{worker};

    auto submit = [&](const std::vector<TokenId>& prompt, const SamplingParams& params) {
        mx::set_default_stream(SharedGpuStream());
        RequestId id;
        {
            std::lock_guard<std::mutex> lk(engine_mutex);
            id = engine()->Submit(prompt, params, std::nullopt);
            work_cv.notify_all();
        }
        return id;
    };

    auto poll_event = [&](RequestId id) -> std::optional<TokenEvent> {
        std::unique_lock<std::mutex> lk(engine_mutex);
        auto ev = engine()->Poll(id);
        if (ev) return ev;
        uint64_t seen = step_epoch;
        step_cv.wait(lk, [&] { return step_epoch != seen || stopping.load(); });
        return std::nullopt;
    };

    auto next_event = [&](RequestId id) -> std::optional<TokenEvent> {
        while (true) {
            auto ev = poll_event(id);
            if (ev) return ev;
            if (stopping.load()) return std::nullopt;
        }
    };

    auto method_not_allowed = [](const httplib::Request&, httplib::Response& res) {
        res.status = 405;
        res.set_content(OaiApi::ErrorResponse("method not allowed", "invalid_request_error"),
                        "application/json");
    };

    auto loading = [&](httplib::Response& res) {
        res.status = 503;
        res.set_content(OaiApi::ErrorResponse("model is loading", "loading"),
                        "application/json");
    };

    svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        if (!ready()) {
            loading(res);
            return;
        }
        std::string parse_error;
        auto parsed = OaiApi::ParseChatCompletion(req.body, parse_error);
        if (!parsed) {
            res.status = 400;
            res.set_content(OaiApi::ErrorResponse(parse_error, "invalid_request_error"),
                            "application/json");
            return;
        }
        const ChatCompletionRequest& cr = *parsed;
        std::vector<TokenId> prompt = tokenizer_.Encode(tmpl.Render(cr.messages));
        size_t prompt_tokens = prompt.size();
        RequestId rid = submit(prompt, cr.params);

        if (!cr.stream) {
            TokenTiming timing{Clock::now(), {}, true, 0};
            std::vector<TokenEvent> events;
            bool failed = false;
            std::string err;
            while (true) {
                auto ev = next_event(rid);
                if (!ev) {
                    failed = true;
                    err = "server shutting down";
                    break;
                }
                if (ev->kind == TokenEvent::Kind::Error) {
                    failed = true;
                    err = ev->error;
                    break;
                }
                if (ev->kind == TokenEvent::Kind::Done) break;
                timing.OnToken(metrics, ev->produced_at);
                TokenEvent clean = *ev;
                clean.text = OaiApi::SanitizeDelta(*ev, thinking_id);
                events.push_back(clean);
            }
            metrics.Tokens(prompt_tokens, timing.tokens);
            metrics.RequestFinished(failed, elapsed(timing.submitted));
            if (failed) {
                res.status = 500;
                res.set_content(OaiApi::ErrorResponse(err, "server_error"), "application/json");
                return;
            }
            res.set_content(OaiApi::ChatCompletionResponse(rid, model_name_, events, prompt_tokens),
                            "application/json");
            return;
        }

        res.status = 200;
        res.set_header("Cache-Control", "no-cache");
        auto timing = std::make_shared<TokenTiming>(TokenTiming{Clock::now(), {}, true, 0});
        res.set_chunked_content_provider(
            "text/event-stream",
            [this, &thinking_id, &metrics, &next_event, &elapsed, rid, timing,
             prompt_tokens](size_t, httplib::DataSink& sink) -> bool {
                auto write = [&](const std::string& s) {
                    return sink.write(s.data(), s.size());
                };
                bool failed = false;
                if (!write(OaiApi::ChunkHeader(rid, model_name_))) {
                    failed = true;
                }
                while (!failed && sink.is_writable()) {
                    auto ev = next_event(rid);
                    if (!ev) {
                        failed = true;
                        break;
                    }
                    if (ev->kind == TokenEvent::Kind::Error) {
                        failed = true;
                        break;
                    }
                    if (ev->kind == TokenEvent::Kind::Done) break;
                    TokenEvent clean = *ev;
                    clean.text = OaiApi::SanitizeDelta(*ev, thinking_id);
                    if (clean.text.empty()) continue;
                    timing->OnToken(metrics, ev->produced_at);
                    if (!write(OaiApi::ChunkDelta(rid, model_name_, clean))) {
                        failed = true;
                        break;
                    }
                }
                metrics.Tokens(prompt_tokens, timing->tokens);
                metrics.RequestFinished(failed, elapsed(timing->submitted));
                if (failed) {
                    write("data: " +
                          OaiApi::ErrorResponse("generation failed", "server_error") + "\n\n");
                }
                write(OaiApi::ChunkDone(rid, model_name_));
                sink.done();
                return true;
            });
    });

    svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        if (!ready()) {
            loading(res);
            return;
        }
        res.set_content(OaiApi::ModelsResponse(model_name_), "application/json");
    });

    svr.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(ready() ? "{\"status\": \"ok\"}" : "{\"status\": \"loading\"}",
                        "application/json");
    });

    svr.Get("/metrics", [&](const httplib::Request&, httplib::Response& res) {
        std::string out = metrics.Render();
        if (ready()) {
            Engine::Stats s;
            {
                std::lock_guard<std::mutex> lk(engine_mutex);
                s = engine()->Snapshot();
            }
            out += "# HELP inkling_sequences Engine queue depths.\n";
            out += "inkling_queue_waiting " + std::to_string(s.waiting) + "\n";
            out += "inkling_sequences_running " + std::to_string(s.running) + "\n";
            out += "inkling_sequences_blocked " + std::to_string(s.blocked) + "\n";
            out += "inkling_sessions " + std::to_string(s.sessions) + "\n";
            out += "# HELP inkling_kv_blocks KV superblock pool occupancy.\n";
            out += "inkling_kv_blocks_free " + std::to_string(s.pool_free_blocks) + "\n";
            out += "inkling_kv_blocks_used " + std::to_string(s.pool_used_blocks) + "\n";
        }
        res.set_content(out, "text/plain; version=0.0.4");
    });

    svr.Get("/v1/chat/completions", method_not_allowed);
    svr.Post("/v1/models", method_not_allowed);
    svr.Post("/health", method_not_allowed);

    svr.set_error_handler([](const httplib::Request& req, httplib::Response& res) {
        if (res.body.empty()) {
            res.status = 404;
            res.set_content(
                OaiApi::ErrorResponse("unknown path: " + req.path, "invalid_request_error"),
                "application/json");
        }
    });

    svr.listen("0.0.0.0", port_);

    {
        std::lock_guard<std::mutex> lk(engine_mutex);
        stopping.store(true);
        work_cv.notify_all();
        step_cv.notify_all();
    }
}
