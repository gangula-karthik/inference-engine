#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <thread>

#include "cache/block_pool.h"
#include "chat/template.h"
#include "core/gpu_stream.h"
#include "core/model_config.h"
#include "model/model.h"
#include "runtime/engine.h"
#include "sampling/sampler.h"
#include "server/server.h"
#include "tokenizer/tokenizer.h"
#include "ui/repl.h"

namespace {

constexpr size_t kMemoryBudget = 12ull << 30;

struct Args {
    std::string mode = "chat";
    std::string model_dir = "models/Inkling-2-Mini-MLX-4bit";
    int port = 8000;
    std::string model_name = "inkling-2-mini";
};

Args ParseArgs(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        std::string value = i + 1 < argc ? argv[i + 1] : "";
        if (flag == "chat" || flag == "serve") {
            args.mode = flag;
        } else if (flag == "--model" && !value.empty()) {
            args.model_dir = value;
            ++i;
        } else if (flag == "--port" && !value.empty()) {
            args.port = std::stoi(value);
            ++i;
        } else if (flag == "--model-name" && !value.empty()) {
            args.model_name = value;
            ++i;
        } else {
            std::fprintf(stderr, "usage: inkling [chat|serve] [--model DIR] [--port N] [--model-name NAME]\n");
            std::exit(1);
        }
    }
    return args;
}

}  // namespace

int main(int argc, char** argv) {
    mx::set_default_stream(SharedGpuStream());
    Args args = ParseArgs(argc, argv);

    auto config = ModelConfig::Load(args.model_dir + "/config.json");
    auto tokenizer = std::make_unique<BpeTokenizer>();
    if (!tokenizer->Load(args.model_dir + "/tokenizer.json")) {
        std::fprintf(stderr, "failed to load tokenizer from %s\n", args.model_dir.c_str());
        return 1;
    }

    std::shared_ptr<EngineSlot> slot;
    std::optional<Server> server;
    std::thread serve_thread;
    if (args.mode == "serve") {
        slot = std::make_shared<EngineSlot>();
        server.emplace(*tokenizer, args.model_name, args.port, slot);
        serve_thread = std::thread([&] { server->Run(); });
    }

    auto weights = Weights::Load(args.model_dir);
    auto model = std::make_unique<InklingModel>(config, std::move(weights));

    size_t block_bytes = 2 * config.num_key_value_heads * config.head_dim * 64 * 2;
    size_t total_blocks = kMemoryBudget / block_bytes;
    BlockPool pool(config.num_key_value_heads, config.head_dim, 64,
                   total_blocks * block_bytes);

    Engine engine(config, *model, *tokenizer,
                  [](const SamplingParams& p) { return MakeSampler(p); }, pool);

    if (args.mode == "serve") {
        slot->engine = &engine;
        slot->ready.store(true);
        serve_thread.join();
        return 0;
    }

    Repl repl(engine, *tokenizer);
    repl.Run();
    return 0;
}
