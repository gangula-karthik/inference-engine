#pragma once
#include <atomic>
#include <memory>
#include <string>
#include "core/types.h"
#include "runtime/request.h"

class Engine;
class ITokenizer;

struct EngineSlot {
    std::atomic<bool> ready{false};
    Engine* engine = nullptr;
};

class Server {
public:
    Server(Engine& engine, ITokenizer& tokenizer, const std::string& model_name, int port);
    Server(ITokenizer& tokenizer, const std::string& model_name, int port,
           std::shared_ptr<EngineSlot> slot);
    void Run();

private:
    ITokenizer& tokenizer_;
    std::string model_name_;
    int port_;
    std::shared_ptr<EngineSlot> slot_;
};
