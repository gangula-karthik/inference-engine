#pragma once
#include <string>
#include "core/types.h"
#include "runtime/request.h"

class Engine;
class ITokenizer;

class Server {
public:
    Server(Engine& engine, ITokenizer& tokenizer, const std::string& model_name, int port);
    void Run();

private:
    Engine& engine_;
    ITokenizer& tokenizer_;
    std::string model_name_;
    int port_;
};
