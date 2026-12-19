#pragma once
#include <deque>
#include <vector>
#include "runtime/request.h"

struct StepBudget {
    int max_sequences = 8;
    int max_prefill_tokens = 128;
    int block_tokens = 64;
    int ring_blocks = 0;
    int block_reserve = 1;
    int block_margin = 1;
};

class Scheduler {
public:
    explicit Scheduler(StepBudget budget);

    struct Plan {
        std::vector<Sequence*> batch;
        std::vector<int> chunks;
        int prefill_tokens = 0;
        std::vector<Sequence*> preempted;
    };

    Plan PlanStep(std::vector<Sequence*>& running, std::deque<Sequence*>& waiting,
                  size_t free_blocks);

private:
    StepBudget budget_;
};
