#include "runtime/scheduler.h"
#include <algorithm>

Scheduler::Scheduler(StepBudget budget) : budget_(budget) {}

static size_t BlocksFor(size_t tokens, const StepBudget& b) {
    if (tokens == 0) return 0;
    size_t per = 1;
    if (b.block_tokens > 0)
        per = (tokens + size_t(b.block_tokens) - 1) / size_t(b.block_tokens);
    return size_t(std::max(0, b.ring_blocks)) + per;
}

Scheduler::Plan Scheduler::PlanStep(std::vector<Sequence*>& running,
                                    std::deque<Sequence*>& waiting, size_t free_blocks) {
    Plan plan;
    size_t slots = std::min(running.size(), size_t(std::max(1, budget_.max_sequences)));
    for (size_t i = 0; i < slots; i++) plan.batch.push_back(running[i]);

    int budget_left = budget_.max_prefill_tokens;
    size_t est_free = free_blocks;

    auto chunk_need = [&](Sequence* seq, int chunk) {
        size_t need = 0;
        if (seq->state == RequestState::Prefilling) {
            if (chunk <= 0) chunk = 1;
            need += (size_t(chunk) + size_t(budget_.block_tokens) - 1) /
                        size_t(budget_.block_tokens) +
                    1;
            if (seq->prefill_pos == 0 && budget_.ring_blocks > 0)
                need += size_t(budget_.ring_blocks);
        } else if (seq->NeedsBlock()) {
            need += 1;
        }
        return need;
    };

    for (Sequence* seq : plan.batch) {
        if (seq->state == RequestState::Prefilling) {
            int remaining = int(seq->prompt.size() - seq->prefill_pos);
            int chunk = std::max(0, std::min(budget_left, remaining));
            plan.chunks.push_back(chunk);
            budget_left -= chunk;
            plan.prefill_tokens += chunk;
        } else {
            plan.chunks.push_back(0);
        }
    }

    size_t est_need = 0;
    for (size_t i = 0; i < plan.batch.size(); i++)
        est_need += chunk_need(plan.batch[i], std::max(1, plan.chunks[i]));

    while (est_free < est_need && plan.batch.size() > 1) {
        size_t last = plan.batch.size() - 1;
        Sequence* victim = plan.batch[last];
        est_need -= chunk_need(victim, std::max(1, plan.chunks[last]));
        est_free += BlocksFor(victim->prompt.size() + victim->output.size(), budget_);
        plan.batch.pop_back();
        int removed = plan.chunks.back();
        plan.chunks.pop_back();
        plan.prefill_tokens -= removed;
        plan.preempted.push_back(victim);
    }

    for (Sequence* seq : waiting) {
        if (plan.batch.size() >= size_t(std::max(1, budget_.max_sequences))) break;
        if (budget_left <= 0) break;
        int remaining = int(seq->prompt.size() - seq->prefill_pos);
        size_t needed =
            BlocksFor(size_t(std::max(1, remaining)), budget_) + size_t(std::max(0, budget_.block_margin));
        if (est_free < needed + size_t(std::max(0, budget_.block_reserve))) break;
        int chunk = std::max(0, std::min(budget_left, remaining));
        plan.batch.push_back(seq);
        plan.chunks.push_back(chunk);
        budget_left -= chunk;
        plan.prefill_tokens += chunk;
        est_free -= needed;
    }

    return plan;
}
