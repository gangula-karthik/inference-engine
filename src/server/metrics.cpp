#include "server/metrics.h"

#include <algorithm>
#include <sstream>

namespace {

constexpr double kBounds[] = {
    0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5,
    1.0,   2.0,   5.0,   10.0, 20.0, 50.0,  100.0, 200.0,
};

uint64_t ToMicros(double seconds) {
    return static_cast<uint64_t>(seconds * 1e6 + 0.5);
}

}  // namespace

Metrics::Histogram::Histogram() {
    bounds.assign(std::begin(kBounds), std::end(kBounds));
    counts = std::vector<std::atomic<uint64_t>>(bounds.size() + 1);
}

void Metrics::Histogram::Observe(double seconds) {
    total.fetch_add(1, std::memory_order_relaxed);
    sum_us.fetch_add(ToMicros(seconds), std::memory_order_relaxed);
    const auto it = std::lower_bound(bounds.begin(), bounds.end(), seconds);
    counts[it - bounds.begin()].fetch_add(1, std::memory_order_relaxed);
}

void Metrics::Histogram::Render(const std::string& name, std::string& out) const {
    const uint64_t n = total.load(std::memory_order_relaxed);
    const double sum = sum_us.load(std::memory_order_relaxed) / 1e6;
    uint64_t cumulative = 0;
    for (size_t i = 0; i < bounds.size(); ++i) {
        cumulative += counts[i].load(std::memory_order_relaxed);
        std::ostringstream le;
        le << bounds[i];
        out += name + "_seconds_bucket{le=\"" + le.str() + "\"} " +
               std::to_string(cumulative) + "\n";
    }
    cumulative += counts.back().load(std::memory_order_relaxed);
    out += name + "_seconds_bucket{le=\"+Inf\"} " + std::to_string(cumulative) + "\n";
    out += name + "_seconds_sum " + std::to_string(sum) + "\n";
    out += name + "_seconds_count " + std::to_string(n) + "\n";
}

void Metrics::RequestFinished(bool failed, double seconds) {
    requests_.fetch_add(1, std::memory_order_relaxed);
    if (failed) failed_.fetch_add(1, std::memory_order_relaxed);
    duration_.Observe(seconds);
}

void Metrics::Tokens(size_t prompt, size_t completion) {
    prompt_tokens_.fetch_add(prompt, std::memory_order_relaxed);
    completion_tokens_.fetch_add(completion, std::memory_order_relaxed);
}

void Metrics::Ttft(double seconds) {
    ttft_.Observe(seconds);
}

void Metrics::Itl(double seconds) {
    itl_.Observe(seconds);
}

void Metrics::Step(double seconds) {
    steps_.fetch_add(1, std::memory_order_relaxed);
    step_.Observe(seconds);
}

std::string Metrics::Render() const {
    std::string out;
    out += "# HELP inkling_requests_total Chat completions handled.\n";
    out += "inkling_requests_total " +
           std::to_string(requests_.load(std::memory_order_relaxed)) + "\n";
    out += "inkling_requests_failed_total " +
           std::to_string(failed_.load(std::memory_order_relaxed)) + "\n";
    out += "inkling_prompt_tokens_total " +
           std::to_string(prompt_tokens_.load(std::memory_order_relaxed)) + "\n";
    out += "inkling_completion_tokens_total " +
           std::to_string(completion_tokens_.load(std::memory_order_relaxed)) + "\n";
    out += "# HELP inkling_ttft_seconds Time from request submit to first token.\n";
    ttft_.Render("inkling_ttft", out);
    out += "# HELP inkling_itl_seconds Time between consecutive tokens.\n";
    itl_.Render("inkling_itl", out);
    out += "# HELP inkling_request_seconds Full request duration.\n";
    duration_.Render("inkling_request", out);
    out += "# HELP inkling_step_seconds One engine Step() call.\n";
    step_.Render("inkling_step", out);
    out += "inkling_steps_total " + std::to_string(steps_.load(std::memory_order_relaxed)) + "\n";
    return out;
}
