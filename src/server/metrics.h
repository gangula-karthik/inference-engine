#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

// Prometheus-text metrics for the load tester. All fields are atomics so
// request handlers can record without a lock; histograms use fixed
// log-spaced buckets so a scrape can estimate quantiles.
class Metrics {
public:
    void RequestFinished(bool failed, double seconds);
    void Tokens(size_t prompt, size_t completion);
    void Ttft(double seconds);
    void Itl(double seconds);
    void Step(double seconds);
    std::string Render() const;

private:
    struct Histogram {
        std::vector<double> bounds;
        std::vector<std::atomic<uint64_t>> counts;
        std::atomic<uint64_t> total{0};
        std::atomic<uint64_t> sum_us{0};

        Histogram();
        void Observe(double seconds);
        void Render(const std::string& name, std::string& out) const;
    };

    std::atomic<uint64_t> requests_{0};
    std::atomic<uint64_t> failed_{0};
    std::atomic<uint64_t> prompt_tokens_{0};
    std::atomic<uint64_t> completion_tokens_{0};
    std::atomic<uint64_t> steps_{0};
    Histogram ttft_;
    Histogram itl_;
    Histogram duration_;
    Histogram step_;
};
