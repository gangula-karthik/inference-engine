#include <doctest/doctest.h>

#include <cmath>
#include <set>
#include <string>
#include <vector>

#include "sampling/sampler.h"
#include "ui/repl.h"

namespace {

mx::array Logits(std::vector<float> v) {
    return mx::array(v.data(), mx::Shape{static_cast<mx::ShapeElem>(v.size())});
}

SamplingParams Params(float temp, int top_k, float top_p) {
    SamplingParams p;
    p.temperature = temp;
    p.top_k = top_k;
    p.top_p = top_p;
    return p;
}

std::vector<float> LogProbs(const std::vector<float>& probs) {
    std::vector<float> out;
    out.reserve(probs.size());
    for (float p : probs) out.push_back(std::log(p));
    return out;
}

std::vector<TokenId> DrawMany(const SamplingParams& params, uint32_t seed,
                              const mx::array& logits, int draws) {
    auto sampler = MakeSampler(params, seed);
    std::vector<TokenId> out;
    out.reserve(draws);
    for (int i = 0; i < draws; ++i) out.push_back(sampler->Sample(logits));
    return out;
}

std::set<TokenId> Support(const std::vector<TokenId>& draws) {
    return std::set<TokenId>(draws.begin(), draws.end());
}

}  // namespace

TEST_SUITE("sampling") {

TEST_CASE("greedy picks argmax") {
    auto sampler = MakeSampler(Params(0.0f, -1, 1.0f));
    CHECK(sampler->Sample(Logits({0.1f, 3.0f, 2.9f, -1.0f})) == 1);
    CHECK(sampler->Sample(Logits({-5.0f, -1.0f, -3.0f})) == 1);
    CHECK(sampler->Sample(Logits({9.0f})) == 0);
}

TEST_CASE("greedy tie-break lowest index") {
    auto sampler = MakeSampler(Params(0.0f, -1, 1.0f));
    CHECK(sampler->Sample(Logits({5.0f, 5.0f, 5.0f, 5.0f})) == 0);
    CHECK(sampler->Sample(Logits({1.0f, 7.0f, 7.0f, 3.0f})) == 1);
    CHECK(sampler->Sample(Logits({2.0f, 2.0f, 3.0f, 3.0f})) == 2);
}

TEST_CASE("temperature zero is greedy regardless of top-k/top-p") {
    auto sampler = MakeSampler(Params(0.0f, 50, 0.9f));
    CHECK(sampler->Sample(Logits({0.1f, 3.0f, 2.9f, -1.0f})) == 1);
    CHECK(sampler->Sample(Logits({1.0f, 1.0f, 2.0f})) == 2);
}

TEST_CASE("top-k of 1 equals greedy") {
    auto sampler = MakeSampler(Params(1.0f, 1, 1.0f));
    CHECK(sampler->Sample(Logits({0.1f, 3.0f, 2.9f, -1.0f})) == 1);
    CHECK(sampler->Sample(Logits({4.0f, 4.0f, 1.0f})) == 0);
    CHECK(sampler->Sample(Logits({-3.0f, -1.0f, -2.0f, -5.0f})) == 1);
}

TEST_CASE("top-k restricts support to k largest logits") {
    auto logits = Logits({0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto draws = DrawMany(Params(1.0f, 3, 1.0f), 7, logits, 2000);
    auto support = Support(draws);
    CHECK(support == std::set<TokenId>{7, 8, 9});
}

TEST_CASE("top-k off when k <= 0 or k >= vocab") {
    auto logits = Logits({0.0f, 0.0f, 0.0f, 0.0f});
    auto support_neg = Support(DrawMany(Params(1.0f, -1, 1.0f), 3, logits, 4000));
    auto support_big = Support(DrawMany(Params(1.0f, 4, 1.0f), 4, logits, 4000));
    CHECK(support_neg == std::set<TokenId>{0, 1, 2, 3});
    CHECK(support_big == std::set<TokenId>{0, 1, 2, 3});
}

TEST_CASE("top-p 0.5 on [0.4 0.3 0.2 0.1] keeps two entries") {
    auto logits = Logits(LogProbs({0.4f, 0.3f, 0.2f, 0.1f}));
    auto support = Support(DrawMany(Params(1.0f, -1, 0.5f), 11, logits, 3000));
    CHECK(support == std::set<TokenId>{0, 1});
}

TEST_CASE("top-p smaller than top prob keeps only the top token") {
    auto logits = Logits(LogProbs({0.4f, 0.3f, 0.2f, 0.1f}));
    auto support = Support(DrawMany(Params(1.0f, -1, 0.01f), 13, logits, 1000));
    CHECK(support == std::set<TokenId>{0});
    auto support_zero = Support(DrawMany(Params(1.0f, -1, 0.0f), 14, logits, 1000));
    CHECK(support_zero == std::set<TokenId>{0});
}

TEST_CASE("top-p 0.9 on [0.5 0.3 0.15 0.05] keeps three entries") {
    auto logits = Logits(LogProbs({0.5f, 0.3f, 0.15f, 0.05f}));
    auto support = Support(DrawMany(Params(1.0f, -1, 0.9f), 15, logits, 3000));
    CHECK(support == std::set<TokenId>{0, 1, 2});
}

TEST_CASE("top-p off when p >= 1") {
    auto logits = Logits(LogProbs({0.4f, 0.3f, 0.2f, 0.1f}));
    auto support = Support(DrawMany(Params(1.0f, -1, 1.0f), 16, logits, 4000));
    CHECK(support == std::set<TokenId>{0, 1, 2, 3});
}

TEST_CASE("extreme logits do not overflow softmax") {
    auto near_overflow = Logits({88.0f, 87.0f, -88.0f, 0.0f});
    auto support = Support(DrawMany(Params(1.0f, -1, 1.0f), 17, near_overflow, 3000));
    CHECK(support == std::set<TokenId>{0, 1});

    auto huge = Logits({1e20f, 5e19f, -1e20f, 0.0f});
    auto support_huge = Support(DrawMany(Params(1.0f, -1, 1.0f), 18, huge, 2000));
    CHECK(support_huge == std::set<TokenId>{0});

    auto huge_negative = Logits({-1e20f, -1e20f});
    auto support_neg = Support(DrawMany(Params(1.0f, -1, 1.0f), 19, huge_negative, 2000));
    CHECK(support_neg == std::set<TokenId>{0, 1});

    auto tiny_temperature = Logits({1e20f, 5e19f});
    auto support_tiny = Support(DrawMany(Params(1e-6f, -1, 1.0f), 20, tiny_temperature, 500));
    CHECK(support_tiny == std::set<TokenId>{0});
}

TEST_CASE("low temperature concentrates on argmax") {
    auto logits = Logits({1.0f, 2.0f, 3.0f, 4.0f});
    auto support = Support(DrawMany(Params(0.01f, -1, 1.0f), 21, logits, 1000));
    CHECK(support == std::set<TokenId>{3});
}

TEST_CASE("high temperature flattens the distribution") {
    auto logits = Logits({1.0f, 2.0f, 3.0f, 4.0f});
    auto support = Support(DrawMany(Params(100.0f, -1, 1.0f), 22, logits, 4000));
    CHECK(support == std::set<TokenId>{0, 1, 2, 3});
}

TEST_CASE("fixed seed gives deterministic draws") {
    auto logits = Logits({0.1f, 0.4f, 0.2f, 0.3f});
    auto a = DrawMany(Params(1.0f, -1, 1.0f), 42, logits, 100);
    auto b = DrawMany(Params(1.0f, -1, 1.0f), 42, logits, 100);
    auto c = DrawMany(Params(1.0f, -1, 1.0f), 43, logits, 100);
    CHECK(a == b);
    CHECK(a != c);
}

TEST_CASE("seeded sampler advances state across calls") {
    auto sampler = MakeSampler(Params(1.0f, -1, 1.0f), 99);
    auto logits = Logits({0.0f, 0.1f, 0.2f, 0.3f});
    std::vector<TokenId> draws;
    for (int i = 0; i < 50; ++i) draws.push_back(sampler->Sample(logits));
    CHECK(Support(draws).size() > 1);
    auto again = DrawMany(Params(1.0f, -1, 1.0f), 99, logits, 50);
    CHECK(draws == again);
}

TEST_CASE("unseeded sampler returns in-range tokens") {
    auto sampler = MakeSampler(Params(1.0f, -1, 0.9f));
    auto logits = Logits({0.0f, 1.0f, 2.0f, 3.0f, 4.0f});
    for (int i = 0; i < 100; ++i) {
        TokenId t = sampler->Sample(logits);
        CHECK(t >= 0);
        CHECK(t < 5);
    }
}

TEST_CASE("bf16 logits are cast to fp32 internally") {
    auto greedy = MakeSampler(Params(0.0f, -1, 1.0f));
    mx::array bf = mx::astype(Logits({0.1f, 3.0f, 2.9f, -1.0f}), mx::bfloat16);
    CHECK(greedy->Sample(bf) == 1);

    auto support = Support(DrawMany(Params(1.0f, 2, 1.0f), 31, bf, 2000));
    CHECK(support == std::set<TokenId>{1, 2});
}

TEST_CASE("TextDecoder passes ascii through") {
    TextDecoder d;
    CHECK(d.Push("hello") == "hello");
    CHECK(d.Empty());
}

TEST_CASE("TextDecoder holds partial multibyte tails") {
    TextDecoder d;
    CHECK(d.Push("\xE4\xB8") == "");
    CHECK_FALSE(d.Empty());
    CHECK(d.Push("\xAD") == "\xe4\xb8\xad");
    CHECK(d.Empty());
}

TEST_CASE("TextDecoder splits four-byte emoji across pushes") {
    TextDecoder d;
    CHECK(d.Push("\xF0") == "");
    CHECK(d.Push("\x9F\x98") == "");
    CHECK(d.Push("\x80") == "\xf0\x9f\x98\x80");
    CHECK(d.Empty());
}

TEST_CASE("TextDecoder mixed ascii and held tail") {
    TextDecoder d;
    CHECK(d.Push("a\xE4\xB8") == "a");
    CHECK(d.Push("\xAD" "b") == "\xe4\xb8\xad" "b");
    CHECK(d.Empty());
}

TEST_CASE("TextDecoder byte-by-byte reassembly") {
    const std::string s = "h\xc3\xa9llo \xf0\x9f\x98\x80 w\xe4\xb8\x96";
    TextDecoder d;
    std::string out;
    for (char c : s) out += d.Push(std::string(1, c));
    out += d.Flush();
    CHECK(out == s);
}

TEST_CASE("TextDecoder passes invalid bytes through") {
    TextDecoder d;
    CHECK(d.Push("\xFF\xFE") == "\xFF\xFE");
    CHECK(d.Push("\x80") == "\x80");
    CHECK(d.Empty());
}

TEST_CASE("TextDecoder resyncs after malformed continuation") {
    TextDecoder d;
    CHECK(d.Push("\xE4\x41\x42") == "\xE4" "AB");
    CHECK(d.Empty());
}

TEST_CASE("TextDecoder Flush emits held bytes raw") {
    TextDecoder d;
    CHECK(d.Push("\xE4") == "");
    CHECK(d.Flush() == "\xE4");
    CHECK(d.Empty());
    CHECK(d.Flush().empty());
}

TEST_CASE("TextDecoder Reset drops pending bytes") {
    TextDecoder d;
    d.Push("\xE4");
    d.Reset();
    CHECK(d.Empty());
    CHECK(d.Push("x") == "x");
}

}  // TEST_SUITE
