#include <doctest/doctest.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "chat/template.h"
#include "tokenizer/tokenizer.h"

namespace {

/* oracle-generated */
struct PinnedCase { const char* text; std::vector<TokenId> ids; };
const PinnedCase kPinned[] = {
    {"hello world", {32205, 150770}},
    {"Hello, world! It's a test of the tokenizer.", {32269, 11, 150770, 0, 150129, 6, 82, 149878, 150170, 149879, 149876, 173850, 13}},
    {"café naïve 中文测试 🚀🎉 résumé", {85593, 149946, 5169, 290, 220, 114903, 116305, 220, 108185, 105041, 150182, 118188}},
    {"def f(x):\n    return x * 2  # comment\n\nprint(f(3))", {1719, 149983, 7, 87, 8, 25, 198, 149862, 150583, 149924, 196987, 220, 17, 220, 196994, 151522, 68014, 1160, 7, 69, 7, 18, 8, 8}},
    {"1234567890 3.14159 v2.0 007", {70904, 81554, 91927, 15, 220, 18, 13, 73388, 69022, 149957, 17, 13, 15, 220, 75908}},
    {"I'm you've we'll don't THEY'RE can't", {40, 6, 76, 149941, 6, 290, 149961, 6, 359, 150388, 6, 83, 198293, 56, 6, 145868, 149951, 6, 83}},
    {"a  b   c\n\nd\n \n\t tab", {64, 220, 149963, 149859, 149972, 68014, 67, 198, 197045, 197, 152376}},
    {"https://example.com/path?q=1&r=2", {68713, 25, 145055, 1805, 13, 376, 14, 1448, 30, 80, 28, 16, 5, 81, 28, 17}},
    {"  leading and trailing   ", {220, 154384, 149880, 162610, 279, 149862}},
    {"Ünïcödé ÄÖÜ ß жёлтый święty", {5214, 77, 138472, 5176, 68096, 154050, 5208, 5214, 220, 5217, 164849, 220, 115487, 855}},
    {"Explain paged attention in two sentences.", {100887, 150814, 67, 153176, 149881, 150103, 167608, 13}},
    {"emoji 👍🏽 skin tone and 👨‍👩‍👧‍👦 ZWJ family", {40688, 220, 76858, 69389, 155956, 164969, 149880, 220, 75157, 70363, 74269, 70363, 87292, 70363, 87862, 220, 146428, 41, 151177}},
};
const std::vector<TokenId> kTemplateIds = {200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004, 100887, 150814, 67, 153176, 149881, 150103, 167608, 13, 200010};

const std::vector<std::string>& ByteLevelTable() {
    static const std::vector<std::string> table = [] {
        std::vector<int> bs, cs;
        for (int b = '!'; b <= '~'; b++) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; b++) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; b++) bs.push_back(b);
        cs = bs;
        int n = 0;
        for (int b = 0; b < 256; b++) {
            if (b < 0x21 || (b > 0x7E && b < 0xA1) || (b > 0xAC && b < 0xAE) || b > 0xFF) {
                bs.push_back(b);
                cs.push_back(256 + n);
                n++;
            }
        }
        std::vector<std::string> t(256);
        for (size_t k = 0; k < bs.size(); k++) {
            uint32_t cp = static_cast<uint32_t>(cs[k]);
            std::string s;
            if (cp < 0x80) {
                s += static_cast<char>(cp);
            } else if (cp < 0x800) {
                s += static_cast<char>(0xC0 | (cp >> 6));
                s += static_cast<char>(0x80 | (cp & 0x3F));
            } else {
                s += static_cast<char>(0xE0 | (cp >> 12));
                s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                s += static_cast<char>(0x80 | (cp & 0x3F));
            }
            t[bs[k]] = s;
        }
        return t;
    }();
    return table;
}

std::string JsonEscape(const std::string& s) {
    std::string out;
    for (char ch : s) {
        if (ch == '"' || ch == '\\') {
            out += '\\';
            out += ch;
        } else if (static_cast<unsigned char>(ch) < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", ch);
            out += buf;
        } else {
            out += ch;
        }
    }
    return out;
}

std::string WriteFile(const std::filesystem::path& path, const std::string& content) {
    std::ofstream out(path, std::ios::binary);
    out << content;
    return path.string();
}

std::string SyntheticTokenizerPath() {
    std::filesystem::path dir = std::filesystem::temp_directory_path() / "inkling_tok_fixture";
    std::filesystem::create_directories(dir);
    const auto& tbl = ByteLevelTable();
    std::string vocab;
    for (int b = 0; b < 256; b++) {
        if (b) vocab += ",";
        vocab += "\"" + JsonEscape(tbl[b]) + "\":" + std::to_string(b);
    }
    vocab += ",\"ab\":256";
    vocab += ",\"" + JsonEscape(tbl[0x20] + "a") + "\":257";
    std::string json =
        "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,"
        "\"added_tokens\":["
        "{\"id\":1000,\"content\":\"<|special|>\",\"special\":true},"
        "{\"id\":1001,\"content\":\"<|eos|>\",\"special\":true}"
        "],"
        "\"normalizer\":null,"
        "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,"
        "\"trim_offsets\":true,\"use_regex\":false},"
        "\"post_processor\":null,"
        "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,"
        "\"trim_offsets\":true,\"use_regex\":true},"
        "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,"
        "\"continuing_subword_prefix\":null,\"end_of_word_suffix\":null,"
        "\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":true,"
        "\"vocab\":{" + vocab + "},"
        "\"merges\":[\"a b\",\"" + JsonEscape(tbl[0x20]) + " a\"]}}";
    std::string tok_path = WriteFile(dir / "tokenizer.json", json);
    WriteFile(dir / "special_tokens_map.json", "{\"eos_token\":\"<|eos|>\"}");
    return tok_path;
}

std::string RealTokenizerPath() {
    if (const char* env = std::getenv("INKLING_TOKENIZER")) return env;
    const char* rel = "models/Inkling-2-Mini-MLX-Affine/tokenizer.json";
    if (FILE* f = std::fopen(rel, "rb")) {
        std::fclose(f);
        return rel;
    }
    return "";
}

bool IdsEqual(const std::vector<TokenId>& a, const std::vector<TokenId>& b) {
    return a == b;
}

}  // namespace

TEST_SUITE("tokenizer") {

TEST_CASE("synthetic fixture: load, eos, added tokens") {
    BpeTokenizer tok;
    REQUIRE(tok.Load(SyntheticTokenizerPath()));
    CHECK(tok.EosId() == 1001);
    CHECK(tok.AddedToken("<|special|>").value_or(-1) == 1000);
    CHECK(tok.AddedToken("<|eos|>").value_or(-1) == 1001);
    CHECK_FALSE(tok.AddedToken("<|missing|>").has_value());
}

TEST_CASE("synthetic fixture: byte-level bpe merges") {
    BpeTokenizer tok;
    REQUIRE(tok.Load(SyntheticTokenizerPath()));
    CHECK(IdsEqual(tok.Encode("ab"), {256}));
    CHECK(IdsEqual(tok.Encode("abcd"), {256, 99, 100}));
    CHECK(IdsEqual(tok.Encode(" ab"), {32, 256}));
    CHECK(IdsEqual(tok.Encode("12"), {49, 50}));
}

TEST_CASE("synthetic fixture: special tokens split out of text") {
    BpeTokenizer tok;
    REQUIRE(tok.Load(SyntheticTokenizerPath()));
    CHECK(IdsEqual(tok.Encode("a<|special|>b"), {97, 1000, 98}));
    CHECK(tok.Decode({97, 1000, 98}) == "a<|special|>b");
}

TEST_CASE("synthetic fixture: round trips arbitrary bytes") {
    BpeTokenizer tok;
    REQUIRE(tok.Load(SyntheticTokenizerPath()));
    std::string raw;
    for (int b = 0; b < 256; b++) raw += static_cast<char>(b);
    raw += "\xe2\x9c\x85 multi \xf0\x9f\x9a\x80 byte";
    CHECK(tok.Decode(tok.Encode(raw)) == raw);
}

TEST_CASE("load failure on missing or invalid files") {
    BpeTokenizer tok;
    CHECK_FALSE(tok.Load("/nonexistent/tokenizer.json"));
    BpeTokenizer empty;
    CHECK(empty.Encode("x").empty());
    CHECK(empty.EosId() == -1);
    CHECK(empty.Decode({1, 2}).empty());
    CHECK_FALSE(empty.AddedToken("<|eos|>").has_value());
}

TEST_CASE("real tokenizer: special token ids") {
    std::string path = RealTokenizerPath();
    if (path.empty()) {
        WARN_MESSAGE(false, "real tokenizer.json not found; skipping real-file checks");
        return;
    }
    BpeTokenizer tok;
    REQUIRE(tok.Load(path));
    CHECK(tok.EosId() == 200006);
    CHECK(tok.AddedToken("<|message_user|>").value_or(-1) == 200000);
    CHECK(tok.AddedToken("<|message_model|>").value_or(-1) == 200001);
    CHECK(tok.AddedToken("<|message_system|>").value_or(-1) == 200002);
    CHECK(tok.AddedToken("<|content_text|>").value_or(-1) == 200004);
    CHECK(tok.AddedToken("<|content_model_end_sampling|>").value_or(-1) == 200006);
    CHECK(tok.AddedToken("<|content_thinking|>").value_or(-1) == 200008);
    CHECK(tok.AddedToken("<|end_message|>").value_or(-1) == 200010);
    CHECK(tok.Decode({200002, 200004}) == "<|message_system|><|content_text|>");
    std::vector<TokenId> ids = tok.Encode("<|message_user|>hi");
    REQUIRE(ids.size() > 1);
    CHECK(ids[0] == 200000);
}

TEST_CASE("real tokenizer: pinned tiktoken oracle tokenizations") {
    std::string path = RealTokenizerPath();
    if (path.empty()) return;
    BpeTokenizer tok;
    REQUIRE(tok.Load(path));
    for (const PinnedCase& c : kPinned) {
        std::vector<TokenId> got = tok.Encode(c.text);
        if (!IdsEqual(got, c.ids)) {
            WARN_MESSAGE(false, "pinned mismatch for: " << c.text);
        }
        CHECK(IdsEqual(got, c.ids));
        CHECK(tok.Decode(got) == c.text);
    }
}

TEST_CASE("chat template: oracle example string") {
    BpeTokenizer tok;
    ChatTemplate tmpl(tok, 0.9);
    std::vector<ChatMessage> msgs{{"user", "Explain paged attention in two sentences."}};
    CHECK(tmpl.Render(msgs) ==
          "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
          "<|message_user|><|content_text|>Explain paged attention in two sentences."
          "<|end_message|>");
}

TEST_CASE("chat template: multi-turn with system and assistant") {
    BpeTokenizer tok;
    ChatTemplate tmpl(tok);
    std::vector<ChatMessage> msgs{{"system", "rules"},
                                  {"user", "hi"},
                                  {"assistant", "hello!"},
                                  {"user", "continue"}};
    CHECK(tmpl.Render(msgs) ==
          "<|message_system|><|content_text|>rules<|end_message|>"
          "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
          "<|message_user|><|content_text|>hi<|end_message|>"
          "<|message_model|><|content_text|>hello!<|end_message|>"
          "<|content_model_end_sampling|>"
          "<|message_user|><|content_text|>continue<|end_message|>");
}

TEST_CASE("chat template: no system message") {
    BpeTokenizer tok;
    ChatTemplate tmpl(tok);
    std::vector<ChatMessage> msgs{{"user", "hi"}};
    CHECK(tmpl.Render(msgs) ==
          "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
          "<|message_user|><|content_text|>hi<|end_message|>");
}

TEST_CASE("chat template: all-system messages defer effort to end") {
    BpeTokenizer tok;
    ChatTemplate tmpl(tok);
    std::vector<ChatMessage> msgs{{"system", "a"}, {"system", "b"}};
    CHECK(tmpl.Render(msgs) ==
          "<|message_system|><|content_text|>a<|end_message|>"
          "<|message_system|><|content_text|>b<|end_message|>"
          "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>");
}

TEST_CASE("chat template: effort formatting and bounds") {
    BpeTokenizer tok;
    std::vector<ChatMessage> msgs{{"user", "hi"}};
    CHECK(ChatTemplate(tok, 0.5).Render(msgs).find("level: 0.5<|") != std::string::npos);
    CHECK(ChatTemplate(tok, 0.0).Render(msgs).find("level: 0<|") != std::string::npos);
    CHECK(ChatTemplate(tok, 0.99).Render(msgs).find("level: 0.99<|") != std::string::npos);
    CHECK(ChatTemplate(tok, 0.1).Render(msgs).find("level: 0.1<|") != std::string::npos);
    CHECK_THROWS(ChatTemplate(tok, 1.0));
    CHECK_THROWS(ChatTemplate(tok, -0.01));
    CHECK_THROWS(ChatTemplate(tok, 0.0).Render({{"tool", "x"}}));
    std::vector<ChatMessage> model_msgs{{"model", "response"}};
    CHECK(ChatTemplate(tok).Render(model_msgs).find("<|message_model|>") != std::string::npos);
}

TEST_CASE("real tokenizer: rendered template token ids match oracle") {
    std::string path = RealTokenizerPath();
    if (path.empty()) return;
    BpeTokenizer tok;
    REQUIRE(tok.Load(path));
    ChatTemplate tmpl(tok, 0.9);
    std::vector<ChatMessage> msgs{{"user", "Explain paged attention in two sentences."}};
    CHECK(IdsEqual(tok.Encode(tmpl.Render(msgs)), kTemplateIds));
}

}  // TEST_SUITE
