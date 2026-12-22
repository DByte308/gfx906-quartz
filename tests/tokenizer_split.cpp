// The tekken-num3 pre-tokenizer: iterative_split() against llama.cpp's regex on
// std::regex, plus runs long enough to overflow the stack there. CPU only.
//   hipcc -O2 -std=c++17 --offload-arch=gfx906 -I quartz -I third_party/llama-unicode -I third_party \
//     tests/tokenizer_split.cpp third_party/llama-unicode/unicode*.cpp -o build/tokenizer_split && build/tokenizer_split
#include "../quartz/tokapi.cpp"
#include <chrono>
#include <random>

const char * const TEKKEN_NUM3_RE =
    "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

int main() {
    std::mt19937 rng(1);
    const std::vector<std::string> atoms = {
        "a", "b", "z", "A", "B", "Z", "0", "7", "9", " ", " ", "\n", "\r", "\t", "\v", "\f", "'", "'s", "'LL", "/", ".", "_", "$", "-",
        "\u00e9", "\u00c9", "\u4e2d", "\u0301", "\u0660", "\u00bd", "\u00a0", "\u3000", "\u0085", "\u20ac", "\u2014", "\u200d", "\U0001f600", "\x01", "\x7f" };
    const std::vector<std::string> re = { TEKKEN_NUM3_RE };
    int bad = 0;
    const int cases = 60000;
    for (int n = 0; n < cases; ++n) {
        // Small subsets of the atoms make long runs and rare neighbours likely.
        const size_t kinds = 1 + rng() % 6, len = 1 + rng() % 40;
        std::vector<std::string> set;
        for (size_t i = 0; i < kinds; ++i) set.push_back(atoms[rng() % atoms.size()]);
        std::string s;
        for (size_t i = 0; i < len; ++i) s += set[rng() % kinds];
        if (unicode_regex_split(s, re, true) != iterative_split(s, true) && bad++ < 5) {
            printf("differs:");
            for (unsigned char c : s) printf(" %02x", c);
            printf("\n");
        }
    }
    printf("%d random texts, %d differ\n", cases, bad);
    for (const char * a : { "a", "A", "\u00e9", "7", " ", "\n", ".", "aB", "\u0301" }) {
        std::string s;
        while (s.size() < 1000000) s += a;
        for (bool tekken : { true, false }) {
            const auto t0 = std::chrono::steady_clock::now();
            const auto words = iterative_split(s, tekken);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::string all;
            for (const auto & w : words) all += w;
            const bool ok = all == byte_encode(s) && ms < 2000;
            if (!ok) { ++bad; printf("1 MB of 0x%02x, tekken %d: %zu words, %.0f ms: FAIL\n", (uint8_t) a[0], tekken, words.size(), ms); }
        }
    }
    puts(bad ? "FAIL" : "PASS");
    return bad != 0;
}
