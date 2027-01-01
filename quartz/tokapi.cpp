// Tokenizer: byte-level BPE with the GGUF's pre-tokenizer (tokenizer.ggml.pre),
// following llama.cpp's BPE path. The C entry points are called over ctypes.
#include "gguf_lite.h"
#include "unicode.h"

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <queue>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

// llama.cpp token attribute flags (subset used by BPE models)
enum {
    ATTR_UNKNOWN     = 1 << 0,
    ATTR_UNUSED      = 1 << 1,
    ATTR_NORMAL      = 1 << 2,
    ATTR_CONTROL     = 1 << 3,
    ATTR_USER_DEFINED = 1 << 4,
    ATTR_BYTE        = 1 << 5,
};

struct tok_data {
    std::string text;
    uint32_t attr = 0;
};

// Pre-tokenizers, keyed by tokenizer.ggml.pre. qwen35's regex is llama.cpp's, split
// through unicode.cpp's custom splitter. inkling2 (llama.cpp's gpt-4o pre-type) and
// tekken-num3 use lookahead regexes on std::regex there, which recurses once per
// character and overflows the stack on a long unbroken run, so iterative_split() does
// the same splits without recursion (tests/tokenizer_split.cpp compares them).
const char * const QWEN35_RE =
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

enum class splitter { REGEX, GPT4O, TEKKEN };

struct tok_pre {
    const char * name;                       // tokenizer.ggml.pre
    std::initializer_list<const char *> re;  // applied in order
    bool no_bos;                             // llama.cpp clears the bos id
    splitter split;                          // the regex, or iterative_split
};
const tok_pre TOK_PRES[] = {
    { "qwen2",    { QWEN35_RE }, false, splitter::REGEX },
    { "qwen35",   { QWEN35_RE }, false, splitter::REGEX },
    { "qwen4",    { QWEN35_RE }, false, splitter::REGEX },   // llama.cpp: LLAMA_VOCAB_PRE_TYPE_QWEN35
    { "inkling2", {}, true, splitter::GPT4O },
    { "tekken-num3", {}, false, splitter::TEKKEN },
};

struct sv_pair_hash {
    size_t operator()(const std::pair<std::string_view, std::string_view> & p) const noexcept {
        const size_t h1 = std::hash<std::string_view>{}(p.first);
        const size_t h2 = std::hash<std::string_view>{}(p.second);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

struct tok_vocab {
    std::vector<tok_data> toks;                    // by id
    std::vector<std::string> merge_storage;        // backing store for bpe_ranks string_views
    std::unordered_map<std::string_view, int32_t> text_to_id;
    std::unordered_map<std::pair<std::string_view, std::string_view>, int32_t, sv_pair_hash> bpe_ranks;
    bool add_bos = false;
    bool add_eos = false;
    int32_t bos_id = -1, eos_id = -1;
    std::vector<int32_t> special;   // CONTROL|USER_DEFINED|UNKNOWN, longest text first
    std::vector<int32_t> eog;       // ascending
    std::string chat_template;      // tokenizer.chat_template, empty when absent
    std::vector<std::string> pre_re;   // the pre-tokenizer's regexes
    splitter split = splitter::REGEX;
    bool no_bos = false;

    int32_t find_token(std::string_view s) const {
        auto it = text_to_id.find(s);
        return it == text_to_id.end() ? -1 : it->second;
    }
    int32_t find_bpe_rank(std::string_view l, std::string_view r) const {
        auto it = bpe_ranks.find(std::make_pair(l, r));
        return it == bpe_ranks.end() ? -1 : it->second;
    }
    const std::string & text(int32_t id) const { return toks[id].text; }
    uint32_t attr(int32_t id) const { return toks[id].attr; }
};

// text-sorted id order, like iterating llama's token_to_id map
static std::vector<int32_t> sorted_by_text(const tok_vocab & v) {
    std::vector<int32_t> order(v.toks.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = (int32_t) i;
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return v.text(a) < v.text(b);
    });
    return order;
}

// the id of the first name that the vocab has, as llama.cpp's text scan gives it
static int32_t find_by_texts(const tok_vocab & v, std::initializer_list<const char *> names) {
    for (const char * n : names) {
        const int32_t id = v.find_token(n);
        if (id >= 0) return id;
    }
    return -1;
}

// The deepseek-ocr entry of llama.cpp's EOG text list, written as codepoints so
// this file stays pure ASCII.
static const std::string & deepseek_eog_text() {
    static const std::string s = "<" + unicode_cpt_to_utf8(0xFF5C) + "end" +
        unicode_cpt_to_utf8(0x2581) + "of" + unicode_cpt_to_utf8(0x2581) +
        "sentence" + unicode_cpt_to_utf8(0xFF5C) + ">";
    return s;
}

// Tokens whose text makes llama.cpp treat them as end of generation, by text.
static bool eog_text(const std::string & t) {
    return t == "<|eot_id|>" || t == "<|eot|>" || t == "<|im_end|>" || t == "<|end|>" ||
           t == "<|return|>" || t == "<|call|>" || t == "<|flush|>" || t == "<|calls|>" ||
           t == "<end_of_turn>" || t == "<|endoftext|>" || t == "</s>" || t == "<|eom_id|>" ||
           t == "<EOT>" || t == "_<EOT>" || t == "[EOT]" || t == "[EOS]" ||
           t == "<|end_of_text|>" || t == "<end_of_utterance>" || t == "<eos>" ||
           t == "<turn|>" || t == "<|tool_response>" || t == deepseek_eog_text() ||
           t == "[e~[" || t == "<|ifm|im_end|>";
}

// The special ids llama.cpp derives from token text when the GGUF carries no key
// for them; a key, when present, wins.
struct tok_specials {
    int32_t eot = -1, eom = -1, fim_pad = -1, fim_rep = -1, fim_sep = -1;
};

static void find_specials(tok_vocab & v, const gguf_context * g, tok_specials & s) {
    s.eot = find_by_texts(v, {"<|eot_id|>", "<|im_end|>", "<|end|>", "<end_of_turn>",
        "<|endoftext|>", "<|end_of_text|>", "<EOT>", "_<EOT>", "[EOT]", "<end_of_utterance>"});
    s.eom = find_by_texts(v, {"<|eom_id|>"});
    s.fim_pad = find_by_texts(v, {"<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"});
    s.fim_rep = find_by_texts(v, {"<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>",
        "<reponame>"});
    s.fim_sep = find_by_texts(v, {"<|file_sep|>", "<|plamo:file_separator|>"});
    for (int32_t id : { s.eot, s.eom, s.fim_pad, s.fim_rep, s.fim_sep })
        if (id >= 0) v.toks[id].attr |= ATTR_CONTROL;
    const std::pair<const char *, int32_t *> keys[] = {
        { "tokenizer.ggml.eot_token_id", &s.eot },
        { "tokenizer.ggml.eom_token_id", &s.eom },
        { "tokenizer.ggml.fim_pad_id",   &s.fim_pad },
        { "tokenizer.ggml.fim_rep_id",   &s.fim_rep },
        { "tokenizer.ggml.fim_sep_id",   &s.fim_sep },
    };
    for (const auto & k : keys) {
        const int64_t id = gguf_find_key(g, k.first);
        if (id >= 0 && gguf_get_val_u32(g, id) < v.toks.size()) *k.second = (int32_t) gguf_get_val_u32(g, id);
    }
}

// End-of-generation ids, as llama.cpp builds them: the fim pad, repo and file
// separator tokens, the EOG text list, then eos, eot and eom, with the o200k /
// solar-open and paddleocr exceptions that take a marker back out.
static void build_eog(tok_vocab & v, const std::vector<int32_t> & order, const tok_specials & s) {
    std::set<int32_t> ids;
    for (int32_t id : { s.fim_pad, s.fim_rep, s.fim_sep }) if (id >= 0) ids.insert(id);
    for (int32_t id : order) {
        if (eog_text(v.text(id))) {
            ids.insert(id);
            v.toks[id].attr |= ATTR_CONTROL;
        }
    }
    if (v.eos_id >= 0) ids.insert(v.eos_id);
    for (int32_t id : { s.eot, s.eom }) if (id >= 0) ids.insert(id);

    bool has_return = false, has_call = false, has_flush = false, has_end = false;
    bool has_s = false, has_marker = v.find_token("<rfl:parameter name=\"") >= 0;
    int32_t end_id = -1, s_id = -1;
    for (int32_t id : ids) {
        if (id < 0 || (size_t) id >= v.toks.size()) continue;
        const std::string & t = v.text(id);
        if (t == "<|return|>") has_return = true;
        else if (t == "<|call|>" || t == "<|calls|>") has_call = true;
        else if (t == "<|flush|>") has_flush = true;
        else if (t == "<|end|>") { has_end = true; end_id = id; }
        else if (t == "<|tool_response>" || t == "<|plamo:eos|>") has_marker = true;
        else if (t == "</s>") { has_s = true; s_id = id; }
    }
    if ((has_return && has_call && has_end) || (has_call && has_flush && has_end)) {
        ids.erase(end_id);
        v.toks[end_id].attr |= ATTR_USER_DEFINED;
    }
    if (has_marker && has_s) {
        ids.erase(s_id);
        v.toks[s_id].attr = ATTR_NORMAL;
    }
    v.eog.assign(ids.begin(), ids.end());
}

// CONTROL tokens whose text contains "unused" become UNUSED, so they drop out of
// the special-token list.
static void mark_unused_by_name(tok_vocab & v) {
    for (auto & t : v.toks)
        if ((t.attr & ATTR_CONTROL) && !(t.attr & ATTR_UNUSED) &&
            t.text.find("unused") != std::string::npos)
            t.attr |= ATTR_UNUSED;
}

static bool vocab_load(tok_vocab & v, const gguf_context * g) {
    const int64_t model_id = gguf_find_key(g, "tokenizer.ggml.model");
    if (model_id < 0 || gguf_get_kv_type(g, model_id) != GGUF_TYPE_STRING ||
        std::string(gguf_get_val_str(g, model_id)) != "gpt2") {
        fprintf(stderr, "qz_tok: unsupported tokenizer.ggml.model\n");
        return false;
    }
    {   // no silent default: a wrong pre-tokenizer gives wrong ids for every request
        const int64_t id = gguf_find_key(g, "tokenizer.ggml.pre");
        std::string pre = id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_STRING
                        ? gguf_get_val_str(g, id) : std::string();
        if (pre.empty()) {
            const int64_t a = gguf_find_key(g, "general.architecture");
            const std::string arch = a >= 0 && gguf_get_kv_type(g, a) == GGUF_TYPE_STRING
                                   ? gguf_get_val_str(g, a) : std::string();
            if (arch == "qwen35") pre = "qwen35";
            else if (arch == "qwen4exp") pre = "qwen4";
            else if (arch == "inkling2" || arch == "inkling2_loop") pre = "inkling2";
            if (pre.empty()) {
                fprintf(stderr, "qz_tok: missing tokenizer.ggml.pre and no default for arch '%s'\n",
                        arch.c_str());
                return false;
            }
            fprintf(stderr, "qz_tok: missing tokenizer.ggml.pre, using '%s' for arch '%s'\n",
                    pre.c_str(), arch.c_str());
        }
        const tok_pre * tp = nullptr;
        for (const auto & e : TOK_PRES) if (pre == e.name) tp = &e;
        if (!tp) {
            fprintf(stderr, "qz_tok: unsupported tokenizer.ggml.pre '%s'; supported:", pre.c_str());
            for (const auto & e : TOK_PRES) fprintf(stderr, " %s", e.name);
            fprintf(stderr, "\n");
            return false;
        }
        v.pre_re.assign(tp->re.begin(), tp->re.end());
        v.no_bos = tp->no_bos;
        v.split = tp->split;
    }
    const int64_t tok_id = gguf_find_key(g, "tokenizer.ggml.tokens");
    if (tok_id < 0 || gguf_get_kv_type(g, tok_id) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(g, tok_id) != GGUF_TYPE_STRING) {
        fprintf(stderr, "qz_tok: no tokenizer.ggml.tokens string array\n");
        return false;
    }
    const size_t n = gguf_get_arr_n(g, tok_id);

    const int32_t * types = nullptr;
    const int64_t type_id = gguf_find_key(g, "tokenizer.ggml.token_type");
    if (type_id >= 0) {
        if (gguf_get_kv_type(g, type_id) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(g, type_id) != GGUF_TYPE_INT32 ||
            gguf_get_arr_n(g, type_id) < n) {
            fprintf(stderr, "qz_tok: bad tokenizer.ggml.token_type array\n");
            return false;
        }
        types = (const int32_t *) gguf_get_arr_data(g, type_id);
    }

    v.toks.resize(n);
    v.text_to_id.reserve(n * 2);
    for (size_t i = 0; i < n; i++) {
        std::string word = gguf_get_arr_str(g, tok_id, i);
        if (word.empty()) word = "[EMPTY_" + std::to_string(i) + "]";
        uint32_t attr = ATTR_NORMAL;
        if (types) {
            switch (types[i]) {
                case 2: attr = ATTR_UNKNOWN; break;
                case 3: attr = ATTR_CONTROL; break;
                case 4: attr = ATTR_USER_DEFINED; break;
                case 5: attr = ATTR_UNUSED; break;
                case 6: attr = ATTR_BYTE; break;
                case 1: attr = ATTR_NORMAL; break;
                default: attr = 0; break;   // UNDEFINED
            }
        }
        v.toks[i].text = std::move(word);
        v.toks[i].attr = attr;
        v.text_to_id[std::string_view(v.toks[i].text)] = (int32_t) i;
    }

    const int64_t merge_id = gguf_find_key(g, "tokenizer.ggml.merges");
    if (merge_id < 0 || gguf_get_kv_type(g, merge_id) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(g, merge_id) != GGUF_TYPE_STRING) {
        fprintf(stderr, "qz_tok: no tokenizer.ggml.merges string array\n");
        return false;
    }
    const size_t nm = gguf_get_arr_n(g, merge_id);
    v.merge_storage.resize(nm);
    v.bpe_ranks.reserve(nm * 2);
    for (size_t i = 0; i < nm; i++) {
        v.merge_storage[i] = gguf_get_arr_str(g, merge_id, i);
        const std::string & word = v.merge_storage[i];
        std::string_view first, second;   // empty pair if there is no space
        const size_t pos = word.find(' ', 1);
        if (pos != std::string::npos) {
            first  = std::string_view(word.data(), pos);
            second = std::string_view(word.data() + pos + 1, word.size() - pos - 1);
        }
        v.bpe_ranks.emplace(std::make_pair(first, second), (int32_t) i);
    }

    {   // key absent: the BPE default, false here
        const int64_t id = gguf_find_key(g, "tokenizer.ggml.add_bos_token");
        if (id >= 0) v.add_bos = gguf_get_val_bool(g, id);
    }
    {
        const int64_t id = gguf_find_key(g, "tokenizer.ggml.add_eos_token");
        if (id >= 0) v.add_eos = gguf_get_val_bool(g, id);
    }
    // gpt2 defaults, as in llama.cpp, when the GGUF has no ids
    v.bos_id = 11;
    v.eos_id = 11;
    {
        const int64_t id = gguf_find_key(g, "tokenizer.ggml.bos_token_id");
        if (id >= 0) v.bos_id = (int32_t) gguf_get_val_u32(g, id);
    }
    if (v.no_bos) v.bos_id = -1;
    {
        const int64_t id = gguf_find_key(g, "tokenizer.ggml.eos_token_id");
        if (id >= 0) v.eos_id = (int32_t) gguf_get_val_u32(g, id);
    }

    const std::vector<int32_t> order = sorted_by_text(v);
    tok_specials sp;
    find_specials(v, g, sp);
    mark_unused_by_name(v);
    build_eog(v, order, sp);

    v.special.clear();
    for (size_t i = 0; i < v.toks.size(); i++)
        if (v.toks[i].attr & (ATTR_CONTROL | ATTR_USER_DEFINED | ATTR_UNKNOWN))
            v.special.push_back((int32_t) i);
    std::sort(v.special.begin(), v.special.end(), [&](int32_t a, int32_t b) {
        return v.text(a).size() > v.text(b).size();
    });
    return true;
}

// A piece of the input after the special-token split: raw text, or a token.
struct frag {
    bool is_tok = false;
    int32_t tok = -1;
    int64_t off = 0, len = 0;   // into the raw text when !is_tok
};

// Split raw fragments on each special token, as llama.cpp's tokenizer_st_partition
// does. CONTROL and UNKNOWN tokens count only with parse_special.
static void st_partition(std::vector<frag> & frags, const std::string & text,
                         const tok_vocab & v, bool parse_special) {
    for (int32_t sp : v.special) {
        if (!parse_special && (v.attr(sp) & (ATTR_CONTROL | ATTR_UNKNOWN))) continue;
        const std::string & s = v.text(sp);
        if (s.empty()) continue;
        std::vector<frag> out;
        out.reserve(frags.size());
        for (const frag & f : frags) {
            if (f.is_tok) { out.push_back(f); continue; }
            int64_t off = f.off, len = f.len;
            while (len > 0) {
                const std::string_view view(text.data() + off, (size_t) len);
                const size_t m = view.find(s);
                if (m == std::string_view::npos || m + s.size() > (size_t) len) break;
                if (m > 0) out.push_back(frag{false, -1, off, (int64_t) m});
                out.push_back(frag{true, sp, 0, 0});
                off += (int64_t) (m + s.size());
                len -= (int64_t) (m + s.size());
            }
            if (len > 0) out.push_back(frag{false, -1, off, len});
        }
        frags = std::move(out);
    }
}

// one BPE symbol: a byte run inside the current word
struct sym {
    int prev = -1, next = -1;
    int32_t off = 0;   // offset into the word
    size_t n = 0;
};

struct bigram {
    int left = -1, right = -1;
    size_t n_left = 0, n_right = 0;
    int32_t rank = 0;
};

struct bigram_cmp {
    bool operator()(const bigram & l, const bigram & r) const {
        return l.rank > r.rank || (l.rank == r.rank && l.left > r.left);
    }
};

// Length of the well-formed UTF-8 sequence at s[i], 0 when it is not one: the
// same rules llama.cpp's decoder applies (no overlong form, nothing above
// U+10FFFF, surrogates accepted).
static size_t utf8_seq_len(const std::string & s, size_t i, uint32_t & cp) {
    const uint8_t c = (uint8_t) s[i];
    size_t n = 0;
    uint32_t min = 0;
    if (c < 0x80) { cp = c; return 1; }
    if ((c & 0xE0) == 0xC0)      { n = 2; cp = c & 0x1F; min = 0x80; }
    else if ((c & 0xF0) == 0xE0) { n = 3; cp = c & 0x0F; min = 0x800; }
    else if ((c & 0xF8) == 0xF0) { n = 4; cp = c & 0x07; min = 0x10000; }
    else return 0;
    if (i + n > s.size()) return 0;
    for (size_t k = 1; k < n; k++) {
        const uint8_t cc = (uint8_t) s[i + k];
        if ((cc & 0xC0) != 0x80) return 0;
        cp = (cp << 6) | (cc & 0x3F);
    }
    return cp < min || cp > 0x10FFFF ? 0 : n;
}

// llama.cpp decodes UTF-8 strictly and replaces each rejected byte with U+FFFD;
// the vendored decoder is laxer, so the text is normalised here before a
// pre-tokenizer sees it. Unchanged text comes back as-is.
static std::string utf8_sanitize(const std::string & s) {
    std::string out;
    size_t i = 0;
    while (i < s.size()) {
        uint32_t cp = 0;
        const size_t n = utf8_seq_len(s, i, cp);
        if (n == 0) {
            if (out.empty() && i > 0) out.assign(s, 0, i);
            out += "\xEF\xBF\xBD";
            i += 1;
        } else if (!out.empty()) {
            out.append(s, i, n);
            i += n;
        } else {
            i += n;
        }
    }
    return out.empty() ? s : out;
}

// llama.cpp's unicode_byte_encoding_process: one vocab character per raw byte.
static std::string byte_encode(const std::string & word) {
    std::string out;
    out.reserve(word.size() * 2);
    for (const uint32_t cpt : unicode_cpts_from_utf8(word))
        for (const char c : unicode_cpt_to_utf8(cpt)) out += unicode_byte_to_utf8((uint8_t) c);
    return out;
}

// llama.cpp's gpt-4o regex, as an iterative matcher:
//   [^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
// It works on the collapsed text
// llama.cpp hands std::regex, one byte per codepoint: 0xD1 number, 0xD2 letter,
// 0xD3 punctuation, 0xD4 accent mark, 0xD5 symbol, 0x0B whitespace, else 0xD0.
const size_t G4_NONE = (size_t) -1;

static bool g4_letter(uint8_t c) {  // \p{L}
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == 0xD2;
}
static bool g4_lm(uint8_t c) {   // [\p{L}\p{M}]
    return g4_letter(c) || c == 0xD4;
}
static bool g4_num(uint8_t c) {  // \p{N}
    return (c >= '0' && c <= '9') || c == 0xD1;
}
static bool g4_space(uint8_t c) {   // \s
    return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r';
}
static bool g4_stops(uint8_t c) {   // [^\r\n\p{L}\p{N}]
    return c != '\r' && c != '\n' && !g4_letter(c) && !g4_num(c);
}
static bool g4_other(uint8_t c) {   // [^\s\p{L}\p{N}]
    return !g4_space(c) && !g4_letter(c) && !g4_num(c);
}

// the optional (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?
static size_t g4_contraction(const std::string & s, size_t q) {
    if (q + 1 >= s.size() || s[q] != '\'') return 0;
    const char c = s[q + 1];
    if (c == 's' || c == 'S' || c == 't' || c == 'T' || c == 'm' || c == 'M' ||
        c == 'd' || c == 'D') return 2;
    if (q + 2 >= s.size()) return 0;
    const char d = s[q + 2];
    if ((c == 'l' || c == 'L') && (d == 'l' || d == 'L')) return 3;
    if ((c == 'r' || c == 'R' || c == 'v' || c == 'V') && (d == 'e' || d == 'E')) return 3;
    return 0;
}

// ((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+ : greedy star, then a
// greedy plus that needs one letter, so an all-non-lowercase run gives its last
// letter back to the plus; either way the match stops at the first A-Z.
static size_t g4_upper_head(const std::string & s, size_t p) {
    size_t k = 0;
    while (p + k < s.size() && g4_lm((uint8_t) s[p + k]) && !(s[p + k] >= 'a' && s[p + k] <= 'z')) k++;
    for (size_t i = k + 1; i-- > 0;) {
        const size_t q = p + i;
        if (q < s.size() && g4_lm((uint8_t) s[q]) && !(s[q] >= 'A' && s[q] <= 'Z')) {
            size_t b = 0;
            while (q + b < s.size() && g4_lm((uint8_t) s[q + b]) && !(s[q + b] >= 'A' && s[q + b] <= 'Z')) b++;
            return q + b;
        }
    }
    return G4_NONE;
}

// ((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*
static size_t g4_lower_tail(const std::string & s, size_t p) {
    size_t k = 0;
    while (p + k < s.size() && g4_lm((uint8_t) s[p + k]) && !(s[p + k] >= 'a' && s[p + k] <= 'z')) k++;
    if (k == 0) return G4_NONE;
    size_t b = 0;
    while (p + k + b < s.size() && g4_lm((uint8_t) s[p + k + b]) &&
           !(s[p + k + b] >= 'A' && s[p + k + b] <= 'Z')) b++;
    return p + k + b;
}

// the leading [^\r\n\p{L}\p{N}]? and the contraction, around one of the two runs
static size_t g4_letters(const std::string & s, size_t i, bool head, bool contraction) {
    size_t e = G4_NONE;
    if (i < s.size() && g4_stops((uint8_t) s[i]))
        e = head ? g4_upper_head(s, i + 1) : g4_lower_tail(s, i + 1);
    if (e == G4_NONE) e = head ? g4_upper_head(s, i) : g4_lower_tail(s, i);
    return e == G4_NONE || !contraction ? e : e + g4_contraction(s, e);
}

// End of the leftmost match at i, as ECMAScript's first-alternative-wins order
// gives it. tekken-num3 is the gpt-4o pattern without contractions, and groups the
// digits of a run in threes from its right end:
//   \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
// num_end caches the end of the current digit run (0 before the first one).
static size_t g4_match(const std::string & s, size_t i, bool tekken, size_t & num_end) {
    size_t e = g4_letters(s, i, true, !tekken);
    if (e != G4_NONE) return e;
    e = g4_letters(s, i, false, !tekken);
    if (e != G4_NONE) return e;
    if (i < s.size() && g4_num((uint8_t) s[i])) {
        if (i >= num_end) {
            num_end = i + 1;
            while (num_end < s.size() && g4_num((uint8_t) s[num_end])) num_end++;
        }
        const size_t run = num_end - i;
        return i + (tekken && run % 3 ? run % 3 : std::min<size_t>(run, 3));
    }
    const size_t p = i < s.size() && s[i] == ' ' ? i + 1 : i;   //  ?[^\s\p{L}\p{N}]+[\r\n/]*
    if (p < s.size() && g4_other((uint8_t) s[p])) {
        size_t q = p;
        while (q < s.size() && g4_other((uint8_t) s[q])) q++;
        while (q < s.size() && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
        return q;
    }
    size_t w = 0;
    while (i + w < s.size() && g4_space((uint8_t) s[i + w])) w++;
    for (size_t j = i + w + 1; j-- > i;) {                 // \s*[\r\n]+
        if (s[j] == '\r' || s[j] == '\n') {
            size_t q = j;
            while (q < s.size() && (s[q] == '\r' || s[q] == '\n')) q++;
            return q;
        }
    }
    if (w > 0) return i + w == s.size() || w == 1 ? i + w : i + w - 1;   // \s+(?!\S)|\s+
    return i + 1;   // never taken (the alternation covers every byte): keeps the split loop moving
}

// The gpt-4o or tekken-num3 pre-tokenizer split, each word byte-encoded as
// unicode_regex_split(text, <that regex>, true) returns it.
static std::vector<std::string> iterative_split(const std::string & text, bool tekken) {
    const std::vector<uint32_t> cpts = unicode_cpts_from_utf8(text);
    std::vector<size_t> off(cpts.size() + 1);
    for (size_t i = 0, o = 0; i < cpts.size(); i++) {
        off[i] = o;
        o += std::min(text.size() - o, unicode_len_utf8(text[o]));
    }
    off[cpts.size()] = text.size();
    std::string col(cpts.size(), '\0');
    for (size_t i = 0; i < cpts.size(); i++) {
        const uint32_t cpt = cpts[i];
        if (cpt < 128) { col[i] = (char) cpt; continue; }
        const unicode_cpt_flags f = unicode_cpt_flags_from_cpt(cpt);
        if (f.is_whitespace) { col[i] = '\v'; continue; }
        switch (f.category_flag()) {
            case unicode_cpt_flags::NUMBER:      col[i] = (char) 0xD1; break;
            case unicode_cpt_flags::LETTER:      col[i] = (char) 0xD2; break;
            case unicode_cpt_flags::PUNCTUATION: col[i] = (char) 0xD3; break;
            case unicode_cpt_flags::ACCENT_MARK: col[i] = (char) 0xD4; break;
            case unicode_cpt_flags::SYMBOL:      col[i] = (char) 0xD5; break;
            default:                             col[i] = (char) 0xD0; break;
        }
    }
    std::vector<std::string> words;
    for (size_t i = 0, num_end = 0; i < cpts.size();) {
        const size_t e = std::min(g4_match(col, i, tekken, num_end), cpts.size());
        words.push_back(byte_encode(text.substr(off[i], off[e] - off[i])));
        i = e;
    }
    return words;
}

// Zero-allocation BPE over a slice [w0, w1) of pre-tokenized words, with per-slice exact word cache.
static void bpe_words_range(const std::vector<std::string> & words, size_t w0, size_t w1,
                            const tok_vocab & v, std::vector<int32_t> & output) {
    std::unordered_map<std::string_view, std::pair<size_t, size_t>> wcache;
    if (w1 - w0 >= 32) wcache.reserve((w1 - w0) / 2);
    std::vector<sym> symbols;
    std::vector<bigram> q_buf;
    for (size_t wi = w0; wi < w1; ++wi) {
        const std::string & word = words[wi];
        const std::string_view wsv(word);
        if (w1 - w0 >= 32) {
            auto cit = wcache.find(wsv);
            if (cit != wcache.end()) {
                const size_t off0 = cit->second.first;
                const size_t cnt  = cit->second.second;
                const size_t cur  = output.size();
                output.resize(cur + cnt);
                for (size_t k = 0; k < cnt; ++k) output[cur + k] = output[off0 + k];
                continue;
            }
        }
        const size_t out_start = output.size();
        symbols.clear();
        size_t off = 0;
        while (off < word.size()) {
            const size_t cl = std::min(word.size() - off, unicode_len_utf8(word[off]));
            sym s;
            s.off = (int32_t) off;
            s.n = cl;
            s.prev = (int32_t) symbols.size() - 1;
            s.next = off + cl == word.size() ? -1 : (int32_t) symbols.size() + 1;
            symbols.push_back(s);
            off += cl;
        }
        q_buf.clear();
        std::priority_queue<bigram, std::vector<bigram>, bigram_cmp> queue(bigram_cmp{}, std::move(q_buf));
        auto add = [&](int left, int right) {
            if (left < 0 || right < 0 || (size_t) right >= symbols.size()) return;
            const std::string_view lt(word.data() + (size_t) symbols[left].off, symbols[left].n);
            const std::string_view rt(word.data() + (size_t) symbols[right].off, symbols[right].n);
            const int32_t rank = v.find_bpe_rank(lt, rt);
            if (rank < 0) return;
            queue.push(bigram{left, right, symbols[left].n, symbols[right].n, rank});
        };
        for (size_t i = 1; i < symbols.size(); i++) add((int32_t) i - 1, (int32_t) i);

        while (!queue.empty()) {
            const bigram b = queue.top();
            queue.pop();
            sym & ls = symbols[b.left];
            sym & rs = symbols[b.right];
            if (ls.n != b.n_left || rs.n != b.n_right || ls.next != b.right) continue;   // stale
            ls.n += rs.n;
            rs.n = 0;
            ls.next = rs.next;
            if (rs.next >= 0) symbols[rs.next].prev = b.left;
            add(ls.prev, b.left);
            add(b.left, ls.next);
        }

        for (const sym & s : symbols) {
            if (s.n == 0) continue;
            const std::string_view sv(word.data() + (size_t) s.off, s.n);
            int32_t tok = v.find_token(sv);
            if (tok < 0) {
                for (size_t j = 0; j < s.n; j++) {   // one lookup per raw byte
                    const std::string_view bs(word.data() + (size_t) s.off + j, 1);
                    const int32_t tb = v.find_token(bs);
                    if (tb >= 0) output.push_back(tb);
                }
            } else {
                output.push_back(tok);
            }
        }
        if (w1 - w0 >= 32) {
            wcache.emplace(wsv, std::make_pair(out_start, output.size() - out_start));
        }
    }
}

// One raw fragment through llama.cpp's llm_tokenizer_bpe_session::tokenize, the
// byte_encode BPE path.
static void bpe_fragment(const std::string & text, const tok_vocab & v, std::vector<int32_t> & output) {
    const std::string clean = utf8_sanitize(text);
    const std::vector<std::string> words = v.split == splitter::REGEX
        ? unicode_regex_split(clean, v.pre_re, true)
        : iterative_split(clean, v.split == splitter::TEKKEN);
    const size_t nw = words.size();
    if (nw < 512) {
        bpe_words_range(words, 0, nw, v, output);
        return;
    }
    const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
    const size_t n_thr = std::min<size_t>(std::min<size_t>(hw, 8), nw / 256);
    if (n_thr <= 1) {
        bpe_words_range(words, 0, nw, v, output);
        return;
    }
    std::vector<std::vector<int32_t>> chunks(n_thr);
    std::vector<std::exception_ptr> errors(n_thr);
    auto work = [&](size_t t) noexcept {
        try {
            const size_t w0 = (nw * t) / n_thr;
            const size_t w1 = (nw * (t + 1)) / n_thr;
            chunks[t].reserve(w1 - w0);
            bpe_words_range(words, w0, w1, v, chunks[t]);
        } catch (...) {
            errors[t] = std::current_exception();
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(n_thr - 1);
    size_t started = 0;
    try {
        for (; started + 1 < n_thr; ++started) threads.emplace_back(work, started);
    } catch (const std::system_error &) {
        // No more threads: the rest runs here.
    }
    for (size_t t = started; t < n_thr; ++t) work(t);
    for (auto & th : threads) th.join();
    for (const auto & e : errors) if (e) std::rethrow_exception(e);
    size_t add_tot = 0;
    for (const auto & ch : chunks) add_tot += ch.size();
    output.reserve(output.size() + add_tot);
    for (const auto & ch : chunks) output.insert(output.end(), ch.begin(), ch.end());
}

// Byte-level decode of a NORMAL token, as llama.cpp's llama_decode_text does.
static std::string decode_text(const std::string & text) {
    std::string out;
    for (uint32_t cpt : unicode_cpts_from_utf8(text)) {
        const std::string utf8 = unicode_cpt_to_utf8(cpt);
        try {
            out += unicode_utf8_to_byte(utf8);
        } catch (const std::out_of_range &) {
            char buf[32];
            snprintf(buf, sizeof(buf), "[UNK_BYTE_0x");
            out += buf;
            for (char c : utf8) { snprintf(buf, sizeof(buf), "%02x", (uint8_t) c); out += buf; }
            out += text + "]";
        }
    }
    return out;
}

} // namespace

// The C entry points are reached through ctypes: an escaping exception would take
// the server down with it, so each one reports the failure and returns instead.
#define TOK_GUARD(fn, fail) \
    catch (const std::exception & e) { fprintf(stderr, "qz_tok: %s: %s\n", fn, e.what()); return fail; } \
    catch (...) { fprintf(stderr, "qz_tok: %s: unknown exception\n", fn); return fail; }

extern "C" {

void * qz_tok_open(const char * model) {
    try {
        gguf_init_params p = {};
        p.no_alloc = true;
        p.ctx = nullptr;
        gguf_context * g = gguf_init_from_file(model, p);
        if (!g) return nullptr;
        tok_vocab * v = new tok_vocab();
        const bool ok = vocab_load(*v, g);
        const int64_t ct = gguf_find_key(g, "tokenizer.chat_template");
        if (ok && ct >= 0 && gguf_get_kv_type(g, ct) == GGUF_TYPE_STRING) v->chat_template = gguf_get_val_str(g, ct);
        gguf_free(g);
        if (!ok) { delete v; return nullptr; }
        return v;
    } TOK_GUARD("open", nullptr)
}

// Returns the token count, or -(needed) when out is too small. parse_special: 1 finds every
// special token in the text, 0 only the user-defined ones (as llama.cpp does), -1 none.
int qz_tok_encode(void * m, const char * text, int add_special, int parse_special, int32_t * out, int max) {
    if (!m) return -1;
    try {
        const tok_vocab & v = *(tok_vocab *) m;
        const std::string raw(text ? text : "");
        std::vector<frag> frags;
        if (!raw.empty()) {
            frags.push_back(frag{false, -1, 0, (int64_t) raw.size()});
            if (parse_special >= 0) st_partition(frags, raw, v, parse_special != 0);
        }
        std::vector<int32_t> output;
        if (add_special && v.add_bos && v.bos_id >= 0) output.push_back(v.bos_id);
        for (const frag & f : frags) {
            if (f.is_tok) { output.push_back(f.tok); continue; }
            bpe_fragment(raw.substr((size_t) f.off, (size_t) f.len), v, output);
        }
        if (add_special && v.add_eos && v.eos_id >= 0) output.push_back(v.eos_id);
        if (!out || (int) output.size() > max) return -(int) output.size();
        memcpy(out, output.data(), output.size() * sizeof(int32_t));
        return (int) output.size();
    } TOK_GUARD("encode", -1)
}

// Bytes of one token's piece, with special tokens rendered when special != 0.
// Negative: -(needed).
int qz_tok_piece(void * m, int32_t tok, char * buf, int len, int special) {
    if (!m) return 0;
    try {
        const tok_vocab & v = *(tok_vocab *) m;
        if (tok < 0 || (size_t) tok >= v.toks.size()) return 0;
        const uint32_t attr = v.attr(tok);
        if (!special && (attr & (ATTR_UNKNOWN | ATTR_CONTROL))) return 0;
        std::string piece;
        if (attr & (ATTR_UNKNOWN | ATTR_CONTROL | ATTR_USER_DEFINED)) {
            piece = v.text(tok);
        } else if (attr & ATTR_NORMAL) {
            piece = decode_text(v.text(tok));
        } else if (attr & ATTR_BYTE) {
            piece = (char) (uint8_t) strtol(v.text(tok).substr(3, 2).c_str(), nullptr, 16);
        } else {
            return 0;   // UNUSED and UNDEFINED render empty
        }
        if (!buf || len < (int) piece.size()) return -(int) piece.size();
        memcpy(buf, piece.data(), piece.size());
        return (int) piece.size();
    } TOK_GUARD("piece", 0)
}

// All end-of-generation ids in ascending order, up to max.
int qz_tok_eog(void * m, int32_t * out, int max) {
    if (!m) return 0;
    try {
        const tok_vocab & v = *(tok_vocab *) m;
        if (!out || max < (int) v.eog.size()) return -(int) v.eog.size();
        memcpy(out, v.eog.data(), v.eog.size() * sizeof(int32_t));
        return (int) v.eog.size();
    } TOK_GUARD("eog", 0)
}

// The GGUF's tokenizer.chat_template in UTF-8, or NULL when there is none.
const char * qz_tok_chat_template(void * m) {
    if (!m) return nullptr;
    try {
        const tok_vocab & v = *(tok_vocab *) m;
        return v.chat_template.empty() ? nullptr : v.chat_template.c_str();
    } TOK_GUARD("chat_template", nullptr)
}

}
