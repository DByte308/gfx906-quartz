// JSON schema to token masks, over XGrammar. Every schema either holds in full or is
// refused: XGrammar drops some keywords silently and others with a warning, so check()
// looks for the former and the log hook below turns the latter into a refusal.
#include "core/schema.h"
#include "capi.h"

#include <xgrammar/xgrammar.h>
#include <picojson.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <set>
#include <string>
#include <variant>

extern "C" int qz_tok_piece(void * m, int32_t tok, char * buf, int len, int special);

namespace {
// what XGrammar warned about while this thread converts a schema
thread_local std::vector<std::string> * warnings = nullptr;
}

namespace xgrammar {   // cpp/support/logging.h, XGRAMMAR_LOG_CUSTOMIZE
[[noreturn]] void LogFatalImpl(const std::string &, int, const std::string & message) {
    throw std::runtime_error(message);
}
void LogMessageImpl(const std::string &, int, int level, const std::string & message) {
    if (level < 2) return;   // info, debug
    if (warnings) warnings->push_back(message);
    else fprintf(stderr, "quartz: schema: %s\n", message.c_str());
}
}

namespace {

using json = picojson::value;
using object = picojson::object;

// A run of whitespace between JSON tokens. Room for indented output, but no endless blanks.
constexpr int MAX_BLANKS = 32;
constexpr int MAX_DEPTH = 128;

struct refusal : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Assertions that XGrammar never applies.
const std::set<std::string> NEVER = {
    "not", "if", "then", "else", "dependentRequired", "dependentSchemas", "dependencies",
    "contains", "minContains", "maxContains", "additionalItems", "$dynamicRef", "$recursiveRef",
};
// Everything that constrains a value. Any other keyword is an annotation.
const std::set<std::string> ASSERTS = {
    "$ref", "const", "enum", "anyOf", "oneOf", "allOf", "type", "properties", "required", "patternProperties",
    "propertyNames", "additionalProperties", "unevaluatedProperties", "minProperties", "maxProperties",
    "items", "prefixItems", "unevaluatedItems", "minItems", "maxItems", "uniqueItems",
    "minLength", "maxLength", "pattern", "format",
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
};

bool has_type(const json & v, const std::string & type) {
    if (type == "null") return v.is<picojson::null>();
    if (type == "boolean") return v.is<bool>();
    if (type == "string") return v.is<std::string>();
    if (type == "array") return v.is<picojson::array>();
    if (type == "object") return v.is<object>();
    if (type == "number") return v.is<double>() || v.is<int64_t>();
    if (type == "integer") return v.is<int64_t>() || (v.is<double>() && v.get<double>() == (double) (int64_t) v.get<double>());
    return false;
}

std::vector<std::string> types_of(const object & s, const std::string & at) {
    std::vector<std::string> out;
    const auto t = s.find("type");
    if (t == s.end()) return out;
    if (t->second.is<std::string>()) out.push_back(t->second.get<std::string>());
    else if (t->second.is<picojson::array>())
        for (const auto & v : t->second.get<picojson::array>()) {
            if (!v.is<std::string>()) throw refusal(at + ": type must name types");
            out.push_back(v.get<std::string>());
        }
    if (out.empty()) throw refusal(at + ": type must be a string or a list of strings");
    return out;
}

// Refuse what the grammar would not enforce, following the order in which XGrammar's
// parser picks one keyword to interpret and leaves the others beside it. An object or
// array without a word on its content is opened: XGrammar would admit only the empty one.
void check(json & v, const std::string & at, int depth = 0) {
    if (depth > MAX_DEPTH) throw refusal(at + ": nested too deeply");
    if (v.is<bool>()) return;
    if (!v.is<object>()) throw refusal(at + ": a schema must be an object or a boolean");
    object & s = v.get<object>();
    auto has = [&](const char * k) { return s.count(k) != 0; };

    for (const auto & kv : s) if (NEVER.count(kv.first))
        throw refusal(at + ": '" + kv.first + "' is not supported");
    if (has("uniqueItems") && !(s.at("uniqueItems").is<bool>() && !s.at("uniqueItems").get<bool>()))
        throw refusal(at + ": 'uniqueItems' is not supported");

    const auto types = types_of(s, at);
    const char * chosen = nullptr;
    for (const char * k : {"$ref", "const", "enum", "anyOf", "oneOf", "allOf"}) if (has(k)) { chosen = k; break; }
    if (chosen) {
        const bool literal = !strcmp(chosen, "const") || !strcmp(chosen, "enum");
        for (const auto & kv : s) {
            if (kv.first == chosen || !ASSERTS.count(kv.first) || (literal && kv.first == "type")) continue;
            throw refusal(at + ": '" + kv.first + "' beside '" + chosen + "' is not supported");
        }
        if (literal && !types.empty()) {
            const json & given = s.at(chosen);
            const auto values = !strcmp(chosen, "const") || !given.is<picojson::array>()
                              ? picojson::array{given} : given.get<picojson::array>();
            for (const auto & x : values)
                if (std::none_of(types.begin(), types.end(), [&](const auto & t) { return has_type(x, t); }))
                    throw refusal(at + ": a value of '" + chosen + "' is not of the given type");
        }
    } else if (types.empty()) {
        // Without a type only an object's or array's content tells what is meant.
        const bool shaped = has("properties") || has("additionalProperties") || has("unevaluatedProperties") ||
                            has("items") || has("prefixItems") || has("unevaluatedItems");
        for (const auto & kv : s)
            if (!shaped && ASSERTS.count(kv.first) && kv.first != "uniqueItems")
                throw refusal(at + ": '" + kv.first + "' needs a 'type'");
    }

    if (!chosen) {
        auto is = [&](const char * t) { return std::find(types.begin(), types.end(), t) != types.end(); };
        const bool closed = has("additionalProperties") || has("unevaluatedProperties");
        if (is("object") && !closed && !has("properties") && !has("patternProperties") && !has("propertyNames"))
            s["additionalProperties"] = json(true);
        if (is("array") && !has("items") && !has("prefixItems") && !has("unevaluatedItems"))
            s["items"] = json(object{});
        // XGrammar applies one of these to a name or a string, where the schema means both.
        if (has("pattern") && has("format")) throw refusal(at + ": 'pattern' beside 'format' is not supported");
        for (const char * k : {"properties", "patternProperties"})
            if (has("propertyNames") && has(k))
                throw refusal(at + ": 'propertyNames' beside '" + k + "' is not supported");
        if (has("patternProperties") && (has("properties") ||
            (s.at("patternProperties").is<object>() && s.at("patternProperties").get<object>().size() > 1)))
            throw refusal(at + ": 'patternProperties' is only supported with one pattern and without 'properties'");
        // The converter excludes literal property names from free names, but
        // an escaped name can still alias a declared key and get a different
        // type. This also affects optional keys without any duplicate.
        // Free names may repeat, and a repeated one counts once.
        auto open = [&](const char * k) { return has(k) && !(s.at(k).is<bool>() && !s.at(k).get<bool>()); };
        if (has("properties") && s.at("properties").is<object>() && !s.at("properties").get<object>().empty()
            && (open("additionalProperties") || open("unevaluatedProperties")))
            throw refusal(at + ": free names beside 'properties' cannot exclude escaped property names");
        if (has("minProperties") && !(s.at("minProperties").is<double>() && s.at("minProperties").get<double>() <= 1) &&
            (open("additionalProperties") || open("unevaluatedProperties") || has("patternProperties") || has("propertyNames")))
            throw refusal(at + ": 'minProperties' above 1 needs an object without free names");
        if (has("required")) {
            const json & r = s.at("required");
            if (!r.is<picojson::array>()) throw refusal(at + ": required must be a list");
            for (const auto & name : r.get<picojson::array>()) {
                if (!name.is<std::string>()) throw refusal(at + ": required must name properties");
                if (!has("properties") || !s.at("properties").is<object>() ||
                    !s.at("properties").get<object>().count(name.get<std::string>()))
                    throw refusal(at + ": required '" + name.get<std::string>() + "' is not in properties");
            }
        }
    }

    auto each = [&](const char * k) {   // a map from names to schemas
        const auto m = s.find(k);
        if (m == s.end()) return;
        if (!m->second.is<object>()) throw refusal(at + "/" + k + ": must be an object");
        for (auto & kv : m->second.get<object>()) check(kv.second, at + "/" + k + "/" + kv.first, depth+1);
    };
    for (const char * k : {"properties", "patternProperties", "$defs", "definitions"}) each(k);
    for (const char * k : {"anyOf", "oneOf", "allOf", "prefixItems"}) {
        const auto m = s.find(k);
        if (m == s.end()) continue;
        if (!m->second.is<picojson::array>()) throw refusal(at + "/" + k + ": must be a list");
        auto & list = m->second.get<picojson::array>();
        for (size_t i = 0; i < list.size(); ++i) check(list[i], at + "/" + k + "/" + std::to_string(i), depth+1);
    }
    for (const char * k : {"items", "unevaluatedItems", "additionalProperties", "unevaluatedProperties"})
        if (has(k)) check(s.at(k), at + "/" + k, depth+1);
    if (has("propertyNames")) {
        json names = s.at("propertyNames");   // XGrammar reads it as a string schema
        if (names.is<object>() && !names.get<object>().count("type")) names.get<object>()["type"] = json("string");
        check(names, at + "/propertyNames", depth+1);
    }
}

struct vocabulary {
    int think_open, think_close, tool_call, message, text;
    int words, n_vocab;
    std::vector<int32_t> stop;
    std::vector<int32_t> thinking;   // the mask while the model thinks
    xgrammar::TokenizerInfo info;
    xgrammar::GrammarCompiler compiler;
};

inline void allow(std::vector<int32_t> & m, int id) { m[id/32] = int32_t(uint32_t(m[id/32]) | 1u << id%32); }
inline void deny(std::vector<int32_t> & m, int id) { m[id/32] = int32_t(uint32_t(m[id/32]) & ~(1u << id%32)); }

}   // namespace

struct qz_schema_impl {
    std::shared_ptr<vocabulary> voc;
    xgrammar::CompiledGrammar grammar;
};

struct qz_schema_run::state {
    xgrammar::GrammarMatcher matcher;
    std::vector<int32_t> words;
};

qz_schema_run::qz_schema_run(std::shared_ptr<const qz_schema_impl> s, int f)
    : schema(std::move(s)), st(new state{xgrammar::GrammarMatcher(schema->grammar), {}}),
      at(f & QZ_SCHEMA_IN_THINK ? phase::think : phase::start), flags(f) {
    st->words.resize(schema->voc->words);
}
qz_schema_run::~qz_schema_run() = default;
int qz_schema_run::mask_words() const { return schema->voc->words; }

const int32_t * qz_schema_run::mask() {
    if (at == phase::free) return nullptr;
    if (at == phase::think) return schema->voc->thinking.data();
    if (ready) return st->words.data();
    const auto & v = *schema->voc;
    auto & w = st->words;
    if (at == phase::message || at == phase::kind ||
        (at == phase::start && (flags & QZ_SCHEMA_THINK) && v.text >= 0)) {
        // Inkling has one message per block. Thinking may precede the text
        // block, but cannot recur once the answer starts.
        std::fill(w.begin(), w.end(), 0);
        if (at == phase::message) allow(w, v.message);
        else {
            allow(w, v.text);
            if (at == phase::start) allow(w, v.think_open);
            if ((flags & QZ_SCHEMA_TOOLS) && v.tool_call >= 0) allow(w, v.tool_call);
        }
    } else if (st->matcher.IsTerminated()) {   // only with ignore_eos: the answer stays closed
        std::fill(w.begin(), w.end(), 0);
        for (int id : v.stop) allow(w, id);
    } else {
        int64_t shape = v.words;
        DLTensor t{};
        t.data = w.data();
        t.device = {kDLCPU, 0};
        t.ndim = 1;
        t.dtype = xgrammar::GetBitmaskDLType();
        t.shape = &shape;
        if (!st->matcher.FillNextTokenBitmask(&t)) std::fill(w.begin(), w.end(), -1);
        if (at == phase::start && (flags & QZ_SCHEMA_THINK) && v.think_open >= 0) allow(w, v.think_open);
        if (!begun && (flags & QZ_SCHEMA_TOOLS) && v.tool_call >= 0) allow(w, v.tool_call);
    }
    if (std::all_of(w.begin(), w.end(), [](int32_t x) { return !x; }))
        throw qz_schema_error("the schema allows no next token");
    ready = true;
    return w.data();
}

void qz_schema_run::accept(int32_t id) {
    const auto & v = *schema->voc;
    if (at == phase::free) return;
    if (at == phase::think && id != v.think_close) return;   // the same mask goes on
    ready = false;
    ++serial_;
    if (at == phase::think) at = v.message >= 0 ? phase::message : phase::answer;
    else if (at == phase::message) at = phase::kind;
    else if ((at == phase::kind || at == phase::start) && id == v.text) {
        at = phase::answer;
        begun = true;
    }
    else if (at == phase::start && (flags & QZ_SCHEMA_THINK) && id == v.think_open) at = phase::think;
    else if (!begun && (flags & QZ_SCHEMA_TOOLS) && id == v.tool_call) at = phase::free;
    else {
        at = phase::answer;
        begun = true;
        if (!st->matcher.IsTerminated() && !st->matcher.AcceptToken(id))
            throw qz_schema_error("token " + std::to_string(id) + " does not fit the schema");
    }
}

extern "C" {

void * qz_schema_open(void * tok, int n_vocab, const int32_t * stop, int n_stop,
                      int think_open, int think_close, int tool_call, int message, int text) {
    if (!tok || n_vocab < 1 || !stop || n_stop < 1) return nullptr;
    for (int id : {think_open, think_close, tool_call, message, text})
        if (id < -1 || id >= n_vocab) return nullptr;
    if ((message >= 0) != (text >= 0) || (text >= 0 && think_open < 0)) return nullptr;
    for (int i = 0; i < n_stop; ++i) if (stop[i] < 0 || stop[i] >= n_vocab) return nullptr;
    try {
        std::vector<std::string> pieces(n_vocab);
        std::string buf(256, '\0');
        for (int i = 0; i < n_vocab; ++i) {
            // Control tokens come back empty, and the grammar never admits an empty one.
            int n = qz_tok_piece(tok, i, buf.data(), (int) buf.size(), 0);
            if (n < 0) {
                buf.resize(-n);
                n = qz_tok_piece(tok, i, buf.data(), (int) buf.size(), 0);
            }
            if (i == think_open || i == think_close || i == tool_call || i == message || i == text) continue;
            pieces[i].assign(buf.data(), std::max(n, 0));
            // XGrammar admits raw control characters into a string with a length limit, where
            // JSON has none. Only line ends are ever needed, between the values.
            if (std::any_of(pieces[i].begin(), pieces[i].end(),
                            [](unsigned char b) { return b < 32 && b != '\n' && b != '\r'; }))
                pieces[i].clear();
        }
        std::vector<int32_t> ends(stop, stop + n_stop);
        const int words = xgrammar::GetBitmaskSize(n_vocab);
        std::vector<int32_t> thinking(words, -1);
        // An answer that ended, or called a tool, inside the thinking would skip the schema.
        for (int id : ends) deny(thinking, id);
        for (int id : {think_open, tool_call, message, text}) if (id >= 0) deny(thinking, id);
        xgrammar::TokenizerInfo info(pieces, xgrammar::VocabType::RAW, n_vocab, ends);
        xgrammar::GrammarCompiler compiler(info, 8, true, int64_t(512) << 20);
        return new std::shared_ptr<vocabulary>(new vocabulary{
            think_open, think_close, tool_call, message, text, words, n_vocab, std::move(ends), std::move(thinking), info, compiler});
    } catch (const std::exception & ex) {
        fprintf(stderr, "quartz: schema: %s\n", ex.what());
        return nullptr;
    }
}

void qz_schema_close(void * set) { delete static_cast<std::shared_ptr<vocabulary> *>(set); }

qz_schema * qz_schema_compile(void * set, const char * text, char * err, int err_len) {
    if (err && err_len > 0) *err = 0;
    auto fail = [&](const std::string & why) {
        if (err && err_len > 0) snprintf(err, err_len, "%s", why.c_str());
        return nullptr;
    };
    if (!set || !text) return fail("no schema");
    std::vector<std::string> ignored;
    struct listen {
        explicit listen(std::vector<std::string> * w) { warnings = w; }
        ~listen() { warnings = nullptr; }
    } on(&ignored);
    try {
        auto & voc = *static_cast<std::shared_ptr<vocabulary> *>(set);
        json root;
        const std::string wrong = picojson::parse(root, std::string(text));
        if (!wrong.empty()) return fail("not valid JSON: " + wrong);
        check(root, "#");
        // Converted on every call, since the compiler's cache would swallow the warnings.
        const auto grammar = xgrammar::Grammar::FromJSONSchema(
            root.serialize(), true, std::nullopt, std::nullopt, true, MAX_BLANKS);
        if (!ignored.empty()) return fail(ignored[0].substr(0, ignored[0].find(';')));   // "...; ignoring X"
        return new qz_schema{std::make_shared<const qz_schema_impl>(
            qz_schema_impl{voc, voc->compiler.CompileGrammar(grammar)}), voc->n_vocab};
    } catch (const std::exception & ex) {
        return fail(ex.what());
    }
}

void qz_schema_free(qz_schema * s) { delete s; }

}
