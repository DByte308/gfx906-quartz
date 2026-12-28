// Structured output on the CPU: quartz/core/schema.cpp with a real vocabulary.
// Needs no GPU. The model file may be cut after its metadata (the first 40 MB).
//   make build/schema_test && build/schema_test NemoChonk.gguf
// With a GGUF of another model, the chat markers below must be its own.
#include "capi.h"
#include "core/schema.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
void * qz_tok_open(const char * model);
int qz_tok_encode(void * m, const char * text, int add_special, int parse_special, int32_t * out, int max);
int qz_tok_piece(void * m, int32_t tok, char * buf, int len, int special);
int qz_tok_eog(void * m, int32_t * out, int max);
}

static int bad = 0;
static void * tok, * set;
static int VOCAB, open_id, close_id, tool_id;
static std::vector<int32_t> eog;

static void expect(bool ok, const std::string & what) {
    if (!ok) { ++bad; printf("FAIL %s\n", what.c_str()); }
}
static std::vector<int32_t> encode(const std::string & s, bool special = false) {
    std::vector<int32_t> ids(s.size() + 8);
    ids.resize(std::max(0, qz_tok_encode(tok, s.c_str(), 0, special, ids.data(), (int) ids.size())));
    return ids;
}
static bool allowed(qz_schema_run & r, int id) {
    const int32_t * m = r.mask();
    return !m || (uint32_t(m[id/32]) >> id%32 & 1);
}
// Whether the answer passes the masks and may end there.
static bool takes(qz_schema * s, const std::string & text, int flags = 0) {
    qz_schema_run r(s->impl, flags);
    for (int id : encode(text)) {
        if (!allowed(r, id)) return false;
        r.accept(id);
    }
    return allowed(r, eog[0]);
}
static qz_schema * compile(const char * text, std::string * why = nullptr) {
    char err[512];
    qz_schema * s = qz_schema_compile(set, text, err, sizeof err);
    if (why) *why = err;
    return s;
}

struct sample { const char * schema; std::vector<const char *> yes, no; };
static const sample SAMPLES[] = {
    { R"({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer","minimum":0}},"required":["name","age"]})",
      { R"({"name":"Ala","age":7})", R"({"name": "Zażółć \"gęślą\" 😀", "age": 0})", "{\n  \"name\": \"x\",\n  \"age\": 12\n}" },
      { R"({"name":"Ala"})", R"({"name":"Ala","age":"7"})", R"({"name":"Ala","age":-1})", R"({"name":"Ala","age":7,"x":1})",
        R"({"name":"Ala","age":7)", "Oto JSON: {}", R"(```json)", "" } },
    { R"({"$defs":{"N":{"type":"object","properties":{"v":{"type":"integer"},"next":{"anyOf":[{"$ref":"#/$defs/N"},{"type":"null"}]}},"required":["v","next"]}},"$ref":"#/$defs/N"})",
      { R"({"v":1,"next":{"v":2,"next":null}})" }, { R"({"v":1,"next":2})" } },
    { R"({"type":"array","items":{"enum":["a","b"],"type":"string"},"minItems":1,"maxItems":2})",
      { R"(["a"])", R"(["a", "b"])" }, { "[]", R"(["c"])", R"(["a","b","a"])" } },
    { R"({"type":"object"})", { "{}", R"({"a":{"b":[1,2.5,null,true]}})" }, { "[]", "1" } },
    { R"({"type":"array"})", { "[]", R"([1,"a",{}])" }, { "{}" } },
    { R"({"type":["string","null"]})", { "null", R"("x")" }, { "1" } },
    { R"({"type":"object","properties":{"a":{"type":"string"},"b":{"type":"string"}},"required":["b"]})",
      { R"({"b":"1"})", R"({"a":"1","b":"2"})" }, { R"({"a":"1"})" } },
    { R"({"type":"object","additionalProperties":{"type":"integer"}})", { R"({"x":1,"y":2})", "{}" }, { R"({"x":"1"})" } },
    { R"({"oneOf":[{"type":"object","properties":{"k":{"const":"a"},"n":{"type":"integer"}},"required":["k","n"]},{"type":"object","properties":{"k":{"const":"b"}},"required":["k"]}]})",
      { R"({"k":"a","n":1})", R"({"k":"b"})" }, { R"({"k":"a"})" } },
    { R"({"type":"object","patternProperties":{"^x_[a-z]+$":{"type":"integer"}},"additionalProperties":false,"minProperties":1})",
      { R"({"x_a":1})" }, { "{}", R"({"x_a":"1"})", R"({"y":1})" } },
    { R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"minProperties":2})",
      { R"({"a":1,"b":2})" }, { R"({"a":1})", R"({"a":1,"a":2})" } },
    { R"({"type":"string","pattern":"^[0-9]{4}-[0-9]{2}$"})", { R"("2026-12")" }, { R"("2026")" } },
};
static const char * REFUSED[] = {
    R"({"type":"object","properties":{"i":{"type":"integer"}},"additionalProperties":true})",
    R"({"type":"object","properties":{"i":{"type":"integer"}},"additionalProperties":{"type":"string"}})",
    R"({"type":"object","properties":{"i":{"type":"integer"}},"unevaluatedProperties":true})",
    "{", "[]", R"({"type":"objekt"})", R"({"not":{"type":"string"}})",
    R"({"type":"object","properties":{"a":{"type":"array","items":{"type":"integer"},"uniqueItems":true}}})",
    R"({"type":"object","properties":{"a":{"$ref":"#/$defs/X","minLength":3}},"$defs":{"X":{"type":"string"}}})",
    R"({"type":"object","anyOf":[{"required":["a"]}]})", R"({"required":["a"]})", R"({"minimum":3})",
    R"({"type":"object","properties":{},"required":["a"]})", R"({"type":"number","multipleOf":0.5})",
    R"({"oneOf":[{"type":"integer"},{"type":"number"}]})", R"({"type":"string","enum":[1]})",
    R"({"type":"string","pattern":"a+","maxLength":3})", R"({"$ref":"https://example.com/x.json"})",
    R"({"allOf":[{"type":"object","properties":{"a":{"type":"string"}}},{"type":"object","properties":{"b":{"type":"string"}}}]})",    R"({"type":"string","format":"date","pattern":"^2.*$"})",
    R"({"type":"object","properties":{"abc":{"type":"integer"}},"propertyNames":{"maxLength":2}})",
    R"({"type":"object","properties":{"a":{"type":"integer"}},"patternProperties":{"^a.*$":{"type":"string"}}})",
    R"({"type":"object","patternProperties":{"^a.*$":{"type":"integer"},"^.*b$":{"type":"string"}}})",
    R"({"type":"object","additionalProperties":{"type":"integer"},"minProperties":2})",
};

int main(int argc, char ** argv) {
    if (argc < 2 || !(tok = qz_tok_open(argv[1]))) { fprintf(stderr, "usage: schema_test model.gguf\n"); return 2; }
    char piece[512];
    eog.resize(64);
    eog.resize(qz_tok_eog(tok, eog.data(), 64));
    VOCAB = argc > 2 ? atoi(argv[2]) : 262144;
    open_id = encode("[THINK]", true).at(0);
    close_id = encode("[/THINK]", true).at(0);
    tool_id = encode("[TOOL_CALLS]", true).at(0);
    using clock = std::chrono::steady_clock;
    auto ms = [](clock::time_point a) { return std::chrono::duration<double, std::milli>(clock::now() - a).count(); };
    auto t = clock::now();
    set = qz_schema_open(tok, VOCAB, eog.data(), (int) eog.size(), open_id, close_id, tool_id, -1, -1);
    if (!set) return 2;
    printf("vocabulary %.0f ms, ids %d %d %d, eog %d\n", ms(t), open_id, close_id, tool_id, eog[0]);

    for (const auto & x : SAMPLES) {
        std::string why;
        t = clock::now();
        qz_schema * s = compile(x.schema, &why);
        const double first = ms(t);
        t = clock::now();
        qz_schema * again = compile(x.schema);
        printf("compile %.0f ms, again %.1f ms  %.60s\n", first, ms(t), x.schema);
        expect(s && again, std::string("compile: ") + x.schema + ": " + why);
        if (!s || !again) continue;
        for (auto y : x.yes) expect(takes(s, y), std::string("should take ") + y);
        for (auto n : x.no) expect(!takes(s, n), std::string("should not take ") + n);
        qz_schema_free(s);
        qz_schema_free(again);
    }
    for (const char * x : REFUSED) for (int twice = 0; twice < 2; ++twice) {
        std::string why;
        qz_schema * s = compile(x, &why);
        expect(!s && !why.empty(), std::string("should refuse ") + x);
        if (!twice) printf("refused: %s\n", why.c_str());
        qz_schema_free(s);
    }

    // The phases around the answer.
    qz_schema * s = compile(R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})");
    const int brace = encode("{").at(0), word = encode("Ala").at(0);
    {
        qz_schema_run r(s->impl, QZ_SCHEMA_THINK);
        expect(allowed(r, open_id) && allowed(r, brace) && !allowed(r, word) && !allowed(r, tool_id) && !allowed(r, eog[0]), "start");
        r.accept(open_id);
        const auto serial = r.serial();
        expect(allowed(r, word) && allowed(r, close_id) && !allowed(r, eog[0]) && !allowed(r, tool_id), "thinking");
        r.accept(word);
        expect(r.serial() == serial, "one mask for the whole thinking");
        r.accept(close_id);
        expect(allowed(r, brace) && !allowed(r, word) && !allowed(r, open_id) && !allowed(r, tool_id), "after the thinking");
        for (int id : encode("{\"a\":1}")) r.accept(id);
        expect(allowed(r, eog[0]) && !allowed(r, word) && !allowed(r, open_id), "complete");
        r.accept(eog[0]);
        expect(allowed(r, eog[0]) && !allowed(r, word), "ended");
    }
    {
        qz_schema_run r(s->impl, QZ_SCHEMA_IN_THINK | QZ_SCHEMA_TOOLS);
        expect(allowed(r, word) && !allowed(r, tool_id), "open thinking");
        r.accept(close_id);
        expect(allowed(r, tool_id) && allowed(r, brace), "tools: call or answer");
        qz_schema_run q(s->impl, QZ_SCHEMA_TOOLS);
        q.accept(brace);
        expect(!allowed(q, tool_id), "no call inside the answer");
        r.accept(tool_id);
        expect(!r.mask(), "a call is free text");
    }
    {   // endless blanks
        qz_schema_run r(s->impl, 0);
        r.accept(brace);
        const int blank = encode(" ").at(0);
        int n = 0;
        while (n < 1000 && allowed(r, blank)) { r.accept(blank); ++n; }
        expect(n > 0 && n <= 32, "blanks: " + std::to_string(n));
    }
    for (const char * x : {R"({"type":"string"})", R"({"type":"string","minLength":2,"maxLength":5})", R"({"type":"string","pattern":"^.+$"})"}) {
        qz_schema * j = compile(x);   // no raw control character inside a string
        qz_schema_run r(j->impl, 0);
        r.accept(encode("\"").at(0));
        for (int i = 0; i < VOCAB; ++i) if (allowed(r, i))
            for (int n = qz_tok_piece(tok, i, piece, sizeof piece, 0); n-- > 0 && piece[0] != '"';)
                if ((unsigned char) piece[n] < 32 && !memchr(piece, '"', n)) {
                    expect(false, std::string("control character in ") + x + ", token " + std::to_string(i));
                    n = 0;
                }
        qz_schema_free(j);
    }
    // No chat marker inside a string value.
    {
        qz_schema * j = compile(R"({"type":"string"})");
        qz_schema_run r(j->impl, 0);
        r.accept(encode("\"").at(0));
        int leaks = 0;
        for (int i = 0; i < VOCAB; ++i) if (allowed(r, i) && !qz_tok_piece(tok, i, piece, sizeof piece, 0)) ++leaks;
        for (const char * m : {"[INST]", "[/INST]", "[TOOL_CALLS]", "[ARGS]", "[THINK]"}) leaks += allowed(r, encode(m, true).at(0));
        expect(!leaks, "control tokens inside a string: " + std::to_string(leaks));
        // What one token costs, over a long string.
        std::string text;
        while (text.size() < 20000) text += "Zdanie z liczbą 12 i \\\"cudzysłowem\\\". ";
        const auto ids = encode(text);
        double worst = 0, sum = 0;
        for (int id : ids) {
            t = clock::now();
            expect(allowed(r, id), "long string");
            r.accept(id);
            const double d = ms(t);
            sum += d; worst = std::max(worst, d);
        }
        printf("mask + accept: %.1f us mean, %.1f us worst, %zu tokens\n", 1000*sum/ids.size(), 1000*worst, ids.size());
        qz_schema_free(j);
    }
    qz_schema_free(s);
    qz_schema_close(set);
    printf(bad ? "%d FAILED\n" : "schema PASS\n", bad);
    return bad != 0;
}
