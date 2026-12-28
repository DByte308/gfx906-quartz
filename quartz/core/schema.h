// Structured output: a JSON schema compiled against the model's vocabulary, and one
// request's walk through it. The arch asks for the mask of allowed ids before a pick
// and reports the id it picked. XGrammar stays behind schema.cpp.
#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

struct qz_schema_impl;   // a compiled schema with its vocabulary, shared by its requests

// The request cannot go on (no id is allowed). It ends alone: the engine stays usable.
struct qz_schema_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// what the C API hands out
struct qz_schema { std::shared_ptr<const qz_schema_impl> impl; int n_vocab; };

class qz_schema_run {
  public:
    qz_schema_run(std::shared_ptr<const qz_schema_impl> schema, int flags);   // QZ_SCHEMA_* flags
    ~qz_schema_run();
    qz_schema_run(const qz_schema_run &) = delete;
    qz_schema_run & operator=(const qz_schema_run &) = delete;

    // One bit per id, id i in word i/32 at bit i%32. Null: every id is allowed. The words
    // hold until the next accept. serial names their content, for the copy on the cards.
#ifdef QZ_XGRAMMAR
    int mask_words() const;
    const int32_t * mask();
    uint64_t serial() const { return serial_; }

    // The next token of the answer, in order. Drafts that were not taken never come here.
    void accept(int32_t id);
#else
    const int32_t * mask() const { return nullptr; }
    uint64_t serial() const { return 0; }
    void accept(int32_t) {}
#endif

  private:
    enum class phase { start, think, message, kind, answer, free };
    struct state;
    std::shared_ptr<const qz_schema_impl> schema;
    std::unique_ptr<state> st;
    phase at;
    int flags;
    bool begun = false;    // the grammar has taken a token
    bool ready = false;    // the mask is of the current state
    uint64_t serial_ = 1;
};
