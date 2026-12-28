// C ABI of the engine, called by the Python server through ctypes.
#pragma once
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qz_ctx qz_ctx;

typedef struct qz_stats {
    double prefill_ms, decode_ms;   // prefill counts every forced cycle, boundary included
    int n_prompt, n_gen;            // prompt tokens, emitted tokens
    // decode_tok counts the accepted tokens, overshoot included
    int prefill_cycles, decode_cycles, decode_tok;
    int stop;                       // 0 max_new / arena, 1 stop id, 2 abort, 3 callback (client
                                    // gone), -1 error; 4 (a drafter switch) stays inside the
                                    // engine, where generate goes on
    int n_cached;                   // prompt tokens from the prefix cache
    int dspine;                     // speculative mode: Mistral5 and Qwen4 1=MTP, Qwen4 2=DFlash2 serial
    int wide_cycles;                // DSpine rounds with the 12-row verify
    int n_switch;                   // MTP <-> DFlash2 switches during decode (Qwen4 switch mode)
    double sw_mtp_ms, sw_df_ms, sw_catch_ms;   // decode ms in each drafter, and the switch catch-up
    int req_id;                     // the request's scheduler id: the #N of the log lines
} qz_stats;

typedef bool (*qz_emit_cb)(void * user, const int32_t * toks, int n);

// slot_t: Qwen MTP rows per round, 3, 4 or 0 for adaptive; adapt_slack: the adaptive depth
// slack (the server passes 0 and 1). Other models ignore both.
qz_ctx * qz_create(const char * model, int max_ctx, int slot_t, int adapt_slack);
// Use the registered context default, as when the server omits --max-ctx.
qz_ctx * qz_create_default(const char * model, int slot_t, int adapt_slack);
int      qz_max_ctx(const qz_ctx * c);
// Qwen4 DFlash2 GGUF validation on the CPU. Returns 0 on success, -1 on error.
int      qz_qwen4_drafter_preflight(const char * model, const char * drafter);

// qz_generate, qz_generate_s and qz_generate_mm, the same in every arch:
//  - *out is written when it is non-null, on every return: n_prompt always, stop always,
//    the other fields as far as the call got (0 otherwise).
//  - rc is -1 exactly when stop is -1, a failure. rc is 0 for stop 0 (max_new or the
//    arena), 1 (a stop id), 2 (qz_abort) and 3 (cb returned false).
//  - the argument checks come first, in this order, the same in every arch and before any
//    cache or engine state is touched (no cache drop, no reset): prompt null or
//    n_prompt < 1; n_images < 0, or images null with n_images > 0; max_new < 0; a sampling
//    chain the engine cannot run; n_prompt + max_new beyond the context (the rule of
//    qz_max_ctx). Each prints one stderr line, "<arch>: <what>", and returns -1.
//  - the image checks that need the image cache come after those, also without touching a
//    cache or the engine state: a prompt that ends in an image row, an id that is not
//    cached, a run that does not match its image, a count that does not match the runs.
//    Each prints its stderr line and returns -1.
int      qz_generate(qz_ctx * c, const int32_t * prompt, int n_prompt, int max_new,
                     const int32_t * stop, int n_stop, qz_emit_cb cb, void * user, qz_stats * out);
// any thread: ends the request running on the engine thread with stop 2, at its next
// check (a decode round, a prefill chunk, a drafter switch), and drops every queued one
// (they finish with stop 2, rc 0). The flag is cleared when the next request
// starts (under the scheduler's lock), so one that lands after the call returned changes nothing.
void     qz_abort(qz_ctx * c);
// the prefix cache's owner tag of the next generate's snapshots: a session id, or null
// / empty to derive it from the prompt (its first two messages). It tells concurrent
// sessions apart when their prompts share the system prompt. The blocking calls take it
// from here; qz_req_c carries its own, per request.
void     qz_set_owner(qz_ctx * c, const char * owner);

typedef struct qz_sampling_c {
    float temp;
    int top_k;
    float top_p, min_p;
    int min_keep;
    uint32_t seed;
    int n_order;
    int order[8];
} qz_sampling_c;
int      qz_generate_s(qz_ctx * c, const int32_t * prompt, int n_prompt, int max_new,
                       const int32_t * stop, int n_stop, qz_emit_cb cb, void * user, qz_stats * out,
                       const qz_sampling_c * smp);

// what the loaded model is and what it supports
typedef struct qz_model_info {
    char arch[32];          // GGUF general.architecture
    char name[128];         // GGUF general.name ("" if absent)
    int n_vocab;
    int max_ctx;            // as qz_max_ctx
    int img_pad;            // image placeholder token, -1 when the arch takes no images
    int vision;             // 1: a projector is attached (qz_vision_attach)
    int dspine;             // loaded speculative mode, e.g. 1 for Mistral5 or Qwen4 MTP
    int img_cache;          // images the encoded-image cache holds: the most a request can carry
} qz_model_info;
int      qz_model_info_get(const qz_ctx * c, qz_model_info * out);   // 0 ok

// images (projector GGUF: qwen3vl_merger for qwen35 and qwen4, inkling2v, pixtral for mistral5)
int      qz_vision_attach(qz_ctx * c, const char * mmproj);   // 0 ok
// encodes an image (jpg / png / bmp / gif) into the LRU cache (QZ_IMG_CACHE entries,
// default 128: qz_model_info.img_cache) and returns
// its id, or -1. nx * ny is the number of img_pad tokens the prompt needs.
int      qz_image_add(qz_ctx * c, const void * bytes, size_t n, int * nx, int * ny);
double   qz_image_last_ms(const qz_ctx * c);                  // last encode, 0 on a hit
// like qz_generate_s, but the k-th run of img_pad tokens takes images[k]
int      qz_generate_mm(qz_ctx * c, const int32_t * prompt, int n_prompt, const int * images, int n_images,
                        int max_new, const int32_t * stop, int n_stop, qz_emit_cb cb, void * user, qz_stats * out,
                        const qz_sampling_c * smp);

// structured output: the answer is held to a JSON schema, token by token.
// qz_schema_open takes the tokenizer (qz_tok_open) with the end-of-answer ids and the ids
// for thinking, tool calls and optional message/text headers (-1 if absent).
// The returned vocabulary is kept as long
// as the model. qz_schema_compile takes a schema and returns null with the reason in err
// when any part of it could not be enforced. A request that carries the result keeps its
// own reference, so qz_schema_free may follow qz_submit_schema. Any thread.
typedef struct qz_schema qz_schema;
void *   qz_schema_open(void * tok, int n_vocab, const int32_t * stop, int n_stop,
                        int think_open, int think_close, int tool_call, int message, int text);
void     qz_schema_close(void * set);
qz_schema * qz_schema_compile(void * set, const char * json_schema, char * err, int err_len);
void     qz_schema_free(qz_schema * s);
int      qz_schema_supported(const qz_ctx * c);   // 1: this model's engine applies schemas
enum {
    QZ_SCHEMA_THINK = 1,       // the model may open its thinking: free text, the schema follows
    QZ_SCHEMA_IN_THINK = 2,    // the prompt left the thinking open
    QZ_SCHEMA_TOOLS = 4        // a tool call may take the answer's place
};

// queued generate (docs/concurrent-serving.md). The engine keeps one thread per
// ctx and runs the requests one at a time, to completion; the blocking calls above are
// submit + wait on this. The emit callback runs on the engine thread, so it must not
// assume the thread that submitted (ctypes takes the GIL for it, as for any callback).
typedef struct qz_req_c {
    const int32_t * prompt; int n_prompt;
    const int * images; int n_images;    // ids from qz_image_add, as in qz_generate_mm
    int max_new;
    const int32_t * stop; int n_stop;
    const qz_sampling_c * smp;          // null: greedy
    const char * owner;                 // as qz_set_owner: null / empty derives it from the prompt
    qz_emit_cb cb; void * user;
} qz_req_c;
// everything is copied at submit: the caller's arrays can go away. Returns the request
// id (> 0), or -1 when the ctx is being destroyed. The argument checks of qz_generate
// run inside the generate on the engine thread; qz_wait reports their failure exactly
// as the direct call would have.
int      qz_submit(qz_ctx * c, const qz_req_c * r);
// Optional clean cut inside a callback round. Keep a zero-initialized int alive
// through qz_wait. Just before returning false, the callback can set it to the
// number of tokens it kept from THIS round (1..n). Supporting engines can then
// save a continuation at that boundary. Zero retains the usual callback stop.
int      qz_submit_with_cut(qz_ctx * c, const qz_req_c * r, const int * keep);
// Keep qz_req_c and the existing submit ABI unchanged. keep may be null or
// follow qz_submit_with_cut. Returns -1 for a missing or unsupported schema.
int      qz_submit_schema(qz_ctx * c, const qz_req_c * r, const qz_schema * schema,
                          int schema_flags, const int * keep);
// blocks until the request is done: the generate's rc, *out as generate filled it. Each
// id is waited once; an unknown or already-waited one returns -1 with stop -1.
int      qz_wait(qz_ctx * c, int id, qz_stats * out);
// ends one request: a queued one is dropped (stop 2, rc 0), the running one is aborted as
// qz_abort aborts its call. An id that already ended changes nothing.
void     qz_abort_id(qz_ctx * c, int id);

// the scheduler's depth for the server's /stats (the accessor behind `queued`): the
// requests waiting in the queue, and the requests running (the solo one, the batch's
// members, and the members the batch driver still reads after its leave). Counted under
// the scheduler's lock; callable any time, it never waits for the engine thread.
// A null pointer: that field is not wanted. 0 ok, -1 no ctx (both fields then 0).
int      qz_sched_stats(qz_ctx * c, int * queued, int * running);
// the real KV residency for the server's /stats: KV rows (tokens) the engine physically
// holds right now, and the context ceiling (as qz_max_ctx). With the page pool on the
// number is the pool's physical pages under a reference, each counted once: the live
// table, the batch slots' pages, and the sequences parked in VRAM. The window maps rows
// ahead of the decode, so the number reads larger than the running sequences while one
// runs. With the pool off the arena's committed rows stand in. A null pointer: that
// field is not wanted. 0 ok, -1 no ctx (both fields then 0).
int      qz_kv_stats(qz_ctx * c, int * resident_tokens, int * total_ctx_tokens);

void     qz_destroy(qz_ctx * c);

#ifdef __cplusplus
}
#endif
