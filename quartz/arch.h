// The model behind the C API. qz_ctx is one loaded model of one architecture, and
// each arch derives from it and registers a create function in capi.cpp.
#pragma once

#include "capi.h"
#include "core/sched.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

struct qz_create_opts {
    int max_ctx = 0;       // prompt + generated tokens
    int slot_t = 0;        // decode rows per cycle, arch-specific, 0 means adaptive
    int adapt_slack = 0;
};

struct qz_ctx {
    // the server's session id (x-session-id) for the next generate: when set, the
    // prefix cache's owner tags come from it instead of the prompt (0c)
    std::string owner_req;      // written by the engine thread only (from the request)
    // qz_set_owner's value for the old calls (qz_generate*), copied into each request at
    // submit: the caller's thread never touches owner_req, which the engine thread reads
    std::mutex owner_mu;
    std::string owner_next;
    // the scheduler's stop request for the running solo request: a batchable request
    // reached the head of the queue (the two then decode as a batch) or exclusive work
    // (an image encode) is queued. The arch reads it where it reads the abort flag and
    // ends the generate cleanly with stop 5; the core resumes it as a continuation.
    // Cleared under the scheduler's mutex when the next request starts, like the abort flag.
    std::atomic<int> yield_flag{0};
    // set by the batch driver while a request enters a running batch (core/batch.h): one
    // round of the running streams, false when none runs. An arch whose prefill runs in
    // pieces calls it between them, so the batch decodes during a joiner's prefill
    // (engine thread only)
    std::function<bool()> batch_tick;
    // the request entering a running batch: its own abort (qz_abort_id only sets the
    // flag for a batch member), which its prefill checks (engine thread only)
    const std::atomic<int> * enter_abort = nullptr;
    int req_slice = 0;         // the running request's slice count (engine thread only)
    int req_id = 0;             // the running request's id (engine thread only)
    int req_emitted = 0;        // tokens its earlier slices emitted (the continuation's tail; engine thread only)
    // the running request's schema (null: free text), for an arch with supports_schema
    // (engine thread only)
    std::shared_ptr<const qz_schema_impl> req_schema;
    int req_schema_flags = 0;
    // the engine's request queue (docs/concurrent-serving.md): one engine thread
    // per ctx, one request at a time, to completion. qz_destroy joins the thread.
    qz_sched sched;
    qz_ctx() {
        // the scheduler runs the arch's generate on the engine thread. owner_req and the
        // abort flag are ctx-wide, so they move onto the ctx here; each generate clears
        // the abort flag at its entry, as the direct call did.
        sched.generate = [this](qz_req & r) {
            owner_req = r.owner;
            req_slice = r.slice;
            req_id = r.id;
            req_emitted = (int) r.emitted.size();
            req_schema = r.schema;
            req_schema_flags = r.schema_flags;
            const qz_sampling_c * sampling = r.greedy ? nullptr : &r.smp;
#ifdef QZ_XGRAMMAR
            // A masked greedy request also needs logits, even on engines
            // that normally take a fused device argmax.
            qz_sampling_c greedy{};
            if (r.schema && !sampling) {
                greedy.temp = greedy.top_p = 1.f;
                greedy.top_k = greedy.n_order = 1;
                greedy.order[0] = 2;
                sampling = &greedy;
            }
#endif
            int rc;
            try {
                rc = generate(r.prompt.empty() ? nullptr : r.prompt.data(), r.n_prompt,
                            r.images.empty() ? nullptr : r.images.data(), r.n_images,
                            r.max_new, r.stop.empty() ? nullptr : r.stop.data(), r.n_stop,
                            r.cb, r.user, &r.st, sampling);
            } catch (const qz_schema_error & ex) {
                fprintf(stderr, "quartz: schema: %s\n", ex.what());
                r.st.stop = rc = -1;
            }
            req_schema.reset();
            return rc;
        };
        sched.abort_ctx = [this] { abort(); };
        sched.clear_abort = [this] { clear_abort(); };
        sched.yield_ctx = [this] { yield_flag = 1; };
        sched.clear_yield_ctx = [this] { yield_flag = 0; };
        sched.can_yield_ctx = [this] { return supports_yield(); };
        sched.keyed_ctx = [this] { return keyed_sampling(); };
        // the arch's batched decode behind the scheduler
        sched.max_batch_ctx = [this] { return max_batch(); };
        sched.batchable_ctx = [this](const qz_req & r) { return batchable(r); };
        sched.decode_batch_ctx = [this](qz_req * const * rs, int n) { decode_batch(rs, n); };
    }
    virtual ~qz_ctx() { sched.stop(); }   // backstop: qz_destroy stops and joins first
    virtual void info(qz_model_info * out) const = 0;
    virtual int  max_ctx() const = 0;
    // images holds ids from image_add, and the k-th placeholder run takes images[k].
    // A null smp means greedy sampling.
    virtual int  generate(const int32_t * prompt, int n_prompt, const int * images, int n_images,
                          int max_new, const int32_t * stop, int n_stop, qz_emit_cb cb, void * user,
                          qz_stats * out, const qz_sampling_c * smp) = 0;
    virtual void abort() = 0;         // any thread: ends the generate in progress
    virtual void clear_abort() = 0;   // the scheduler's, when a request starts (not at generate entry)
    // whether this arch ends a generate on the yield flag (stop 5): a solo request then
    // stops for a joiner or an encode. False: every request runs to completion, and a
    // batch forms only from queued requests.
    virtual bool supports_yield() const { return false; }
    // whether a sampled token depends only on the seed and its position (core/sampler.h's
    // keyed sampling): a resumed request then keeps its seed (else each slice gets a new one)
    virtual bool keyed_sampling() const { return false; }
    // whether generate holds the answer to req_schema (core/schema.h)
    virtual bool supports_schema() const { return false; }
    // batched decode: how many requests decode together, and which requests may be in a
    // batch. max_batch() > 1 is what enables batching at all; batchable() is the whole
    // rule. decode_batch runs one batch (core/batch.h, a step loop) of n in
    // [2, max_batch()] requests: it enters each (restoring or prefilling it), decodes them
    // together, takes queued batchable requests between rounds while slots are free
    // (their prefill in pieces with rounds between, batch_tick), runs exclusive work
    // between rounds (sched.run_fns), emits per stream through its callback (the solo
    // semantics: max_new, stop ids, a refused callback), honours per-request aborts
    // (stop 2 for that stream only), and fills each request's st and rc as its generate
    // does.
    virtual int  max_batch() const { return 1; }
    virtual bool batchable(const qz_req &) const { return false; }
    virtual void decode_batch(qz_req * const *, int) {}
    virtual int    vision_attach(const char *) { return -1; }
    virtual int    image_add(const void *, size_t, int *, int *) { return -1; }
    // a cached image, without waiting for the running request; -1 when it has to be encoded
    virtual int    image_find(const void *, size_t, int *, int *) { return -1; }
    // the encoder uses no card: qz_image_add then runs beside a generate, on its caller's thread
    virtual bool   images_on_cpu() const { return false; }
    virtual double image_last_ms() const { return 0.0; }
    // KV residency for the server's /stats (qz_kv_stats): the rows of KV the engine
    // physically holds right now, and the context ceiling. The archs with a sequence
    // store answer from the store's page pool; the base answers what a ctx without a
    // store can: 0 resident, its own max_ctx.
    virtual void kv_stats(int & resident_tokens, int & total_ctx_tokens) const {
        resident_tokens = 0;
        total_ctx_tokens = max_ctx();
    }
};

// arch entry points, nullptr on failure with a message printed
qz_ctx * qz_qwen35_create(const char * path, const qz_create_opts & o);
qz_ctx * qz_qwen4_create(const char * path, const qz_create_opts & o);
qz_ctx * qz_inkling2_create(const char * path, const qz_create_opts & o);
qz_ctx * qz_mistral5_create(const char * path, const qz_create_opts & o);
qz_ctx * qz_agnes_create(const char * path, const qz_create_opts & o);

struct qz_gguf;
bool qz_qwen4_check_drafter(const qz_gguf & target, const char * drafter);
