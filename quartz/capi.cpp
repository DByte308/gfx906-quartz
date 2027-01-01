// C API. qz_create picks the architecture from the GGUF, the rest forwards.
#include "arch.h"
#include "core/devices.h"
#include "core/env.h"
#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <string>

struct qz_arch_entry {
    const char * arch;   // GGUF general.architecture
    qz_ctx * (*create)(const char * path, const qz_create_opts & o);
    int default_ctx = 262144; // historical server default, zero delegates to the arch
};
static const qz_arch_entry qz_archs[] = {
    { "qwen35",        qz_qwen35_create },
    { "qwen4exp",      qz_qwen4_create },
    { "inkling2_loop", qz_inkling2_create },
    { "nemochonk",    qz_mistral5_create, 0 },
    { "agnes_pro",    qz_agnes_create, 0 },
};

static qz_ctx * create_model(const char * model, const int * max_ctx, int slot_t, int adapt_slack) {
    if (!model) return nullptr;
    std::string arch;
    {
        qz_gguf g;
        if (!g.open(model)) { fprintf(stderr, "quartz: cannot open %s\n", model); return nullptr; }
        arch = g.str("general.architecture");
        // Only Pixtral can split four ways. Reject other encoders before loading the weights.
        if (qz_env_str("QZ_MMPROJ") && qz_env_int("QZ_TP", 2) == 4 && arch != "nemochonk") {
            fprintf(stderr, "quartz: --mmproj with --tp 4 is supported only for NemoChonk (got %s)\n", arch.c_str());
            return nullptr;
        }
        const char * drafter = qz_env_str("QZ_DRAFTER");
        if (arch == "qwen4exp" && drafter && !qz_env_on("QZ_PLAIN") && qz_env_int("QZ_QWEN4_DFLASH2", 1) != 0) {
            if (!qz_qwen4_check_drafter(g, drafter)) return nullptr;
        }
    }
    if (qz_dev_select()) return nullptr;
    qz_create_opts o;
    o.slot_t = slot_t; o.adapt_slack = adapt_slack;
    for (const auto & a : qz_archs) if (arch == a.arch) {
        o.max_ctx = max_ctx ? *max_ctx : a.default_ctx;
        return a.create(model, o);
    }
    fprintf(stderr, "quartz: unsupported architecture '%s'; supported:", arch.c_str());
    for (const auto & a : qz_archs) fprintf(stderr, " %s", a.arch);
    fprintf(stderr, "\n");
    return nullptr;
}

extern "C" {

qz_ctx * qz_create(const char * model, int max_ctx, int slot_t, int adapt_slack) {
    return create_model(model, &max_ctx, slot_t, adapt_slack);
}

qz_ctx * qz_create_default(const char * model, int slot_t, int adapt_slack) {
    return create_model(model, nullptr, slot_t, adapt_slack);
}

int qz_max_ctx(const qz_ctx * c) { return c ? c->max_ctx() : 0; }

// a call with no model behind it: *out as capi.h promises, stop -1
static int qz_no_ctx(qz_stats * out, int n_prompt) {
    if (out) {
        memset(out, 0, sizeof(*out));
        out->n_prompt = n_prompt;
        out->stop = -1;
    }
    return -1;
}

int qz_model_info_get(const qz_ctx * c, qz_model_info * out) {
    if (!c || !out) return -1;
    memset(out, 0, sizeof(*out));
    out->img_pad = -1;
    out->img_cache = qz_img_cache_cap();
    c->info(out);
    return 0;
}

// the queued generate: submit + wait, the owner as qz_set_owner left it (the direct
// calls' contract). *out and rc are what the generate itself produced.
static int qz_gen_c(qz_ctx * c, const int32_t * prompt, int n_prompt, const int * images, int n_images,
                    int max_new, const int32_t * stop, int n_stop, qz_emit_cb cb, void * user,
                    qz_stats * out, const qz_sampling_c * smp) {
    if (!c) return qz_no_ctx(out, n_prompt);
    qz_req_c r;
    memset(&r, 0, sizeof r);
    r.prompt = prompt; r.n_prompt = n_prompt;
    r.images = images; r.n_images = n_images;
    r.max_new = max_new;
    r.stop = stop; r.n_stop = n_stop;
    r.smp = smp;
    std::string owner;
    { std::lock_guard<std::mutex> lk(c->owner_mu); owner = c->owner_next; }
    r.owner = owner.c_str();   // copied at submit
    r.cb = cb; r.user = user;
    const int id = c->sched.submit(r);
    return id > 0 ? c->sched.wait(id, out) : qz_no_ctx(out, n_prompt);
}

int qz_generate(qz_ctx * c, const int32_t * prompt, int n_prompt, int max_new,
                const int32_t * stop, int n_stop, qz_emit_cb cb, void * user, qz_stats * out) {
    return qz_gen_c(c, prompt, n_prompt, nullptr, 0, max_new, stop, n_stop, cb, user, out, nullptr);
}

int qz_generate_s(qz_ctx * c, const int32_t * prompt, int n_prompt, int max_new,
                  const int32_t * stop, int n_stop, qz_emit_cb cb, void * user, qz_stats * out,
                  const qz_sampling_c * smp) {
    return qz_gen_c(c, prompt, n_prompt, nullptr, 0, max_new, stop, n_stop, cb, user, out, smp);
}

int qz_generate_mm(qz_ctx * c, const int32_t * prompt, int n_prompt, const int * images, int n_images,
                   int max_new, const int32_t * stop, int n_stop, qz_emit_cb cb, void * user, qz_stats * out,
                   const qz_sampling_c * smp) {
    return qz_gen_c(c, prompt, n_prompt, images, n_images, max_new, stop, n_stop, cb, user, out, smp);
}

int qz_submit(qz_ctx * c, const qz_req_c * r) {
    return c && r ? c->sched.submit(*r) : -1;
}

int qz_submit_with_cut(qz_ctx * c, const qz_req_c * r, const int * keep) {
    return c && r ? c->sched.submit(*r, keep) : -1;
}

int qz_wait(qz_ctx * c, int id, qz_stats * out) {
    return c ? c->sched.wait(id, out) : -1;
}

int qz_schema_supported(const qz_ctx * c) { return c && c->supports_schema(); }

int qz_submit_schema(qz_ctx * c, const qz_req_c * r, const qz_schema * schema,
                     int flags, const int * keep) {
    if (!c || !r || !schema || !c->supports_schema()) return -1;
    qz_model_info info{};
    if (qz_model_info_get(c, &info) || info.n_vocab != schema->n_vocab) return -1;
    return c->sched.submit(*r, keep, schema, flags);
}

#ifndef QZ_XGRAMMAR
void * qz_schema_open(void *, int, const int32_t *, int, int, int, int, int, int) { return nullptr; }
void qz_schema_close(void *) {}
void qz_schema_free(qz_schema *) {}
qz_schema * qz_schema_compile(void *, const char *, char * err, int n) {
    if (err && n > 0) snprintf(err, n, "built without XGRAMMAR=1");
    return nullptr;
}
#endif

void qz_abort_id(qz_ctx * c, int id) { if (c) c->sched.abort_id(id); }

// the scheduler's depth (capi.h): its own count under its lock, never an estimate. It
// takes no engine thread: the queue's state only changes under mu, so the numbers are
// the queue's at that instant, safe beside a running generate.
int qz_sched_stats(qz_ctx * c, int * queued, int * running) {
    if (!c) {
        if (queued) *queued = 0;
        if (running) *running = 0;
        return -1;
    }
    c->sched.depth(queued, running);
    return 0;
}

// the real KV residency (capi.h): the arch answers from its sequence store (arch.h
// kv_stats); a ctx without one reports 0 resident and its own ceiling. The store's
// counters are atomics the engine thread writes as the pool moves pages, so this reads
// beside a running generate without pausing it.
int qz_kv_stats(qz_ctx * c, int * resident_tokens, int * total_ctx_tokens) {
    if (!c) {
        if (resident_tokens) *resident_tokens = 0;
        if (total_ctx_tokens) *total_ctx_tokens = 0;
        return -1;
    }
    int res = 0, tot = 0;
    c->kv_stats(res, tot);
    if (resident_tokens) *resident_tokens = res;
    if (total_ctx_tokens) *total_ctx_tokens = tot;
    return 0;
}

// the image calls touch the GPU: they run where the requests run, never next to one
// (images_on_cpu: an encoder that does not)
int qz_vision_attach(qz_ctx * c, const char * mmproj) {
    if (!c || !mmproj) return -1;
    int rc = -1;
    c->sched.exclusive([&] { rc = c->vision_attach(mmproj); });
    return rc;
}

int qz_image_add(qz_ctx * c, const void * bytes, size_t n, int * nx, int * ny) {
    if (!c || !bytes || !n) return -1;
    int rc = -1;
    if (c->images_on_cpu()) return c->image_add(bytes, n, nx, ny);
    if ((rc = c->image_find(bytes, n, nx, ny)) >= 0) return rc;
    c->sched.exclusive([&] { rc = c->image_add(bytes, n, nx, ny); });
    return rc;
}

double qz_image_last_ms(const qz_ctx * c) { return c ? c->image_last_ms() : 0.0; }

void qz_abort(qz_ctx * c) { if (c) c->sched.abort_all(); }

void qz_set_owner(qz_ctx * c, const char * owner) {
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->owner_mu);
    c->owner_next = owner ? owner : "";
}

void qz_destroy(qz_ctx * c) {
    if (!c) return;
    c->sched.stop();   // the engine thread joins before the arch frees anything
    delete c;
}

}
