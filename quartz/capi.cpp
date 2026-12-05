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
};
static const qz_arch_entry qz_archs[] = {
    { "qwen35",        qz_qwen35_create },
    { "qwen4exp",      qz_qwen4_create },
    { "inkling2_loop", qz_inkling2_create },
};

extern "C" {

qz_ctx * qz_create(const char * model, int max_ctx, int slot_t, int adapt_slack) {
    if (!model) return nullptr;
    std::string arch;
    {
        qz_gguf g;
        if (!g.open(model)) { fprintf(stderr, "quartz: cannot open %s\n", model); return nullptr; }
        arch = g.str("general.architecture");
        const char * drafter = qz_env_str("QZ_DRAFTER");
        if (arch == "qwen4exp" && drafter) {
            if (!qz_qwen4_check_drafter(g, drafter)) return nullptr;
            const bool fused = !qz_env_on("QZ_PLAIN") &&
                (qz_env_on("QZ_QWEN4_DFLASH2_FUSED") || qz_env_str("QZ_QWEN4_DFLASH2_T"));
            if (!qz_env_on("QZ_QWEN4_DFLASH2_CONTEXT") && !qz_env_on("QZ_QWEN4_DFLASH2_SERIAL") && !fused) {
                fprintf(stderr, "qwen4 dflash2: set QZ_QWEN4_DFLASH2_SERIAL=1 or QZ_QWEN4_DFLASH2_FUSED=1 for experimental greedy decode.\n");
                return nullptr;
            }
        }
    }
    if (qz_dev_select()) return nullptr;
    qz_create_opts o;
    o.max_ctx = max_ctx; o.slot_t = slot_t; o.adapt_slack = adapt_slack;
    for (const auto & a : qz_archs)
        if (arch == a.arch) return a.create(model, o);
    fprintf(stderr, "quartz: unsupported architecture '%s'; supported:", arch.c_str());
    for (const auto & a : qz_archs) fprintf(stderr, " %s", a.arch);
    fprintf(stderr, "\n");
    return nullptr;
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

int qz_wait(qz_ctx * c, int id, qz_stats * out) {
    return c ? c->sched.wait(id, out) : -1;
}

void qz_abort_id(qz_ctx * c, int id) { if (c) c->sched.abort_id(id); }

// the image calls touch the GPU: they run where the requests run, never next to one
int qz_vision_attach(qz_ctx * c, const char * mmproj) {
    if (!c || !mmproj) return -1;
    int rc = -1;
    c->sched.exclusive([&] { rc = c->vision_attach(mmproj); });
    return rc;
}

int qz_image_add(qz_ctx * c, const void * bytes, size_t n, int * nx, int * ny) {
    if (!c || !bytes || !n) return -1;
    int rc = -1;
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
