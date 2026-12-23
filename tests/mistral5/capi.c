/* TP2 C ABI gate. Build after make lib:
   cc -std=c11 -O2 -Iquartz tests/mistral5/capi.c -Lbuild/bin -Wl,-rpath,$PWD/build/bin -lquartz -o build/m5_capi
   build/m5_capi model.gguf [--contract] [prompt.i32 expected.txt] ...
   expected.txt contains the space-separated target IDs from r1_run --greedy.
   For the chunk gate give one pair, set QZ_M5_TAP to a fresh directory
   and compare with a second run setting QZ_M5_CHUNK=7. */
#define _POSIX_C_SOURCE 200809L
#include "capi.h"
#ifdef NDEBUG
#error "This test requires assertions"
#endif
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { CTX = 65536 };
typedef struct { int32_t ids[64]; int n; bool refuse; } capture;

static bool emit(void * user, const int32_t * ids, int n) {
    capture * r = user;
    assert(n == 1 && r->n < 64);
    r->ids[r->n++] = ids[0];
    return !r->refuse;
}

static void greedy(qz_ctx * c, const char * path, const char * expected) {
    int32_t prompt[64], want[64];
    FILE * f = fopen(path, "rb");
    assert(f);
    int n = (int) fread(prompt, sizeof(*prompt), 64, f);
    assert(n > 0 && feof(f));
    fclose(f);
    f = fopen(expected, "r");
    assert(f);
    int m = 0;
    while (m < 64 && fscanf(f, "%d", &want[m]) == 1) ++m;
    assert(m > 0 && feof(f));
    fclose(f);
    qz_stats s;
    capture got = {0};
    int rc = qz_generate(c, prompt, n, m, NULL, 0, emit, &got, &s);
    assert(rc == 0 && s.stop == 0 && s.n_prompt == n && s.n_gen == m && got.n == m);
    assert(s.decode_cycles == m - 1 && s.decode_tok == m && !s.n_cached && !s.dspine);
    const char * size = getenv("QZ_M5_CHUNK");
    int chunk = size && strcmp(size, "auto") ? atoi(size) : 2048;
    assert(s.prefill_cycles == (n + chunk - 1) / chunk);
    for (int i = 0; i < m; ++i) {
        if (got.ids[i] != want[i]) fprintf(stderr, "%s row %d got %d expected %d\n", path, i, got.ids[i], want[i]);
        assert(got.ids[i] == want[i]);
    }
    printf("PASS %s %d/%d IDs, %d chunks, %.3f ms prefill, %.3f ms decode\n",
           path, m, m, s.prefill_cycles, s.prefill_ms, s.decode_ms);
}

// Overlap bad arguments to check precedence and the single diagnostic.
static void invalid(qz_ctx * c, const char * why, const int32_t * p, int n, const int * im, int ni,
                    int max, const qz_sampling_c * smp, int ns) {
    FILE * log = tmpfile();
    int saved = dup(STDERR_FILENO);
    assert(log && saved >= 0 && dup2(fileno(log), STDERR_FILENO) >= 0);
    qz_stats s;
    memset(&s, 0x55, sizeof s);
    int rc = qz_generate_mm(c, p, n, im, ni, max, NULL, ns, NULL, NULL, &s, smp);
    fflush(stderr);
    assert(dup2(saved, STDERR_FILENO) >= 0);
    close(saved);
    rewind(log);
    char line[256], want[256];
    snprintf(want, sizeof want, "mistral5: %s\n", why);
    assert(fgets(line, sizeof line, log) && !strcmp(line, want) && fgetc(log) == EOF);
    fclose(log);
    assert(rc == -1 && s.stop == -1 && s.n_prompt == n && s.req_id > 0);
    assert(!s.n_gen && !s.prefill_cycles && !s.decode_cycles && !s.decode_tok && !s.prefill_ms && !s.decode_ms);
}

static bool abort_decode(void * user, const int32_t * ids, int n) {
    assert(n == 1 && ids);
    qz_abort(user);
    return true;
}

static void contract(qz_ctx * c) {
    const int32_t p[64] = {1}, bad[] = {-1, 262144};
    static const int32_t oversized[CTX + 1] = {1};
    const int img = 1;
    qz_sampling_c smp = {.temp = 1};
    invalid(c, "no prompt", NULL, 1, NULL, -1, -1, &smp, 0);
    invalid(c, "no prompt", p, 0, NULL, 1, -1, &smp, 0);
    invalid(c, "invalid image arguments", p, 1, &img, -1, -1, &smp, 0);
    invalid(c, "invalid image arguments", p, 1, NULL, 1, -1, &smp, 0);
    invalid(c, "max_new is negative", p, 1, NULL, 0, -1, &smp, 0);
    invalid(c, "the sampler chain is not supported", p, 1, NULL, 0, CTX, &smp, 0);
    invalid(c, "prompt and output exceed the context", p, 1, &img, 1, INT_MAX, NULL, 0);
    invalid(c, "prompt and output exceed the context", oversized, CTX + 1, NULL, 0, 0, NULL, 0);
    invalid(c, "image input is not supported", p, 1, &img, 1, 0, NULL, 0);
    invalid(c, "invalid stop arguments", p, 1, NULL, 0, 0, NULL, -1);
    invalid(c, "invalid stop arguments", p, 1, NULL, 0, 0, NULL, 1);
    for (int i = 0; i < 2; ++i)
        invalid(c, "prompt contains an invalid token id", bad+i, 1, NULL, 0, 0, NULL, 0);

    qz_stats s;
    capture r = {0};
    assert(!qz_generate(c, p, 1, 0, NULL, 0, emit, &r, &s));
    assert(!s.stop && !s.n_gen && !r.n && !s.decode_tok && !s.decode_ms && s.prefill_cycles == 1);
    assert(!qz_generate(c, p, 1, 1, NULL, 0, emit, &r, &s));
    assert(!s.stop && s.n_gen == 1 && r.n == 1);
    r.n = 0;
    assert(!qz_generate(c, p, 1, CTX - 1, r.ids, 1, emit, &r, &s));
    assert(s.stop == 1 && !r.n && !s.n_gen && s.decode_tok == 1);
    r.refuse = true;
    assert(!qz_generate(c, p, 1, 3, NULL, 0, emit, &r, &s));
    assert(s.stop == 3 && r.n == 1 && s.n_gen == 1);

    assert(!qz_generate(c, p, 1, 3, NULL, 0, abort_decode, c, &s));
    assert(s.stop == 2 && s.n_gen == 1 && s.decode_tok == 1 && !s.decode_cycles);

    // Wait for dispatch, then interrupt a prefill that takes seconds.
    enum { LONG = 8192 };
    qz_req_c req = {.prompt = oversized, .n_prompt = LONG, .max_new = 1};
    int id = qz_submit(c, &req), running = 0;
    assert(id > 0);
    for (int i = 0; i < 2000 && !running; ++i) {
        assert(!qz_sched_stats(c, NULL, &running));
        if (!running) nanosleep(&(struct timespec){0, 1000000}, NULL);
    }
    assert(running);
    nanosleep(&(struct timespec){0, 150000000}, NULL);
    qz_abort(c);
    assert(!qz_wait(c, id, &s));
    assert(s.stop == 2 && s.n_prompt == LONG && !s.n_gen && s.prefill_ms > 0 && s.prefill_cycles && !s.decode_tok && !s.decode_ms);
    printf("PASS prefill abort after %.3f ms, no emissions\n", s.prefill_ms);
    assert(!qz_generate_s(c, p, 1, 1, NULL, 0, NULL, NULL, &s, NULL));
    assert(!s.stop && s.n_gen == 1);
    assert(!qz_generate(c, p, 1, 0, NULL, 0, NULL, NULL, NULL));
    puts("PASS argument precedence, context limit, stops -1/0/1/2/3, decode abort, abort clear, null callback and stats");
}

int main(int argc, char ** argv) {
    assert(argc >= 3);
    // This gate counts cold chunks and one plain decode cycle per step.
    assert(!setenv("QZ_M5_PREFIX", "0", 1));
    assert(!setenv("QZ_M5_MTP", "0", 1));
    qz_ctx * c = qz_create(argv[1], CTX, 0, 1);
    qz_model_info info;
    assert(c && qz_max_ctx(c) == CTX && !qz_model_info_get(c, &info));
    assert(!strcmp(info.arch, "nemochonk") && info.name[0] && info.max_ctx == CTX && info.n_vocab == 262144);
    assert(info.img_pad == -1 && !info.vision && !info.img_cache && !info.dspine);
    int i = 2;
    if (!strcmp(argv[i], "--contract")) { contract(c); ++i; }
    assert((argc - i) % 2 == 0);
    for (; i < argc; i += 2) greedy(c, argv[i], argv[i+1]);
    qz_destroy(c);
}
