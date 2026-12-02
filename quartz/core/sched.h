// The engine's request queue (docs/concurrent-serving.md, 2.1 and stages A and B of 5).
// One engine thread per qz_ctx runs the requests FIFO; stage A ran each to completion.
// Stage B time-slices: a request whose quantum is used up while another waits (or every
// n emit callbacks with QZ_SCHED_QUANTUM_ROUNDS) gets the ctx's yield flag set, the arch
// ends its generate cleanly at a round / chunk boundary (stop 5, a max_new-like end with
// the decode-end snapshot taken), and the request goes to the back of the queue. The core
// then resumes it as a continuation (the original prompt plus every token the caller
// already saw), invisible to the caller: the prefix cache restores the snapshot, so a
// greedy request's tokens equal its solo run. Model agnostic: the arch's generate is the
// `generate` callback (set by qz_ctx), the arch's abort is `abort_ctx`; an arch that
// leaves supports_yield() false never sees stop 5 and keeps stage A's behaviour. State
// transitions happen under `mu` and the waiters wait on the request's cv with it, so an
// abort can never land on a request other than its target.
#pragma once
#include "capi.h"
#include "core/devices.h"
#include "core/env.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// everything one request carries (design 2.1). The arrays are copied at submit: the
// caller's may go away. n_prompt / n_images keep the caller's values as given, so the
// argument checks inside generate report them exactly as the direct call did.
struct qz_req {
    enum state_t { QUEUED, RUNNING, DONE };
    int id = 0;
    std::vector<int32_t> prompt;
    int n_prompt = 0;
    std::vector<int> images;
    int n_images = 0;
    int max_new = 0;
    std::vector<int32_t> stop;
    int n_stop = 0;
    qz_sampling_c smp{};
    bool greedy = true;              // a null sampling pointer at submit
    std::string owner;              // the prefix-cache owner tag (qz_set_owner's value)
    qz_emit_cb cb = nullptr;
    void * user = nullptr;
    qz_emit_cb cb0 = nullptr;       // stage B: the caller's callback, while the wrapper is in cb
    void * user0 = nullptr;
    std::atomic<int> abort{0};     // set by qz_abort_id (stage B reads it between rounds)
    state_t state = QUEUED;         // under the scheduler's mu
    int rc = 0;                    // what qz_wait returns
    qz_stats st{};                  // as generate filled it
    std::condition_variable cv;    // the waiter sleeps on this, with the scheduler's mu
    // stage B: the slice bookkeeping. prompt0 / max_new0 / seed0 are the submit values
    // the continuation is rebuilt from; emitted holds every token the caller's callback
    // has seen; acc sums the slices' stats into what qz_wait reports.
    std::vector<int32_t> prompt0;
    int n_prompt0 = 0, max_new0 = 0;
    uint32_t seed0 = 0;
    int slice = 0;                  // resumptions so far (the running one is slice)
    std::vector<int32_t> emitted;
    qz_stats acc{};
    int n_cb = 0;                   // emit callbacks this slice (the rounds knob)
    bool yld = false;               // the arch yields this request (supports_yield)
    void * ew_sched = nullptr;       // the scheduler behind the emit wrapper (stage B)
    std::chrono::steady_clock::time_point t_yield;   // when the last slice yielded
};

struct qz_sched {
    // set by qz_ctx at construction: run one request to completion (the arch's generate)
    std::function<int(qz_req &)> generate;
    // set by qz_ctx at construction: end the generate in progress (the arch's abort)
    std::function<void()> abort_ctx;
    // set by qz_ctx at construction: clear the arch's abort flag. Called under mu when a
    // request turns RUNNING (and before an exclusive closure), so an abort_id that lands
    // after that point always reaches the generate: the arches no longer clear it at entry.
    std::function<void()> clear_abort;
    // stage B: the ctx's yield flag, its clear (under mu when a request turns RUNNING,
    // like clear_abort) and the arch's supports_yield() (a request runs to completion
    // when the arch cannot yield).
    std::function<void()> yield_ctx, clear_yield_ctx;
    std::function<bool()> can_yield_ctx;

    qz_sched() {
        quantum_ms = qz_env_int("QZ_SCHED_QUANTUM_MS", 2000);
        q_rounds = qz_env_int("QZ_SCHED_QUANTUM_ROUNDS", 0);   // test knob, 0 = off
        slog = qz_env_on("QZ_SCHED_LOG");
    }
    ~qz_sched() { stop(); }        // backstop: qz_destroy stops and joins first
    qz_sched(const qz_sched &) = delete;
    qz_sched & operator=(const qz_sched &) = delete;

    // enters the queue; everything is copied here. The argument checks run inside the
    // generate on the engine thread, and qz_wait reports their failure exactly as the
    // direct call would have. Returns the request id (> 0), or -1 when the ctx is being
    // destroyed.
    int submit(const qz_req_c & r) {
        auto req = std::make_shared<qz_req>();
        req->n_prompt = r.n_prompt;
        if (r.prompt && r.n_prompt > 0) req->prompt.assign(r.prompt, r.prompt + r.n_prompt);
        req->n_images = r.n_images;
        if (r.images && r.n_images > 0) req->images.assign(r.images, r.images + r.n_images);
        req->max_new = r.max_new;
        req->n_stop = r.n_stop;
        if (r.stop && r.n_stop > 0) req->stop.assign(r.stop, r.stop + r.n_stop);
        if (r.smp) { req->smp = *r.smp; req->greedy = false; req->seed0 = r.smp->seed; }
        req->owner = r.owner ? r.owner : "";
        req->cb = r.cb;
        req->user = r.user;
        req->prompt0 = req->prompt;          // stage B: the continuation's base
        req->n_prompt0 = req->n_prompt;
        req->max_new0 = r.max_new;
        req->acc.n_prompt = req->n_prompt;    // what a queued abort reports today
        std::lock_guard<std::mutex> lk(mu);
        if (stopping) return -1;
        req->id = next_id++;
        live[req->id] = req;
        queue.push_back(req);
        start_locked();
        work_cv.notify_one();
        return req->id;
    }

    // blocks until the request is done: the generate's rc, *out as generate filled it.
    // Each id is waited once; an unknown or already-waited one returns -1 with stop -1.
    int wait(int id, qz_stats * out) {
        std::unique_lock<std::mutex> lk(mu);
        auto it = live.find(id);
        if (it == live.end()) {
            if (out) { memset(out, 0, sizeof *out); out->stop = -1; }
            return -1;
        }
        const std::shared_ptr<qz_req> r = it->second;
        r->cv.wait(lk, [&] { return r->state == qz_req::DONE; });
        live.erase(id);
        if (out) *out = r->st;
        return r->rc;
    }

    // ends one request: a queued one is dropped and finishes as an aborted generate
    // (stop 2, rc 0); the running one gets the ctx abort, which ends its generate with
    // stop 2 as before. A request that already ended changes nothing: clear_abort runs
    // when the next one turns RUNNING, so a late flag cannot hit it.
    void abort_id(int id) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = live.find(id);
        if (it == live.end()) return;
        const std::shared_ptr<qz_req> r = it->second;
        r->abort = 1;
        if (r->state == qz_req::QUEUED) {
            for (auto q = queue.begin(); q != queue.end(); ++q)
                if ((*q)->id == id) { queue.erase(q); break; }
            finish_locked(r, 0, 2);
        } else if (r->state == qz_req::RUNNING && abort_ctx) {
            abort_ctx();
        }
    }

    // qz_abort: the running request and every queued one
    void abort_all() {
        std::lock_guard<std::mutex> lk(mu);
        for (const auto & r : queue) { r->abort = 1; finish_locked(r, 0, 2); }
        queue.clear();
        if (cur && abort_ctx) abort_ctx();
    }

    // runs f where the requests run (on the engine thread once it exists, else on the
    // caller's) and waits for it: the test entry points and the image calls must not
    // overlap a generate.
    void exclusive(std::function<void()> f) {
        std::unique_lock<std::mutex> lk(mu);
        if (!started) { if (clear_abort) clear_abort(); lk.unlock(); f(); return; }   // no submits yet: the caller is the engine
        qz_fn t{std::move(f)};
        fns.push_back(&t);
        work_cv.notify_one();
        t.cv.wait(lk, [&] { return t.done; });
    }

    // qz_destroy: the queued requests end as aborted, the running one finishes, the
    // thread joins. The arch's destructor only runs once this returned.
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (stopping && !th.joinable()) return;
            stopping = true;
            for (const auto & r : queue) { r->abort = 1; finish_locked(r, 0, 2); }
            queue.clear();
            work_cv.notify_all();
        }
        if (th.joinable()) th.join();
        if (wdog.joinable()) wdog.join();
    }

private:
    // a closure queued by exclusive(): done is under mu, as the waiter's predicate is
    struct qz_fn {
        std::function<void()> f;
        std::condition_variable cv;
        bool done = false;
    };

    std::mutex mu;                          // the queue, the requests' state, fns
    std::condition_variable work_cv;        // the engine thread's sleep
    std::deque<std::shared_ptr<qz_req>> queue;   // FIFO, QUEUED requests
    std::map<int, std::shared_ptr<qz_req>> live; // every submitted one, until waited
    std::deque<qz_fn *> fns;                // exclusive() closures, in order
    std::shared_ptr<qz_req> cur;            // the RUNNING one, if any
    std::thread th;
    std::thread wdog;                       // stage B: the quantum watchdog
    std::chrono::steady_clock::time_point slice_t0;   // when the running slice started
    int quantum_ms = 2000;                  // QZ_SCHED_QUANTUM_MS
    int q_rounds = 0;                        // QZ_SCHED_QUANTUM_ROUNDS, 0 = off
    bool slog = false;                       // QZ_SCHED_LOG
    bool started = false, stopping = false;
    int next_id = 1;

    void start_locked() {
        if (started) return;
        started = true;
        th = std::thread([this] { loop(); });
        // stage B: the time-slice timer. A 100 ms tick is enough (the quantum is a
        // second-scale budget); it only sets the flag, the arch ends the slice at its
        // next round / chunk boundary. cur / slice_t0 are under mu, so the flag can
        // never target a request other than the running one, and clear_yield_ctx
        // under mu retires it before the next slice reads it.
        wdog = std::thread([this] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                std::lock_guard<std::mutex> lk(mu);
                if (stopping) return;
                if (cur && quantum_ms > 0 && !queue.empty() && can_yield_ctx && can_yield_ctx() &&
                    std::chrono::steady_clock::now() - slice_t0 > std::chrono::milliseconds(quantum_ms))
                    if (yield_ctx) yield_ctx();
            }
        });
    }

    // completes a request without running it (an abort, a shutdown): what its slices
    // accumulated so far, or for a request that never ran just the prompt count and the
    // stop. Under mu.
    void finish_locked(const std::shared_ptr<qz_req> & r, int rc, int stop) {
        r->st = r->acc;
        r->st.stop = stop;
        r->rc = rc;
        r->state = qz_req::DONE;
        r->cv.notify_all();
    }

    // stage B: one slice's generate result into the request's accumulated stats. The
    // engine thread, after each generate: the ms / cycles / tokens sum across slices,
    // n_prompt stays the submit value, n_cached is the first slice's (the prompt's own),
    // stop is the slice's (the last one's is what qz_wait reports).
    void fold(qz_req & r) {
        r.acc.prefill_ms += r.st.prefill_ms;
        r.acc.decode_ms += r.st.decode_ms;
        r.acc.n_gen += r.st.n_gen;
        r.acc.prefill_cycles += r.st.prefill_cycles;
        r.acc.decode_cycles += r.st.decode_cycles;
        r.acc.decode_tok += r.st.decode_tok;
        r.acc.wide_cycles += r.st.wide_cycles;
        if (r.slice == 0) r.acc.n_cached = r.st.n_cached;
        r.acc.n_prompt = r.n_prompt0;
        r.acc.dspine = r.st.dspine;
        r.acc.stop = r.st.stop;
    }

    // the emit wrapper the generate runs through (stage B): it records every token the
    // caller's callback saw, so the continuation extends the caller's stream, and the
    // deterministic rounds knob yields mid-answer even with an empty queue. user is the
    // request, its ew_sched the scheduler.
    static bool ew_cb(void * u, const int32_t * t, int n) {
        qz_req * r = (qz_req *) u;
        qz_sched * s = (qz_sched *) r->ew_sched;
        for (int i = 0; i < n; i++) r->emitted.push_back(t[i]);
        if (s->q_rounds > 0 && r->yld && ++r->n_cb >= s->q_rounds) {
            r->n_cb = 0;
            if (s->yield_ctx) s->yield_ctx();
        }
        return r->cb0 ? r->cb0(r->user0, t, n) : true;
    }

    void loop() {
        // HIP's current device is thread local: the engine thread starts where the
        // creating thread stood after the load, and each request starts there too
        (void) hipSetDevice(qz_dev_of(0));
        for (;;) {
            qz_fn * fn = nullptr;
            std::shared_ptr<qz_req> r;
            {
                std::unique_lock<std::mutex> lk(mu);
                work_cv.wait(lk, [&] { return stopping || !fns.empty() || !queue.empty(); });
                if (!fns.empty()) {                     // the exclusive() closures first
                    fn = fns.front();
                    fns.pop_front();
                    if (clear_abort) clear_abort();
                } else if (!queue.empty()) {
                    r = queue.front();
                    queue.pop_front();
                    r->state = qz_req::RUNNING;         // under mu: abort_id trusts this
                    cur = r;
                    if (clear_abort) clear_abort();     // under mu, before abort_id can see RUNNING
                    if (clear_yield_ctx) clear_yield_ctx();   // stage B, the same rule
                    r->yld = can_yield_ctx ? can_yield_ctx() : false;
                    r->n_cb = 0;
                    slice_t0 = std::chrono::steady_clock::now();
                    if (r->slice > 0 && slog)          // a resume: the request was out since its yield
                        fprintf(stderr, "qz_sched: resume id %d slice %d pos %d emitted %d, gap %.1f ms\n",
                                r->id, r->slice, r->n_prompt, (int) r->emitted.size(),
                                std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - r->t_yield).count());
                } else {
                    return;                             // stopping, drained
                }
            }
            if (fn) {
                fn->f();
                std::lock_guard<std::mutex> lk(mu);
                fn->done = true;
                fn->cv.notify_all();
                continue;
            }
            (void) hipSetDevice(qz_dev_of(0));
            int rc = 0;
            {   // stage B: the generate emits through the wrapper (emitted, the rounds knob)
                r->cb0 = r->cb;
                r->user0 = r->user;
                r->ew_sched = this;
                r->cb = &qz_sched::ew_cb;
                r->user = r.get();
                rc = generate(*r);
                r->cb = r->cb0;
                r->user = r->user0;
            }
            std::unique_lock<std::mutex> lk(mu);
            cur.reset();
            fold(*r);
            // stage B: a clean early end. The arch took the decode-end snapshot (or kept
            // the prefill's), so the resume is exact; the continuation is the original
            // prompt plus every token the caller saw, with what is left of max_new.
            if (r->st.stop == 5 && r->yld && rc == 0 && !r->abort) {
                bool again = true;
                if (!r->emitted.empty())
                    for (int32_t s : r->stop) if (r->emitted.back() == s) { again = false; break; }
                again = again && (int) r->emitted.size() < r->max_new0;
                if (again) {
                    r->prompt = r->prompt0;
                    r->prompt.insert(r->prompt.end(), r->emitted.begin(), r->emitted.end());
                    r->n_prompt = (int) r->prompt.size();
                    r->max_new = r->max_new0 - (int) r->emitted.size();
                    r->slice++;
                    if (!r->greedy)   // a fresh random stream: the sampler must not replay its draws
                        r->smp.seed = r->seed0 + 0x9E3779B9u * (uint32_t) r->slice;
                    r->state = qz_req::QUEUED;         // round robin: the back of the queue
                    r->t_yield = std::chrono::steady_clock::now();
                    queue.push_back(r);
                    if (slog)
                        fprintf(stderr, "qz_sched: yield id %d slice %d pos %d emitted %d\n",
                                r->id, r->slice - 1, r->n_prompt, (int) r->emitted.size());
                    continue;
                }
                // done after all (max_new reached, or the output ends in a stop id): the
                // arch's own end semantics, never stop 5 at the ABI
                r->acc.stop = (int) r->emitted.size() >= r->max_new0 ? 0 : 1;
            }
            // an abort that landed after the arch's last check still ends the request
            if (r->abort && r->st.stop != 2 && r->st.stop != 3) r->acc.stop = 2;
            r->st = r->acc;
            r->rc = rc;
            r->state = qz_req::DONE;
            r->cv.notify_all();
        }
    }
};
