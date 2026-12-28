// The engine's request queue (docs/concurrent-serving.md). One engine thread per qz_ctx
// runs the requests FIFO, with no time slices: a request runs until it ends. Batchable
// requests decode together: when the head of the queue is batchable and the next queued
// one is too, up to max_batch() of them (contiguous from the head) run as one batch
// through the arch's decode_batch, which takes queued batchable requests between its
// rounds while it has free slots (joiners) and runs exclusive work (an image encode)
// there too. A solo request that could batch stops at its next round when a batchable
// request reaches the head of the queue, or when exclusive work is queued: the ctx's
// yield flag, the arch ends its generate cleanly (stop 5, the decode-end snapshot taken)
// and the core puts it back at the front as a continuation (the original prompt plus
// every token the caller already saw), invisible to the caller. Model agnostic: the
// arch's generate is the `generate` callback (set by qz_ctx), the arch's abort is
// `abort_ctx`; an arch that leaves supports_yield() false never sees stop 5. State
// transitions happen under `mu` and the waiters wait on the request's cv with it, so an
// abort can never land on a request other than its target. A per-request abort only ends
// that stream; QZ_SCHED_BATCH=0 turns batching off.
// A request's run between two such stops is a slice (r->slice counts the continuations).
#pragma once
#include "capi.h"
#include "core/devices.h"
#include "core/env.h"
#include "core/schema.h"
#include "mem.h"                   // qz_stamp: the engine's lines carry the server's timestamp

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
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
    std::shared_ptr<const qz_schema_impl> schema;   // null: free text
    int schema_flags = 0;
    std::string owner;              // the prefix-cache owner tag (qz_set_owner's value)
    const int * cb_keep = nullptr; // qz_submit_with_cut, read on the engine thread inside the emit wrapper
    int cut = 0;                   // tokens the callback kept on a clean stop, relative to its final round
    qz_emit_cb cb = nullptr;
    void * user = nullptr;
    qz_emit_cb cb0 = nullptr;       // the caller's callback, while the wrapper is in cb
    void * user0 = nullptr;
    std::atomic<int> abort{0};     // set by qz_abort_id (read between rounds)
    state_t state = QUEUED;         // under the scheduler's mu
    int rc = 0;                    // what qz_wait returns
    qz_stats st{};                  // as generate filled it
    std::condition_variable cv;    // the waiter sleeps on this, with the scheduler's mu
    // the slice bookkeeping. prompt0 / max_new0 / seed0 are the submit values
    // the continuation is rebuilt from; emitted holds every token the caller's callback
    // has seen; acc sums the slices' stats into what qz_wait reports.
    std::vector<int32_t> prompt0;
    int n_prompt0 = 0, max_new0 = 0;
    uint32_t seed0 = 0;
    int slice = 0;                  // resumptions so far (the running one is slice)
    std::vector<int32_t> emitted;
    qz_stats acc{};
    bool yld = false;               // the arch yields this request (supports_yield)
    bool nb = false;                // the arch refused the batch once, decode solo
    bool bend = false;              // its batch slice already ended (batch_left)
    void * ew_sched = nullptr;       // the scheduler behind the emit wrapper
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
    // the ctx's yield flag, its clear (under mu when a request turns RUNNING,
    // like clear_abort) and the arch's supports_yield() (a request runs to completion
    // when the arch cannot yield).
    std::function<void()> yield_ctx, clear_yield_ctx;
    std::function<bool()> can_yield_ctx;
    std::function<bool()> keyed_ctx;   // the arch samples keyed: a slice keeps the seed
    // the arch's batched decode. max_batch() > 1 enables batching; batchable()
    // is the arch's say per request; decode_batch runs one batch of 2..max_batch()
    // requests together and fills each one's st / rc.
    std::function<int()> max_batch_ctx;
    std::function<bool(const qz_req &)> batchable_ctx;
    std::function<void(qz_req * const *, int)> decode_batch_ctx;

    qz_sched() {
        batch_on = qz_env_int("QZ_SCHED_BATCH", 1);            // 0 = off
        slog = qz_env_on("QZ_SCHED_LOG");
    }
    ~qz_sched() { stop(); }        // backstop: qz_destroy stops and joins first
    qz_sched(const qz_sched &) = delete;
    qz_sched & operator=(const qz_sched &) = delete;

    // enters the queue; everything is copied here. The argument checks run inside the
    // generate on the engine thread, and qz_wait reports their failure exactly as the
    // direct call would have. Returns the request id (> 0), or -1 when the ctx is being
    // destroyed.
    int submit(const qz_req_c & r, const int * keep = nullptr,
               const qz_schema * schema = nullptr, int schema_flags = 0) {
        auto req = std::make_shared<qz_req>();
        req->n_prompt = r.n_prompt;
        if (r.prompt && r.n_prompt > 0) req->prompt.assign(r.prompt, r.prompt + r.n_prompt);
        req->n_images = r.n_images;
        if (r.images && r.n_images > 0) req->images.assign(r.images, r.images + r.n_images);
        req->max_new = r.max_new;
        req->n_stop = r.n_stop;
        if (r.stop && r.n_stop > 0) req->stop.assign(r.stop, r.stop + r.n_stop);
        if (schema) { req->schema = schema->impl; req->schema_flags = schema_flags; }
        if (r.smp) { req->smp = *r.smp; req->greedy = false; req->seed0 = r.smp->seed; }
        req->owner = r.owner ? r.owner : "";
        req->cb_keep = keep;
        req->cb = r.cb;
        req->user = r.user;
        req->prompt0 = req->prompt;          // the continuation's base
        req->n_prompt0 = req->n_prompt;
        req->max_new0 = r.max_new;
        req->acc.n_prompt = req->n_prompt;    // what a queued abort reports today
        std::lock_guard<std::mutex> lk(mu);
        if (stopping) return -1;
        req->id = next_id++;
        live[req->id] = req;
        queue.push_back(req);
        start_locked();
        stop_solo_locked();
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
    // when the next one turns RUNNING, so a late flag cannot hit it. A batch member
    // of the running batch only gets its own flag, which ends that stream (the batch
    // loop reads it between rounds); the others keep running.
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
            for (const auto & b : curb) if (b.get() == r.get()) return;   // a batch stream: the flag is enough
            abort_ctx();
        }
    }

    // qz_abort: the running request and every queued one
    void abort_all() {
        std::lock_guard<std::mutex> lk(mu);
        for (const auto & r : queue) { r->abort = 1; finish_locked(r, 0, 2); }
        queue.clear();
        if ((cur || !curb.empty()) && abort_ctx) abort_ctx();
    }

    // the queue's depth for the server's /stats (qz_sched_stats): requests waiting,
    // requests running (the solo one, the batch's members, and the members a
    // batch_left hold keeps readable after the leave). Under mu, like every state
    // transition; the caller (the HTTP thread) never waits on the engine thread.
    void depth(int * queued, int * running) {
        std::lock_guard<std::mutex> lk(mu);
        if (queued) *queued = (int) queue.size();
        if (running) *running = (cur ? 1 : 0) + (int) curb.size() + (int) held.size();
    }

    // runs f where the requests run (on the engine thread once it exists, else on the
    // caller's) and waits for it: the test entry points and the image calls must not
    // overlap a generate.
    void exclusive(std::function<void()> f) {
        std::unique_lock<std::mutex> lk(mu);
        if (!started) { if (clear_abort) clear_abort(); lk.unlock(); f(); return; }   // no submits yet: the caller is the engine
        qz_fn t{std::move(f)};
        fns.push_back(&t);
        // the running solo request stops at its next round for it (a batch runs it between
        // its rounds)
        if (cur && cur->yld && can_yield_ctx && can_yield_ctx() && yield_ctx) yield_ctx();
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
    }

    // the arch's decode_batch, right after a stream left the batch with its st
    // and rc filled: that member's slice ends now rather than when the whole batch
    // returns, so a finished request's caller (an agent waiting on its tool call) is not
    // held behind the streams still decoding. The engine thread, outside mu.
    // hold: the request completes now but the driver still reads it (its park comes
    // later): it stays alive until batch_release
    void batch_left(qz_req * rp, bool hold = false) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = curb.begin(); it != curb.end(); ++it) {
            if (it->get() != rp) continue;
            const std::shared_ptr<qz_req> b = *it;
            curb.erase(it);
            if (hold) held.push_back(b);
            b->cb = b->cb0;
            b->user = b->user0;
            b->bend = true;
            end_slice_locked(b, b->rc);
            return;
        }
    }

    // a member whose enter found no KV pages left (the batch's streams hold them): back to
    // the head of the queue as it came, marked to decode alone (nb), so it runs after the
    // batch, when the solo path can page the parked sequences out, instead of failing.
    // At the head it also holds back the joiners behind it (FIFO). The engine thread.
    void batch_requeue(qz_req * rp) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = curb.begin(); it != curb.end(); ++it) {
            if (it->get() != rp) continue;
            const std::shared_ptr<qz_req> b = *it;
            curb.erase(it);
            b->cb = b->cb0;
            b->user = b->user0;
            memset(&b->st, 0, sizeof(qz_stats));
            b->rc = 0;
            b->nb = true;
            b->state = qz_req::QUEUED;
            queue.push_front(b);
            if (slog) {
                qz_stamp(stderr);
                fprintf(stderr, "qz_sched: id %d found no KV pages in the batch, queued to run alone\n", b->id);
            }
            return;
        }
    }

    void batch_release(qz_req * rp) {
        std::shared_ptr<qz_req> last;   // freed after the lock
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = held.begin(); it != held.end(); ++it)
            if (it->get() == rp) { last = *it; held.erase(it); return; }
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
    std::shared_ptr<qz_req> cur;            // the RUNNING solo one, if any
    std::vector<std::shared_ptr<qz_req>> curb;   // the RUNNING batch members
    std::vector<std::shared_ptr<qz_req>> held;   // left early (batch_left hold), not yet parked
    std::thread th;
    bool batch_on = true;                    // QZ_SCHED_BATCH
    bool slog = false;                       // QZ_SCHED_LOG
    bool started = false, stopping = false;
    int next_id = 1;

    void start_locked() {
        if (started) return;
        started = true;
        th = std::thread([this] { loop(); });
    }

    // under mu: a solo request that could batch stops at its next round when the head of
    // the queue is batchable (FIFO: a request that cannot batch ahead of it runs first),
    // so the two decode together
    void stop_solo_locked() {
        if (cur && cur->yld && batchable_req(*cur) && !queue.empty() && batchable_req(*queue.front()) &&
            (max_batch_ctx ? max_batch_ctx() : 1) >= 2 && can_yield_ctx && can_yield_ctx() && yield_ctx)
            yield_ctx();
    }

    // completes a request without running it (an abort, a shutdown): what its slices
    // accumulated so far, or for a request that never ran just the prompt count and the
    // stop. Under mu.
    void finish_locked(const std::shared_ptr<qz_req> & r, int rc, int stop) {
        r->st = r->acc;
        r->st.stop = stop;
        r->st.req_id = r->id;
        r->rc = rc;
        r->state = qz_req::DONE;
        r->cv.notify_all();
    }

    // one slice's generate result into the request's accumulated stats. The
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
        r.acc.n_switch += r.st.n_switch;
        r.acc.sw_mtp_ms += r.st.sw_mtp_ms;
        r.acc.sw_df_ms += r.st.sw_df_ms;
        r.acc.sw_catch_ms += r.st.sw_catch_ms;
        if (r.slice == 0) r.acc.n_cached = r.st.n_cached;
        r.acc.n_prompt = r.n_prompt0;
        r.acc.dspine = r.st.dspine;
        r.acc.stop = r.st.stop;
    }

    // the emit wrapper the generate runs through: it records every token the caller's
    // callback saw, so the continuation extends the caller's stream. user is the request.
    static bool ew_cb(void * u, const int32_t * t, int n) {
        qz_req * r = (qz_req *) u;
        for (int i = 0; i < n; i++) r->emitted.push_back(t[i]);
        if (!r->cb0 || r->cb0(r->user0, t, n)) return true;
        if (r->cb_keep && *r->cb_keep > 0 && *r->cb_keep <= n) {
            r->cut = *r->cb_keep;
            r->emitted.resize(r->emitted.size() - (n - r->cut));
        }
        return false;
    }

    // under mu: one slice's generate (or batch slice) result into the
    // request's bookkeeping and its end: a stop-5 yield whose continuation is still
    // wanted goes to the back of the queue (the caller never sees it), everything
    // else is DONE with the accumulated stats.
    void end_slice_locked(const std::shared_ptr<qz_req> & r, int rc) {
        fold(*r);
        // a clean early end. The arch took the decode-end snapshot (or kept the
        // prefill's), so the resume is exact; the continuation is the original prompt
        // plus every token the caller saw, with what is left of max_new.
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
                // a fresh random stream: the sampler must not replay its draws (a keyed
                // sampler has no draws: its tokens are the seed's at their positions)
                if (!r->greedy && !(keyed_ctx && keyed_ctx()))
                    r->smp.seed = r->seed0 + 0x9E3779B9u * (uint32_t) r->slice;
                r->state = qz_req::QUEUED;
                r->t_yield = std::chrono::steady_clock::now();
                queue.push_front(r);   // it was running: it keeps its place, ahead of the queue
                if (slog) {
                    qz_stamp(stderr);
                    fprintf(stderr, "qz_sched: yield id %d slice %d pos %d emitted %d (%d this slice, %.2f tok/rnd)\n",
                            r->id, r->slice - 1, r->n_prompt, (int) r->emitted.size(), r->st.n_gen,
                            r->st.decode_cycles ? (double) r->st.decode_tok / r->st.decode_cycles : 0.0);
                }
                return;
            }
            // done after all (max_new reached, or the output ends in a stop id): the
            // arch's own end semantics, never stop 5 at the ABI
            r->acc.stop = (int) r->emitted.size() >= r->max_new0 ? 0 : 1;
        }
        // an abort that landed after the arch's last check still ends the request
        if (r->abort && r->st.stop != 2 && r->st.stop != 3) r->acc.stop = 2;
        if (slog && r->slice > 0) {   // a single-slice request: the server's done line covers it
            qz_stamp(stderr);
            fprintf(stderr, "qz_sched: done id %d slice %d emitted %d (%d this slice, %.2f tok/rnd) stop %d\n",
                    r->id, r->slice, (int) r->emitted.size(), r->st.n_gen,
                    r->st.decode_cycles ? (double) r->st.decode_tok / r->st.decode_cycles : 0.0, r->acc.stop);
        }
        r->st = r->acc;
        r->st.req_id = r->id;
        r->rc = rc;
        r->state = qz_req::DONE;
        r->cv.notify_all();
    }

    // whether the request may be in a batch: the arch's batchable(). nb: the arch
    // refused the batch once.
    bool batchable_req(const qz_req & r) const {
        // The wide kernels merge several requests before their individual masks
        // are available. Keep structured requests on their solo verifier.
        return batch_on && !r.nb && !r.schema && batchable_ctx && batchable_ctx(r);
    }

public:
    // Called only after a refused callback. Direct arch callers have no wrapper.
    static int callback_cut(qz_emit_cb cb, void * user) {
        return cb == &ew_cb ? static_cast<qz_req *>(user)->cut : 0;
    }

    // a batch between rounds (engine thread): the queued exclusive() closures run now, as
    // they would between requests
    void run_fns() {
        for (;;) {
            qz_fn * fn = nullptr;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (fns.empty()) return;
                fn = fns.front();
                fns.pop_front();
            }
            fn->f();
            std::lock_guard<std::mutex> lk(mu);
            fn->done = true;
            fn->cv.notify_all();
        }
    }
    // the batch driver between rounds (engine thread): up to `room` queued batchable
    // requests move into the running batch, wrapped as the batch members are. Empty when
    // the arch's batch takes no joiners.
    std::vector<qz_req *> take_joiners(int room) {
        std::vector<qz_req *> out;
        std::lock_guard<std::mutex> lk(mu);
        if (!batch_on || room <= 0) return out;
        while (!queue.empty() && (int) out.size() < room && batchable_req(*queue.front())) {   // FIFO
            const std::shared_ptr<qz_req> b = queue.front();
            queue.pop_front();
            b->state = qz_req::RUNNING;
            curb.push_back(b);
            b->yld = can_yield_ctx ? can_yield_ctx() : false;
            b->cb0 = b->cb;
            b->user0 = b->user;
            b->ew_sched = this;
            b->cb = &qz_sched::ew_cb;
            b->user = b.get();
            b->bend = false;
            out.push_back(b.get());
            if (slog) {
                qz_stamp(stderr);
                fprintf(stderr, "qz_sched: join id %d slice %d into a batch of %d\n", b->id, b->slice, (int) curb.size() - 1);
            }
        }
        return out;
    }

private:

    void loop() {
        // HIP's current device is thread local: the engine thread starts where the
        // creating thread stood after the load, and each request starts there too
        (void) hipSetDevice(qz_dev_of(0));
        for (;;) {
            qz_fn * fn = nullptr;
            std::shared_ptr<qz_req> r;
            std::vector<std::shared_ptr<qz_req>> batch;   // the batch's members
            {
                std::unique_lock<std::mutex> lk(mu);
                work_cv.wait(lk, [&] { return stopping || !fns.empty() || !queue.empty(); });
                if (!fns.empty()) {                     // the exclusive() closures first
                    fn = fns.front();
                    fns.pop_front();
                    if (clear_abort) clear_abort();
                } else if (!queue.empty()) {
                    // the head batchable and the next one too -> one batch of up to
                    // max_batch() of them, contiguous from the head (FIFO: a request
                    // that cannot batch is not passed over)
                    const int mb = batch_on && max_batch_ctx ? max_batch_ctx() : 1;
                    if (mb >= 2)
                        while (!queue.empty() && (int) batch.size() < mb && batchable_req(*queue.front())) {
                            batch.push_back(queue.front());
                            queue.pop_front();
                        }
                    if (batch.size() < 2)   // not enough: back in their places, the head runs solo
                        for (int i = (int) batch.size() - 1; i >= 0; i--) { queue.push_front(batch[i]); batch.pop_back(); }
                    if (batch.size() >= 2) {
                        for (const auto & b : batch) {
                            b->state = qz_req::RUNNING;     // under mu: abort_id trusts this
                            curb.push_back(b);
                        }
                        if (clear_abort) clear_abort();       // under mu, before abort_id can see RUNNING
                        if (clear_yield_ctx) clear_yield_ctx();
                        for (const auto & b : batch) b->yld = can_yield_ctx ? can_yield_ctx() : false;
                        if (slog) {
                            fprintf(stderr, "qz_sched: batch ids");
                            for (const auto & b : batch) fprintf(stderr, " %d", b->id);
                            fprintf(stderr, "\n");
                        }
                    } else {
                        r = queue.front();
                        queue.pop_front();
                        r->state = qz_req::RUNNING;         // under mu: abort_id trusts this
                        cur = r;
                        if (clear_abort) clear_abort();     // under mu, before abort_id can see RUNNING
                        if (clear_yield_ctx) clear_yield_ctx();   // the same rule
                        r->yld = can_yield_ctx ? can_yield_ctx() : false;
                        if (r->slice > 0 && slog) {        // a resume: the request was out since its yield
                            qz_stamp(stderr);
                            fprintf(stderr, "qz_sched: resume id %d slice %d pos %d emitted %d, gap %.1f ms\n",
                                    r->id, r->slice, r->n_prompt, (int) r->emitted.size(),
                                    std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - r->t_yield).count());
                        }
                    }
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
            if (!batch.empty()) {
                // one batch. The same emit wrapper as the solo generate (emitted); each
                // member's end is the solo one's.
                for (const auto & b : batch) {
                    b->cb0 = b->cb;
                    b->user0 = b->user;
                    b->ew_sched = this;
                    b->cb = &qz_sched::ew_cb;
                    b->user = b.get();
                    b->bend = false;
                }
                std::vector<qz_req *> rs;
                for (const auto & b : batch) rs.push_back(b.get());
                decode_batch_ctx(rs.data(), (int) rs.size());
                std::lock_guard<std::mutex> lk(mu);
                // the members that did not leave through batch_left (joiners included)
                const std::vector<std::shared_ptr<qz_req>> rest = curb;
                curb.clear();
                for (const auto & b : rest)
                    if (!b->bend) { b->cb = b->cb0; b->user = b->user0; end_slice_locked(b, b->rc); }
                continue;
            }
            int rc = 0;
            {   // the generate emits through the wrapper (emitted)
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
            end_slice_locked(r, rc);
        }
    }
};
