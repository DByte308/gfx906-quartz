// The engine's request queue (docs/concurrent-serving.md). One engine thread per qz_ctx
// runs the requests FIFO, time-sliced: a request whose quantum is used up while another waits (or every
// n emit callbacks with QZ_SCHED_QUANTUM_ROUNDS) gets the ctx's yield flag set, the arch
// ends its generate cleanly at a round / chunk boundary (stop 5, a max_new-like end with
// the decode-end snapshot taken), and the request goes to the back of the queue. The core
// then resumes it as a continuation (the original prompt plus every token the caller
// already saw), invisible to the caller: the prefix cache restores the snapshot, so a
// greedy request's tokens equal its solo run. Model agnostic: the arch's generate is the
// `generate` callback (set by qz_ctx), the arch's abort is `abort_ctx`; an arch that
// leaves supports_yield() false never sees stop 5: its requests run to completion. State
// transitions happen under `mu` and the waiters wait on the request's cv with it, so an
// abort can never land on a request other than its target.
// Batched decode: when the head of the queue is batchable (the arch's batchable()) and at
// least one other queued request is, up to max_batch() of them run as ONE batch slice
// through the arch's decode_batch (the quantum and the yield flag apply to the batch as a
// whole). An arch whose batch takes joiners (batch_joins()) also gets queued batchable
// requests between its rounds while it has free slots; the quantum then only counts the
// waiters that cannot join. A solo request that could batch with a queued one yields at
// its next round, so the two decode together. Afterwards each request is finished exactly
// like a solo slice (fold, stop 5 -> continuation). A per-request abort only ends that
// stream; QZ_SCHED_BATCH=0 turns batching off.
#pragma once
#include "capi.h"
#include "core/devices.h"
#include "core/env.h"
#include "mem.h"                   // qz_stamp: the engine's lines carry the server's timestamp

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
    int n_cb = 0;                   // emit callbacks this slice (the rounds knob)
    bool q_rearm = false;           // a resume: the quantum restarts at its first emit
    bool yld = false;               // the arch yields this request (supports_yield)
    bool qk = true;                 // the rounds knob may yield it (not in a step-loop batch)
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
    // the arch's batched decode. max_batch() > 1 enables batching; batchable()
    // is the arch's say per request; decode_batch runs one slice of 2..max_batch()
    // requests together and fills each one's st / rc.
    std::function<int()> max_batch_ctx;
    std::function<bool(const qz_req &)> batchable_ctx;
    std::function<void(qz_req * const *, int)> decode_batch_ctx;
    std::function<bool()> joins_ctx;
    std::function<bool()> steps_ctx;   // the arch's batch_steps

    qz_sched() {
        quantum_ms = qz_env_int("QZ_SCHED_QUANTUM_MS", 2000);
        q_rounds = qz_env_int("QZ_SCHED_QUANTUM_ROUNDS", 0);   // test knob, 0 = off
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
    // loop reads it between rounds); the others keep their slice.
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

    // the arch's decode_batch, right after a stream left the batch with its st
    // and rc filled: that member's slice ends now rather than when the whole batch slice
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
    std::thread wdog;                       // the quantum watchdog
    std::chrono::steady_clock::time_point slice_t0;   // when the running slice started
    int quantum_ms = 2000;                  // QZ_SCHED_QUANTUM_MS
    int q_rounds = 0;                        // QZ_SCHED_QUANTUM_ROUNDS, 0 = off
    bool batch_on = true;                    // QZ_SCHED_BATCH
    bool slog = false;                       // QZ_SCHED_LOG
    bool started = false, stopping = false;
    int next_id = 1;

    void start_locked() {
        if (started) return;
        started = true;
        th = std::thread([this] { loop(); });
        // the time-slice timer. A 100 ms tick is enough (the quantum is a
        // second-scale budget); it only sets the flag, the arch ends the slice at its
        // next round / chunk boundary. cur / slice_t0 are under mu, so the flag can
        // never target a request other than the running one, and clear_yield_ctx
        // under mu retires it before the next slice reads it.
        wdog = std::thread([this] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                std::lock_guard<std::mutex> lk(mu);
                if (stopping) return;
                const bool run = cur || !curb.empty();   // a batch slice runs under the same quantum
                // a step-loop batch: a queued batchable request joins it or waits for a slot,
                // and exclusive work runs between its rounds; only a request that cannot
                // join ends it on the quantum
                // (a solo request it would batch with is a stepping one too: a batchable
                // arrival joins it below, without the quantum)
                const bool stepping = steps() && (!curb.empty() || (cur && batchable_req(*cur)));
                if (run && quantum_ms > 0 && (stepping ? unjoinable_queued_locked() : waiting_locked()) &&
                    can_yield_ctx && can_yield_ctx() &&
                    std::chrono::steady_clock::now() - slice_t0 > std::chrono::milliseconds(quantum_ms))
                    if (yield_ctx) yield_ctx();
                // exclusive work (an image encode) runs between slices: the running slice
                // yields for it now, or a batch that keeps taking joiners would hold it
                if (run && !stepping && !fns.empty() && can_yield_ctx && can_yield_ctx() && yield_ctx)
                    yield_ctx();
                // a solo request that could batch with a queued one yields now, so the
                // two decode together instead of after its quantum
                if (cur && cur->yld && batchable_req(*cur) && batchable_queued_locked() &&
                    can_yield_ctx && can_yield_ctx() && yield_ctx)
                    yield_ctx();
            }
        });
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

    // the emit wrapper the generate runs through: it records every token the
    // caller's callback saw, so the continuation extends the caller's stream, and the
    // deterministic rounds knob yields mid-answer even with an empty queue. user is the
    // request, its ew_sched the scheduler.
    static bool ew_cb(void * u, const int32_t * t, int n) {
        qz_req * r = (qz_req *) u;
        qz_sched * s = (qz_sched *) r->ew_sched;
        for (int i = 0; i < n; i++) r->emitted.push_back(t[i]);
        // a resumed slice's quantum counts from its first emit: the swap before it (the
        // previous sequence saved, this one restored) is not the request's decode time,
        // and a slow swap used to spend the whole quantum, so the resume yielded after
        // one token while the other request waited for the next slow swap
        if (r->q_rearm) {
            r->q_rearm = false;
            std::lock_guard<std::mutex> lk(s->mu);
            s->slice_t0 = std::chrono::steady_clock::now();
            if (s->q_rounds <= 0 && s->clear_yield_ctx) s->clear_yield_ctx();
        }
        if (s->q_rounds > 0 && r->yld && r->qk && ++r->n_cb >= s->q_rounds) {
            r->n_cb = 0;
            if (s->yield_ctx) s->yield_ctx();
        }
        return r->cb0 ? r->cb0(r->user0, t, n) : true;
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
                if (!r->greedy)   // a fresh random stream: the sampler must not replay its draws
                    r->smp.seed = r->seed0 + 0x9E3779B9u * (uint32_t) r->slice;
                r->state = qz_req::QUEUED;         // round robin: the back of the queue
                r->t_yield = std::chrono::steady_clock::now();
                queue.push_back(r);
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

    // whether the request may be in a batch slice: the arch's batchable(). nb: the arch
    // refused the batch once.
    bool batchable_req(const qz_req & r) const {
        return batch_on && !r.nb && batchable_ctx && batchable_ctx(r);
    }
    bool joins() const { return batch_on && joins_ctx && joins_ctx(); }
    // under mu: a queued request the running batch or solo request could batch with
    bool batchable_queued_locked() const {
        for (const auto & q : queue) if (batchable_req(*q)) return true;
        return false;
    }
    bool unjoinable_queued_locked() const {
        for (const auto & q : queue) if (!batchable_req(*q)) return true;
        return false;
    }
    bool steps() const { return joins() && steps_ctx && steps_ctx(); }
    // under mu: a queued request the quantum must make room for: every queued one, except
    // the ones that can join the running batch (batchable, a slot free for it)
    bool waiting_locked() const {
        if (!joins() || curb.empty()) return !queue.empty();
        int room = (max_batch_ctx ? max_batch_ctx() : 1) - (int) curb.size();
        for (const auto & q : queue) {
            if (!batchable_req(*q) || room <= 0) return true;
            room--;
        }
        return false;
    }

public:
    // a step-loop batch between rounds (engine thread): the queued exclusive() closures run
    // now, as they would between slices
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
        if (!joins() || room <= 0) return out;
        for (auto it = queue.begin(); it != queue.end() && (int) out.size() < room;) {
            if (!batchable_req(**it)) { ++it; continue; }
            const std::shared_ptr<qz_req> b = *it;
            it = queue.erase(it);
            b->state = qz_req::RUNNING;
            curb.push_back(b);
            b->yld = can_yield_ctx ? can_yield_ctx() : false;
            b->qk = !steps();
            b->n_cb = 0;
            b->q_rearm = false;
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
            std::vector<std::shared_ptr<qz_req>> batch;   // the batch slice's members
            {
                std::unique_lock<std::mutex> lk(mu);
                work_cv.wait(lk, [&] { return stopping || !fns.empty() || !queue.empty(); });
                if (!fns.empty()) {                     // the exclusive() closures first
                    fn = fns.front();
                    fns.pop_front();
                    if (clear_abort) clear_abort();
                } else if (!queue.empty()) {
                    // the head batchable and another queued batchable -> one
                    // batch slice of up to max_batch() of them (queue order, the ones
                    // in between stay for their solo turn)
                    const int mb = batch_on && max_batch_ctx ? max_batch_ctx() : 1;
                    if (mb >= 2 && batchable_req(*queue.front()))
                        for (auto it = queue.begin(); it != queue.end() && (int) batch.size() < mb; ) {
                            if (batchable_req(**it)) { batch.push_back(*it); it = queue.erase(it); }
                            else ++it;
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
                        for (const auto & b : batch) {
                            b->yld = can_yield_ctx ? can_yield_ctx() : false;
                            b->qk = !steps();
                            b->n_cb = 0;
                            b->q_rearm = b->slice > 0;
                        }
                        slice_t0 = std::chrono::steady_clock::now();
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
                        r->qk = true;
                        r->n_cb = 0;
                        r->q_rearm = r->slice > 0;
                        slice_t0 = std::chrono::steady_clock::now();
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
                // one batched slice. The same emit wrapper as the solo generate
                // (emitted, the rounds knob); each member's end is the solo one's.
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
            {   // the generate emits through the wrapper (emitted, the rounds knob)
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
