// The engine's request queue (docs/concurrent-serving.md, 2.1 and stage A of 5). One
// engine thread per qz_ctx runs the requests FIFO, one at a time and to completion, so
// stage A's outputs are what the direct calls produced; later stages schedule their
// rounds from this queue. Model agnostic: the arch's generate is the `generate` callback
// (set by qz_ctx), the arch's abort is `abort_ctx`. State transitions happen under `mu`
// and the waiters wait on the request's cv with it, so an abort can never land on a
// request other than its target.
#pragma once
#include "capi.h"
#include "core/devices.h"

#include <atomic>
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
    std::atomic<int> abort{0};     // set by qz_abort_id (stage B reads it between rounds)
    state_t state = QUEUED;         // under the scheduler's mu
    int rc = 0;                    // what qz_wait returns
    qz_stats st{};                  // as generate filled it
    std::condition_variable cv;    // the waiter sleeps on this, with the scheduler's mu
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

    qz_sched() = default;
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
        if (r.smp) { req->smp = *r.smp; req->greedy = false; }
        req->owner = r.owner ? r.owner : "";
        req->cb = r.cb;
        req->user = r.user;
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
    bool started = false, stopping = false;
    int next_id = 1;

    void start_locked() {
        if (started) return;
        started = true;
        th = std::thread([this] { loop(); });
    }

    // completes a request without running it (an abort, a shutdown): as far as it got is
    // nothing, so the stats are the prompt count and the stop. Under mu.
    void finish_locked(const std::shared_ptr<qz_req> & r, int rc, int stop) {
        memset(&r->st, 0, sizeof r->st);
        r->st.n_prompt = r->n_prompt;
        r->st.stop = stop;
        r->rc = rc;
        r->state = qz_req::DONE;
        r->cv.notify_all();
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
            const int rc = generate(*r);
            std::lock_guard<std::mutex> lk(mu);
            cur.reset();
            r->rc = rc;
            r->state = qz_req::DONE;
            r->cv.notify_all();
        }
    }
};
