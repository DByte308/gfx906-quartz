// The scheduler and batch driver must agree on the kept prefix of a callback
// round. CPU only, no model. Build from the repository root with
// hipcc -O2 -std=c++17 --offload-arch=gfx906 -Iquartz tests/callback_cut.cpp -o build/callback_cut
#include "core/batch.h"
#include <cassert>

struct consumer {
    int want;
    int keep = 0;
    static bool emit(void * user, const int32_t *, int n) {
        if (n == 1) return true;
        auto & self = *static_cast<consumer *>(user);
        self.keep = self.want;
        return false;
    }
};

int main() {
    qz_sched sched;
    sched.generate = [](qz_req & r) {
        qz_bstream b;
        b.r = &r;
        const int32_t tokens[] = {10, 11, 12, 13, 14};
        qz_bemit(b, tokens, 1);
        assert(!b.end);
        qz_bemit(b, tokens + 1, 4);
        assert(b.end && b.stop == 3);
        assert(b.gen == r.emitted);
        const int cut = qz_sched::callback_cut(r.cb, r.user);
        const int wanted = r.cb_keep ? *r.cb_keep : 0;
        assert(cut == (wanted >= 1 && wanted <= 4 ? wanted : 0));
        assert(b.gen.size() == (size_t) (1 + (cut ? cut : 4)));
        assert(std::equal(b.gen.begin(), b.gen.end(), tokens));
        r.st.n_gen = (int) b.gen.size();
        r.st.stop = b.stop;
        return 0;
    };
    // Queue several requests before waiting. The last uses the old submit API.
    consumer users[] = {{1}, {2}, {4}, {0}, {-1}, {5}, {1}};
    int ids[7];
    for (int i = 0; i < 7; ++i) {
        qz_req_c req{};
        req.max_new = 20;
        req.cb = consumer::emit;
        req.user = &users[i];
        ids[i] = i == 6 ? sched.submit(req) : sched.submit(req, &users[i].keep);
    }
    const int expected[] = {2, 3, 5, 5, 5, 5, 5};
    for (int i = 0; i < 7; ++i) {
        qz_stats st{};
        int rc = sched.wait(ids[i], &st);
        assert(rc == 0 && st.stop == 3 && st.n_gen == expected[i]);
    }
    puts("callback cut: ok");
}
