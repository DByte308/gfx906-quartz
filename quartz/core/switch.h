#pragma once
// Shared drafter-switch primitives: wall-time rate window, relapse-aware probe,
// depth-keyed timing cache across requests, and unified segment logging.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <utility>

// Per-segment sliding token/time window.
struct qz_rate_win {
    std::deque<std::pair<int, double>> q;   // (tokens, dt_ms) per round
    int wtok = 0, seg = 0, rnds = 0;
    double wms = 0.0, seg_ms = 0.0;

    void reset() {
        q.clear();
        wtok = 0; seg = 0; rnds = 0;
        wms = 0.0; seg_ms = 0.0;
    }

    void add(int tok, double dt_ms, int win) {
        q.push_back({tok, dt_ms});
        wtok += tok;
        wms += dt_ms;
        seg += tok;
        rnds++;
        seg_ms += dt_ms;
        while (wtok - q.front().first >= win) {
            wtok -= q.front().first;
            wms -= q.front().second;
            q.pop_front();
        }
    }

    double tps() const { return wms > 0.0 ? wtok * 1000.0 / wms : 0.0; }
    double avg_round_ms() const { return rnds > 0 ? seg_ms / (double) rnds : 0.0; }
};

// Probe length with exponential back-off on relapse within relapse_mult * win tokens.
struct qz_probe {
    int base = 64, cap = 2048, relapse_mult = 4;
    int cur = 64, nsw = 0;

    void reset(int b, int c, int rm = 4) {
        base = b; cap = c; relapse_mult = rm;
        cur = b; nsw = 0;
    }

    int next(int prev_seg_tok, int win) {
        cur = (nsw && prev_seg_tok < relapse_mult * win) ? std::min(2 * cur, cap) : base;
        return cur;
    }
};

// Timing/rate cache keyed by context depth, kept across requests.
struct qz_depth_cache {
    double val = 0.0;
    int pos = -(1 << 30);
    int remeas = 2048;

    bool stale(int cur_pos) const {
        return remeas > 0 && std::abs(cur_pos - pos) > remeas;
    }

    void set(double v, int cur_pos) {
        val = v;
        pos = cur_pos;
    }

    void update_ema(double v, double alpha, int cur_pos, double clamp_mult = 0.0) {
        if (val <= 0.0) {
            val = v;
        } else {
            const double x = (clamp_mult > 0.0) ? std::min(v, clamp_mult * val) : v;
            val = (1.0 - alpha) * val + alpha * x;
        }
        pos = cur_pos;
    }
};

inline bool qz_sw_log_on() {
    static const bool on = [] {
        const char * v = std::getenv("QZ_SW_LOG");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    return on;
}

inline void qz_sw_seg_log(const char * drafter, int pos, int tok, int rnd, double ms, const char * exit_reason) {
    std::fprintf(stderr, "  sw_seg: drafter=%s pos=%d tok=%d rnd=%d ms=%.1f tps=%.1f exit=%s\n",
                 drafter, pos, tok, rnd, ms, ms > 0.0 ? tok * 1000.0 / ms : 0.0, exit_reason);
}
