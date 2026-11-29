#pragma once
// Per-round JSONL logger for switch/n-gram analysis, gated on QZ_ROUND_LOG=<path>.
// Zero overhead when unset (one static bool check).

#include <cstdint>
#include "env.h"
#include <cstdio>
#include <cstdlib>

inline FILE * qz_rlog_fp() {
    static FILE * fp = []() -> FILE * {
        const char * p = qz_env_str("QZ_ROUND_LOG");
        if (!p) return nullptr;
        return std::fopen(p, "a");
    }();
    return fp;
}

inline bool qz_rlog_on() {
    return qz_rlog_fp() != nullptr;
}

inline void qz_rlog_req(const char * arch, const char * mode, const int32_t * prompt, int n_prompt) {
    FILE * f = qz_rlog_fp();
    if (!f) return;
    std::fprintf(f, "{\"type\":\"req\",\"arch\":\"%s\",\"mode\":\"%s\",\"n_prompt\":%d,\"prompt\":[", arch, mode, n_prompt);
    for (int i = 0; i < n_prompt; i++) {
        std::fprintf(f, i ? ",%d" : "%d", prompt[i]);
    }
    std::fputs("]}\n", f);
    std::fflush(f);
}

inline void qz_rlog_round(int pos, const char * drafter, int rows, int acc, double ms, const int32_t * toks, int n_toks,
                          const float * probs = nullptr, int n_probs = 0) {
    FILE * f = qz_rlog_fp();
    if (!f) return;
    std::fprintf(f, "{\"type\":\"rnd\",\"pos\":%d,\"drafter\":\"%s\",\"rows\":%d,\"acc\":%d,\"ms\":%.4f,\"toks\":[",
                 pos, drafter, rows, acc, ms);
    for (int i = 0; i < n_toks; i++) {
        std::fprintf(f, i ? ",%d" : "%d", toks[i]);
    }
    if (probs && n_probs > 0) {
        std::fputs("],\"probs\":[", f);
        for (int i = 0; i < n_probs; i++) {
            std::fprintf(f, i ? ",%.4f" : "%.4f", probs[i]);
        }
    }
    std::fputs("]}\n", f);
}

inline void qz_rlog_end(int n_gen, double decode_ms, int stop) {
    FILE * f = qz_rlog_fp();
    if (!f) return;
    std::fprintf(f, "{\"type\":\"end\",\"n_gen\":%d,\"decode_ms\":%.4f,\"stop\":%d}\n", n_gen, decode_ms, stop);
    std::fflush(f);
}
