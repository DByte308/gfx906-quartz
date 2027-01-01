#pragma once

// Zero-copy SSD-streaming mmap reader for Agnes-3.1-Pro-PLE-Q8_0.gguf (54.4 GB).
// Uses MADV_RANDOM + a 16-thread NCQ lookup pool so all 16 n-gram head reads per
// token (and all N*16 reads during prefill) issue in parallel to the SSD queue.

#include "agnes_hparams.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace agnes {

struct ple_mmap_store {
    static constexpr int N_SHARDS = 128;
    static constexpr int64_t ROWS_PER_SHARD = 2500012;
    static constexpr int ROW_BLOCKS = PLE_HDIM / 32; // 5 Q8_0 blocks
    static constexpr int ROW_BYTES  = ROW_BLOCKS * 34; // 170 bytes
    static constexpr int N_WORKERS  = 32;

    bool enabled = false;
    int fd = -1;
    uint8_t * base = nullptr;
    size_t file_size = 0;
    uint64_t shard_off[N_SHARDS] = {};

    int64_t multipliers[PLE_NGRAM] = {};
    int64_t head_vocab_sizes[PLE_HEADS] = {};
    int64_t head_offsets[PLE_HEADS] = {};
    int eos_id = 248044;
    int32_t prev_tok[2] = { 248044, 248044 };

    // Lightweight persistent 16-thread pool for parallel SSD NCQ lookups
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::function<void(int)> job_fn;
    int job_gen = 0;
    int job_left = 0;
    bool stop_pool = false;

    void start_pool() {
        if (!workers.empty()) return;
        workers.reserve(N_WORKERS);
        for (int w = 0; w < N_WORKERS; ++w) {
            workers.emplace_back([this, w] {
                int my_gen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_go.wait(lk, [&] { return stop_pool || job_gen != my_gen; });
                    if (stop_pool) return;
                    my_gen = job_gen;
                    auto fn = job_fn;
                    lk.unlock();
                    fn(w);
                    lk.lock();
                    if (--job_left == 0) cv_done.notify_one();
                }
            });
        }
    }

    void run_parallel(std::function<void(int)> fn) {
        std::unique_lock<std::mutex> lk(mu);
        job_fn = std::move(fn);
        job_left = N_WORKERS;
        ++job_gen;
        cv_go.notify_all();
        cv_done.wait(lk, [&] { return job_left == 0; });
    }

    void reset() {
        prev_tok[0] = eos_id;
        prev_tok[1] = eos_id;
    }

    ~ple_mmap_store() {
        if (!workers.empty()) {
            { std::lock_guard<std::mutex> lk(mu); stop_pool = true; }
            cv_go.notify_all();
            for (auto & t : workers) if (t.joinable()) t.join();
        }
        if (base && base != MAP_FAILED) munmap(base, file_size);
        if (fd >= 0) close(fd);
    }

    bool open(const std::string & ple_path, int eos) {
        eos_id = eos;
        reset();
        qz_gguf g;
        if (!g.open(ple_path.c_str())) {
            fprintf(stderr, "agnes: PLE GGUF not found or unreadable at %s (running without PLE)\n", ple_path.c_str());
            return false;
        }
        const int64_t nt = gguf_get_n_tensors(g.ctx);
        for (int s = 0; s < N_SHARDS; ++s) {
            char name[128];
            snprintf(name, sizeof(name),
                     "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_%d.weight", s);
            int64_t tid = -1;
            for (int64_t i = 0; i < nt; ++i) {
                if (strcmp(gguf_get_tensor_name(g.ctx, i), name) == 0) { tid = i; break; }
            }
            if (tid < 0) {
                fprintf(stderr, "agnes: PLE GGUF missing tensor %s\n", name);
                return false;
            }
            shard_off[s] = (uint64_t) gguf_get_tensor_abs_offset(g.ctx, tid);
        }
        fd = ::open(ple_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0) { close(fd); fd = -1; return false; }
        file_size = (size_t) st.st_size;
        base = (uint8_t *) mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { base = nullptr; close(fd); fd = -1; return false; }
        madvise(base, file_size, MADV_RANDOM);
        start_pool();
        enabled = true;
        fprintf(stderr, "agnes: PLE SSD-mmap enabled: %s (%.2f GB, 128 Q8_0 shards, %d-thread NCQ)\n",
                ple_path.c_str(), double(file_size) / 1e9, N_WORKERS);
        return true;
    }

    static inline float fp16_to_f32(uint16_t h) {
        uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
        uint32_t exp  = (h >> 10) & 0x1fu;
        uint32_t mant = h & 0x3ffu;
        uint32_t u;
        if (exp == 0) {
            if (mant == 0) u = sign;
            else {
                exp = 1;
                while (!(mant & 0x400u)) { mant <<= 1; exp--; }
                mant &= 0x3ffu;
                u = sign | ((exp + 112) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            u = sign | 0x7f800000u | (mant << 13);
        } else {
            u = sign | ((exp + 112) << 23) | (mant << 13);
        }
        float f;
        memcpy(&f, &u, sizeof(f));
        return f;
    }

    inline void dequant_row(int64_t row, float * dst_h) const {
        const int shard = int(row / ROWS_PER_SHARD);
        const int64_t local_row = row % ROWS_PER_SHARD;
        const uint8_t * src = base + shard_off[shard] + size_t(local_row) * ROW_BYTES;
        for (int b = 0; b < ROW_BLOCKS; ++b) {
            const uint8_t * blk = src + b * 34;
            uint16_t d16;
            memcpy(&d16, blk, 2);
            const float d = fp16_to_f32(d16);
            const int8_t * qs = reinterpret_cast<const int8_t *>(blk + 2);
            float * o = dst_h + b * 32;
            for (int j = 0; j < 32; ++j) o[j] = d * float(qs[j]);
        }
    }

    // Stateless lookup with explicit (p0, p1) predecessor tokens (does NOT mutate prev_tok!)
    // Safe to run in std::async while GPUs execute DFlash2 draft or Verify Layer 0!
    void lookup_tokens_with_prev(const int32_t * ids, int n_tok, float * out, int32_t p0, int32_t p1) {
        if (!enabled) {
            memset(out, 0, size_t(n_tok) * D * sizeof(float));
            return;
        }
        int64_t hist_s[2 + 8];
        std::vector<int64_t> hist_v;
        int64_t * hist = (n_tok <= 8) ? hist_s : (hist_v.resize(2 + n_tok), hist_v.data());
        hist[0] = p0;
        hist[1] = p1;
        for (int i = 0; i < n_tok; ++i) hist[2 + i] = ids[i];

        int seg_s[2 + 8];
        std::vector<int> seg_v;
        int * seg_start = (n_tok <= 8) ? seg_s : (seg_v.resize(2 + n_tok), seg_v.data());
        int last_eos = -1;
        for (int p = 0; p < 2 + n_tok; ++p) {
            seg_start[p] = last_eos + 1;
            if (hist[p] == eos_id) last_eos = p;
        }

        int64_t rows_s[8 * PLE_HEADS];
        std::vector<int64_t> rows_v;
        int64_t * rows = (n_tok <= 8) ? rows_s : (rows_v.resize(size_t(n_tok) * PLE_HEADS), rows_v.data());
        for (int t = 0; t < n_tok; ++t) {
            const int p = 2 + t;
            const int pos_in_seg = p - seg_start[p];
            const int64_t s0 = hist[p];
            const int64_t s1 = (pos_in_seg >= 1) ? hist[p - 1] : int64_t(eos_id);
            const int64_t s2 = (pos_in_seg >= 2) ? hist[p - 2] : int64_t(eos_id);
            const int64_t mix2 = (s0 * multipliers[0]) ^ (s1 * multipliers[1]);
            const int64_t mix3 = mix2 ^ (s2 * multipliers[2]);
            for (int h = 0; h < PLE_HEADS; ++h) {
                const int64_t mixed = (h < PLE_HEADS_PER) ? mix2 : mix3;
                const int64_t mod = head_vocab_sizes[h];
                int64_t rem = mixed % mod;
                if (rem < 0) rem += mod;
                rows[size_t(t) * PLE_HEADS + h] = rem + head_offsets[h];
            }
        }

        const int total_jobs = n_tok * PLE_HEADS;
        if (n_tok <= 8) {
            run_parallel([&](int w) {
                for (int idx = w; idx < total_jobs; idx += N_WORKERS) {
                    const int t = idx / PLE_HEADS;
                    const int h = idx % PLE_HEADS;
                    dequant_row(rows[idx], out + size_t(t) * D + h * PLE_HDIM);
                }
            });
            return;
        }

        struct req_pair { int64_t row; int slot; };
        std::vector<req_pair> pairs(total_jobs);
        for (int idx = 0; idx < total_jobs; ++idx) pairs[idx] = { rows[idx], idx };
        std::sort(pairs.begin(), pairs.end(), [](const req_pair & a, const req_pair & b) {
            return a.row < b.row;
        });

        std::vector<int> uniq_starts;
        uniq_starts.reserve(total_jobs);
        for (int i = 0; i < total_jobs; ) {
            uniq_starts.push_back(i);
            const int64_t r = pairs[i].row;
            while (i < total_jobs && pairs[i].row == r) ++i;
        }
        uniq_starts.push_back(total_jobs);
        const int n_uniq = int(uniq_starts.size()) - 1;

        run_parallel([&](int w) {
            const int u0 = (n_uniq * w) / N_WORKERS;
            const int u1 = (n_uniq * (w + 1)) / N_WORKERS;
            for (int u = u0; u < u1; ++u) {
                const int i0 = uniq_starts[u], i1 = uniq_starts[u + 1];
                const int first_slot = pairs[i0].slot;
                float * first_dst = out + size_t(first_slot / PLE_HEADS) * D + (first_slot % PLE_HEADS) * PLE_HDIM;
                dequant_row(pairs[i0].row, first_dst);
                for (int i = i0 + 1; i < i1; ++i) {
                    const int sl = pairs[i].slot;
                    float * dst = out + size_t(sl / PLE_HEADS) * D + (sl % PLE_HEADS) * PLE_HDIM;
                    memcpy(dst, first_dst, PLE_HDIM * sizeof(float));
                }
            }
        });
    }

    void lookup_tokens(const int32_t * ids, int n_tok, float * out) {
        if (!enabled) {
            memset(out, 0, size_t(n_tok) * D * sizeof(float));
            return;
        }
        const int32_t p0 = prev_tok[0], p1 = prev_tok[1];
        if (n_tok >= 2) {
            prev_tok[0] = ids[n_tok - 2];
            prev_tok[1] = ids[n_tok - 1];
        } else if (n_tok == 1) {
            prev_tok[0] = p1;
            prev_tok[1] = ids[0];
        }
        lookup_tokens_with_prev(ids, n_tok, out, p0, p1);
    }
};

} // namespace agnes
