// Model loader: plans placement, allocates, then streams and repacks each tensor.
#include "loader.h"
#include "repack.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <functional>
#include <future>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); return false; } } while (0)

bool qz_loader::plan(const qz_gguf & g, int card) {
    if (!g.ctx) return false;
    const int64_t nt = gguf_get_n_tensors(g.ctx);
    ts.resize(nt);
    raw_off.resize(nt);
    file_of.resize(nt);
    need_bytes = 0;
    host_bytes = 0;
    for (int64_t t = 0; t < nt; t++) {
        ts[t].name = gguf_get_tensor_name(g.ctx, t);
        ts[t].type = gguf_get_tensor_type(g.ctx, t);
        const int64_t * ne = gguf_get_tensor_ne(g.ctx, t);
        for (int d = 0; d < GGML_MAX_DIMS; d++) ts[t].ne[d] = ne[d] > 0 ? ne[d] : 1;
        ts[t].ne0 = ne[0];
        ts[t].ne1 = 1;                      // rows: dims past ne0, conv weights are 4-D
        for (int d = 1; d < GGML_MAX_DIMS; d++) ts[t].ne1 *= ne[d] > 0 ? ne[d] : 1;
        raw_off[t] = gguf_get_tensor_abs_offset(g.ctx, t);   // within its file (a split GGUF has several)
        file_of[t] = gguf_get_tensor_file(g.ctx, t);
        ts[t].src_ne0 = ts[t].ne0;
        ts[t].src_ne1 = ts[t].ne1;
        ts[t].slice = {};
        if (card >= 0 && slice && slice(ts[t].name.c_str(), card, ts[t].ne1, ts[t].slice)) {
            if (ts[t].type != GGML_TYPE_Q8_0 && ts[t].type != GGML_TYPE_MXFP4 &&
                ts[t].type != GGML_TYPE_F32 && ts[t].type != GGML_TYPE_BF16 && ts[t].type != GGML_TYPE_F16) {
                fprintf(stderr, "qz_loader: cannot slice %s (type)\n", ts[t].name.c_str()); return false;
            }
            const int64_t cu = (ts[t].type == GGML_TYPE_Q8_0 || ts[t].type == GGML_TYPE_MXFP4) ? 32 : 1;
            if (!ts[t].slice.cols.empty()) ts[t].ne0 = (int64_t) ts[t].slice.cols.size() * cu;
            if (!ts[t].slice.rows.empty()) ts[t].ne1 = (int64_t) ts[t].slice.rows.size();
            for (int32_t r : ts[t].slice.rows) if ((r < 0 && r != QZ_SLICE_ZERO) || r >= ts[t].src_ne1) { fprintf(stderr, "qz_loader: bad row map %s\n", ts[t].name.c_str()); return false; }
            for (int32_t cc : ts[t].slice.cols) if (cc < 0 || cc * cu >= ts[t].src_ne0) { fprintf(stderr, "qz_loader: bad col map %s\n", ts[t].name.c_str()); return false; }
        }
        ts[t].vstride = ts[t].ne0;
        ts[t].shared = skip && skip(ts[t].name.c_str());
        ts[t].host = !ts[t].shared && host && host(ts[t].name.c_str());
        if (!ts[t].shared) (ts[t].host ? host_bytes : need_bytes) += ts[t].bytes();
    }
    return true;
}

namespace {

struct weight_file {
    int fd = -1;
    const uint8_t * data = nullptr;
    size_t size = 0;
    size_t discarded = 0;

    ~weight_file() {
        if (data) munmap(const_cast<uint8_t *>(data), size);
        if (fd >= 0) close(fd);
    }

    bool open_map(const std::string & path) {
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat info;
        if (fd < 0 || fstat(fd, &info) != 0 || info.st_size <= 0) {
            fprintf(stderr, "qz_loader: cannot open or size %s\n", path.c_str());
            return false;
        }
        size = (size_t) info.st_size;
        void * map = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map == MAP_FAILED) {
            fprintf(stderr, "qz_loader: cannot map %s\n", path.c_str());
            return false;
        }
        // Tensor order follows file offsets. Let the kernel use a larger
        // read-ahead window while discard_through releases consumed pages.
        (void) posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
        data = (const uint8_t *) map;
        return true;
    }

    // Drop only pages all destinations have finished reading. Retain the
    // kernel's read-ahead beyond this point for upcoming tensors.
    void discard_through(size_t end) {
        if (end <= discarded) return;
        const size_t len = end - discarded;
        madvise(const_cast<uint8_t *>(data) + discarded, len, MADV_DONTNEED);
        posix_fadvise(fd, (off_t) discarded, (off_t) len, POSIX_FADV_DONTNEED);
        discarded = end;
    }
    void discard_before(size_t offset, size_t page) {
        if (!page) return;
        const size_t consumed = offset / page * page;
        const size_t batch = (size_t) 256 << 20;
        if (consumed > discarded && consumed - discarded >= batch)
            discard_through(consumed);
    }

};

using load_clock = std::chrono::steady_clock;
using load_seconds = std::chrono::duration<double>;

struct allocation_timing {
    load_seconds host{};
    load_seconds vram{};
    load_seconds staging{};
    load_seconds host_wait{};
};

struct load_pool {
    unsigned n = 1;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::vector<std::thread> workers;
    const std::function<void(unsigned, unsigned)> * task = nullptr;
    uint64_t gen = 0;
    unsigned pending = 0;
    bool stop = false;

    load_pool() {
        unsigned want = std::thread::hardware_concurrency();
        if (want == 0) want = 1;
        if (want > 16) want = 16;
        if (const char * env = std::getenv("QZ_LOAD_THREADS")) {
            char * end = nullptr;
            long v = std::strtol(env, &end, 10);
            if (end != env && v >= 1) want = (unsigned) std::min<long>(v, 64);
        }
        workers.reserve(want > 1 ? want - 1 : 0);
        for (unsigned w = 0; w + 1 < want; w++) {
            try {
                workers.emplace_back([this, w]() {
                    uint64_t my_gen = 0;
                    for (;;) {
                        const std::function<void(unsigned, unsigned)> * fn = nullptr;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                            if (stop) return;
                            my_gen = gen;
                            fn = task;
                        }
                        (*fn)(w, n);
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            if (--pending == 0) cv_done.notify_one();
                        }
                    }
                });
            } catch (const std::system_error &) {
                break;
            }
        }
        n = (unsigned) workers.size() + 1;
    }

    ~load_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) if (t.joinable()) t.join();
    }

    template <typename F>
    void parallel(F && fn) {
        if (n <= 1) {
            fn(0u, 1u);
            return;
        }
        std::function<void(unsigned, unsigned)> bound(std::forward<F>(fn));
        {
            std::lock_guard<std::mutex> lk(mu);
            task = &bound;
            pending = n - 1;
            ++gen;
        }
        cv_work.notify_all();
        bound(n - 1, n);
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return pending == 0; });
            task = nullptr;
        }
    }
};

bool pin_host_weight(qz_dev_tensor & t) {
    // Mapped and portable so every GPU can read the owner's copy.
    const unsigned flags = hipHostMallocPortable | hipHostMallocMapped;
    if (t.type == GGML_TYPE_Q8_0) {
        CHECK(qz_host_alloc(&t.vals, (size_t)(t.vstride * t.ne1), flags));
        CHECK(qz_host_alloc(&t.scal, (size_t)(t.ne0 * t.ne1 / 16), flags));
    } else if (t.type == GGML_TYPE_MXFP4) {
        CHECK(qz_host_alloc(&t.vals, (size_t)((t.ne0 / 2) * t.ne1), flags));
        CHECK(qz_host_alloc(&t.scal, (size_t)((t.ne0 / 32) * t.ne1), flags));
    } else {
        CHECK(qz_host_alloc(&t.vals, (size_t) t.bytes(), flags));
    }
    return true;
}

struct host_weight_job {
    qz_dev_tensor * tensor;
    int dev;
    std::promise<bool> ready;
};

bool allocate_vram_weights(qz_loader & L, allocation_timing * timing) {
    auto & ts = L.ts;
    const int64_t nt = (int64_t) ts.size();
    // allocate big-first so the pool fragments cleanly
    std::vector<int64_t> order(nt);
    for (int64_t i = 0; i < nt; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return ts[a].bytes() > ts[b].bytes();
    });
    for (int64_t oi : order) {
        qz_dev_tensor & t = ts[oi];
        if (t.shared || t.host) continue;
        const char * role = t.name == "token_embd.weight" ? "embd" : t.name == "output.weight" ? "head" : "weights";
        const auto start = timing ? load_clock::now() : load_clock::time_point{};
        if (t.type == GGML_TYPE_Q8_0) {
            CHECK(qz_dmalloc(&t.vals, (size_t)(t.vstride * t.ne1), role));
            CHECK(qz_dmalloc(&t.scal, (size_t)(t.ne0 * t.ne1 / 16), role));
        } else if (t.type == GGML_TYPE_MXFP4) {
            CHECK(qz_dmalloc(&t.vals, (size_t)((t.ne0 / 2) * t.ne1), role));
            CHECK(qz_dmalloc(&t.scal, (size_t)((t.ne0 / 32) * t.ne1), role));
        } else {
            CHECK(qz_dmalloc(&t.vals, (size_t) t.bytes(), role));
        }
        if (timing) timing->vram += load_clock::now() - start;
    }
    return true;
}

// A failed group must release the weights allocated before the failure.
struct weight_rollback {
    const std::vector<qz_load_target> & targets;
    size_t started = 0;

    ~weight_rollback() {
        for (size_t i = 0; i < started; i++) {
            const auto & target = targets[i];
            if (hipSetDevice(target.dev) != hipSuccess) continue;
            for (auto & d : target.loader->ts) {
                if (d.shared) continue;
                if (d.host) {
                    if (d.vals) (void) qz_host_free(d.vals);
                    if (d.scal) (void) qz_host_free(d.scal);
                } else {
                    (void) qz_dfree(d.vals);
                    (void) qz_dfree(d.scal);
                }
                d.vals = d.scal = nullptr;
            }
        }
    }
};

struct weight_upload {
    static constexpr size_t CHUNK = (size_t) 64 << 20;
    int dev = -1;
    uint8_t * pin[2] = {};
    hipEvent_t ev[2] = {};
    hipStream_t st = nullptr;
    int cur = 0;

    ~weight_upload() {
        if (dev < 0 || hipSetDevice(dev) != hipSuccess) return;
        if (st) (void) hipStreamSynchronize(st);
        if (st) (void) hipStreamDestroy(st);
        for (int i = 0; i < 2; i++) {
            if (ev[i]) (void) hipEventDestroy(ev[i]);
            if (pin[i]) (void) hipHostFree(pin[i]);
        }
    }

    bool init(int device) {
        dev = device;
        CHECK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
        for (int i = 0; i < 2; i++) {
            CHECK(hipHostMalloc((void **) &pin[i], CHUNK, hipHostMallocDefault));
            CHECK(hipEventCreateWithFlags(&ev[i], hipEventDisableTiming));
            CHECK(hipEventRecord(ev[i], st));
        }
        return true;
    }

    bool stage(qz_dev_tensor & d, weight_file & file, size_t off, size_t discard_page, load_pool & pool) {
        const uint8_t * src = file.data + off;
        auto take = [&]() -> uint8_t * {
            cur ^= 1;
            return hipEventSynchronize(ev[cur]) == hipSuccess ? pin[cur] : nullptr;
        };
        auto submit = [&](void * dst, const void * from, size_t n) {
            return hipMemcpyAsync(dst, from, n, hipMemcpyDefault, st) == hipSuccess;
        };
        const int64_t K = d.ne0, N = d.ne1, VS = d.vstride;
        const bool sliced = !d.slice.rows.empty() || !d.slice.cols.empty();
        if (sliced && d.type == GGML_TYPE_F32) {
            // small tensors (conv1d, dt_bias, ssm_a): one staging buffer
            const float * floats = (const float *) src;
            if (!d.host && (size_t) d.bytes() > CHUNK) {
                fprintf(stderr, "f32 slice too big %s\n", d.name.c_str());
                return false;
            }
            float * buf = d.host ? (float *) d.vals : (float *) take();
            if (!buf) return false;
            for (int64_t r = 0; r < N; r++) {
                const int64_t sr = d.slice.rows.empty() ? r : d.slice.rows[r];
                for (int64_t k = 0; k < K; k++) {
                    const int64_t sc = d.slice.cols.empty() ? k : d.slice.cols[k];
                    buf[r * K + k] = sr < 0 ? 0.f : floats[sr * d.src_ne0 + sc];
                }
            }
            return d.host || (submit(d.vals, buf, (size_t) d.bytes()) &&
                              hipEventRecord(ev[cur], st) == hipSuccess);
        }
        auto touch_pages = [](const uint8_t * p, size_t len) {
            volatile uint8_t acc = 0;
            for (size_t o = 0; o < len; o += 4096) acc ^= p[o];
            if (len) acc ^= p[len - 1];
            (void) acc;
        };
        if (sliced && (d.type == GGML_TYPE_BF16 || d.type == GGML_TYPE_F16)) {
            const uint16_t * src16 = (const uint16_t *) src;
            const auto & cols = d.slice.cols;
            const bool contiguous = std::adjacent_find(cols.begin(), cols.end(),
                    [](int32_t a, int32_t b) { return b != a + 1; }) == cols.end();
            const int64_t col_off = cols.empty() ? 0 : (int64_t) cols.front();
            const int64_t row_bytes = K * 2;
            const int64_t batch = std::max<int64_t>(1, std::min<int64_t>(N, (int64_t)(CHUNK / (size_t) row_bytes)));
            for (int64_t r = 0; r < N; r += batch) {
                const int64_t nr = std::min(batch, N - r);
                auto * dst = (uint8_t *) d.vals + r * row_bytes;
                uint8_t * buf = d.host ? dst : take();
                if (!buf) return false;
                uint16_t * out16 = (uint16_t *) buf;
                auto copy_range = [&](int64_t i0, int64_t i1) {
                    for (int64_t i = i0; i < i1; i++) {
                        const int64_t sr = d.slice.rows.empty() ? r + i : d.slice.rows[r + i];
                        if (sr == QZ_SLICE_ZERO) {
                            memset(out16 + i * K, 0, (size_t) row_bytes);
                            continue;
                        }
                        const uint16_t * srow = src16 + sr * d.src_ne0;
                        if (contiguous) {
                            memcpy(out16 + i * K, srow + col_off, (size_t) row_bytes);
                        } else {
                            for (int64_t k = 0; k < K; k++) out16[i * K + k] = srow[cols[k]];
                        }
                    }
                };
                if (pool.n > 1 && nr >= 64 && nr * row_bytes >= (int64_t)(256 * 1024)) {
                    if (d.slice.rows.empty()) {
                        touch_pages(src + r * d.src_ne0 * 2, (size_t)(nr * d.src_ne0 * 2));
                    } else {
                        for (int64_t i = 0; i < nr; i++) {
                            const int64_t sr = d.slice.rows[r + i];
                            if (sr != QZ_SLICE_ZERO) touch_pages(src + sr * d.src_ne0 * 2, (size_t)(d.src_ne0 * 2));
                        }
                    }
                    pool.parallel([&](unsigned w, unsigned nw) {
                        const int64_t i0 = (nr * (int64_t) w) / (int64_t) nw;
                        const int64_t i1 = (nr * (int64_t)(w + 1)) / (int64_t) nw;
                        if (i1 > i0) copy_range(i0, i1);
                    });
                } else {
                    copy_range(0, nr);
                }
                if (d.slice.rows.empty()) file.discard_before(off + (size_t)(r + nr) * (size_t)(d.src_ne0 * 2), discard_page);
                if (d.host) continue;
                if (!submit(dst, buf, (size_t)(nr * row_bytes))) return false;
                CHECK(hipEventRecord(ev[cur], st));
            }
            return true;
        }
        if (d.type == GGML_TYPE_MXFP4) {
            const int64_t src_raw = (d.src_ne0 / 32) * 17;
            const int64_t vrow = K / 2;
            const int64_t srow_b = K / 32;
            const int64_t batch = std::max<int64_t>(1, std::min<int64_t>(N, (int64_t)(CHUNK / (size_t)(vrow + srow_b))));
            const auto & cols = d.slice.cols;
            const bool contiguous = std::adjacent_find(cols.begin(), cols.end(),
                    [](int32_t a, int32_t b) { return b != a + 1; }) == cols.end();
            const size_t col_offset = cols.empty() ? 0 : (size_t) cols.front() * 17;
            for (int64_t r = 0; r < N; r += batch) {
                const int64_t nr = std::min(batch, N - r);
                auto * dst_vals = (uint8_t *) d.vals + r * vrow;
                auto * dst_scal = (uint8_t *) d.scal + r * srow_b;
                uint8_t * buf = d.host ? dst_vals : take();
                if (!buf) return false;
                uint32_t * vals = (uint32_t *) buf;
                uint8_t * scal = d.host ? dst_scal : (buf + nr * vrow);
                auto repack_range = [&](int64_t i0, int64_t i1) {
                    for (int64_t i = i0; i < i1; i++) {
                        const int64_t sr = d.slice.rows.empty() ? r + i : d.slice.rows[r + i];
                        if (sr == QZ_SLICE_ZERO) {
                            memset(vals + i * (vrow / 4), 0, (size_t) vrow);
                            memset(scal + i * srow_b, 0, (size_t) srow_b);
                            continue;
                        }
                        const uint8_t * srow = src + sr * src_raw;
                        uint32_t * row_vals = vals + i * (vrow / 4);
                        uint8_t * row_scales = scal + i * srow_b;
                        if (contiguous) {
                            qz_repack_row_mxfp4(srow + col_offset, (int) K, row_vals, row_scales);
                        } else {
                            for (size_t b = 0; b < cols.size(); b++)
                                qz_repack_mxfp4_block(srow + (size_t) cols[b] * 17, row_vals + b * 4, row_scales + b);
                        }
                    }
                };
                if (pool.n > 1 && nr >= 64 && nr * K >= (int64_t)(256 * 1024)) {
                    if (d.slice.rows.empty()) {
                        touch_pages(src + r * src_raw, (size_t)(nr * src_raw));
                    } else {
                        for (int64_t i = 0; i < nr; i++) {
                            const int64_t sr = d.slice.rows[r + i];
                            if (sr != QZ_SLICE_ZERO) touch_pages(src + sr * src_raw, (size_t) src_raw);
                        }
                    }
                    pool.parallel([&](unsigned w, unsigned nw) {
                        const int64_t i0 = (nr * (int64_t) w) / (int64_t) nw;
                        const int64_t i1 = (nr * (int64_t)(w + 1)) / (int64_t) nw;
                        if (i1 > i0) repack_range(i0, i1);
                    });
                } else {
                    repack_range(0, nr);
                }
                if (d.slice.rows.empty()) file.discard_before(off + (r + nr) * src_raw, discard_page);
                if (d.host) continue;
                if (!submit(dst_vals, vals, (size_t)(nr * vrow)) ||
                    !submit(dst_scal, scal, (size_t)(nr * srow_b))) return false;
                CHECK(hipEventRecord(ev[cur], st));
            }
            return true;
        }
        if (d.type != GGML_TYPE_Q8_0) {
            const size_t nb = (size_t) d.bytes();
            for (size_t o = 0; o < nb; o += CHUNK) {
                const size_t n = std::min(CHUNK, nb - o);
                auto * dst = (uint8_t *) d.vals + o;
                uint8_t * buf = d.host ? dst : take();
                if (!buf) return false;
                if (pool.n > 1 && n >= ((size_t) 4 << 20)) {
                    // Fault pages sequentially on one thread to preserve kernel read-ahead on cold storage.
                    touch_pages(src + o, n);
                    const size_t blk = 65536;
                    const size_t nblk = (n + blk - 1) / blk;
                    pool.parallel([&](unsigned w, unsigned nw) {
                        const size_t b0 = (nblk * w) / nw;
                        const size_t b1 = (nblk * (w + 1)) / nw;
                        const size_t s0 = b0 * blk;
                        const size_t s1 = std::min(n, b1 * blk);
                        if (s1 > s0) memcpy(buf + s0, src + o + s0, s1 - s0);
                    });
                } else {
                    memcpy(buf, src + o, n);
                }
                file.discard_before(off + o + n, discard_page);
                if (d.host) continue;
                if (!submit(dst, buf, n)) return false;
                CHECK(hipEventRecord(ev[cur], st));
            }
            return true;
        }
        // Q8_0: repack selected blocks directly into the pinned values and
        // scales. A contiguous column slice is just a narrower source row.
        const int64_t src_raw = (d.src_ne0 / 32) * 34;
        const int64_t batch = std::max<int64_t>(1, std::min<int64_t>(N, (int64_t)(CHUNK / (size_t)(VS + K / 16))));
        const auto & cols = d.slice.cols;
        const bool contiguous = std::adjacent_find(cols.begin(), cols.end(),
                [](int32_t a, int32_t b) { return b != a + 1; }) == cols.end();
        const size_t col_offset = cols.empty() ? 0 : (size_t) cols.front() * 34;
        for (int64_t r = 0; r < N; r += batch) {
            const int64_t nr = std::min(batch, N - r);
            auto * dst_vals = (uint8_t *) d.vals + r * VS;
            auto * dst_scal = (uint8_t *) d.scal + r * K / 16;
            // Host tensors already have a CPU-writable pinned destination.
            uint8_t * buf = d.host ? dst_vals : take();
            if (!buf) return false;
            uint32_t * vals = (uint32_t *) buf;
            uint16_t * scal = (uint16_t *)(d.host ? dst_scal : buf + nr * VS);
            if (VS != K) memset(buf, 0, (size_t)(nr * VS));
            auto repack_range = [&](int64_t i0, int64_t i1) {
                for (int64_t i = i0; i < i1; i++) {
                    const int64_t sr = d.slice.rows.empty() ? r + i : d.slice.rows[r + i];
                    if (sr == QZ_SLICE_ZERO) {
                        memset(vals + i * (VS / 4), 0, (size_t) K);
                        memset(scal + i * (K / 32), 0, (size_t)(K / 16));
                        continue;
                    }
                    const uint8_t * srow = src + sr * src_raw;
                    uint32_t * row_vals = vals + i * (VS / 4);
                    uint16_t * row_scales = scal + i * (K / 32);
                    if (contiguous) {
                        qz_repack_row_q8(srow + col_offset, (int) K, row_vals, row_scales);
                    } else {
                        for (size_t b = 0; b < cols.size(); b++)
                            qz_repack_q8_block(srow + (size_t) cols[b] * 34, row_vals + b * 8, row_scales + b);
                    }
                }
            };
            if (pool.n > 1 && nr >= 64 && nr * K >= (int64_t)(256 * 1024)) {
                // Fault source pages sequentially on one thread before fanning out repack.
                if (d.slice.rows.empty()) {
                    touch_pages(src + r * src_raw, (size_t)(nr * src_raw));
                } else {
                    for (int64_t i = 0; i < nr; i++) {
                        const int64_t sr = d.slice.rows[r + i];
                        if (sr != QZ_SLICE_ZERO) touch_pages(src + sr * src_raw, (size_t) src_raw);
                    }
                }
                pool.parallel([&](unsigned w, unsigned nw) {
                    const int64_t i0 = (nr * (int64_t) w) / (int64_t) nw;
                    const int64_t i1 = (nr * (int64_t)(w + 1)) / (int64_t) nw;
                    if (i1 > i0) repack_range(i0, i1);
                });
            } else {
                repack_range(0, nr);
            }
            if (d.slice.rows.empty()) file.discard_before(off + (r + nr) * src_raw, discard_page);
            if (d.host) continue;
            if (!submit(dst_vals, vals, (size_t)(nr * VS)) ||
                !submit(dst_scal, scal, (size_t)(nr * K / 16))) return false;
            CHECK(hipEventRecord(ev[cur], st));
        }
        return true;
    }
};

} // namespace

bool qz_loader::load(const char * path, const qz_gguf & g, int dev, int card) {
    return qz_load_weights(path, g, {{this, dev, card}});
}

bool qz_load_weights(const char * path, const qz_gguf & g, const std::vector<qz_load_target> & targets) {
    if (!g.ctx || targets.empty()) return false;
    const auto start = load_clock::now();
    for (const auto & target : targets)
        if (!target.loader->plan(g, target.card)) return false;

    const qz_loader & layout = *targets.front().loader;
    const size_t nt = layout.ts.size();
    std::vector<std::string> paths = g.ctx->files;
    if (paths.empty()) paths.push_back(path);
    std::vector<weight_file> files(paths.size());
    for (size_t i = 0; i < paths.size(); i++)
        if (!files[i].open_map(paths[i])) return false;

    std::vector<size_t> order(nt);
    std::vector<size_t> source_bytes(nt);
    for (size_t t = 0; t < nt; t++) {
        order[t] = t;
        const auto & d = layout.ts[t];
        const double bs = (double) ggml_type_size(d.type) / ggml_blck_size(d.type);
        const uint64_t bytes = (uint64_t)((double) d.src_ne0 * d.src_ne1 * bs);
        const uint64_t off = layout.raw_off[t];
        const uint32_t fi = layout.file_of[t];
        if (fi >= files.size() || off > files[fi].size || bytes > files[fi].size - off) {
            fprintf(stderr, "qz_loader: %s exceeds %s: truncated file?\n",
                    d.name.c_str(), fi < paths.size() ? paths[fi].c_str() : "unknown shard");
            return false;
        }
        source_bytes[t] = bytes;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (layout.file_of[a] != layout.file_of[b]) return layout.file_of[a] < layout.file_of[b];
        return layout.raw_off[a] < layout.raw_off[b];
    });

    const auto alloc_start = load_clock::now();
    const bool log_timing = qz_env_on("QZ_LOAD_TIMING");
    allocation_timing timing;
    size_t total = 0;
    weight_rollback rollback{targets};
    std::vector<weight_upload> uploads(targets.size());
    for (size_t i = 0; i < targets.size(); i++) {
        const auto & target = targets[i];
        qz_loader & L = *target.loader;
        CHECK(hipSetDevice(target.dev));
        CHECK(hipMemGetInfo(&L.free_before, &total));
        if ((size_t) L.need_bytes > L.free_before) {
            fprintf(stderr, "qz_loader: weights do not fit on device %d\n", target.dev);
            return false;
        }
        ++rollback.started;
        if (!allocate_vram_weights(L, log_timing ? &timing : nullptr)) return false;
        const auto staging_start = log_timing ? load_clock::now() : load_clock::time_point{};
        if (!uploads[i].init(target.dev)) return false;
        if (log_timing) timing.staging += load_clock::now() - staging_start;
    }

    // Publish each host tensor as soon as its allocation completes. The
    // worker follows file order, so an early embedding can stream while the
    // much larger table in a later shard is still being pinned.
    std::vector<host_weight_job> host_jobs;
    for (size_t t : order) {
        for (const auto & target : targets) {
            auto & d = target.loader->ts[t];
            if (d.host && !d.shared) host_jobs.push_back({&d, target.dev, {}});
        }
    }
    std::vector<std::future<bool>> host_ready;
    host_ready.reserve(host_jobs.size());
    for (auto & job : host_jobs) host_ready.push_back(job.ready.get_future());
    auto pin_host = [&]() {
        bool ok = true;
        for (auto & job : host_jobs) {
            if (ok) {
                const auto start_pin = log_timing ? load_clock::now() : load_clock::time_point{};
                const hipError_t error = hipSetDevice(job.dev);
                ok = error == hipSuccess && pin_host_weight(*job.tensor);
                if (!ok) fprintf(stderr, "qz_loader: unable to pin %s for device %d (%s)\n",
                                 job.tensor->name.c_str(), job.dev,
                                 error == hipSuccess ? "allocation failed" : hipGetErrorString(error));
                if (log_timing) timing.host += load_clock::now() - start_pin;
            }
            job.ready.set_value(ok);
        }
    };
    // This future outlives the streaming loop and joins on early returns,
    // before device and host buffers are freed by the rollback guard.
    std::future<void> host_worker;
    if (!host_jobs.empty()) {
        try {
            host_worker = std::async(std::launch::async, pin_host);
        } catch (const std::system_error &) {
            pin_host();
        }
    }

    load_pool pool;
    size_t next_host_job = 0;
    const auto stream_start = load_clock::now();
    const bool drop_cache = !qz_env_on("QZ_KEEP_PAGECACHE");
    const long page_size = sysconf(_SC_PAGESIZE);
    const size_t page = drop_cache && page_size > 0 ? (size_t) page_size : 0;
    for (size_t j = 0; j < nt; j++) {
        const size_t t = order[j];
        weight_file & file = files[layout.file_of[t]];
        const size_t off = layout.raw_off[t];
        // Use the next tensor's start as the watermark, so padding and any
        // overlap in source ranges cannot evict pages a later tensor needs.
        file.discard_before(off, page);
        // Large host embeddings have one reader. Reclaim their consumed pages
        // during the upload, provided the next tensor cannot overlap them.
        const bool overlaps = j + 1 < nt && layout.file_of[order[j + 1]] == layout.file_of[t] &&
                              layout.raw_off[order[j + 1]] < off + source_bytes[t];
        const auto readers = std::count_if(targets.begin(), targets.end(), [t](const qz_load_target & target) {
            return !target.loader->ts[t].shared;
        });
        const size_t discard_page = readers == 1 && !overlaps ? page : 0;
        for (size_t i = 0; i < targets.size(); i++) {
            auto & d = targets[i].loader->ts[t];
            if (d.shared) continue;
            if (d.host) {
                const auto wait_start = log_timing ? load_clock::now() : load_clock::time_point{};
                if (!host_ready[next_host_job++].get()) return false;
                if (log_timing) timing.host_wait += load_clock::now() - wait_start;
            }
            CHECK(hipSetDevice(targets[i].dev));
            if (!uploads[i].stage(d, file, off, discard_page, pool)) {
                fprintf(stderr, "qz_loader: streaming %s to device %d failed\n", d.name.c_str(), targets[i].dev);
                return false;
            }
        }
    }
    if (host_worker.valid()) host_worker.get();
    const auto drain_start = load_clock::now();
    if (drop_cache)
        for (auto & file : files) file.discard_through(file.size);
    for (size_t i = 0; i < targets.size(); i++) {
        CHECK(hipSetDevice(targets[i].dev));
        CHECK(hipStreamSynchronize(uploads[i].st));
        CHECK(hipMemGetInfo(&targets[i].loader->free_after, &total));
    }
    uploads.clear();
    rollback.started = 0;
    const auto end = load_clock::now();
    if (log_timing) {
        fprintf(stderr, "qz_loader: %.3f s plan/map, %.3f s allocate, %.3f s stream, %.3f s drain/cleanup\n",
                load_seconds(alloc_start - start).count(), load_seconds(stream_start - alloc_start).count(),
                load_seconds(drain_start - stream_start).count(), load_seconds(end - drain_start).count());
        fprintf(stderr, "qz_loader: allocation breakdown: %.3f s pinned host weights, %.3f s VRAM weights, %.3f s upload buffers and streams, %.3f s waiting for host weights\n",
                timing.host.count(), timing.vram.count(), timing.staging.count(), timing.host_wait.count());
    }
    for (const auto & target : targets) target.loader->load_seconds = load_seconds(end - start).count();
    return true;
}

int64_t qz_loader::find(const char * name) const {
    for (size_t i = 0; i < ts.size(); i++)
        if (ts[i].name == name) return (int64_t) i;
    return -1;
}
