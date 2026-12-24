// Image input (--mmproj). The encoder runs on the two cards in the prompt workspace
// (m5_vision.h), or in a CPU process (vision/mtmd_client.h). The rows stay in pinned host
// memory, read by the cards like the token embedding, so images take no VRAM either way.
// Included inside namespace m5.
#pragma once
#if QZ_NC == 2
#include "m5_vision.h"
#endif

struct image_store {
    struct image { uint64_t hash = 0, use = 0; int id = 0; std::vector<float> rows; };
    qz_mtmd encoder;
#if QZ_NC == 2
    vit::encoder cards;
#endif
    bool on = false, on_cpu = true;
    std::mutex encoding;            // one image at a time
    mutable std::mutex mu;          // the cache: image_add runs beside a generate
    std::vector<image> cache;
    uint64_t clock = 0;
    int next_id = 0;
    std::atomic<double> last_ms{0.0};
    float * pinned = nullptr;       // the current prompt's rows, at the address the cards use
    size_t capacity = 0;
    std::vector<int> loaded;        // the images in it, in order

    ~image_store() { release(); }
    void release() {
        if (pinned) {
            qz_mem_host_del(pinned);
            (void) qz_host_free(pinned);
        }
        pinned = nullptr;
        capacity = 0;
        loaded.clear();
    }

#if QZ_NC == 2
    static void rooms(ref_engine & e, vit::encoder::room (&r)[2]) {
        for (int c = 0; c < 2; ++c) {
            auto & k = e.card[c];
            r[c] = {k.arena, k.arena_bytes, k.live_from(), k.live_bytes()};
        }
    }
#endif

    bool attach(const char * mmproj, [[maybe_unused]] ref_engine & e) {
        if (on) return false;
        // By default the cards take the projector's full size. The CPU needs about 20 s for 1000 tokens.
        const int set = qz_env_int("QZ_IMG_MAX_TOKENS", 0), limit = set ? set : 1000;
        if (set < 0) { fprintf(stderr, "mistral5: QZ_IMG_MAX_TOKENS must be positive\n"); return false; }
#if QZ_NC == 2
        if (!qz_env_on("QZ_IMG_CPU")) {
            vit::encoder::room r[2];
            rooms(e, r);
            if (cards.load(mmproj, set, r)) {
                if (cards.width() != D) {
                    fprintf(stderr, "mistral5: projector width %d is not the model's %d\n", cards.width(), D);
                    cards.release();
                    return false;
                }
                fprintf(stderr, "mistral5: images on the two cards, at most %d tokens each\n", cards.limit());
                on_cpu = false;
                return on = true;
            }
        }
#endif
        if (!encoder.start(mmproj, limit)) return false;
        if (encoder.n_embd() != D) {
            fprintf(stderr, "mistral5: projector width %d is not the model's %d\n", encoder.n_embd(), D);
            return false;
        }
        fprintf(stderr, "mistral5: images on the CPU, at most %d tokens each\n", limit);
        return on = true;
    }

    static uint64_t hash_of(const void * bytes, size_t n) { return qz_pcache::owner_hash(bytes, n) ^ n; }

    int find(uint64_t hash, int & rows) {
        std::lock_guard<std::mutex> lock(mu);
        for (auto & im : cache) if (im.hash == hash) {
            im.use = ++clock;
            rows = int(im.rows.size()/D);
            return im.id;
        }
        return -1;
    }

    // The rows hold the breaks between lines of patches too, so the image counts as one line.
    // On the cards, only between two requests (images_on_cpu).
    int add(const void * bytes, size_t n, int & rows, [[maybe_unused]] ref_engine & e) {
        if (!on) return -1;
        const uint64_t hash = hash_of(bytes, n);
        std::lock_guard<std::mutex> one(encoding);
        last_ms = 0.0;
        if (const int id = find(hash, rows); id >= 0) return id;
        qz_mtmd_reply r;
        image im;
#if QZ_NC == 2
        if (!on_cpu) {
            const auto start = std::chrono::steady_clock::now();
            vit::encoder::room room[2];
            rooms(e, room);
            e.sync();
            if (!cards.encode(bytes, n, room, im.rows)) return -1;
            r.rows = int(im.rows.size()/D);
            r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        } else
#endif
        if (!encoder.encode(bytes, n, r, im.rows)) return -1;
        last_ms = r.ms;
        std::lock_guard<std::mutex> lock(mu);
        if (int(cache.size()) >= qz_img_cache_cap())
            cache.erase(std::min_element(cache.begin(), cache.end(),
                        [](const image & a, const image & b) { return a.use < b.use; }));
        im.hash = hash;
        im.use = ++clock;
        im.id = next_id++;
        rows = r.rows;
        cache.push_back(std::move(im));
        return cache.back().id;
    }

    // Replace each run of [IMG] with image_row ids and give its rows the image's content
    // as cache keys, bit 63 set so that no token has the same key. The cards are idle.
    bool place(std::vector<int32_t> & ids, std::vector<uint64_t> & keys, const int * images, int n_images) {
        auto fail = [](const char * what) { fprintf(stderr, "mistral5: %s\n", what); return false; };
        if (ids.back() == IMG) return fail("the prompt ends in an image");
        std::lock_guard<std::mutex> lock(mu);
        std::vector<const image *> use;
        size_t total = 0;
        for (int j = 0; j < n_images; ++j) {
            const auto it = std::find_if(cache.begin(), cache.end(), [&](const image & im) { return im.id == images[j]; });
            if (it == cache.end()) return fail("an image is not in the cache");
            use.push_back(&*it);
            total += it->rows.size()/D;
        }
        int run = 0, row = 0;
        for (size_t p = 0; p < ids.size();) {
            if (ids[p] != IMG) { ++p; continue; }
            size_t end = p;
            while (ids[end] == IMG) ++end;
            if (run == n_images || end-p != use[run]->rows.size()/D)
                return fail("the image tokens do not match the images");
            for (uint64_t i = 1; p < end; ++p, ++i) {
                uint64_t x = use[run]->hash + 0x9e3779b97f4a7c15ull*i;
                x ^= x >> 31; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 29;
                keys[p] = x | 1ull << 63;
                ids[p] = image_row(row++);
            }
            ++run;
        }
        if (run != n_images) return fail("more images than image tokens");
        const std::vector<int> want(images, images+n_images);
        if (want == loaded) return true;
        const size_t bytes = total*D*sizeof(float);
        if (bytes > capacity) {
            release();
            if (qz_host_alloc(reinterpret_cast<void **>(&pinned), bytes) != hipSuccess) {
                pinned = nullptr;
                return fail("no pinned host memory for the images");
            }
            capacity = bytes;
            qz_mem_host_add(pinned, qz_host_cpu(pinned), bytes, "images");
        }
        loaded.clear();
        auto * dst = static_cast<float *>(qz_host_cpu(pinned));
        for (const auto * im : use) dst = std::copy(im->rows.begin(), im->rows.end(), dst);
        loaded = want;
        return true;
    }
};
