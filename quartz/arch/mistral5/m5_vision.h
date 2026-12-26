// Image encoder on two or four cards (Pixtral, as llama.cpp's mtmd_graph_pixtral). It owns no
// VRAM: the projector stays in pinned host memory and its layers pass one at a time through
// the prompt workspace, which holds nothing but a few saved rows between two requests.
// Each card computes its share of heads and feed-forward columns. The cards add their
// partial sums in rank order. Included inside namespace m5.
#pragma once
#include "m5_vision_kernels.h"
#define VIT_HIP(call) ref_check((call), #call)

namespace vit {

struct picture {
    int across = 0, down = 0;      // patches
    std::vector<float> patches;    // [patch][PIXELS_PAD]
};

// The size llama.cpp gives an image: the longest edge at most `edge`, both edges a multiple
// of 28, the area at most `tokens` merged patches.
inline bool fit(int w, int h, int edge, int tokens, int & W, int & H) {
    if (w <= 0 || h <= 0) return false;
    const double ratio = double(std::max(w, h))/edge;
    if (ratio > 1.0) {
        w = std::max(1, int(std::nearbyint(w/ratio)));
        h = std::max(1, int(std::nearbyint(h/ratio)));
    }
    constexpr int al = PATCH*MERGE;
    const int most = tokens*al*al;
    const float s = float(std::min(edge, std::max(w, h)));
    const float scale = std::min(s/w, s/h);
    W = int(std::ceil(w*scale/float(al)))*al;
    H = int(std::ceil(h*scale/float(al)))*al;
    if (H*W > most) {
        const float beta = std::sqrt(float(h)*w/most);
        H = std::max(al, int(std::floor(h/beta/float(al)))*al);
        W = std::max(al, int(std::floor(w/beta/float(al)))*al);
    }
    if (int64_t(W)*H > most) {
        int & a = W > H ? W : H, & b = W > H ? H : W;
        a = std::max(al, most/b/al*al);
    }
    return true;
}

template<class F> void each(int n, F f) {
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    auto work = [&] { for (int i; (i = next++) < n;) f(i); };
    for (int t = std::min({n, 8, std::max(1, int(std::thread::hardware_concurrency())/2)}); t > 1; --t)
        pool.emplace_back(work);
    work();
    for (auto & t : pool) t.join();
}

// cv2.INTER_CUBIC on float pixels, no antialiasing or clipping (llama.cpp's
// resize_bicubic_opencv, with its order of additions), then normalized patches in
// (channel, y, x) order.
inline void cut(const unsigned char * rgb, int w, int h, int W, int H,
                const float (&mean)[3], const float (&std_)[3], picture & out) {
    struct filter { int at[4]; float w[4]; };
    auto filters = [](int in, int n) {
        std::vector<filter> r(n);
        const double scale = double(in)/n;
        constexpr float a = -0.75f;
        for (int i = 0; i < n; ++i) {
            const float pos = (i+0.5)*scale - 0.5;
            const int base = int(std::floor(pos));
            const float x = pos-base, y = 1.f-x;
            auto & f = r[i];
            for (int j = 0; j < 4; ++j) f.at[j] = std::max(0, std::min(base+j-1, in-1));
            f.w[0] = a*x*y*y;
            f.w[1] = ((a+2)*x - (a+3))*x*x + 1;
            f.w[2] = ((a+2)*y - (a+3))*y*y + 1;
            f.w[3] = 1 - f.w[0] - f.w[1] - f.w[2];
        }
        return r;
    };
    const bool same = w == W && h == H;
    const auto cols = filters(w, W), rows = filters(h, H);
    out.across = W/PATCH;
    out.down = H/PATCH;
    out.patches.assign(size_t(out.across)*out.down*PIXELS_PAD, 0.f);
    each(out.down, [&](int line) {
        for (int ky = 0; ky < PATCH; ++ky) for (int x = 0; x < W; ++x) {
            const int y = line*PATCH + ky;
            float v[3] = {};
            if (same) for (int c = 0; c < 3; ++c) v[c] = rgb[(size_t(y)*w+x)*3+c];
            else for (int j = 0; j < 4; ++j) for (int i = 0; i < 4; ++i) {
                const auto * p = rgb + (size_t(rows[y].at[j])*w + cols[x].at[i])*3;
                const float f = cols[x].w[i]*rows[y].w[j];
                for (int c = 0; c < 3; ++c) v[c] += p[c]*f;
            }
            float * d = out.patches.data() + (size_t(line)*out.across + x/PATCH)*PIXELS_PAD;
            for (int c = 0; c < 3; ++c)
                d[(c*PATCH+ky)*PATCH + x%PATCH] = (v[c]/255.f - mean[c])/std_[c];
        }
    });
}

class encoder {
    // Byte offsets into a card's pinned copy. Weights are [output][input].
    struct layer { size_t qkv, out, up, down, ln1, ln2, end; };
    std::vector<layer> layers;
    size_t patch = 0, pre_ln = 0, first_end = 0, layers_end = 0;          // all cards
    size_t mm_norm = 0, merger = 0, mm1 = 0, mm2 = 0, last_end = 0;       // card 0
    void * pinned[CARDS]{}, * staging = nullptr;
    size_t saved[CARDS]{};        // offsets after the image in staging for the paused request
    std::vector<float> line_break;
    hipEvent_t event[CARDS]{};
    unsigned char * arena[CARDS]{};
    size_t arena_bytes = 0;
    float eps = 1e-5f, mean[3]{}, dev[3]{};
    int edge = 0, tokens = 0, out_width = 0;

    static size_t up(size_t n, size_t to) { return (n+to-1)/to*to; }
    static void on(int c) { VIT_HIP(hipSetDevice(qz_dev_of(c))); }

    // Cursor over a card's workspace.
    struct cursor {
        size_t at = 0;
        size_t take(size_t bytes) { const size_t p = up(at, 256); at = p+bytes; return p; }
    };
    struct plan {
        int rows, pad;                        // patches, and padded to a tile
        size_t weights, x, norm, turns, scratch;              // whole encode
        size_t part, peer;                                    // exchange after each projection
        size_t hidden, gain;                                  // feed-forward
        int ff_block;                                         // rows per gate + up projection
        size_t qk, vt, heads, scale, wide, scores, probs;      // attention; wide ends before the scores begin
        int batch, block;                                      // heads and rows per softmax launch
    };
    bool layout(int rows, plan & p) const {
        cursor c;
        p.rows = rows;
        p.pad = int(up(rows, TILE_N));
        size_t most = std::max(first_end, last_end-mm_norm);
        for (auto & l : layers) most = std::max(most, l.end-l.qkv);
        const size_t n = p.pad;
        p.weights = c.take(most);
        p.x = c.take(n*WIDTH*4);
        p.norm = c.take(n*WIDTH*2);
        p.turns = c.take(size_t(edge/PATCH+1)*HDIM/2*sizeof(float2));
        p.scratch = c.at;
        // feed-forward, patches, and the projection of the merged rows
        cursor f = c;
        p.hidden = f.take(n*CARD_HIDDEN*2);
        p.gain = f.take(n*4);
        cursor g = c;
        g.take(n*PIXELS_PAD*4); g.take(n*PIXELS_PAD*2);
        cursor m = c;
        const size_t merged = up(rows/4, TILE_M);
        m.take(merged*4*WIDTH*2); m.take(merged*WIDTH*2); m.take(merged*out_width*2);
        m.take(merged*out_width*4);
        // The output GEMMs still read heads or hidden + gain. Everything past those
        // inputs is free for the partial sum and inbox until add_norm consumes them.
        p.heads = c.take(n*CARD_WIDTH*2);
        cursor exchange{std::max(c.at, f.at)};
        p.part = exchange.take(n*WIDTH*4);
        p.peer = exchange.take(n*WIDTH*4);
        if (std::max({g.at, m.at, exchange.at}) > arena_bytes) return false;
        // Gate + up can use the entire exchange area before the down projection.
        // Split by rows only for large images in a small prompt workspace.
        const size_t gates = (arena_bytes-p.part)/(2*CARD_HIDDEN*4);
        p.ff_block = int(std::min(n, gates/TILE_M*TILE_M));
        if (!p.ff_block) return false;
        p.qk = c.take(n*2*CARD_WIDTH*2);
        p.vt = c.take(n*CARD_WIDTH*2);
        p.scale = c.take(n*CARD_HEADS*4);
        cursor q = c;
        p.wide = q.take(n*3*CARD_WIDTH*4);
        if (q.at+512 >= arena_bytes) return false;
        const size_t fit = (arena_bytes-c.at-512)/(n*6);        // score rows the rest can hold
        p.batch = int(std::max<size_t>(1, std::min<size_t>(CARD_HEADS, fit/n)));
        p.block = int(std::min(n, fit/TILE_M*TILE_M));
        if (p.block < TILE_M) return false;
        p.scores = c.take(size_t(p.batch)*p.block*n*4);
        p.probs = c.take(size_t(p.batch)*p.block*n*2);
        return true;
    }

    template<class T = unsigned char> T * at(int c, size_t off) const { return reinterpret_cast<T *>(arena[c]+off); }

    void upload(int c, size_t from, size_t to, size_t dst) const {
        on(c);
        VIT_HIP(hipMemcpyAsync(arena[c]+dst, static_cast<char *>(qz_host_cpu(pinned[c]))+from, to-from,
                              hipMemcpyHostToDevice, nullptr));
    }

    // Record every event before queuing any wait, including on virtual cards sharing a stream.
    void meet(int hop) const {
        for (int c = 0; c < CARDS; ++c) { on(c); VIT_HIP(hipEventRecord(event[c], nullptr)); }
        for (int c = 0; c < CARDS; ++c) { on(c); VIT_HIP(hipStreamWaitEvent(nullptr, event[c^hop], 0)); }
    }

    // One inbox per card. Wait for its last reader before overwriting it, then for
    // delivery before adding. The last sum stays fused into add_norm on both builds.
    void swap(const plan & p) const {
        const size_t bytes = size_t(p.rows)*WIDTH*sizeof(float);
        for (int hop = 1; hop < CARDS; hop *= 2) {
            meet(hop);
            for (int c = 0; c < CARDS; ++c) {
                on(c);   // the copy runs on the source's default stream
                VIT_HIP(qz_xcopy(at(c^hop, p.peer), c^hop, nullptr, at(c, p.part), c, nullptr, bytes));
            }
            meet(hop);
            if (hop == CARDS/2) break;
            for (int c = 0; c < CARDS; ++c) {
                on(c);
                auto * part = at<float>(c, p.part), * peer = at<float>(c, p.peer);
                ref_sum<<<p.rows, 256>>>(c & hop ? peer : part, c & hop ? part : peer, part, WIDTH);
            }
        }
    }

    template<class Out> static void multiply(int m, int n, int batch, const product & g) {
        gemm<Out><<<dim3((m+TILE_M-1)/TILE_M, (n+TILE_N-1)/TILE_N, batch), 256>>>(g);
    }
    // out[m][n] = a[m][k] w[n][k], all of them dense
    template<class Out> static void dense(int m, int n, int k, const __half * a, const __half * w, Out * out,
                                          const float * scale = nullptr) {
        multiply<Out>(m, n, 1, {a, size_t(k), 0, w, size_t(k), 0, out, size_t(n), 0, scale, 0, 1.f, k});
    }

    void attention(int c, const layer & l, const plan & p, int across) const {
        const size_t w = p.weights - l.qkv;     // this layer's offsets, moved into the workspace
        const size_t n = p.pad;
        auto * qk = at<__half>(c, p.qk), * vt = at<__half>(c, p.vt), * o = at<__half>(c, p.heads);
        auto * s = at<float>(c, p.scores), * scale = at<float>(c, p.scale);
        auto * pr = at<__half>(c, p.probs);
        auto * wide = at<float>(c, p.wide);
        dense(p.rows, 3*CARD_WIDTH, WIDTH, at<__half>(c, p.norm), at<__half>(c, l.qkv+w), wide);
        rotate<<<p.pad, 256>>>(wide, qk, vt, at<float2>(c, p.turns), p.rows, p.pad, across);
        const float by = 1.f/std::sqrt(float(HDIM));
        for (int h = 0; h < CARD_HEADS; h += p.batch) {
            const int heads = std::min(p.batch, CARD_HEADS-h);
            for (int r = 0; r < p.rows; r += p.block) {
                const int m = std::min(p.block, p.pad-r);
                const size_t z = size_t(p.block)*n;
                multiply<float>(m, p.pad, heads, {qk + size_t(r)*2*CARD_WIDTH + h*HDIM, 2*CARD_WIDTH, HDIM,
                                qk + CARD_WIDTH + h*HDIM, 2*CARD_WIDTH, HDIM, s, n, z, nullptr, 0, by, HDIM});
                for (int i = 0; i < heads; ++i)
                    softmax<<<m, 256>>>(s+i*z, pr+i*z, scale+i*size_t(p.block), p.rows, p.pad);
                multiply<__half>(m, HDIM, heads, {pr, n, z, vt + size_t(h)*HDIM*n, n, HDIM*n,
                                 o + size_t(r)*CARD_WIDTH + h*HDIM, CARD_WIDTH, HDIM, scale, size_t(p.block), 1.f, p.pad});
            }
        }
        dense(p.rows, WIDTH, CARD_WIDTH, o, at<__half>(c, l.out+w), at<float>(c, p.part));
    }

    void feed_forward(int c, const layer & l, const plan & p) const {
        const size_t w = p.weights - l.qkv;
        auto * wide = at<float>(c, p.part);
        auto * h = at<__half>(c, p.hidden);
        auto * scale = at<float>(c, p.gain);
        for (int r = 0; r < p.rows; r += p.ff_block) {
            const int m = std::min(p.ff_block, p.rows-r);
            dense(m, 2*CARD_HIDDEN, WIDTH, at<__half>(c, p.norm)+r*WIDTH, at<__half>(c, l.up+w), wide);
            swiglu<<<m, 256>>>(wide, h+r*CARD_HIDDEN, scale+r);
        }
        dense(p.rows, WIDTH, CARD_HIDDEN, h, at<__half>(c, l.down+w), wide, scale);
    }

    // Add p0 + p1 or (p0 + p1) + (p2 + p3) to x and normalize it for the next step.
    void add(int c, const plan & p, size_t norm) const {
        auto * part = at<float>(c, p.part), * peer = at<float>(c, p.peer);
        if (c >= CARDS/2) std::swap(part, peer);
        add_norm<__half><<<p.rows, 256>>>(at<float>(c, p.x), part, peer, at<float>(c, norm), eps, at<__half>(c, p.norm));
    }

    void first(int c, const plan & p, const float * patches) const {
        cursor g{p.scratch};
        auto * wide = at<float>(c, g.take(size_t(p.pad)*PIXELS_PAD*4));
        auto * half = at<__half>(c, g.take(size_t(p.pad)*PIXELS_PAD*2));
        const size_t n = size_t(p.rows)*PIXELS_PAD;
        upload(c, patch, first_end, p.weights);
        VIT_HIP(hipMemcpyAsync(wide, patches, n*4, hipMemcpyHostToDevice, nullptr));
        to_half<<<(n+255)/256, 256>>>(wide, half, n);
        auto * x = at<float>(c, p.x);
        dense(p.rows, WIDTH, PIXELS_PAD, half, at<__half>(c, p.weights), x);
        add_norm<float><<<p.rows, 256>>>(x, nullptr, nullptr, at<float>(c, p.weights+pre_ln-patch), eps, x);
    }

    // Card 0 merges 2 x 2 patches and projects them to the model's width.
    float * last(const plan & p, int across) const {
        const int t = p.rows/4, pad = int(up(t, TILE_M));
        const size_t w = p.weights - mm_norm;
        cursor m{p.scratch};
        auto * wide = at<__half>(0, m.take(size_t(pad)*4*WIDTH*2));
        auto * mid = at<__half>(0, m.take(size_t(pad)*WIDTH*2));
        auto * act = at<__half>(0, m.take(size_t(pad)*out_width*2));
        auto * out = at<float>(0, m.take(size_t(pad)*out_width*4));
        unfold<<<t, 256>>>(at<__half>(0, p.norm), wide, across);
        dense(t, WIDTH, 4*WIDTH, wide, at<__half>(0, merger+w), mid);
        dense(t, out_width, WIDTH, mid, at<__half>(0, mm1+w), out);
        const size_t n = size_t(t)*out_width;
        gelu<<<(n+255)/256, 256>>>(out, act, n);
        dense(t, out_width, out_width, act, at<__half>(0, mm2+w), out);
        return out;
    }

    // Part of a tensor on a card: `rows` outputs from `row0`, `cols` inputs from `col0`.
    struct piece { std::string name; int64_t in, out; int card; int64_t row0, rows, col0, cols, stride; size_t at; ggml_type type; };

    // Why this projector cannot run here; empty if it can.
    std::string parse(const qz_gguf & g, int & nl) {
        const std::string v = "clip.vision.";
        std::string type = g.str("clip.projector_type");
        if (type.empty()) type = g.str("clip.vision.projector_type");
        if (type != "pixtral" || int(g.u32((v+"embedding_length").c_str())) != WIDTH ||
            int(g.u32((v+"feed_forward_length").c_str())) != HIDDEN ||
            int(g.u32((v+"attention.head_count").c_str())) != HEADS ||
            int(g.u32((v+"patch_size").c_str())) != PATCH ||
            int(g.u32((v+"spatial_merge_size").c_str(), 1)) != MERGE || !g.flag("clip.use_silu") ||
            g.str((v+"image_resize_algo").c_str()) != "bicubic_opencv")
            return "the projector has another shape";
        nl = int(g.u32((v+"block_count").c_str()));
        edge = int(g.u32((v+"preproc_image_size").c_str()));
        eps = g.f32((v+"attention.layer_norm_epsilon").c_str(), 1e-5f);
        out_width = int(g.u32((v+"projection_dim").c_str()));
        for (const char * k : {"clip.vision.image_mean", "clip.vision.image_std"}) {
            const int64_t id = g.key(k);
            if (id < 0 || gguf_get_kv_type(g.ctx, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g.ctx, id) != GGUF_TYPE_FLOAT32 ||
                gguf_get_arr_n(g.ctx, id) != 3) return "no image mean or deviation";
            memcpy(strstr(k, "mean") ? mean : dev, gguf_get_arr_data(g.ctx, id), sizeof mean);
        }
        if (nl < 1 || edge < 1 || out_width < TILE_N || out_width%TILE_N) return "the projector has another shape";
        return "";
    }

    // Where every tensor goes. Sets the offsets above.
    std::vector<piece> place(int nl) {
        std::vector<piece> pieces;
        size_t end = 0;
        auto put = [&](const std::string & name, int64_t in, int64_t out, bool split_rows, bool split_cols,
                       int64_t stride, ggml_type t, int only = -1) {
            const int64_t rows = split_rows ? out/CARDS : out, cols = split_cols ? in/CARDS : in;
            if (!stride) stride = cols;
            end = up(end, 256);
            for (int c = 0; c < CARDS; ++c) if (only < 0 || only == c)
                pieces.push_back({name, in, out, c, split_rows ? c*rows : 0, rows, split_cols ? c*cols : 0, cols, stride, end, t});
            const size_t start = end;
            end += size_t(rows)*stride*(t == GGML_TYPE_F16 ? 2 : 4);
            return start;
        };
        const auto F16 = GGML_TYPE_F16, F32 = GGML_TYPE_F32;
        patch = put("v.patch_embd.weight", PIXELS, WIDTH, false, false, PIXELS_PAD, F16);
        pre_ln = put("v.pre_ln.weight", WIDTH, 1, false, false, 0, F32);
        first_end = end;
        for (int i = 0; i < nl; ++i) {
            const std::string b = "v.blk." + std::to_string(i) + ".";
            layer l;
            l.qkv = put(b+"attn_q.weight", WIDTH, WIDTH, true, false, 0, F16);
            put(b+"attn_k.weight", WIDTH, WIDTH, true, false, 0, F16);
            put(b+"attn_v.weight", WIDTH, WIDTH, true, false, 0, F16);
            l.out = put(b+"attn_out.weight", WIDTH, WIDTH, false, true, 0, F16);
            l.up = put(b+"ffn_gate.weight", WIDTH, HIDDEN, true, false, 0, F16);
            put(b+"ffn_up.weight", WIDTH, HIDDEN, true, false, 0, F16);
            l.down = put(b+"ffn_down.weight", HIDDEN, WIDTH, false, true, 0, F16);
            l.ln1 = put(b+"ln1.weight", WIDTH, 1, false, false, 0, F32);
            l.ln2 = put(b+"ln2.weight", WIDTH, 1, false, false, 0, F32);
            l.end = end;
            layers.push_back(l);
        }
        layers_end = end;
        mm_norm = put("mm.input_norm.weight", WIDTH, 1, false, false, 0, F32, 0);
        merger = put("mm.patch_merger.weight", 4*WIDTH, WIDTH, false, false, 0, F16, 0);
        mm1 = put("mm.1.weight", WIDTH, out_width, false, false, 0, F16, 0);
        mm2 = put("mm.2.weight", out_width, out_width, false, false, 0, F16, 0);
        last_end = end;
        return pieces;
    }

public:
    struct room { unsigned char * base; size_t bytes, keep, keep_bytes; };   // a card's workspace, and what must survive

    encoder() = default;
    encoder(const encoder &) = delete;
    ~encoder() { release(); }
    void release() {
        for (int c = 0; c < CARDS; ++c) {
            if (pinned[c]) { qz_mem_host_del(pinned[c]); (void) qz_host_free(pinned[c]); }
            if (event[c]) (void) hipEventDestroy(event[c]);
            pinned[c] = nullptr;
            event[c] = nullptr;
        }
        if (staging) (void) qz_host_free(staging);
        staging = nullptr;
        layers.clear();
    }
    int width() const { return out_width; }
    int limit() const { return tokens; }      // merged patches per image

    // Reads the projector into pinned memory. A limit of 0 is the largest image the projector
    // takes, or the largest the workspace has room for. False, with the reason: use the CPU encoder.
    bool load(const char * path, int limit, const room (&r)[CARDS]) {
        auto no = [&](const std::string & why) {
            fprintf(stderr, "mistral5: no image encoder on the cards: %s\n", why.c_str());
            release();
            return false;
        };
        qz_gguf g;
        if (!g.open(path)) return no("cannot open the projector");
        int nl = 0;
        if (const auto why = parse(g, nl); !why.empty()) return no(why);
        const auto pieces = place(nl);

        // Tensors this graph does not know (a bias, say) would be ignored in silence.
        const char * const row_end = "v.token_embd.img_break";
        std::set<std::string> known{row_end};
        for (auto & p : pieces) known.insert(p.name);
        std::map<std::string, int64_t> ids;
        for (int64_t i = 0; i < gguf_get_n_tensors(g.ctx); ++i) {
            const std::string name = gguf_get_tensor_name(g.ctx, i);
            if (!known.count(name)) return no("unknown tensor " + name);
            ids[name] = i;
        }
        for (auto & name : known) if (!ids.count(name)) return no("no tensor " + name);
        auto is = [&](const std::string & name, int64_t count, ggml_type type) {
            const int64_t * ne = gguf_get_tensor_ne(g.ctx, ids[name]);
            return ne[0]*ne[1]*ne[2]*ne[3] == count && gguf_get_tensor_type(g.ctx, ids[name]) == type;
        };
        for (auto & p : pieces) if (!is(p.name, p.in*p.out, p.type)) return no("unexpected size or type of " + p.name);
        if (!is(row_end, out_width, GGML_TYPE_F32)) return no("unexpected break row");

        plan p;
        arena_bytes = r[0].bytes;
        for (const auto & room : r) arena_bytes = std::min(arena_bytes, room.bytes);
        if (!limit) for (limit = (edge/PATCH/MERGE)*(edge/PATCH/MERGE); limit > 1000 && !layout(4*limit, p);) limit -= 25;
        tokens = limit;
        if (!layout(4*limit, p))
            return no("the prompt workspace is too small for " + std::to_string(limit) + " tokens (QZ_IMG_MAX_TOKENS, QZ_M5_CHUNK)");

        std::vector<int> files;
        for (auto & f : g.ctx->files) files.push_back(open(f.c_str(), O_RDONLY));
        bool ok = std::all_of(files.begin(), files.end(), [](int f) { return f >= 0; });
        auto read = [&](int64_t id, void * to, size_t bytes, size_t from = 0) {
            size_t done = 0;
            while (done < bytes) {
                const ssize_t n = pread(files[gguf_get_tensor_file(g.ctx, id)], static_cast<char *>(to)+done, bytes-done,
                                        gguf_get_tensor_abs_offset(g.ctx, id)+from+done);
                if (n <= 0) return false;
                done += n;
            }
            return true;
        };
        for (int c = 0; ok && c < CARDS; ++c) {
            on(c);
            const size_t bytes = c == 0 ? last_end : layers_end;
            ok = qz_host_alloc(&pinned[c], bytes) == hipSuccess;
            if (!ok) { pinned[c] = nullptr; break; }
            qz_mem_host_add(pinned[c], qz_host_cpu(pinned[c]), bytes, "vision");
            ok = hipEventCreateWithFlags(&event[c], hipEventDisableTiming) == hipSuccess;
        }
        cursor host;
        host.take(std::max(size_t(limit)*4*PIXELS_PAD*4 + size_t(edge/PATCH+1)*HDIM/2*sizeof(float2),
                           size_t(limit)*out_width*4));
        for (int c = 0; c < CARDS; ++c) saved[c] = host.take(r[c].keep_bytes);
        ok = ok && qz_host_alloc(&staging, host.at) == hipSuccess;
        std::atomic<bool> good{ok};
        if (ok) each(int(pieces.size()), [&](int i) {
            const auto & p = pieces[i];
            const size_t e = p.type == GGML_TYPE_F16 ? 2 : 4;
            auto * dst = static_cast<char *>(qz_host_cpu(pinned[p.card])) + p.at;
            const int64_t id = ids.at(p.name);
            if (p.cols == p.in && p.stride == p.in) {
                if (!read(id, dst, size_t(p.rows)*p.in*e, size_t(p.row0)*p.in*e)) good = false;
                return;
            }
            std::vector<char> all(size_t(p.in)*p.rows*e);
            if (!read(id, all.data(), all.size(), size_t(p.row0)*p.in*e)) { good = false; return; }
            for (int64_t y = 0; y < p.rows; ++y) {
                memcpy(dst + y*p.stride*e, all.data() + (y*p.in+p.col0)*e, p.cols*e);
                memset(dst + (y*p.stride+p.cols)*e, 0, (p.stride-p.cols)*e);
            }
        });
        line_break.resize(out_width);
        good = good && read(ids[row_end], line_break.data(), line_break.size()*4);
        for (int f : files) if (f >= 0) close(f);
        return good || no("not enough pinned memory, or the file cannot be read");
    }

    // An image file to rows of the model's width. The cards are idle. False: not an image.
    bool encode(const void * file, size_t size, const room (&r)[CARDS], std::vector<float> & rows) {
        int w, h, ch, W, H;
        std::unique_ptr<unsigned char, void (*)(void *)> rgb(
            stbi_load_from_memory(static_cast<const stbi_uc *>(file), int(size), &w, &h, &ch, 3), stbi_image_free);
        if (!rgb || !fit(w, h, edge, tokens, W, H)) {
            fprintf(stderr, "mistral5: cannot decode the image\n");
            return false;
        }
        picture pic;
        cut(rgb.get(), w, h, W, H, mean, dev, pic);
        plan p;
        const int n = pic.across*pic.down;
        if (n > 4*tokens || !layout(n, p)) {
            fprintf(stderr, "mistral5: a %d x %d image does not fit the workspace\n", w, h);
            return false;
        }

        auto * host = static_cast<char *>(qz_host_cpu(staging));
        for (int c = 0; c < CARDS; ++c) {
            arena[c] = r[c].base;
            on(c);
            VIT_HIP(hipMemcpy(host+saved[c], r[c].base+r[c].keep, r[c].keep_bytes, hipMemcpyDeviceToHost));
        }
        auto * stage = reinterpret_cast<float *>(host);
        memcpy(stage, pic.patches.data(), pic.patches.size()*4);
        auto * turns = reinterpret_cast<float2 *>(stage + pic.patches.size());
        const int lines = std::max(pic.across, pic.down);
        for (int y = 0; y < lines; ++y) for (int j = 0; j < HDIM/2; ++j) {
            const double a = y*std::pow(10000.0, -2.0*(2*(j%(HDIM/4)) + j/(HDIM/4))/HDIM);
            turns[y*HDIM/2+j] = {float(std::cos(a)), float(std::sin(a))};
        }

        for (int c = 0; c < CARDS; ++c) {
            on(c);
            VIT_HIP(hipMemcpyAsync(at(c, p.turns), turns, size_t(lines)*HDIM/2*sizeof(float2), hipMemcpyHostToDevice, nullptr));
            first(c, p, stage);
        }
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto & l = layers[i];
            const size_t d = p.weights - l.qkv;
            for (int c = 0; c < CARDS; ++c) {
                upload(c, l.qkv, l.end, p.weights);
                if (i) add(c, p, l.ln1+d);
                else add_norm<__half><<<p.rows, 256>>>(at<float>(c, p.x), nullptr, nullptr, at<float>(c, l.ln1+d), eps,
                                                       at<__half>(c, p.norm));
                attention(c, l, p, pic.across);
            }
            swap(p);
            for (int c = 0; c < CARDS; ++c) {
                on(c);
                add(c, p, l.ln2+d);
                feed_forward(c, l, p);
            }
            swap(p);
        }
        upload(0, mm_norm, last_end, p.weights);
        add(0, p, p.weights);
        const float * out = last(p, pic.across);
        const int nx = pic.across/MERGE, ny = pic.down/MERGE;
        VIT_HIP(hipMemcpyAsync(stage, out, size_t(nx)*ny*out_width*4, hipMemcpyDeviceToHost, nullptr));
        // All cards finished reading the patches before the first layer's exchanges.
        for (int c = 0; c < CARDS; ++c) { on(c); VIT_HIP(hipDeviceSynchronize()); }
        for (int c = 0; c < CARDS; ++c) {
            on(c);
            VIT_HIP(hipMemcpy(r[c].base+r[c].keep, host+saved[c], r[c].keep_bytes, hipMemcpyHostToDevice));
        }
        rows.resize(size_t(nx*ny+ny-1)*out_width);
        auto * dst = rows.data();
        for (int y = 0; y < ny; ++y) {
            dst = std::copy_n(stage + size_t(y)*nx*out_width, size_t(nx)*out_width, dst);
            if (y+1 < ny) dst = std::copy(line_break.begin(), line_break.end(), dst);
        }
        return std::all_of(rows.begin(), rows.end(), [](float v) { return std::isfinite(v); }) ||
               (fprintf(stderr, "mistral5: the image encoder gave no finite rows\n"), false);
    }
};
} // namespace vit
#undef VIT_HIP
