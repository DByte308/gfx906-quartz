// Typed key lookup with defaults for the engine's loader, on top of the GGUF C
// API in gguf_lite.h. This adds no reader code of its own.
#pragma once

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "gguf_lite.h"   // quartz's own reader

static inline const char * qz_type_name(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: return "F32"; case GGML_TYPE_F16: return "F16";
        case GGML_TYPE_BF16: return "BF16"; case GGML_TYPE_Q8_0: return "Q8_0";
        case GGML_TYPE_MXFP4: return "MXFP4";
        default: return "other";
    }
}

struct qz_gguf {
    gguf_context * ctx = nullptr;

    ~qz_gguf() { if (ctx) gguf_free(ctx); }

    // opens the metadata and the tensor map only. No tensor data is read. A split GGUF
    // (split.count > 1, llama.cpp gguf-split naming `<base>-00001-of-0000N.gguf`) is opened
    // from its first file: the other shards' tensor maps are joined on, so tensor lookups
    // and the loader see one model; gguf_get_tensor_file says which file holds a tensor.
    bool open(const char * path) {
        gguf_init_params p = {};
        p.no_alloc = true;
        p.ctx = nullptr;
        ctx = gguf_init_from_file(path, p);
        if (!ctx) return false;
        const uint32_t n = u32("split.count", 1);
        if (n <= 1) return true;
        if (u32("split.no", 0) != 0) {
            fprintf(stderr, "quartz: %s is shard %u of a split GGUF: open the first one (-00001-of-%05u.gguf)\n",
                    path, u32("split.no", 0) + 1, n);
            return fail();
        }
        const std::string s = path;
        char tag[40];
        snprintf(tag, sizeof(tag), "-00001-of-%05u.gguf", n);
        const size_t at = s.rfind(tag);
        if (at == std::string::npos || at + strlen(tag) != s.size()) {
            fprintf(stderr, "quartz: %s has split.count %u but is not named <base>%s\n", path, n, tag);
            return fail();
        }
        for (uint32_t i = 1; i < n; i++) {
            snprintf(tag, sizeof(tag), "-%05u-of-%05u.gguf", i + 1, n);
            const std::string shard = s.substr(0, at) + tag;
            if (!gguf_join_split(ctx, shard.c_str(), i)) {
                fprintf(stderr, "quartz: cannot join shard %s\n", shard.c_str());
                return fail();
            }
        }
        const int64_t want = key("split.tensors.count") < 0 ? -1 : (int64_t) u32("split.tensors.count");
        if (want >= 0 && want != gguf_get_n_tensors(ctx)) {
            fprintf(stderr, "quartz: %s: the %u shards hold %lld tensors, split.tensors.count says %lld\n",
                    path, n, (long long) gguf_get_n_tensors(ctx), (long long) want);
            return fail();
        }
        return true;
    }
    bool fail() { gguf_free(ctx); ctx = nullptr; return false; }

    int64_t key(const char * k) const { return gguf_find_key(ctx, k); }

    std::string str(const char * k) const {
        int64_t id = key(k);
        return id < 0 ? std::string() : std::string(gguf_get_val_str(ctx, id));
    }

    uint32_t u32(const char * k, uint32_t def = 0) const {
        int64_t id = key(k);
        return id < 0 ? def : gguf_get_val_u32(ctx, id);
    }

    float f32(const char * k, float def = 0.0f) const {
        int64_t id = key(k);
        return id < 0 ? def : gguf_get_val_f32(ctx, id);
    }

    bool flag(const char * k, bool def = false) const {
        int64_t id = key(k);
        return id < 0 ? def : gguf_get_val_bool(ctx, id);
    }

    int64_t tensor(const char * name) const {   // tensor index, -1 when absent
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx); i++)
            if (strcmp(gguf_get_tensor_name(ctx, i), name) == 0) return i;
        return -1;
    }

    // checks tensor `name` against `dims` in ggml order (trailing dims are 1) and
    // against `type` unless it is GGML_TYPE_COUNT. A mismatch prints and returns false.
    bool shape(const char * name, std::initializer_list<int64_t> dims, ggml_type type = GGML_TYPE_COUNT) const {
        const int64_t t = tensor(name);
        if (t < 0) { fprintf(stderr, "quartz: missing tensor %s\n", name); return false; }
        const int64_t * ne = gguf_get_tensor_ne(ctx, t);
        bool ok = dims.size() <= GGML_MAX_DIMS && (type == GGML_TYPE_COUNT || gguf_get_tensor_type(ctx, t) == type);
        int d = 0;
        for (int64_t n : dims) if (d < GGML_MAX_DIMS && ne[d++] != n) ok = false;
        for (; d < GGML_MAX_DIMS; d++) if (ne[d] != 1) ok = false;
        if (!ok) {
            fprintf(stderr, "quartz: tensor %s is %s [%" PRId64 ", %" PRId64 ", %" PRId64 ", %" PRId64 "], expected [", name,
                    qz_type_name(gguf_get_tensor_type(ctx, t)), ne[0], ne[1], ne[2], ne[3]);
            d = 0;
            for (int64_t n : dims) fprintf(stderr, "%s%" PRId64, d++ ? ", " : "", n);
            fprintf(stderr, "]%s%s\n", type == GGML_TYPE_COUNT ? "" : " ", type == GGML_TYPE_COUNT ? "" : qz_type_name(type));
        }
        return ok;
    }

    // an integer or bool array widened to int64, empty when absent or of another type
    std::vector<int64_t> ints(const char * k) const {
        std::vector<int64_t> v;
        int64_t id = key(k);
        if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) return v;
        const size_t n = gguf_get_arr_n(ctx, id);
        const void * d = gguf_get_arr_data(ctx, id);
        if (!d) return v;
        for (size_t i = 0; i < n; i++) {
            switch (gguf_get_arr_type(ctx, id)) {
                case GGUF_TYPE_BOOL: case GGUF_TYPE_UINT8: v.push_back(((const uint8_t *) d)[i]); break;
                case GGUF_TYPE_INT8:   v.push_back(((const int8_t *) d)[i]); break;
                case GGUF_TYPE_UINT16: v.push_back(((const uint16_t *) d)[i]); break;
                case GGUF_TYPE_INT16:  v.push_back(((const int16_t *) d)[i]); break;
                case GGUF_TYPE_UINT32: v.push_back(((const uint32_t *) d)[i]); break;
                case GGUF_TYPE_INT32:  v.push_back(((const int32_t *) d)[i]); break;
                case GGUF_TYPE_UINT64: v.push_back((int64_t) ((const uint64_t *) d)[i]); break;
                case GGUF_TYPE_INT64:  v.push_back(((const int64_t *) d)[i]); break;
                default: return std::vector<int64_t>();
            }
        }
        return v;
    }
};
