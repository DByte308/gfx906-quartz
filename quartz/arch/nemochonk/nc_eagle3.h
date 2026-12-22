// Minimal zero-dependency safetensors loader for NemoChonk 3-Tap Zero-Init Residual EAGLE-3 + HASS overlay.
// Loads `eagle3_v7_*_full3600.safetensors` (25 tensors, ~209 MB): overlays 17 dense MTP tensors onto blk.40
// and loads `mtp_fc_3tap.weight [D, 3*D]` (taps = {2, 20, 39}). Zero overhead when QZ_NC_EAGLE3 is unset!
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include <hip/hip_runtime.h>

namespace nc {

struct nc_st_tensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0;
    uint64_t off1 = 0;
};

struct nc_st_file {
    FILE * fp = nullptr;
    uint64_t data_base = 0;
    uint64_t file_size = 0;
    std::unordered_map<std::string, nc_st_tensor> tensors;

    ~nc_st_file() { close(); }
    void close() {
        if (fp) { fclose(fp); fp = nullptr; }
    }

    static void skip_ws(const char * s, size_t n, size_t & p) {
        while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    }

    static bool parse_str(const char * s, size_t n, size_t & p, std::string & out) {
        skip_ws(s, n, p);
        if (p >= n || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < n) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\' && p < n) {
                char e = s[p++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'n') out.push_back('\n');
                else if (e == 't') out.push_back('\t');
                else if (e == 'r') out.push_back('\r');
                else out.push_back(e);
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    static bool parse_u64(const char * s, size_t n, size_t & p, uint64_t & out) {
        skip_ws(s, n, p);
        if (p >= n || s[p] < '0' || s[p] > '9') return false;
        uint64_t v = 0;
        while (p < n && s[p] >= '0' && s[p] <= '9') { v = v * 10 + (uint64_t)(s[p] - '0'); ++p; }
        out = v;
        return true;
    }

    static bool skip_val(const char * s, size_t n, size_t & p) {
        skip_ws(s, n, p);
        if (p >= n) return false;
        if (s[p] == '"') { std::string tmp; return parse_str(s, n, p, tmp); }
        if (s[p] == '{') {
            ++p;
            skip_ws(s, n, p);
            if (p < n && s[p] == '}') { ++p; return true; }
            while (p < n) {
                std::string k;
                if (!parse_str(s, n, p, k)) return false;
                skip_ws(s, n, p);
                if (p >= n || s[p] != ':') return false;
                ++p;
                if (!skip_val(s, n, p)) return false;
                skip_ws(s, n, p);
                if (p < n && s[p] == ',') { ++p; continue; }
                if (p < n && s[p] == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (s[p] == '[') {
            ++p;
            skip_ws(s, n, p);
            if (p < n && s[p] == ']') { ++p; return true; }
            while (p < n) {
                if (!skip_val(s, n, p)) return false;
                skip_ws(s, n, p);
                if (p < n && s[p] == ',') { ++p; continue; }
                if (p < n && s[p] == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        while (p < n && s[p] != ',' && s[p] != '}' && s[p] != ']' && s[p] != ' ' && s[p] != '\n' && s[p] != '\r' && s[p] != '\t') ++p;
        return true;
    }

    bool open(const char * path) {
        close();
        tensors.clear();
        fp = fopen(path, "rb");
        if (!fp) return false;
        if (fseek(fp, 0, SEEK_END) != 0) { close(); return false; }
        long fsz = ftell(fp);
        if (fsz < 16) { close(); return false; }
        file_size = (uint64_t) fsz;
        rewind(fp);
        uint64_t hdr_len = 0;
        if (fread(&hdr_len, sizeof(uint64_t), 1, fp) != 1 || hdr_len == 0 || hdr_len > (16ULL << 20) || 8 + hdr_len > file_size) {
            close(); return false;
        }
        std::string hdr((size_t) hdr_len, '\0');
        if (fread(hdr.data(), 1, (size_t) hdr_len, fp) != (size_t) hdr_len) { close(); return false; }
        data_base = 8 + hdr_len;

        const char * s = hdr.data();
        const size_t n = hdr.size();
        size_t p = 0;
        skip_ws(s, n, p);
        if (p >= n || s[p] != '{') { close(); return false; }
        ++p;
        skip_ws(s, n, p);
        while (p < n && s[p] != '}') {
            std::string key;
            if (!parse_str(s, n, p, key)) { close(); return false; }
            skip_ws(s, n, p);
            if (p >= n || s[p] != ':') { close(); return false; }
            ++p;
            if (key == "__metadata__") {
                if (!skip_val(s, n, p)) { close(); return false; }
            } else {
                skip_ws(s, n, p);
                if (p >= n || s[p] != '{') { close(); return false; }
                ++p;
                nc_st_tensor t;
                skip_ws(s, n, p);
                while (p < n && s[p] != '}') {
                    std::string f;
                    if (!parse_str(s, n, p, f)) { close(); return false; }
                    skip_ws(s, n, p);
                    if (p >= n || s[p] != ':') { close(); return false; }
                    ++p;
                    if (f == "dtype") {
                        if (!parse_str(s, n, p, t.dtype)) { close(); return false; }
                    } else if (f == "shape") {
                        skip_ws(s, n, p);
                        if (p >= n || s[p] != '[') { close(); return false; }
                        ++p;
                        skip_ws(s, n, p);
                        while (p < n && s[p] != ']') {
                            uint64_t dim = 0;
                            if (!parse_u64(s, n, p, dim)) { close(); return false; }
                            t.shape.push_back((int64_t) dim);
                            skip_ws(s, n, p);
                            if (p < n && s[p] == ',') { ++p; skip_ws(s, n, p); }
                        }
                        if (p >= n || s[p] != ']') { close(); return false; }
                        ++p;
                    } else if (f == "data_offsets") {
                        skip_ws(s, n, p);
                        if (p >= n || s[p] != '[') { close(); return false; }
                        ++p;
                        if (!parse_u64(s, n, p, t.off0)) { close(); return false; }
                        skip_ws(s, n, p);
                        if (p >= n || s[p] != ',') { close(); return false; }
                        ++p;
                        if (!parse_u64(s, n, p, t.off1)) { close(); return false; }
                        skip_ws(s, n, p);
                        if (p >= n || s[p] != ']') { close(); return false; }
                        ++p;
                    } else {
                        if (!skip_val(s, n, p)) { close(); return false; }
                    }
                    skip_ws(s, n, p);
                    if (p < n && s[p] == ',') { ++p; skip_ws(s, n, p); }
                }
                if (p >= n || s[p] != '}') { close(); return false; }
                ++p;
                if (t.off1 < t.off0 || t.off1 > file_size - data_base) { close(); return false; }
                tensors[key] = std::move(t);
            }
            skip_ws(s, n, p);
            if (p < n && s[p] == ',') { ++p; skip_ws(s, n, p); }
        }
        return !tensors.empty();
    }

    bool has(const std::string & name) const { return tensors.find(name) != tensors.end(); }

    bool read_raw(const std::string & name, std::vector<uint8_t> & out, nc_st_tensor * info = nullptr) const {
        auto it = tensors.find(name);
        if (it == tensors.end() || !fp) return false;
        const auto & t = it->second;
        const size_t nbytes = (size_t) (t.off1 - t.off0);
        out.resize(nbytes);
        if (fseek(fp, (long) (data_base + t.off0), SEEK_SET) != 0) return false;
        if (nbytes > 0 && fread(out.data(), 1, nbytes, fp) != nbytes) return false;
        if (info) *info = t;
        return true;
    }

    static inline float bf16_to_f32(uint16_t b) {
        uint32_t u = (uint32_t) b << 16;
        float f;
        memcpy(&f, &u, sizeof(float));
        return f;
    }

    // Read a 1D or 2D BF16/F32 tensor and convert to FP32 on host, then upload to GPU dst.
    bool load_to_f32_gpu(const std::string & name, float * dst, size_t expect_elems) const {
        std::vector<uint8_t> raw;
        nc_st_tensor t;
        if (!read_raw(name, raw, &t)) return false;
        size_t ne = 1;
        for (int64_t d : t.shape) ne *= (size_t) d;
        if (ne != expect_elems) return false;
        std::vector<float> f32(ne);
        if (t.dtype == "BF16") {
            if (raw.size() != ne * 2) return false;
            const uint16_t * src = (const uint16_t *) raw.data();
            for (size_t i = 0; i < ne; ++i) f32[i] = bf16_to_f32(src[i]);
        } else if (t.dtype == "F32") {
            if (raw.size() != ne * 4) return false;
            memcpy(f32.data(), raw.data(), ne * 4);
        } else {
            return false;
        }
        return hipMemcpy(dst, f32.data(), ne * sizeof(float), hipMemcpyHostToDevice) == hipSuccess;
    }

    // Read a 2D BF16 tensor [N_full, K_full], extract slice [r0..r0+nr, c0..c0+nc], upload BF16 to GPU dst.
    bool load_bf16_slice_gpu(const std::string & name, void * dst,
                             int N_full, int K_full, int r0, int nr, int c0, int nc) const {
        std::vector<uint8_t> raw;
        nc_st_tensor t;
        if (!read_raw(name, raw, &t)) return false;
        if (t.dtype != "BF16" || t.shape.size() != 2 || t.shape[0] != N_full || t.shape[1] != K_full) return false;
        if (r0 < 0 || nr <= 0 || r0 + nr > N_full || c0 < 0 || nc <= 0 || c0 + nc > K_full) return false;
        if (raw.size() != (size_t) N_full * K_full * 2) return false;
        const uint16_t * src = (const uint16_t *) raw.data();
        if (c0 == 0 && nc == K_full) {
            return hipMemcpy(dst, src + (size_t) r0 * K_full, (size_t) nr * K_full * 2, hipMemcpyHostToDevice) == hipSuccess;
        }
        std::vector<uint16_t> slice((size_t) nr * nc);
        for (int r = 0; r < nr; ++r) {
            memcpy(slice.data() + (size_t) r * nc, src + (size_t) (r0 + r) * K_full + c0, (size_t) nc * 2);
        }
        return hipMemcpy(dst, slice.data(), slice.size() * 2, hipMemcpyHostToDevice) == hipSuccess;
    }
};

} // namespace nc
