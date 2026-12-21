// NemoSand: Zero-Copy DeepSeek-V4.1 196.6B Conditional Memory (Engram) Sidecar for NemoChonk.
// Grafts Layer 1 (slot 0) from DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file via read-only mmap
// + M4-Sparse adapter (76.5 MiB Q8_0 VRAM/card, 0 P2P All-Reduce, zero-touch when disabled).
// Reference: https://github.com/RNA4219/NemoSand (MITNC-1.0)
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "unicode.h"

namespace nc {

static constexpr int NC_ENG_N_EMBD     = 3072;
static constexpr int NC_ENG_N_STREAM   = 3;
static constexpr int NC_ENG_N_GRAM     = 4;
static constexpr int NC_ENG_HEADS_PER  = 8;
static constexpr int NC_ENG_N_COLS     = (NC_ENG_N_GRAM - 1) * NC_ENG_HEADS_PER; // 24
static constexpr int NC_ENG_HEAD_DIM   = 256;
static constexpr int NC_ENG_ROW_DIM    = NC_ENG_N_COLS * NC_ENG_HEAD_DIM;        // 6144
static constexpr int NC_ENG_KV_ROWS    = NC_ENG_N_EMBD * (NC_ENG_N_STREAM + 1);  // 12288
static constexpr int NC_ENG_Q8_BLK_SZ  = 32;
static constexpr int NC_ENG_Q8_BLK_B   = 34;                                     // fp16 scale + 32 int8
static constexpr int NC_ENG_ROW_BYTES  = (NC_ENG_HEAD_DIM / NC_ENG_Q8_BLK_SZ) * NC_ENG_Q8_BLK_B; // 272
static constexpr int NC_ENG_TOK_BYTES  = NC_ENG_N_COLS * NC_ENG_ROW_BYTES;       // 6528 bytes/token raw Q8_0

// ---- GPU Kernels for Layer-1 Engram Injection ----

    // Unpack raw GGML Q8_0 Engram rows [m, 24 * 272B] -> contiguous (aq[m, 6144], as[m, 192])
// Grid: <<<m, 256>>>
__global__ void __launch_bounds__(256) k_nc_engram_unpack_q8_raw(
        const uint8_t * __restrict__ raw,
        const float * __restrict__ keep,
        int8_t * __restrict__ aq,
        float * __restrict__ as,
        int m) {
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x, sub = tid >> 5, lane = tid & 31;
    const int nblk = NC_ENG_ROW_DIM >> 5; // 192 blocks of 32 per token
    const bool alive = (keep[row] > 0.0f);
    const uint8_t * rbase = raw + (size_t) row * NC_ENG_TOK_BYTES;
    int8_t * qdst = aq + (size_t) row * NC_ENG_ROW_DIM;
    float  * sdst = as + (size_t) row * nblk;
    for (int b = sub; b < nblk; b += 8) {
        if (alive) {
            const uint8_t * bp = rbase + (size_t) b * NC_ENG_Q8_BLK_B;
            uint16_t h = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
            __half hf;
            memcpy(&hf, &h, 2);
            qdst[(b << 5) + lane] = (int8_t) bp[2 + lane];
            if (lane == 0) sdst[b] = __half2float(hf);
        } else {
            qdst[(b << 5) + lane] = 0;
            if (lane == 0) sdst[b] = 0.0f;
        }
    }
}

// Batched 0-LDS Q8_0 GEMV for Engram W_kv when n = 1..4 (loads each weight block ONCE!).
// Grid: <<<(N + 3) / 4, 256>>>
template <int NT>
__global__ __launch_bounds__(256, 8) void k_nc_engram_gemv_q8_rpb4_batch(
        const int8_t * __restrict__ aq,
        const float * __restrict__ as,
        const int8_t * __restrict__ qv,
        const __half * __restrict__ qs,
        float * __restrict__ dst,
        int K, int N) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int r = blockIdx.x * 4 + wave;
    if (r >= N) return;
    const int n16 = K >> 4, nblk = K >> 5;
    const int4 * w4 = (const int4 *) (qv + (size_t) r * K);
    const __half * qsr = qs + (size_t) r * nblk;
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;
    #pragma unroll 2
    for (int i = lane; i < n16; i += 64) {
        const int b = i >> 1;
        const int4 wv = w4[i];
        const float ws = __half2float(qsr[b]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int4 * a4 = (const int4 *) (aq + (size_t) t * K);
            const float * ast = as + (size_t) t * nblk;
            sum[t] = __builtin_fmaf((float) nc_dg_sdot4_16(a4[i], wv), ast[b] * ws, sum[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v = nc_wsum64(sum[t]);
        if (lane == 0) dst[(size_t) t * N + r] = v;
    }
}

// Layer-1 Engram contrastive gate + residual injection into streams[m][3][D].
// Matches NemoSand llama.cpp math bit-for-bit:
//   dot  = sum_d( rmsnorm(x_s) * rmsnorm(key_s) * w_gate[s] ) / sqrt(D)
//   gate = sigmoid( sqrt(max(|dot|, 1e-6)) * (dot < 0 ? -1 : 1) )
//   if (tau > 0) gate = clamp(gate - tau, 0, 1)
//   gate *= smask[s] * keep[row] * alpha
//   streams[row*3 + s][d] += val[row][d] * gate
// When smask2_only == true, kv holds only [m, 6144] = {key[stream 2], val} (2x less GEMV/GEMM!).
// Grid: <<<m, 256>>>
__global__ void __launch_bounds__(256) k_nc_engram_gate_apply(
        float * __restrict__ streams,
        const float * __restrict__ kv,
        const float * __restrict__ w_gate,
        const float * __restrict__ keep,
        float alpha, float tau,
        float sm0, float sm1, float sm2,
        float rms_eps, int D, int m, bool smask2_only) {
    __shared__ float sm_x[4], sm_k[4], sm_d[4];
    const int row = blockIdx.x;
    if (row >= m) return;
    const float kp = keep[row];
    if (kp <= 0.0f || alpha == 0.0f) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int D4 = D >> 2;
    const float smask[3] = { sm0, sm1, sm2 };
    const size_t kv_stride = smask2_only ? (size_t) (2 * D) : (size_t) (4 * D);
    const float * kv_row = kv + (size_t) row * kv_stride;
    const float4 * val4 = (const float4 *) (kv_row + (smask2_only ? (size_t) D : (size_t) (3 * D)));
    const float inv_sqrt_d = rsqrtf((float) D);

    for (int s = 0; s < 3; ++s) {
        if (smask[s] == 0.0f) continue;
        float4 * x4 = (float4 *) (streams + (size_t) (row * 3 + s) * D);
        const float4 * k4 = (const float4 *) (kv_row + (smask2_only ? (size_t) 0 : (size_t) s * D));
        const float4 * g4 = (const float4 *) (w_gate + (size_t) s * D);
        float sx = 0.0f, sk = 0.0f, sd = 0.0f;
        for (int d = tid; d < D4; d += 256) {
            const float4 xv = x4[d], kvv = k4[d], gv = g4[d];
            sx += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w;
            sk += kvv.x*kvv.x + kvv.y*kvv.y + kvv.z*kvv.z + kvv.w*kvv.w;
            sd += xv.x*kvv.x*gv.x + xv.y*kvv.y*gv.y + xv.z*kvv.z*gv.z + xv.w*kvv.w*gv.w;
        }
        sx = nc_wsum64(sx); sk = nc_wsum64(sk); sd = nc_wsum64(sd);
        if (lane == 0) { sm_x[wave] = sx; sm_k[wave] = sk; sm_d[wave] = sd; }
        __syncthreads();
        const float inv_x = rsqrtf((sm_x[0] + sm_x[1] + sm_x[2] + sm_x[3]) / (float) D + rms_eps);
        const float inv_k = rsqrtf((sm_k[0] + sm_k[1] + sm_k[2] + sm_k[3]) / (float) D + rms_eps);
        const float dot = (sm_d[0] + sm_d[1] + sm_d[2] + sm_d[3]) * inv_x * inv_k * inv_sqrt_d;
        const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        const float sgn = (dot < 0.0f) ? -1.0f : 1.0f;
        float gate = 1.0f / (1.0f + __expf(-(mag * sgn)));
        if (tau > 0.0f) gate = fminf(1.0f, fmaxf(0.0f, gate - tau));
        gate *= smask[s] * kp * alpha;
        if (gate != 0.0f) {
            for (int d = tid; d < D4; d += 256) {
                float4 xv = x4[d]; const float4 vv = val4[d];
                xv.x = __builtin_fmaf(vv.x, gate, xv.x);
                xv.y = __builtin_fmaf(vv.y, gate, xv.y);
                xv.z = __builtin_fmaf(vv.z, gate, xv.z);
                xv.w = __builtin_fmaf(vv.w, gate, xv.w);
                x4[d] = xv;
            }
        }
        __syncthreads();
    }
}

// ---- Host-Side Causal UTF-8 Suffix Bridge + DeepSeek-V4.1 BPE + mmap Engram Lookup ----

struct nc_ds41_bpe {
    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<uint64_t, int32_t> merge_rank; // key = (id_a << 32) | id_b
    mutable std::unordered_map<std::string, std::vector<int32_t>> chunk_cache;
    std::vector<std::string> pre_re;
    bool loaded = false;

    static void append_utf8(std::string & out, uint32_t cp) {
        if (cp < 0x80) { out.push_back((char) cp); }
        else if (cp < 0x800) {
            out.push_back((char) (0xC0 | (cp >> 6)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back((char) (0xE0 | (cp >> 12)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char) (0xF0 | (cp >> 18)));
            out.push_back((char) (0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        }
    }

    static bool parse_json_str(const std::string & s, size_t & p, std::string & out) {
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\' && p < s.size()) {
                char e = s[p++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p + 4 > s.size()) return false;
                        uint32_t cp = (uint32_t) std::strtoul(s.substr(p, 4).c_str(), nullptr, 16);
                        p += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= s.size() && s[p] == '\\' && s[p + 1] == 'u') {
                            uint32_t lo = (uint32_t) std::strtoul(s.substr(p + 2, 4).c_str(), nullptr, 16);
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                p += 6;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    static void skip_ws(const std::string & s, size_t & p) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    }

    bool load(const std::string & path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        const size_t sz = (size_t) f.tellg();
        std::string s(sz, '\0');
        f.seekg(0);
        if (!f.read(&s[0], (std::streamsize) sz)) return false;

        // DeepSeek-V4.1 exact 3 Split regexes from tokenizer.json
        pre_re = {
            "\\p{N}{1,3}",
            "[\xE4\xB8\x80-\xE9\xBE\xA5\xE3\x81\x80-\xE3\x82\x9F\xE3\x82\xA0-\xE3\x83\xBF]+",
            "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
        };

        // Parse "vocab": { ... }
        size_t vp = s.find("\"vocab\"");
        if (vp == std::string::npos) return false;
        vp = s.find('{', vp);
        if (vp == std::string::npos) return false;
        ++vp;
        vocab.reserve(131072);
        std::string key;
        while (vp < s.size()) {
            skip_ws(s, vp);
            if (vp >= s.size() || s[vp] == '}') { ++vp; break; }
            if (s[vp] == ',') { ++vp; continue; }
            if (!parse_json_str(s, vp, key)) return false;
            skip_ws(s, vp);
            if (vp >= s.size() || s[vp] != ':') return false;
            ++vp;
            skip_ws(s, vp);
            char * endp = nullptr;
            long id = std::strtol(s.c_str() + vp, &endp, 10);
            if (endp == s.c_str() + vp) return false;
            vp = (size_t) (endp - s.c_str());
            vocab.emplace(std::move(key), (int32_t) id);
        }

        // Parse "merges": [ "a b", ... ]
        size_t mp = s.find("\"merges\"", vp);
        if (mp == std::string::npos) return false;
        mp = s.find('[', mp);
        if (mp == std::string::npos) return false;
        ++mp;
        merge_rank.reserve(131072);
        int32_t rank = 0;
        std::string mstr;
        while (mp < s.size()) {
            skip_ws(s, mp);
            if (mp >= s.size() || s[mp] == ']') { ++mp; break; }
            if (s[mp] == ',') { ++mp; continue; }
            if (!parse_json_str(s, mp, mstr)) return false;
            size_t sp = mstr.find(' ');
            if (sp != std::string::npos) {
                auto ia = vocab.find(mstr.substr(0, sp));
                auto ib = vocab.find(mstr.substr(sp + 1));
                if (ia != vocab.end() && ib != vocab.end()) {
                    const uint64_t k = ((uint64_t) (uint32_t) ia->second << 32) | (uint32_t) ib->second;
                    merge_rank.emplace(k, rank);
                }
            }
            ++rank;
        }
        loaded = !vocab.empty() && !merge_rank.empty();
        return loaded;
    }

    // Fast zero-regex ASCII pre-tokenizer matching DeepSeek-V4.1's exact 3 Split regexes
    // (returns false if utf8 contains any non-ASCII byte >= 0x80, caller falls back to unicode_regex_split).
    static bool is_ascii_letter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
    static bool is_ascii_digit(unsigned char c)  { return (c >= '0' && c <= '9'); }
    static bool is_ascii_ws(unsigned char c)     { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }
    static bool is_ascii_ps(unsigned char c)     { return c >= 0x21 && c <= 0x7E && !is_ascii_letter(c) && !is_ascii_digit(c); }

    static void push_byte_encoded(std::vector<std::string> & chunks, const std::string & s, size_t a, size_t b) {
        if (a >= b) return;
        static const std::vector<std::string> lut = []() {
            std::vector<std::string> v(256);
            for (int i = 0; i < 256; ++i) v[i] = unicode_byte_to_utf8((uint8_t) i);
            return v;
        }();
        std::string out;
        out.reserve((b - a) * 2);
        for (size_t i = a; i < b; ++i) out.append(lut[(unsigned char) s[i]]);
        chunks.push_back(std::move(out));
    }

    static bool split_ds41_ascii(const std::string & s, std::vector<std::string> & chunks) {
        chunks.clear();
        const size_t n = s.size();
        for (size_t i = 0; i < n; ++i) if ((unsigned char) s[i] >= 0x80) return false;

        // Pass 1: split on \p{N}{1,3} (digits in runs of 1..3), then apply regex 3 on each non-digit span.
        auto emit_span = [&](size_t a, size_t b) {
            size_t i = a;
            while (i < b) {
                const unsigned char c = (unsigned char) s[i];
                // Branch 1: [P/S][A-Za-z]+
                if (is_ascii_ps(c) && i + 1 < b && is_ascii_letter((unsigned char) s[i + 1])) {
                    size_t j = i + 2;
                    while (j < b && is_ascii_letter((unsigned char) s[j])) ++j;
                    push_byte_encoded(chunks, s, i, j);
                    i = j;
                    continue;
                }
                // Branch 2: [^\r\n L P S]?[L]+
                if (is_ascii_letter(c)) {
                    size_t j = i + 1;
                    while (j < b && is_ascii_letter((unsigned char) s[j])) ++j;
                    push_byte_encoded(chunks, s, i, j);
                    i = j;
                    continue;
                }
                if (c != '\r' && c != '\n' && !is_ascii_ps(c) && i + 1 < b && is_ascii_letter((unsigned char) s[i + 1])) {
                    size_t j = i + 2;
                    while (j < b && is_ascii_letter((unsigned char) s[j])) ++j;
                    push_byte_encoded(chunks, s, i, j);
                    i = j;
                    continue;
                }
                // Branch 3: ' '?[P/S]+[\r\n]*
                if (is_ascii_ps(c) || (c == ' ' && i + 1 < b && is_ascii_ps((unsigned char) s[i + 1]))) {
                    size_t j = (c == ' ') ? (i + 2) : (i + 1);
                    while (j < b && is_ascii_ps((unsigned char) s[j])) ++j;
                    while (j < b && (s[j] == '\r' || s[j] == '\n')) ++j;
                    push_byte_encoded(chunks, s, i, j);
                    i = j;
                    continue;
                }
                // Branch 4: \s*[\r\n]+
                if (is_ascii_ws(c)) {
                    size_t j = i;
                    size_t last_nl = b;
                    while (j < b && is_ascii_ws((unsigned char) s[j])) {
                        if (s[j] == '\r' || s[j] == '\n') last_nl = j + 1;
                        ++j;
                    }
                    if (last_nl != b) {
                        push_byte_encoded(chunks, s, i, last_nl);
                        i = last_nl;
                        continue;
                    }
                    // Branch 5: \s+(?!\S)  (if whitespace run followed by non-ws, leave 1 ws for next token)
                    if (j < b && (j - i) > 1) {
                        push_byte_encoded(chunks, s, i, j - 1);
                        i = j - 1;
                        continue;
                    }
                    // Branch 6: \s+
                    push_byte_encoded(chunks, s, i, j);
                    i = j;
                    continue;
                }
                // Fallback: single byte (shouldn't happen for ASCII)
                push_byte_encoded(chunks, s, i, i + 1);
                ++i;
            }
        };

        size_t pos = 0;
        while (pos < n) {
            if (is_ascii_digit((unsigned char) s[pos])) {
                size_t j = pos;
                while (j < n && (j - pos) < 3 && is_ascii_digit((unsigned char) s[j])) ++j;
                push_byte_encoded(chunks, s, pos, j);
                pos = j;
            } else {
                size_t j = pos;
                while (j < n && !is_ascii_digit((unsigned char) s[j])) ++j;
                emit_span(pos, j);
                pos = j;
            }
        }
        return true;
    }

    // Encode a UTF-8 string into DeepSeek-V4.1 BPE token IDs (thread-safe when cache is thread-local).
    void encode(const std::string & utf8, std::vector<int32_t> & out,
                std::vector<std::string> & syms, std::vector<int32_t> & ids,
                std::vector<int32_t> & tmp_ids,
                std::unordered_map<std::string, std::vector<int32_t>> * cache = nullptr) const {
        out.clear();
        if (!loaded || utf8.empty()) return;
        std::vector<std::string> chunks;
        if (!split_ds41_ascii(utf8, chunks)) {
            chunks = unicode_regex_split(utf8, pre_re, /*byte_encode=*/true);
        }
        auto * use_map = cache ? cache : &chunk_cache;
        for (const auto & w : chunks) {
            if (w.empty()) continue;
            auto direct = vocab.find(w);
            if (direct != vocab.end()) {
                out.push_back(direct->second);
                continue;
            }
            if (use_map) {
                auto cit = use_map->find(w);
                if (cit != use_map->end()) {
                    out.insert(out.end(), cit->second.begin(), cit->second.end());
                    continue;
                }
            }
            // Split w into UTF-8 codepoints (each GPT-2 byte-encoded char is 1 codepoint)
            syms.clear();
            ids.clear();
            for (size_t i = 0; i < w.size(); ) {
                unsigned char c = (unsigned char) w[i];
                size_t len = (c < 0x80) ? 1 : ((c < 0xE0) ? 2 : ((c < 0xF0) ? 3 : 4));
                if (i + len > w.size()) len = w.size() - i;
                std::string cp = w.substr(i, len);
                auto it = vocab.find(cp);
                if (it != vocab.end()) {
                    syms.push_back(std::move(cp));
                    ids.push_back(it->second);
                }
                i += len;
            }
            while (syms.size() >= 2) {
                int32_t best_rank = std::numeric_limits<int32_t>::max();
                size_t best_i = 0;
                for (size_t i = 0; i + 1 < syms.size(); ++i) {
                    const uint64_t k = ((uint64_t) (uint32_t) ids[i] << 32) | (uint32_t) ids[i + 1];
                    auto it = merge_rank.find(k);
                    if (it != merge_rank.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_i = i;
                    }
                }
                if (best_rank == std::numeric_limits<int32_t>::max()) break;
                syms[best_i] += syms[best_i + 1];
                auto it = vocab.find(syms[best_i]);
                ids[best_i] = (it != vocab.end()) ? it->second : -1;
                syms.erase(syms.begin() + (ptrdiff_t) best_i + 1);
                ids.erase(ids.begin() + (ptrdiff_t) best_i + 1);
            }
            tmp_ids.clear();
            for (int32_t id : ids) if (id >= 0) tmp_ids.push_back(id);
            if (use_map && use_map->size() < 65536) {
                use_map->emplace(w, tmp_ids);
            }
            out.insert(out.end(), tmp_ids.begin(), tmp_ids.end());
        }
    }

    void encode(const std::string & utf8, std::vector<int32_t> & out) const {
        std::vector<std::string> syms;
        std::vector<int32_t> ids, tmp_ids;
        encode(utf8, out, syms, ids, tmp_ids, &chunk_cache);
    }
};

struct nc_engram_host {
    bool enabled = false;
    bool prefill_only = false;
    bool shuffled = false;
    uint64_t shuffle_seed = 42;
    int window_tokens = 8;
    float alpha = 0.80f;
    float tau   = 0.05f;
    float smask[3] = { 0.0f, 0.0f, 1.0f };

    // Hash metadata (slot 0 = Layer 1)
    uint64_t mult[NC_ENG_N_GRAM] = {};
    uint32_t head_offsets[NC_ENG_N_COLS] = {};
    uint32_t head_primes[NC_ENG_N_COLS] = {};
    int64_t  pad_mapped = 2;
    uint64_t engram_ne1 = 0;
    uint64_t data_offset = 192;
    std::vector<int32_t> token_map;

    // Recipient NemoChonk vocab (tekken token_id -> raw UTF-8 bytes) + DS4.1 BPE
    std::vector<std::string> nano_pieces;
    std::vector<uint8_t>     nano_ctrl;
    nc_ds41_bpe ds_bpe;

    // Read-only mmap of DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file
    int fd = -1;
    uint8_t * mmap_ptr = nullptr;
    size_t mmap_len = 0;

    // Host staging for adapter upload (freed after GPU upload)
    std::vector<uint16_t> kv_f16_host;
    std::vector<float>    gate_f32_host;

    // Causal token history for active sequence
    std::vector<int32_t> hist;

    ~nc_engram_host() { close_mmap(); }

    void close_mmap() {
        if (mmap_ptr && mmap_ptr != MAP_FAILED) { munmap(mmap_ptr, mmap_len); mmap_ptr = nullptr; }
        if (fd >= 0) { close(fd); fd = -1; }
        mmap_len = 0;
    }

    bool smask2_only() const { return smask[0] == 0.0f && smask[1] == 0.0f && smask[2] != 0.0f; }

    static bool parse_u64_field(const std::string & s, const char * key, uint64_t & out) {
        size_t p = s.find(std::string("\"") + key + "\"");
        if (p == std::string::npos) return false;
        p = s.find(':', p);
        if (p == std::string::npos) return false;
        const char * c = s.c_str() + p + 1;
        while (*c && (*c == ' ' || *c == '\t' || *c == '\n' || *c == '\r')) ++c;
        char * nxt = nullptr;
        unsigned long long v = std::strtoull(c, &nxt, 10);
        if (nxt == c) return false;
        out = (uint64_t) v;
        return true;
    }

    static bool parse_u64_array(const std::string & s, const char * key, std::vector<uint64_t> & out) {
        size_t p = s.find(std::string("\"") + key + "\"");
        if (p == std::string::npos) return false;
        p = s.find('[', p);
        if (p == std::string::npos) return false;
        size_t e = s.find(']', p);
        if (e == std::string::npos) return false;
        out.clear();
        const char * c = s.c_str() + p + 1;
        const char * end = s.c_str() + e;
        while (c < end) {
            while (c < end && (*c == ' ' || *c == '\t' || *c == '\n' || *c == '\r' || *c == ',' || *c == '"')) ++c;
            if (c >= end) break;
            char * nxt = nullptr;
            unsigned long long v = std::strtoull(c, &nxt, 10);
            if (nxt == c) break;
            out.push_back((uint64_t) v);
            c = nxt;
            if (c < end && *c == '"') ++c;
        }
        return !out.empty();
    }

    static bool read_file_bytes(const std::string & path, std::vector<uint8_t> & out) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        const auto sz = f.tellg();
        if (sz <= 0) return false;
        out.resize((size_t) sz);
        f.seekg(0);
        return (bool) f.read((char *) out.data(), sz);
    }

    bool init_from_env(const qz_gguf & g) {
        const char * dir_e = getenv("QZ_NC_ENGRAM_DIR");
        if (!dir_e || !dir_e[0]) dir_e = getenv("NEMOSAND_ADAPTER_DIR");
        if (!dir_e || !dir_e[0]) return false;

        std::string dir(dir_e);
        while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
        auto parent_dir = [&](const std::string & d) -> std::string {
            size_t sl = d.rfind('/');
            return (sl == std::string::npos) ? "." : d.substr(0, sl);
        };
        const std::string pdir = parent_dir(dir);

        const char * ef = getenv("QZ_NC_ENGRAM_FILE");
        if (!ef || !ef[0]) ef = getenv("NEMOSAND_ENGRAM_FILE");
        const std::string engram_path = (ef && ef[0]) ? std::string(ef) : (pdir + "/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file");

        const char * tf = getenv("QZ_NC_ENGRAM_TOK");
        const std::string tok_path = (tf && tf[0]) ? std::string(tf) : (pdir + "/ds41_tokenizer.json");

        const std::string meta_path = dir + "/ds41_engram_meta.json";
        const std::string tmap_path = dir + "/ds41_token_map.bin";
        const std::string kv_path   = dir + "/adapter_m4mx_slot0_kv_f16.bin";
        const std::string gate_path = dir + "/adapter_m4mx_slot0_gate_f32.bin";

        if (const char * e = getenv("QZ_NC_ENGRAM_ALPHA")) alpha = (float) atof(e);
        if (const char * e = getenv("QZ_NC_ENGRAM_TAU"))   tau   = (float) atof(e);
        if (const char * e = getenv("QZ_NC_ENGRAM_SMASK")) std::sscanf(e, "%f,%f,%f", &smask[0], &smask[1], &smask[2]);
        if (const char * e = getenv("QZ_NC_ENGRAM_SHUFFLE")) shuffled = (atoi(e) != 0);
        if (const char * e = getenv("QZ_NC_ENGRAM_PREFILL_ONLY")) prefill_only = (atoi(e) != 0);
        if (const char * e = getenv("QZ_NC_ENGRAM_WINDOW")) window_tokens = std::max(1, atoi(e));

        // 1. Load metadata JSON
        std::vector<uint8_t> meta_b;
        if (!read_file_bytes(meta_path, meta_b)) {
            fprintf(stderr, "nc_engram: failed reading %s\n", meta_path.c_str());
            return false;
        }
        std::string meta_s((const char *) meta_b.data(), meta_b.size());
        std::vector<uint64_t> mult_v, off_v, prm_v;
        uint64_t pad_u = 2;
        if (!parse_u64_field(meta_s, "engram_ne1", engram_ne1) ||
            !parse_u64_field(meta_s, "engram_data_offset", data_offset) ||
            !parse_u64_array(meta_s, "layer_multipliers_u64", mult_v) ||
            !parse_u64_array(meta_s, "head_offsets", off_v) ||
            !parse_u64_array(meta_s, "head_vocab_sizes", prm_v) ||
            mult_v.size() < 4 || off_v.size() < 24 || prm_v.size() < 24) {
            fprintf(stderr, "nc_engram: invalid meta json %s\n", meta_path.c_str());
            return false;
        }
        if (parse_u64_field(meta_s, "engram_pad_mapped_id", pad_u)) pad_mapped = (int64_t) pad_u;
        for (int i = 0; i < NC_ENG_N_GRAM; ++i) mult[i] = mult_v[i];
        for (int i = 0; i < NC_ENG_N_COLS; ++i) {
            head_offsets[i] = (uint32_t) off_v[i];
            head_primes[i]  = (uint32_t) prm_v[i];
        }

        // 2. Load token_map
        std::vector<uint8_t> tmap_b;
        if (!read_file_bytes(tmap_path, tmap_b) || (tmap_b.size() % 4) != 0) {
            fprintf(stderr, "nc_engram: failed reading %s\n", tmap_path.c_str());
            return false;
        }
        token_map.resize(tmap_b.size() / 4);
        memcpy(token_map.data(), tmap_b.data(), tmap_b.size());

        // 3. Load recipient NemoChonk vocab from GGUF (byte-level tekken pieces -> raw UTF-8)
        const int64_t tk_key = g.key("tokenizer.ggml.tokens");
        const int64_t tt_key = g.key("tokenizer.ggml.token_type");
        if (tk_key < 0) {
            fprintf(stderr, "nc_engram: missing tokenizer.ggml.tokens in model GGUF\n");
            return false;
        }
        const size_t nv = gguf_get_arr_n(g.ctx, tk_key);
        nano_pieces.resize(nv);
        nano_ctrl.assign(nv, 0);
        const int32_t * ttypes = (tt_key >= 0) ? (const int32_t *) gguf_get_arr_data(g.ctx, tt_key) : nullptr;
        for (size_t id = 0; id < nv; ++id) {
            const char * piece = gguf_get_arr_str(g.ctx, tk_key, id);
            if (id < 1000 || (ttypes && ttypes[id] == 3)) {
                nano_ctrl[id] = 1;
            } else if (piece) {
                nano_pieces[id] = unicode_utf8_to_byte_decode(piece);
            }
        }

        // 4. Load DeepSeek-V4.1 BPE tokenizer
        if (!ds_bpe.load(tok_path)) {
            fprintf(stderr, "nc_engram: failed loading DS4.1 tokenizer %s\n", tok_path.c_str());
            return false;
        }

        // 5. Load Slot-0 adapter weights
        std::vector<uint8_t> kv_b, gt_b;
        const size_t exp_kv = (size_t) NC_ENG_KV_ROWS * NC_ENG_ROW_DIM * sizeof(uint16_t);
        const size_t exp_gt = (size_t) NC_ENG_N_STREAM * NC_ENG_N_EMBD * sizeof(float);
        if (!read_file_bytes(kv_path, kv_b) || kv_b.size() != exp_kv ||
            !read_file_bytes(gate_path, gt_b) || gt_b.size() != exp_gt) {
            fprintf(stderr, "nc_engram: failed reading adapter bins (%s / %s)\n", kv_path.c_str(), gate_path.c_str());
            return false;
        }
        kv_f16_host.resize(exp_kv / 2);
        memcpy(kv_f16_host.data(), kv_b.data(), exp_kv);
        gate_f32_host.resize(exp_gt / 4);
        memcpy(gate_f32_host.data(), gt_b.data(), exp_gt);

        // 6. mmap the 208.9 GB DeepSeek-V4.1 Engram Q8_0 file read-only
        fd = open(engram_path.c_str(), O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "nc_engram: cannot open %s\n", engram_path.c_str());
            return false;
        }
        struct stat st_buf = {};
        if (fstat(fd, &st_buf) != 0 || (uint64_t) st_buf.st_size < data_offset + engram_ne1 * (uint64_t) NC_ENG_ROW_BYTES) {
            fprintf(stderr, "nc_engram: %s size mismatch (%lld bytes)\n", engram_path.c_str(), (long long) st_buf.st_size);
            close_mmap();
            return false;
        }
        mmap_len = (size_t) st_buf.st_size;
        mmap_ptr = (uint8_t *) mmap(nullptr, mmap_len, PROT_READ, MAP_SHARED, fd, 0);
        if (mmap_ptr == MAP_FAILED) {
            mmap_ptr = nullptr;
            fprintf(stderr, "nc_engram: mmap failed for %s\n", engram_path.c_str());
            close_mmap();
            return false;
        }
        // Disable sequential read-ahead on random 4 KB Engram lookups (avoids 32x USB read amplification!)
        ::madvise(mmap_ptr, mmap_len, MADV_RANDOM);
        enabled = true;
        fprintf(stderr, "nemochonk: NemoSand Engram ENABLED (slot0 L1 | alpha=%.2f tau=%.3f smask=%.1f,%.1f,%.1f%s%s | %.1f GB mmap)\n",
                alpha, tau, smask[0], smask[1], smask[2],
                shuffled ? " SHUFFLED" : "", prefill_only ? " PREFILL_ONLY" : "",
                (double) mmap_len / 1e9);
        return true;
    }

    // Decode GPT-2 ByteLevel-encoded GGUF piece (tekken stores raw UTF-8 or ByteLevel) -> raw UTF-8 bytes.
    static std::string unicode_utf8_to_byte_decode(const char * piece) {
        // Tekken in GGUF stores GPT-2 byte-encoded strings (Ġ = space, Ċ = newline, etc.)
        // Convert each GPT-2 byte-level codepoint back to its original byte.
        static const std::unordered_map<std::string, uint8_t> rev = []() {
            std::unordered_map<std::string, uint8_t> m;
            m.reserve(256);
            for (int b = 0; b < 256; ++b) m[unicode_byte_to_utf8((uint8_t) b)] = (uint8_t) b;
            return m;
        }();
        std::string out;
        const size_t n = std::strlen(piece);
        out.reserve(n);
        for (size_t i = 0; i < n; ) {
            unsigned char c = (unsigned char) piece[i];
            size_t len = (c < 0x80) ? 1 : ((c < 0xE0) ? 2 : ((c < 0xF0) ? 3 : 4));
            if (i + len > n) len = n - i;
            std::string cp(piece + i, len);
            auto it = rev.find(cp);
            if (it != rev.end()) out.push_back((char) it->second);
            else out.append(cp);
            i += len;
        }
        return out;
    }

    static inline int32_t shuffle_in_bucket(int32_t row_id, uint32_t offset, uint32_t prime, uint64_t seed, int col) {
        uint64_t r = (uint64_t) ((uint32_t) row_id - offset);
        uint64_t x = r + 0x9e3779b97f4a7c15ULL * (seed * 64ULL + (uint64_t) col + 1ULL);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x = x ^ (x >> 31);
        return (int32_t) (offset + (uint32_t) (x % (uint64_t) prime));
    }

    void hash_slot0(const std::vector<int32_t> & ds_ids, bool dead_cur, int32_t * out_rows) const {
        auto cid = [&](int32_t t) -> int64_t {
            if (t < 0 || (size_t) t >= token_map.size()) return -1;
            return (int64_t) token_map[(size_t) t];
        };
        const int n_ds = (int) ds_ids.size();
        uint64_t toks[NC_ENG_N_GRAM];
        bool blocked = dead_cur || n_ds <= 0;
        int64_t c0 = blocked ? -1 : cid(ds_ids[n_ds - 1]);
        blocked = blocked || (c0 == -1);
        toks[0] = blocked ? (uint64_t) pad_mapped : (uint64_t) c0;
        for (int s = 1; s < NC_ENG_N_GRAM; ++s) {
            const int idx = n_ds - 1 - s;
            const int64_t c = (idx < 0) ? -1 : cid(ds_ids[idx]);
            blocked = blocked || (c == -1);
            toks[s] = blocked ? (uint64_t) pad_mapped : (uint64_t) c;
        }
        uint64_t rolling = toks[0] * mult[0];
        for (int o = 1; o < NC_ENG_N_GRAM; ++o) {
            rolling ^= toks[o] * mult[o];
            for (int h = 0; h < NC_ENG_HEADS_PER; ++h) {
                const int col = (o - 1) * NC_ENG_HEADS_PER + h;
                int32_t rid = (int32_t) (rolling % head_primes[col] + head_offsets[col]);
                if (shuffled) rid = shuffle_in_bucket(rid, head_offsets[col], head_primes[col], shuffle_seed, col);
                out_rows[col] = rid;
            }
        }
    }

    void reset() { hist.clear(); }

    void restore_prefix(const std::vector<uint64_t> & pkeys, int n_cached) {
        hist.resize((size_t) n_cached);
        for (int i = 0; i < n_cached; ++i) hist[i] = (int32_t) (uint32_t) pkeys[i];
    }

    // Prepare raw Q8_0 Engram rows [m, 6528 B] + keep[m] for tokens[0..m-1] at positions p0..p0+m-1.
    void prepare_tokens(const int32_t * toks, int p0, int m,
                        uint8_t * dst_q8_raw, float * dst_keep,
                        const int32_t * irow = nullptr) {
        if (!enabled || !mmap_ptr) return;
        if (p0 == 0) hist.clear();
        if ((int) hist.size() < p0 + m) hist.resize((size_t) (p0 + m), -1);
        for (int i = 0; i < m; ++i) {
            const bool is_img = (irow && irow[i] >= 0);
            hist[(size_t) (p0 + i)] = is_img ? -1 : toks[i];
        }

        const bool skip_dec = prefill_only && (m == 1);
        static const bool prof = (getenv("QZ_NC_ENGRAM_PROF") != nullptr && atoi(getenv("QZ_NC_ENGRAM_PROF")) != 0);
        const auto tp0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::vector<int32_t> all_rids((size_t) m * NC_ENG_N_COLS, -1);
        std::vector<uint8_t> is_dead((size_t) m, 1);

        const uint8_t * base = mmap_ptr + data_offset;
        const uintptr_t pmask = ~(uintptr_t) 4095ULL;

        auto work_range = [&](int i0, int i1, bool is_mt) {
            std::string utf8;
            utf8.reserve(512);
            std::vector<int32_t> ds_ids, ids_s, tmp_s;
            ds_ids.reserve(128);
            std::vector<std::string> syms_s;
            std::unordered_map<std::string, std::vector<int32_t>> local_cache;
            if (is_mt) local_cache.reserve(4096);
            auto * cache_ptr = is_mt ? &local_cache : &ds_bpe.chunk_cache;

            // Phase 1: BPE + 24-head 4-gram hash (with per-thread chunk cache!)
            for (int i = i0; i < i1; ++i) {
                const int pos = p0 + i;
                const int32_t tk = hist[(size_t) pos];
                const bool dead = skip_dec || tk < 0 || (size_t) tk >= nano_ctrl.size() || nano_ctrl[(size_t) tk] != 0;
                is_dead[(size_t) i] = dead ? 1 : 0;
                dst_keep[i] = dead ? 0.0f : 1.0f;
                if (dead) continue;

                int start = std::max(0, pos - (window_tokens - 1));
                for (int k = pos; k >= start; --k) {
                    const int32_t t = hist[(size_t) k];
                    if (t < 0 || (size_t) t >= nano_ctrl.size() || nano_ctrl[(size_t) t] != 0) {
                        start = k + 1;
                        break;
                    }
                }
                utf8.clear();
                for (int k = start; k <= pos; ++k) utf8.append(nano_pieces[(size_t) hist[(size_t) k]]);
                ds_bpe.encode(utf8, ds_ids, syms_s, ids_s, tmp_s, cache_ptr);
                hash_slot0(ds_ids, false, all_rids.data() + (size_t) i * NC_ENG_N_COLS);
            }
            // Phase 2: Batch MADV_WILLNEED for this slice (concurrent across all threads + rows!)
            for (int i = i0; i < i1; ++i) {
                if (is_dead[(size_t) i]) continue;
                const int32_t * r = all_rids.data() + (size_t) i * NC_ENG_N_COLS;
                for (int c = 0; c < NC_ENG_N_COLS; ++c) {
                    const int32_t rid = r[c];
                    if (rid >= 0 && (uint64_t) rid < engram_ne1) {
                        const uint8_t * ptr = base + (uint64_t) rid * (uint64_t) NC_ENG_ROW_BYTES;
                        uintptr_t pa = ((uintptr_t) ptr) & pmask;
                        uintptr_t pe = ((uintptr_t) (ptr + NC_ENG_ROW_BYTES - 1)) & pmask;
                        ::madvise((void *) pa, (pe - pa) + 4096ULL, MADV_WILLNEED);
                    }
                }
            }
            // Phase 3: Zero-dequant raw Q8_0 memcpy into pinned host buffer
            for (int i = i0; i < i1; ++i) {
                uint8_t * dst_tok = dst_q8_raw + (size_t) i * NC_ENG_TOK_BYTES;
                if (is_dead[(size_t) i]) {
                    memset(dst_tok, 0, NC_ENG_TOK_BYTES);
                    continue;
                }
                const int32_t * r = all_rids.data() + (size_t) i * NC_ENG_N_COLS;
                for (int c = 0; c < NC_ENG_N_COLS; ++c) {
                    const int32_t rid = r[c];
                    uint8_t * dst_col = dst_tok + (size_t) c * NC_ENG_ROW_BYTES;
                    if (rid >= 0 && (uint64_t) rid < engram_ne1) {
                        memcpy(dst_col, base + (uint64_t) rid * (uint64_t) NC_ENG_ROW_BYTES, NC_ENG_ROW_BYTES);
                    } else {
                        memset(dst_col, 0, NC_ENG_ROW_BYTES);
                    }
                }
            }
        };

        const int n_thr = (m >= 64) ? std::min(8, std::max(1, (int) std::thread::hardware_concurrency())) : 1;
        if (n_thr == 1) {
            work_range(0, m, false);
        } else {
            std::vector<std::thread> pool;
            pool.reserve((size_t) n_thr);
            const int chunk = (m + n_thr - 1) / n_thr;
            for (int t = 0; t < n_thr; ++t) {
                const int i0 = t * chunk;
                const int i1 = std::min(m, i0 + chunk);
                if (i0 < i1) pool.emplace_back(work_range, i0, i1, true);
            }
            for (auto & th : pool) th.join();
        }
        if (prof) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            static int cnt = 0;
            if (m > 1 || (cnt++ % 32 == 0))
                fprintf(stderr, "nc_engram_prof: m=%d p0=%d thr=%d cpu=%.2f ms (%.3f ms/tok)\n", m, p0, n_thr, ms, ms / m);
        }
    }
};

} // namespace nc
