#pragma once
// Environment variables, read the same way everywhere: unset or empty is the default.
// An on/off variable is on for any value but 0.

#include <cstdlib>
#include <cstring>

inline const char * qz_env_str(const char * name) {   // the value, or null when unset or empty
    const char * v = std::getenv(name);
    return v && *v ? v : nullptr;
}
inline bool qz_env_on(const char * name) {
    const char * v = qz_env_str(name);
    return v && std::strcmp(v, "0") != 0;
}
inline int qz_env_int(const char * name, int def) {
    const char * v = qz_env_str(name);
    return v ? std::atoi(v) : def;
}
// The encoded-image LRU cache of every arch: a request's images must all be in it at
// once, so it is also the most images a request can carry. Each entry is host memory,
// 4 * hidden bytes per image token (qwen4: 8 KB, so 32 MB for a 4096-token image).
inline int qz_img_cache_cap() {
    static const int cap = [] { const int v = qz_env_int("QZ_IMG_CACHE", 128); return v < 1 ? 1 : v; }();
    return cap;
}
inline double qz_env_f(const char * name, double def) {
    const char * v = qz_env_str(name);
    return v ? std::atof(v) : def;
}
