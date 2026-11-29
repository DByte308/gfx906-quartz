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
inline double qz_env_f(const char * name, double def) {
    const char * v = qz_env_str(name);
    return v ? std::atof(v) : def;
}
