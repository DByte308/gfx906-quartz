#pragma once

#include "loader.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {

namespace fs = std::filesystem;

void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

void hip_check(hipError_t error, const char * operation) {
    if (error != hipSuccess) throw std::runtime_error(std::string(operation) + " failed: " + hipGetErrorString(error));
}

template <class T> struct device_buffer {
    T * data = nullptr;
    explicit device_buffer(size_t count) { hip_check(hipMalloc(&data, count * sizeof(T)), "hipMalloc"); }
    ~device_buffer() { (void) hipFree(data); }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
};

struct probe_weights : qz_loader {
    ~probe_weights() {
        for (const auto & t : ts) {
            if (t.vals) (void) qz_dfree(t.vals);
            if (t.scal) (void) qz_dfree(t.scal);
        }
    }

    const qz_dev_tensor & tensor(const std::string & name) const {
        const auto * t = get(name.c_str());
        if (!t || !t->vals) throw std::runtime_error("missing tensor " + name);
        return *t;
    }
};

int select_mi50() {
    int count = 0;
    hip_check(hipGetDeviceCount(&count), "hipGetDeviceCount");
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        hip_check(hipGetDeviceProperties(&prop, i), "hipGetDeviceProperties");
        if (strncmp(prop.gcnArchName, "gfx906", 6) == 0) {
            fprintf(stderr, "dflash2 probe: HIP %d %s\n", i, prop.gcnArchName);
            return i;
        }
    }
    throw std::runtime_error("no visible gfx906 device");
}

void write_tensor(const fs::path & directory, const std::string & name, const float * data, size_t count) {
    std::vector<float> values(count);
    hip_check(hipMemcpy(values.data(), data, count * sizeof(float), hipMemcpyDeviceToHost), "copy output tensor");
    std::ofstream out(directory / (name + ".f32"), std::ios::binary);
    out.write(reinterpret_cast<const char *>(values.data()), count * sizeof(float));
    out.close();
    if (!out) throw std::runtime_error("cannot write " + name);
}

} // namespace
