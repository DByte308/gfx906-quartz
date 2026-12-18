// Hugepage-backed pinned host allocations for large shared host weights
// (e.g. Qwen4's 22 GB PLE n-gram table, Q8_0 or FP16/BF16/F32).
//
// Aligns anonymous mappings to the host's transparent hugepage PMD size
// (queried from sysfs, defaulting to 2 MB), advises MADV_HUGEPAGE, pre-faults
// one byte per hugepage so the kernel backs the VMA with PMD hugepages before
// hipHostRegister walks the page tables, and falls back to hipHostMalloc if
// registration fails or for allocations smaller than one hugepage.
//
// Two addresses. The GPUs read a registered range at the address
// hipHostGetDevicePointer gives, which on some ROCm stacks (kernel 6.12 with a
// P2P patch, for one) is not its host address. qz_host_alloc returns that GPU
// address, the one kernels take, as hipHostMalloc memory has a single address
// for both; qz_host_cpu() gives the host address to write through, and
// qz_host_free() takes the GPU one.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <sys/mman.h>
#include <unordered_map>

namespace qz_host_detail {

inline size_t hugepage_size() {
    static const size_t sz = []() -> size_t {
        size_t v = 0;
        if (FILE * f = fopen("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size", "r")) {
            if (fscanf(f, "%zu", &v) != 1) v = 0;
            fclose(f);
        }
        // Validate power of two and >= 64 KB; default to 2 MB if unavailable.
        if (v >= (64u << 10) && (v & (v - 1)) == 0) return v;
        return (size_t) 2 << 20;
    }();
    return sz;
}

struct mapping {
    void * host;      // the CPU address of the range
    size_t bytes;     // its mapped length
};

struct registry {
    std::mutex mu;
    std::unordered_map<void *, mapping> maps;   // keyed by the GPU address
};

inline registry & reg() {
    static registry r;
    return r;
}

// the address every device reads the registered range `host` at; nullptr when
// the devices disagree (one pointer could not serve them all)
inline void * device_address(void * host) {
    int n = 0, cur = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || hipGetDevice(&cur) != hipSuccess) return nullptr;
    void * addr = nullptr;
    for (int d = 0; d < n; d++) {
        void * dp = nullptr;
        if (hipSetDevice(d) != hipSuccess || hipHostGetDevicePointer(&dp, host, 0) != hipSuccess || !dp ||
            (addr && dp != addr)) { addr = nullptr; break; }
        addr = dp;
    }
    (void) hipSetDevice(cur);
    return addr;
}

} // namespace qz_host_detail

inline hipError_t qz_host_alloc(void ** out, size_t bytes,
                                unsigned flags = hipHostMallocPortable | hipHostMallocMapped) {
    if (!out) return hipErrorInvalidValue;
    *out = nullptr;
    if (bytes == 0) return hipSuccess;

    const size_t hp = qz_host_detail::hugepage_size();
    const unsigned supported_flags = hipHostMallocPortable | hipHostMallocMapped;
    if (bytes >= hp && bytes <= SIZE_MAX - 2 * hp && (flags & ~supported_flags) == 0) {
        const size_t map_bytes = (bytes + hp - 1) & ~(hp - 1);
        const size_t raw_bytes = map_bytes + hp;
        void * raw = mmap(nullptr, raw_bytes, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw != MAP_FAILED) {
            const uintptr_t base = (uintptr_t) raw;
            const uintptr_t aligned_addr = (base + hp - 1) & ~(uintptr_t)(hp - 1);
            const size_t head = aligned_addr - base;
            const size_t tail = (base + raw_bytes) - (aligned_addr + map_bytes);
            if (head) munmap(raw, head);
            if (tail) munmap((void *) (aligned_addr + map_bytes), tail);
            void * aligned = (void *) aligned_addr;
#ifdef MADV_HUGEPAGE
            (void) madvise(aligned, map_bytes, MADV_HUGEPAGE);
#endif
            // Pre-fault one byte per hugepage so PMD pages are instantiated before IOMMU mapping.
            auto * p = (volatile uint8_t *) aligned;
            for (size_t o = 0; o < map_bytes; o += hp) p[o] = 0;

            unsigned rflags = 0;
            if (flags & hipHostMallocPortable) rflags |= hipHostRegisterPortable;
            if (flags & hipHostMallocMapped)   rflags |= hipHostRegisterMapped;
            if (hipHostRegister(aligned, map_bytes, rflags) == hipSuccess) {
                void * gpu = qz_host_detail::device_address(aligned);
                if (!gpu) {
                    fprintf(stderr, "host memory: the GPUs map a registered range at different addresses\n");
                    (void) hipHostUnregister(aligned);
                    munmap(aligned, map_bytes);
                    return hipErrorInvalidValue;
                }
                std::lock_guard<std::mutex> lk(qz_host_detail::reg().mu);
                qz_host_detail::reg().maps.emplace(gpu, qz_host_detail::mapping{aligned, map_bytes});
                *out = gpu;
                return hipSuccess;
            }
            munmap(aligned, map_bytes);
        }
    }
    return hipHostMalloc(out, bytes, flags);
}

// the CPU address of `p`, a pointer into a qz_host_alloc buffer (its GPU address
// plus an offset); `p` itself for hipHostMalloc memory
inline void * qz_host_cpu(void * p) {
    auto & r = qz_host_detail::reg();
    std::lock_guard<std::mutex> lk(r.mu);
    for (const auto & m : r.maps) {
        const uintptr_t g = (uintptr_t) m.first, a = (uintptr_t) p;
        if (a >= g && a < g + m.second.bytes) return (char *) m.second.host + (a - g);
    }
    return p;
}

// takes the GPU address qz_host_alloc returned
inline hipError_t qz_host_free(void * ptr) {
    if (!ptr) return hipSuccess;
    qz_host_detail::mapping m{nullptr, 0};
    {
        auto & r = qz_host_detail::reg();
        std::lock_guard<std::mutex> lk(r.mu);
        auto it = r.maps.find(ptr);
        if (it != r.maps.end()) {
            m = it->second;
            r.maps.erase(it);
        }
    }
    if (m.host) {
        hipError_t e = hipHostUnregister(m.host);
        munmap(m.host, m.bytes);
        return e;
    }
    return hipHostFree(ptr);
}
