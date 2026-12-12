// Hugepage-backed pinned host allocations for large shared host weights
// (e.g. Qwen4's 22 GB PLE n-gram table, Q8_0 or FP16/BF16/F32).
//
// Aligns anonymous mappings to the host's transparent hugepage PMD size
// (queried from sysfs, defaulting to 2 MB), advises MADV_HUGEPAGE, pre-faults
// one byte per hugepage so the kernel backs the VMA with PMD hugepages before
// hipHostRegister walks the page tables, and falls back to hipHostMalloc if
// registration fails or for allocations smaller than one hugepage.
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

struct registry {
    std::mutex mu;
    std::unordered_map<void *, size_t> maps;
};

inline registry & reg() {
    static registry r;
    return r;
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
                std::lock_guard<std::mutex> lk(qz_host_detail::reg().mu);
                qz_host_detail::reg().maps.emplace(aligned, map_bytes);
                *out = aligned;
                return hipSuccess;
            }
            munmap(aligned, map_bytes);
        }
    }
    return hipHostMalloc(out, bytes, flags);
}

inline hipError_t qz_host_free(void * ptr) {
    if (!ptr) return hipSuccess;
    size_t map_bytes = 0;
    {
        auto & r = qz_host_detail::reg();
        std::lock_guard<std::mutex> lk(r.mu);
        auto it = r.maps.find(ptr);
        if (it != r.maps.end()) {
            map_bytes = it->second;
            r.maps.erase(it);
        }
    }
    if (map_bytes) {
        hipError_t e = hipHostUnregister(ptr);
        munmap(ptr, map_bytes);
        return e;
    }
    return hipHostFree(ptr);
}
