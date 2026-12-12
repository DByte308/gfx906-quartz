// Qwen4 DFlash2 local-head KV storage.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>

namespace q40 {

inline constexpr int DF_KV_HEAD_DIM = 128;
inline constexpr int DF_KV_WINDOW = 2048;

// Launch one 128-thread block per committed row on the owning card. The grid
// counts 1..DF_KV_WINDOW rows and first_pos through the last row fit in nonnegative
// int32. Inputs are contiguous F32 local-head rows, possibly followed by rejected
// rows. Each destination is a contiguous [DF_KV_WINDOW][DF_KV_HEAD_DIM] FP16 plane.
__global__ void df_kv_store(const float * key, const float * value, __half * ring_key,
                            __half * ring_value, int32_t first_pos, const int * first_pos_d = nullptr) {
    const int row = blockIdx.x;
    const int fp = first_pos_d ? *first_pos_d : first_pos;
    const int slot = (fp + row) % DF_KV_WINDOW;
    const int src = row * DF_KV_HEAD_DIM + threadIdx.x;
    const int dst = slot * DF_KV_HEAD_DIM + threadIdx.x;
    ring_key[dst] = __float2half_rn(key[src]);
    ring_value[dst] = __float2half_rn(value[src]);
}

}  // namespace q40
