// Q8_0 repack into the GEMV planes, values as [N][K] int8 with K contiguous and
// scales as [N][K/32] fp16. Host code only.
#pragma once

#include <cstdint>
#include <cstring>

static inline void qz_repack_q8_block(const uint8_t * block, uint32_t * vals, uint16_t * scale) {
    memcpy(scale, block, 2);
    memcpy(vals, block + 2, 32);
}

// unpacks one row of K values from raw Q8_0 blocks, each a f16 scale followed by
// 32 int8, into K/4 little-endian value dwords and K/16 scale bytes. K % 32 == 0.
static inline void qz_repack_row_q8(const uint8_t * raw_row, int K,
                                    uint32_t * vals, uint16_t * scales) {
    const int nblk = K / 32;
    for (int b = 0; b < nblk; b++)
        qz_repack_q8_block(raw_row + b * 34, vals + b * 8, scales + b);
}
