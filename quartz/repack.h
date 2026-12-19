// Host repack from GGUF blocks to compact, row-major value and scale planes.
// Q8_0: [N][K] int8 and [N][K/32] fp16. MXFP4: [N][K/32][16] Low2 and [N][K/32] E8M0.
#pragma once

#include <array>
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

// Preserve the GGUF pairing (low j, high j+16), including distinct signed zeros.
// Build both byte permutations from the same Low2 nibble table.
namespace qz_low2 {
constexpr std::array<uint8_t, 256> table(bool inverse) {
    constexpr uint8_t code[] = {3, 9, 10, 11, 4, 5, 6, 7, 12, 8, 13, 14, 15, 0, 1, 2};
    std::array<uint8_t, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        const uint8_t b = code[i & 15] | (code[i >> 4] << 4);
        if (inverse) lut[b] = i;
        else lut[i] = b;
    }
    return lut;
}
constexpr auto pack = table(false), unpack = table(true);
static_assert(pack[0] == 0x33);
} // namespace qz_low2

static inline void qz_repack_mxfp4_block(const uint8_t * block, uint8_t * vals, uint8_t * e8m0) {
    *e8m0 = block[0];
    for (int j = 0; j < 16; ++j) vals[j] = qz_low2::pack[block[1 + j]];
}

static inline void qz_unpack_mxfp4_block(const uint8_t * vals, const uint8_t * e8m0, uint8_t * block) {
    block[0] = *e8m0;
    for (int j = 0; j < 16; ++j) block[1 + j] = qz_low2::unpack[vals[j]];
}
