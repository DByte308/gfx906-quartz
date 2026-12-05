#pragma once

namespace q40 {

// Qwen4-35B-A3B input-layer indices in the DFlash2 GGUF.
inline constexpr int DF_TAP_LAYERS[] = {20, 24, 28, 32, 36};

#ifdef __HIPCC__
__host__ __device__
#endif
inline int df_tap_index(int il) {
    for (int i = 0; i < (int) (sizeof(DF_TAP_LAYERS) / sizeof(DF_TAP_LAYERS[0])); ++i)
        if (DF_TAP_LAYERS[i] == il) return i;
    return -1;
}

} // namespace q40
