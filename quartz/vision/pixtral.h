// Image encoder for Pixtral / Mistral-3+ vision projectors (NemoChonk): a 30-layer
// pre-RMSNorm ViT with 2D interleaved RoPE, SwiGLU FFN, 2x2 unfold patch merger,
// 2-layer GELU-tanh MLP, and per-row [IMG_BREAK] embedding insertion. Card 0 only.
#pragma once
#include <stddef.h>

namespace pixtral {

struct qz_vision;

// Loads the projector; rows come out on device 0 and nullptr means failure.
qz_vision * qz_vision_load(const char * mmproj);
// Decodes and encodes an image held in memory; returns total output token rows
// (nx * ny + ny - 1 with [IMG_BREAK] rows, or nx * ny without), negative on error.
int         qz_vision_encode(qz_vision * v, const void * bytes, size_t n, int * nx, int * ny);
// The same from 8-bit RGB pixels, row-major with 3 bytes per pixel.
int         qz_vision_encode_rgb(qz_vision * v, const unsigned char * rgb, int w, int h, int * nx, int * ny);
int         qz_vision_n_embd(const qz_vision * v);
int         qz_vision_copy_rows(const qz_vision * v, float * host);
double      qz_vision_last_ms(const qz_vision * v);
void        qz_vision_free(qz_vision * v);
// True if the mmproj GGUF is a Pixtral projector.
bool        qz_vision_is(const char * mmproj);

}   // namespace pixtral
