"""NumPy reference for llama.cpp's DFlash2 context injection with the Qwen4 Q8_0 draft."""

import numpy as np

TAPS, WIDTH, N_KV_HEAD, HEAD = 5, 2048, 2, 128


def _mm(gguf, x, name):
    if gguf.t[name][3] != 8:
        raise ValueError(f'{name}: expected Q8_0 weights')
    # Quantize against the FP32 scale, then dequantize using the stored FP16 scale.
    blocks = x.astype(np.float32).reshape(x.shape[0], -1, 32)
    scale = np.abs(blocks).max(-1, keepdims=True) / 127
    inv = np.divide(1, scale, out=np.zeros_like(scale), where=scale > 0)
    rounded = np.rint(blocks * inv) * scale.astype(np.float16).astype(np.float32)
    return (rounded.reshape(x.shape).astype(np.float64) @ gguf.rows(name).astype(np.float64).T).astype(np.float32)


def _rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def project_context(gguf, features: np.ndarray, positions: np.ndarray) -> dict[str, np.ndarray]:
    """Project [N, 5, 2048] taps in GGUF layer order and return pre-cache K/V."""
    features = np.asarray(features)
    if (features.dtype != np.float32 or features.ndim != 3 or features.shape[1:] != (TAPS, WIDTH)
            or not features.size or not np.isfinite(features).all()):
        raise ValueError(f'features: finite F32 [N, {TAPS}, {WIDTH}] token-major required, '
                         f'got {features.shape} {features.dtype}')
    n = features.shape[0]
    positions = np.asarray(positions)
    if (positions.shape != (n,) or positions.dtype.kind not in 'iu' or
            (positions < 0).any() or (positions > np.iinfo(np.int32).max).any()):
        raise ValueError(f'positions: {n} nonnegative int32-range integers required')

    eps = float(gguf.kv['dflash.attention.layer_norm_rms_epsilon'])
    base = float(gguf.kv['dflash.rope.freq_base'])

    # inp_g: taps flattened per token (axis 1 already in checkpoint order), 10240 -> 2048, normed
    fc = _mm(gguf, features.reshape(n, TAPS * WIDTH), 'fc.weight')
    inp_g = _rms(fc, gguf.vec('enc.output_norm.weight'), eps)
    out = {'inp_g_embeddings': inp_g}

    # NeoX split-half RoPE angles: pair r with 64+r, plain absolute positions
    r = np.arange(HEAD // 2, dtype=np.float64)
    theta = positions.astype(np.float64)[:, None] * base ** (-2.0 * r / HEAD)
    cos, sin = np.cos(theta)[:, None, :], np.sin(theta)[:, None, :]

    for il in range(TAPS):
        k = _mm(gguf, inp_g, f'blk.{il}.attn_k.weight').reshape(n, N_KV_HEAD, HEAD)
        v = _mm(gguf, inp_g, f'blk.{il}.attn_v.weight').reshape(n, N_KV_HEAD, HEAD)
        k = _rms(k, gguf.vec(f'blk.{il}.attn_k_norm.weight'), eps)
        a, b = k[..., :HEAD // 2], k[..., HEAD // 2:]
        out[f'Kcur_injected-{il}'] = np.concatenate([a * cos - b * sin, a * sin + b * cos],
                                                    axis=-1).astype(np.float32)
        out[f'Vcur_injected-{il}'] = v
    return out
