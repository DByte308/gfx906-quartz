#!/usr/bin/env python3
"""100-token coding generation probe: Plain vs MTP T=2 vs DFlash2 Fused T=4 & T=8."""

import argparse
import ctypes as C
import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "quartz" / "server"))
from quartz_server import QzStats

PROMPT = (
    "<|im_start|>user\n"
    "Write a clean, well-documented Python class `LRUCache` with `get(key)` and `put(key, value)` "
    "in O(1) time using a doubly linked list and a hash map (do not use OrderedDict).<|im_end|>\n"
    "<|im_start|>assistant\n"
    "<think>\n</think>\n\n```python\n"
)

def run_mode(mode, library, target, draft, max_new):
    os.environ.update(QZ_TP="2", QZ_VIRT="1", QWEN4_PREFILL="1", QZ_QWEN4_PREFIX="1", QZ_RLOG="1")
    for k in ("QZ_PLAIN", "QZ_DRAFTER", "QZ_QWEN4_MTP", "QZ_QWEN4_DFLASH2_SERIAL",
              "QZ_QWEN4_DFLASH2_FUSED", "QZ_QWEN4_DFLASH2_T", "QZ_QWEN4_DFLASH2_CONTEXT"):
        os.environ.pop(k, None)
    if mode == "plain":
        os.environ["QZ_PLAIN"] = "1"
    elif mode == "mtp2":
        os.environ["QZ_QWEN4_MTP"] = "2"
    elif mode == "dflash2_t4":
        os.environ["QZ_DRAFTER"] = os.fspath(draft)
        os.environ["QZ_QWEN4_DFLASH2_FUSED"] = "1"
        os.environ["QZ_QWEN4_DFLASH2_T"] = "4"
    elif mode == "dflash2_t8":
        os.environ["QZ_DRAFTER"] = os.fspath(draft)
        os.environ["QZ_QWEN4_DFLASH2_FUSED"] = "1"
        os.environ["QZ_QWEN4_DFLASH2_T"] = "8"
    else:
        raise ValueError(mode)

    lib = C.CDLL(str(library.resolve()))
    ptr = C.POINTER(C.c_int32)
    cb_t = C.CFUNCTYPE(C.c_bool, C.c_void_p, ptr, C.c_int)
    lib.qz_create.argtypes = [C.c_char_p, C.c_int, C.c_int, C.c_int]
    lib.qz_create.restype = C.c_void_p
    lib.qz_destroy.argtypes = [C.c_void_p]
    lib.qz_destroy.restype = None
    lib.qz_tok_open.argtypes = [C.c_char_p]
    lib.qz_tok_open.restype = C.c_void_p
    lib.qz_tok_encode.argtypes = [C.c_void_p, C.c_char_p, C.c_int, C.c_int, ptr, C.c_int]
    lib.qz_tok_encode.restype = C.c_int
    lib.qz_generate.argtypes = [C.c_void_p, ptr, C.c_int, C.c_int, ptr, C.c_int,
                                cb_t, C.c_void_p, C.POINTER(QzStats)]
    lib.qz_generate.restype = C.c_int

    ctx = lib.qz_create(os.fsencode(target), 4096, 0, 1)
    assert ctx, f"qz_create failed for {mode}"
    try:
        tokenizer = lib.qz_tok_open(os.fsencode(target))
        assert tokenizer
        toks_buf = (C.c_int32 * 1024)()
        n_tok = lib.qz_tok_encode(tokenizer, PROMPT.encode(), 0, 1, toks_buf, 1024)
        assert n_tok > 0
        prompt_ids = np.array([toks_buf[i] for i in range(n_tok)], dtype=np.int32)

        # Warm the model, draft graph and prefix cache before timing decode.
        for run_idx, n_gen in enumerate([16, max_new]):
            got = []
            st = QzStats()
            @cb_t
            def emit(_, ids, count):
                got.extend(ids[i] for i in range(count))
                return True
            rc = lib.qz_generate(ctx, prompt_ids.ctypes.data_as(ptr), len(prompt_ids), n_gen,
                                 None, 0, emit, None, C.byref(st))
            assert rc == 0 and len(got) == n_gen and st.stop == 0, (mode, rc, st.stop, len(got), n_gen)
            if run_idx == 1:
                tok_s = len(got) * 1000.0 / st.decode_ms if st.decode_ms > 0 else 0.0
                tpc = len(got) / st.decode_cycles if st.decode_cycles > 0 else 0.0
                print(f"RESULT {mode}: n_gen={len(got)} cycles={st.decode_cycles} "
                      f"tok/cycle={tpc:.2f} prefill={st.prefill_ms:.1f}ms "
                      f"decode={st.decode_ms:.1f}ms tok_s={tok_s:.1f}", flush=True)
                print(f"IDS {mode}: " + " ".join(map(str, got)), flush=True)
    finally:
        lib.qz_destroy(ctx)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("mode", choices=("plain", "mtp2", "dflash2_t4", "dflash2_t8"))
    parser.add_argument("--tokens", type=int, default=100)
    args = parser.parse_args()
    if not 1 <= args.tokens <= 4000:
        parser.error("--tokens must be between 1 and 4000")
    run_mode(args.mode, args.library, args.target, args.draft, args.tokens)
