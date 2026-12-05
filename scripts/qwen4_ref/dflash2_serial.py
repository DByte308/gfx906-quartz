#!/usr/bin/env python3
"""Compare live DFlash2 serial generation against plain Quartz through the C API."""

import ctypes as C
import os
from pathlib import Path
import sys

import numpy as np

from check import dflash2_tokens

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "quartz" / "server"))
from quartz_server import QzStats


def check(library, target, draft, fixtures):
    os.environ.update(QZ_TP="2", QZ_VIRT="1", QWEN4_PREFILL="1", QZ_QWEN4_PREFIX="1", QZ_RLOG="1")
    for flag in ("QZ_DRAFTER", "QZ_QWEN4_DFLASH2_CONTEXT", "QZ_QWEN4_DFLASH2_SERIAL"):
        os.environ.pop(flag, None)
    os.environ["QZ_PLAIN"] = "1"

    ptr = C.POINTER(C.c_int32)
    callback = C.CFUNCTYPE(C.c_bool, C.c_void_p, ptr, C.c_int)
    lib = C.CDLL(str(Path(library).resolve()))
    lib.qz_create.argtypes = [C.c_char_p, C.c_int, C.c_int, C.c_int]
    lib.qz_create.restype = C.c_void_p
    lib.qz_generate.argtypes = [C.c_void_p, ptr, C.c_int, C.c_int, ptr, C.c_int,
                                callback, C.c_void_p, C.POINTER(QzStats)]
    lib.qz_generate.restype = C.c_int
    lib.qz_destroy.argtypes = [C.c_void_p]
    lib.qz_destroy.restype = None
    lib.qz_abort.argtypes = [C.c_void_p]
    lib.qz_abort.restype = None

    root = Path(fixtures)
    prompts = {
        "code": dflash2_tokens(root / "prefill"),
        "tool": dflash2_tokens(root / "acceptance" / "tool" / "quartz"),
        "prose": dflash2_tokens(root / "acceptance" / "prose" / "quartz"),
    }
    prompts["wrapped"] = np.resize(prompts["code"], 2057)
    prompts["shortened"] = prompts["wrapped"][:2049]

    def generate(label, tokens, limit, stop=None, cancel=None, abort=False):
        print(f"begin {label}", flush=True)
        tokens = np.ascontiguousarray(tokens, dtype=np.int32)
        got = []
        stats = QzStats()

        @callback
        def emit(_, ids, count):
            got.extend(ids[i] for i in range(count))
            if len(got) == cancel:
                if abort:
                    lib.qz_abort(ctx)
                else:
                    return False
            return True

        end = None if stop is None else C.c_int32(stop)
        status = lib.qz_generate(ctx, tokens.ctypes.data_as(ptr), len(tokens), limit,
                                 None if end is None else C.byref(end), int(end is not None),
                                 emit, None, C.byref(stats))
        assert status == 0 and stats.n_gen == len(got), (status, stats.stop, stats.n_gen, got)
        tok_s = len(got) * 1000 / stats.decode_ms if stats.decode_ms else 0
        print(f"{label}: emitted {len(got)}, stop {stats.stop}, cached {stats.n_cached}, "
              f"mode {stats.dspine}, cycles {stats.decode_cycles}, "
              f"prefill {stats.prefill_ms:.1f} ms, decode {stats.decode_ms:.1f} ms, {tok_s:.1f} tok/s", flush=True)
        return got, stats

    def load():
        ctx = lib.qz_create(os.fsencode(target), 2089, 0, 1)
        assert ctx, "could not load target"
        return ctx

    ctx = load()
    try:
        baseline = {name: generate("plain " + name, ids, 12)[0] for name, ids in prompts.items()}
    finally:
        lib.qz_destroy(ctx)

    os.environ.update(QZ_DRAFTER=str(draft), QZ_QWEN4_DFLASH2_SERIAL="1", QZ_PLAIN="0")
    ctx = load()
    try:
        for name, ids in prompts.items():
            got, stats = generate("serial " + name, ids, 12)
            assert got == baseline[name] and stats.dspine == 2 and stats.stop == 0, (name, got, baseline[name])
        _, stats = generate("serial reseed shortened", prompts["shortened"], 0)
        assert stats.n_cached == 0  # generated rows evicted the old prompt window
        got, stats = generate("serial warm shortened", prompts["shortened"], 12)
        assert got == baseline["shortened"] and stats.n_cached == 2048

        code = prompts["code"]
        expected = baseline["code"]
        for limit in (0, 1, 2, 6):
            got, stats = generate(f"output limit {limit}", code, limit)
            assert got == expected[:limit] and stats.stop == 0
        # The first code continuation token in the proposal block is accepted.
        got, stats = generate("stop on accepted candidate", code, 12, stop=expected[1])
        assert got == expected[:1] and stats.stop == 1
        got, stats = generate("callback refusal", code, 12, cancel=2)
        assert got == expected[:2] and stats.stop == 3
        got, stats = generate("callback abort", code, 12, cancel=2, abort=True)
        assert got == expected[:2] and stats.stop == 2
        got, stats = generate("retry after abort", code, 12)
        assert got == expected and stats.stop == 0
    finally:
        lib.qz_destroy(ctx)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("usage: dflash2_serial.py <library> <target.gguf> <draft.gguf> <fixture_root>")
    check(*sys.argv[1:])
