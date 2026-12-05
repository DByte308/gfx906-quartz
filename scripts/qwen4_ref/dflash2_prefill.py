#!/usr/bin/env python3
"""Verify the Qwen4 TP2 context probe through the C API under the GPU lock."""

import argparse
import ctypes as C
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from check import dflash2_tokens, err

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "quartz" / "server"))
from quartz_server import QzStats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("library", "target", "draft", "taps", "hip_context"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    os.environ.update(QZ_DRAFTER=str(args.draft), QZ_QWEN4_DFLASH2_CONTEXT="1",
                      QZ_TP="2", QZ_VIRT="1", QWEN4_PREFILL="1", QZ_QWEN4_PREFIX="1",
                      QZ_QWEN4_MTP="1", QZ_PLAIN="0")
    lib = C.CDLL(str(args.library.resolve()))
    callback = C.CFUNCTYPE(C.c_bool, C.c_void_p, C.POINTER(C.c_int32), C.c_int)
    token_ptr = C.POINTER(C.c_int32)
    lib.qz_create.argtypes = [C.c_char_p, C.c_int, C.c_int, C.c_int]
    lib.qz_create.restype = C.c_void_p
    lib.qz_generate.argtypes = [C.c_void_p, token_ptr, C.c_int, C.c_int, token_ptr, C.c_int,
                                callback, C.c_void_p, C.POINTER(QzStats)]
    lib.qz_generate.restype = C.c_int
    lib.qz_destroy.argtypes = [C.c_void_p]
    lib.qz_destroy.restype = None

    short = dflash2_tokens(args.taps)
    assert 8 <= len(short) < 2048
    long = np.resize(short, 2057)
    ctx = lib.qz_create(os.fsencode(args.target), len(long) + 32, 0, 1)
    assert ctx, "could not load target and DFlash2 context"
    try:
        with tempfile.TemporaryDirectory(prefix="quartz-dflash2-prefill-") as directory:
            root = Path(directory)
            os.environ["QZ_QWEN4_DFLASH2_CONTEXT_DUMP"] = directory

            def run(label, tokens, cached, generate=0):
                stats = QzStats()
                prompt = np.ascontiguousarray(tokens, dtype=np.int32)
                emitted = []

                @callback
                def collect(_, ids, count):
                    emitted.extend(ids[i] for i in range(count))
                    return True

                rc = lib.qz_generate(ctx, prompt.ctypes.data_as(token_ptr), len(prompt), generate,
                                     None, 0, collect, None, C.byref(stats))
                assert rc == 0 and stats.n_cached == cached, (label, rc, stats.n_cached, cached)
                positions = np.load(root / "positions.npy")
                np.testing.assert_array_equal(positions, np.arange(max(0, len(prompt) - 2048), len(prompt)))
                data = [np.load(root / f"{plane}-{il}-card{card}.npy")
                        for plane in ("K", "V") for il in range(5) for card in range(2)]
                assert all(x.dtype == np.float16 and x.shape == (len(positions), 128) and np.isfinite(x).all() for x in data)
                print(f"{label}: {len(prompt)} prompt rows, {stats.n_cached} cached, "
                      f"{stats.prefill_cycles} prefill cycles, {len(positions)} draft rows", flush=True)
                return data, emitted

            def equal(a, b):
                for x, y in zip(a[0], b[0]):
                    np.testing.assert_array_equal(x.view(np.uint16), y.view(np.uint16))
                assert a[1] == b[1]

            cold = run("cold short prompt", short, 0, 8)
            expected = []
            for plane in ("K", "V"):
                for il in range(5):
                    both = np.fromfile(args.hip_context / f"{plane}cur_injected-{il}.f32", "<f4").reshape(len(short), 2, 128)
                    expected.extend(both[:, c].astype(np.float16) for c in range(2))
            worst = max(err(a, b)[1] for a, b in zip(cold[0], expected))
            assert worst < 2e-3, f"integrated cache vs standalone HIP relative error {worst}"
            print(f"cold context vs HIP oracle: {worst:.5%} worst relative error", flush=True)
            equal(cold, run("warm short prompt", short, len(short) - 1, 8))

            changed = short.copy()
            changed[-1] = (int(changed[-1]) + 1) % 248320
            warm_changed = run("edited final token", changed, len(short) - 1, 8)
            unrelated = np.array([(int(short[0]) + 1) % 248320], dtype=np.int32)
            run("unrelated one-token prompt", unrelated, 0)
            equal(warm_changed, run("cold edited prompt", changed, 0, 8))

            run("reset before wrap", unrelated, 0)
            wrapped = run("cold wrapped prompt", long, 0)
            equal(wrapped, run("warm wrapped prompt", long, len(long) - 1))
            shorter = run("old checkpoint with overwritten draft rows", long[:2049], 0)
            run("reset after fallback", unrelated, 0)
            equal(shorter, run("cold match for fallback", long[:2049], 0))
    finally:
        lib.qz_destroy(ctx)


if __name__ == "__main__":
    main()
