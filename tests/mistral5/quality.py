#!/usr/bin/env python3
"""Mistral5 teacher-forced quality gate against the frozen 4bfa5e4 reference.

Usage:
    # 1. Build the frozen reference dump once (using a build with zero arithmetic changes vs 4bfa5e4):
    flock /tmp/quartz-gpu.lock python3 tests/mistral5/quality.py --make-ref --ref-dir build/quality-ref-4bfa5e4

    # 2. Evaluate the current build/bin/libquartz.so against the saved reference dump:
    flock /tmp/quartz-gpu.lock python3 tests/mistral5/quality.py --ref-dir build/quality-ref-4bfa5e4

    # 3. Compare two already-dumped directories on CPU (no GPU):
    python3 tests/mistral5/quality.py --ref-dir build/quality-ref-4bfa5e4 --cand-dir /tmp/cand
"""

import argparse
import ctypes
import glob
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_MODEL = "/home/iacopo/Downloads/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf"
DEFAULT_LIB = os.path.join(ROOT, "build", "bin", "libquartz.so")
DEFAULT_FROZEN_REF_LIB = "/home/iacopo/projects/gfx906-quartz/build/bin/libquartz-ref-4bfa5e4.so"
DEFAULT_REF_DIR = os.path.join(ROOT, "build", "quality-ref-4bfa5e4")

VOCAB = 262144
MOE_LAYERS = 28
USED_EXPERTS = 10
MQA_LAYERS = 8
INDEX_K = 2048

# Pass thresholds (docs/mistral5/isa-round6.md)
GATE_MEAN_KL = 1e-3
GATE_P99_KL = 1e-2
GATE_TOP1 = 0.99
GATE_PPL_REL = 0.002
GATE_IDX_OVERLAP = 0.995


class QzStats(ctypes.Structure):
    _fields_ = [
        ("prefill_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("n_prompt", ctypes.c_int),
        ("n_gen", ctypes.c_int),
        ("prefill_cycles", ctypes.c_int),
        ("decode_cycles", ctypes.c_int),
        ("decode_tok", ctypes.c_int),
        ("stop", ctypes.c_int),
        ("n_cached", ctypes.c_int),
        ("dspine", ctypes.c_int),
        ("wide_cycles", ctypes.c_int),
        ("n_switch", ctypes.c_int),
        ("sw_mtp_ms", ctypes.c_double),
        ("sw_df_ms", ctypes.c_double),
        ("sw_catch_ms", ctypes.c_double),
        ("req_id", ctypes.c_int),
    ]


EMIT_CB = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int)


def c_setenv(name: str, value: str | None) -> None:
    libc = ctypes.CDLL(None)
    if value is None:
        libc.unsetenv.argtypes = [ctypes.c_char_p]
        libc.unsetenv(name.encode())
        os.environ.pop(name, None)
    else:
        libc.setenv.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        libc.setenv(name.encode(), value.encode(), 1)
        os.environ[name] = value


def load_lib(lib_path: str):
    L = ctypes.CDLL(lib_path)
    L.qz_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    L.qz_create.restype = ctypes.c_void_p
    L.qz_destroy.argtypes = [ctypes.c_void_p]
    L.qz_destroy.restype = None
    L.qz_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        EMIT_CB,
        ctypes.c_void_p,
        ctypes.POINTER(QzStats),
    ]
    L.qz_generate.restype = ctypes.c_int
    L.qz_tok_open.argtypes = [ctypes.c_char_p]
    L.qz_tok_open.restype = ctypes.c_void_p
    L.qz_tok_encode.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]
    L.qz_tok_encode.restype = ctypes.c_int
    return L


def build_doc_corpus(lib_path: str, model_path: str, min_tokens: int) -> np.ndarray:
    """Collect fixed markdown text from repo docs (excluding isa-round6.md) and tokenize it."""
    files = []
    readme = os.path.join(ROOT, "README.md")
    if os.path.isfile(readme):
        files.append(readme)
    for p in sorted(glob.glob(os.path.join(ROOT, "docs", "**", "*.md"), recursive=True)):
        if os.path.basename(p) == "isa-round6.md":
            continue
        files.append(p)
    chunks = []
    for p in files:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            chunks.append(f.read())
    text = "\n\n".join(chunks)

    L = load_lib(lib_path)
    tok = L.qz_tok_open(model_path.encode())
    if not tok:
        raise RuntimeError(f"qz_tok_open failed for {model_path}")
    data = text.encode("utf-8")
    cap = len(data) + 64
    buf = (ctypes.c_int32 * cap)()
    n = L.qz_tok_encode(tok, data, 1, 0, buf, cap)
    if n < 0:
        cap = -n + 64
        buf = (ctypes.c_int32 * cap)()
        n = L.qz_tok_encode(tok, data, 1, 0, buf, cap)
    if n < min_tokens:
        raise RuntimeError(f"Doc corpus only produced {n} tokens, need at least {min_tokens}")
    return np.ctypeslib.as_array(buf)[:n].copy()


def run_dump(lib_path: str, model_path: str, corpus: np.ndarray, lengths: list[int], steps: int, out_dir: str) -> None:
    """Run teacher-forced decode for all lengths in one engine lifetime and dump logits/router/indexer."""
    os.makedirs(out_dir, exist_ok=True)
    corpus.astype(np.int32).tofile(os.path.join(out_dir, "corpus.i32"))

    c_setenv("QZ_M5_MTP", "0")
    c_setenv("QZ_M5_PREFIX", "0")
    c_setenv("QZ_M5_TAP", None)
    c_setenv("QZ_M5_MSCHK", None)

    L = load_lib(lib_path)
    max_ctx = max(lengths) + steps + 16
    t0 = time.monotonic()
    ctx = L.qz_create(model_path.encode(), max_ctx, 0, 0)
    if not ctx:
        raise RuntimeError(f"qz_create failed for {lib_path}")
    print(f"[quality] loaded {lib_path} (max_ctx={max_ctx}) in {time.monotonic() - t0:.1f}s", flush=True)

    try:
        for length in lengths:
            ldir = os.path.join(out_dir, f"L{length}")
            os.makedirs(ldir, exist_ok=True)
            prompt = np.ascontiguousarray(corpus[:length], dtype=np.int32)
            forced = np.ascontiguousarray(corpus[length : length + steps], dtype=np.int32)
            targets = np.ascontiguousarray(corpus[length + 1 : length + steps + 1], dtype=np.int32)
            fpath = os.path.join(ldir, "forced.i32")
            forced.tofile(fpath)
            targets.tofile(os.path.join(ldir, "targets.i32"))

            c_setenv("QZ_M5_FORCE_TOKENS", fpath)
            c_setenv("QZ_M5_QUALITY_DUMP", ldir)

            emitted = []

            @EMIT_CB
            def cb(_user, toks, n):
                for i in range(n):
                    emitted.append(int(toks[i]))
                return True

            st = QzStats()
            tl = time.monotonic()
            rc = L.qz_generate(
                ctx,
                prompt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                length,
                steps,
                None,
                0,
                cb,
                None,
                ctypes.byref(st),
            )
            dt = time.monotonic() - tl
            if rc != 0 or len(emitted) != steps:
                raise RuntimeError(f"qz_generate failed at L={length}: rc={rc}, emitted={len(emitted)}/{steps}")
            np.array(emitted, dtype=np.int32).tofile(os.path.join(ldir, "argmax.i32"))
            print(
                f"[quality] dumped L={length} ({steps} steps): prefill={st.prefill_ms:.1f}ms "
                f"decode={st.decode_ms:.1f}ms total={dt:.1f}s",
                flush=True,
            )
    finally:
        c_setenv("QZ_M5_FORCE_TOKENS", None)
        c_setenv("QZ_M5_QUALITY_DUMP", None)
        L.qz_destroy(ctx)


def verify_against_frozen_so(frozen_lib: str, ref_lib: str, model_path: str, corpus: np.ndarray) -> None:
    """Verify ref_lib matches frozen_lib (4bfa5e4) bit-for-bit on greedy decode + step-0 logits."""
    prompt = np.ascontiguousarray(corpus[:2049], dtype=np.int32)
    code = r"""
import ctypes, os, sys, numpy as np
lib_path, model_path, prompt_path, tap_dir, out_path = sys.argv[1:6]
os.environ["QZ_M5_MTP"] = "0"
os.environ["QZ_M5_PREFIX"] = "0"
os.environ["QZ_M5_TAP"] = tap_dir
L = ctypes.CDLL(lib_path)
L.qz_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
L.qz_create.restype = ctypes.c_void_p
L.qz_destroy.argtypes = [ctypes.c_void_p]
EMIT_CB = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int)
L.qz_generate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
                          ctypes.POINTER(ctypes.c_int32), ctypes.c_int, EMIT_CB, ctypes.c_void_p, ctypes.c_void_p]
L.qz_generate.restype = ctypes.c_int
prompt = np.fromfile(prompt_path, dtype=np.int32)
ctx = L.qz_create(model_path.encode(), len(prompt) + 16, 0, 0)
assert ctx, "qz_create failed"
toks = []
@EMIT_CB
def cb(_u, p, n):
    for i in range(n): toks.append(int(p[i]))
    return True
rc = L.qz_generate(ctx, prompt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(prompt), 4, None, 0, cb, None, None)
L.qz_destroy(ctx)
assert rc == 0 and len(toks) == 4, (rc, toks)
np.array(toks, dtype=np.int32).tofile(out_path)
"""
    with tempfile.TemporaryDirectory(prefix="m5_refchk_") as tmp:
        ppath = os.path.join(tmp, "prompt.i32")
        prompt.tofile(ppath)
        outs = []
        taps = []
        for tag, lp in [("frozen", frozen_lib), ("ref", ref_lib)]:
            td = os.path.join(tmp, f"tap_{tag}")
            op = os.path.join(tmp, f"toks_{tag}.i32")
            subprocess.run([sys.executable, "-c", code, lp, model_path, ppath, td, op], check=True)
            outs.append(np.fromfile(op, dtype=np.int32))
            taps.append(td)
        if not np.array_equal(outs[0], outs[1]):
            raise RuntimeError(f"Frozen 4bfa5e4 mismatch on greedy tokens: {outs[0]} vs {outs[1]}")
        for s in range(4):
            a = np.fromfile(os.path.join(taps[0], f"generate.{s}.logits"), dtype=np.float32)
            b = np.fromfile(os.path.join(taps[1], f"generate.{s}.logits"), dtype=np.float32)
            if not np.array_equal(a, b):
                diff = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                raise RuntimeError(f"Frozen 4bfa5e4 mismatch on logits step {s}: max_abs_diff={diff}")
        print("[quality] verified ref lib is bit-identical to frozen libquartz-ref-4bfa5e4.so (4/4 steps, max_diff=0)", flush=True)


def log_softmax_f64(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    m = np.max(x64)
    shifted = x64 - m
    lse = math.log(float(np.sum(np.exp(shifted))))
    return shifted - lse


def compare_length(ref_ldir: str, cand_ldir: str, steps: int) -> dict:
    targets = np.fromfile(os.path.join(ref_ldir, "targets.i32"), dtype=np.int32)
    assert len(targets) == steps, f"expected {steps} targets, got {len(targets)}"

    ref_logits = np.memmap(os.path.join(ref_ldir, "logits.f32"), dtype=np.float32, mode="r", shape=(steps, VOCAB))
    cand_logits = np.memmap(os.path.join(cand_ldir, "logits.f32"), dtype=np.float32, mode="r", shape=(steps, VOCAB))

    kls = np.empty(steps, dtype=np.float64)
    top1_hits = 0
    nll_ref = 0.0
    nll_cand = 0.0

    for s in range(steps):
        r = ref_logits[s]
        c = cand_logits[s]
        if int(np.argmax(r)) == int(np.argmax(c)):
            top1_hits += 1
        lp = log_softmax_f64(r)
        nll_ref -= float(lp[targets[s]])
        if np.array_equal(r, c):
            kls[s] = 0.0
            nll_cand -= float(lp[targets[s]])
        else:
            lq = log_softmax_f64(c)
            nll_cand -= float(lq[targets[s]])
            p = np.exp(lp)
            kl = float(np.sum(p * (lp - lq)))
            kls[s] = max(0.0, kl)

    mean_kl = float(np.mean(kls))
    p99_kl = float(np.percentile(kls, 99))
    top1 = top1_hits / steps
    ppl_ref = math.exp(nll_ref / steps)
    ppl_cand = math.exp(nll_cand / steps)
    ppl_rel = abs(ppl_cand - ppl_ref) / ppl_ref

    # Router expert-pick agreement
    ref_rot = np.fromfile(os.path.join(ref_ldir, "router.i32"), dtype=np.int32).reshape(steps, MOE_LAYERS, USED_EXPERTS)
    cand_rot = np.fromfile(os.path.join(cand_ldir, "router.i32"), dtype=np.int32).reshape(steps, MOE_LAYERS, USED_EXPERTS)
    rot_exact = float(np.mean(ref_rot == cand_rot))
    rot_overlaps = []
    for s in range(steps):
        for l in range(MOE_LAYERS):
            a = ref_rot[s, l]
            b = cand_rot[s, l]
            if np.array_equal(a, b):
                rot_overlaps.append(1.0)
            else:
                rot_overlaps.append(len(set(a.tolist()) & set(b.tolist())) / USED_EXPERTS)
    rot_overlap = float(np.mean(rot_overlaps))

    # Indexer top-2048 overlap per layer and position
    ref_idx = np.fromfile(os.path.join(ref_ldir, "indexer.i32"), dtype=np.int32).reshape(steps, MQA_LAYERS, INDEX_K)
    cand_idx = np.fromfile(os.path.join(cand_ldir, "indexer.i32"), dtype=np.int32).reshape(steps, MQA_LAYERS, INDEX_K)
    idx_overlaps = []
    for s in range(steps):
        for l in range(MQA_LAYERS):
            a = ref_idx[s, l]
            b = cand_idx[s, l]
            if np.array_equal(a, b):
                idx_overlaps.append(1.0)
            else:
                # Both are unique int32 arrays of length 2048
                common = np.intersect1d(a, b, assume_unique=True)
                idx_overlaps.append(len(common) / INDEX_K)
    idx_mean = float(np.mean(idx_overlaps))
    idx_min = float(np.min(idx_overlaps))

    passed = (
        mean_kl <= GATE_MEAN_KL
        and p99_kl <= GATE_P99_KL
        and top1 >= GATE_TOP1
        and ppl_rel <= GATE_PPL_REL
        and idx_mean >= GATE_IDX_OVERLAP
    )
    return {
        "mean_kl": mean_kl,
        "p99_kl": p99_kl,
        "top1": top1,
        "ppl_ref": ppl_ref,
        "ppl_cand": ppl_cand,
        "ppl_rel": ppl_rel,
        "router_overlap": rot_overlap,
        "router_exact": rot_exact,
        "idx_mean": idx_mean,
        "idx_min": idx_min,
        "passed": passed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--lib", default=DEFAULT_LIB, help="Candidate libquartz.so to test")
    ap.add_argument("--frozen-ref-lib", default=DEFAULT_FROZEN_REF_LIB, help="Frozen 4bfa5e4 libquartz.so for ref verification")
    ap.add_argument("--ref-dir", default=DEFAULT_REF_DIR, help="Directory holding saved reference dumps")
    ap.add_argument("--cand-dir", default=None, help="Directory to read/write candidate dumps (temp dir if omitted)")
    ap.add_argument("--lengths", default="2048,16384,54000", help="Comma-separated prefill lengths")
    ap.add_argument("--steps", type=int, default=256, help="Forced decode steps per length")
    ap.add_argument("--make-ref", action="store_true", help="Generate and save the reference dump using --lib")
    ap.add_argument("--skip-ref-verify", action="store_true", help="Skip verifying --lib against --frozen-ref-lib when --make-ref")
    ap.add_argument("--json-out", default=None, help="Optional path to write JSON results")
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]

    if args.make_ref:
        corpus = build_doc_corpus(args.lib, args.model, max(lengths) + args.steps + 1)
        if not args.skip_ref_verify and os.path.isfile(args.frozen_ref_lib):
            verify_against_frozen_so(args.frozen_ref_lib, args.lib, args.model, corpus)
        run_dump(args.lib, args.model, corpus, lengths, args.steps, args.ref_dir)
        print(f"[quality] reference dump saved to {args.ref_dir}")
        return 0

    corpus_path = os.path.join(args.ref_dir, "corpus.i32")
    if not os.path.isfile(corpus_path):
        print(f"ERROR: reference dump not found at {args.ref_dir} (run with --make-ref first)", file=sys.stderr)
        return 2
    corpus = np.fromfile(corpus_path, dtype=np.int32)

    tmp_ctx = None
    cand_dir = args.cand_dir
    if cand_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="m5_qual_")
        cand_dir = tmp_ctx.name

    try:
        need_run = any(not os.path.isfile(os.path.join(cand_dir, f"L{L}", "logits.f32")) for L in lengths)
        if need_run:
            run_dump(args.lib, args.model, corpus, lengths, args.steps, cand_dir)

        results = {}
        all_ok = True
        print("\n| Length | Mean KL | p99 KL | Top-1 | PPL ref | PPL new | PPL Δ% | Router | Idx mean | Idx min | Gate |")
        print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for L in lengths:
            r = compare_length(os.path.join(args.ref_dir, f"L{L}"), os.path.join(cand_dir, f"L{L}"), args.steps)
            results[str(L)] = r
            all_ok = all_ok and r["passed"]
            status = "PASS" if r["passed"] else "FAIL"
            print(
                f"| {L:,} | {r['mean_kl']:.3e} | {r['p99_kl']:.3e} | {r['top1']*100:.2f}% | "
                f"{r['ppl_ref']:.4f} | {r['ppl_cand']:.4f} | {r['ppl_rel']*100:.4f}% | "
                f"{r['router_overlap']*100:.2f}% | {r['idx_mean']*100:.3f}% | {r['idx_min']*100:.3f}% | {status} |"
            )
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
        print(f"\nOverall quality gate: {'PASS' if all_ok else 'FAIL'}")
        return 0 if all_ok else 1
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    sys.exit(main())
