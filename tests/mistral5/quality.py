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
TEXT_STRIDE = 54500

# Legacy absolute pass thresholds (used only when --control-dir is omitted)
GATE_MEAN_KL = 1e-3
GATE_P99_KL = 1e-2
GATE_TOP1 = 0.99
GATE_PPL_REL = 0.002
GATE_IDX_OVERLAP = 0.995
CONTROL_RATIO_LIMIT = 1.5
DNLL_SE_LIMIT = 2.0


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


def text_dirs(base_ldir: str, texts: int) -> list[str]:
    if texts == 1 and os.path.isfile(os.path.join(base_ldir, "logits.f32")):
        return [base_ldir]
    return [os.path.join(base_ldir, f"t{k}") for k in range(texts)]


def has_dump(out_dir: str, lengths: list[int], texts: int) -> bool:
    for L in lengths:
        for td in text_dirs(os.path.join(out_dir, f"L{L}"), texts):
            if not os.path.isfile(os.path.join(td, "logits.f32")):
                return False
    return True


def run_dump(
    lib_path: str,
    model_path: str,
    corpus: np.ndarray,
    lengths: list[int],
    steps: int,
    texts: int,
    out_dir: str,
) -> None:
    """Run teacher-forced decode for all (length, text) pairs in one engine lifetime."""
    os.makedirs(out_dir, exist_ok=True)
    corpus_path = os.path.join(out_dir, "corpus.i32")
    if not os.path.isfile(corpus_path):
        corpus.astype(np.int32).tofile(corpus_path)

    need_tokens = (texts - 1) * TEXT_STRIDE + max(lengths) + steps + 1
    if len(corpus) < need_tokens:
        raise RuntimeError(f"Corpus has {len(corpus)} tokens, need {need_tokens} for {texts} texts")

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
            for k in range(texts):
                off = k * TEXT_STRIDE
                ldir = os.path.join(out_dir, f"L{length}", f"t{k}") if texts > 1 else os.path.join(out_dir, f"L{length}")
                os.makedirs(ldir, exist_ok=True)
                prompt = np.ascontiguousarray(corpus[off : off + length], dtype=np.int32)
                forced = np.ascontiguousarray(corpus[off + length : off + length + steps], dtype=np.int32)
                targets = np.ascontiguousarray(corpus[off + length + 1 : off + length + steps + 1], dtype=np.int32)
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
                    raise RuntimeError(f"qz_generate failed at L={length} t={k}: rc={rc}, emitted={len(emitted)}/{steps}")
                np.array(emitted, dtype=np.int32).tofile(os.path.join(ldir, "argmax.i32"))
                print(
                    f"[quality] dumped L={length} t={k} ({steps} steps): prefill={st.prefill_ms:.1f}ms "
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


def compare_length(ref_ldir: str, cand_ldir: str, steps: int, texts: int) -> dict:
    ref_tds = text_dirs(ref_ldir, texts)
    cand_tds = text_dirs(cand_ldir, texts)
    total_steps = steps * len(ref_tds)

    kls = np.empty(total_steps, dtype=np.float64)
    nll_refs = np.empty(total_steps, dtype=np.float64)
    nll_cands = np.empty(total_steps, dtype=np.float64)
    top1_hits = 0
    rot_exact_sum = 0.0
    rot_overlaps = []
    idx_overlaps = []

    idx_out = 0
    for rtd, ctd in zip(ref_tds, cand_tds):
        targets = np.fromfile(os.path.join(rtd, "targets.i32"), dtype=np.int32)
        assert len(targets) == steps, f"expected {steps} targets in {rtd}, got {len(targets)}"

        ref_logits = np.memmap(os.path.join(rtd, "logits.f32"), dtype=np.float32, mode="r", shape=(steps, VOCAB))
        cand_logits = np.memmap(os.path.join(ctd, "logits.f32"), dtype=np.float32, mode="r", shape=(steps, VOCAB))

        for s in range(steps):
            r = ref_logits[s]
            c = cand_logits[s]
            if int(np.argmax(r)) == int(np.argmax(c)):
                top1_hits += 1
            lp = log_softmax_f64(r)
            nr = -float(lp[targets[s]])
            nll_refs[idx_out] = nr
            if np.array_equal(r, c):
                kls[idx_out] = 0.0
                nll_cands[idx_out] = nr
            else:
                lq = log_softmax_f64(c)
                nll_cands[idx_out] = -float(lq[targets[s]])
                p = np.exp(lp)
                kl = float(np.sum(p * (lp - lq)))
                kls[idx_out] = max(0.0, kl)
            idx_out += 1

        ref_rot = np.fromfile(os.path.join(rtd, "router.i32"), dtype=np.int32).reshape(steps, MOE_LAYERS, USED_EXPERTS)
        cand_rot = np.fromfile(os.path.join(ctd, "router.i32"), dtype=np.int32).reshape(steps, MOE_LAYERS, USED_EXPERTS)
        rot_exact_sum += float(np.mean(ref_rot == cand_rot))
        for s in range(steps):
            for l in range(MOE_LAYERS):
                a = ref_rot[s, l]
                b = cand_rot[s, l]
                if np.array_equal(a, b):
                    rot_overlaps.append(1.0)
                else:
                    rot_overlaps.append(len(set(a.tolist()) & set(b.tolist())) / USED_EXPERTS)

        ref_idx = np.fromfile(os.path.join(rtd, "indexer.i32"), dtype=np.int32).reshape(steps, MQA_LAYERS, INDEX_K)
        cand_idx = np.fromfile(os.path.join(ctd, "indexer.i32"), dtype=np.int32).reshape(steps, MQA_LAYERS, INDEX_K)
        for s in range(steps):
            for l in range(MQA_LAYERS):
                a = ref_idx[s, l]
                b = cand_idx[s, l]
                if np.array_equal(a, b):
                    idx_overlaps.append(1.0)
                else:
                    common = np.intersect1d(a, b, assume_unique=True)
                    idx_overlaps.append(len(common) / INDEX_K)

    mean_kl = float(np.mean(kls))
    p99_kl = float(np.percentile(kls, 99))
    top1 = top1_hits / total_steps
    dnll = nll_cands - nll_refs
    dnll_mean = float(np.mean(dnll))
    dnll_se = float(np.std(dnll, ddof=1) / math.sqrt(total_steps)) if total_steps > 1 else 0.0
    ppl_ref = math.exp(float(np.mean(nll_refs)))
    ppl_cand = math.exp(float(np.mean(nll_cands)))
    ppl_rel = abs(ppl_cand - ppl_ref) / ppl_ref
    rot_overlap = float(np.mean(rot_overlaps))
    rot_exact = rot_exact_sum / len(ref_tds)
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
        "n_tokens": total_steps,
        "mean_kl": mean_kl,
        "p99_kl": p99_kl,
        "top1": top1,
        "top1_miss": 1.0 - top1,
        "dnll_mean": dnll_mean,
        "dnll_se": dnll_se,
        "ppl_ref": ppl_ref,
        "ppl_cand": ppl_cand,
        "ppl_rel": ppl_rel,
        "router_overlap": rot_overlap,
        "router_miss": 1.0 - rot_overlap,
        "router_exact": rot_exact,
        "idx_mean": idx_mean,
        "idx_miss": 1.0 - idx_mean,
        "idx_min": idx_min,
        "passed": passed,
    }


def ratio(cand_val: float, ctrl_val: float) -> float:
    if ctrl_val == 0.0:
        return 0.0 if cand_val == 0.0 else float("inf")
    return cand_val / ctrl_val


def evaluate_against_control(cand: dict, ctrl: dict) -> dict:
    ratios = {
        "mean_kl": ratio(cand["mean_kl"], ctrl["mean_kl"]),
        "p99_kl": ratio(cand["p99_kl"], ctrl["p99_kl"]),
        "top1_miss": ratio(cand["top1_miss"], ctrl["top1_miss"]),
        "router_miss": ratio(cand["router_miss"], ctrl["router_miss"]),
        "idx_miss": ratio(cand["idx_miss"], ctrl["idx_miss"]),
    }
    dnll_ok = cand["dnll_mean"] <= DNLL_SE_LIMIT * cand["dnll_se"]
    ratios_ok = all(v <= CONTROL_RATIO_LIMIT for v in ratios.values())
    return {
        "ratios": ratios,
        "dnll_ok": dnll_ok,
        "passed": ratios_ok and dnll_ok,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--lib", default=DEFAULT_LIB, help="Candidate libquartz.so to test")
    ap.add_argument("--frozen-ref-lib", default=DEFAULT_FROZEN_REF_LIB, help="Frozen 4bfa5e4 libquartz.so for ref verification")
    ap.add_argument("--ref-dir", default=DEFAULT_REF_DIR, help="Directory holding saved reference dumps")
    ap.add_argument("--control-dir", default=None, help="Directory holding saved order-only control dumps")
    ap.add_argument("--cand-dir", default=None, help="Directory to read/write candidate dumps (temp dir if omitted)")
    ap.add_argument("--lengths", default="2048,16384,54000", help="Comma-separated prefill lengths")
    ap.add_argument("--steps", type=int, default=256, help="Forced decode steps per text")
    ap.add_argument("--texts", type=int, default=4, help="Number of disjoint texts per length (default 4 -> 1024 steps)")
    ap.add_argument("--make-ref", action="store_true", help="Generate and save the reference dump using --lib")
    ap.add_argument("--dump-only", action="store_true", help="Dump --lib into --cand-dir without comparing")
    ap.add_argument("--skip-ref-verify", action="store_true", help="Skip verifying --lib against --frozen-ref-lib when --make-ref")
    ap.add_argument("--json-out", default=None, help="Optional path to write JSON results")
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]

    if args.make_ref:
        min_tok = (args.texts - 1) * TEXT_STRIDE + max(lengths) + args.steps + 1
        corpus = build_doc_corpus(args.lib, args.model, min_tok)
        if not args.skip_ref_verify and os.path.isfile(args.frozen_ref_lib):
            verify_against_frozen_so(args.frozen_ref_lib, args.lib, args.model, corpus)
        run_dump(args.lib, args.model, corpus, lengths, args.steps, args.texts, args.ref_dir)
        print(f"[quality] reference dump saved to {args.ref_dir}")
        return 0

    corpus_path = os.path.join(args.ref_dir, "corpus.i32")
    if not os.path.isfile(corpus_path):
        print(f"ERROR: reference dump not found at {args.ref_dir} (run with --make-ref first)", file=sys.stderr)
        return 2
    corpus = np.fromfile(corpus_path, dtype=np.int32)

    if args.dump_only:
        if not args.cand_dir:
            print("ERROR: --dump-only requires --cand-dir", file=sys.stderr)
            return 2
        run_dump(args.lib, args.model, corpus, lengths, args.steps, args.texts, args.cand_dir)
        print(f"[quality] dump saved to {args.cand_dir}")
        return 0

    tmp_ctx = None
    cand_dir = args.cand_dir
    if cand_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="m5_qual_")
        cand_dir = tmp_ctx.name

    try:
        if not has_dump(cand_dir, lengths, args.texts):
            run_dump(args.lib, args.model, corpus, lengths, args.steps, args.texts, cand_dir)

        results = {}
        all_ok = True
        if args.control_dir:
            print(
                "\n| Length | N | Mean KL (×ctrl) | p99 KL (×ctrl) | Top-1 (miss ×ctrl) | "
                "Router (miss ×ctrl) | Idx mean (miss ×ctrl) | dNLL (mean ± SE) | Gate |"
            )
            print("|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for L in lengths:
                cand = compare_length(os.path.join(args.ref_dir, f"L{L}"), os.path.join(cand_dir, f"L{L}"), args.steps, args.texts)
                ctrl = compare_length(os.path.join(args.ref_dir, f"L{L}"), os.path.join(args.control_dir, f"L{L}"), args.steps, args.texts)
                ev = evaluate_against_control(cand, ctrl)
                cand["control"] = ctrl
                cand["ratios"] = ev["ratios"]
                cand["dnll_ok"] = ev["dnll_ok"]
                cand["passed"] = ev["passed"]
                results[str(L)] = cand
                all_ok = all_ok and ev["passed"]
                rr = ev["ratios"]
                status = "PASS" if ev["passed"] else "FAIL"
                print(
                    f"| {L:,} | {cand['n_tokens']} | "
                    f"{cand['mean_kl']:.3e} ({rr['mean_kl']:.2f}×) | "
                    f"{cand['p99_kl']:.3e} ({rr['p99_kl']:.2f}×) | "
                    f"{cand['top1']*100:.2f}% ({rr['top1_miss']:.2f}×) | "
                    f"{cand['router_overlap']*100:.2f}% ({rr['router_miss']:.2f}×) | "
                    f"{cand['idx_mean']*100:.3f}% ({rr['idx_miss']:.2f}×) | "
                    f"{cand['dnll_mean']:+.5f} ± {cand['dnll_se']:.5f} | {status} |"
                )
        else:
            print("\n| Length | N | Mean KL | p99 KL | Top-1 | dNLL (mean ± SE) | PPL ref | PPL new | Router | Idx mean | Idx min | Gate |")
            print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for L in lengths:
                r = compare_length(os.path.join(args.ref_dir, f"L{L}"), os.path.join(cand_dir, f"L{L}"), args.steps, args.texts)
                results[str(L)] = r
                all_ok = all_ok and r["passed"]
                status = "PASS" if r["passed"] else "FAIL"
                print(
                    f"| {L:,} | {r['n_tokens']} | {r['mean_kl']:.3e} | {r['p99_kl']:.3e} | {r['top1']*100:.2f}% | "
                    f"{r['dnll_mean']:+.5f} ± {r['dnll_se']:.5f} | {r['ppl_ref']:.4f} | {r['ppl_cand']:.4f} | "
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
