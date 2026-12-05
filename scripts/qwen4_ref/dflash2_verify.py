#!/usr/bin/env python3
"""Compare Qwen4 serial and fused verification for saved DFlash2 proposals."""

import ctypes
import json
import os
import sys
from pathlib import Path

import numpy as np

from check import dflash2_tokens

TOKEN_LIMIT = 248320  # token IDs must satisfy 0 <= id < TOKEN_LIMIT
SYNTH_LENGTHS = (2047, 2050, 2051)


def die(msg: str):
    print(f"dflash2_verify: {msg}", file=sys.stderr)
    raise SystemExit(2)


def parse_quartz_line(path: Path) -> list[int]:
    """Return the seven draft token IDs from the single 'Quartz:' line."""
    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        die(f"cannot read {path}: {exc.strerror or exc}")
    hits = [line for line in lines if line.lstrip().startswith("Quartz:")]
    if len(hits) != 1:
        die(f"{path}: expected exactly one 'Quartz:' line, found {len(hits)}")
    try:
        ids = json.loads(hits[0].split(":", 1)[1].strip())
    except ValueError as exc:
        die(f"{path}: Quartz line is not a literal JSON list: {exc}")
    if not (isinstance(ids, list) and len(ids) == 7):
        die(f"{path}: Quartz line must be a JSON list of exactly 7 token IDs")
    for tok in ids:
        if not isinstance(tok, int) or isinstance(tok, bool) or not 0 <= tok < TOKEN_LIMIT:
            die(f"{path}: Quartz token ID {tok!r} is not an integer in [0, 248320)")
    return ids


def parse_oracle_case(path: Path, case_id: int) -> tuple[int, int]:
    """Return (prompt_len, anchor) from a 'case N prompt L anchor A target ...' line."""
    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        die(f"cannot read {path}: {exc.strerror or exc}")
    for line in lines:
        parts = line.split()
        if (len(parts) >= 6 and parts[0] == "case" and parts[1] == str(case_id)
                and parts[2] == "prompt" and parts[4] == "anchor"):
            try:
                prompt_len, anchor = int(parts[3]), int(parts[5])
            except ValueError:
                die(f"{path}: non-integer prompt/anchor fields: {line!r}")
            if not 0 <= anchor < TOKEN_LIMIT:
                die(f"{path}: anchor {anchor} out of range [0, 248320)")
            return prompt_len, anchor
    die(f"{path}: no 'case {case_id} prompt <n> anchor <a>' line found")


def load_tokens(path: Path, expect_len: int) -> np.ndarray:
    arr = dflash2_tokens(path.parent)
    if int(arr.min()) < 0 or int(arr.max()) >= TOKEN_LIMIT:
        die(f"{path}: token IDs out of range [0, 248320)")
    if arr.size != expect_len:
        die(f"{path}: reference prompt length {expect_len} != array length {arr.size}")
    return arr


def main(argv: list[str]) -> None:
    if len(argv) != 3:
        die("usage: dflash2_verify.py <library> <target.gguf> <fixture_root>")
    lib_path, gguf_path, root = Path(argv[0]), Path(argv[1]), Path(argv[2])
    if not lib_path.is_file():
        die(f"library not found: {lib_path}")
    if not gguf_path.is_file():
        die(f"target gguf not found: {gguf_path}")
    if not root.is_dir():
        die(f"fixture root is not a directory: {root}")

    oracle = root / "block-oracle-results.txt"
    code_len, code_anchor = parse_oracle_case(oracle, 1)
    tool_len, tool_anchor = parse_oracle_case(oracle, 2)
    prose_len, prose_anchor = parse_oracle_case(root / "block-oracle-prose-results.txt", 1)

    code_toks = load_tokens(root / "prefill" / "tokens.npy", code_len)
    tool_toks = load_tokens(root / "acceptance" / "tool" / "quartz" / "tokens.npy", tool_len)
    prose_toks = load_tokens(root / "acceptance" / "prose" / "quartz" / "tokens.npy", prose_len)

    code_drafts = parse_quartz_line(root / "block-code.txt")
    tool_drafts = parse_quartz_line(root / "block-tool.txt")
    prose_drafts = parse_quartz_line(root / "block-prose.txt")

    # (label, prompt tokens, anchor, seven drafts); synthetic rows reuse the
    # code anchor/proposals with resized prompts (fixed external token IDs).
    cases = [
        ("code", code_toks, code_anchor, code_drafts),
        ("tool", tool_toks, tool_anchor, tool_drafts),
        ("prose", prose_toks, prose_anchor, prose_drafts),
    ]
    for synth_len in SYNTH_LENGTHS:
        cases.append((
            f"code-synth-{synth_len}-fixed-external-ids",
            np.resize(code_toks, synth_len), code_anchor, code_drafts,
        ))

    prompts = np.ascontiguousarray(
        np.concatenate([toks for _, toks, _, _ in cases]), dtype=np.int32)
    lengths = np.ascontiguousarray(
        [toks.size for _, toks, _, _ in cases], dtype=np.int32)
    proposals = np.ascontiguousarray(
        [[anchor, *drafts] for _, _, anchor, drafts in cases], dtype=np.int32)
    for idx, (label, toks, _, _) in enumerate(cases, 1):
        print(f"case {idx}: {label} prompt_tokens={toks.size}")
    print(f"total_prompt_tokens={int(lengths.sum())} cases={len(cases)}")
    sys.stdout.flush()

    # Environment the probe expects; must be set before the library is loaded.
    os.environ["QZ_TP"] = "2"
    os.environ["QZ_VIRT"] = "1"
    os.environ["QWEN4_PREFILL"] = "1"

    try:
        lib = ctypes.CDLL(os.fspath(lib_path))
    except OSError as exc:
        die(f"cannot load {lib_path}: {exc}")
    try:
        probe = lib.qz_qwen4_verify_probe
    except AttributeError:
        die(f"{lib_path}: symbol qz_qwen4_verify_probe not found")
    int32_p = ctypes.POINTER(ctypes.c_int32)
    probe.argtypes = [ctypes.c_char_p, int32_p, int32_p, int32_p, ctypes.c_int]
    probe.restype = ctypes.c_int

    status = probe(
        os.fsencode(gguf_path),
        prompts.ctypes.data_as(int32_p),
        lengths.ctypes.data_as(int32_p),
        proposals.ctypes.data_as(int32_p),
        len(cases),
    )
    raise SystemExit(0 if status == 0 else 1)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, ValueError) as exc:
        die(str(exc))
