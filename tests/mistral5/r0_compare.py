#!/usr/bin/env python3
"""Check the frozen NemoChonk P0 CPU reference or compare a dump with it."""
import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


MANIFEST = Path(__file__).with_name("r0_manifest.json")
DEFAULT_ROOT = Path.home() / "quartz-ref/mistral5/r0"
LOGIT_FLOOR = 0.99995
GATES = {"strict": ("Strict", LOGIT_FLOOR), "tp2": ("TP2", 0.9998)}
TIE_GAP = 0.1
READOUT_FLOOR = 0.99999

# Prompt tokens, saved continuation tokens, traced decisions (reference.cpp).
CASES = {"qa0": (29, 21, 21), "qa1": (28, 19, 19),
         "code": (29, 40, 13), "boundary": (2046, 9, 9)}
MQA = {3, 7, 12, 17, 22, 27, 32, 36}
MOE = set(range(3, 38)) - {6, 11, 16, 21, 26, 31, 35}
READOUTS = ("attn_norm", "l_out", "new_state", "conv_input")
# C-order shapes on disk in llama/. The tap uses the active, joined TP layout.
SHAPES = {
    "logits": (262144,), "proposal": (262144,), "result_norm": (3072,),
    "attn_norm": (3072,), "l_out": (3072, 3), "new_state": (24, 128, 128),
    "conv_input": (16896, 3), "ffn_moe_topk": (10,),
    "ffn_moe_weights_norm": (10,), "ffn_moe_weights_scaled": (10,),
    "indexer_top_k": (2048,),
}
TAP_SHAPES = {**SHAPES, "l_out": (3, 3072), "new_state": (24, 128, 64),
              "conv_input": (3, 16896)}
ID_LISTS = ("ffn_moe_topk", "indexer_top_k")


def tensors(prompt, row):
    """P0 taps the last input position of three decisions per prompt."""
    yield "logits"
    yield "proposal"
    if row not in (0, 1, 4):
        return
    for layer in range(40):
        yield f"attn_norm-{layer}"
        yield f"l_out-{layer}"
        if layer not in MQA:
            yield f"new_state-{layer}"
            yield f"conv_input-{layer}"
            yield f"conv_input-{layer} (view)"
        if layer in MOE:
            yield f"ffn_moe_topk-{layer}"
            yield f"ffn_moe_weights_norm-{layer}"
            yield f"ffn_moe_weights_norm-{layer} (reshaped)"
            yield f"ffn_moe_weights_scaled-{layer}"
        if layer in MQA and prompt == "boundary" and row == 4:
            yield f"indexer_top_k-{layer}"
            yield f"indexer_top_k-{layer} (reshaped)"
    yield "result_norm"


def inventory(root):
    """Hash the original bytes, including padding and ggml view aliases."""
    files = {}
    prompts = {}

    def record(name, dtype, shape, **fields):
        data = (root / name).read_bytes()
        size = math.prod(shape) * 4
        if len(data) != size:
            raise ValueError(f"{name}: expected {size} bytes, got {len(data)}")
        files[name] = dict(**fields, dtype=dtype, shape=list(shape),
                           sha256=hashlib.sha256(data).hexdigest())
        return data

    for prompt, (length, saved, rows) in CASES.items():
        tokens, force = prompt + ".i32", prompt + ".force"
        record(tokens, "<i4", (length,))
        ids = record(force, "<i4", (saved,))
        prompts[prompt] = dict(tokens=tokens, force=force, rows=rows,
                               forced_ids=np.frombuffer(ids, "<i4").tolist())
        for row in range(rows):
            for name in tensors(prompt, row):
                kind = name.split("-")[0]
                file = f"llama/{prompt}.{row}.{name}"
                record(file, "<i4" if kind in ID_LISTS else "<f4", SHAPES[kind], row=row)
                if " " in name and files[file] != files[file.split(" ")[0]]:
                    raise ValueError(f"{file}: ggml alias differs from its source")
    extra = {f"llama/{p.name}" for p in (root / "llama").iterdir()} - files.keys()
    if extra:
        raise ValueError(f"unexpected R0 trace: {min(extra)}")
    return dict(llama_cpp="574eca8bf398cde13f41751fb737dc99b5e4d3e3",
                prompts=prompts, files=files)


def write_manifest(data):
    # One line per tensor keeps changes to individual hashes easy to review.
    files = data["files"]
    header = {k: v for k, v in data.items() if k != "files"}
    print(json.dumps(header, indent=2)[:-2] + ',\n  "files": {')
    print(",\n".join(f"    {json.dumps(k)}: {json.dumps(v)}" for k, v in files.items()))
    print("  }\n}")


def verify(data):
    expected = json.loads(MANIFEST.read_text())
    if data != expected:
        for name, entry in data["files"].items():
            if expected["files"].get(name) != entry:
                raise ValueError(f"{name}: SHA-256 or metadata differs from {MANIFEST.name}")
        raise ValueError(f"reference inventory differs from {MANIFEST.name}")
    print(f"R0 SHA-256 PASS  {len(data['files'])} files "
          f"({len(data['files']) - 2 * len(CASES)} tensors, {2 * len(CASES)} inputs)")


def read(path, kind, shape):
    size = math.prod(shape) * 4
    if path.stat().st_size != size:
        raise ValueError(f"{path}: expected {size} bytes for {shape}")
    x = np.fromfile(path, dtype="<i4" if kind in ID_LISTS else "<f4").reshape(shape)
    if not np.isfinite(x).all():
        raise ValueError(f"{path}: non-finite values")
    return x


def tap(path, kind):
    return read(path, kind, TAP_SHAPES[kind])


def llama(path, kind):
    x = read(path, kind, SHAPES[kind])
    if kind == "new_state":
        if x[:, 64:, :].any():
            raise ValueError(f"{path}: nonzero state padding")
        return x[:, :64, :].transpose(0, 2, 1)
    if kind in ("l_out", "conv_input"):
        return x.T
    return x


def lab_tp2(path, kind):
    """Join the saved P0 Quartz shards as in nemo/p0/compare.py."""
    def rank(i, shape):
        return read(Path(f"{path}.{i}"), kind, shape)

    if kind == "conv_input":
        # Each rank stores Q, three K and three V projections, in that order.
        parts = [np.split(rank(i, (3, 8448)), [1536, 3072, 4608, 6144, 6912, 7680], axis=1)
                 for i in range(2)]
        return np.hstack([piece for pair in zip(*parts) for piece in pair])
    shape = TAP_SHAPES[kind]
    if kind in ("logits", "proposal", "new_state"):
        half = (shape[0] // 2, *shape[1:])
        return np.concatenate([rank(i, half) for i in range(2)])
    return rank(0, shape)


def cosine(x, y):
    if np.array_equal(x, y):
        return 1.0

    # Accumulate in FP64 without starting a BLAS thread team per small tensor.
    def dot(a, b):
        return np.einsum("i,i->", a, b, dtype=np.float64)

    x, y = x.ravel(), y.ravel()
    denom = math.sqrt(dot(x, x) * dot(y, y))
    return min(1.0, max(-1.0, dot(x, y) / denom)) if denom else 0.0


def score(x, y, kind, layer, filename, context, routers):
    if kind in ID_LISTS:
        limit = 512 if kind == "ffn_moe_topk" else context
        for ids in (x, y):
            if ids.min() < 0 or ids.max() >= limit or np.unique(ids).size != ids.size:
                raise ValueError(f"{filename}: expected distinct IDs in [0, {limit})")
        _, a, b = np.intersect1d(x, y, assume_unique=True, return_indices=True)
        if kind == "ffn_moe_topk":
            routers[layer] = a, b
        return len(a) / x.size
    if kind.startswith("ffn_moe_weights_"):
        # Router rank can change. Compare only experts present in both sets.
        if layer not in routers:
            raise ValueError(f"{filename}: missing corresponding ffn_moe_topk IDs")
        a, b = routers[layer]
        return cosine(x[a], y[b]) if a.size else None
    return cosine(x, y)


def print_scores(scores, expected):
    print("Cosine or ID overlap           rows        min     median       mean        max")
    for key in ("logits", *READOUTS, *(k + "-0" for k in READOUTS), "ffn_moe_topk",
                "ffn_moe_weights_scaled", "indexer_top_k", "proposal", "proposal (initial)",
                "result_norm", "ffn_moe_weights_norm"):
        values = scores[key]
        count = f"{len(values)}/{expected[key]}"
        if values:
            print(f"{key:26} {count:>8} {min(values):10.7f} {np.median(values):10.7f} "
                  f"{np.mean(values):10.7f} {max(values):10.7f}")
        else:
            print(f"{key:26} {count:>8}  unavailable")


def compare(root, dump, details, gate="strict", prompts=None):
    label, floor = GATES[gate]
    gate_ids = gate == "strict"
    if dump is None:
        dump, reader, layout = root / "llama", llama, "R0 self"
    elif (dump / "qa0.0.logits.0").is_file():
        reader, layout = lab_tp2, "P0 Quartz TP2"
    else:
        reader, layout = tap, "tap"
    print(f"Comparing {layout}  {dump}")
    scores = defaultdict(list)
    expected = Counter()
    first_drift = first_low = None
    matches = violations = proposals = r0_hits = dump_hits = 0

    for prompt in prompts or CASES:
        length, _, rows = CASES[prompt]
        correct = 0
        for row in range(rows):
            prefix = f"{prompt}.{row}."
            context = length + row
            routers = {}
            for name in tensors(prompt, row):
                if " " in name:
                    continue  # Already checked the identical ggml view.
                kind, _, layer = name.partition("-")
                metric = "proposal (initial)" if kind == "proposal" and row == 0 else kind
                expected[metric] += 1
                if kind in READOUTS and layer == "0":
                    expected[name] += 1
                filename = prefix + name
                path = dump / filename
                if reader is not llama and kind != "logits":
                    probe = Path(f"{path}.0") if reader is lab_tp2 else path
                    if not probe.exists():
                        continue
                x = llama(root / "llama" / filename, kind)
                y = reader(path, kind)
                value = score(x, y, kind, layer, filename, context, routers)
                if value is None:
                    continue
                if kind == "logits":
                    target, actual = int(x.argmax()), int(y.argmax())
                    correct += target == actual
                    if target != actual:
                        gap = float(x[target]) - float(np.partition(x, -2)[-2])
                        violations += gap >= TIE_GAP
                        status = "near-tie" if gap < TIE_GAP else ("FAIL" if gate_ids else "reported")
                        print(f"  {filename}  length={context} R0={target} dump={actual} "
                              f"R0 gap={gap:.7f}  {status}")
                elif metric == "proposal":
                    r0_draft, draft = int(x.argmax()), int(y.argmax())
                    proposals += r0_draft == draft
                    r0_hits += r0_draft == target
                    dump_hits += draft == actual
                elif kind in READOUTS:
                    # Earliest layer across all prompts, then P0 trace order.
                    point = (int(layer), f"{name}  {prompt}.{row} cosine={value:.9f}")
                    if (first_drift is None or point[0] < first_drift[0]) and not np.array_equal(x, y):
                        first_drift = point
                    if value < READOUT_FLOOR and (first_low is None or point[0] < first_low[0]):
                        first_low = point
                    if layer == "0":
                        scores[name].append(value)
                scores[metric].append(value)
                if details:
                    ids = f"  R0={target} dump={actual}" if kind == "logits" else ""
                    print(f"  {filename}  {value:.10f}{ids}")
        matches += correct
        print(f"{prompt:9} argmax {correct}/{rows}")

    logits = scores["logits"]
    median = float(np.median(logits))
    print(f"Target argmax {matches}/{len(logits)}  "
          f"outside near-ties {violations}  median logit cosine {median:.6f}")
    absent = "none" if any(scores[k] for k in READOUTS) else "unavailable"
    print("First drifting readout:", first_drift[1] if first_drift else absent)
    print(f"First readout below {READOUT_FLOOR}:", first_low[1] if first_low else absent)
    n = len(scores["proposal"])
    if n:
        print(f"Proposal argmax {proposals}/{n}  own-target hits R0 {r0_hits}/{n} "
              f"dump {dump_hits}/{n} (excluding initial rows)")
    print_scores(scores, expected)
    if reader is llama and any(len(scores[k]) != n or min(scores[k]) != 1.0
                               for k, n in expected.items()):
        print("Self-check FAIL: expected every score to be exactly 1")
        return 1
    passed = median >= floor and (not gate_ids or not violations)
    rule = f"all argmax equal unless R0 gap < {TIE_GAP}" if gate_ids else "R0 argmax reported only"
    print(f"{label} gate {'PASS' if passed else 'FAIL'}  "
          f"(median >= {floor}, {rule})")
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("dump", type=Path, nargs="?", help="flat tap or P0 Quartz TP2 directory")
    mode.add_argument("--self", action="store_true", help="compare R0 with itself")
    mode.add_argument("--verify", action="store_true", help="check only the R0 inventory and hashes")
    mode.add_argument("--make-manifest", action="store_true", help="print a new manifest to stdout")
    parser.add_argument("--r0", type=Path, default=DEFAULT_ROOT, help=f"data root (default {DEFAULT_ROOT})")
    parser.add_argument("--details", action="store_true", help="print each tensor's cosine or ID overlap")
    parser.add_argument("--gate", choices=GATES, default="strict",
                        help="strict (0.99995 and argmax, default) or tp2 (0.9998, report argmax only)")
    parser.add_argument("--prompts", nargs="+", choices=CASES, help="compare just these prompts (default: all)")
    args = parser.parse_args()
    if args.prompts and len(args.prompts) != len(set(args.prompts)):
        parser.error("each prompt can only be selected once")
    try:
        data = inventory(args.r0)
        if args.make_manifest:
            write_manifest(data)
            return 0
        verify(data)
        if args.verify:
            return 0
        return compare(args.r0, args.dump, args.details, args.gate, args.prompts)
    except (OSError, ValueError) as error:
        print(f"R0 input error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
