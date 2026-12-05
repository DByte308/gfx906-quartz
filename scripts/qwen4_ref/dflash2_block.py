"""Compare the gfx906 draft block with llama.cpp and walk its greedy selector."""

from pathlib import Path

import numpy as np

from check import GGUF, err
from dflash2_context import _mm


BLOCK, HIDDEN, VOCAB, TOP, RANK, LAYERS = 8, 2048, 248320, 16, 256, 5


def read(directory, name, shape):
    result = np.fromfile(directory / (name + ".f32"), dtype="<f4").reshape(shape)
    if not np.isfinite(result).all():
        raise ValueError(f"{directory / name}: nonfinite tensor")
    return result


def candidate_ids(logits):
    ids = np.arange(logits.shape[1])
    return np.stack([np.lexsort((ids, -row))[:TOP] for row in logits])


def draft_path(weights, logits, gate, anchor):
    ids = candidate_ids(logits)
    proposed = []
    scores = []
    previous = np.array([anchor])
    chosen = 0
    for row, candidates in enumerate(ids):
        pred = weights.rows("selector_predecessor.weight", previous)
        succ = weights.rows("selector_successor.weight", candidates)
        conditional = (pred * gate[row]) @ succ.T + logits[row, candidates]
        scores.append(conditional)
        chosen = int(conditional[chosen].argmax())
        proposed.append(int(candidates[chosen]))
        previous = candidates
    return proposed, ids, scores


def walk_reference(lattice):
    proposed = []
    chosen = 0
    for row in lattice:
        chosen = int(row[TOP:].reshape(TOP, TOP)[chosen].argmax())
        proposed.append(int(row[chosen]))
    return proposed


def compare_selector(ids, scores, lattice, anchor):
    reference_ids = lattice[:, :TOP].astype(np.int32)
    reference_scores = lattice[:, TOP:].reshape(-1, TOP, TOP)
    common_counts = []
    worst = 0.
    ours_prev, ref_prev = [anchor], [anchor]
    for row, ref_ids, ours_scores, ref_scores in zip(ids, reference_ids, scores, reference_scores):
        _, ri, oi = np.intersect1d(ref_ids, row, return_indices=True)
        _, rp, op = np.intersect1d(ref_prev, ours_prev, return_indices=True)
        common_counts.append(len(ri))
        if len(ri) and len(rp):
            worst = max(worst, err(ours_scores[np.ix_(op, oi)], ref_scores[np.ix_(rp, ri)])[1])
        ours_prev, ref_prev = row, ref_ids
    return common_counts, worst


def verify_input_convs(weights, tensors):
    eps = float(weights.kv["dflash.attention.layer_norm_rms_epsilon"])
    worst = 0.
    for layer in range(LAYERS):
        x = tensors["inp_noise_embd" if layer == 0 else f"l_out-{layer - 1}"]
        for kind, source in (("attn", x), ("ffn", tensors[f"ffn_inp-{layer}"])):
            stem = f"blk.{layer}.{kind}"
            mean = np.mean(source * source, axis=-1, dtype=np.float64).astype(np.float32)
            norm = source * (1. / np.sqrt(mean[:, None] + eps)) * weights.vec(stem + "_norm.weight")
            delta = _mm(weights, norm, stem + "_conv_proj.weight").reshape(BLOCK, 2, 2, 128)[:, 0]
            base = weights.rows(stem + "_conv_base").reshape(2, 2, HIDDEN)[0]
            coeff = np.repeat(delta, 16, axis=-1) + base
            expected = coeff[:, 0] * norm
            expected[1:] += coeff[1:, 1] * norm[:-1]
            worst = max(worst, err(tensors[f"{kind}_conv_in-{layer}"], expected)[1])
    return worst


def compare_block(draft, gpu_dir, oracle_dir, anchor, tolerance="3e-2"):
    gpu, oracle = Path(gpu_dir), Path(oracle_dir)
    anchor, limit = int(anchor), float(tolerance)
    if not 0 <= anchor < VOCAB or not np.isfinite(limit) or limit < 0:
        raise ValueError("invalid anchor or tolerance")
    items = {"inp_noise_embd": (BLOCK, HIDDEN), "result_norm": (BLOCK, HIDDEN)}
    for layer in range(LAYERS):
        items.update({f"{name}-{layer}": (BLOCK, width) for name, width in (
            ("attn_conv_in", HIDDEN), ("Qcur", HIDDEN), ("Kcur", 256), ("Vcur", 256),
            ("attn_conv_out", HIDDEN), ("ffn_inp", HIDDEN), ("ffn_conv_in", HIDDEN),
            ("ffn_conv_out", HIDDEN), ("l_out", HIDDEN))})
    tensors = {name: read(gpu, name, shape) for name, shape in items.items()}
    errors = [(name, err(tensors[name], read(oracle, name, shape))[1]) for name, shape in items.items()]
    logits = read(gpu, "result_output", (BLOCK - 1, VOCAB))
    expected_logits = read(oracle, "result_output", (BLOCK, VOCAB))[1:]
    logit_error = err(logits, expected_logits)[1]
    errors.append(("result_output", logit_error))
    print("worst tensor errors:", ", ".join(f"{name} {rel:.3%}"
                                            for name, rel in sorted(errors, key=lambda x: -x[1])[:5]))
    lattice = read(oracle, "lattice", (BLOCK, HIDDEN))[1:, :TOP * (TOP + 1)]
    gate = read(gpu, "selector_gate", (BLOCK - 1, RANK))
    weights = GGUF(draft)
    conv_error = verify_input_convs(weights, tensors)
    print(f"same-input convolution error {conv_error:.3%}; final logit error {logit_error:.3%}")
    actual, ids, scores = draft_path(weights, logits, gate, anchor)
    expected = walk_reference(lattice)
    overlap, score_error = compare_selector(ids, scores, lattice, anchor)
    print(f"shared top-16 candidates per row: {overlap}; aligned selector score error {score_error:.3%}")
    print("llama.cpp:", expected)
    print("Quartz:   ", actual)
    # Quantized layers accumulate upstream drift. Apply a tighter independent
    # gate to same-input operators and to the final verifier-facing outputs.
    return (all(rel <= limit for _, rel in errors) and conv_error <= 2e-3 and
            logit_error <= 2e-2 and score_error <= 2e-2 and actual == expected)
