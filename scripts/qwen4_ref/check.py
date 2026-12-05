#!/usr/bin/env python3
# M1 checks (PLAN_QWEN4_ENGINE.md §5): independent NumPy transcriptions of the pieces quartz
# implements, checked against llama.cpp's dumps (ref_dump / run.sh) and the GGUF itself.
#
#   check.py ple-selftest <model.gguf> <ple_test binary>   Python hash vs quartz's qwen4_ple.h
#   check.py ple    <dumpdir> <model.gguf>   hash + table rows vs llama.cpp's ple_embd
#   check.py router <dumpdir>                softmax top-k renorm vs ffn_moe_topk / _weights_norm
#   check.py gr     <dumpdir> <model.gguf>   GR norm / mix / inject / combine vs the hc_* dumps
#                                            (Q8=0: no activation rounding; ALL=1: every layer)
#   check.py diff   <dir_a> <dir_b>          every common .npy: max abs / relative error
#   check.py cmp    <ref_dir> <quartz_dir>   M2: quartz's bring-up dumps vs llama.cpp's, in graph
#                                            order, on the token rows both have (the last layer
#                                            keeps only the output token in llama.cpp)
#   check.py dflash2-taps <ref_dir> <quartz_dir> [tolerance]
#                                            the five mixed attention inputs, at identical token IDs
#   check.py dflash2-probe <binary> <target.gguf> <draft.gguf> <ref_dir> <quartz_dir> [...]
#                                            CPU greedy proposal and acceptance, one block per pair
#   check.py dflash2-context <draft.gguf> <tap_dir> <oracle_dir> [tolerance]
#                                            context projection and per-layer injected K/V
#   check.py dflash2-hip <binary> <draft.gguf> <tap_dir> <output_dir> [first_position]
#                                            the standalone gfx906 context pipeline versus NumPy
#   check.py dflash2-block <draft.gguf> <gpu_dir> <oracle_dir> <anchor> [tolerance]
#                                            the standalone draft block and host selector
#
# <model.gguf> is the first file of the split; the others are found by name.
import glob, os, re, struct, subprocess, sys, tempfile
import numpy as np

# ---------------------------------------------------------------- GGUF ----
GGML_BLOCK = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34), 26: (1, 4)}   # F32 F16 BF16 Q8_0 I32
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
SCALAR = {0: '<u1', 1: '<i1', 2: '<u2', 3: '<i2', 4: '<u4', 5: '<i4', 6: '<f4', 7: '<u1', 10: '<u8', 11: '<i8', 12: '<f8'}

class GGUF:
    """metadata of the first file, tensors of every shard (memory-mapped)"""
    def __init__(self, path):
        self.kv, self.t = {}, {}
        m = re.match(r'(.*)-00001-of-(\d{5})\.gguf$', path)
        files = [path] if not m else [f'{m[1]}-{i:05d}-of-{m[2]}.gguf' for i in range(1, int(m[2]) + 1)]
        for fi, p in enumerate(files):
            self._read(p, fi == 0)

    def _read(self, path, meta):
        def rd(f, fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
        def rs(f): return f.read(rd(f, 'Q')).decode('utf-8', 'replace')
        def val(f, t):
            if t == 8: return rs(f)
            if t == 9:
                at, n = rd(f, 'I'), rd(f, 'Q')
                if at in (8, 9): return [val(f, at) for _ in range(n)]
                return np.frombuffer(f.read(SZ[at] * n), dtype=SCALAR[at]).copy()
            return np.frombuffer(f.read(SZ[t]), dtype=SCALAR[t])[0]
        with open(path, 'rb') as f:
            assert f.read(4) == b'GGUF', path
            rd(f, 'I'); nt, nkv = rd(f, 'Q'), rd(f, 'Q')
            kv = {}
            for _ in range(nkv):
                k = rs(f); kv[k] = val(f, rd(f, 'I'))
            infos = []
            for _ in range(nt):
                name = rs(f); nd = rd(f, 'I'); ne = [rd(f, 'Q') for _ in range(nd)]
                infos.append((name, ne, rd(f, 'I'), rd(f, 'Q')))
            align = int(kv.get('general.alignment', 32))
            data = (f.tell() + align - 1) // align * align
        if meta: self.kv = kv
        mm = np.memmap(path, dtype=np.uint8, mode='r')
        for name, ne, ty, off in infos:
            self.t[name] = (mm, data + off, ne, ty)

    def rows(self, name, idx=None):
        """rows of a 2-D view [ne1 x ne0] as float32 (all of them, or the list idx)"""
        mm, off, ne, ty = self.t[name]
        k = ne[0]
        nrows = int(np.prod(ne[1:])) if len(ne) > 1 else 1
        bs, bb = GGML_BLOCK[ty]
        rb = k // bs * bb
        idx = np.arange(nrows) if idx is None else np.asarray(idx)
        raw = np.stack([np.asarray(mm[off + r * rb: off + (r + 1) * rb]) for r in idx]) if len(idx) < 4096 or len(idx) != nrows \
            else np.asarray(mm[off: off + nrows * rb]).reshape(nrows, rb)
        if ty == 8:   # Q8_0: f16 scale + 32 int8
            b = raw.reshape(len(idx), k // 32, 34)
            d = b[:, :, :2].copy().view(np.float16).astype(np.float32)
            q = b[:, :, 2:].copy().view(np.int8).astype(np.float32)
            return (q * d).reshape(len(idx), k)
        if ty == 0: return raw.copy().view(np.float32).reshape(len(idx), k)
        if ty == 1: return raw.copy().view(np.float16).astype(np.float32).reshape(len(idx), k)
        if ty == 30: return (raw.copy().view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(len(idx), k)
        raise ValueError(f'{name}: type {ty}')

    def vec(self, name):
        return self.rows(name)[0] if len(self.t[name][2]) == 1 else self.rows(name)

    def ints(self, key):
        return [int(x) for x in self.kv[key]]

# ---------------------------------------------------------------- dumps ----
def dumps(d, name):
    """{(layer, occurrence): array concatenated over the prompt chunks along the token axis}"""
    out = {}
    pat = re.compile(re.escape(name) + r'(?:-(\d+))?__c(\d+)__o(\d+)\.npy$')
    for p in sorted(glob.glob(os.path.join(d, name + '*__c*__o*.npy'))):
        m = pat.search(os.path.basename(p))
        if not m: continue
        il = int(m[1]) if m[1] else -1
        out.setdefault((il, int(m[3])), []).append((int(m[2]), np.load(p)))
    return {k: np.concatenate([a for _, a in sorted(v, key=lambda x: x[0])], axis=0) for k, v in out.items()}

def err(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    d = np.abs(a - b)
    return d.max(), d.max() / max(np.abs(b).max(), 1e-30)

# ---------------------------------------------------------------- PLE ----
def ple_hparams(g):
    k = 'qwen4exp.ple.'
    return dict(mul=[np.uint64(x) for x in g.kv[k + 'layer_multipliers']],
                off=g.ints(k + 'head_offsets'), voc=g.ints(k + 'head_vocab_sizes'),
                eos=int(g.kv[k + 'eos_token_id']), n=int(g.kv[k + 'ngram_size']), hpn=int(g.kv[k + 'heads_per_ngram']))

def ple_rows(toks, hp, before=(-1, -1)):
    """llama.cpp's set_input, transcribed: [T, heads] rows for a sequence"""
    seq = list(before[::-1]) + list(toks)       # [prev2, prev1, toks...]
    out = []
    with np.errstate(over='ignore'):
        for i in range(len(toks)):
            j = i + 2
            ctx = [toks[i]]
            cut = False
            for s in range(1, hp['n']):
                t = -1 if cut else seq[j - s]
                cut = cut or t < 0 or t == hp['eos']
                ctx.append(hp['eos'] if cut else t)
            r = []
            for n in range(2, hp['n'] + 1):
                mixed = np.uint64(ctx[0]) * hp['mul'][0]
                for q in range(1, n):
                    mixed ^= np.uint64(ctx[q]) * hp['mul'][q]
                base = (n - 2) * hp['hpn']
                for gi in range(hp['hpn']):
                    h = base + gi
                    r.append(int(mixed % np.uint64(hp['voc'][h])) + hp['off'][h])
            out.append(r)
    return np.array(out, dtype=np.int64)

def cmd_ple_selftest(model, binary):
    hp = ple_hparams(GGUF(model))
    rng = np.random.default_rng(1)
    toks = rng.integers(0, 248320, 400)
    toks[[17, 18, 100, 250]] = hp['eos']                 # EOS mid-sequence cuts the window
    for before in [(-1, -1), (hp['eos'], 5), (123, -1), (77, 88)]:
        want = ple_rows(toks, hp, before)
        inp = ' '.join(map(str, [before[0], before[1], len(toks)] + list(toks)))
        got = subprocess.run([binary, model], input=inp, capture_output=True, text=True, check=True).stdout.split()
        got = np.array(list(map(int, got)), dtype=np.int64).reshape(want.shape)
        bad = int((got != want).sum())
        print(f'ple-selftest before={before}: {want.size} rows, {bad} differ')
        if bad: sys.exit(1)

def cmd_ple(d, model):
    g = GGUF(model); hp = ple_hparams(g)
    toks = np.load(os.path.join(d, 'tokens.npy'))
    emb = dumps(d, 'ple_embd')[(-1, 0)]                 # [T, 16 * 128]
    rows = ple_rows(toks, hp)
    tab = g.rows('per_layer_token_embd.weight', rows.ravel()).reshape(len(toks), -1)
    a, r = err(tab, emb)
    print(f'ple: {len(toks)} tokens, gathered rows vs llama.cpp ple_embd: max abs {a:.3g}, rel {r:.3g}')
    return r < 1e-6

# ---------------------------------------------------------------- router ----
def cmd_router(d):
    logits, topk, wn = dumps(d, 'ffn_moe_logits'), dumps(d, 'ffn_moe_topk'), dumps(d, 'ffn_moe_weights_norm')
    worst, mism = 0.0, 0
    for key in sorted(logits):
        l = logits[key].astype(np.float64)
        l = l.reshape(-1, l.shape[-1])                     # [T, 256]; the last layer keeps only the output token
        p = np.exp(l - l.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
        k = topk[key].reshape(len(l), -1).shape[1] if key in topk else 8   # expert_used_count
        sel = np.argsort(-p, axis=-1, kind='stable')[:, :k]
        w = np.take_along_axis(p, sel, -1); w /= w.sum(-1, keepdims=True)
        if key in topk:
            ref = topk[key].reshape(len(l), -1)
            mism += int(sum(set(a) != set(b) for a, b in zip(sel, ref)))
            refw = wn[key].reshape(len(l), -1) if key in wn else None
            if refw is not None:
                # llama.cpp's weights follow its topk order: compare per selected expert
                for a, b, wa, wb in zip(sel, ref, w, refw):
                    m = dict(zip(b, wb))
                    worst = max(worst, max(abs(m.get(e, 0) - x) for e, x in zip(a, wa)))
    print(f'router: {len(logits)} layers, top-k sets differing on {mism} tokens, max weight diff {worst:.3g}')
    return mism == 0 and worst < 1e-4

# ---------------------------------------------------------------- GR ----
def q8_act(x):
    """x rounded through Q8 blocks of 32 (scale max|x| / 127), as llama.cpp's quantize_q8_1"""
    b = x.reshape(*x.shape[:-1], -1, 32)
    d = np.abs(b).max(-1, keepdims=True) / 127
    d = d.astype(np.float16).astype(np.float64)
    q = np.round(np.divide(b, d, out=np.zeros_like(b), where=d > 0))
    return (q * d).reshape(x.shape)

def cmd_gr(d, model):
    g = GGUF(model)
    D, HC = int(g.kv['qwen4exp.embedding_length']), int(g.kv['qwen4exp.hyper_connection.count'])
    R = int(g.kv['qwen4exp.hyper_connection.low_rank'])
    eps = float(g.kv['qwen4exp.attention.layer_norm_rms_epsilon'])
    ple_layer = int(g.kv['qwen4exp.ple.layers'][0]) if 'qwen4exp.ple.layers' in g.kv else -1
    norm, gate, inj, mixed, comb = (dumps(d, n) for n in ('hc_norm', 'hc_gate', 'hc_inject', 'hc_mixed', 'hc_combine'))
    # each GR's block output, by o: the GDN layers' is linear_attn_out (their attn_output is
    # another tensor), the full-attention layers' attn_output
    blk = ({**dumps(d, 'attn_output'), **dumps(d, 'linear_attn_out')}, dumps(d, 'ffn_out'))
    # llama.cpp names the attention combine hc_combine, then renames the FFN one l_last
    for (il, o), v in dumps(d, 'l_last').items():
        comb[(il, 1)] = v
    # q8: quantise the matmul activations to Q8 blocks of 32, as llama.cpp's Q8_0 kernels do,
    # which leaves only accumulation-order differences
    q8 = os.environ.get('Q8', '1') != '0'
    ok = True
    for (il, o) in sorted(mixed):
        if il < 0: continue
        br = 'attn' if o == 0 else 'ffn'
        xn = norm[(il, o)].reshape(-1, HC * D).astype(np.float64)
        if f'blk.{il}.hc_{br}_down_inject.weight' in g.t:   # merged: the low-rank rows, then the inject rows
            wdi = g.rows(f'blk.{il}.hc_{br}_down_inject.weight').astype(np.float64)   # [R + HC, HC*D]
        else:
            wdi = np.concatenate([g.rows(f'blk.{il}.hc_{br}_down.weight'), g.rows(f'blk.{il}.hc_{br}_inject.weight')]).astype(np.float64)
        wup = g.rows(f'blk.{il}.hc_{br}_up.weight').astype(np.float64)            # [HC*D, R]
        li = (q8_act(xn) if q8 else xn) @ wdi.T / HC
        lo, inject = li[:, :R], li[:, R:]
        lo = lo / (1 + np.exp(-lo))
        gt = (q8_act(lo) if q8 else lo) @ wup.T                                   # [T, HC*D]
        e_inj, e_gate = err(inject, inj[(il, o)]), err(gt, gate[(il, o)])
        # the mix from llama.cpp's own gate: the sigmoid gating and stream mean alone
        gr_ = gate[(il, o)].reshape(-1, HC * D).astype(np.float64)
        e_mix = err((xn * (1 / (1 + np.exp(-gr_)))).reshape(-1, HC, D).mean(1), mixed[(il, o)])
        # the norm, from the stream input: the previous combine (layer il-1's FFN, or this
        # layer's attention for o = 1); the PLE layer's attention input also carries PLE and
        # layer 0's is the initial streams, so those two are skipped
        src = (il, 0) if o == 1 else (il - 1, 1)
        skip = o == 0 and (il == 0 or il == ple_layer)
        e_norm = None
        if src in comb and not skip:
            x = comb[src].reshape(-1, HC, D).astype(np.float64)
            w = g.vec(f'blk.{il}.hc_{br}_norm.weight').reshape(HC, D)
            xr = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w
            e_norm = err(xr.reshape(-1, HC * D), xn)
        # combine: out = x + 2 sigmoid(inject) * block_out, from llama.cpp's own inject and
        # block output, so it checks the combine alone
        e_comb = None
        if (il, o) in comb and src in comb and (il, 0) in blk[o] and not skip:
            out = comb[(il, o)].reshape(-1, HC, D).astype(np.float64)
            n = len(out)    # the last layer keeps only the output tokens after its attention
            x = comb[src].reshape(-1, HC, D).astype(np.float64)[-n:]
            ij = inj[(il, o)].reshape(-1, HC, 1).astype(np.float64)[-n:]
            b = blk[o][(il, 0)].reshape(-1, 1, D).astype(np.float64)[-n:]
            e_comb = err(x + 2 / (1 + np.exp(-ij)) * b, out)
        # tolerances: the norm, the mix and the combine are elementwise, so fp32 rounding only;
        # inject and gate come out of Q8_0 matmuls whose activations llama.cpp also rounds to Q8
        # (q8_act reproduces that, not its accumulation order): measured 5e-4 / 4e-3 median,
        # 2e-2 max on the short prompts
        exact = [e[1] for e in (e_norm, e_mix, e_comb) if e]
        mm = [e[1] for e in (e_inj, e_gate)]
        bad = max(exact, default=0) > 1e-5 or max(mm) > (5e-2 if q8 else 1e-1)
        ok &= not bad
        if bad or il in (0, 1, 2, 3, 39, 40) or os.environ.get('ALL'):
            f = lambda e: '-' if e is None else f'{e[1]:.2g}'
            print(f'gr L{il:2d} {br:4s}: rel err inject {f(e_inj)} gate {f(e_gate)} mixed {f(e_mix)} norm {f(e_norm)} combine {f(e_comb)}' + ('  <-- BAD' if bad else ''))
    print('gr:', 'ok' if ok else 'MISMATCH')
    return ok

# ---------------------------------------------------------------- diff ----
def cmd_diff(a, b):
    fa = {os.path.basename(p) for p in glob.glob(os.path.join(a, '*.npy'))}
    fb = {os.path.basename(p) for p in glob.glob(os.path.join(b, '*.npy'))}
    for n in sorted(fa & fb):
        x, y = np.load(os.path.join(a, n)), np.load(os.path.join(b, n))
        if x.shape != y.shape: print(f'{n}: shape {x.shape} vs {y.shape}'); continue
        if x.dtype.kind == 'i': print(f'{n}: {int((x != y).sum())} of {x.size} differ'); continue
        ab, rel = err(x, y)
        print(f'{n}: max abs {ab:.3g} rel {rel:.3g}')
    for n in sorted(fa ^ fb): print(f'{n}: only in {"a" if n in fa else "b"}')

# ---------------------------------------------------------------- cmp ----
CMP_ORDER = ['ple_embd', 'ple_gate', 'ple_gated_value', 'ple_conv_out', 'hc_norm', 'hc_inject', 'hc_gate', 'hc_mixed',
             'linear_attn_out', 'attn_output', 'hc_combine', 'ffn_moe_topk', 'ffn_out', 'l_last', 'result_norm', 'result_output']

def cmd_cmp(ref, mine, tol=float(os.environ.get('TOL', '2e-2'))):
    rows = []
    for name in CMP_ORDER:
        a, b = dumps(ref, name), dumps(mine, name)
        for key in b:
            if key not in a: continue
            x, y = a[key], b[key]
            # one token per chunk drops the token axis: take the row shape from the side that has it
            tail = max((x.shape[1:], y.shape[1:]), key=len) if name != 'ffn_moe_topk' else (8,)
            row = max(1, int(np.prod(tail)))
            if x.size % row or y.size % row: rows.append((key[0], name, key[1], f'shape {x.shape} vs {y.shape}', True)); continue
            x, y = x.reshape(-1, *tail), y.reshape(-1, *tail)
            n = min(len(x), len(y))
            x, y = x[-n:], y[-n:]
            if x.shape != y.shape: rows.append((key[0], name, key[1], f'shape {x.shape} vs {y.shape}', True)); continue
            if name == 'ffn_moe_topk':
                bad = int(sum(set(p) != set(q) for p, q in zip(x, y)))
                rows.append((key[0], name, key[1], f'{bad} of {n} tokens with another expert set', bad > 0)); continue
            ab, rel = err(y, x)
            rows.append((key[0], name, key[1], f'rel {rel:.2g}  (abs {ab:.2g}, {n} tok)', rel > tol))
    rows.sort(key=lambda r: (r[0] if r[0] >= 0 else (10**6 if r[1].startswith('result') or r[1].startswith('hc_') else -1), CMP_ORDER.index(r[1]), r[2]))
    first = None
    for il, name, occ, msg, bad in rows:
        if bad and first is None: first = (il, name, occ)
        print(f'{il:3d} {name:18s} o{occ}  {msg}' + ('  <-- over' if bad else ''))
    if os.path.exists(os.path.join(ref, 'logits_last.npy')) and os.path.exists(os.path.join(mine, 'logits_last.npy')):
        la, lb = np.load(os.path.join(ref, 'logits_last.npy')), np.load(os.path.join(mine, 'logits_last.npy'))
        print(f'logits_last: argmax llama {la.argmax()} quartz {lb.argmax()}, rel err {err(lb, la)[1]:.2g}, '
              f'top-5 llama {list(np.argsort(-la)[:5])} quartz {list(np.argsort(-lb)[:5])}')
    print('cmp: first over tolerance:', first if first else 'none')
    return first is None

# -------------------------------------------------------- DFlash2 taps ----
DFLASH2_TAP_LAYERS = (20, 24, 28, 32, 36)

def dflash2_tokens(directory):
    tokens = np.load(os.path.join(directory, 'tokens.npy'))
    if tokens.ndim != 1 or tokens.size == 0 or tokens.dtype != np.int32:
        raise ValueError(f'{directory}: expected a nonempty I32 token list')
    return tokens

def dflash2_tap_tokens(ref, mine):
    a, b = (dflash2_tokens(d) for d in (ref, mine))
    if not np.array_equal(a, b):
        raise ValueError('reference and Quartz must contain identical nonempty I32 token lists')
    return a

def dflash2_tap_rows(directory, layer, n_tokens):
    prefix = f'dflash2_tap-{layer}__c'
    files = glob.glob(os.path.join(directory, prefix + '*__o0.npy'))
    chunks = sorted((int(os.path.basename(path)[len(prefix):-len('__o0.npy')]), path) for path in files)
    if not chunks or [i for i, _ in chunks] != list(range(len(chunks))):
        raise ValueError(f'{directory}: missing or duplicate chunks for tap layer {layer}')
    rows = []
    for _, path in chunks:
        x = np.load(path)
        if (x.ndim not in (1, 2) or x.shape[-1] != 2048 or x.size == 0 or
                x.dtype != np.float32 or not np.isfinite(x).all()):
            raise ValueError(f'{path}: expected nonempty finite F32 vectors of width 2048, got {x.shape} {x.dtype}')
        rows.append(x.reshape(-1, 2048))
    out = np.concatenate(rows)
    if len(out) != n_tokens:
        raise ValueError(f'{directory}: layer {layer} has {len(out)} rows, expected {n_tokens}')
    return out

def dflash2_features(directory, n_tokens):
    rows = [dflash2_tap_rows(directory, layer, n_tokens) for layer in DFLASH2_TAP_LAYERS]
    return np.stack(rows, axis=1)

def cmd_dflash2_taps(ref, mine, tol='2e-2'):
    try:
        limit = float(tol)
        if not np.isfinite(limit) or limit < 0:
            raise ValueError('tolerance must be finite and nonnegative')
        ref_toks = dflash2_tap_tokens(ref, mine)
        ok = True
        n = len(ref_toks)
        for layer in DFLASH2_TAP_LAYERS:
            x = dflash2_tap_rows(ref, layer, n).astype(np.float64)
            y = dflash2_tap_rows(mine, layer, n).astype(np.float64)
            abs_err = np.abs(y - x).max(axis=1)
            rel_err = abs_err / np.maximum(np.abs(x).max(axis=1), 1e-30)
            for label, lo, hi in (('prefill', 0, n - 1), ('final token', n - 1, n)):
                if lo == hi:
                    continue
                pos = lo + int(rel_err[lo:hi].argmax())
                bad = rel_err[pos] > limit
                ok &= not bad
                print(f'layer {layer:2d} {label:11s} worst pos {pos:4d} id {ref_toks[pos]:6d} '
                      f'abs {abs_err[pos]:.4g} rel {rel_err[pos]:.4g}' + ('  <-- over' if bad else ''))
        return ok
    except (OSError, ValueError) as e:
        print(f'dflash2-taps: {e}', file=sys.stderr)
        return False

def cmd_dflash2_probe(binary, target, draft, *dirs):
    try:
        if not dirs or len(dirs) % 2:
            raise ValueError('supply at least one pair of reference and Quartz dump directories')
        with tempfile.TemporaryFile() as batch:
            max_prompt = 0
            for case, (ref, mine) in enumerate(zip(dirs[::2], dirs[1::2]), 1):
                tokens = dflash2_tap_tokens(ref, mine)
                if len(tokens) > 2048:
                    raise ValueError(f'case {case}: the probe supports up to 2048 prompt tokens')
                max_prompt = max(max_prompt, len(tokens))
                batch.write(struct.pack('<i', len(tokens)))
                batch.write(tokens.astype('<i4', copy=False).tobytes())
                for directory in (ref, mine):
                    batch.write(dflash2_features(directory, len(tokens)).astype('<f4', copy=False).tobytes())
                print(f'case {case} reference {ref} quartz {mine}', flush=True)
            batch.seek(0)
            return subprocess.run([binary, target, draft, str(max_prompt)], stdin=batch).returncode == 0
    except (OSError, ValueError) as e:
        print(f'dflash2-probe: {e}', file=sys.stderr)
        return False

def dflash2_read_context(directory, like):
    return {name: np.fromfile(os.path.join(directory, name + '.f32'), dtype='<f4').reshape(x.shape)
            for name, x in like.items()}

def dflash2_compare_context(actual, expected, limit):
    ok = True
    for name, reference in expected.items():
        value = actual[name]
        if not np.isfinite(reference).all() or not np.isfinite(value).all():
            raise ValueError(f'{name}: nonfinite context values')
        ab, rel = err(value, reference)
        bad = rel > limit
        ok &= not bad
        print(f'{name}: max abs {ab:.4g} rel {rel:.4g}' + ('  <-- over' if bad else ''))
    return ok

def cmd_dflash2_context(draft, tap_dir, oracle_dir, tol='2e-3'):
    from dflash2_context import project_context
    try:
        limit = float(tol)
        if not np.isfinite(limit) or limit < 0:
            raise ValueError('tolerance must be finite and nonnegative')
        tokens = dflash2_tokens(tap_dir)
        features = dflash2_features(tap_dir, len(tokens))
        projected = project_context(GGUF(draft), features, np.arange(len(tokens)))
        return dflash2_compare_context(projected, dflash2_read_context(oracle_dir, projected), limit)
    except (OSError, ValueError, KeyError) as e:
        print(f'dflash2-context: {e}', file=sys.stderr)
        return False

def cmd_dflash2_hip(binary, draft, tap_dir, output_dir, first_position='0'):
    from dflash2_context import project_context
    try:
        n = len(dflash2_tokens(tap_dir))
        start = int(first_position)
        if n > 2048 or start < 0 or start + n - 1 > np.iinfo(np.int32).max:
            raise ValueError('expected at most 2048 rows with nonnegative int32 positions')
        features = dflash2_features(tap_dir, n)
        positions = np.arange(start, start + n, dtype='<i4')
        with tempfile.TemporaryFile() as batch:
            batch.write(struct.pack('<i', n))
            batch.write(positions.tobytes())
            batch.write(features.astype('<f4', copy=False).tobytes())
            batch.seek(0)
            subprocess.run([binary, draft, output_dir], stdin=batch, check=True)
        expected = project_context(GGUF(draft), features, positions)
        return dflash2_compare_context(dflash2_read_context(output_dir, expected), expected, 2e-3)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
        print(f'dflash2-hip: {e}', file=sys.stderr)
        return False

def cmd_dflash2_block(*args):
    from dflash2_block import compare_block
    try:
        return compare_block(*args)
    except (OSError, ValueError, KeyError) as e:
        print(f'dflash2-block: {e}', file=sys.stderr)
        return False

if __name__ == '__main__':
    cmd, args = sys.argv[1], sys.argv[2:]
    r = {'ple-selftest': cmd_ple_selftest, 'ple': cmd_ple, 'router': cmd_router, 'gr': cmd_gr,
         'diff': cmd_diff, 'cmp': cmd_cmp, 'dflash2-taps': cmd_dflash2_taps,
         'dflash2-probe': cmd_dflash2_probe, 'dflash2-context': cmd_dflash2_context, 'dflash2-hip': cmd_dflash2_hip,
         'dflash2-block': cmd_dflash2_block}[cmd](*args)
    sys.exit(0 if r is None or r else 1)
