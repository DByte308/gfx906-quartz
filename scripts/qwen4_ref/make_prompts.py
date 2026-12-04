#!/usr/bin/env python3
# The M1 prompt set (PLAN_QWEN4_ENGINE.md §5): exact prompt texts, chat template applied,
# so llama.cpp and quartz tokenize the same thing. Renders with the GGUF's own
# tokenizer.chat_template (jinja2). Long documents are cut from this repo's docs/.
#   python3 scripts/qwen4_ref/make_prompts.py <model-00001-of-0000N.gguf> [outdir]
import os, struct, sys
import jinja2

here = os.path.dirname(os.path.abspath(__file__))
repo = os.path.dirname(os.path.dirname(here))

def read_template(path):
    SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    def rd(f, fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
    def rs(f): return f.read(rd(f, 'Q')).decode('utf-8')
    def val(f, t):
        if t == 8: return rs(f)
        if t == 9:
            at, n = rd(f, 'I'), rd(f, 'Q')
            if at in (8, 9): return [val(f, at) for _ in range(n)]
            f.seek(SZ[at] * n, 1); return None
        f.seek(SZ[t], 1); return None
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'
        rd(f, 'I'); rd(f, 'Q'); nkv = rd(f, 'Q')
        for _ in range(nkv):
            k = rs(f); v = val(f, rd(f, 'I'))
            if k == 'tokenizer.chat_template': return v
    sys.exit('no tokenizer.chat_template in ' + path)

def render(tmpl, user, effort):
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    def raise_exception(msg): raise jinja2.exceptions.TemplateError(msg)
    env.globals['raise_exception'] = raise_exception
    # {% generation %} ... {% endgeneration %} marks assistant spans for HF's training masks
    # (a transformers jinja extension); for rendering they are no-ops
    import re
    tmpl = re.sub(r'\{%-?\s*(end)?generation\s*-?%\}', '', tmpl)
    t = env.from_string(tmpl)
    return t.render(messages=[{'role': 'user', 'content': user}], add_generation_prompt=True,
                    reasoning_effort=effort, bos_token='', eos_token='<|im_end|>')

def docs_text(n_chars):
    parts = []
    d = os.path.join(repo, 'docs')
    for name in sorted(os.listdir(d)):
        if name.endswith('.md'):
            parts.append(open(os.path.join(d, name), encoding='utf-8').read())
    s = '\n\n'.join(parts)
    while len(s) < n_chars: s += '\n\n' + s
    return s[:n_chars]

def main():
    import jinja2.sandbox  # noqa: F401  (registers the submodule)
    model = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, 'prompts')
    os.makedirs(out, exist_ok=True)
    tmpl = read_template(model)
    prompts = {
        # PLE, GR, MoE, GDN and attention on a few dozen tokens; QSA is dense at this length
        'chat_short': render(tmpl, 'What is the capital of Italy? Answer in one sentence.', 'off'),
        'chat_think': render(tmpl, 'How many prime numbers are there below 30? Think briefly.', 'low'),
        'code': render(tmpl, 'Write a Python function that returns the n-th Fibonacci number iteratively.', 'off'),
        # raw text: <|endoftext|> (ple.eos_token_id 248044) mid-context cuts the PLE n-gram window
        'eos_mid': 'The quick brown fox jumps over the lazy dog.<|endoftext|>The quick brown fox jumps over the',
        # QSA active: above the 2048-token budget (≈ 3.5 chars per token on these docs)
        'doc_3k': render(tmpl, docs_text(11000) + '\n\nSummarize the text above in one sentence.', 'off'),
        'doc_16k': render(tmpl, docs_text(57000) + '\n\nSummarize the text above in one sentence.', 'off'),
    }
    for k, v in prompts.items():
        with open(os.path.join(out, k + '.txt'), 'w', encoding='utf-8') as f: f.write(v)
        print(f'{k}: {len(v)} chars')

if __name__ == '__main__':
    main()
