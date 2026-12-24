#!/usr/bin/env python3
"""Image rows through prefill, MTP and the prefix cache, without a projector.

    flock /tmp/quartz-gpu.lock python3 tests/mistral5/images.py MODEL [--lib LIB]

The stand-in encoder (this file, started by libquartz through QZ_MTMD) takes a list of
token ids as the "image" and returns their embeddings. A prompt with that image is then
the text prompt with those tokens, and the answers must be the same, token for token.
Both MI50s must be idle. About 80 seconds with the load.
"""
import json
import os
from pathlib import Path
import socket
import struct
import sys

D = 3072
ROW = D // 32 * 34          # Q8_0: a half scale and 32 int8 per block


def encoder(model):
    import numpy as np
    from gguf import GGUFReader
    table = next(t for t in GGUFReader(model).tensors if t.name == "token_embd.weight").data.reshape(-1, ROW)
    s = socket.socket(fileno=0)
    s.sendall(struct.pack("i", D))
    with s.makefile("rb") as f:
        while len(head := f.read(8)) == 8:
            ids = json.loads(f.read(struct.unpack("Q", head)[0]))
            if ids == "stop":               # as a helper that crashed
                os._exit(1)
            q = table[ids].reshape(len(ids), D // 32, 34)
            scale = q[:, :, :2].copy().view(np.float16).astype(np.float32)
            rows = (scale * q[:, :, 2:].view(np.int8)).astype(np.float32)
            s.sendall(struct.pack("iid", len(ids), D, 1.0) + rows.tobytes())


def main():
    import argparse
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--lib", default=str(root / "build/bin/libquartz.so"))
    a = ap.parse_args()
    os.environ.update(QZ_MTMD=str(Path(__file__).resolve()))
    sys.path.insert(0, str(root / "quartz/server"))
    import quartz_server as server
    server.Handler.args = argparse.Namespace(progress=0)
    server.select_devices()
    eng = server.Engine(a.lib, a.model, 16384)
    eng.attach_vision(a.model)
    pad = eng.img_pad
    words = eng.tokenize("".join((root / "docs" / n).read_text() for n in ("configuration.md", "server.md")))[:9000]
    assert len(words) == 9000
    ask = eng.tokenize_chat("[/INST]")
    start = eng.tokenize_chat("<s>[INST]")
    bad = 0

    def run(prompt, images=()):
        _, ids, st, why = eng.generate(prompt, 48, lambda s: True, want_ids=True, ignore_eos=True, images=images)
        return ids, st.n_cached, why

    def check(name, ok, note=""):
        nonlocal bad
        bad += not ok
        print("%s %s %s" % ("ok  " if ok else "FAIL", name, note), flush=True)

    def add(ids):
        return eng.add_images([json.dumps(ids).encode()])[0]

    # (tokens in the prompt, image spans): inside a chunk, over a chunk end, two images
    for i, (n, spans) in enumerate([(300, [(20, 120)]), (5200, [(3900, 4300)]), (8900, [(40, 1040), (7000, 8890)])]):
        body = words[i:i + n]               # a new first token: nothing cached
        plain = start + body + ask
        prompt, at = list(plain), len(start)
        images = [add(body[b:e]) for b, e in spans]
        for b, e in spans:
            prompt[at + b:at + e] = [pad] * (e - b)
        got, cached, why = run(prompt, images)
        # The text shares the rows before the first image only.
        want, shared, _ = run(plain)
        check("%d tokens, %d image rows" % (n, sum(e - b for b, e in spans)), got == want and why != "error",
              "cached %d, text cached %d" % (cached, shared))
        check("  text does not reuse image rows", shared <= at + spans[0][0], str(shared))
        again, cached, _ = run(prompt, images)
        check("  same prompt again", again == got and cached == len(prompt) - 1, "cached %d of %d" % (cached, len(prompt)))
        turn = eng.tokenize_chat("</s>[INST]") + words[100:140] + ask
        more, cached, _ = run(prompt + got + turn, images)
        want, _, _ = run(plain + got + turn)
        check("  next turn", more == want and cached >= len(prompt), "cached %d" % cached)
        other = [add(body[b + 1:e] + body[b:b + 1]) for b, e in spans]
        _, cached, _ = run(prompt, other)
        check("  another image of that size", cached <= at + spans[0][0], "cached %d" % cached)
    try:
        add("stop")
        check("a stopped encoder", False)
    except ValueError:
        check("a stopped encoder", add([1, 2, 3])[1:] == (3, 1), "started again")
    check("tokens that do not match the image", run(start + [pad] * 5 + ask, [add([1, 2, 3])])[2] == "error")
    eng.L.qz_destroy.argtypes = [__import__("ctypes").c_void_p]
    eng.L.qz_destroy(eng.ctx)
    print("RESULT", "ok" if not bad else "%d failed" % bad)
    return bool(bad)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[2].isdigit():
        encoder(sys.argv[1])
    else:
        sys.exit(main())
