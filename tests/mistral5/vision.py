#!/usr/bin/env python3
"""The image encoder against an independent FP32 forward in numpy.

    vision.py PROJECTOR IMAGE... [--tool build/m5_vision]
    QZ_TP=4 QZ_VIRT=2 vision.py PROJECTOR IMAGE... --tool build/m5_vision4

Build the tool first (command in vision.cpp). Images are resized here to sides that are
multiples of 28, so that the encoder has nothing left to resize. Rounding the activations to
BF16 gives a relative error of about 3e-2; the encoder must stay below that."""
import argparse, concurrent.futures, os, subprocess, sys, tempfile
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
import gguf
from PIL import Image

LIMIT = 3e-2
MEAN, STD = np.array([.48145467, .45782751, .40821072]), np.array([.26862955, .26130259, .27577711])


def forward(tensors, image):
    g = lambda name: np.asarray(tensors[name]).astype(np.float32)
    rms = lambda x, w: x/np.sqrt((x*x).mean(-1, keepdims=True)+np.float32(1e-5))*w
    x = np.asarray(image)
    H, W = x.shape[0]//14, x.shape[1]//14
    N = H*W
    x = ((x/255.-MEAN)/STD).transpose(2, 0, 1).reshape(3, H, 14, W, 14).transpose(1, 3, 0, 2, 4)
    x = rms(x.reshape(N, 588).astype(np.float32)@g("v.patch_embd.weight").reshape(2048, 588).T, g("v.pre_ln.weight"))
    j = np.arange(64)
    place = np.where(j < 32, (np.arange(N)//W)[:, None], (np.arange(N) % W)[:, None])
    angle = place*10000.0**(-2.0*(2*(j % 32)+j//32)/128)
    cos, sin = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)

    def turn(q):
        o = np.empty_like(q)
        o[..., 0::2] = q[..., 0::2]*cos-q[..., 1::2]*sin
        o[..., 1::2] = q[..., 0::2]*sin+q[..., 1::2]*cos
        return o

    for layer in range(sum(n.endswith("ln1.weight") for n in tensors)):
        b = f"v.blk.{layer}."
        y = rms(x, g(b+"ln1.weight"))
        q, k, v = ((y@g(b+f"attn_{z}.weight").T).reshape(N, 16, 128).transpose(1, 0, 2) for z in "qkv")
        q, k, heads = turn(q), turn(k), []
        for h in range(16):             # one at a time: N x N scores each
            s = q[h]@k[h].T/np.float32(128**.5)
            s = np.exp(s-s.max(-1, keepdims=True))
            heads.append(s/s.sum(-1, keepdims=True)@v[h])
        x = x+np.concatenate(heads, -1)@g(b+"attn_out.weight").T
        y = rms(x, g(b+"ln2.weight"))
        gate = np.clip(y@g(b+"ffn_gate.weight").T, -80, None)
        x = x+(gate/(1+np.exp(-gate))*(y@g(b+"ffn_up.weight").T))@g(b+"ffn_down.weight").T
    y = rms(x, g("mm.input_norm.weight")).reshape(H//2, 2, W//2, 2, 2048).transpose(0, 2, 4, 1, 3).reshape(-1, 8192)
    y = y@g("mm.patch_merger.weight").T@g("mm.1.weight").T
    y = .5*y*(1+np.tanh(.7978845608028654*y*(1+.044715*y*y)))@g("mm.2.weight").T
    end = np.broadcast_to(g("v.token_embd.img_break"), (H//2, 1, y.shape[-1]))
    return np.concatenate([y.reshape(H//2, W//2, -1), end], 1).reshape(-1, y.shape[-1])[:-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("projector")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--tool", default="build/m5_vision")
    ap.add_argument("--edge", type=int, default=560, help="longest side; 1540 is the projector's largest")
    a = ap.parse_args()
    tensors = {t.name: t.data for t in gguf.GGUFReader(a.projector).tensors}
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        images = []
        for i, name in enumerate(a.images):
            im = Image.open(name).convert("RGB")
            scale = min(1, a.edge/max(im.size))
            im = im.resize([max(1, round(s*scale/28))*28 for s in im.size])
            im.save(f"{tmp}/{i}.png")
            images.append(im)
        subprocess.run([a.tool, a.projector, "0", tmp, *(f"{tmp}/{i}.png" for i in range(len(images)))], check=True)
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            for i, want in enumerate(pool.map(lambda im: forward(tensors, im), images)):
                got = np.fromfile(f"{tmp}/{i}.f32", np.float32).reshape(-1, want.shape[-1])
                same = got.shape == want.shape and np.isfinite(got).all()
                err = np.linalg.norm(got-want)/np.linalg.norm(want) if same else np.inf
                bad += not err < LIMIT
                print(f"{'ok  ' if err < LIMIT else 'FAIL'} {a.images[i]} {want.shape[0]} rows, relative error {err:.1e}", flush=True)
    print("RESULT", "FAIL" if bad else "ok")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
