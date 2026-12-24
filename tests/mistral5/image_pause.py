#!/usr/bin/env python3
"""The image encoder borrows the prompt workspace of both cards. Text that an encode
interrupts, in a prompt or in an answer, and text continued from the cache after one must
come out token for token as without it.

    flock /tmp/quartz-gpu.lock python3 tests/mistral5/image_pause.py MODEL --save FILE [--lib LIB]
    flock /tmp/quartz-gpu.lock python3 tests/mistral5/image_pause.py MODEL --against FILE --mmproj MMPROJ IMAGE...

The first run has no images, and any earlier library will do. Both MI50s must be idle.
Each takes under a minute with the load.
"""
import argparse
import ctypes
import json
from pathlib import Path
import sys
import threading
import time

root = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("images", nargs="*")
ap.add_argument("--mmproj")
ap.add_argument("--save")
ap.add_argument("--against")
ap.add_argument("--lib", default=str(root / "build/bin/libquartz.so"))
ap.add_argument("--ctx", type=int, default=16384)
a = ap.parse_intermixed_args()
sys.path.insert(0, str(root / "quartz/server"))
import quartz_server as server

server.Handler.args = argparse.Namespace(progress=0)
server.select_devices()
eng = server.Engine(a.lib, a.model, a.ctx)
if a.against:
    eng.attach_vision(a.mmproj)
want = json.loads(Path(a.against).read_text()) if a.against else {}
# The prompts come from the docs, so the file keeps them: the docs change.
words = want.get("words") or eng.tokenize("".join((root / "docs" / n).read_text() for n in ("configuration.md", "server.md")))[:9000]
ask, start = eng.tokenize_chat("[/INST]"), eng.tokenize_chat("<s>[INST]")
files = [Path(p).read_bytes() for p in a.images]
bad = serial = 0


def check(name, ok, note=""):
    global bad
    bad += not ok
    print("%s %s %s" % ("ok  " if ok else "FAIL", name, note), flush=True)


def encode(i=None):
    """A file the cache has not seen, unless i is given: trailing bytes change the key only."""
    global serial
    serial += 1
    data = files[(serial if i is None else i) % len(files)]
    t = time.time()
    r = eng.add_images([data if i is not None else data + b"\0" * serial])[0]
    return r, 1000 * (time.time() - t)


def run(prompt, n):
    _, ids, st, why = eng.generate(prompt, n, lambda s: True, want_ids=True, ignore_eos=True)
    return ids, st, why


got = {"words": words}


def case(name, prompt, n, waits):
    """One request, with images encoded after the given pauses (s) if this is the second run."""
    out, ms = [], []
    t = threading.Thread(target=lambda: out.append(run(prompt, n)))
    t.start()
    for w in waits if a.against else ():
        time.sleep(w)
        busy = t.is_alive()
        ms.append("%.0f%s" % (encode()[1], "" if busy else " (idle)"))
    t.join()
    ids, st, why = out[0]
    got[name] = ids
    note = "cached %d, prompt %.0f ms, %d tokens %.0f ms" % (st.n_cached, st.prefill_ms, len(ids), st.decode_ms)
    check(name, why != "error" and (not a.against or ids == want[name]), note + (", images ms " + ", ".join(ms) if ms else ""))
    return ids


if a.against:
    (row, ms), (row2, ms2) = encode(0), encode(0)
    check("encode", row[1] > 0 and row == row2, "%d rows, %.0f ms, again %.1f ms" % (row[1] * row[2], ms, ms2))
turn = eng.tokenize_chat("</s>[INST]") + words[100:140] + ask
one = start + words[7:300] + ask
ids = case("answer", one, 400, (.6, .5, .5))
case("its next turn", one + ids + turn, 64, ())
two = start + words[11:1500] + ask
ids = case("answer without images", two, 40, ())
if a.against:
    encode()
case("next turn after an image", two + ids + turn, 40, ())
long = start + words[1:8900] + ask
ids = case("long prompt", long, 64, (.3, .4, .4))
case("long prompt, next turn", long + ids + turn, 64, (.2,))

if a.save:
    Path(a.save).write_text(json.dumps(got))
eng.L.qz_destroy.argtypes = [ctypes.c_void_p]
eng.L.qz_destroy(eng.ctx)
print("RESULT", "ok" if not bad else "%d failed" % bad)
sys.exit(bool(bad))
