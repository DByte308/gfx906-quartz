#!/usr/bin/env python3
"""OpenAI-compatible server for the quartz engine: chat, completions, SSE, tools, images.
Run: python3 quartz/server/quartz_server.py --model <target.gguf> [--drafter <draft.gguf>] [--mmproj <projector.gguf>]"""
import argparse
import base64
import codecs
import ctypes
import functools
import hmac
import json
import re
import os
import random
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import dialects


# Environment variables, read as the engine reads them (core/env.h): unset or empty is
# the default, and an on/off variable is on for any value but 0.
def env_str(name):
    return os.environ.get(name) or None


def env_on(name):
    return env_str(name) not in (None, "0")


def env_int(name, default):
    v = env_str(name)
    try:
        return default if v is None else int(v)
    except ValueError:
        sys.exit("%s=%s: not a number" % (name, v))


# The access key. QZ_API_KEY_FILE names a file holding one key, the shape a key on a shared
# machine should take: the file can go to 600, while an environment is readable through
# /proc by whoever can read the process. QZ_API_KEY is the key itself, for a test. Neither
# set: the server answers unauthenticated, as it always did, and says so as it starts.
def api_key():
    path = env_str("QZ_API_KEY_FILE")
    if path:
        try:
            with open(path) as f:
                key = f.readline().strip()
        except OSError as e:
            sys.exit("QZ_API_KEY_FILE=%s: %s" % (path, e))
        if not key:
            sys.exit("QZ_API_KEY_FILE=%s: the file holds no key" % path)
        return key
    return env_str("QZ_API_KEY")

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# The password of a Basic credential, "" when the blob is not one.
#
# A browser cannot put a bearer token on a page load, so the key is also taken as the
# password of HTTP Basic: the browser asks for it once and then sends the credential with
# every request the page makes — the document, its scripts, its fetches. The user name is
# nobody's to use, so it is not compared; the password is the key, compared in constant
# time like everywhere else here. A blob that is not base64, or without the separating
# colon, yields "" — that is a 401, never a traceback.
def basic_password(blob):
    try:
        text = base64.b64decode(blob, validate=True).decode("utf-8", "replace")
    except ValueError:                       # binascii.Error is a ValueError
        return ""
    return text.partition(":")[2]            # the first colon splits; a password may hold more


# The web UI, served by this server. It sits next to the server file, so a container that
# already mounts the tree needs no second mount; deployment puts the files here, the server
# only ever reads them. No key, no model, no rebuild: the UI is Python-side work.
WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
}


def web_file(url_path):
    """The file inside WEB_DIR that a request path names, or None when it names none.

    The path is unquoted first, so `%2e%2e` is judged as the `..` it means. `..` is refused
    before the filesystem is asked, and the answer is judged on the *resolved* path: a join
    that leaves the tree — through a symlink, through an absolute `/etc/passwd` after
    `/static/` — is refused as well. A directory is not a file, so there is no listing.
    """
    path = urllib.parse.unquote(urllib.parse.urlsplit(url_path).path)
    if path in ("/", ""):
        path = "/index.html"                      # the root is the UI, nothing is listed
    rel = path[len("/static/"):] if path.startswith("/static/") else path.lstrip("/")
    if not rel or any(part == ".." for part in rel.split("/")):
        return None
    base = os.path.realpath(WEB_DIR)
    found = os.path.realpath(os.path.join(base, rel))
    if found != base and not found.startswith(base + os.sep):
        return None
    return found if os.path.isfile(found) else None


def image_kind(b):
    """A short name for an image's format, from its first bytes (for errors)."""
    for magic, name in ((b"\x89PNG", "png"), (b"\xff\xd8", "jpeg"), (b"GIF8", "gif"),
                        (b"BM", "bmp"), (b"II*\x00", "tiff"), (b"MM\x00*", "tiff")):
        if b[:len(magic)] == magic:
            return name
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return "webp"
    if b[4:12] in (b"ftypavif", b"ftypheic", b"ftypmif1"):
        return "avif/heic"
    return "unknown format, %d bytes" % len(b)


def reencode_png(b):
    """Decode an image the engine cannot read (WebP, ...) with Pillow, as PNG bytes;
    None without Pillow or if Pillow cannot read it either."""
    try:
        import io
        from PIL import Image
        with Image.open(io.BytesIO(b)) as im:
            im.seek(0)                      # first frame of an animation
            if im.mode not in ("RGB", "RGBA", "L"):
                im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
            buf = io.BytesIO()
            im.save(buf, format="PNG")
        log("image: %s re-encoded as PNG" % image_kind(b))
        return buf.getvalue()
    except Exception:
        return None


class QzStats(ctypes.Structure):
    _fields_ = [("prefill_ms", ctypes.c_double), ("decode_ms", ctypes.c_double),
                ("n_prompt", ctypes.c_int), ("n_gen", ctypes.c_int),
                ("prefill_cycles", ctypes.c_int), ("decode_cycles", ctypes.c_int),
                ("decode_tok", ctypes.c_int), ("stop", ctypes.c_int), ("n_cached", ctypes.c_int),
                ("dspine", ctypes.c_int), ("wide_cycles", ctypes.c_int),
                ("n_switch", ctypes.c_int), ("sw_mtp_ms", ctypes.c_double),
                ("sw_df_ms", ctypes.c_double), ("sw_catch_ms", ctypes.c_double),
                ("req_id", ctypes.c_int)]


class QzSampling(ctypes.Structure):
    _fields_ = [("temp", ctypes.c_float), ("top_k", ctypes.c_int), ("top_p", ctypes.c_float),
                ("min_p", ctypes.c_float), ("min_keep", ctypes.c_int), ("seed", ctypes.c_uint32),
                ("n_order", ctypes.c_int), ("order", ctypes.c_int * 8)]


class QzInfo(ctypes.Structure):
    _fields_ = [("arch", ctypes.c_char * 32), ("name", ctypes.c_char * 128), ("n_vocab", ctypes.c_int),
                ("max_ctx", ctypes.c_int), ("img_pad", ctypes.c_int), ("vision", ctypes.c_int),
                ("dspine", ctypes.c_int), ("img_cache", ctypes.c_int)]



EMIT_CB = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int)


class QzReqC(ctypes.Structure):
    """One queued generate (capi.h): the engine copies the arrays at submit, but it calls
    the callback until the request ends, so the callback object must live until qz_wait
    returns (Engine.generate holds it in the struct)."""
    _fields_ = [("prompt", ctypes.POINTER(ctypes.c_int32)), ("n_prompt", ctypes.c_int),
                ("images", ctypes.POINTER(ctypes.c_int)), ("n_images", ctypes.c_int),
                ("max_new", ctypes.c_int),
                ("stop", ctypes.POINTER(ctypes.c_int32)), ("n_stop", ctypes.c_int),
                ("smp", ctypes.POINTER(QzSampling)), ("owner", ctypes.c_char_p),
                ("cb", EMIT_CB), ("user", ctypes.c_void_p)]

# capi.h's QZ_SCHEMA_* flags
SCHEMA_THINK, SCHEMA_IN_THINK, SCHEMA_TOOLS = 1, 2, 4

# A blocked send or recv on a request connection gives up after this: a client that stops
# reading makes wfile.write raise, and the emit callback ends the request. It is a per-call
# timeout, so a long prefill that writes nothing is not affected.
SEND_TIMEOUT = 60
WATCH_POLL = 0.2        # s between the disconnect watcher's looks at the request socket
MAX_BODY = 64 << 20     # largest POST body: images travel base64 in it
IMAGE_CACHE = 8         # the engine's image cache when its library predates qz_model_info.img_cache


class ClientWatch:
    """Ends the request behind `sock` when its client goes away.

    A daemon thread looks at the request socket while the request runs on the engine's
    queue: end of file, or a socket error, means gone, and it calls abort() once then
    stops. abort is bound to the request's id by Engine.generate, so it ends only that
    request (a disconnect before the id exists is caught right after submit). Readable
    bytes are a pipelined next request, not a disconnect. It is joined before the
    generate returns, and its look is taken under `mu`, so no abort lands once the call
    returned; the engine clears the flag when its next request starts anyway. Without
    a socket nothing runs."""

    def __init__(self, sock, abort):
        self.sock = sock
        self.abort = abort
        self.gone = False
        self.mu = threading.Lock()
        self.live = False          # the call is in progress: an abort here means something
        self.stop = threading.Event()
        self.thread = None

    def __enter__(self):
        if self.sock is not None:
            self.stop.clear()      # one watcher covers both parts of Engine.answer
            self.live = True
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *exc):
        with self.mu:
            self.live = False      # the call returned: no abort from here on
        self.stop.set()            # ends the watcher, and its poll wait with it
        if self.thread is not None:
            self.thread.join()

    def _gone(self):
        with self.mu:
            if not self.live:
                return
            self.gone = True
            if self.abort:
                self.abort()

    def _run(self):
        while not self.stop.is_set():
            try:
                if select.select([self.sock], [], [], 0)[0] and self.sock.recv(1, socket.MSG_PEEK) == b"":
                    return self._gone()
            except (OSError, ValueError):        # reset, or the socket already closed
                return self._gone()
            self.stop.wait(WATCH_POLL)           # the poll interval, cut short when generate returns


def _lcp_bytes(a, b):
    """The common prefix length of two byte strings (slice compares, a binary search)."""
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


class Engine:
    """A libquartz model and its tokenizer. generate() streams decoded text pieces."""

    def __init__(self, lib, model, max_ctx):
        L = ctypes.CDLL(lib)
        L.qz_tok_open.restype = ctypes.c_void_p
        L.qz_tok_open.argtypes = [ctypes.c_char_p]
        L.qz_tok_encode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                    ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        L.qz_tok_piece.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        L.qz_tok_eog.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        L.qz_tok_chat_template.restype = ctypes.c_char_p
        L.qz_tok_chat_template.argtypes = [ctypes.c_void_p]
        L.qz_create.restype = ctypes.c_void_p
        L.qz_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.qz_submit.restype = ctypes.c_int
        L.qz_submit.argtypes = [ctypes.c_void_p, ctypes.POINTER(QzReqC)]
        if hasattr(L, "qz_submit_with_cut"):
            L.qz_submit_with_cut.restype = ctypes.c_int
            L.qz_submit_with_cut.argtypes = L.qz_submit.argtypes + [ctypes.POINTER(ctypes.c_int)]
        L.qz_wait.restype = ctypes.c_int
        L.qz_wait.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(QzStats)]
        L.qz_abort_id.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.qz_max_ctx.argtypes = [ctypes.c_void_p]
        L.qz_model_info_get.argtypes = [ctypes.c_void_p, ctypes.POINTER(QzInfo)]
        L.qz_vision_attach.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.qz_image_add.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
                                   ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        L.qz_image_last_ms.restype = ctypes.c_double
        L.qz_image_last_ms.argtypes = [ctypes.c_void_p]
        # The scheduler / KV accessors (capi.h): /stats' `queued`, the scheduler's running
        # count, and the engine's real KV residency. A library that predates them leaves
        # those stats null — the server runs on an old lib and answers null, not a guess.
        self.stats_accessor = hasattr(L, "qz_sched_stats") and hasattr(L, "qz_kv_stats")
        if self.stats_accessor:
            L.qz_sched_stats.restype = ctypes.c_int
            L.qz_sched_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
                                         ctypes.POINTER(ctypes.c_int)]
            L.qz_kv_stats.restype = ctypes.c_int
            L.qz_kv_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
                                      ctypes.POINTER(ctypes.c_int)]
        self.L = L
        self.vision = False
        self.reuse, self.reuse_lock = [], threading.Lock()
        self.tok = L.qz_tok_open(model.encode())
        if not self.tok:
            raise RuntimeError("tokenizer load failed")
        buf = (ctypes.c_int32 * 64)()
        n = L.qz_tok_eog(self.tok, buf, 64)
        self.eog = list(buf[:n])
        # Keep the historical default when loading an older library.
        if max_ctx is None and hasattr(L, "qz_create_default"):
            L.qz_create_default.restype = ctypes.c_void_p
            L.qz_create_default.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
            self.ctx = L.qz_create_default(model.encode(), 0, 1)
        else:
            self.ctx = L.qz_create(model.encode(), 262144 if max_ctx is None else max_ctx, 0, 1)
        if not self.ctx:
            raise RuntimeError("engine load failed")
        self.max_ctx = L.qz_max_ctx(self.ctx)
        self.info = QzInfo()
        L.qz_model_info_get(self.ctx, ctypes.byref(self.info))
        self.arch = self.info.arch.decode()
        self.dialect = dialects.for_arch(self.arch)
        tags = self.dialect.template_tags
        self.chat_special_re = re.compile(
            r"(<\|[^<>|\s]+\|>|" + "|".join(map(re.escape, tags)) + ")"
        ) if tags else _SPECIAL_RE
        self.control = {ids[0]: t.encode() for t in self.dialect.control
                        if len(ids := self.tokenize(t, special=True)) == 1}
        if len(self.control) != len(self.dialect.control):
            raise RuntimeError("the tokenizer lacks a control token of the %s chat format" % self.arch)
        self._open_schemas()
        self.img_pad = self.info.img_pad
        self.img_cache = self.info.img_cache or IMAGE_CACHE   # QZ_IMG_CACHE, default 128
        # Requests run one at a time on the engine's queue, so text-only generates need
        # no lock here. Images keep one: a request with images holds it from its encode
        # to the end of its generate, so another request's encode cannot evict those
        # images from the LRU cache.
        self.img_lock = threading.RLock()
        self.template = self._load_template()

    def _open_schemas(self):
        """The engine's side of structured output, for a model whose engine applies it."""
        L = self.L
        self.schemas = None
        if not hasattr(L, "qz_submit_schema"):
            return
        L.qz_schema_supported.argtypes = [ctypes.c_void_p]
        if not L.qz_schema_supported(self.ctx):
            return
        L.qz_submit_schema.restype = ctypes.c_int
        L.qz_submit_schema.argtypes = L.qz_submit.argtypes + [ctypes.c_void_p, ctypes.c_int,
                                                             ctypes.POINTER(ctypes.c_int)]
        L.qz_schema_open.restype = ctypes.c_void_p
        L.qz_schema_open.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.qz_schema_compile.restype = ctypes.c_void_p
        L.qz_schema_compile.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        L.qz_schema_free.restype = None
        L.qz_schema_free.argtypes = [ctypes.c_void_p]
        ids = {tag.decode(): i for i, tag in self.control.items()}
        eog = (ctypes.c_int32 * len(self.eog))(*self.eog)
        self.schemas = L.qz_schema_open(self.tok, self.info.n_vocab, eog, len(eog),
                                        *(ids.get(t, -1) for t in self.dialect.schema_tags + self.dialect.schema_message))
        if not self.schemas:
            raise RuntimeError("the structured output tables could not be built")

    def compile_schema(self, schema):
        """The compiled schema, for generate and then free_schema. ValueError: the reason
        why it cannot be enforced."""
        err = ctypes.create_string_buffer(1024)
        s = self.L.qz_schema_compile(self.schemas, json.dumps(schema).encode(), err, len(err))
        if not s:
            raise ValueError(err.value.decode("utf-8", "replace"))
        return s

    def free_schema(self, s):
        self.L.qz_schema_free(s)

    def drafter_name(self, drafted):
        """Name of the decode mode for the log line."""
        if self.arch == "nemochonk":
            return "mtp" if drafted else "plain"
        if self.arch == "qwen35":
            if env_on("QZ_PLAIN"):
                return "plain"
            return "dspine" if drafted else "mtp"
        if self.arch == "qwen4exp":
            if drafted == 3:
                return "dflash2-fused"
            if drafted == 2:
                return "dflash2-serial"
            return "mtp" if drafted else "plain"
        if self.arch == "agnes_pro":
            if drafted == 3:
                return "dflash2-tp4"
            return "mtp" if drafted else "plain"
        return "dspark" if drafted else "plain"

    def _load_template(self):
        import jinja2
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        raw = self.L.qz_tok_chat_template(self.tok)
        if raw is None:
            return None
        src = raw.decode("utf-8")
        # jinja2 does not know HF's {% generation %} tags, so make them an always-true if
        src = re.sub(r"\{%(-?)\s*generation\s*(-?)%\}", r"{%\1 if true \2%}", src)
        src = re.sub(r"\{%(-?)\s*endgeneration\s*(-?)%\}", r"{%\1 endif \2%}", src)

        def raise_exception(msg):
            raise jinja2.exceptions.TemplateError(msg)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, sort_keys=False, separators=None: json.dumps(
            x, indent=indent, ensure_ascii=ensure_ascii, sort_keys=sort_keys, separators=separators)
        env.globals["raise_exception"] = raise_exception
        return env.from_string(src)

    def attach_vision(self, mmproj):
        if self.L.qz_vision_attach(self.ctx, mmproj.encode()) != 0:
            raise RuntimeError("projector load failed: %s" % mmproj)
        self.vision = True

    def add_images(self, blobs):
        """Encode image files into [(id, nx, ny)], cached by content in libquartz."""
        out = []
        with self.img_lock:
            for b in blobs:
                nx, ny = ctypes.c_int(), ctypes.c_int()
                t0 = time.time()
                i = self.L.qz_image_add(self.ctx, b, len(b), ctypes.byref(nx), ctypes.byref(ny))
                if i < 0:
                    # stb_image reads JPEG/PNG/BMP/GIF/TGA but not WebP etc.: retry as PNG
                    png = reencode_png(b)
                    if png is not None:
                        i = self.L.qz_image_add(self.ctx, png, len(png), ctypes.byref(nx), ctypes.byref(ny))
                if i < 0:
                    raise ValueError("image %d (%s) could not be decoded or encoded"
                                     % (len(out), image_kind(b)))
                log("image %d: %dx%d = %d tok, %.0f ms"
                    % (len(out), nx.value, ny.value, nx.value * ny.value, 1000 * (time.time() - t0)))
                out.append((i, nx.value, ny.value))
        return out

    def expand_images(self, prompt, imgs):
        """Expand each image token of the template to one per row of its image."""
        out, k = [], 0
        end = self.tokenize(self.dialect.image_end) if self.dialect.image_end else []
        for t in prompt:
            if t == self.img_pad:
                if k >= len(imgs):
                    raise ValueError("more image tokens than images")
                out += [t] * (imgs[k][1] * imgs[k][2]) + end
                k += 1
            else:
                out.append(t)
        if k != len(imgs):
            raise ValueError("%d images, %d image tokens in the prompt" % (len(imgs), k))
        return out

    def render(self, messages, tools=None, kwargs=None):
        if self.template is None:
            raise ValueError("model has no chat template")
        args = {"messages": messages, "add_generation_prompt": True}
        if tools:
            args["tools"] = tools
        args.update(kwargs or {})
        if self.arch == "nemochonk":
            # v15 lines 9 and 106 use the vocabulary's explicit BOS and EOS.
            args.update(messages=self.dialect.normalize(messages), bos_token="<s>", eos_token="</s>")
        return self.template.render(**args)

    def tokenize(self, text, special=True):
        """special: True for every control token in the text, False for the user-defined
        ones only, -1 for none."""
        cap = len(text) + 16
        buf = (ctypes.c_int32 * cap)()
        n = self.L.qz_tok_encode(self.tok, text.encode("utf-8"), 0, int(special), buf, cap)
        if n < 0:
            cap = -n
            buf = (ctypes.c_int32 * cap)()
            n = self.L.qz_tok_encode(self.tok, text.encode("utf-8"), 0, int(special), buf, cap)
        return list(buf[:n])

    # Prompt token reuse (QZ_PROMPT_REUSE, on): a chat turn's history holds the previous
    # turns' answers, which the model generated token by token. Sampling now and then picks
    # another split of the same text than the tokenizer's (`od`+`emode` for `odem`+`ode`),
    # and a re-tokenized history then leaves the stored sequence there: its recurrent state
    # restores only at the stored rows' end, so the whole prompt is prefilled again. The
    # recent turns' (text, tokens) are kept, and a prompt whose text starts with one of
    # them takes its tokens up to the last control token both agree on.
    REUSE_N = 64

    def tokenize_chat_reuse(self, text):
        """tokenize_chat, with the longest recent turn whose text this one extends kept as
        its tokens (cut at a control token, where tokenize_chat splits anyway)."""
        if not REUSE_ON:
            return self.tokenize_chat(text)
        tb = text.encode("utf-8")
        best = None
        with self.reuse_lock:
            for e in self.reuse:
                kb, cuts = e[0], e[2]
                if len(tb) <= cuts[0][0] or tb[:256] != kb[:256]:
                    continue
                c = _lcp_bytes(tb, kb)
                if c <= cuts[0][0] or (best is not None and c <= best[0]):
                    continue
                best = (c, e)
        if best is None:
            return self.tokenize_chat(text)
        c, (kb, ids, cuts) = best
        # the cut: a stored token boundary in the answer that starts a control token here
        starts = {len(text[:m.start()].encode("utf-8")) for m in self.chat_special_re.finditer(text)}
        for b, k in reversed(cuts):
            if b <= c and b in starts:
                return ids[:k] + self.tokenize_chat(tb[b:].decode("utf-8"))
        return self.tokenize_chat(text)

    def reuse_put(self, text, prompt, gen):
        """Remember a finished chat turn: its rendered prompt text and tokens plus the
        generated tokens, with the byte offset of every generated token boundary."""
        if not REUSE_ON or not gen:
            return
        kb = bytearray(text.encode("utf-8"))
        cuts = [(len(kb), len(prompt))]
        for i, t in enumerate(gen):
            kb += self.piece(t, True)
            cuts.append((len(kb), len(prompt) + i + 1))
        with self.reuse_lock:
            self.reuse.insert(0, (bytes(kb), list(prompt) + list(gen), cuts))
            del self.reuse[self.REUSE_N:]

    def tokenize_chat(self, text):
        """Tokenize a rendered prompt: control tokens only where the template wrote them. A
        dialect with template_tags has its messages escaped, so there the rest is plain text."""
        plain = -1 if self.dialect.template_tags else 0
        out = []
        for i, seg in enumerate(self.chat_special_re.split(text)):
            if not seg:
                continue
            if i % 2:
                out += self.tokenize(seg, special=True)
            else:
                out += self.tokenize(unescape_specials(seg, self.dialect.template_tags), special=plain)
        return out

    def piece(self, t, special=False):
        # its own buffer: the emit callback runs on the engine thread, next to other
        # threads' calls (detok, the trace)
        pb = ctypes.create_string_buffer(512)
        if special and t in self.control:        # a token the parser acts on, not its spelling
            return self.dialect.mark.encode() + self.control[t] if special is True or self.control[t] in special else b""
        if isinstance(special, frozenset):
            special = False
        n = self.L.qz_tok_piece(self.tok, t, pb, 512, 1 if special else 0)
        return pb.raw[:n] if n > 0 else b""

    def detok(self, ids, special=True):
        return b"".join(self.piece(t, special) for t in ids).decode("utf-8", "replace").replace(self.dialect.mark, "")

    def generate(self, prompt, max_new, on_text, stop_strings=(), want_ids=False, ignore_eos=False, sampling=None,
                 images=(), special=False, watch=None, session=None, record=None, schema=None,
                 think_budget=None, think_open=False):
        """Blocking: the request joins the engine's queue and this waits for it. on_text(str)
        gets text deltas and stops on False; special keeps control tokens as text. Returns
        (text, ids, stats, finish_reason). session is the request's x-session-id, if any: it
        tags the prefix cache's snapshots so concurrent sessions do not evict each other.
        record: the chat prompt's rendered text, kept with its tokens for reuse_put.
        schema: (compile_schema's result, SCHEMA_* flags) holds the answer to that schema.
        watch, when given, is bound to this request's id: it aborts only that one."""
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        hold = max((len(s) for s in stop_strings), default=1) - 1
        m = self.dialect.mark
        budgeted = think_budget is not None and think_budget >= 0
        in_think = budgeted and bool(self.dialect.left_thinking("", think_open, complete=False))
        state = {"text": "", "sent": 0, "ids": [], "stopped": None, "gone": False,
                 "in_think": in_think, "think_toks": 0}
        # --progress N: every N s, the token count so far, the last window's tok/s and
        # its tokens per round (PROGRESS: one line for all streams decoding at once)
        every = getattr(Handler.args, "progress", 0) or 0
        lg = PROGRESS.join(rid_box := [])
        live_key = "r%d" % id(lg)
        live = live_slot(live_key, len(prompt))

        def flush(final):
            text = state["text"]
            end = len(text) if final else max(state["sent"], len(text) - hold)
            if end > state["sent"]:
                if on_text(text[state["sent"]:end]) is False:
                    state["gone"] = True
                state["sent"] = end

        # Leave max_new intact so a natural close can run straight into a long
        # answer. Only a forced close asks the engine to save a partial round.
        keep = ctypes.c_int() if budgeted and hasattr(self.L, "qz_submit_with_cut") else None

        def cb(_user, toks, n):
            if every > 0:
                PROGRESS.add(lg, n, every)
            else:
                lg["n"] += n
            live_note(live_key, n)
            for i in range(n):
                t = toks[i]
                if want_ids or record is not None:
                    state["ids"].append(t)
                piece_s = dec.decode(self.piece(t, special))
                # In a constrained Qwen turn the grammar switches to JSON at
                # the first real close, even if reasoning ends in a backtick.
                if schema and think_open and piece_s == m + "</think>":
                    piece_s = self.dialect.budget_mark + "</think>"
                state["text"] += piece_s
                if stop_strings:
                    cut = min((state["text"].find(s) for s in stop_strings if s in state["text"]), default=-1)
                    if cut >= 0:
                        state["text"] = state["text"][:cut]
                        state["stopped"] = "stop"
                        flush(True)
                        return False
                if budgeted:
                    if piece_s.startswith(m):
                        if schema and self.dialect.schema_message[0]:
                            state["in_think"] = piece_s == m + self.dialect.schema_tags[0]
                        else:
                            state["in_think"] = bool(self.dialect.left_thinking(state["text"], think_open, complete=False))
                    elif state["in_think"]:
                        state["think_toks"] += 1
                    if state["in_think"] and state["think_toks"] >= think_budget:
                        state["stopped"] = "think_budget"
                        flush(True)
                        if keep is not None and not state["gone"]:
                            keep.value = i + 1
                        return False
            flush(False)
            return not state["gone"]

        arr = (ctypes.c_int32 * len(prompt))(*prompt)
        eog = [] if ignore_eos else self.eog
        stops = (ctypes.c_int32 * max(len(eog), 1))(*eog)
        ids = (ctypes.c_int * max(len(images), 1))(*[i[0] for i in images])
        st = QzStats()
        # the watcher aborts its own request id: the list fills right after submit, and
        # a disconnect seen before that is checked right after (a disconnect in between
        # is caught by one of the two)
        rid = rid_box
        w = watch or ClientWatch(None, None)
        w.abort = lambda: rid and self.L.qz_abort_id(self.ctx, rid[0])
        with w, PROGRESS.held(lg), live:   # stopped and joined before this returns
            req = QzReqC()
            req.prompt, req.n_prompt = arr, len(prompt)
            req.images, req.n_images = ids, len(images)
            req.max_new = max_new
            req.stop, req.n_stop = stops, len(eog)
            req.smp = ctypes.pointer(sampling) if sampling is not None else None
            req.owner = session.encode("utf-8", "replace") if session else None
            req.cb = EMIT_CB(cb)   # held by req until qz_wait returns: the engine calls it
            req.user = None
            if schema is not None:
                reqid = self.L.qz_submit_schema(self.ctx, ctypes.byref(req), *schema,
                                                 ctypes.byref(keep) if keep is not None else None)
            elif keep is None:
                reqid = self.L.qz_submit(self.ctx, ctypes.byref(req))
            else:
                reqid = self.L.qz_submit_with_cut(self.ctx, ctypes.byref(req), ctypes.byref(keep))
            rid.append(reqid)
            if reqid > 0:
                if w.gone:            # the client left before the id existed
                    self.L.qz_abort_id(self.ctx, reqid)
                rc = self.L.qz_wait(self.ctx, reqid, ctypes.byref(st))
            else:
                rc, st.stop = -1, -1
        state["text"] += dec.decode(b"", final=True)
        flush(True)
        if record is not None and rc == 0 and not images:
            self.reuse_put(record, prompt, state["ids"])
        if rc != 0:
            finish = "error"
        elif state["gone"]:
            finish = "stop"
        elif state["stopped"] == "think_budget":
            finish = "think_budget"
        elif state["stopped"]:
            finish = "stop_string" if schema else "stop"
        elif st.stop in (1, 3):
            finish = "stop"
        else:
            finish = "length"
        return state["text"], state["ids"], st, finish

    def answer(self, prompt, max_new, on_text, *args, think_open=False, want_ids=False, special=False, record=None,
               think_budget=None, **kw):
        """generate for a chat turn. Closes thinking and continues once if the model ends
        inside its thinking or reaches think_budget. Reuse the cached prefix when
        available. Counts and times cover both parts."""
        def answer_options():
            schema = kw.get("schema")
            if not schema:
                return kw
            compiled, flags = schema
            return dict(kw, schema=(compiled, flags & ~(SCHEMA_THINK | SCHEMA_IN_THINK)))
        if think_budget == 0:
            close = self.dialect.left_thinking("", think_open, complete=False)
            if close:
                close_ids = self.tokenize(close, special=True)
                left = max_new - len(close_ids)
                if left < 1:
                    st = QzStats()
                    st.n_prompt = len(prompt)
                    return "", [], st, "length"
                tag = self.dialect.mark + close
                if on_text(tag) is False:
                    st = QzStats()
                    st.n_prompt, st.stop = len(prompt), 2
                    return "", [], st, "stop"
                more, ids2, st2, finish = self.generate(list(prompt) + close_ids, left, on_text, *args, want_ids=True,
                                                        special=special, think_budget=None, think_open=False, **answer_options())
                st2.n_prompt = len(prompt)
                st2.n_cached = min(st2.n_cached, len(prompt))
                st2.n_gen = len(close_ids) + st2.n_gen
                if record is not None and finish != "error":
                    self.reuse_put(record, prompt, close_ids + ids2)
                return tag + more, close_ids + ids2, st2, finish
        text, ids, st, finish = self.generate(prompt, max_new, on_text, *args, want_ids=True, special=special,
                                              record=record, think_budget=think_budget, think_open=think_open, **kw)
        if finish == "think_budget":
            # Older libraries may count the entire last MTP round.
            st.n_gen = len(ids)
        watch = kw.get("watch")
        if watch is not None and watch.gone:
            if finish == "think_budget":
                finish = "stop"
            return text, ids, st, finish
        hit_budget = finish == "think_budget"
        close = (self.dialect.left_thinking(text, think_open, complete=not hit_budget)
                 if (hit_budget or (st.stop == 1 and finish == "stop")) else None)
        # Inkling closes the reasoning message and starts a fresh text block.
        header, kind = self.dialect.schema_message
        if hit_budget and kw.get("schema") and header:
            close = self.dialect.schema_tags[1] + header + kind
        close_ids = self.tokenize(close, special=True) if close else []
        left = max_new - len(ids) - len(close_ids)
        if not close or left < 1:
            if hit_budget:
                st.stop = 0
                finish = "length"
            return text, ids, st, finish
        if hit_budget:
            log("#%d hit thinking budget after %d tokens: closed it to get the answer" % (st.req_id, len(ids)))
        else:
            log("#%d ended inside its thinking after %d tokens: closed it to get the answer" % (st.req_id, len(ids)))
        tag = (self.dialect.budget_mark if hit_budget else self.dialect.mark) + close
        if hit_budget and kw.get("schema") and header:
            tag = "".join(self.dialect.mark + t for t in (self.dialect.schema_tags[1], header, kind))
        if on_text(tag) is False:
            if hit_budget:
                st.stop = 2
                finish = "stop"
            return text, ids, st, finish
        ids = ids + close_ids
        more, ids2, st2, finish = self.generate(list(prompt) + ids, left, on_text, *args, want_ids=True,
                                                special=special, think_budget=None, think_open=False, **answer_options())
        for f in ("prefill_ms", "decode_ms", "prefill_cycles", "decode_cycles", "decode_tok", "wide_cycles"):
            setattr(st2, f, getattr(st, f) + getattr(st2, f))
        st2.n_prompt, st2.n_cached, st2.n_gen = st.n_prompt, st.n_cached, len(ids) + st2.n_gen
        if record is not None and finish != "error":
            self.reuse_put(record, prompt, ids + ids2)
        return text + tag + more, ids + ids2, st2, finish

    def sched_stats(self):
        """The engine's queue: (queued, running) from qz_sched_stats — the scheduler's
        own count under its lock. It takes the scheduler's mutex only, never the engine
        thread, so a monitor poll never queues behind a generate. (None, None) when the
        library predates the accessor (the /stats rule: null, not a guess)."""
        if not getattr(self, "stats_accessor", False):
            return None, None
        q, r = ctypes.c_int(0), ctypes.c_int(0)
        if self.L.qz_sched_stats(self.ctx, ctypes.byref(q), ctypes.byref(r)) != 0:
            return None, None
        return q.value, r.value

    def kv_stats(self):
        """Real KV residency: (resident_tokens, total_ctx_tokens) from qz_kv_stats —
        the KV rows the engine physically holds right now (page pool: the live table,
        the batch slots and the VRAM-parked entries, each physical page once; pool off:
        the arena's committed rows). Reads atomic counters, no engine contact beyond
        them. (None, None) when the library predates the accessor."""
        if not getattr(self, "stats_accessor", False):
            return None, None
        res, tot = ctypes.c_int(0), ctypes.c_int(0)
        if self.L.qz_kv_stats(self.ctx, ctypes.byref(res), ctypes.byref(tot)) != 0:
            return None, None
        return res.value, tot.value


# QZ_TRACE=<dir>: one JSON file per request, with flags for answers that look cut
# short. Read them with quartz/server/quartz_trace.py.
TRACE = env_str("QZ_TRACE")
# QZ_PROMPT_REUSE=0: chat prompts always re-tokenized whole (Engine.tokenize_chat_reuse)
REUSE_ON = env_int("QZ_PROMPT_REUSE", 1) != 0
ENGINE_STOP = {0: "max_new/arena", 1: "eog", 2: "abort", 3: "client gone", -1: "error"}
ENGINE_ERROR = {"error": {"message": "the engine failed during generation (see the server log)",
                          "type": "server_error", "code": 500}}


# The monitor's numbers: one JSON answer on GET /stats, from sysfs, /proc
# and the server's own counters. Nothing here asks the engine — reading a monitor must never
# touch a generating model, so it can never be the reason a measurement run pauses. The two
# roots are module globals because the smoke test points them at a fake tree: the reader is
# judged on its shape, not on one machine's hardware.
DRM_ROOT = "/sys/class/drm"
PROC_ROOT = "/proc"

STATS = {"mu": threading.Lock(), "in_flight": 0, "last": None,
         "totals": {"requests": 0, "prompt_tokens": 0, "gen_tokens": 0, "prefill_s": 0.0,
                    "decode_s": 0.0, "cache_hit_tokens": 0, "aborted": 0, "errors": 0}}


def num(text, scale=1.0, cast=float):
    """A sysfs number as a number, or None. Absent, unreadable and a kernel's 'auto' all
    become None: a monitor that prints a guess is worse than one that prints nothing."""
    if text is None:
        return None
    try:
        return cast(round(int(text) * scale, 2))
    except ValueError:
        return None


def read_file(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def power_numbers(dev, hwmon_dir, units):
    """The power cap and the draw, from the path this kernel offers.

    Measured on a gfx906 box with two MI50: only `…/device/hwmon/hwmonN/power1_cap` exists — no
    `device/power_cap`, no rocm-smi, no amd-smi — and the machine's watchdog script names the
    same precedence. The cap is a soft target: at a 100 W cap, `power1_input` measures 158 W
    in a spike, so both numbers are reported and neither stands for the other."""
    bases = [os.path.join(hwmon_dir, u) for u in units] + [dev]
    for base in bases:
        for cap_name, input_name in (("power1_cap", "power1_input"), ("power_cap", "power_average")):
            cap = num(read_file(os.path.join(base, cap_name)), 1e-6)
            if cap is not None:
                return cap, num(read_file(os.path.join(base, input_name)), 1e-6)
    return None, None


def gpu_cards():
    """One entry per AMD card: busy, VRAM, temperature, power cap, all from sysfs, read-only.

    The label decides which temperature is the reported one: an edge sensor runs tens of
    degrees below the junction sensor, and a machine's watchdog marks are junction numbers,
    so junction wins; with no junction label, the highest reading, named. Every reading stays
    in `temps`, because which sensor exists at all depends on the boot on this hardware.

    Cards are counted by the **resolved** device path: the render nodes (`renderD128`, …) carry
    a `device` symlink to the same card, so a reader that walks names counts every card twice —
    measured on such a box, four entries for two MI50. Walking sorted names keeps the `cardN` name."""
    out, seen = [], set()
    try:
        names = sorted(os.listdir(DRM_ROOT))
    except OSError:
        return out
    for name in names:
        dev = os.path.join(DRM_ROOT, name, "device")
        if not os.path.isdir(dev):
            continue
        real = os.path.realpath(dev)
        if real in seen:
            continue
        seen.add(real)
        temps, units = [], []
        hwmon = os.path.join(dev, "hwmon")
        try:
            units = sorted(os.listdir(hwmon))
        except OSError:
            pass
        for unit in units:
            base = os.path.join(hwmon, unit)
            if not os.path.isdir(base):
                continue
            for entry in sorted(os.listdir(base)):
                if not entry.startswith("temp") or not entry.endswith("_input"):
                    continue
                value = num(read_file(os.path.join(base, entry)), 0.001)
                label = read_file(os.path.join(base, entry[:-6] + "_label")) or entry
                if value is not None:
                    temps.append((label, value))
        pick = next((t for t in temps if t[0].lower() in ("junction", "hotspot")), None)
        if pick is None and temps:
            pick = max(temps, key=lambda t: t[1])
        cap, draw = power_numbers(dev, hwmon, units)
        out.append({"card": name,
                    "busy_pct": num(read_file(os.path.join(dev, "gpu_busy_percent"))),
                    "vram_used_mib": num(read_file(os.path.join(dev, "mem_info_vram_used")), 1 / 1048576.0, int),
                    "vram_total_mib": num(read_file(os.path.join(dev, "mem_info_vram_total")), 1 / 1048576.0, int),
                    "temp_c": pick[1] if pick else None,
                    "temp_label": pick[0] if pick else None,
                    "temps": [{"label": l, "c": v} for l, v in temps],
                    "power_cap_w": cap, "power_input_w": draw})
    return out


def host_numbers():
    """MemAvailable, and this process's resident, locked and pinned memory.

    Three fields, because the machine we measured says they are not interchangeable. The
    model's host footprint is **VmRSS**: 22,23 GB for a 35B MoE. `VmLck` and `VmPin` are 0
    there — quartz maps the weights as ordinary file-backed pages, the container's cgroup
    confirms it (`file 22,86 GB`, `unevictable 0`), so the model is page cache, not locked
    memory. That matters beyond the monitor: an `ulimit memlock` and a "90 % pinned" check are
    not the binding constraint on this line, and dropping caches between measurement runs
    evicts these pages, so a cold run pays the re-read. The two lock counters stay in the
    answer because they are the honest counters of locking, and 0 is the truth here."""
    mem = {}
    for line in (read_file(os.path.join(PROC_ROOT, "meminfo")) or "").splitlines():
        key, _, rest = line.partition(":")
        fields = rest.split()
        if fields:
            mem[key.strip()] = num(fields[0], 1 / 1048576.0)
    rss = locked = pinned = None
    for line in (read_file(os.path.join(PROC_ROOT, "self", "status")) or "").splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        value = num(fields[1], 1 / 1048576.0)
        if line.startswith("VmRSS:"):
            rss = value
        elif line.startswith("VmLck:"):
            locked = value
        elif line.startswith("VmPin:"):
            pinned = value
    return {"mem_total_gb": mem.get("MemTotal"), "mem_available_gb": mem.get("MemAvailable"),
            "rss_gb": rss, "locked_gb": locked, "pinned_gb": pinned}


CPU = {"mu": threading.Lock(), "prev": None}


def cpu_numbers():
    """Core count, load average, and the share of CPU time spent on work.

    `pct` is a **delta** between two reads of `/proc/stat`: the counter is cumulative since
    boot, so one read answers nothing and the first read returns null. A monitor polls, so from
    the second poll on it has a number; a one-shot `curl` does not, and null is the honest
    answer there. `idle + iowait` is the idle side. The guest fields are counted inside user
    time by the kernel's own accounting, so they are not added a second time — adding them
    pushes the share above 100 % on a virtualised host.

    The load average is reported next to it because they answer different questions: `pct` is
    this host's CPU time over the poll interval, `load1` counts runnable tasks (a queue,
    including tasks waiting on CPU), and on a box with a 100 W GPU cap the two diverge widely.
    """
    out = {"count": os.cpu_count(), "load1": None, "load5": None, "load15": None, "pct": None}
    try:
        out["load1"], out["load5"], out["load15"] = [round(v, 2) for v in os.getloadavg()]
    except (OSError, AttributeError, ValueError):
        pass                                   # no getloadavg here: null, not 0
    fields = (read_file(os.path.join(PROC_ROOT, "stat")) or "").split("\n", 1)[0].split()
    if fields and fields[0] == "cpu":
        nums = [v for v in (num(f) for f in fields[1:9]) if v is not None]
        if len(nums) >= 5:
            idle = nums[3] + nums[4]
            total = sum(nums)
            with CPU["mu"]:
                prev, CPU["prev"] = CPU["prev"], (total, idle)
            if prev is not None and total > prev[0] and idle >= prev[1]:
                span = total - prev[0]
                out["pct"] = round(100.0 * (span - (idle - prev[1])) / span, 1)
    return out


def uptime_s():
    """Seconds since this process started: /proc/self/stat's start field against /proc/uptime.
    A model load takes minutes, so 'since the server started' is what a monitor reader wants."""
    stat, up = read_file(os.path.join(PROC_ROOT, "self", "stat")), read_file(os.path.join(PROC_ROOT, "uptime"))
    if not stat or not up:
        return None
    try:
        fields = stat.rsplit(") ", 1)[1].split()          # the comm field can hold spaces
        start = int(fields[19]) / os.sysconf("SC_CLK_TCK")
        return round(float(up.split()[0]) - start, 1)
    except (IndexError, ValueError, OSError):
        return None


class gen_slot:
    """Counts the requests the engine is generating for, around the generate call. The answer
    to 'may I start a measurement run now' is this number, so it belongs in the stats."""

    def __enter__(self):
        with STATS["mu"]:
            STATS["in_flight"] += 1
        return self

    def __exit__(self, *exc):
        with STATS["mu"]:
            STATS["in_flight"] -= 1


LIVE = {"mu": threading.Lock(), "by": {}}
LIVE_GAP = 1.0        # s without a note: this stream stopped calling back


def live_open(key, prompt_n=0):
    """Opens one live row. `prompt_n` is the request's prompt length, kept because a context
    window is its prompt rows plus its emitted rows, and both are counted on this side."""
    with LIVE["mu"]:
        LIVE["by"][key] = {"n": 0, "n0": None, "t0": None, "t1": None, "p": prompt_n}


def live_note(key, n):
    """One emit batch of one request. The first callback of a request is its prefill's token
    and is kept out of the rate — Progress' own rule, kept here so the two agree."""
    now = time.time()
    with LIVE["mu"]:
        row = LIVE["by"].get(key)
        if row is None:
            return
        row["n"] += n
        if row["n0"] is None:
            row["n0"], row["t0"] = n, now
        row["t1"] = now


def live_close(key):
    with LIVE["mu"]:
        LIVE["by"].pop(key, None)


class live_slot:
    """Opens and closes one live row around a generate call, in the shape Progress.held uses:
    it closes on an exception too, so a finished request leaves no phantom stream."""

    def __init__(self, key, prompt_n=0):
        self.key = key
        self.prompt_n = prompt_n

    def __enter__(self):
        live_open(self.key, self.prompt_n)
        return self

    def __exit__(self, *exc):
        live_close(self.key)


def live_numbers():
    """What is decoding now.

    These counters are fed from the emit callback, not from `Progress`: Progress is the
    --progress printer and is fed only when that is on, and on the box this was measured on it is
    off — measured there:
    a full run showed `streams 1, decode_tps 0`. A monitor built on Progress alone would watch
    an idling engine. `progress_streams` is reported beside the live rows, so what the printer
    sees stays visible. A prefill is in no decode window, so `prefill_tps` and
    `tokens_per_round` come from the last finished request and are named for what they are."""
    now = time.time()
    rows = []
    with LIVE["mu"]:
        streams = len(LIVE["by"])
        for x in LIVE["by"].values():
            if x["n0"] is not None and x["t0"] and x["t1"] and x["t1"] > x["t0"] and now - x["t1"] <= LIVE_GAP:
                rows.append({"n": x["n"], "tok_s": round((x["n"] - x["n0"]) / (x["t1"] - x["t0"]), 1)})
    with PROGRESS.mu:
        progress_streams = len(PROGRESS.live)
    return {"streams": streams, "decoding": len(rows),
            "decode_tps": round(sum(r["tok_s"] for r in rows), 1),
            "per_stream": rows, "progress_streams": progress_streams}


def ctx_numbers(ceiling, kv=None):
    """How full the context window is: rows in use, and their share of the model's ceiling.

    A request's window is its prompt rows plus the rows it has emitted — what the engine
    carries while it generates — and both numbers are already counted here, so the answer
    needs no engine call and never touches a generating model.

    While requests run, `source` is `live` and `used` is summed over the streams the engine
    holds. With nothing in flight, the window of the **last finished request** is reported and
    named for what it is: a finished request's rows move to state the Python side cannot see
    (the parked sequences, the page table), so a true residency number wants a scheduler
    accessor and is not invented here. The `last` block's `prompt_n` is the llama-server
    convention — rows **processed**, the prefix cache's rows subtracted — so `cache_n` is added
    back: a cached row occupies the window exactly like a freshly prefilled one, and a session
    with a long cached prefix would otherwise read 10.000 rows too empty. No ceiling, and no
    request yet, answer null — the same rule as `queued`.

    The engine's real KV residency rides along as `kv_resident` / `kv_pct` (the
    qz_kv_stats answer, Engine.kv_stats): the KV rows the engine physically holds right
    now — the page pool's occupancy, the window's rows mapped ahead of the decode and
    the sequences parked in VRAM included. It complements `used`, it does not replace
    it: `used` is the running conversations' rows, `kv_resident` the arena's fill.
    null when the library predates the accessor — the same rule as `queued`."""
    with LIVE["mu"]:
        rows = [{"prompt_n": x["p"], "gen_n": x["n"], "tokens": x["p"] + x["n"]}
                for x in LIVE["by"].values()]
    if rows:
        used, source = sum(r["tokens"] for r in rows), "live"
    else:
        with STATS["mu"]:
            last = STATS["last"]
        if last and last.get("prompt_n") is not None:
            used = last["prompt_n"] + (last.get("cache_n") or 0) + (last.get("predicted_n") or 0)
            source = "last"
        else:
            used, source = None, None
    kv_res = kv[0] if kv and kv[0] is not None else None
    kv_tot = kv[1] if kv and kv[1] else None
    return {"used": used, "source": source, "streams": rows,
            "max_ctx": ceiling,
            "pct": round(100.0 * used / ceiling, 2) if used is not None and ceiling else None,
            "kv_resident": kv_res,
            "kv_pct": round(100.0 * kv_res / kv_tot, 2) if kv_res is not None and kv_tot else None}


def trace_files(limit=5):
    """The newest trace names: which run produced them, and when, from what it left behind."""
    if not TRACE:
        return []
    try:
        entries = [(os.path.getmtime(os.path.join(TRACE, f)), f) for f in os.listdir(TRACE)]
    except OSError:
        return []
    return [f for _, f in sorted(entries, reverse=True)[:limit]]


def stats_json():
    """GET /stats: the model, the run label, what is in flight, what is decoding, the last request,
    the totals, the cards, the host. Every value is derivable without the engine's C API.
    `queued` and `live.running` are the engine's scheduler depth via qz_sched_stats, and
    `ctx.kv_resident` its real KV residency via qz_kv_stats — the numbers the Python side
    could not see before those accessors; they answer null only when the loaded library
    predates them, never as a guess. `ctx` is the context window's fill, from the counters
    the server already keeps (see ctx_numbers). The key is reported as present or absent,
    never as its value."""
    eng = getattr(Handler, "eng", None)
    model = None
    if eng is not None:
        model = {"id": Handler.model_id,
                 "arch": getattr(eng, "arch", None),
                 "name": eng.info.name.decode(errors="replace") if getattr(eng, "info", None) else None,
                 "max_ctx": getattr(eng, "max_ctx", None),
                 # `vision` is the live state: main() attaches the projector after the model
                 # info was read, so the info snapshot taken at load says false for a server
                 # that serves pictures. The attach flag decides; the model's own rail stays
                 # as the fallback for an arch that carries its encoder at load.
                 "vision": bool(getattr(eng, "vision", False)
                                or (getattr(eng, "info", None) and eng.info.vision)),
                 "dspine": bool(getattr(eng, "info", None) and eng.info.dspine)}
    live = live_numbers()
    queued, running, kv = None, None, None
    if eng is not None:
        queued, running = eng.sched_stats()
        kv = eng.kv_stats()
        if running is not None:
            live["running"] = running
    with STATS["mu"]:
        in_flight, last, totals = STATS["in_flight"], STATS["last"], dict(STATS["totals"])
    if last:
        if last.get("prompt_ms"):
            live["prefill_tps"] = round(1000.0 * last["prompt_n"] / last["prompt_ms"], 1)
        live["tokens_per_round"] = last.get("tokens_per_cycle")
    ceiling = getattr(eng, "max_ctx", None) if eng is not None else None
    return {"model": model,
            "run": env_str("QZ_RUN") or (os.path.basename(TRACE) if TRACE else None),
            "trace_dir": TRACE, "trace_files": trace_files(),
            "in_flight": in_flight, "queued": queued,
            "live": live, "ctx": ctx_numbers(ceiling, kv),
            "last": last, "totals": totals,
            "gpu": gpu_cards(), "host": host_numbers(), "cpu": cpu_numbers(),
            "uptime_s": uptime_s(), "pid": os.getpid(),
            "lib": os.path.basename(Handler.args.lib) if getattr(Handler, "args", None) else None,
            "key": {"set": Handler.key is not None}}


class Progress:
    """--progress lines. Every N s of decoding, one line per window: the old per-request
    line when one stream decoded, else, when the streams' rounds interleaved (a batch
    slice: each round emits for every stream), one line with their sum and each stream's
    id, count, tok/s and tokens per round. A pause in the callbacks (a prefill, a slice
    change, a switch catch-up) restarts the window, so only decode time is in a rate. A
    request's first callback is its prefill's token and is in no window."""
    GAP = 0.3   # s without a callback: decode paused

    def __init__(self):
        self.mu = threading.Lock()
        self.live = []
        self.last = None       # window start
        self.prev_t = None     # the last callback, any stream
        self.prev = None
        self.sw = 0            # stream changes between consecutive callbacks

    def join(self, rid):
        return {"rid": rid, "n": 0, "wn": 0, "wr": 0, "wn0": 0, "t0": None, "t1": None, "started": False}

    def held(self, lg):
        prog = self

        class _Held:
            def __enter__(self):
                with prog.mu:
                    prog.live.append(lg)

            def __exit__(self, *a):
                with prog.mu:
                    prog.live.remove(lg)
                    if prog.prev is lg:
                        prog.prev = None
        return _Held()

    def _reset(self, now):
        for x in self.live:
            x["wn"] = x["wr"] = x["wn0"] = 0
            x["t0"] = x["t1"] = None
        self.last, self.sw = now, 0

    def add(self, lg, n, every):
        now = time.time()
        with self.mu:
            lg["n"] += n
            gap = self.prev_t is None or now - self.prev_t > self.GAP
            self.prev_t = now
            if not lg["started"]:          # the prefill's token
                lg["started"] = True
                self._reset(now)
                self.prev = None
                return
            # a pause, or a stream joining a running window (the next batch slice
            # started right after the last): a new window
            if gap or (lg["t0"] is None and now - self.last > self.GAP):
                self._reset(now)
            if self.prev is not None and self.prev is not lg:
                self.sw += 1
            self.prev = lg
            if lg["t0"] is None:
                lg["t0"], lg["wn0"] = now, n
            lg["wn"] += n
            lg["wr"] += 1
            lg["t1"] = now
            dt = now - self.last
            if dt < every:
                return
            # the streams still decoding (one that left the batch stops calling back),
            # each over its own span: its first callback's tokens are before the span
            act = [x for x in self.live if x["wr"] >= 2 and now - x["t1"] <= self.GAP and x["t1"] > x["t0"]]
            rate = {id(x): (x["wn"] - x["wn0"]) / (x["t1"] - x["t0"]) for x in act}
            rounds = sum(x["wr"] for x in act)
            if len(act) > 1 and self.sw * 2 >= rounds:
                per = " | ".join("#%s %d tok %.1f t/s %.2f/rnd" % (x["rid"][0] if x["rid"] else "?", x["n"],
                                                                  rate[id(x)], x["wn"] / x["wr"]) for x in act)
                log("decode batch S=%d %.1f t/s | %s" % (len(act), sum(rate.values()), per))
            else:   # one stream, or solo slices taking turns
                for x in act:
                    log("decode #%s %d tok %.1f t/s %.2f/rnd" % (x["rid"][0] if x["rid"] else "?",
                                                                x["n"], rate[id(x)], x["wn"] / x["wr"]))
            self._reset(now)


PROGRESS = Progress()


KFD_NODES = "/sys/class/kfd/kfd/topology/nodes"


def kfd_arches():
    """gfx name per GPU node, in HIP order, or None when the KFD topology cannot be
    read. HIP numbers the GPU nodes in node order and skips the CPU node."""
    try:
        nodes = sorted(int(d) for d in os.listdir(KFD_NODES) if d.isdigit())
    except OSError:
        return None
    arches = []
    for nd in nodes:
        try:
            text = open(os.path.join(KFD_NODES, str(nd), "properties")).read()
        except OSError:
            continue
        props = dict(line.split()[:2] for line in text.splitlines() if len(line.split()) == 2)
        if int(props.get("simd_count", "0") or 0) == 0:
            continue                                   # CPU node
        ver = int(props.get("gfx_target_version", "0") or 0)
        arches.append("gfx%d%d%d" % (ver // 10000, ver // 100 % 100, ver % 100))
    return arches


def select_devices():
    """Keep only the gfx906 cards in the visible set, before HIP initializes.

    The runtime binds kernel images to the first visible device, so a card of
    another architecture in front of the MI50s fails every launch, even when the
    work runs on an MI50. It happens here because the variable is read once, at
    the first HIP call, and the engine cannot change it from inside."""
    if os.environ.get("ROCR_VISIBLE_DEVICES") and not os.environ.get("HIP_VISIBLE_DEVICES"):
        return                                         # filtered below HIP: leave it alone
    arches = kfd_arches()
    if not arches:
        return                                         # no topology to read: the engine validates
    allowed = list(range(len(arches)))
    want = os.environ.get("HIP_VISIBLE_DEVICES")
    if want:
        try:
            listed = [int(v) for v in want.split(",")]
        except ValueError:
            return                                     # UUIDs and the like: leave it alone
        allowed = [i for i in allowed if i in listed]
    keep = [i for i in allowed if arches[i] == "gfx906"]
    if not keep:
        return                                         # nothing to keep: the engine reports why
    os.environ["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in keep)
    if len(keep) < len(arches):
        log("devices: %d of %d are gfx906, using HIP %s (%s)" % (
            len(keep), len(arches), ",".join(str(i) for i in keep), " ".join(arches)))


def log(msg):
    sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), msg))
    sys.stderr.flush()


# The engine names the link it runs on in one line as it starts: peer access, or pinned
# host memory when the cards have no peer pair. The start-up summary repeats it.
LINK_LINES = (("quartz: peer link ok:", "p2p"),
              ("quartz: link host (no P2P):", "host (no P2P)"))
PEER_HANG = ("quartz: peer check:", "did not finish")   # the engine giving up on the peer link
READY_HANG = b"h"        # what the child says when its peer check hung: a second start may work


class StartUp:
    """What the engine says about the link while it starts.

    libquartz writes those lines from C, so this process only reads them as bytes:
    watch_start() puts a pipe in front of stderr for the start. A peer check that hangs is
    kept apart from the rest because it is the one start-up failure a second process can
    survive: the stuck kernel dies with this one."""

    def __init__(self):
        self.link = None        # "p2p" or "host (no P2P)", as the engine reported it
        self.hang = False       # the peer check gave up: its kernel may still be stuck

    def feed(self, line):
        for head, mode in LINK_LINES:
            if line.startswith(head):
                self.link = mode
        if all(s in line for s in PEER_HANG):
            self.hang = True


def watch_start(seen):
    """Read this process's stderr from here on and give every line to `seen`.

    Nothing is held back: each line is written through as it arrives, so the log looks
    the same as without this. Returns the function that puts the real stderr back."""
    real = os.dup(2)
    rd, wr = os.pipe()
    os.dup2(wr, 2)
    os.close(wr)

    def pump():
        buf = b""
        while True:
            chunk = os.read(rd, 65536)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                os.write(real, line + b"\n")
                seen.feed(line.decode("utf-8", "replace"))
        if buf:                                  # a last line that ends without a newline
            os.write(real, buf)
            seen.feed(buf.decode("utf-8", "replace"))
    th = threading.Thread(target=pump, daemon=True)
    th.start()

    def stop():
        sys.stderr.flush()                       # Python's own buffer, then no writer is left
        os.dup2(real, 2)
        th.join()                                # reads what is left in the pipe, then EOF
        os.close(real)
    return stop


def tell_supervisor(byte):
    """One byte on the pipe the supervisor waits with: `1` ready, `h` the peer check hung.
    Nothing at all when the supervisor did not start this process (QZ_START_RETRIES=0)."""
    fd = os.environ.get("QZ_CHILD_READY_FD")
    if not fd:
        return
    try:
        os.write(int(fd), byte)
        os.close(int(fd))
    except OSError:
        pass


_ESC = "\ue000"
_SPECIAL_RE = re.compile(r"(<\|[^<>|\s]+\|>)")


_TAG_ESC = "\ue001"
_TAG_ESC_RE = re.compile(_TAG_ESC + "(" + _TAG_ESC + ")?")


def escape_specials(x, tags=()):
    """Keep control spellings in message and tool strings as ordinary text."""
    if isinstance(x, str):
        x = x.replace("<|", _ESC)
        if tags:
            x = x.replace(_TAG_ESC, _TAG_ESC * 2)
            for tag in tags:
                # Break the spelling without losing the opening '<' or '['.
                x = x.replace(tag, tag[0] + _TAG_ESC + tag[1:])
        return x
    if isinstance(x, list):
        return [escape_specials(v, tags) for v in x]
    if isinstance(x, dict):
        return {(escape_specials(k, tags) if tags else k): escape_specials(v, tags) for k, v in x.items()}
    return x


def unescape_specials(text, tags=()):
    text = text.replace(_ESC, "<|")
    return _TAG_ESC_RE.sub(lambda m: _TAG_ESC if m[1] else "", text) if tags else text


def normalize_messages(messages, *, keep_arguments=False):
    """Turn OpenAI chat messages into what the GGUF template expects: content None
    becomes "". Mistral v15 lines 96-102 preserve JSON argument strings verbatim.
    Other templates expect objects."""
    out = []
    for m in messages or []:
        m = dict(m)
        if m.get("content") is None:
            m["content"] = ""
        if m.get("role") == "developer":
            m["role"] = "system"
        if m.get("tool_calls") and not keep_arguments:
            calls = []
            for tc in m["tool_calls"]:
                tc = dict(tc)
                f = dict(tc.get("function") or {})
                a = f.get("arguments")
                if isinstance(a, str):
                    try:
                        a = json.loads(a) if a.strip() else {}
                    except ValueError:
                        a = {"arguments": a}
                    f["arguments"] = a if isinstance(a, dict) else {"arguments": a}
                tc["function"] = f
                calls.append(tc)
            m["tool_calls"] = calls
        out.append(m)
    return out


def extract_images(messages):
    """The image parts' bytes, in prompt order (data: URLs only)."""
    blobs = []
    for m in messages or []:
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for part in c:
            if not isinstance(part, dict) or not (part.get("type") in ("image_url", "image") or "image_url" in part):
                continue
            u = part.get("image_url")
            u = u.get("url") if isinstance(u, dict) else (u or part.get("image"))
            if not isinstance(u, str) or not u.startswith("data:") or "," not in u:
                raise ValueError("images must be data: URLs (base64)")
            head, data = u.split(",", 1)
            try:
                blobs.append(base64.b64decode(data) if head.endswith(";base64")
                             else urllib.parse.unquote_to_bytes(data))
            except ValueError as e:
                raise ValueError("image %d: %s" % (len(blobs), e))
    return blobs


class BadRequest(Exception):
    """A request the server refuses: the HTTP code to send and the message for the client."""

    def __init__(self, msg, code=400):
        super().__init__(msg)
        self.code = code


def json_type(v):
    """A JSON value's kind, for an error message."""
    if isinstance(v, dict):
        return "an object"
    if isinstance(v, list):
        return "a list"
    if isinstance(v, str):
        return "a string"
    if isinstance(v, bool):
        return "a boolean"
    if isinstance(v, (int, float)):
        return "a number"
    return "null"


def req_num(req, key):
    """The request's value for `key` as a number, or None when it is absent or null. A
    bool, a string, NaN and inf are a 400 naming the field."""
    v = req.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise BadRequest("%s must be a number" % key)
    if v != v or v in (float("inf"), float("-inf")):
        raise BadRequest("%s must be a finite number" % key)
    return v


def req_int(req, key):
    """As req_num for an integer field: a float with a whole value is taken as one."""
    v = req_num(req, key)
    if v is None or isinstance(v, int):
        return v
    if v != int(v):
        raise BadRequest("%s must be an integer" % key)
    return int(v)


def effort_off(v):
    """Whether a reasoning_effort value means thinking off: the name none, or the number 0
    (the two render the template's level 0)."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return v == 0
    return isinstance(v, str) and v.strip().lower() == "none"


def model_id(eng):
    """The /v1/models id, quartz-<general.name>, the same rule for every architecture."""
    name = eng.info.name.decode(errors="replace") or eng.arch
    slug = re.sub(r"[^a-z0-9.]+", "-", name.lower()).strip("-")
    return "quartz-" + (slug or eng.arch)


def tool_finish(finish, calls):
    """The finish to report: tool_calls when the model ended on its own and calls came
    out, so an answer cut at max_new or failed keeps its length or error."""
    return "tool_calls" if calls and finish == "stop" else finish


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = SEND_TIMEOUT                 # a send that blocks this long raises: the client stopped reading
    eng = None
    args = None
    model_id = "quartz"
    key = None                               # the access key (api_key()); None: no token asked for
    sent_head = False                      # a response head is out: no second one
    # the previous prompt per session, for the `common` trace metric: bounded, the oldest
    # session drops first
    _last_prompts = {}
    _last_mu = threading.Lock()

    def _common(self, session, prompt):
        with Handler._last_mu:
            prev = Handler._last_prompts.get(session) or []
            common = 0
            for a, b in zip(prev, prompt):
                if a != b:
                    break
                common += 1
            Handler._last_prompts[session] = prompt
            while len(Handler._last_prompts) > 128:
                Handler._last_prompts.pop(next(iter(Handler._last_prompts)))
            return common

    def log_request(self, code="-", size="-"):     # only failed requests get an access line
        if isinstance(code, int) and code >= 400:
            log("http %s %s" % (code, self.requestline))

    def log_message(self, fmt, *a):
        log(fmt % a)

    def _json(self, code, obj, extra=()):
        if self.sent_head:                   # a stream is out: its head cannot be sent again
            self.close_connection = True
            return
        body = json.dumps(obj).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            for name, value in extra:        # a response head may carry more than the type
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.sent_head = True
            self.wfile.write(body)
        except OSError:                      # the client is gone: nothing left to tell it
            self.close_connection = True

    def _err(self, code, msg, extra=()):
        self._json(code, {"error": {"message": msg, "type": "invalid_request_error", "code": code}}, extra)

    def _file(self, code, body, ctype):
        """A body that is not JSON: the UI and its files. `no-store` because a browser must
        not hold an old UI against a server that has moved on; the UI is small enough to
        come back on every load, and a stale page on a shared machine is the worse price."""
        if self.sent_head:
            self.close_connection = True
            return
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.sent_head = True
            self.wfile.write(body)
        except OSError:                      # the client is gone: nothing left to tell it
            self.close_connection = True

    def _static(self, url_path):
        """Serve one file of the UI. A path that names nothing is a 404 with the server's own
        error shape, so the browser's console and our own fetch() read the same answer."""
        found = web_file(url_path)
        if found is None:
            return self._err(404, "not found")
        try:
            with open(found, "rb") as f:
                body = f.read()
        except OSError:                      # unreadable is a server fault, not a missing file
            log("static: %s: %s" % (found, traceback.format_exc()))
            return self._err(500, "the file could not be read")
        ctype = CONTENT_TYPES.get(os.path.splitext(found)[1].lower(), "application/octet-stream")
        self._file(200, body, ctype)

    # The paths a key is not asked for: liveness, which answers a status and the card count
    # and nothing of a session. A watchdog should reach it without a secret.
    _OPEN_PATHS = ("/health", "/v1/health")

    def _authorized(self):
        """The token check, in front of every endpoint. No key configured: every request
        passes, as it always did. A key is never compared with ==: that stops at the first
        difference, and a timing ladder over the network makes an oracle out of a guess."""
        if Handler.key is None:
            return True
        if urllib.parse.urlsplit(self.path).path in Handler._OPEN_PATHS:
            return True
        head = self.headers.get("Authorization") or ""
        name, _, rest = head.partition(" ")   # the scheme names the shape of the rest
        if name.lower() == "bearer":
            got = rest.strip()
        elif name.lower() == "basic":
            got = basic_password(rest.strip())
        else:
            got = self.headers.get("X-API-Key") or ""
        return hmac.compare_digest(got.strip(), Handler.key)

    def _unauthorized(self, body_unread):
        self._err(401, "a key is required: `Authorization: Bearer <key>`, `X-API-Key`, "
                      "or HTTP Basic with the key as the password",
                  [("WWW-Authenticate", 'Bearer realm="quartz"'),
                   ("WWW-Authenticate", 'Basic realm="quartz"')])
        if body_unread:                      # the body is still on the wire: no keep-alive
            self.close_connection = True

    def do_GET(self):
        self.sent_head = False               # one handler instance serves a kept-alive connection's requests
        if not self._authorized():
            return self._unauthorized(False)
        if self.path in ("/health", "/v1/health"):
            self._json(200, {"status": "ok", "cards": self.args.tp})
        elif self.path == "/stats":
            self._json(200, stats_json())        # the monitor's answer: no engine contact
        elif self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": self.model_id, "object": "model",
                                                         "owned_by": "quartz", "max_ctx": self.eng.max_ctx}]})
        elif urllib.parse.urlsplit(self.path).path in ("/", "/index.html") \
                or urllib.parse.urlsplit(self.path).path.startswith("/static/"):
            # The UI. Only these paths are new: the endpoints above keep matching the request
            # path exactly, query string included, as they always did.
            return self._static(self.path)
        else:
            self._err(404, "not found")

    def do_POST(self):
        self.sent_head = False               # as in do_GET: the response about to go out is this request's
        try:
            if not self._authorized():       # before the body: a denied request never reaches the engine
                return self._unauthorized(True)
            req = self._body()
            if self.path == "/v1/chat/completions":
                return self._complete(req, chat=True)
            if self.path == "/v1/completions":
                return self._complete(req, chat=False)
            self._err(404, "not found")
        except BadRequest as e:
            self._err(e.code, str(e))
        except Exception:                    # last resort: a 500, never a dropped connection
            log("error: %s\n%s" % (self.requestline, traceback.format_exc()))
            self._err(500, "the server could not handle the request (see its log)")

    def _body(self):
        """The request body as a JSON object. A framing error is answered without reading
        the body, and the connection closes: where the next request starts is unknown."""
        raw = self.headers.get("Content-Length")
        if raw is None:
            self.close_connection = True
            raise BadRequest("Content-Length is required on a POST")
        try:
            n = int(raw)
        except ValueError:
            self.close_connection = True
            raise BadRequest("Content-Length must be a number of bytes: %r" % raw)
        if n < 0:
            self.close_connection = True
            raise BadRequest("Content-Length must be 0 or more: %d" % n)
        if n > MAX_BODY:
            self.close_connection = True
            raise BadRequest("the body is %d bytes, over the %d byte limit" % (n, MAX_BODY), 413)
        try:
            data = self.rfile.read(n) if n else b""
        except OSError as e:                 # the read timed out, or the peer went away
            self.close_connection = True
            raise BadRequest("the body could not be read: %s" % e)
        if len(data) < n:
            self.close_connection = True
            raise BadRequest("the body ended after %d of %d bytes" % (len(data), n))
        if not data.strip():
            return {}
        try:
            req = json.loads(data)
        except ValueError as e:
            raise BadRequest("bad json: %s" % e)
        if not isinstance(req, dict):
            raise BadRequest("the body must be a JSON object, not %s" % json_type(req))
        return req

    def _sampling(self, req):
        """(QzSampling or None for greedy, error string or None, notes). The numbers were
        checked by _validate: a missing one takes the --temp / --top-k default."""
        if env_on("QZ_FORCE_GREEDY"):
            return None, None, []
        a = self.args
        temp = a.temp if req.get("temperature") is None else float(req["temperature"])
        top_k = a.top_k if req.get("top_k") is None else int(req["top_k"])
        top_p = a.top_p if req.get("top_p") is None else float(req["top_p"])
        min_p = a.min_p if req.get("min_p") is None else float(req["min_p"])
        seed = req.get("seed")
        notes = []
        for key, neutral in (("presence_penalty", 0), ("frequency_penalty", 0), ("repeat_penalty", 1),
                             ("typical_p", 1), ("dry_multiplier", 0), ("xtc_probability", 0)):
            v = req.get(key)
            if v is not None and v != neutral:
                notes.append("%s not applied" % key)
        for key in ("logit_bias", "grammar"):
            if req.get(key):
                notes.append("%s not applied" % key)
        if temp <= 0 or top_k == 1:
            return None, None, notes
        if not 1 <= top_k <= 64:
            return None, "top_k must be 1..64 with temperature > 0 (the engine keeps the top 64 logits per row)", notes
        s = QzSampling()
        s.temp, s.top_k, s.top_p, s.min_p, s.min_keep = temp, top_k, top_p, min_p, 0
        s.seed = (int(seed) & 0xFFFFFFFF) if seed is not None and int(seed) >= 0 else random.getrandbits(32)
        s.n_order = 4
        for i, o in enumerate((2, 3, 4, 7)):    # llama.cpp's default order: top-k, top-p, min-p, temperature
            s.order[i] = o
        return s, None, notes

    # API names and their mappings to the GGUF chat templates. Inkling also takes a number.
    _EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
    _EFFORT = {"none": "none", "minimal": "low", "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh",
               "max": "xhigh"}

    _QWEN4_EFFORT = {"off": "off", "none": "off", "minimal": "low", "low": "low",
                     "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}

    # Mistral v15 lines 2-7 and 37 have three levels and no off switch.
    _MISTRAL_EFFORT = {"off": "low", "none": "low", "minimal": "low", "low": "low",
                       "medium": "high", "high": "high", "xhigh": "max", "max": "max"}

    def _effort(self, v):
        """A reasoning_effort the loaded model takes, as the template wants it: one of the
        names above, or for Inkling a number in 0..0.99. Anything else is a 400 that lists
        what this model accepts."""
        names = {"qwen4exp": self._QWEN4_EFFORT, "nemochonk": self._MISTRAL_EFFORT}.get(self.eng.arch, self._EFFORTS)
        if isinstance(v, str) and v.strip().lower() in names:
            return v.strip().lower()
        if self.eng.arch == "inkling2_loop" and not isinstance(v, bool) and isinstance(v, (int, float)) and 0 <= v <= 0.99:
            return float(v)
        names = ", ".join(names)
        if self.eng.arch != "inkling2_loop":
            raise BadRequest("reasoning_effort must be one of %s" % names)
        raise BadRequest("reasoning_effort must be one of %s, or a number in 0..0.99" % names)

    def _validate(self, req, chat):
        """Refuse what the handler or a template would trip over, before anything is rendered
        or tokenized: a rejected request never reaches the engine."""
        if chat:
            msgs = req.get("messages")
            if msgs is None:
                raise BadRequest("messages is required")
            if not isinstance(msgs, list):
                raise BadRequest("messages must be a list, not %s" % json_type(msgs))
            if not msgs:
                raise BadRequest("messages must not be empty")
            for i, m in enumerate(msgs):
                if not isinstance(m, dict):
                    raise BadRequest("messages[%d] must be an object, not %s" % (i, json_type(m)))
                if not isinstance(m.get("role"), str):
                    raise BadRequest("messages[%d].role must be a string" % i)
            if req.get("tools") is not None and not isinstance(req.get("tools"), list):
                raise BadRequest("tools must be a list, not %s" % json_type(req.get("tools")))
            kw = req.get("chat_template_kwargs")
            if kw is not None and not isinstance(kw, dict):
                raise BadRequest("chat_template_kwargs must be an object, not %s" % json_type(kw))
            eff = req.get("reasoning_effort")
            if eff is None and isinstance(kw, dict):
                eff = kw.get("reasoning_effort")
            if eff is not None:
                self._effort(eff)
        else:
            self._prompt_ids(req.get("prompt", ""))
        stop = req.get("stop")
        if stop is not None and not (isinstance(stop, str) or (
                isinstance(stop, list) and all(isinstance(s, str) for s in stop))):
            raise BadRequest("stop must be a string or a list of strings")
        for key in ("max_tokens", "max_completion_tokens"):
            v = req_int(req, key)
            if v is not None and v < 1:
                raise BadRequest("%s must be at least 1" % key)
        for key in ("thinking_budget_tokens", "reasoning_budget"):
            v = req_int(req, key)
            if v is not None and v < -1:
                raise BadRequest("%s must be -1 or more" % key)
            if isinstance(req.get("chat_template_kwargs"), dict):
                kv = req_int(req["chat_template_kwargs"], key)
                if kv is not None and kv < -1:
                    raise BadRequest("chat_template_kwargs.%s must be -1 or more" % key)
        temp = req_num(req, "temperature")
        if temp is not None and temp < 0:
            raise BadRequest("temperature must be 0 or more")
        top_p = req_num(req, "top_p")
        if top_p is not None and not 0 < top_p <= 1:
            raise BadRequest("top_p must be over 0 and at most 1")
        min_p = req_num(req, "min_p")
        if min_p is not None and not 0 <= min_p <= 1:
            raise BadRequest("min_p must be between 0 and 1")
        top_k = req_int(req, "top_k")
        if top_k is not None and top_k < 0:
            raise BadRequest("top_k must be 0 or more")
        req_int(req, "seed")
        for key in ("presence_penalty", "frequency_penalty", "repeat_penalty", "typical_p",
                    "dry_multiplier", "xtc_probability"):
            req_num(req, key)

    def _prompt_ids(self, p):
        """A completions prompt: text, a list of strings (the first is used), or token ids,
        which must be integers in [0, vocab): the engine does not range-check them."""
        if isinstance(p, str):
            return
        if not isinstance(p, list):
            raise BadRequest("prompt must be a string or a list of token ids, not %s" % json_type(p))
        if p and isinstance(p[0], str):
            if not all(isinstance(x, str) for x in p):
                raise BadRequest("prompt must be a list of strings or a list of token ids")
            return
        for i, x in enumerate(p):
            if isinstance(x, bool) or not isinstance(x, int) or not 0 <= x < self.eng.info.n_vocab:
                raise BadRequest("prompt[%d] is not a token id in [0, %d): %r" % (i, self.eng.info.n_vocab, x))

    def _template_kwargs(self, req):
        """Translate the request's reasoning effort and thinking switch for the model's template."""
        kw = dict(req.get("chat_template_kwargs") or {})
        kw.pop("thinking_budget_tokens", None)
        kw.pop("reasoning_budget", None)
        if "reasoning_effort" not in kw:
            eff = self.args.reasoning_effort
            if req.get("reasoning_effort") is not None:
                eff = self._effort(req["reasoning_effort"])
                if self.eng.arch == "qwen35":
                    eff = self._EFFORT[eff]
            if eff is not None:
                kw["reasoning_effort"] = eff
        off = kw.get("enable_thinking") is False or effort_off(kw.get("reasoning_effort"))
        if self.eng.arch == "nemochonk":
            eff = kw.get("reasoning_effort")
            if eff is not None:
                kw["reasoning_effort"] = self._MISTRAL_EFFORT[self._effort(eff)]
            if off:
                kw["reasoning_effort"] = "low"
            return kw, False
        if self.eng.arch == "qwen4exp":
            eff = kw.get("reasoning_effort")
            if eff is not None:
                kw["reasoning_effort"] = self._QWEN4_EFFORT[self._effort(eff)]
            if off or kw.get("reasoning_effort") == "off":
                kw["reasoning_effort"] = "off"
                kw["enable_thinking"] = False
                return kw, True
            return kw, False
        if off and self.eng.arch == "qwen35":
            kw.pop("reasoning_effort", None)
            kw["enable_thinking"] = False
        elif off:
            kw["reasoning_effort"] = "none"
        return kw, off

    @staticmethod
    def _schema(req):
        """The JSON schema the answer must follow, or None for free text. response_format is
        OpenAI's (llama-server also takes a schema inside json_object); json_schema on its own
        is llama-server's field."""
        rf = req.get("response_format")
        schema, name = None, "response_format"
        if rf is not None:
            if not isinstance(rf, dict):
                raise BadRequest("response_format must be an object, not %s" % json_type(rf))
            kind = rf.get("type")
            if kind == "json_schema":
                name = "response_format.json_schema"
                spec = rf.get("json_schema")
                if not isinstance(spec, dict):
                    raise BadRequest("%s must be an object, not %s" % (name, json_type(spec)))
                name, schema = name + ".schema", spec.get("schema")
                if schema is None:
                    raise BadRequest("%s is required" % name)
            elif kind == "json_object":
                name, schema = "response_format.schema", rf.get("schema")
                if schema is None:
                    schema = {"type": "object"}
            elif kind != "text":
                raise BadRequest("response_format.type must be text, json_object or json_schema")
        if schema is None and req.get("json_schema") is not None:
            name, schema = "json_schema", req["json_schema"]
        if schema is not None and not isinstance(schema, (dict, bool)):
            raise BadRequest("%s must be a JSON schema, not %s" % (name, json_type(schema)))
        return schema

    def _complete(self, req, chat):
        self._validate(req, chat)
        sampling, err, notes = self._sampling(req)
        if err:
            return self._err(400, err)
        self.schema = None
        schema = self._schema(req)
        if schema is None:
            return self._prompt(req, chat, sampling, notes)
        if not self.eng.schemas:
            # Report even an empty or boolean schema and forced greedy mode.
            field = "response_format" if (req.get("response_format") or {}).get("type") in (
                "json_object", "json_schema") else "json_schema"
            notes.append("%s not applied" % field)
            return self._prompt(req, chat, sampling, notes)
        try:
            compiled = self.eng.compile_schema(schema)
        except ValueError as e:
            return self._err(400, "the JSON schema cannot be enforced: %s" % e)
        try:
            self.schema = (compiled, 0)
            return self._prompt(req, chat, sampling, notes)
        finally:
            self.schema = None
            self.eng.free_schema(compiled)

    def _prompt(self, req, chat, sampling, notes):
        try:
            think_open = False
            text = None
            blobs = []
            self.reuse_text = None
            if chat:
                blobs = extract_images(req.get("messages"))
                if blobs and not self.eng.vision:
                    return self._err(400, "image input needs the server started with --mmproj")
                if len(blobs) > self.eng.img_cache:
                    return self._err(400, "a request can carry at most %d images, the size of the engine's image cache"
                                     " (QZ_IMG_CACHE)" % self.eng.img_cache)
                kw, no_think = self._template_kwargs(req)
                tags = self.eng.dialect.template_tags
                messages = normalize_messages(req["messages"], keep_arguments=self.eng.arch == "nemochonk")
                text = self.eng.render(escape_specials(messages, tags),
                                       escape_specials(req.get("tools"), tags), kw)
                if no_think:
                    text = self.eng.dialect.answer_open(text)
                think_open = self.eng.dialect.think_open(text)
                if self.schema:
                    dialect = self.eng.dialect
                    flags = SCHEMA_IN_THINK if think_open else 0
                    if dialect.schema_may_think and not no_think:
                        flags = SCHEMA_THINK
                        header = dialect.schema_message[0]
                        if header and not text.endswith(header):
                            text += header
                    if req.get("tools") and req.get("tool_choice") != "none":
                        flags |= SCHEMA_TOOLS
                    self.schema = (self.schema[0], flags)
                if blobs:
                    prompt = self.eng.tokenize_chat(text)
                else:
                    prompt = self.eng.tokenize_chat_reuse(text)
                    self.reuse_text = text
                text = unescape_specials(text, tags)
            else:
                p = req.get("prompt", "")
                if isinstance(p, list) and p and isinstance(p[0], str):
                    p = p[0]
                    notes.append("only the first prompt in the list is used")
                prompt = [int(x) for x in p] if isinstance(p, list) else self.eng.tokenize(p)
        except BadRequest:
            raise
        except Exception as e:                   # a template that refuses the request, mostly
            return self._err(400, "prompt: %s" % e)
        # An image request keeps the image lock from its encode to the end of its generate:
        # another request's encode in between could evict these images from the
        # cache. Text-only requests never take it.
        if blobs:
            with self.eng.img_lock:
                return self._answer(req, chat, prompt, text, think_open, blobs, sampling, notes)
        return self._answer(req, chat, prompt, text, think_open, blobs, sampling, notes)

    def _answer(self, req, chat, prompt, text, think_open, blobs, sampling, notes):
        """The prompt is rendered: images in, then the answer, streamed or whole."""
        tr = None
        imgs = []
        if blobs:
            try:
                imgs = self.eng.add_images(blobs)
                prompt = self.eng.expand_images(prompt, imgs)
            except ValueError as e:
                return self._err(400, "prompt: %s" % e)
        if not prompt:
            return self._err(400, "empty prompt")
        if TRACE:
            tr = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "request": req, "rendered": text,
                  "think_open": think_open, "n_prompt": len(prompt)}
        max_new = req_int(req, "max_completion_tokens")     # checked by _validate: an int >= 1 or None
        if max_new is None:
            max_new = req_int(req, "max_tokens")
        if max_new is None:
            max_new = getattr(self.args, "default_max_tokens", 4096) if chat else 16
        room = self.eng.max_ctx - len(prompt)
        if room < 1:
            return self._err(400, "prompt of %d tokens exceeds the engine context %d" % (len(prompt), self.eng.max_ctx))
        max_new = max(0, min(int(max_new), room))
        stop = req.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        # how much of this prompt matches the session's previous one: the most the prefix
        # cache can reuse. Per session (a shared attribute would mix concurrent requests)
        common = self._common(self.headers.get("x-session-id") or "", prompt)
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        obj = "chat.completion" if chat else "text_completion"
        want_ids = bool(req.get("return_tokens"))
        if tr is not None:
            tr["rid"], tr["common"] = rid, common
        ign = bool(req.get("ignore_eos"))     # llama-server's option: decode past end-of-generation ids
        tb = req_int(req, "thinking_budget_tokens")
        if tb is None:
            tb = req_int(req, "reasoning_budget")
        if tb is None and isinstance(req.get("chat_template_kwargs"), dict):
            tb = req_int(req["chat_template_kwargs"], "thinking_budget_tokens")
            if tb is None:
                tb = req_int(req["chat_template_kwargs"], "reasoning_budget")
        if tb is None:
            tb = getattr(self.args, "thinking_budget", -1)
        think_budget = tb if (chat and tb is not None and tb >= 0) else None
        if req.get("stream"):
            return self._stream(rid, created, chat, prompt, max_new, stop, want_ids, think_open, ign, sampling,
                                req.get("tools") if chat else None, tr, imgs, notes, think_budget=think_budget)
        watch = ClientWatch(self.connection, None)   # bound to its own request id by generate
        with gen_slot():
            text, ids, st, finish = (functools.partial(self.eng.answer, think_open=think_open, think_budget=think_budget) if chat else self.eng.generate)(
                prompt, max_new, lambda s: True, stop, want_ids=want_ids or tr is not None, ignore_eos=ign,
                sampling=sampling, images=imgs, watch=watch, session=self.headers.get("x-session-id"), record=self.reuse_text,
                schema=self.schema, special=chat and self.eng.dialect.output_specials(think_open, req.get("tools")))
        gone = watch.gone or st.stop == 2
        usage = self._usage(prompt, st)
        complete = st.stop == 1                  # the model ended on its own: not cut at max_new or a stop string
        if chat:
            reasoning, content, calls = self.eng.dialect.parse(text, think_open, req.get("tools"), complete)
            msg = {"role": "assistant", "content": content if (content or not calls) else None}
            if reasoning is not None:
                msg["reasoning_content"] = reasoning
            if calls:
                msg["tool_calls"] = calls
            finish = tool_finish(finish, calls)
            choice = {"index": 0, "message": msg, "finish_reason": finish}
        else:
            choice = {"index": 0, "text": text, "finish_reason": finish}
        self._summary(st, choice["finish_reason"], gone, rid)
        self._trace(tr, chat, text, ids, st, choice["finish_reason"], think_open, req.get("tools"), max_new, complete)
        if finish == "error":
            return self._json(500, ENGINE_ERROR)
        if gone:                                 # nothing goes to a client that left
            self.close_connection = True
            return
        out = {"id": rid, "object": obj, "created": created, "model": self.model_id,
               "choices": [choice], "usage": usage, "timings": self._timings(st)}
        if want_ids:
            out["tokens"] = ids
        if notes:
            out["quartz_note"] = "; ".join(notes)
        self._json(200, out)

    def _trace(self, tr, chat, text, ids, st, finish, think_open, tools, max_new, complete):
        """Write the QZ_TRACE record and flag answers that look cut short."""
        if tr is None:
            return
        try:
            reasoning, content, calls = None, text, []
            if chat:
                reasoning, content, calls = self.eng.dialect.parse(text, think_open, tools, complete)
            flags = []
            if st.stop != 1:
                flags.append("engine stop: " + ENGINE_STOP.get(st.stop, str(st.stop)))
            if not calls:
                c = (content or "").rstrip()
                if not c:
                    flags.append("empty content, no tool call")
                elif c.endswith(":"):
                    flags.append("ends with ':' and no tool call")
            if chat:
                flags += self.eng.dialect.flags(text, think_open, content, calls)
            tr.update({"finish": finish, "engine_stop": st.stop, "max_new": max_new, "n_gen": st.n_gen,
                       "n_cached": st.n_cached, "raw": self.eng.detok(ids), "ids": ids,
                       "reasoning": reasoning, "content": content, "tool_calls": calls, "flags": flags})
            os.makedirs(TRACE, exist_ok=True)
            path = os.path.join(TRACE, "%s-%s.json" % (time.strftime("%Y%m%d-%H%M%S"), tr["rid"][-8:]))
            with open(path, "w") as f:
                json.dump(tr, f, ensure_ascii=False, indent=1)
            shown = [f for f in flags if not (f == "engine stop: max_new/arena" and finish == "length")]
            if shown:
                log("flag %s: %s" % (os.path.basename(path)[9:-5], "; ".join(shown)))
        except Exception as e:                  # tracing never breaks a request
            log("trace failed: %r" % e)

    def _summary(self, st, finish, gone=False, rid=None):
        t = self._timings(st)
        why = "client gone" if gone else finish
        if st.dspine == 3 and st.sw_mtp_ms + st.sw_df_ms > 0:   # Qwen4 switch mode (plain DFlash2 is also 3)
            mode = " | %d sw: mtp %.1f s, df %.1f s, catchup %.0f ms" % (
                st.n_switch, st.sw_mtp_ms / 1000.0, st.sw_df_ms / 1000.0, st.sw_catch_ms)
        else:
            mode = " " + self.eng.drafter_name(st.dspine)
        log("#%s done %d tok %.1f t/s %.2f/rnd%s | prompt %d, %d cached, %.1f s, %.0f t/s%s" % (
            st.req_id or "?", t["predicted_n"], t["predicted_per_second"], t["tokens_per_cycle"], mode,
            st.n_prompt, t["cache_n"], t["prompt_ms"] / 1000, t["prompt_per_second"],
            "" if why == "stop" else " | stop %d %s" % (st.stop, why)))
        with STATS["mu"]:                       # the monitor's numbers, kept beside the log line
            total = STATS["totals"]
            total["requests"] += 1
            total["prompt_tokens"] += st.n_prompt
            total["gen_tokens"] += st.n_gen
            total["prefill_s"] = round(total["prefill_s"] + st.prefill_ms / 1000.0, 3)
            total["decode_s"] = round(total["decode_s"] + st.decode_ms / 1000.0, 3)
            total["cache_hit_tokens"] += t["cache_n"]
            if gone:
                total["aborted"] += 1
            if finish == "error":
                total["errors"] += 1
            STATS["last"] = dict(t, rid=rid, stop=why, when=int(time.time()))

    @staticmethod
    def _usage(prompt, st):
        """OpenAI usage; prompt_tokens_details.cached_tokens: the prompt rows the prefix
        cache or the sequence store put back (the request's first slice)."""
        cached = max(0, min(st.n_cached, len(prompt)))
        return {"prompt_tokens": len(prompt), "completion_tokens": st.n_gen,
                "total_tokens": len(prompt) + st.n_gen,
                "prompt_tokens_details": {"cached_tokens": cached}}

    def _timings(self, st):
        # llama-server's convention: prompt_n processed, cache_n taken from the prefix cache
        return {"cache_n": st.n_cached, "prompt_n": st.n_prompt - st.n_cached, "prompt_ms": round(st.prefill_ms, 1),
                "prompt_per_second": round(1000.0 * (st.n_prompt - st.n_cached) / st.prefill_ms, 1) if st.prefill_ms else 0,
                "predicted_n": st.n_gen, "predicted_ms": round(st.decode_ms, 1),
                "predicted_per_second": round(1000.0 * max(st.n_gen - 1, 0) / st.decode_ms, 1) if st.decode_ms else 0,
                "tokens_per_cycle": round(st.decode_tok / st.decode_cycles, 2) if st.decode_cycles else 0}

    def _stream(self, rid, created, chat, prompt, max_new, stop, want_ids, think_open=False, ign=False, sampling=None,
                tools=None, tr=None, imgs=(), notes=(), think_budget=None):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.sent_head = True
        obj = "chat.completion.chunk" if chat else "text_completion"
        gone = False

        def send(choice, extra=None):
            nonlocal gone
            d = {"id": rid, "object": obj, "created": created, "model": self.model_id, "choices": [choice]}
            if extra:
                d.update(extra)
            try:
                self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n")
                self.wfile.flush()
                return True
            except OSError:                      # gone: broken pipe, reset, or the send timeout
                gone = True
                return False

        if chat:
            send({"index": 0, "delta": {"role": "assistant"}, "finish_reason": None})

        def delta(key):
            return lambda s: send({"index": 0, "delta": {key: s}, "finish_reason": None})

        def send_calls(calls):
            return send({"index": 0, "delta": {"tool_calls": [dict(c, index=i) for i, c in enumerate(calls)]},
                         "finish_reason": None})

        if chat:
            ps = self.eng.dialect.stream(think_open, tools, delta("reasoning_content"), delta("content"), send_calls)
            on_text = ps.feed
        else:
            def on_text(s):
                return send({"index": 0, "text": s, "finish_reason": None})

        watch = ClientWatch(self.connection, None)   # bound to its own request id by generate
        with gen_slot():
            text, ids, st, finish = (functools.partial(self.eng.answer, think_open=think_open, think_budget=think_budget) if chat else self.eng.generate)(
                prompt, max_new, on_text, stop, want_ids=want_ids or tr is not None, ignore_eos=ign,
                sampling=sampling, images=imgs, watch=watch, session=self.headers.get("x-session-id"), record=self.reuse_text,
                schema=self.schema, special=chat and self.eng.dialect.output_specials(think_open, tools))
        gone = gone or watch.gone or st.stop == 2
        complete = st.stop == 1                  # the model ended on its own: not cut at max_new or a stop string
        if chat:
            calls = ps.close(complete)
            finish = tool_finish(finish, calls)
        self._summary(st, finish, gone, rid)
        self._trace(tr, chat, text, ids, st, finish, think_open, tools, max_new, complete)
        if gone:                                 # nothing goes to a client that left
            self.close_connection = True
            return
        if finish == "error":                    # headers are out: send it as an SSE event
            try:
                self.wfile.write(b"data: " + json.dumps(ENGINE_ERROR).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                pass
            self.close_connection = True
            return
        last = {"index": 0, "finish_reason": finish}
        last["delta" if chat else "text"] = {} if chat else ""
        extra = {"usage": self._usage(prompt, st), "timings": self._timings(st)}
        if want_ids:
            extra["tokens"] = ids
        if notes:
            extra["quartz_note"] = "; ".join(notes)
        send(last, extra)
        try:
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except OSError:
            pass
        self.close_connection = True


def preflight(args):
    """Fail fast with a clear message on what would surface a minute into the load."""
    def die(msg):
        log("error: " + msg)
        sys.exit(2)
    if not os.path.isfile(args.lib):
        die("%s not found: run `%s` first (or pass --lib)" % (args.lib, "make" if args.tp == 2 else "make tp4"))
    for flag, path in (("--model", args.model), ("--drafter", args.drafter), ("--mmproj", args.mmproj)):
        if not path:
            continue
        try:
            with open(path, "rb") as f:
                magic = f.read(4)
        except OSError as e:
            die("%s %s: %s" % (flag, path, e.strerror or e))
        if magic != b"GGUF":
            die("%s %s is not a GGUF file (is the download complete?)" % (flag, path))
    probe = socket.socket()
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # as the server binds: TIME_WAIT is not busy
    try:
        probe.bind((args.host, args.port))
    except OSError as e:
        die("cannot listen on %s:%d (%s): another server running? pass --port" % (args.host, args.port, e.strerror or e))
    finally:
        probe.close()


def link_fallback(link, hung, tried_host, cards=2):
    """Whether a start that hit a hanging peer check is redone with QZ_LINK=host.

    Only in the default mode: QZ_LINK=p2p asked for the peer link, so its hang stays an
    error. `tried_host` caps the fallback at one start, and the host check reports a hang
    of its own (`link check: ... did not finish`), so a host start never asks for another.
    The host link is two cards only: at four a hang stays an error."""
    return bool(hung) and not tried_host and link in (None, "", "auto") and cards == 2


RUN_BACKOFF = 5          # seconds before a restart after ready, doubled on each quick death
RUN_BACKOFF_MAX = 60
RUN_LONG = 600           # a run at least this long clears that backoff and the count of deaths


def run_restart(rc, secs, deaths, limit, stopped=False):
    """(restart?, seconds to wait, deaths) for a server that had been ready and ended.

    `deaths` counts the quick deaths in a row before this one, and `limit` how many of
    them restart the server (`0`: none); the count returned includes this one. A run of
    RUN_LONG seconds or more is not quick: the count and the backoff start over. A stop
    or a clean exit keeps the server down."""
    deaths = 1 if secs >= RUN_LONG else deaths + 1
    if stopped or rc == 0 or limit <= 0 or deaths > limit:
        return False, 0, deaths
    return True, min(RUN_BACKOFF * 2 ** (deaths - 1), RUN_BACKOFF_MAX), deaths


def disk_reads(pid):
    """The bytes a process fetched from storage (read_bytes in /proc/<pid>/io), None
    when the kernel does not say."""
    try:
        with open("/proc/%d/io" % pid) as f:
            for line in f:
                if line.startswith("read_bytes:"):
                    return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return None


def supervise(args):
    """Run the server as a child and restart it when its start crashes or hangs, as
    HIP initialisation occasionally does. Errors the child reports itself, such as
    a refused model, are not retried, with one exception: a peer check that hangs leaves
    its kernel stuck on the cards, so in the default link mode the start is redone once
    with QZ_LINK=host. QZ_START_RETRIES (default 3) caps the attempts, QZ_START_TIMEOUT
    (default 180 s) the wait for ready without progress: while the child is still reading
    the model from disk (its read_bytes in /proc/<pid>/io grow, mmap page faults included)
    the wait starts over, so a slow cold load is not mistaken for a hung start.

    A child that dies after it was ready is started again, as run_restart() decides: the
    engine calls exit(1) on a device error, and the server cannot carry on. QZ_RUN_RESTARTS
    (default 5) caps those restarts, QZ_RUN_RESTARTS=0 turns them off."""
    tries = max(1, env_int("QZ_START_RETRIES", 3))
    runs = max(0, env_int("QZ_RUN_RESTARTS", 5))
    wait = float(env_int("QZ_START_TIMEOUT", 180))
    stop = []
    host = False                           # a start has been asked for the host link
    crashes = deaths = 0                   # starts that crashed, runs that died after ready

    def on_signal(n, _frame):
        stop.append(n)                    # asked to quit: no restart
        if child.poll() is None:
            child.send_signal(n)
    while True:
        rd, wr = os.pipe()
        env = dict(os.environ, QZ_CHILD_READY_FD=str(wr))
        if host:
            env["QZ_LINK"] = "host"
        child = subprocess.Popen([sys.executable, os.path.abspath(__file__)] + sys.argv[1:], env=env, pass_fds=(wr,))
        os.close(wr)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, on_signal)
        ready = timed_out = hang = False
        deadline, io = time.time() + wait, disk_reads(child.pid)
        try:
            while True:
                left = deadline - time.time()
                if left <= 0:
                    timed_out = True
                    break
                if select.select([rd], [], [], min(left, 5.0))[0]:
                    said = os.read(rd, 1)           # EOF instead: the child died
                    ready, hang = said == b"1", said == READY_HANG
                    break
                now = disk_reads(child.pid)         # still reading the model: not hung
                if now is not None and io is not None and now > io:
                    deadline = time.time() + wait
                io = now
        except InterruptedError:
            pass
        os.close(rd)
        if ready:
            crashes = 0                             # this start worked: a new run counts from scratch
            t_ready = time.time()
            rc = child.wait()
            secs = time.time() - t_ready
            if stop or rc == 0 or runs == 0:
                sys.exit(rc)                        # asked to quit, a clean exit, or no restart asked for
            again, delay, deaths = run_restart(rc, secs, deaths, runs)
            if not again:
                log("run: the server died %d times in a row after ready, giving up" % deaths)
                sys.exit(1)
            how = "code %d" % rc if rc >= 0 else "signal %s" % (
                signal.Signals(-rc).name if -rc in signal.valid_signals() else -rc)
            log("run: the server died after ready: %s after %.0f s, restarting in %.0f s (%d/%d)" % (
                how, secs, delay, deaths, runs))
            end = time.time() + delay
            while not stop and time.time() < end:   # a SIGINT/SIGTERM cuts the wait short
                time.sleep(min(1, end - time.time()))
            if stop:
                sys.exit(rc)                        # asked to quit while waiting: no restart
            continue
        if timed_out:
            log("start: no ready and no disk reads for %.0f s, killing it (QZ_START_TIMEOUT sets the wait)" % wait)
            child.kill()
        rc = child.wait()
        if stop:
            sys.exit(rc)                            # asked to quit: no restart
        if rc >= 0 and link_fallback(env_str("QZ_LINK"), hang, host, env_int("QZ_TP", 2)):
            log("start: the peer check hung, so the peer link cannot be used: restarting once "
                "with QZ_LINK=host, the exchange over pinned host memory")
            host = True
            continue                                # a fresh process: the stuck kernel went with the old one
        if rc >= 0:
            sys.exit(rc)                            # the child reported its own error: no retry
        crashes += 1
        if crashes < tries:
            log("start: the server died on signal %d before ready (HIP init fault?), retrying (%d/%d)" % (-rc, crashes + 1, tries))
        else:
            log("start: failed %d times, giving up" % tries)
            sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="target GGUF (a supported architecture: docs/adding-a-model.md)")
    ap.add_argument("--lib", default=None, help="libquartz.so (default build/bin, or build/tp4 with --tp 4)")
    ap.add_argument("--tp", type=int, default=env_int("QZ_TP", 2), choices=(2, 4),
                    help="cards in tensor parallel: 2, or 4 with a `make tp4` library (every GPU pair needs P2P)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--max-ctx", type=int, help="context length, at least 1024 (default depends on the model)")
    ap.add_argument("--temp", type=float, default=None,
                    help="default temperature (0 = greedy); Inkling: 0.6, anything else: 1.0")
    ap.add_argument("--top-k", type=int, default=20, help="default top-k (1..64 when sampling)")
    ap.add_argument("--top-p", type=float, default=None,
                    help="default top-p; Inkling: 1.0, anything else: 0.95")
    ap.add_argument("--min-p", type=float, default=0.0, help="default min-p")
    ap.add_argument("--mmproj", default=None, help="vision projector GGUF (Qwen: qwen3vl_merger, Inkling: inkling2v, NemoChonk: pixtral). Only NemoChonk supports images with --tp 4")
    ap.add_argument("--drafter", default=None, help="draft GGUF (Qwen3.8: DSpine, Inkling: DSpark, Qwen4: experimental DFlash2)")
    ap.add_argument("--check-drafter", action="store_true", help="validate the Qwen4 DFlash2 GGUF and exit before GPU setup")
    ap.add_argument("--dspine", dest="drafter", help=argparse.SUPPRESS)   # the old name, kept for scripts
    ap.add_argument("--progress", type=float, default=0, metavar="SECONDS",
                    help="log decode progress every SECONDS (0: off)")
    ap.add_argument("--reasoning-effort", default="medium", choices=["max", "xhigh", "high", "medium", "low", "none", "template"],
                    help="default chat-template reasoning_effort when omitted (none means low for Mistral, "
                         "thinking off otherwise, template uses the model default)")
    ap.add_argument("--default-max-tokens", type=int, default=4096,
                    help="default chat max_tokens when omitted or null (default: 4096)")
    ap.add_argument("--thinking-budget", "--reasoning-budget", dest="thinking_budget", type=int, default=-1,
                    help="default max thinking tokens before forced close (-1: unlimited)")
    args = ap.parse_args()
    if args.max_ctx is not None and args.max_ctx < 1024:
        ap.error("--max-ctx must be at least 1024")
    if args.default_max_tokens < 1:
        ap.error("--default-max-tokens must be at least 1")
    if args.thinking_budget < -1:
        ap.error("--thinking-budget must be -1 or more")
    Handler.key = api_key()                  # read before the model load: a key file that is unreadable fails here, not minutes later
    if Handler.key is None and args.host not in ("127.0.0.1", "localhost", "::1"):
        log("warning: bound to %s with no key set (QZ_API_KEY_FILE / QZ_API_KEY): everyone who can "
            "reach this port can run the model" % args.host)
    if args.lib is None:
        args.lib = os.path.join(REPO, "build/bin/libquartz.so" if args.tp == 2 else "build/tp4/libquartz.so")
    if args.check_drafter:
        if not args.drafter:
            ap.error("--check-drafter requires --drafter")
        try:
            check = ctypes.CDLL(args.lib).qz_qwen4_drafter_preflight
        except (OSError, AttributeError) as e:
            ap.error(f"cannot load drafter preflight from {args.lib}: {e}")
        check.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        check.restype = ctypes.c_int
        sys.exit(0 if check(os.fsencode(args.model), os.fsencode(args.drafter)) == 0 else 1)
    os.environ["QZ_TP"] = str(args.tp)           # read by the engine's device selection
    if args.reasoning_effort == "template":
        args.reasoning_effort = None
    if args.drafter:                         # read by qz_create
        os.environ["QZ_DRAFTER"] = args.drafter
    if args.mmproj:                          # read by qz_create's memory check
        os.environ["QZ_MMPROJ"] = args.mmproj
    # read by the HIP runtime at libquartz's first device touch: with P2P the uncached
    # mailboxes need fine-grained PCIe memory. Host mode asks for that per allocation
    # (hipHostMallocCoherent, core/link.h) and does not need this set, so it stays for the
    # P2P path.
    os.environ.setdefault("HSA_FORCE_FINE_GRAIN_PCIE", "1")
    os.environ.setdefault("GPU_MAX_HW_QUEUES", "8")
    preflight(args)
    if "QZ_CHILD_READY_FD" not in os.environ and env_int("QZ_START_RETRIES", 3) != 0:
        supervise(args)
    select_devices()
    t0 = time.time()
    start = StartUp()
    stop_watch = watch_start(start)          # the engine's own start-up lines, read here
    try:
        Handler.eng = Engine(args.lib, args.model, args.max_ctx)
    except RuntimeError as e:
        log("error: %s (the lines above say why; usual causes: the target has no MTP block, "
            "the cards are not %d gfx906 with 32 GB free, or --max-ctx is too large)" % (e, args.tp))
        if start.hang:
            tell_supervisor(READY_HANG)      # the supervisor may start again over host memory
        sys.exit(1)
    finally:
        stop_watch()
    if args.mmproj:
        Handler.eng.attach_vision(args.mmproj)
    # Inkling's recommended sampling, applied when the request names nothing. An explicit
    # --temp/--top-p (or a per-request value) always wins.
    if args.temp is None:
        args.temp = 0.6 if Handler.eng.arch == "inkling2_loop" else 1.0
    if args.top_p is None:
        args.top_p = 1.0 if Handler.eng.arch == "inkling2_loop" else 0.95
    Handler.args = args
    Handler.model_id = model_id(Handler.eng)
    # Qwen4 and Mistral5 report the loaded mode, including a missing draft block.
    drafted = Handler.eng.info.dspine or (Handler.eng.arch not in ("qwen4exp", "nemochonk") and bool(args.drafter))
    log("ready in %.1f s | ctx %d | %s%s%s%s | %s:%d%s" % (
        time.time() - t0, Handler.eng.max_ctx, Handler.eng.drafter_name(drafted), " + vision" if args.mmproj else "",
        " | %d cards" % args.tp if args.tp != 2 else "",
        " | link " + start.link if start.link else "",
        args.host, args.port,
        (" | key" if Handler.key else " | no key") + (" | trace " + TRACE if TRACE else "")))
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    tell_supervisor(b"1")                    # the supervisor stops waiting
    httpd.serve_forever()


if __name__ == "__main__":
    main()
