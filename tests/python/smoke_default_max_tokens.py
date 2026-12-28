#!/usr/bin/env python3
"""Server gate: --default-max-tokens in quartz/server/quartz_server.py, without an engine.

Checks that chat requests omitting max_tokens/max_completion_tokens (or setting them to null)
use --default-max-tokens (default 4096), explicit values still win, /v1/completions keeps its
16-token default, values clamp to context room, and --default-max-tokens < 1 fails closed.

    python3 tests/python/smoke_default_max_tokens.py [path/to/quartz/server/quartz_server.py]

Exit 0 = every case passed; exit 1 = at least one failed, with the case named.
"""
import http.client
import importlib.util
import json
import os
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_SERVER = os.path.join(REPO, "quartz", "server", "quartz_server.py")

CASES = []


def check(name, ok, detail=""):
    CASES.append((name, ok, detail))


def load_server(path):
    spec = importlib.util.spec_from_file_location("quartz_server_smoke_dmt", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(mod)
    return mod


class StubEngine:
    schemas = None
    def __init__(self, max_ctx=65536):
        self.arch = "nemochonk"
        self.max_ctx = max_ctx
        self.vision = False
        self.img_cache = 128
        self.info = SimpleNamespace(n_vocab=32000)
        self.seen_max_new = []

    def render(self, messages, tools=None, kw=None):
        return "PROMPT"

    def tokenize_chat_reuse(self, text):
        return [1, 2, 3, 4]

    def tokenize(self, text, special=False):
        return [1, 2, 3, 4]

    def drafter_name(self, d):
        return "mtp"

    def _run(self, prompt, max_new, on_text):
        self.seen_max_new.append(max_new)
        on_text("ok")
        st = SimpleNamespace(
            req_id=1, stop=1, n_prompt=len(prompt), n_cached=0, n_gen=1,
            prefill_ms=1.0, decode_ms=1.0, decode_tok=1, decode_cycles=1,
            dspine=1, n_switch=0, sw_mtp_ms=0.0, sw_df_ms=0.0, sw_catch_ms=0.0,
        )
        return "ok", [10], st, "stop"

    def answer(self, prompt, max_new, on_text, *args, **kw):
        return self._run(prompt, max_new, on_text)

    def generate(self, prompt, max_new, on_text, *args, **kw):
        return self._run(prompt, max_new, on_text)


def post_json(port, path, obj):
    body = json.dumps(obj).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("POST", path, body=body, headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode())
    finally:
        conn.close()


def main():
    server_py = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SERVER
    q = load_server(server_py)
    import dialects

    # 1. Fail-closed CLI check (< 1 rejected before GPU touch)
    for bad in ("0", "-5"):
        r = subprocess.run([sys.executable, server_py, "--model", "/nonexistent", "--default-max-tokens", bad],
                           capture_output=True, text=True)
        check("cli rejects --default-max-tokens %s" % bad,
              r.returncode == 2 and "--default-max-tokens" in r.stderr,
              "rc=%d err=%r" % (r.returncode, r.stderr.strip()))

    # 2. HTTP handler checks with stub engine
    eng = StubEngine(max_ctx=65536)
    eng.dialect = dialects.Mistral()
    q.Handler.eng = eng
    q.Handler.model_id = "quartz-smoke"
    q.Handler.key = None
    q.Handler.args = SimpleNamespace(temp=1.0, top_k=64, top_p=1.0, min_p=0.0,
                                     reasoning_effort="high", default_max_tokens=4096, progress=0)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), q.Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        chat = {"messages": [{"role": "user", "content": "hi"}]}

        st, _ = post_json(port, "/v1/chat/completions", chat)
        check("default 4096 applies when max_tokens omitted", st == 200 and eng.seen_max_new[-1] == 4096,
              "st=%s max_new=%s" % (st, eng.seen_max_new[-1:]))

        q.Handler.args.default_max_tokens = 32768
        st, _ = post_json(port, "/v1/chat/completions", chat)
        check("--default-max-tokens 32768 applies when omitted", st == 200 and eng.seen_max_new[-1] == 32768,
              "st=%s max_new=%s" % (st, eng.seen_max_new[-1:]))

        st, _ = post_json(port, "/v1/chat/completions", dict(chat, max_tokens=None, max_completion_tokens=None))
        check("--default-max-tokens 32768 applies when fields are null", st == 200 and eng.seen_max_new[-1] == 32768,
              "st=%s max_new=%s" % (st, eng.seen_max_new[-1:]))

        st, _ = post_json(port, "/v1/chat/completions", dict(chat, max_tokens=512))
        check("explicit max_tokens overrides default", st == 200 and eng.seen_max_new[-1] == 512,
              "st=%s max_new=%s" % (st, eng.seen_max_new[-1:]))

        st, _ = post_json(port, "/v1/chat/completions", dict(chat, max_tokens=512, max_completion_tokens=1024))
        check("max_completion_tokens wins over max_tokens and default", st == 200 and eng.seen_max_new[-1] == 1024,
              "st=%s max_new=%s" % (st, eng.seen_max_new[-1:]))

        st, _ = post_json(port, "/v1/completions", {"prompt": "hi"})
        check("/v1/completions keeps 16-token default", st == 200 and eng.seen_max_new[-1] == 16,
              "st=%s max_new=%s" % (st, eng.seen_max_new[-1:]))

        eng.max_ctx = 1004
        st, _ = post_json(port, "/v1/chat/completions", chat)
        check("--default-max-tokens still clamps to remaining context room", st == 200 and eng.seen_max_new[-1] == 1000,
              "st=%s max_new=%s" % (st, eng.seen_max_new[-1:]))
    finally:
        srv.shutdown()

    failed = [c for c in CASES if not c[1]]
    for name, ok, detail in CASES:
        print("%-5s %s%s" % ("ok" if ok else "FAIL", name, " (%s)" % detail if detail and not ok else ""))
    print("\n%d cases, %d failed — %s" % (len(CASES), len(failed), server_py))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
