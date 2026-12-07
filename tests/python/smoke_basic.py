#!/usr/bin/env python3
"""Server gate: HTTP Basic in quartz/server/quartz_server.py, without an engine.

The gate of this change is this file (the change sits on top of the access key and the
static route): a 401 offers Basic so a browser prompts, the key travels as the password of a Basic
credential, the user name is not compared, a credential that is not one answers 401 without
a traceback, and the bearer and `X-API-Key` forms keep working as they did. No model, no GPU,
no rebuild — the Handler is driven directly with a stub engine.

    python3 tests/python/smoke_basic.py [path/to/quartz/server/quartz_server.py]

Default: quartz/server/quartz_server.py in this repository.
Exit 0 = every case passed; exit 1 = at least one failed, with the case named.
"""
import base64
import http.client
import importlib.util
import io
import os
import sys
import threading
from contextlib import redirect_stderr
from types import SimpleNamespace
from http.server import ThreadingHTTPServer

KEY = "smoke-key-4f19e2a7"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_SERVER = os.path.join(REPO, "quartz", "server", "quartz_server.py")

CASES = []


def check(name, ok, detail=""):
    CASES.append((name, ok, detail))


def load_server(path):
    spec = importlib.util.spec_from_file_location("quartz_server_smoke", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))   # the server imports dialects
    spec.loader.exec_module(mod)
    return mod


def basic(user, password):
    blob = base64.b64encode(("%s:%s" % (user, password)).encode()).decode()
    return "Basic %s" % blob


def request(port, method, path, headers=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        head = {}                              # a 401 carries two WWW-Authenticate lines:
        for k, v in resp.getheaders():         # join them, so both offers are visible
            k = k.lower()
            head[k] = head[k] + " " + v if k in head else v
        return resp.status, head, resp.read()
    except http.client.BadStatusLine as e:      # answered and closed: what a 401 on a POST does
        return 0, {}, str(e).encode()
    finally:
        conn.close()


def main():
    server_py = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SERVER
    if not os.path.exists(server_py):
        print("no server file at %s" % server_py)
        return 1
    q = load_server(server_py)

    if not hasattr(q, "basic_password"):
        print("FAIL: %s has no Basic support (patch 0003 not applied)" % server_py)
        return 1
    if not hasattr(q.Handler, "_authorized"):
        print("FAIL: %s has no token check (patch 0001 not applied)" % server_py)
        return 1

    q.Handler.args = SimpleNamespace(tp=2)
    q.Handler.eng = SimpleNamespace(max_ctx=1024, arch="qwen4exp")
    q.Handler.model_id = "quartz-smoke"
    q.Handler.key = KEY

    # The UI has to exist for the root route to answer; a temp directory is enough.
    import tempfile
    with tempfile.TemporaryDirectory() as webdir:
        with open(os.path.join(webdir, "index.html"), "w") as f:
            f.write("<!DOCTYPE html>\n<html><body>ui</body></html>\n")
        q.WEB_DIR = webdir

        log = io.StringIO()
        with redirect_stderr(log):
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), q.Handler)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            port = httpd.server_address[1]

            # The 401 has to name Basic, or no browser ever shows its prompt.
            code, head, body = request(port, "GET", "/")
            offers = head.get("www-authenticate", "").lower()
            check("a bare GET / is a 401", code == 401, "got %s" % code)
            check("the 401 offers Basic (the browser prompt)", "basic" in offers,
                  "got %r" % head.get("www-authenticate"))
            check("the 401 still offers Bearer", "bearer" in offers,
                  "got %r" % head.get("www-authenticate"))
            check("the 401 text names the Basic form", b"Basic" in body, "got %r" % body[:80])

            code, _, _ = request(port, "GET", "/", {"Authorization": basic("edgar", KEY)})
            check("Basic with the key as the password is a 200", code == 200, "got %s" % code)
            code, _, _ = request(port, "GET", "/", {"Authorization": basic("x", KEY)})
            check("the user name is free", code == 200, "got %s" % code)
            code, _, _ = request(port, "GET", "/", {"Authorization": basic("", KEY)})
            check("an empty user name is accepted", code == 200, "got %s" % code)
            code, _, _ = request(port, "GET", "/static/index.html", {"Authorization": basic("edgar", KEY)})
            check("Basic reaches /static/ too", code == 200, "got %s" % code)

            code, _, _ = request(port, "GET", "/", {"Authorization": basic("edgar", KEY + " ")})
            check("surrounding space is stripped, as in the bearer form", code == 200, "got %s" % code)

            code, _, _ = request(port, "GET", "/", {"Authorization": basic("edgar", "not-the-key")})
            check("a wrong password is a 401", code == 401, "got %s" % code)
            code, _, _ = request(port, "GET", "/", {"Authorization": "Basic " +
                                                     base64.b64encode(KEY.encode()).decode()})
            check("a credential without a colon is a 401", code == 401, "got %s" % code)
            code, _, _ = request(port, "GET", "/", {"Authorization": "Basic not-base64!!!"})
            check("a credential that is not base64 is a 401, not a traceback", code == 401,
                  "got %s" % code)
            code, _, _ = request(port, "GET", "/", {"Authorization": "basic %s" %
                                                     base64.b64encode(("u:%s" % KEY).encode()).decode()})
            check("the scheme name is taken in any case", code == 200, "got %s" % code)

            # A key that itself carries a colon: the first colon splits, the rest is the password.
            q.Handler.key = "a:b"
            code, _, _ = request(port, "GET", "/health")
            check("liveness stays open with an odd key set too", code == 200, "got %s" % code)
            code, _, _ = request(port, "GET", "/", {"Authorization": basic("u", "a:b")})
            check("a key holding a colon still matches", code == 200, "got %s" % code)
            code, _, _ = request(port, "GET", "/", {"Authorization": basic("u", "ax:b")})
            check("a password that only looks like the key is a 401", code == 401, "got %s" % code)
            q.Handler.key = KEY

            # The forms 0001 shipped keep working — 0003 adds, it does not replace.
            code, _, _ = request(port, "GET", "/", {"Authorization": "Bearer %s" % KEY})
            check("Authorization: Bearer is unaffected", code == 200, "got %s" % code)
            code, _, _ = request(port, "GET", "/v1/models", {"X-API-Key": KEY})
            check("X-API-Key is unaffected", code == 200, "got %s" % code)
            code, _, _ = request(port, "GET", "/", {"Authorization": "Digest xyz"})
            check("an unknown scheme asks for the key, as before", code == 401, "got %s" % code)

            code, _, _ = request(port, "GET", "/stats")
            check("GET /stats without a credential is a 401", code == 401, "got %s" % code)
            code, _, _ = request(port, "GET", "/health")
            check("GET /health stays open", code == 200, "got %s" % code)

            code, _, _ = request(port, "POST", "/v1/chat/completions",
                                 {"Content-Type": "application/json"},
                                 '{"model":"quartz","messages":[{"role":"user","content":"x"}]}')
            check("POST without a credential is a 401 (and closes)", code in (401, 0), "got %s" % code)

            # Neither the key nor its base64 shape may reach the log.
            request(port, "GET", "/v1/models", {"Authorization": basic("edgar", KEY)})
            blob = base64.b64encode(("edgar:%s" % KEY).encode()).decode()
            check("the key stays out of the log under Basic", KEY not in log.getvalue(),
                  "the log carries the key")
            check("the base64 credential stays out of the log too", blob not in log.getvalue(),
                  "the log carries the credential")

            # No key configured: nothing is asked for, as always.
            q.Handler.key = None
            code, _, _ = request(port, "GET", "/")
            check("no key set: requests pass, as before", code == 200, "got %s" % code)
            q.Handler.key = KEY

            httpd.shutdown()

    # basic_password(): the rule on its own, engine-free.
    for blob, want in (("dXNlcjpzZWNyZXQ=", "secret"),               # "user:secret"
                       ("", ""),                                      # empty
                       (base64.b64encode(b"user").decode(), ""),      # no colon
                       (base64.b64encode(b":s3cret").decode(), "s3cret"),
                       (base64.b64encode(b"u:a:b").decode(), "a:b"),
                       (base64.b64encode("nutzer:geheim".encode("utf-8")).decode(), "geheim")):
        got = q.basic_password(blob)
        check("basic_password(%s) == %r" % (blob, want), got == want, "got %r" % got)
    for junk in ("not base64 !!!", "====", "////"):
        check("basic_password(%r) is refused, loudly and briefly" % junk,
              q.basic_password(junk) == "", "got %r" % q.basic_password(junk))

    failed = [c for c in CASES if not c[1]]
    for name, ok, detail in CASES:
        print("%s  %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "  (%s)" % detail))
    print("\n%d cases, %d failed — %s" % (len(CASES), len(failed), server_py))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
