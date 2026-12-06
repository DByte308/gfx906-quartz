#!/usr/bin/env python3
"""Server gate: the access key in quartz/server/quartz_server.py, without an engine.

The gate of this change is this file: 401 without
a key, 200 with one, /health open, the key out of the log. No model, no GPU, no rebuild —
the Handler is driven directly with a stub engine, so the check runs on any machine.

    python3 tests/python/smoke_auth.py [path/to/quartz/server/quartz_server.py]

Default: quartz/server/quartz_server.py in this repository.
Exit 0 = every case passed; exit 1 = at least one failed, with the case named.
"""
import http.client
import importlib.util
import io
import os
import sys
import tempfile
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


def serve(handler_cls):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def request(port, method, path, headers=None, body=None):
    """One request, answered as (status, headers, body). A closed connection after a 401
    on a POST is what the patch promises, so a short read is a result, not an error."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        head = {}                              # a 401 may carry several WWW-Authenticate lines
        for k, v in resp.getheaders():
            k = k.lower()
            head[k] = head[k] + " " + v if k in head else v
        return resp.status, head, resp.read()
    except http.client.BadStatusLine as e:      # the server answered and closed
        return 0, {}, str(e).encode()
    finally:
        conn.close()


def main():
    server_py = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SERVER
    if not os.path.exists(server_py):
        print("no server file at %s" % server_py)
        return 1
    q = load_server(server_py)

    if not hasattr(q.Handler, "key"):
        print("FAIL: %s has no token check (patch 0001 not applied)" % server_py)
        return 1

    # A stub engine: the token check runs in front of the endpoint, so the handler never
    # touches the engine on these requests — it only has to be there for /v1/models.
    q.Handler.args = SimpleNamespace(tp=2)
    q.Handler.eng = SimpleNamespace(max_ctx=1024, arch="qwen4exp")
    q.Handler.model_id = "quartz-smoke"
    q.Handler.key = KEY

    log = io.StringIO()
    with redirect_stderr(log):
        httpd = serve(q.Handler)
        port = httpd.server_address[1]

        code, head, _ = request(port, "GET", "/health")
        check("GET /health without a key is open", code == 200, "got %s" % code)

        code, head, body = request(port, "GET", "/v1/models")
        check("GET /v1/models without a key is a 401", code == 401, "got %s" % code)
        check("the 401 names the scheme", "bearer" in head.get("www-authenticate", "").lower(),
              "got %r" % head.get("www-authenticate"))

        code, _, _ = request(port, "GET", "/v1/models", {"Authorization": "Bearer %s" % KEY})
        check("GET with Authorization: Bearer is a 200", code == 200, "got %s" % code)

        code, _, _ = request(port, "GET", "/v1/models", {"X-API-Key": KEY})
        check("GET with X-API-Key is a 200", code == 200, "got %s" % code)

        code, _, _ = request(port, "GET", "/v1/models?session=x")
        check("a query string does not walk past the check", code == 401, "got %s" % code)

        code, _, _ = request(port, "GET", "/v1/models?session=x", {"Authorization": "Bearer %s" % KEY})
        check("a query string on a known path is a 404, not a 401 (the dispatcher matches exactly)",
              code == 404, "got %s" % code)

        code, _, _ = request(port, "GET", "/v1/models", {"Authorization": "Bearer %s" % "not-the-key"})
        check("a wrong key is a 401", code == 401, "got %s" % code)

        code, _, _ = request(port, "GET", "/health?x=1")
        check("a liveness path with a query is not answered by the check", code != 401,
              "got %s" % code)

        code, _, _ = request(port, "POST", "/v1/chat/completions",
                             {"Content-Type": "application/json"},
                             '{"model":"quartz","messages":[{"role":"user","content":"x"}]}')
        check("POST without a key is a 401", code in (401, 0), "got %s" % code)

        # The access gate names /stats too. It is a later endpoint, and the check answers it
        # before the dispatcher: a 401, not a 404 — an endpoint that is coming cannot be
        # probed unauthenticated.
        code, _, _ = request(port, "GET", "/stats")
        check("GET /stats without a key is a 401 (the endpoint is not 404)", code == 401,
              "got %s" % code)

        # Header transport keeps the key out of the log; URL transport does not. The access
        # line prints the request line, and a request line carries a path with its query —
        # that is the whole reason the rule says header only. Measured, not asserted.
        request(port, "GET", "/v1/models", {"Authorization": "Bearer %s" % "a-header-key"})
        check("a key in a header stays out of the log", "a-header-key" not in log.getvalue(),
              "the log carries the header key")

        request(port, "GET", "/v1/models?token=%s" % KEY)
        check("a key in a URL does land in the log (the reason URLs are banned)",
              KEY in log.getvalue(), "the log did not see the query key")

        # No key configured: the server answers as it always did.
        q.Handler.key = None
        code, _, _ = request(port, "GET", "/v1/models")
        check("no key set: requests pass, as before", code == 200, "got %s" % code)
        httpd.shutdown()

    # api_key(): the key-file shape (a 600 file only the owner reads), the environment shape, and the two
    # ways it must fail loudly — before a model load, not minutes later.
    with tempfile.TemporaryDirectory() as d:
        good = os.path.join(d, "key")
        with open(good, "w") as f:
            f.write(KEY + "\n")
        os.chmod(good, 0o600)
        os.environ.pop("QZ_API_KEY", None)
        os.environ["QZ_API_KEY_FILE"] = good
        check("QZ_API_KEY_FILE reads the key, newline stripped", q.api_key() == KEY,
              "got %r" % q.api_key())

        empty = os.path.join(d, "empty")
        open(empty, "w").close()
        os.environ["QZ_API_KEY_FILE"] = empty
        check("an empty key file exits loudly", exits(q.api_key), "it returned a key")

        os.environ["QZ_API_KEY_FILE"] = os.path.join(d, "missing")
        check("a missing key file exits loudly", exits(q.api_key), "it returned None")

        os.environ.pop("QZ_API_KEY_FILE")
        os.environ["QZ_API_KEY"] = KEY
        check("QZ_API_KEY carries the key", q.api_key() == KEY, "got %r" % q.api_key())
        os.environ.pop("QZ_API_KEY")
        check("neither set: no key", q.api_key() is None, "got %r" % q.api_key())

    failed = [c for c in CASES if not c[1]]
    for name, ok, detail in CASES:
        print("%s  %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "  (%s)" % detail))
    print("\n%d cases, %d failed — %s" % (len(CASES), len(failed), server_py))
    return 1 if failed else 0


def exits(fn):
    """True when the call raises SystemExit (the file's own way of refusing to start)."""
    try:
        fn()
    except SystemExit:
        return True
    return False


if __name__ == "__main__":
    sys.exit(main())
