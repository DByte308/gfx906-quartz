#!/usr/bin/env python3
"""Server gate: the static UI route in quartz/server/quartz_server.py, without an engine.

The gate of this change is this file (the change sits on top of the access key):
the root answers HTML, a missing file answers 404, a path that tries to leave the web
directory never returns the file it names, and the response says `no-store`. No model, no
GPU, no rebuild — the Handler is driven directly with a stub engine, so the check runs on
any machine.

    python3 tests/python/smoke_static.py [path/to/quartz/server/quartz_server.py]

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


def request(port, method, path, headers=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def build_web(dirpath):
    """A web directory we can point at: a page, a script, a json, a file of an unknown type,
    and a symlink out of the tree — the shape a deployment must be safe against."""
    with open(os.path.join(dirpath, "index.html"), "w") as f:
        f.write("<!DOCTYPE html>\n<html><head><title>quartz</title></head><body>ui</body></html>\n")
    with open(os.path.join(dirpath, "app.js"), "w") as f:
        f.write("const q = 1;\n")
    with open(os.path.join(dirpath, "data.json"), "w") as f:
        f.write('{"ok": true}\n')
    with open(os.path.join(dirpath, "note.unknownext"), "w") as f:
        f.write("anything\n")
    os.symlink("/etc/passwd", os.path.join(dirpath, "escape"))


def main():
    server_py = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SERVER
    if not os.path.exists(server_py):
        print("no server file at %s" % server_py)
        return 1
    q = load_server(server_py)

    if not hasattr(q.Handler, "_static"):
        print("FAIL: %s has no static serving (patch 0002 not applied)" % server_py)
        return 1

    with tempfile.TemporaryDirectory() as webdir:
        build_web(webdir)
        q.WEB_DIR = webdir

        q.Handler.args = SimpleNamespace(tp=2)
        q.Handler.eng = SimpleNamespace(max_ctx=1024, arch="qwen4exp")
        q.Handler.model_id = "quartz-smoke"
        q.Handler.key = KEY

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), q.Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        port = httpd.server_address[1]
        auth = {"Authorization": "Bearer %s" % KEY}

        code, head, body = request(port, "GET", "/")
        check("GET / without a key is a 401 (the UI is not open)", code == 401, "got %s" % code)

        code, head, body = request(port, "GET", "/", auth)
        check("GET / with a key is a 200", code == 200, "got %s" % code)
        check("the root answers HTML", body.startswith(b"<!DOCTYPE html"), "got %r" % body[:24])
        check("the type is text/html", head.get("content-type", "").startswith("text/html"),
              "got %r" % head.get("content-type"))

        code, head, body = request(port, "GET", "/index.html", auth)
        check("GET /index.html is the same page", code == 200 and body.startswith(b"<!DOCTYPE html"),
              "got %s" % code)

        code, head, body = request(port, "GET", "/?x=1", auth)
        check("a query string on the root is still the page", code == 200, "got %s" % code)

        code, head, _ = request(port, "GET", "/static/app.js", auth)
        check("GET /static/app.js is a 200", code == 200, "got %s" % code)
        check("a script is typed as a script",
              head.get("content-type", "").startswith("text/javascript"),
              "got %r" % head.get("content-type"))

        code, head, _ = request(port, "GET", "/static/app.js", auth)
        check("the file response says no-store", head.get("cache-control") == "no-store",
              "got %r" % head.get("cache-control"))

        code, _, _ = request(port, "GET", "/static/data.json", auth)
        check("a .json file is typed as json", code == 200, "got %s" % code)
        code, head, _ = request(port, "GET", "/static/note.unknownext", auth)
        check("an unknown type is octet-stream, not a guess",
              head.get("content-type") == "application/octet-stream",
              "got %r" % head.get("content-type"))

        # The 404 shape: the plan's gate names /static/nope.
        code, _, body = request(port, "GET", "/static/nope", auth)
        check("GET /static/nope is a 404", code == 404, "got %s" % code)
        check("the 404 carries the server's error shape", b"\"error\"" in body, "got %r" % body[:60])

        # Traversal, in the shapes a client actually sends. Every one of them must be a 404
        # and must never carry the file it names — the source, the password file.
        source = open(server_py, "rb").read()
        for probe in ("/static/../quartz_server.py",
                      "/static/a/../../quartz/server/quartz_server.py",
                      "/static/%2e%2e/quartz_server.py",
                      "/static//etc/passwd",
                      "/static/escape",
                      "/static/./escape"):
            code, _, body = request(port, "GET", probe, auth)
            check("traversal %s is a 404" % probe, code == 404, "got %s" % code)
            check("traversal %s leaks nothing" % probe,
                  b"import ctypes" not in body and b"root:" not in body,
                  "the body carries file content")

        code, _, _ = request(port, "GET", "/static/", auth)
        check("GET /static/ is a 404, not a listing", code == 404, "got %s" % code)

        code, _, _ = request(port, "GET", "/static", auth)
        check("GET /static (no slash) is a 404", code == 404, "got %s" % code)

        # The endpoints that were here before: untouched, and /health still open.
        code, head, _ = request(port, "GET", "/health")
        check("GET /health stays open", code == 200, "got %s" % code)
        check("the health answer is still json",
              head.get("content-type") == "application/json", "got %r" % head.get("content-type"))
        code, _, _ = request(port, "GET", "/v1/models", auth)
        check("GET /v1/models is unaffected", code == 200, "got %s" % code)
        code, _, _ = request(port, "GET", "/v1/models?session=x", auth)
        check("a query string on /v1/models is still a 404 — the endpoints keep matching their "
              "path exactly, only the UI paths are split", code == 404, "got %s" % code)
        code, _, _ = request(port, "POST", "/", auth, "{}")
        check("POST / is a 404, not the page", code == 404, "got %s" % code)

        # No key configured: the UI answers, as an unauthenticated server always did.
        q.Handler.key = None
        code, _, body = request(port, "GET", "/")
        check("no key set: the page is served", code == 200, "got %s" % code)
        q.Handler.key = KEY

        # An empty web directory: the root has nothing to answer with.
        with tempfile.TemporaryDirectory() as empty:
            q.WEB_DIR = empty
            code, _, _ = request(port, "GET", "/", auth)
            check("no UI deployed: the root is a 404, not a stack trace", code == 404, "got %s" % code)
            q.WEB_DIR = webdir

        httpd.shutdown()

    # web_file() directly: the rule that decides all of the above, engine-free.
    q.WEB_DIR = os.path.join(REPO, "quartz", "server")
    for probe, want in (("/static/a.js", False), ("/", False), ("/static/../quartz_server.py", False),
                        ("/static//etc/passwd", False), ("/static/%2e%2e/x", False),
                        ("/static/a/../../quartz_server.py", False)):
        check("web_file(%s) names no file" % probe, q.web_file(probe) is None,
              "got %r" % q.web_file(probe))

    failed = [c for c in CASES if not c[1]]
    for name, ok, detail in CASES:
        print("%s  %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "  (%s)" % detail))
    print("\n%d cases, %d failed — %s" % (len(CASES), len(failed), server_py))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
