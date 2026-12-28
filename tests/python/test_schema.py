#!/usr/bin/env python3
"""Server gate: response_format in quartz/server/quartz_server.py, without an engine.

What reaches the engine for each form of the request, what is refused with a 400, and
that an engine without schema support still answers with a note.

    python3 tests/python/test_schema.py
"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "quartz", "server"))
import dialects  # noqa: E402
import quartz_server as q  # noqa: E402

S = {"type": "object", "properties": {"b": {"type": "integer"}, "a": {"type": "string"}}, "required": ["b", "a"]}
OBJECT = {"type": "object"}


class Engine:
    arch = "nemochonk"
    dialect = dialects.for_arch("nemochonk")
    vision, img_cache, max_ctx = False, 8, 4096
    info = SimpleNamespace(name=b"stub", vision=0, dspine=1, n_vocab=1000)
    schemas = 1

    def __init__(self):
        self.live, self.seen = [], None

    def compile_schema(self, s):
        if s.get("not"):
            raise ValueError("#: 'not' is not supported")
        self.live.append(s)
        return s

    def free_schema(self, s):
        self.live.remove(s)

    def render(self, messages, tools, kw):
        return "x"

    def tokenize_chat_reuse(self, text):
        return [1, 2, 3]

    def tokenize(self, text, special=True):
        return [1, 2, 3]

    def drafter_name(self, d):
        return "mtp"

    def generate(self, prompt, max_new, on_text, *a, schema=None, **kw):
        self.seen = schema
        assert not schema or schema[0] in self.live, "freed before the generate"
        on_text("{}")
        return "{}", [5], q.QzStats(n_prompt=3, n_gen=1, stop=1), "stop"

    answer = lambda self, *a, think_open=False, **kw: self.generate(*a, **kw)   # noqa: E731


def main():
    eng = Engine()
    q.Handler.eng = eng
    q.Handler.model_id = "stub"
    sys.argv = ["quartz_server.py"]
    q.Handler.args = SimpleNamespace(tp=2, temp=0.0, top_k=20, top_p=1.0, min_p=0.0, reasoning_effort=None,
                                     progress=0, api_key=None)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), q.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def post(chat=True, **body):
        eng.seen = None
        body.update({"messages": [{"role": "user", "content": "hi"}]} if chat else {"prompt": "hi"})
        r = urllib.request.Request("http://127.0.0.1:%d/v1/%s" % (httpd.server_port, "chat/completions" if chat else "completions"),
                                   json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=10) as f:
                return f.status, f.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def freed():   # the handler frees the schema just after its response went out
        end = time.time() + 5
        while eng.live and time.time() < end:
            time.sleep(0.01)
        return not eng.live

    def wrap(s):
        return {"type": "json_schema", "json_schema": {"name": "x", "strict": True, "schema": s}}

    bad = 0

    def check(name, ok, detail=""):
        nonlocal bad
        bad += not ok
        print("%s %s %s" % ("ok  " if ok else "FAIL", name, "" if ok else detail))

    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    T, TOOLS = q.SCHEMA_THINK, q.SCHEMA_TOOLS
    for name, body, want in (
            ("json_schema", {"response_format": wrap(S)}, (S, T)),
            ("json_schema, streamed", {"response_format": wrap(S), "stream": True}, (S, T)),
            ("json_object", {"response_format": {"type": "json_object"}}, (OBJECT, T)),
            ("json_object with a schema", {"response_format": {"type": "json_object", "schema": S}}, (S, T)),
            ("json_schema field", {"json_schema": S}, (S, T)),
            ("tools", {"response_format": wrap(S), "tools": tools}, (S, T | TOOLS)),
            ("tool_choice none", {"response_format": wrap(S), "tools": tools, "tool_choice": "none"}, (S, T)),
            ("completions", {"response_format": wrap(S), "chat": False}, (S, 0)),
            ("text", {"response_format": {"type": "text"}}, None),
            ("nothing", {}, None)):
        code, text = post(**body)
        check(name, code == 200 and eng.seen == want and freed() and "quartz_note" not in text,
              (code, text, eng.seen, eng.live))
        if want:
            check(name + ", key order", list(eng.seen[0]) == list(want[0]))

    for name, rf in (("not enforceable", wrap({"not": {"type": "string"}})), ("no schema", {"type": "json_schema", "json_schema": {}}),
                     ("no json_schema", {"type": "json_schema"}), ("unknown type", {"type": "yaml"}),
                     ("a string", "json_object"), ("a list", wrap([1]))):
        code, text = post(response_format=rf)
        check("400: " + name, code == 400 and eng.seen is None and not eng.live, (code, text))

    eng.schemas = None
    code, text = post(response_format=wrap(S))
    check("no support: a note", code == 200 and eng.seen is None and "response_format not applied" in text, (code, text))
    code, text = post(response_format={"type": "text"})
    check("no support: text needs no note", code == 200 and "quartz_note" not in text, (code, text))
    with patch.dict(os.environ, {"QZ_FORCE_GREEDY": "1"}):
        for schema in ({}, False):
            code, text = post(json_schema=schema)
            check("disabled library reports %r in greedy mode" % schema,
                  code == 200 and eng.seen is None and "json_schema not applied" in text, (code, text))
    print("FAILED %d" % bad if bad else "test_schema PASS")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
