#!/usr/bin/env python3
"""A greedy answer must not depend on the request before it.

    python3 tests/python/resume_check.py [port]

Against a running server with any model: asks each prompt after different predecessors,
which resume from a shared prefix, and compares the token ids. About 30 short requests.
Exit 0 = every answer is the same each time.
"""
import http.client
import json
import sys

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8090
SYSTEM = "You are a careful assistant. Answer briefly."
ASK = ["Name three prime numbers above 100. Answer in one line.", "What is the capital of Peru?",
       "Explain what a mutex is in one sentence.", "Write a haiku about rain."]


def ids(messages, n=24):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    c.request("POST", "/v1/chat/completions", json.dumps(
        {"messages": messages, "max_tokens": n, "temperature": 0, "return_tokens": True}),
        {"content-type": "application/json"})
    d = json.loads(c.getresponse().read())
    return d["tokens"], d["usage"]["prompt_tokens_details"]["cached_tokens"]


def chat(q, system):
    return ([{"role": "system", "content": SYSTEM}] if system else []) + [{"role": "user", "content": q}]


bad = 0
for system in (False, True):
    for q in ASK:
        got = []
        for before in [x for x in ASK if x != q]:
            ids(chat(before, system), 5 + 9 * len(got))
            got.append(ids(chat(q, system)))
        same = all(g[0] == got[0][0] for g in got)
        bad += not same
        print("%s  system %d  cached %s  %s" % ("ok  " if same else "FAIL", system, [g[1] for g in got], q[:40]))
sys.exit(1 if bad else 0)
