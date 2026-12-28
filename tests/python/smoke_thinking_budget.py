#!/usr/bin/env python3
"""Server gate: --thinking-budget and per-request thinking_budget_tokens in quartz_server.py.

Drives Engine.generate(), Engine.answer(), and HTTP Handler with a fake C library callback
(no model, no GPU, no rebuild) to verify:
- CLI rejects --thinking-budget < -1
- HTTP _validate rejects invalid thinking_budget_tokens / reasoning_budget (-2, bool, str, float)
- Forced close works for both Mistral ([THINK]/[/THINK]) and Qwen (<think>/</think>)
- MTP 2-token callback batches truncate cleanly at the exact budget token
- Both non-streaming and streaming split reasoning_content and content cleanly
- Natural early close under budget is untouched; -1 disables the cap
- Budget reached with no remaining max_tokens room returns finish_reason="length" (HTTP 200)
- Client disconnect skips the continuation pass

    python3 tests/python/smoke_thinking_budget.py [path/to/quartz/server/quartz_server.py]

Exit 0 = every case passed; exit 1 = at least one failed, with the case named.
"""
import ctypes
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
    spec = importlib.util.spec_from_file_location("quartz_server_smoke_tb", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(mod)
    return mod


class FakeLib:
    """Mimics qz_submit/qz_wait/qz_tok_piece using scripted 2-token MTP rounds."""
    def __init__(self, vocab, rounds_script):
        self.vocab = vocab
        self.rounds_script = list(rounds_script)
        self.calls = []
        self._req_id = 0
        self._last = None

    def qz_tok_piece(self, _tok, tid, buf, _cap, _special):
        b = self.vocab[tid]
        buf.value = b
        return len(b)

    def qz_submit(self, _ctx, req_ptr):
        req = req_ptr._obj
        prompt = [req.prompt[i] for i in range(req.n_prompt)]
        self.calls.append({"prompt": prompt, "max_new": req.max_new})
        self._req_id += 1
        self._last = (self._req_id, req)
        return self._req_id

    def qz_abort_id(self, _ctx, _rid):
        pass

    def qz_wait(self, _ctx, _rid, st_ptr):
        rid, req = self._last
        st = st_ptr._obj
        st.req_id = rid
        st.n_prompt = req.n_prompt
        st.n_cached = max(0, req.n_prompt - 1) if len(self.calls) > 1 else 0
        st.prefill_ms = 1.0
        st.decode_ms = 2.0
        st.dspine = 1
        rounds = self.rounds_script.pop(0) if self.rounds_script else []
        gen = 0
        aborted = False
        for batch in rounds:
            arr = (ctypes.c_int32 * len(batch))(*batch)
            gen += len(batch)
            if not req.cb(None, arr, len(batch)):
                aborted = True
                break
        st.n_gen = gen
        st.decode_tok = gen
        st.decode_cycles = max(1, len(rounds))
        st.stop = 3 if aborted else 1
        return 0


class CutLib(FakeLib):
    """Capture the per-round keep count while the request still owns it."""
    def qz_submit_with_cut(self, ctx, req_ptr, keep):
        rid = self.qz_submit(ctx, req_ptr)
        self.calls[-1]["keep"] = keep
        return rid

    def qz_submit_schema(self, ctx, req_ptr, schema, flags, keep):
        rid = self.qz_submit_with_cut(ctx, req_ptr, keep) if keep else self.qz_submit(ctx, req_ptr)
        self.calls[-1]["schema"] = (schema, flags)
        return rid

    def qz_wait(self, ctx, rid, st_ptr):
        rc = super().qz_wait(ctx, rid, st_ptr)
        call = self.calls[-1]
        if "keep" in call:
            call["keep"] = call["keep"]._obj.value
        return rc


def make_engine(q, dialect, vocab, control, rounds_script, think_open_render="PROMPT"):
    eng = q.Engine.__new__(q.Engine)
    eng.schemas = None
    eng.arch = "nemochonk" if dialect.__class__.__name__ == "Mistral" else "qwen4exp"
    eng.dialect = dialect
    eng.L = FakeLib(vocab, rounds_script)
    eng.ctx = 1
    eng.tok = 1
    eng.eog = [99]
    eng.control = dict(control)
    eng.max_ctx = 4096
    eng.vision = False
    eng.img_cache = 128
    eng.info = SimpleNamespace(n_vocab=100)
    eng._reuse_lock = threading.Lock()
    eng._reuse = []
    inv = {v: k for k, v in vocab.items()}
    eng.tokenize = lambda text, special=False: [inv[text.encode()]]
    eng.tokenize_chat_reuse = lambda text: [1, 2]
    eng.tokenize_chat = lambda text: [1, 2]
    eng.render = lambda messages, tools=None, kw=None: think_open_render
    eng.drafter_name = lambda d: "mtp"
    eng.reuse_put = lambda *a, **k: None
    return eng


def post_raw(port, path, obj):
    body = json.dumps(obj).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("POST", path, body=body, headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8", "replace")
    finally:
        conn.close()


def main():
    server_py = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SERVER
    q = load_server(server_py)
    import dialects

    # 1. Fail-closed CLI check
    r = subprocess.run([sys.executable, server_py, "--model", "/nonexistent", "--thinking-budget", "-2"],
                       capture_output=True, text=True)
    check("cli rejects --thinking-budget -2",
          r.returncode == 2 and "--thinking-budget" in r.stderr,
          "rc=%d err=%r" % (r.returncode, r.stderr.strip()))

    vocab = {
        1: b"P", 2: b"Q",
        10: b"[THINK]", 11: b"[/THINK]",
        12: b"<think>", 13: b"</think>",
        20: b"a ", 21: b"b ", 22: b"c ", 23: b"d ",
        24: b"use `", 25: b"` ok ",
        30: b"ANS", 31: b"!",
    }
    ctrl_m = {10: b"[THINK]", 11: b"[/THINK]"}
    ctrl_q = {12: b"<think>", 13: b"</think>"}

    # 2. HTTP validation checks (fail-closed)
    eng = make_engine(q, dialects.Mistral(), vocab, ctrl_m, [])
    q.Handler.eng = eng
    q.Handler.model_id = "quartz-smoke"
    q.Handler.key = None
    q.Handler.args = SimpleNamespace(temp=0.0, top_k=64, top_p=1.0, min_p=0.0,
                                     reasoning_effort="high", thinking_budget=-1, progress=0)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), q.Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        for bad in (-2, True, "10", 1.5):
            st, _ = post_raw(port, "/v1/chat/completions",
                             {"messages": [{"role": "user", "content": "hi"}], "thinking_budget_tokens": bad})
            check("http rejects thinking_budget_tokens=%r" % (bad,), st == 400, "st=%s" % st)
        st, _ = post_raw(port, "/v1/chat/completions",
                         {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"reasoning_budget": -2}})
        check("http rejects chat_template_kwargs.reasoning_budget=-2", st == 400, "st=%s" % st)

        # 3. Non-stream Mistral forced close with 2-token MTP batch boundary (budget=3 cuts mid-batch [22, 23] at 22)
        eng.L = FakeLib(vocab, [
            [[10, 20], [21, 22], [23]],    # pass 1: [THINK] + "a " + "b " + "c " (hits budget=3 on 22)
            [[30, 31]],                    # pass 2: "ANS!"
        ])
        st, raw = post_raw(port, "/v1/chat/completions",
                           {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20, "thinking_budget_tokens": 3})
        d = json.loads(raw)
        ch = d["choices"][0]
        check("non-stream mistral forced close splits reasoning and content",
              st == 200 and ch["finish_reason"] == "stop"
              and ch["message"]["reasoning_content"] == "a b c "
              and ch["message"]["content"] == "ANS!",
              "st=%s ch=%r" % (st, ch))
        check("mtp 2-token truncation passes exact prefix + [/THINK] to pass 2",
              len(eng.L.calls) == 2 and eng.L.calls[1]["prompt"] == [1, 2, 10, 20, 21, 22, 11],
              "calls=%r" % (eng.L.calls,))

        # 4. Streaming Mistral forced close splits delta.reasoning_content and delta.content
        eng.L = FakeLib(vocab, [
            [[10, 20], [21, 22]],
            [[30, 31]],
        ])
        st, raw = post_raw(port, "/v1/chat/completions",
                           {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20,
                            "stream": True, "thinking_budget_tokens": 2})
        r_parts, c_parts, fr = [], [], None
        for line in raw.splitlines():
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            c0 = ev["choices"][0]
            if c0.get("delta", {}).get("reasoning_content"):
                r_parts.append(c0["delta"]["reasoning_content"])
            if c0.get("delta", {}).get("content"):
                c_parts.append(c0["delta"]["content"])
            if c0.get("finish_reason"):
                fr = c0["finish_reason"]
        check("streaming mistral forced close emits reasoning then content",
              st == 200 and fr == "stop" and "".join(r_parts) == "a b " and "".join(c_parts) == "ANS!",
              "st=%s fr=%r r=%r c=%r" % (st, fr, "".join(r_parts), "".join(c_parts)))

        # 5. Natural early close under budget does not inject extra close or run pass 2
        eng.L = FakeLib(vocab, [
            [[10, 20], [11, 30]],
        ])
        st, raw = post_raw(port, "/v1/chat/completions",
                           {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20, "thinking_budget_tokens": 10})
        d = json.loads(raw)
        check("natural close under budget stays single-pass",
              st == 200 and len(eng.L.calls) == 1
              and d["choices"][0]["message"]["reasoning_content"] == "a "
              and d["choices"][0]["message"]["content"] == "ANS",
              "calls=%d msg=%r" % (len(eng.L.calls), d["choices"][0]["message"]))

        # 6. Budget=0 closes immediately after [THINK]
        eng.L = FakeLib(vocab, [
            [[10, 20]],
            [[30]],
        ])
        st, raw = post_raw(port, "/v1/chat/completions",
                           {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20, "thinking_budget_tokens": 0})
        d = json.loads(raw)
        check("budget=0 closes right after [THINK] with 0 reasoning tokens",
              st == 200 and len(eng.L.calls) == 2 and eng.L.calls[1]["prompt"] == [1, 2, 10, 11]
              and d["choices"][0]["message"]["content"] == "ANS",
              "calls=%r msg=%r" % (eng.L.calls, d["choices"][0]["message"]))

        # 7. Budget reached with no room left for answer returns HTTP 200 finish_reason=length (not dropped)
        eng.L = FakeLib(vocab, [
            [[10, 20], [21, 22]],
        ])
        st, raw = post_raw(port, "/v1/chat/completions",
                           {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "thinking_budget_tokens": 3})
        d = json.loads(raw)
        check("no room left after budget returns HTTP 200 length",
              st == 200 and d["choices"][0]["finish_reason"] == "length" and len(eng.L.calls) == 1,
              "st=%s fr=%r calls=%d" % (st, d["choices"][0]["finish_reason"], len(eng.L.calls)))

        # 8. Unlimited (-1) overrides server default --thinking-budget
        q.Handler.args.thinking_budget = 2
        eng.L = FakeLib(vocab, [
            [[10, 20], [21, 22], [11, 30]],
        ])
        st, raw = post_raw(port, "/v1/chat/completions",
                           {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20, "thinking_budget_tokens": -1})
        d = json.loads(raw)
        check("per-request thinking_budget_tokens=-1 disables server default",
              st == 200 and len(eng.L.calls) == 1 and d["choices"][0]["message"]["reasoning_content"] == "a b c ",
              "calls=%d msg=%r" % (len(eng.L.calls), d["choices"][0]["message"]))

        # 9. Qwen dialect (think_open=True in prompt) closes with </think>
        qeng = make_engine(q, dialects.Qwen4(), vocab, ctrl_q, [
            [[20, 21], [22, 23]],
            [[30, 31]],
        ], think_open_render="PROMPT<think>\n")
        q.Handler.eng = qeng
        q.Handler.args.thinking_budget = 2
        st, raw = post_raw(port, "/v1/chat/completions",
                           {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20})
        d = json.loads(raw)
        check("qwen dialect (think_open=True) closes with </think> and answers",
              st == 200 and len(qeng.L.calls) == 2 and qeng.L.calls[1]["prompt"] == [1, 2, 20, 21, 13]
              and d["choices"][0]["message"]["reasoning_content"] == "a b"
              and d["choices"][0]["message"]["content"] == "ANS!",
              "calls=%r msg=%r" % (qeng.L.calls, d["choices"][0]["message"]))

        # The first token of a two-token MTP round hits the budget. A closing
        # tag alone would fill the remaining room, so there is no second pass.
        qeng.L = FakeLib(vocab, [[[20], [21, 22]]])
        st, raw = post_raw(port, "/v1/chat/completions",
                           {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3,
                            "thinking_budget_tokens": 2, "return_tokens": True})
        d = json.loads(raw)
        check("qwen counts only the kept tokens when a budget cuts the last round",
              st == 200 and len(qeng.L.calls) == 1 and d["choices"][0]["finish_reason"] == "length"
              and d["tokens"] == [20, 21] and d["usage"]["completion_tokens"] == 2
              and d["usage"]["total_tokens"] == 4 and d["timings"]["predicted_n"] == 2,
              "response=%r" % d)

        # The callback requests a checkpoint only on a forced close. The count is
        # within the final round, excluding any overshoot, even for wide rounds.
        for model, e, opening, close in (("qwen", qeng, [], 13), ("mistral", eng, [10], 11)):
            q.Handler.eng = e
            e.L = CutLib(vocab, [[opening + [20], [21, 22, 23, 30]], [[30, 31]]])
            req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20,
                   "thinking_budget_tokens": 3, "return_tokens": True}
            st, raw = post_raw(port, "/v1/chat/completions", req)
            ids = opening + [20, 21, 22, close]
            check(model + " checkpoints exactly the kept prefix of a wide round",
                  st == 200 and json.loads(raw)["tokens"] == ids + [30, 31]
                  and e.L.calls == [{"prompt": [1, 2], "max_new": 20, "keep": 2},
                                    {"prompt": [1, 2] + ids, "max_new": 20 - len(ids)}],
                  "calls=%r" % (e.L.calls,))

            # The close arrives one token below budget. The answer then runs
            # past the nominal limit, still in the original generate call.
            e.L = CutLib(vocab, [[opening + [20], [21, close, 30], [31]]])
            st, raw = post_raw(port, "/v1/chat/completions", req)
            d = json.loads(raw)
            check(model + " natural close keeps the full answer in a single pass",
                  st == 200 and d["tokens"] == opening + [20, 21, close, 30, 31]
                  and d["choices"][0]["message"]["content"] == "ANS!"
                  and d["choices"][0]["finish_reason"] == "stop"
                  and e.L.calls == [{"prompt": [1, 2], "max_new": 20, "keep": 0}],
                  "calls=%r" % (e.L.calls,))

        q.Handler.eng = qeng
        # 10. Qwen quoted `</think>` inside reasoning stays in thinking until budget hits
        qeng.L = FakeLib(vocab, [
            [[24, 13], [25, 20], [21]],
            [[30]],
        ])
        q.Handler.args.thinking_budget = 3
        st, raw = post_raw(port, "/v1/chat/completions",
                           {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20})
        d = json.loads(raw)
        check("qwen quoted </think> does not end budget tracking",
              st == 200 and len(qeng.L.calls) == 2 and qeng.L.calls[1]["prompt"] == [1, 2, 24, 13, 25, 20, 13]
              and d["choices"][0]["message"]["content"] == "ANS",
              "calls=%r msg=%r" % (qeng.L.calls, d["choices"][0]["message"]))

        # An inserted tag is always a boundary, even in unfinished inline code.
        qeng.L = FakeLib(vocab, [[[24, 21]], [[30]]])
        st, raw = post_raw(port, "/v1/chat/completions",
                           {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 6,
                            "thinking_budget_tokens": 1, "return_tokens": True})
        d = json.loads(raw)
        check("qwen budget after a backtick keeps the answer out of reasoning",
              st == 200 and d["tokens"] == [24, 13, 30]
              and d["choices"][0]["message"]["reasoning_content"] == "use `"
              and d["choices"][0]["message"]["content"] == "ANS", "response=%r" % d)

        # 11. Qwen think_open=True with budget=0 skips pass 1 and emits 0 reasoning tokens
        qeng.L = FakeLib(vocab, [
            [[30, 31]],
        ])
        st, raw = post_raw(port, "/v1/chat/completions",
                           {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20, "thinking_budget_tokens": 0})
        d = json.loads(raw)
        check("qwen think_open=True with budget=0 closes immediately in one pass",
              st == 200 and len(qeng.L.calls) == 1 and qeng.L.calls[0]["prompt"] == [1, 2, 13]
              and d["choices"][0]["message"]["reasoning_content"] == ""
              and d["choices"][0]["message"]["content"] == "ANS!"
              and d["usage"]["prompt_tokens"] == 2 and d["usage"]["completion_tokens"] == 3,
              "calls=%r d=%r" % (qeng.L.calls, d))

        # 12. Explicit stop string inside thinking wins over thinking budget (single pass)
        q.Handler.eng = eng
        q.Handler.args.thinking_budget = -1
        eng.L = FakeLib(vocab, [
            [[10, 20], [21, 22]],
        ])
        st, raw = post_raw(port, "/v1/chat/completions",
                           {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20,
                            "stop": ["b "], "thinking_budget_tokens": 2})
        d = json.loads(raw)
        check("stop string inside thinking wins over budget without pass 2",
              st == 200 and len(eng.L.calls) == 1 and d["choices"][0]["finish_reason"] == "stop"
              and d["choices"][0]["message"]["reasoning_content"] == "a ",
              "calls=%r ch=%r" % (eng.L.calls, d["choices"][0]))

        eng.L = CutLib(vocab, [[[10, 20, 21]]])
        _, _, _, fin = eng.answer([1, 2], 20, lambda _s: False, think_budget=1,
                                  special=eng.dialect.output_specials(False, None))
        check("disconnect at the cap skips both checkpoint and continuation",
              fin == "stop" and len(eng.L.calls) == 1 and eng.L.calls[0].get("keep") == 0)

        # A schema survives the continuation, but only the first submission
        # can open reasoning. A tool call remains possible in the answer.
        eng.L = CutLib(vocab, [[[10, 20, 21]], [[30, 31]]])
        _, ids, _, fin = eng.answer([1, 2], 20, lambda _: True, think_budget=1, special=True,
                                    schema=(123, q.SCHEMA_THINK | q.SCHEMA_TOOLS))
        check("schema cut preserves the handle, tool permission and exact checkpoint",
              fin == "stop" and ids == [10, 20, 11, 30, 31] and eng.L.calls[0]["keep"] == 2
              and [c["schema"] for c in eng.L.calls] == [(123, q.SCHEMA_THINK | q.SCHEMA_TOOLS),
                                                         (123, q.SCHEMA_TOOLS)], repr(eng.L.calls))

        qeng.L = CutLib(vocab, [[[30, 31]]])
        _, ids, _, fin = qeng.answer([1, 2], 20, lambda _: True, think_budget=0, think_open=True,
                                     special=True, schema=(124, q.SCHEMA_IN_THINK))
        check("pre-opened schema with zero budget starts directly in the answer",
              fin == "stop" and ids == [13, 30, 31] and qeng.L.calls[0]["schema"] == (124, 0))

        qeng.L = CutLib(vocab, [[[24, 13], [30, 31]]])
        text, ids, _, fin = qeng.answer([1, 2], 20, lambda _: True, think_budget=10, think_open=True,
                                        special=True, schema=(125, q.SCHEMA_IN_THINK))
        check("a schema closes on the control token even after a backtick",
              fin == "stop" and len(qeng.L.calls) == 1 and qeng.dialect.BUDGET_END in text
              and ids == [24, 13, 30, 31])

        eng.L = CutLib(vocab, [[[30, 31]]])
        text, _, _, fin = eng.generate([1, 2], 20, lambda _: True, stop_strings=["!"], schema=(126, 0))
        check("an interrupted schema has a distinct finish reason", fin == "stop_string" and text == "ANS")

        # 13. Client disconnect during pass 1 (on_text returns False) skips pass 2
        eng.L = FakeLib(vocab, [
            [[10, 20], [21, 22]],
            [[30]],
        ])
        text, ids, st_obj, fin = eng.answer([1, 2], 20, lambda _s: False, think_open=False, think_budget=2,
                                            special=eng.dialect.output_specials(False, None))
        check("client disconnect during pass 1 skips pass 2",
              len(eng.L.calls) == 1 and fin == "stop",
              "calls=%d fin=%r" % (len(eng.L.calls), fin))

        # 14. chat_template_kwargs works and top-level thinking_budget_tokens wins
        seen_kw = []
        orig_render = eng.render
        eng.render = lambda messages, tools=None, kw=None: (seen_kw.append(dict(kw or {})), "PROMPT")[1]
        try:
            eng.L = FakeLib(vocab, [
                [[10, 20], [21, 22]],
                [[30]],
            ])
            st, raw = post_raw(port, "/v1/chat/completions",
                               {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20,
                                "chat_template_kwargs": {"reasoning_budget": 1}})
            d = json.loads(raw)
            check("chat_template_kwargs.reasoning_budget applies and is stripped from template kwargs",
                  st == 200 and len(eng.L.calls) == 2 and eng.L.calls[1]["prompt"] == [1, 2, 10, 20, 11]
                  and "reasoning_budget" not in seen_kw[-1],
                  "calls=%r kw=%r" % (eng.L.calls, seen_kw[-1:]))
        finally:
            eng.render = orig_render
    finally:
        srv.shutdown()

    failed = [c for c in CASES if not c[1]]
    for name, ok, detail in CASES:
        print("%-5s %s%s" % ("ok" if ok else "FAIL", name, " (%s)" % detail if detail and not ok else ""))
    print("\n%d cases, %d failed — %s" % (len(CASES), len(failed), server_py))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
