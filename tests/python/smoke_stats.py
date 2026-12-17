#!/usr/bin/env python3
"""Server gate: GET /stats in quartz/server/quartz_server.py, without an engine.

The gate of this change is this file (the change sits on top of the access key, the
static route and Basic): The endpoint reads sysfs, /proc and the server's own counters, so the test points
`DRM_ROOT` and `PROC_ROOT` at a **fake tree**: the card and host readers are judged on their
shape, on labels, on conversions and on missing files — not on one machine's hardware. No
model, no GPU, no rebuild: the Handler is driven with a stub engine.

    python3 tests/python/smoke_stats.py [path/to/quartz/server/quartz_server.py]

Default: quartz/server/quartz_server.py in this repository.
Exit 0 = every case passed; exit 1 = at least one failed, with the case named.
"""
import base64
import http.client
import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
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


def request(port, method, path, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def fake_drm(root):
    """The sysfs shape of a 2x MI50 gfx906 box: `cardN/device` and `renderD12N/device` are **symlinks to the
    same PCI device**, so a reader that walks names sees each card twice (measured on such a box:
    four entries for two MI50). Cards here: a normal one (junction 61,4 over edge 44,0, cap in
    hwmon, draw 158 W), one whose only sensor is edge and whose cap uses the older name, one
    answering the kernel's `auto`, and one with an empty device dir."""
    def pci(dirpath, temps, busy="37", used=str(25 * 1024 * 1024 * 1024), total=str(34 * 1024 * 1024 * 1024),
            cap=None, draw=None, dev_cap=None):
        """A PCI device directory: what both the card node and the render node point at."""
        os.makedirs(dirpath, exist_ok=True)
        for f, v in (("gpu_busy_percent", busy), ("mem_info_vram_used", used), ("mem_info_vram_total", total)):
            write(os.path.join(dirpath, f), v + "\n")
        if dev_cap:
            write(os.path.join(dirpath, "power_cap"), dev_cap + "\n")
        hw = os.path.join(dirpath, "hwmon", "hwmon2")
        os.makedirs(hw, exist_ok=True)
        for i, (label, milli) in enumerate(temps, start=1):
            write(os.path.join(hw, "temp%d_input" % i), str(milli))
            if label is not None:
                write(os.path.join(hw, "temp%d_label" % i), label)
        if cap:
            write(os.path.join(hw, "power1_cap"), cap + "\n")
        if draw:
            write(os.path.join(hw, "power1_input"), draw + "\n")

    def node(name, target):
        """A drm node whose `device` entry points at a PCI device (a real dir, or nothing)."""
        os.makedirs(os.path.join(root, name), exist_ok=True)
        if target is None:
            os.makedirs(os.path.join(root, name, "device"), exist_ok=True)
        else:
            os.symlink(target, os.path.join(root, name, "device"))

    pci(os.path.join(root, "pci0", "0000:03:00.0"),
        [("edge", 44000), ("junction", 61400)], cap="100000000", draw="158000000")
    pci(os.path.join(root, "pci0", "0000:04:00.0"), [("edge", 52000)], dev_cap="120000000")
    pci(os.path.join(root, "pci0", "0000:05:00.0"), [(None, 0)], busy="auto", used="auto")

    node("card0", "../pci0/0000:03:00.0")
    node("renderD128", "../pci0/0000:03:00.0")      # the same card, seen through a render node
    node("card1", "../pci0/0000:04:00.0")
    node("renderD129", "../pci0/0000:04:00.0")
    node("card2", "../pci0/0000:05:00.0")
    node("card3", None)                             # a card with no readable files
    write(os.path.join(root, "not-a-card"), "x")
    return root


def fake_proc(root):
    write(os.path.join(root, "meminfo"),
          "MemTotal:       98304000 kB\nMemFree:   100 kB\nMemAvailable:   49152000 kB\nSwapTotal: 0 kB\n")
    # measured on such a box: the model's footprint is VmRSS (22,23 GB for a 35B MoE); quartz does
    # not lock or pin, so both counters read 0 and 0 is the truth, not a missing reading
    write(os.path.join(root, "self", "status"),
          "Name:\tpython3\nState:\tS (sleeping)\nVmSize:\t80578484 kB\nVmRSS:\t23304744 kB\n"
          "VmLck:\t0 kB\nVmPin:\t0 kB\n")
    # field 22 of /proc/self/stat is the start time in clock ticks; the comm field is in parens
    write(os.path.join(root, "self", "stat"), "4242 (python3) S 1 4242 0 0 -1 4194560 " + "0 " * 19 + "12345 " + "0 " * 30)
    write(os.path.join(root, "uptime"), "5000.25 19000.00\n")
    return root


def fake_st(n_prompt=100, n_gen=50, prefill_ms=200.0, decode_ms=1000.0, n_cached=33,
            decode_cycles=25, decode_tok=50, stop=1, dspine=0):
    return SimpleNamespace(prefill_ms=prefill_ms, decode_ms=decode_ms, n_prompt=n_prompt,
                           n_gen=n_gen, prefill_cycles=1, decode_cycles=decode_cycles,
                           decode_tok=decode_tok, stop=stop, n_cached=n_cached, dspine=dspine,
                           wide_cycles=0, req_id=0, n_switch=0, sw_mtp_ms=0.0, sw_df_ms=0.0, sw_catch_ms=0.0)


def main():
    server_py = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SERVER
    if not os.path.exists(server_py):
        print("no server file at %s" % server_py)
        return 1
    q = load_server(server_py)

    if not hasattr(q, "stats_json"):
        print("FAIL: %s has no stats endpoint (patch 0004 not applied)" % server_py)
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        q.DRM_ROOT = fake_drm(os.path.join(tmp, "drm"))
        q.PROC_ROOT = fake_proc(os.path.join(tmp, "proc"))
        trace = os.path.join(tmp, "run-a2-qwen4-256k")
        os.makedirs(trace, exist_ok=True)
        for n in range(7):
            write(os.path.join(trace, "trace-%d.json" % n), "{}")
            os.utime(os.path.join(trace, "trace-%d.json" % n), (1000 + n, 1000 + n))
        q.TRACE = trace

        q.Handler.args = SimpleNamespace(tp=2, lib="/work/build/bin/libquartz.so")
        q.Handler.eng = SimpleNamespace(arch="qwen4exp", max_ctx=262144,
                                        info=SimpleNamespace(name=b"Qwen4-35B-A3B", vision=0, dspine=1),
                                        drafter_name=lambda st: "mtp",
                                        # a library that predates the scheduler / KV accessors:
                                        # the server asks, the engine answers null, /stats keeps null
                                        sched_stats=lambda: (None, None),
                                        kv_stats=lambda: (None, None))
        q.Handler.model_id = "quartz-qwen4-35b-a3b"
        q.Handler.key = KEY

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), q.Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        port = httpd.server_address[1]
        auth = {"Authorization": "Bearer %s" % KEY}

        code, head, body = request(port, "GET", "/stats")
        check("GET /stats without a key is a 401", code == 401, "got %s" % code)

        code, head, body = request(port, "GET", "/stats", auth)
        check("GET /stats with a key is a 200", code == 200, "got %s" % code)
        check("the answer is json", head.get("content-type") == "application/json",
              "got %r" % head.get("content-type"))
        d = json.loads(body)
        want = ["model", "run", "trace_dir", "trace_files", "in_flight", "queued", "live",
                "ctx", "last", "totals", "gpu", "host", "uptime_s", "pid", "lib", "key"]
        check("every planned field is in the answer", all(k in d for k in want),
              "missing %s" % [k for k in want if k not in d])
        check("the key's value is never in the answer", KEY not in body.decode("utf-8", "replace"),
              "the endpoint leaked the key")
        check("the key is reported as present, without its value", d["key"] == {"set": True},
              "got %r" % d["key"])

        check("the model block carries id, arch, ctx, vision, dspine",
              d["model"]["id"] == "quartz-qwen4-35b-a3b" and d["model"]["arch"] == "qwen4exp"
              and d["model"]["max_ctx"] == 262144 and d["model"]["vision"] is False
              and d["model"]["dspine"] is True, "got %r" % d["model"])
        # an attached projector is the live state, and the load-time info snapshot is not:
        # main() attaches --mmproj after qz_model_info_get, so a server that serves pictures
        # would read vision:false on the snapshot alone (measured on such a box: the image
        # path worked while the field, and the UI's image control, said false)
        q.Handler.eng.vision = True
        code, _, body = request(port, "GET", "/stats", auth)
        check("an attached projector turns model.vision, with the info snapshot still at 0",
              code == 200 and json.loads(body)["model"]["vision"] is True,
              "got %r" % json.loads(body)["model"])
        q.Handler.eng.vision = False
        code, _, body = request(port, "GET", "/stats", auth)
        check("detached again: the field is false, so the UI closes the image path on fact",
              code == 200 and json.loads(body)["model"]["vision"] is False,
              "got %r" % json.loads(body)["model"])
        q.Handler.eng.info.vision = 1
        code, _, body = request(port, "GET", "/stats", auth)
        check("an arch with its own encoder in at load reads true on the snapshot too",
              code == 200 and json.loads(body)["model"]["vision"] is True,
              "got %r" % json.loads(body)["model"])
        q.Handler.eng.info.vision = 0
        check("the run label is the trace directory's name, and the field is `run`",
              d["run"] == "run-a2-qwen4-256k" and "arm" not in d, "got %r" % d.get("run"))
        check("the five newest traces, newest first",
              d["trace_files"] == ["trace-6.json", "trace-5.json", "trace-4.json",
                                   "trace-3.json", "trace-2.json"], "got %r" % d["trace_files"])
        check("a scheduler call that answers null (a library before the accessors) keeps the rule: null, not a guess",
              d["queued"] is None, "got %r" % d["queued"])

        # the accessor era: the scheduler's depth, its running count, and the engine's real
        # KV residency become numbers the monitor can show — measured on a 2x MI50 box (17.12.):
        # peaks queued 2 / running 8 under eight streams, kv_resident rising in 64-row page steps
        q.Handler.eng.sched_stats = lambda: (2, 1)
        q.Handler.eng.kv_stats = lambda: (12288, 262144)
        code, _, body = request(port, "GET", "/stats", auth)
        d2 = json.loads(body)
        check("with the accessors on the library, queued and live.running are the scheduler's own counts",
              code == 200 and d2["queued"] == 2 and d2["live"].get("running") == 1,
              "got %r / %r" % (d2["queued"], d2["live"].get("running")))
        check("the engine's real KV residency rides in the ctx block beside the window's rows",
              d2["ctx"]["kv_resident"] == 12288 and d2["ctx"]["kv_pct"] == 4.69,
              "got %r" % d2["ctx"])
        q.Handler.eng.sched_stats = lambda: (None, None)
        q.Handler.eng.kv_stats = lambda: (None, None)
        code, _, body = request(port, "GET", "/stats", auth)
        d3 = json.loads(body)
        check("a scheduler answering null drops running from live and keeps kv null: the rule survives the accessor",
              d3["queued"] is None and "running" not in d3["live"]
              and d3["ctx"]["kv_resident"] is None, "got %r / %r" % (d3["queued"], d3["ctx"]))
        check("with no request yet the context block answers null and says so",
              d["ctx"] == {"used": None, "source": None, "streams": [], "max_ctx": 262144,
                            "pct": None, "kv_resident": None, "kv_pct": None}, "got %r" % d["ctx"])

        # ---- the cards, from the fake tree
        by = {c["card"]: c for c in d["gpu"]}
        check("a render node is not a second card (its device symlinks to card0)",
              set(by) == {"card0", "card1", "card2", "card3"}, "got %s" % sorted(by))
        check("the card keeps its own name, not the render node's",
              not any(k.startswith("renderD") for k in by), "got %s" % sorted(by))
        check("junction wins over edge", by["card0"]["temp_label"] == "junction"
              and by["card0"]["temp_c"] == 61.4, "got %r" % by["card0"])
        check("both readings stay in temps",
              sorted(t["label"] for t in by["card0"]["temps"]) == ["edge", "junction"],
              "got %r" % by["card0"]["temps"])
        check("with no junction label the highest reading is named",
              by["card1"]["temp_label"] == "edge" and by["card1"]["temp_c"] == 52.0,
              "got %r" % by["card1"])
        check("bytes become MiB", by["card0"]["vram_used_mib"] == 25600
              and by["card0"]["vram_total_mib"] == 34816, "got %r" % by["card0"])
        check("microwatts become watts, from the hwmon path",
              by["card0"]["power_cap_w"] == 100.0, "got %r" % by["card0"]["power_cap_w"])
        check("the draw is reported beside the cap (a cap is a soft target)",
              by["card0"]["power_input_w"] == 158.0, "got %r" % by["card0"]["power_input_w"])
        check("the older device/power_cap name is the fallback",
              by["card1"]["power_cap_w"] == 120.0 and by["card1"]["power_input_w"] is None,
              "got %r" % by["card1"])
        check("no power file at all: both null",
              by["card2"]["power_cap_w"] is None and by["card2"]["power_input_w"] is None,
              "got %r" % by["card2"])
        check("busy percent is a number", by["card0"]["busy_pct"] == 37, "got %r" % by["card0"]["busy_pct"])
        c2 = by["card2"]
        check("the kernel's 'auto' is null, not zero",
              c2["busy_pct"] is None and c2["power_cap_w"] is None and c2["vram_used_mib"] is None,
              "got %r" % c2)
        check("a reading of 0 stays 0 (it is a value, not a gap)", c2["temp_c"] == 0.0,
              "got %r" % c2["temp_c"])
        c3 = by["card3"]
        check("a card with no readable files answers all null, no exception",
              all(c3[k] is None for k in ("busy_pct", "vram_used_mib", "vram_total_mib", "temp_c")),
              "got %r" % c3)

        # ---- the host, from the fake /proc
        h = d["host"]
        check("MemTotal and MemAvailable are read as GB",
              h["mem_total_gb"] == 93.75 and h["mem_available_gb"] == 46.88, "got %r" % h)
        check("the model's host footprint is VmRSS (quartz locks nothing)",
              h["rss_gb"] == 22.23, "got %r" % h)
        check("the lock counters are reported as 0, not as a gap",
              h["locked_gb"] == 0.0 and h["pinned_gb"] == 0.0, "got %r" % h)
        check("uptime is seconds since the process started",
              d["uptime_s"] is not None and d["uptime_s"] > 4000 and d["uptime_s"] < 5001,
              "got %r" % d["uptime_s"])
        check("the pid and the library name are reported",
              d["pid"] == os.getpid() and d["lib"] == "libquartz.so",
              "got %r / %r" % (d["pid"], d["lib"]))

        # ---- in_flight: the counter around the generate call
        check("no request: in_flight is 0", d["in_flight"] == 0, "got %r" % d["in_flight"])
        with q.gen_slot():
            inside = json.loads(request(port, "GET", "/stats", auth)[2])
        check("a request in flight is visible while it runs", inside["in_flight"] == 1,
              "got %r" % inside["in_flight"])
        after = json.loads(request(port, "GET", "/stats", auth)[2])
        check("the counter comes back down", after["in_flight"] == 0, "got %r" % after["in_flight"])

        # ---- live: the counters the emit callback feeds. Progress is off on a box where a
        # full run showed streams 1 and decode_tps 0 — a monitor built on Progress alone
        # watches an idling engine.
        key = "live-test"
        q.live_open(key, 1000)
        try:
            q.live_note(key, 1)                    # the prefill's token: out of the rate
            for _ in range(19):
                q.live_note(key, 2)
                time.sleep(0.01)                   # emit batches arrive over time, not at once
            got = q.live_numbers()
            check("a decoding stream is counted and its rate computed (prefill token excluded)",
                  got["streams"] == 1 and got["decoding"] == 1 and 180.0 < got["decode_tps"] < 240.0,
                  "got %r" % got)
            check("the progress printer's count stays visible beside it",
                  got.get("progress_streams") == 0, "got %r" % got)
            inside = json.loads(request(port, "GET", "/stats", auth)[2])
            check("the live block reaches the endpoint", inside["live"]["decoding"] == 1,
                  "got %r" % inside["live"])
            check("a running request's window is its prompt rows plus its emitted rows",
                  inside["ctx"]["source"] == "live" and inside["ctx"]["used"] == 1039
                  and inside["ctx"]["streams"] == [{"prompt_n": 1000, "gen_n": 39, "tokens": 1039}],
                  "got %r" % inside["ctx"])
            check("the fill is a share of the model's own ceiling",
                  inside["ctx"]["max_ctx"] == 262144 and inside["ctx"]["pct"] == 0.4,
                  "got %r" % inside["ctx"])
        finally:
            q.live_close(key)
        got = q.live_numbers()
        check("a closed request leaves no phantom stream",
              got["streams"] == 0 and got["decoding"] == 0, "got %r" % got)

        # A row that stopped calling back: the request runs, nothing decodes into the window.
        q.live_open("stale")
        q.live_note("stale", 1)
        q.live_note("stale", 5)
        with q.LIVE["mu"]:
            q.LIVE["by"]["stale"]["t0"] = time.time() - 40
            q.LIVE["by"]["stale"]["t1"] = time.time() - 30
        try:
            got = q.live_numbers()
            check("a stream that went silent is held but not decoding",
                  got["streams"] == 1 and got["decoding"] == 0, "got %r" % got)
            check("a stream that went silent still fills the window: it holds rows",
                  q.ctx_numbers(262144)["used"] == 6, "got %r" % q.ctx_numbers(262144))
        finally:
            q.live_close("stale")

        # ---- ctx: the window's fill, summed over the streams the engine holds
        q.live_open("ctx-two", 100)
        q.live_note("ctx-two", 7)
        q.live_open("ctx-three", 0)
        q.live_note("ctx-three", 3)
        try:
            got = q.ctx_numbers(262144)
            check("two streams in flight: the fill is summed and each stream is named",
                  got["used"] == 110 and len(got["streams"]) == 2 and got["source"] == "live",
                  "got %r" % got)
            check("a row opened without a prompt length counts its emitted rows, not a guess",
                  any(r["prompt_n"] == 0 and r["tokens"] == 3 for r in got["streams"]), "got %r" % got)
        finally:
            q.live_close("ctx-two")
            q.live_close("ctx-three")

        with q.live_slot("slot-prompt", 4096):
            got = q.ctx_numbers(262144)
        check("the slot carries the prompt length the generate call passed",
              got["source"] == "live" and got["used"] == 4096
              and got["streams"] == [{"prompt_n": 4096, "gen_n": 0, "tokens": 4096}], "got %r" % got)
        empty = q.ctx_numbers(None)
        check("no ceiling, nothing in flight, nothing finished: pct and used are null, not 0",
              empty["pct"] is None and empty["max_ctx"] is None and empty["used"] is None
              and empty["source"] is None, "got %r" % empty)

        # live_slot must close on an exception too — an engine error leaves no phantom stream.
        try:
            with q.live_slot("boom"):
                q.live_note("boom", 3)
                raise RuntimeError("the engine path raised")
        except RuntimeError:
            pass
        check("live_slot closes on an exception (Progress.held's shape)",
              q.live_numbers()["streams"] == 0, "got %r" % q.live_numbers())

        # ---- the accumulators: _summary is the single place a finished request reports
        h0 = object.__new__(q.Handler)
        q.STATS["totals"]["requests"] = 0
        q.STATS["totals"]["gen_tokens"] = 0
        q.STATS["last"] = None
        h0._summary(fake_st(), "length", False, "chatcmpl-test1")
        h0._summary(fake_st(n_prompt=20, n_gen=5, prefill_ms=50.0, decode_ms=100.0, n_cached=0,
                            decode_cycles=2, decode_tok=5, stop=3), "stop", True, "chatcmpl-test2")
        d = json.loads(request(port, "GET", "/stats", auth)[2])
        t = d["totals"]
        check("totals count requests and rows", t["requests"] == 2
              and t["prompt_tokens"] == 120 and t["gen_tokens"] == 55, "got %r" % t)
        check("totals add up prefill and decode seconds",
              t["prefill_s"] == 0.25 and t["decode_s"] == 1.1, "got %r" % t)
        check("a client that left counts as aborted, not as an error",
              t["aborted"] == 1 and t["errors"] == 0, "got %r" % t)
        check("cache-hit rows accumulate", t["cache_hit_tokens"] == 33, "got %r" % t)
        last = d["last"]
        check("last names the request and its stop reason",
              last["rid"] == "chatcmpl-test2" and last["stop"] == "client gone", "got %r" % last)
        check("last carries the timings of that request",
              last["predicted_n"] == 5 and last["cache_n"] == 0 and last["prompt_ms"] == 50.0,
              "got %r" % last)
        check("prefill_tps is named for the last request, not a live rate",
              d["live"].get("prefill_tps") == 400.0, "got %r" % d["live"])
        check("tokens_per_round comes from the last request too",
              d["live"].get("tokens_per_round") == 2.5, "got %r" % d["live"])
        check("nothing in flight: the last request's window is reported and named as such",
              d["ctx"]["source"] == "last" and d["ctx"]["used"] == 25
              and d["ctx"]["streams"] == [] and d["ctx"]["pct"] == 0.01, "got %r" % d["ctx"])
        with q.STATS["mu"]:
            q.STATS["last"] = {"prompt_n": 1081, "cache_n": 900, "predicted_n": 2048}
        cached = q.ctx_numbers(262144)
        check("the window counts cached rows: `last.prompt_n` excludes them, so the fill adds them back",
              cached["used"] == 1081 + 900 + 2048 and cached["source"] == "last"
              and cached["pct"] == 1.54, "got %r" % cached)
        with q.STATS["mu"]:
            q.STATS["last"] = {"prompt_n": 20, "cache_n": 0, "predicted_n": 5}

        # ---- the endpoint without an engine, and with nothing to read
        q.Handler.eng = None
        d = json.loads(request(port, "GET", "/stats", auth)[2])
        check("no engine loaded: the endpoint answers, model is null",
              d["model"] is None and d["totals"] is not None, "got %r" % d["model"])
        check("no engine: no ceiling, so pct is null while the rows are counted",
              d["ctx"]["max_ctx"] is None and d["ctx"]["pct"] is None, "got %r" % d["ctx"])
        q.Handler.eng = SimpleNamespace(arch="qwen4exp", max_ctx=262144,
                                        info=SimpleNamespace(name=b"Qwen4-35B-A3B", vision=0, dspine=1),
                                        drafter_name=lambda st: "mtp",
                                        sched_stats=lambda: (None, None),
                                        kv_stats=lambda: (None, None))
        q.DRM_ROOT = os.path.join(tmp, "absent")
        q.TRACE = os.path.join(tmp, "absent-trace")
        d = json.loads(request(port, "GET", "/stats", auth)[2])
        check("no sysfs, no trace dir: gpu is empty, traces are empty, no crash",
              d["gpu"] == [] and d["trace_files"] == [], "got %r / %r" % (d["gpu"], d["trace_files"]))
        check("the run is still named from the configuration, even when the dir is gone",
              d["run"] == "absent-trace", "got %r" % d["run"])
        os.environ["QZ_RUN"] = "A2-qwen4-256k"
        try:
            d = json.loads(request(port, "GET", "/stats", auth)[2])
            check("QZ_RUN wins over the trace directory's name", d["run"] == "A2-qwen4-256k",
                  "got %r" % d["run"])
        finally:
            os.environ.pop("QZ_RUN")
        q.DRM_ROOT = fake_drm(os.path.join(tmp, "drm2"))

        # X-API-Key and Basic reach the endpoint as every other endpoint does.
        code, _, _ = request(port, "GET", "/stats", {"X-API-Key": KEY})
        check("X-API-Key reaches /stats", code == 200, "got %s" % code)
        blob = base64.b64encode(("quartz:%s" % KEY).encode()).decode()
        code, _, _ = request(port, "GET", "/stats", {"Authorization": "Basic " + blob})
        check("Basic reaches /stats", code == 200, "got %s" % code)
        code, _, _ = request(port, "GET", "/stats?detail=1")
        check("a query string on /stats is a 401, not a 404 (the check runs first)", code == 401,
              "got %s" % code)

        httpd.shutdown()

    # The readers on their own, engine-free.
    check("num() refuses a kernel 'auto'", q.num("auto") is None, "got %r" % q.num("auto"))
    check("num() refuses None", q.num(None) is None, "got %r" % q.num(None))
    check("num() scales and casts", q.num("2097152", 1 / 1048576.0, int) == 2, "got %r" % q.num("2097152", 1 / 1048576.0, int))
    check("read_file() answers None for a missing file", q.read_file("/no/such/file") is None, "")

    failed = [c for c in CASES if not c[1]]
    for name, ok, detail in CASES:
        print("%s  %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "  (%s)" % detail))
    print("\n%d cases, %d failed — %s" % (len(CASES), len(failed), server_py))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
