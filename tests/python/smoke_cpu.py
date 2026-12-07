#!/usr/bin/env python3
"""Server gate: the cpu block of GET /stats, without an engine.

The gate of this change is this file (it extends the /stats answer of the previous
change): `cpu_pct` is a **delta** between two reads of /proc/stat, so the reader is
stateful: the test points `PROC_ROOT` at a fake /proc, writes a `/proc/stat` of its own, and
calls `cpu_numbers()` twice per case. No model, no GPU, no rebuild.

    python3 tests/python/smoke_cpu.py [path/to/quartz/server/quartz_server.py]

Default: quartz/server/quartz_server.py in this repository.
Exit 0 = every case passed; exit 1 = at least one failed, with the case named.
"""
import importlib.util
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_SERVER = os.path.join(REPO, "quartz", "server", "quartz_server.py")

CASES = []


def check(name, ok, detail=""):
    CASES.append((name, ok, detail))


def load_server(path):
    spec = importlib.util.spec_from_file_location("quartz_server_smoke_cpu", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))   # the server imports dialects
    spec.loader.exec_module(mod)
    return mod


def stat_file(mod, root, line):
    with open(os.path.join(root, "stat"), "w") as f:
        f.write(line + "\n" + "cpu0 1 2 3 4 5 6 7 8 9\n" * 3)
    mod.PROC_ROOT = root
    mod.CPU["prev"] = None          # the reader is stateful: a case starts from no previous read


def aggregate(mod, fields):
    """One read of the aggregate line, with the previous read left in place."""
    with open(os.path.join(mod.PROC_ROOT, "stat"), "w") as f:
        f.write("cpu " + " ".join(str(v) for v in fields) + "\ncpu0 1 1 1 1 1 1 1 1 1\n")
    return mod.cpu_numbers()


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SERVER
    mod = load_server(path)
    root = "/tmp/quartz-smoke-cpu-proc"
    os.makedirs(root, exist_ok=True)

    if not hasattr(mod, "cpu_numbers"):
        print("FAIL  the server has no cpu_numbers() — patch 0005 is not applied to " + path)
        return 1

    # 1. The first read: the counter is cumulative since boot, so a single read answers nothing.
    #    The tail fields stay at 0 on purpose: the delta in case 2 is then a clean +100 span.
    stat_file(mod, root, "cpu 1000 200 300 5000 50 0 0 0 3 0")
    first = mod.cpu_numbers()
    check("the first read answers pct null (no delta exists yet)", first["pct"] is None, repr(first))
    check("the core count is answered on the first read",
          first["count"] == os.cpu_count() and isinstance(first["count"], int), repr(first["count"]))
    check("the load fields are in the answer",
          set(["load1", "load5", "load15"]).issubset(first.keys()), repr(sorted(first.keys())))
    check("the load numbers are rounded, not raw floats",
          all(first[k] is None or round(first[k], 2) == first[k]
              for k in ("load1", "load5", "load15")),
          repr([first[k] for k in ("load1", "load5", "load15")]))
    check("the cpu block carries no secret and no unit string",
          set(first.keys()) == {"count", "load1", "load5", "load15", "pct"}, repr(sorted(first.keys())))

    # 2. The delta: the span grows by 100 (75 of it user time) while the idle side grows by 25
    #    — 75 % of the interval was spent on work.
    second = aggregate(mod, [1075, 200, 300, 5025, 50, 0, 0, 0])
    check("the second read answers a percentage", second["pct"] == 75.0, repr(second["pct"]))
    check("the percentage is a number in range", isinstance(second["pct"], float) and 0 <= second["pct"] <= 100,
          repr(second["pct"]))

    # 3. An idle interval: nothing advanced. Division by zero is the classic failure here.
    same = aggregate(mod, [1000, 200, 300, 5010, 65, 10, 20, 5, 3, 0])
    check("an unchanged counter answers null, not 0 and not a crash", same["pct"] is None, repr(same["pct"]))

    # 4. A counter that went backwards (a reboot inside a running server, a namespace oddity):
    #    answering a percentage there would be a number out of thin air.
    stat_file(mod, root, "cpu 1000 200 300 100 5000 10 20 5 3 0")
    mod.cpu_numbers()
    backwards = aggregate(mod, [1000, 200, 300, 50, 40, 10, 20, 5, 3, 0])
    check("a counter that moved backwards answers null", backwards["pct"] is None, repr(backwards["pct"]))

    # 5. Guest time is inside user time in the kernel's accounting. Adding it again pushes a
    #    busy share above 100 % on a virtualised host — the fields are read, never added twice.
    stat_file(mod, root, "cpu 1000 200 300 5000 50 10 20 5 900 900")
    mod.cpu_numbers()
    guest = aggregate(mod, [1100, 200, 300, 5100, 60, 10, 20, 5, 1000, 1000])
    check("guest fields are not added a second time (the share stays <= 100 %)",
          guest["pct"] is not None and guest["pct"] <= 100.0, repr(guest["pct"]))

    # 6. Malformed and missing input: null, never a guess.
    stat_file(mod, root, "cpu0 1000 200 300 5000 50 10 20 5 3 0")
    percpu = mod.cpu_numbers()
    check("a per-core line is never read as the aggregate", percpu["pct"] is None, repr(percpu["pct"]))

    stat_file(mod, root, "cpu 1000 200 300 5000")
    short = mod.cpu_numbers()
    check("a truncated aggregate line answers null", short["pct"] is None, repr(short["pct"]))

    stat_file(mod, root, "cpu 1000 auto 300 5000 50 10 20 5 3 0")
    junk = mod.cpu_numbers()
    check("a kernel 'auto' in the line answers null, not a crash", junk["pct"] is None, repr(junk["pct"]))
    with open(os.path.join(root, "stat"), "w") as f:
        f.write("cpu 1000 auto 300 5000 50 10 20 5 3 0\n")
    junk2 = mod.cpu_numbers()
    check("the same line read twice: the fields that parsed drive the delta, no crash",
          junk2["pct"] is None, repr(junk2["pct"]))

    os.remove(os.path.join(root, "stat"))
    missing = mod.cpu_numbers()
    check("no /proc/stat at all answers null and keeps the core count",
          missing["pct"] is None and missing["count"] == os.cpu_count(), repr(missing))

    # 7. The reader is stateful across calls: that is the point, and the monitor's poll is what
    #    feeds it. A test that forgets to reset CPU["prev"] reads the previous case's delta.
    stat_file(mod, root, "cpu 1 1 1 100 1 1 1 1 1 1")
    mod.cpu_numbers()
    a = aggregate(mod, [1, 1, 1, 140, 1, 1, 1, 1, 1, 1])
    b = aggregate(mod, [1, 1, 1, 180, 1, 1, 1, 1, 1, 1])
    check("each read is the delta against its own predecessor",
          a["pct"] == 0.0 and b["pct"] == 0.0, repr([a["pct"], b["pct"]]))

    failed = [c for c in CASES if not c[1]]
    for name, ok, detail in CASES:
        print(("ok   " if ok else "FAIL ") + name + ("" if ok else "  (" + str(detail) + ")"))
    print("\n%d cases, %d failed — %s" % (len(CASES), len(failed), path))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
