# Server gates

These gates need **no model, no GPU and no build**: they drive
`quartz/server/quartz_server.py` with a stub engine, a fake sysfs and a fake
`/proc`, so the server's HTTP surface — who gets in, what a path may reach — is
checked on any machine. The greedy A/B in [`../docs/testing.md`](../docs/testing.md)
cannot see any of it, because that comparison needs a model and two cards.

    python3 tests/python/smoke_auth.py      # the access key: 401 without, 200 with, /health open, the key out of the log
    python3 tests/python/smoke_static.py    # GET / and /static/: type by extension, no-store, and the traversal rule
    python3 tests/python/smoke_basic.py     # HTTP Basic, so a browser can load the UI it is served

Each gate takes the server file as its first argument and defaults to
`quartz/server/quartz_server.py` in this repository. Exit 0 = every case passed;
exit 1 = at least one failed, with the case named. Requirements: python3 with
nothing beyond the standard library.

    python3 tests/python/smoke_stats.py     # GET /stats: the card and host readers, on a fake sysfs and a fake /proc

    python3 tests/python/smoke_cpu.py       # the cpu block: a delta over two /proc/stat reads
