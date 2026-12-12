"""Compare eight-stream greedy, keyed and mixed token IDs with batch MTP off and on."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[2]


def generate(args):
    sys.path.insert(0, str(ROOT / "quartz/server"))
    import quartz_server as q

    engine = q.Engine(args.lib, args.model, 8192)
    topics = ("a lighthouse", "a lost map", "an orchestra", "the moon",
              "a busy train", "a garden", "a violin", "a storm")
    results = {}
    for mode in ("greedy", "sample", "mixed"):
        ready = threading.Barrier(8, timeout=30)

        def run(j):
            prompt = engine.tokenize(
                f"Problem {j}. Write a Python function to sort a list of integers "
                "using quicksort.\n\n```python\ndef quicksort(arr):\n")
            if j % 2:
                prompt = engine.tokenize(f"Write a story about {topics[j]} with an unexpected ending.\n\n")
            sampling = None
            if mode == "sample" or (mode == "mixed" and j % 2):
                sampling = q.QzSampling(.7, 32, .9, .02, 1, 234 + j, 4)
                sampling.order[:4] = [2, 3, 4, 7]
            ready.wait()
            _, ids, _, finish = engine.generate(prompt, 80 + j, lambda _: True,
                                               want_ids=True, ignore_eos=True, sampling=sampling)
            if len(ids) != 80 + j:
                raise RuntimeError(f"{mode} stream {j} ended early ({finish})")
            return ids

        with ThreadPoolExecutor(8) as pool:
            results[mode] = list(pool.map(run, range(8)))
    args.output.write_text(json.dumps(results))


def compare(args, tmp):
    runs = []
    for flag in ("0", "1"):
        output = tmp / f"{flag}.json"
        env = dict(os.environ, QZ_SCHED_LOG="1", QZ_SCHED_BATCH="1", QZ_QWEN4_MTP="1",
                   QZ_Q4_KEYED="1", QZ_Q4_WIDE_MTP=flag, QZ_QWEN4_DFLASH2="0",
                   QZ_Q4_MTP_FUSE="1", QZ_Q4_MTP_HEAD="2")
        proc = subprocess.run([sys.executable, __file__, args.model, "--lib", args.lib,
                               "--output", str(output)], env=env, stderr=subprocess.PIPE, text=True)
        sys.stderr.write(proc.stderr)
        proc.check_returncode()
        batches = [line for line in proc.stderr.splitlines() if "qz_sched: batch S=" in line]
        if len(batches) < 3 or (flag == "1" and sum(" proposals in " in line for line in batches) < 3):
            raise RuntimeError("Expected all three batches to exercise the requested decode path")
        if flag == "1":
            checks = re.findall(r"head picks checked (\d+), (\d+) differ", proc.stderr)
            if len(checks) < 3 or any(int(n) == 0 or int(bad) for n, bad in checks):
                raise AssertionError(f"Expected matching MTP picks in all three batches, got {checks}")
            print(f"{sum(int(n) for n, _ in checks)} MTP picks matched serial launches")
        runs.append(json.loads(output.read_text()))
    for mode, streams in runs[0].items():
        for j, expected in enumerate(streams):
            actual = runs[1][mode][j]
            for i, (a, b) in enumerate(zip(expected, actual)):
                if a != b:
                    raise AssertionError(f"{mode} stream {j} token {i} differs ({a} vs {b})")
        print(f"{mode} matched {sum(map(len, streams))} tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--lib", default=str(ROOT / "build/bin/libquartz.so"))
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.output:
        generate(args)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            compare(args, Path(tmp))
