#!/usr/bin/env python3
"""Compile Mistral5 device kernels to gfx906 assembly and check VGPR/scratch/spill limits.

CPU-only (no GPU required). Checks selected TP4 kernels for scratch use and compares TP2 against
tests/mistral5/spill_baseline.json and exits non-zero if the set differs or any kernel exceeds
its recorded VGPR, scratch bytes, spill store, or spill reload baseline.

Usage:
    python3 tests/mistral5/spill_check.py            # check against baseline
    python3 tests/mistral5/spill_check.py --update   # update baseline JSON
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASELINE = os.path.join(os.path.dirname(__file__), "spill_baseline.json")


def demangle(sym: str) -> str:
    try:
        out = subprocess.check_output(["c++filt", sym], text=True).strip()
        return out
    except Exception:
        return sym


def compile_asm(asm_path: str, cards: int) -> None:
    cmd = [
        "hipcc",
        "-O2",
        "-S",
        "--cuda-device-only",
        "-std=c++17",
        "--offload-arch=gfx906",
        f"-DQZ_NC={cards}",
        "-fno-strict-aliasing",
        "-I", os.path.join(ROOT, "quartz"),
        "-I", os.path.join(ROOT, "third_party", "llama-unicode"),
        "-I", os.path.join(ROOT, "third_party"),
        os.path.join(ROOT, "quartz", "arch", "mistral5", "m5_model.cpp"),
        "-o", asm_path,
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)


def check_warm_code(asm_path: str) -> list:
    """cycle_warm_code reads WARM_CODE bytes from its own address on."""
    src = open(os.path.join(ROOT, "quartz", "arch", "mistral5", "m5_index.h")).read()
    span = int(re.search(r"WARM_CODE = (\d+)", src).group(1))
    llvm = os.path.join(os.path.dirname(os.path.realpath(shutil.which("hipcc"))), "..", "lib", "llvm", "bin")
    obj = asm_path + ".so"  # linked, so that all kernels share one section
    subprocess.run([os.path.join(llvm, "clang"), "--target=amdgcn-amd-amdhsa", "-mcpu=gfx906", asm_path, "-o", obj], check=True)
    dis = subprocess.check_output([os.path.join(llvm, "llvm-objdump"), "-d", "--mcpu=gfx906", obj], text=True)
    ops = [(int(m.group(2), 16), m.group(1)) for m in re.finditer(r"^\t(\S+(?: \S+)?).*// ([0-9A-F]{12}):", dis, re.M)]
    last = ops[-1][0]
    sites = [a for (a, x), (_, y), (_, z) in zip(ops, ops[1:], ops[2:])
             if x.startswith("s_getpc_b64") and y == z == "s_nop 7"]
    print(f"warm code: {len(sites)} sites, {span} bytes each, at least {min(last - a for a in sites)} bytes of code follow")
    return [f"warm code at {a:#x} ends after the code section" for a in sites if a + span + 64 > last]


def parse_asm(asm_path: str) -> dict:
    with open(asm_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    kernels = {}
    for m in re.finditer(r"\.amdhsa_kernel\s+(\S+)(.*?)\.end_amdhsa_kernel", text, re.S):
        sym, desc = m.group(1), m.group(2)
        vg = re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", desc)
        sg = re.search(r"\.amdhsa_next_free_sgpr\s+(\d+)", desc)
        lds = re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", desc)
        scr = re.search(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", desc)

        bm = re.search(rf"^{re.escape(sym)}:(.*?)(?=^\t\.section|\Z)", text, re.M | re.S)
        body = bm.group(1) if bm else ""
        spills = len(re.findall(r"Spill", body))
        reloads = len(re.findall(r"Reload", body))

        kernels[sym] = {
            "name": demangle(sym),
            "vgpr": int(vg.group(1)) if vg else 0,
            "sgpr": int(sg.group(1)) if sg else 0,
            "lds": int(lds.group(1)) if lds else 0,
            "scratch": int(scr.group(1)) if scr else 0,
            "spills": spills,
            "reloads": reloads,
        }
    return kernels


def print_table(kernels: dict) -> None:
    rows = sorted(
        kernels.items(),
        key=lambda kv: (-kv[1]["scratch"], -kv[1]["reloads"], -kv[1]["vgpr"], kv[1]["name"]),
    )
    print(f"{'VGPR':>4} {'SGPR':>4} {'LDS':>6} {'SCR':>5} {'SP':>4} {'RL':>4}  Kernel")
    print("-" * 88)
    for _, k in rows:
        print(
            f"{k['vgpr']:4d} {k['sgpr']:4d} {k['lds']:6d} {k['scratch']:5d} "
            f"{k['spills']:4d} {k['reloads']:4d}  {k['name']}"
        )


def check_tp4(kernels: dict) -> list:
    # The TP2 baseline cannot see the K=192 projection or TP4 register pressure.
    failures = []
    for name in ("m5::latent_up_192", "m5::m5_cycle", "m5::m5_draft", "void m5::m5_verify<2>"):
        matches = [k for k in kernels.values() if k["name"].split("(")[0] == name]
        if len(matches) != 1:
            failures.append(f"TP4: expected one {name}, found {len(matches)}")
            continue
        k = matches[0]
        print(f"TP4 {name}: vgpr={k['vgpr']} scratch={k['scratch']} spills={k['spills']} reloads={k['reloads']}")
        if k["scratch"] or k["spills"] or k["reloads"]:
            failures.append(f"TP4: {name} must remain scratch-free")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--update", action="store_true", help="Write current counts to spill_baseline.json")
    ap.add_argument("--baseline", default=BASELINE, help="Path to baseline JSON file")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="m5_spill_") as tmp:
        asm_path = os.path.join(tmp, "m5_model.s")
        compile_asm(asm_path, 2)
        kernels = parse_asm(asm_path)
        errors = check_warm_code(asm_path)
        compile_asm(asm_path, 4)
        errors.extend(check_tp4(parse_asm(asm_path)))

    print_table(kernels)
    if errors:
        print("\nFAIL:\n" + "\n".join(errors), file=sys.stderr)
        return 1

    if args.update:
        with open(args.baseline, "w", encoding="utf-8") as f:
            json.dump(kernels, f, indent=2, sort_keys=True)
            f.write("\n")
        print(f"\nUpdated baseline: {args.baseline} ({len(kernels)} kernels)")
        return 0

    if not os.path.exists(args.baseline):
        print(f"\nERROR: baseline not found: {args.baseline} (run with --update first)", file=sys.stderr)
        return 2

    with open(args.baseline, "r", encoding="utf-8") as f:
        base = json.load(f)

    failures = []
    missing = sorted(set(base) - set(kernels))
    added = sorted(set(kernels) - set(base))
    for sym in missing:
        failures.append(f"  MISSING {base[sym]['name']}")
    for sym in added:
        cur = kernels[sym]
        failures.append(
            f"  NEW {cur['name']}: vgpr={cur['vgpr']} scratch={cur['scratch']} "
            f"spills={cur['spills']} reloads={cur['reloads']}"
        )

    for sym, b in sorted(base.items()):
        if sym not in kernels:
            continue
        cur = kernels[sym]
        for metric in ("vgpr", "scratch", "spills", "reloads"):
            if cur[metric] > b[metric]:
                failures.append(
                    f"  REGRESSION {cur['name']}: {metric} {b[metric]} -> {cur[metric]}"
                )

    if failures:
        print("\nFAIL: kernel set mismatch or spill/register regression detected:", file=sys.stderr)
        for line in failures:
            print(line, file=sys.stderr)
        return 1

    print(f"\nPASS: all {len(kernels)} TP2 kernels within VGPR/scratch/spill limits.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
