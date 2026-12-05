#!/usr/bin/env bash
# Builds ref_dump against a llama.cpp tree with qwen4exp (#33626).
#   LLAMA=~/projects/llama.cpp-qwen4 BUILD=build-cpu scripts/qwen4_ref/build.sh   # CPU reference
#   LLAMA=~/projects/llama.cpp-qwen4 BUILD=build     scripts/qwen4_ref/build.sh   # HIP (gfx906)
# Pass dflash2_probe to build the fixed-context DFlash2 oracle instead.
# Pass dflash2_hip, dflash2_ring, dflash2_block or dflash2_bench for a standalone gfx906 probe.
# Set OUT to put the binary somewhere other than $LLAMA/$BUILD/bin.
set -euo pipefail
LLAMA=${LLAMA:-$HOME/projects/llama.cpp-qwen4}
BUILD=${BUILD:-build-cpu}
here=$(cd "$(dirname "$0")" && pwd)
bin="$LLAMA/$BUILD/bin"
tool=${1:-ref_dump}
if [[ "$tool" == dflash2_hip || "$tool" == dflash2_ring || "$tool" == dflash2_block || "$tool" == dflash2_bench ]]; then
    repo=$(cd "$here/../.." && pwd)
    out=${OUT:-"$repo/build/bin/$tool"}
    sources=("$here/$tool.cpp")
    if [[ "$tool" != dflash2_ring ]]; then sources+=("$repo/quartz/loader.cpp"); fi
    if [[ "$tool" == dflash2_bench ]]; then sources+=("$repo/quartz/core/link.cpp"); fi
    mkdir -p "$(dirname "$out")"
    "${HIPCC:-hipcc}" -O2 -std=c++17 --offload-arch=gfx906 -I "$repo/quartz" \
        "${sources[@]}" -o "$out"
    echo "built $out"
    exit
fi
case "$tool" in ref_dump|dflash2_probe) ;; *) echo "unknown tool: $tool" >&2; exit 2 ;; esac
out=${OUT:-"$bin/$tool"}
g++ -O2 -std=c++17 -Wno-deprecated-declarations "$here/$tool.cpp" \
    -I "$LLAMA/include" -I "$LLAMA/ggml/include" \
    -L "$bin" -lllama -lggml -lggml-base -Wl,-rpath,"$bin" \
    -o "$out"
echo "built $out"
