#!/usr/bin/env bash
# Builds ref_dump against a llama.cpp tree with qwen4exp (#33626).
#   LLAMA=~/projects/llama.cpp-qwen4 BUILD=build-cpu scripts/qwen4_ref/build.sh   # CPU reference
#   LLAMA=~/projects/llama.cpp-qwen4 BUILD=build     scripts/qwen4_ref/build.sh   # HIP (gfx906)
# The binary lands next to the libraries it links: $LLAMA/$BUILD/bin/ref_dump.
set -euo pipefail
LLAMA=${LLAMA:-$HOME/projects/llama.cpp-qwen4}
BUILD=${BUILD:-build-cpu}
here=$(cd "$(dirname "$0")" && pwd)
bin="$LLAMA/$BUILD/bin"
g++ -O2 -std=c++17 -Wno-deprecated-declarations "$here/ref_dump.cpp" \
    -I "$LLAMA/include" -I "$LLAMA/ggml/include" \
    -L "$bin" -lllama -lggml -lggml-base -Wl,-rpath,"$bin" \
    -o "$bin/ref_dump"
echo "built $bin/ref_dump"
