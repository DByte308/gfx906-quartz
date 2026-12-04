#!/usr/bin/env bash
# Runs the M1 prompt set through llama.cpp's ref_dump (PLAN_QWEN4_ENGINE.md §5):
#   MODEL=<…-00001-of-00002.gguf> scripts/qwen4_ref/run.sh                # CPU build, no GPU
#   MODEL=… BUILD=build NGL=999 OUT=~/projects/qwen4-ref-gpu scripts/qwen4_ref/run.sh   # MI50s
# Short prompts dump every compared tensor; the long documents only the final norm,
# the logits and the greedy tokens (rerun one with --names to bisect a divergence).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
LLAMA=${LLAMA:-$HOME/projects/llama.cpp-qwen4}
BUILD=${BUILD:-build-cpu}
NGL=${NGL:-0}
OUT=${OUT:-$HOME/projects/qwen4-ref}
: "${MODEL:?set MODEL to the first file of the GGUF}"
bin="$LLAMA/$BUILD/bin/ref_dump"
[ -x "$bin" ] || LLAMA="$LLAMA" BUILD="$BUILD" "$here/build.sh"
[ -f "$here/prompts/chat_short.txt" ] || python3 "$here/make_prompts.py" "$MODEL"
names_long='^(result_norm|result_output)(-[0-9]+)?$'
run() {   # name n_gen [extra args]
    local name=$1 n=$2; shift 2
    mkdir -p "$OUT/$name"
    echo "== $name"
    "$bin" -m "$MODEL" -p "$here/prompts/$name.txt" -o "$OUT/$name" -n "$n" -ngl "$NGL" "$@" 2>&1 | tee "$OUT/$name/log.txt" | grep '^ref_dump'
}
run chat_short 32
run eos_mid 16
run code 64
run chat_think 64
run doc_3k 16 --names "$names_long"
run doc_16k 16 --names "$names_long"
