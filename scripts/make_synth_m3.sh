#!/usr/bin/env bash
# Write the synthetic MiniMax-M3 models that test the llama.cpp K/V pager.
#
#   scripts/make_synth_m3.sh [-s SEED] OUT_DIR
#
# The generator is test-llama-archs in the llama.cpp fork (branch mflashkv),
# which must be built. LLAMA_CPP names the checkout, by default ../llama.cpp,
# and LLAMA_BUILD its build directory, by default build.
# The weights are random, so the models test the paging, not the output.
#
#   OUT_DIR/m3-small.gguf       7 MB: blocks of 4 tokens, selects every block
#   OUT_DIR/m3-small-topk3.gguf the same with top-k 3, so that the selection matters
#   OUT_DIR/m3-real-shape.gguf  2.6 GB: the published model's attention shape, with
#                               60 layers of which 3 dense, 64 heads in 4 K/V groups,
#                               128-wide keys, blocks of 128 tokens, top-k 16, and a
#                               512-wide embedding with 2 experts
#
#   -s SEED   seed of the random weights, by default 1
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
seed=1
if [ "${1:-}" = -s ]; then
    seed=${2:?-s needs a seed}
    shift 2
fi
[ $# -eq 1 ] || { echo "usage: $0 [-s SEED] OUT_DIR" >&2; exit 2; }
out=$1
gen=${LLAMA_CPP:-$root/../llama.cpp}/${LLAMA_BUILD:-build}/bin/test-llama-archs
[ -x "$gen" ] || { echo "FAIL: $gen is missing; build the fork or set LLAMA_CPP and LLAMA_BUILD" >&2; exit 1; }
mkdir -p "$out"
tmp=$(mktemp -d "$out/.synth.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

make_model() {  # NAME ENV...
    local name=$1
    shift
    env "$@" "$gen" -a '^minimax-m3$' -s "$seed" -o "$tmp" >"$tmp/log" 2>&1 || { tail -5 "$tmp/log" >&2; echo "FAIL: the generator failed" >&2; exit 1; }
    [ -f "$tmp/minimax-m3-moe.gguf" ] || { echo "FAIL: the generator wrote no minimax-m3-moe.gguf; is the fork on branch mflashkv?" >&2; exit 1; }
    mv "$tmp/minimax-m3-moe.gguf" "$out/$name"
    rm -f "$tmp"/*.gguf
    echo "wrote $out/$name ($(du -h "$out/$name" | cut -f1))"
}
make_model m3-small.gguf -u LLAMA_TEST_M3_REAL
"$root/tests/gguf_set_u32.py" "$out/m3-small.gguf" "$out/m3-small-topk3.gguf" minimax-m3.attention.indexer.top_k 3
echo "wrote $out/m3-small-topk3.gguf"
make_model m3-real-shape.gguf LLAMA_TEST_M3_REAL=1
