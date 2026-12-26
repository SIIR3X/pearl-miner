#!/usr/bin/env bash
# Build-time driver for the shipped hand-SASS gemm_kernel<false> (run by the CMake target
# `hand_cubin`, part of `all`). NEVER fails the build: on any problem it removes the cubin,
# writes the reason to <OUT>.status and exits 0, so the binaries fall back to the compiled
# kernel (the loader prints that reason in its `[sass]` line).
#
#   make_hand_cubin.sh SRC BUILD_DIR TRANSFORM OUT
#     SRC        binary or static library holding the sm_89 cubin (libpearl_gpu.a)
#     TRANSFORM  python transform (build_hand.sh convention), e.g. transforms/tp_poll.py
#     OUT        e.g. build/gemm_hand.sm_89.cubin
# Env: CUASM_DIR (CuAssembler checkout, read-only), PATH must reach cuobjdump.
set -u
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src=$1; build=$2; transform=$3; out=$4
status="$out.status"; log="$build/sass_build.log"; tmp="$out.tmp"
rm -f "$out" "$status" "$tmp"
: >"$log"

fail() {
    echo "FAILED: $*" >"$status"
    rm -f "$out" "$tmp"
    echo "-- [sass] WARNING: hand cubin NOT built ($*). Binaries will use the compiled gemm_kernel<false>. Log: $log"
    exit 0
}

command -v python3 >/dev/null 2>&1 || fail "python3 not found"
command -v cuobjdump >/dev/null 2>&1 || fail "cuobjdump not found"
cuasm_dir="${CUASM_DIR:-$HOME/CuAssembler}"
[ -f "$cuasm_dir/bin/cuasm.py" ] || fail "CuAssembler not found at $cuasm_dir (set -DPEARL_CUASM_DIR)"
[ -f "$src" ] || fail "no $src"
[ -f "$transform" ] || fail "no transform $transform"

CUASM_DIR="$cuasm_dir" bash "$here/build_hand.sh" -B "$build" -x "$transform" -o "$tmp" "$src" >>"$log" 2>&1 ||
    fail "pipeline/transform error, ptxas output changed? ($(grep -E 'Error|error|expected|assert' "$log" | tail -1 | cut -c1-200))"

# Sanity on the reassembled cubin, independently of CuAssembler: it must disassemble with
# cuobjdump, differ from the compiled cubin (the transform did something), and keep every IMMA.
orig="$build/sass/orig.cubin"
cmp -s "$orig" "$tmp" && fail "transform produced a byte-identical cubin (no-op)"
n_orig=$(cuobjdump -sass "$orig" 2>>"$log" | grep -c 'IMMA') || true
n_hand=$(cuobjdump -sass "$tmp" 2>>"$log" | grep -c 'IMMA') || true
[ "${n_hand:-0}" -gt 0 ] || fail "hand cubin does not disassemble"
[ "$n_orig" = "$n_hand" ] || fail "IMMA count changed ($n_orig -> $n_hand)"
# memory-op shapes must survive reassembly too (e.g. a 64-bit address re-encoded as 32-bit)
for pat in 'LD\.E [^;]*\.64' 'ST\.E \[[^;]*\.64' 'LDG' 'STG' 'ATOMG'; do
    a=$(cuobjdump -sass "$orig" 2>>"$log" | grep -cE "$pat") || true
    b=$(cuobjdump -sass "$tmp" 2>>"$log" | grep -cE "$pat") || true
    [ "$a" = "$b" ] || fail "memory ops /$pat/ changed ($a -> $b)"
done

mv "$tmp" "$out"
echo "ok: $(basename "$transform") on $(cat "$build/sass/kernel.name") from $(basename "$src"), $(stat -c %s "$out") B, sha256 $(sha256sum "$out" | cut -c1-16)" >"$status"
echo "-- [sass] hand cubin built: $out ($(cat "$status"))"
