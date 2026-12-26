#!/usr/bin/env bash
# Hand-SASS pipeline for gemm_kernel<false> (sm_89). Run on the GPU host from the repo root,
# after every rebuild:
#
#   tools/sass/build_hand.sh [-B build] [-x TRANSFORM] [-a "transform args"] [-o OUT] [-k KERNEL_SUBSTR] [BINARY]
#
#   BINARY      executable to extract from (default: <build>/test_gpu; bench/miner hold the same cubin)
#   TRANSFORM   python script (IN.cuasm OUT.cuasm KERNEL_SUBSTR [args]) or a .patch/.diff file
#               (applied with `patch` to the .cuasm); default tools/sass/transforms/identity.py
#   OUT         default <build>/gemm_hand.sm_89.cubin
#
# Steps: (a) cuobjdump -xelf -> the sm_89 cubin holding gemm_kernel<false>
#        (b) CuAssembler: cubin -> <build>/sass/orig.cuasm
#        (c) transform -> <build>/sass/hand.cuasm
#        (d) CuAssembler: hand.cuasm -> OUT
# Deterministic: same binary + same transform => same OUT bytes.
# Env: CUASM_DIR (default ~/CuAssembler; used read-only).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build=build
transform="$here/transforms/identity.py"
targs=""
out=""
kernel="gemm_kernelILb0E"
while getopts "B:x:a:o:k:" opt; do
    case $opt in
        B) build=$OPTARG ;; x) transform=$OPTARG ;; a) targs=$OPTARG ;;
        o) out=$OPTARG ;; k) kernel=$OPTARG ;; *) sed -n 2,18p "$0"; exit 2 ;;
    esac
done
shift $((OPTIND - 1))
bin="${1:-$build/test_gpu}"
out="${out:-$build/gemm_hand.sm_89.cubin}"
cuasm_dir="${CUASM_DIR:-$HOME/CuAssembler}"
cuasm() { PYTHONPATH="$cuasm_dir" python3 "$cuasm_dir/bin/cuasm.py" "$@" >"$work/cuasm.log" 2>&1 || { tail -20 "$work/cuasm.log"; exit 1; }; }

[ -f "$bin" ] || { echo "no binary $bin (build first)"; exit 1; }
work="$build/sass"
rm -rf "$work"; mkdir -p "$work/x"

# (a) extract every embedded ELF, keep the sm_89 one that defines gemm_kernel<false>
binabs="$(realpath "$bin")"
(cd "$work/x" && cuobjdump -xelf all "$binabs" >/dev/null)
orig=""
for f in "$work"/x/*.sm_89.cubin; do
    [ -f "$f" ] || continue
    syms="$(cuobjdump -elf "$f")"
    if grep -q "\.text\..*$kernel" <<<"$syms"; then orig="$f"; break; fi
done
[ -n "$orig" ] || { echo "no sm_89 cubin with $kernel in $bin (build with -DCMAKE_CUDA_ARCHITECTURES=89)"; exit 1; }
cp "$orig" "$work/orig.cubin"
name=$(grep -o "\.text\.[^ ]*$kernel[^ ]*" <<<"$syms" | head -1 | sed 's/^\.text\.//')
echo "$name" > "$work/kernel.name"

# (b) disassemble
cuasm "$work/orig.cubin" -o "$work/orig.cuasm"

# (c) transform
case "$transform" in
    *.patch|*.diff) cp "$work/orig.cuasm" "$work/hand.cuasm"; patch -s "$work/hand.cuasm" "$transform" ;;
    *) python3 "$transform" "$work/orig.cuasm" "$work/hand.cuasm" "$kernel" $targs ;;
esac

# (d) reassemble (+ raw instructions the transform could not express in CuAssembler syntax, if any)
mkdir -p "$(dirname "$out")"
cuasm "$work/hand.cuasm" -o "$out"
if [ -f "$work/hand.cuasm.raw" ]; then python3 "$here/rawpatch.py" "$out" "$work/hand.cuasm.raw" || { rm -f "$out"; exit 1; }; fi

ndiff=$(cmp -l "$work/orig.cubin" "$out" 2>/dev/null | wc -l || true)
echo "binary     : $bin"
echo "kernel     : $name"
echo "transform  : $transform $targs"
echo "orig cubin : $work/orig.cubin $(stat -c %s "$work/orig.cubin") B  sha256 $(sha256sum "$work/orig.cubin" | cut -c1-16)"
echo "hand cubin : $out $(stat -c %s "$out") B  sha256 $(sha256sum "$out" | cut -c1-16)"
if cmp -s "$work/orig.cubin" "$out"; then echo "result     : byte-identical to the compiled cubin"
else echo "result     : differs from the compiled cubin ($ndiff differing bytes over the common length)"; fi
echo "run with   : PEARL_SASS_CUBIN=$(realpath "$out") ..."
