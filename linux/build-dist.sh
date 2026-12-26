#!/usr/bin/env bash
# Builds the distributable Linux / WSL2 miner: one file, pearl-miner, with the official Tor client,
# its WebTunnel transport (lyrebird), the bridge list and the hand-SASS kernel embedded.
#
#   linux/build-dist.sh TOR_BUNDLE_DIR [BUILD_DIR] [OUT_DIR]
#
#   TOR_BUNDLE_DIR  the official Tor Expert Bundle for linux-x86_64 from torproject.org, signature
#                   verified and unpacked (must contain tor/tor, tor/libssl.so.3, tor/libcrypto.so.3,
#                   tor/libevent-2.1.so.7 and tor/pluggable_transports/lyrebird); see docs/LINUX.md
#   BUILD_DIR       default build-dist
#   OUT_DIR         default BUILD_DIR: receives pearl-miner and pearl-miner.sha256
#
# Environment: CUDA_ARCHS (default "75;86;89;120"), NVCC (default: nvcc on PATH, else
# /usr/local/cuda/bin/nvcc), JOBS (default: number of CPUs).
#
# Requirements on the build machine (Ubuntu 24.04 tested): CMake >= 3.22, g++, the CUDA toolkit
# (12.x or 13.x), and the static OpenSSL libraries (package libssl-dev provides libssl.a/libcrypto.a).
# The result links only glibc and the NVIDIA driver's libcuda.so.1 dynamically.
set -euo pipefail

if [ $# -lt 1 ]; then
    sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
repo="$(cd "$(dirname "$0")/.." && pwd)"
tor="$(cd "$1" && pwd)"
name=pearl-miner
build="${2:-$repo/build-dist}"
out="${3:-$build}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
archs="${CUDA_ARCHS:-75;86;89;120}"
nvcc="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
jobs="${JOBS:-$(nproc)}"

for f in tor/tor tor/libssl.so.3 tor/libcrypto.so.3 tor/libevent-2.1.so.7 tor/pluggable_transports/lyrebird; do
    [ -f "$tor/$f" ] || { echo "missing $tor/$f: not an unpacked Tor Expert Bundle for linux-x86_64" >&2; exit 1; }
done
[ -x "$nvcc" ] || { echo "nvcc not found (set NVCC)" >&2; exit 1; }
echo "Tor in the bundle: $(LD_LIBRARY_PATH="$tor/tor" "$tor/tor/tor" --version | head -1)"

cmake -S "$repo" -B "$build" -DCMAKE_BUILD_TYPE=Release -DPEARL_DIST=ON -DTOR_BUNDLE_DIR="$tor" \
      -DCMAKE_CUDA_COMPILER="$nvcc" "-DCMAKE_CUDA_ARCHITECTURES=$archs"
cmake --build "$build" --target miner -j "$jobs"

bin="$build/$name"
[ "$bin" -ef "$out/$name" ] || cp "$bin" "$out/$name"
chmod 755 "$out/$name"
(cd "$out" && sha256sum "$name" > "$name.sha256")

echo
echo "dynamic libraries:"
ldd "$out/$name" || true
echo
ls -l "$out/$name"
cat "$out/$name.sha256"
