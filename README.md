# pearl-miner

An open-source Pearl miner (pearlhash V3, CUDA) for NVIDIA GPUs. This project is **not affiliated
with the Pearl project** or with any pool.

A GPU miner for Pearl (pearlhash V3, dense, rank 128) on NVIDIA cards, written from the
public protocol and checked bit for bit against the official Pearl code.

- **RTX 30 / 40 / 50 (sm_80 and up):** INT8 Tensor Core kernel (`mma.sync` m16n8k32), persistent
  128x256 tiles, lock-free 4-buffer `cp.async` pipeline, L2-aware tile order.
- **RTX 40 (sm_89):** the same kernel with a hand-tuned SASS rewrite of its synchronisation loops,
  produced at build time and loaded at run time, with automatic fallback to the compiled kernel.
- **RTX 20 (sm_75):** a simpler Tensor Core kernel (validated on an RTX 40, never run on a real
  RTX 20 card).
- **Anything older:** a scalar fallback (correct, very slow).
- **Network:** Stratum over TLS, only through a local Tor SOCKS5 proxy, with the Tor exit checked
  before any pool traffic.

Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Hand-SASS build: [docs/SASS_PIPELINE.md](docs/SASS_PIPELINE.md).
Version history and measurements: [docs/PERFORMANCE.md](docs/PERFORMANCE.md). Tests: [docs/TESTING.md](docs/TESTING.md).

## Performance

Measured on our RTX 4080 Super test card (80 SMs, 64 MB L2, boost clock ~2595 MHz, default memory
clock), default settings (24576x25600x8192, tile order `p40`, operands A = B = 64):

| | value |
|---|---|
| throughput (wall clock, `bench`, 2 alternating rounds x 20 s) | ~191-192 TH/s |
| board power (nvidia-smi, 250 ms samples) | ~290 W |
| Tensor pipe activity (ncu, 7680x8192x4096) | ~95 % |

Your card, driver, clocks and cooling will give different numbers. See docs/PERFORMANCE.md for
how each number was measured.

## Build on Linux

Requirements:

- CMake >= 3.22, a C++17 compiler, OpenSSL development files.
- CUDA toolkit. The hand-SASS loader needs **CUDA >= 12.4** (with an older toolkit it is compiled
  out and the compiled kernel is always used). The default architecture list includes sm_120
  (RTX 50), which needs CUDA 12.8 or newer; the project was developed with CUDA 13.x.
- Optional, for the hand-SASS cubin (sm_89 only): `python3`, `cuobjdump` (part of the toolkit) and a
  checkout of [CuAssembler](https://github.com/cloudcores/CuAssembler) that can read and write sm_89
  cubins of your toolkit. Without it the build still succeeds and prints a warning; the miner then
  runs the compiled kernel (~3 % slower).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=89 \
      -DPEARL_CUASM_DIR=/path/to/CuAssembler
cmake --build build -j
ctest --test-dir build --output-on-failure
```

- `CMAKE_CUDA_ARCHITECTURES` defaults to `75 86 89 120`. Building only for your card is faster.
  The hand cubin is only built when `89` is in the list.
- `-DPEARL_SASS=OFF` disables the hand-SASS target and loader.
- Without a CUDA compiler only the CPU part (core library and its tests) is built.

Outputs in `build/`: `miner` (command line), `bench`, `test_core`, `test_net`, `test_gpu`, and
`gemm_hand.sm_89.cubin` with its `.status` file (`ok: ...` or `FAILED: <reason>`).

## Build on Windows

The Windows build produces `PearlMiner.exe`, a GUI program (no `miner` command-line binary is built
on Windows). It needs Visual Studio (MSVC), the CUDA toolkit, OpenSSL for Windows, and an unpacked
**Tor Expert Bundle for Windows**:

```bat
cmake -S . -B build -DTOR_BUNDLE_DIR=C:/path/to/tor-expert-bundle -DOPENSSL_ROOT_DIR=C:/path/to/openssl
cmake --build build --config Release
```

- `TOR_BUNDLE_DIR` is required: `tor/tor.exe` and `tor/pluggable_transports/lyrebird.exe` from the
  bundle, plus `assets/bridges.txt`, are embedded in the executable as resources.
- The runtime is linked statically (static C runtime, static CUDA runtime): one self-contained exe.
- The hand-SASS cubin is **not built** on Windows. If `kernels/gemm_sm89_hand.cubin` is present
  (and `PEARL_EMBED_HAND_CUBIN=ON`, the default), it is embedded. CMake checks it against
  `kernels/gemm_sm89_hand.cubin.sha256` and warns if it was built from another revision of
  `src/cuda/gpu_miner.cu`. Regenerate it on a Linux build host with `windows/export_hand_cubin.sh`
  after a successful Linux build. If the driver or the loader rejects it, the compiled kernel is used.
- Details of the Windows program and its build: [docs/WINDOWS.md](docs/WINDOWS.md).

## Linux / WSL2 application

`pearl-miner` is the Linux counterpart of `PearlMiner.exe`: one self-contained x86_64 file with the
same logic (built-in Tor with WebTunnel bridges started privately, exit check, kill switch, the
hand-SASS kernel for RTX 40) and a full-screen terminal dashboard in the style of `nvidia-smi` /
`htop` (state, Tor, pool, payout, 10 s / 1 min hashrate, shares, kernel, GPU sensors, log), or a
line log with `--plain`. Only glibc and the driver's `libcuda.so.1` are linked dynamically, so it
runs on WSL2 with the Windows NVIDIA driver as well as on native Linux.

```sh
./pearl-miner                       # first run asks for the payout address and worker, then mines
./pearl-miner --socks 127.0.0.1:9050   # use a Tor you run instead of the built-in one
./pearl-miner --selftest DIR        # offline card check, proofs for tools/oracle
./pearl-miner --selfcheck           # Tor exit and kill-switch check, no pool contact
```

Build it with `linux/build-dist.sh /path/to/unpacked-tor-expert-bundle-linux-x86_64`. Usage,
settings, Tor modes, troubleshooting and the build: [docs/LINUX.md](docs/LINUX.md).

The development build below produces the same program as `build/miner`, without embedded files
(it uses `PEARL_PROXY` / `--socks` or `PEARL_TOR_BUNDLE`, and reads `./.env`).

## Usage

```sh
build/miner --gpu              # detected card and which kernel it will use
build/miner --check-tor        # checks the Tor exit (and, with PEARL_TOR_BUNDLE, the kill switch)
build/miner --selftest DIR     # mines a made-up job offline, writes 3 proofs + job.txt to DIR
build/miner --minutes 10       # mines on the configured pool for 10 minutes (0 or absent = forever)
build/miner --env other.env    # reads another configuration file (default: ./.env)

build/bench 24576 25600 8192 20   # kernel throughput: m n k seconds
```

The miner logs each job, each share found, the pool's answer (`share N ACCEPTED after X ms`), a
periodic rate line, and a final `SUMMARY` with sent / accepted / rejected shares and GPU/CPU
mismatches. Every hit reported by the GPU is recomputed on the CPU before it is sent; a hit the
CPU does not confirm is dropped and counted as a mismatch.

`bench` uses random A and B by default; to measure the miner's operand policy pass
`PEARL_A_FILL=64 PEARL_B_FILL=64`.

## Configuration

Copy `.env.example` to `.env` and fill it in. Environment variables override the file.

| variable | meaning | default |
|---|---|---|
| `PRL_ADDRESS` | public `prl1...` address, paid in PRL | one of these two |
| `PEARL_ACCOUNT` | pool account (Kryptex e-mail or user name) for payouts converted by the pool | is required |
| `PEARL_POOL` | pool `host:port` | `prl-eu.kryptex.network:8048` |
| `PEARL_TLS` | `1` = TLS, `0` = plain | `1` |
| `PEARL_WORKER` | worker name | `rig1` |
| `PEARL_PASSWORD` | pool password (difficulty hint) | `d=2097152` |
| `PEARL_PROXY` | SOCKS5 port of a Tor already running on this machine, e.g. `127.0.0.1:9050` | - |
| `PEARL_TOR_BUNDLE` | directory of an unpacked Tor Expert Bundle: the miner runs its own Tor | - |
| `PEARL_BRIDGES` | WebTunnel bridge list used with `PEARL_TOR_BUNDLE` | `assets/bridges.txt` |
| `PEARL_TOR_DATA` | Tor state directory used with `PEARL_TOR_BUNDLE` | `<bundle>/miner-data` |
| `PEARL_M`, `PEARL_N`, `PEARL_K` | problem dimensions | chosen from the card |
| `PEARL_KERNEL` | `tensor`, `turing` or `scalar`: forces a kernel (tests) | auto |

One of `PEARL_PROXY` or `PEARL_TOR_BUNDLE` must be set: without a proxy the miner refuses to connect.

Example `.env`:

```sh
PRL_ADDRESS=prl1...
PEARL_POOL=prl-eu.kryptex.network:8048
PEARL_PROXY=127.0.0.1:9050
PEARL_TLS=1
PEARL_WORKER=rig1
PEARL_PASSWORD=d=2097152
```

Advanced run-time knobs (defaults are the measured best; see docs/ARCHITECTURE.md):

| variable | meaning |
|---|---|
| `PEARL_RASTER` | tile order of the Tensor kernel: `p40` (default), `0` (linear order, smaller default dims), `lin`, `rG[s]`, `pG[:S]`, `cH[s]` |
| `PEARL_GRID` | number of persistent CTAs (default: number of SMs - 1) |
| `PEARL_A_FILL`, `PEARL_B_FILL` | constant operand value in [-64, 64] or `rand` (miner default 64) |
| `PEARL_SASS_CUBIN` | path of the hand-SASS cubin to load, or `off` to use the compiled kernel |
| `PEARL_SASS_FUNC` | kernel name to look up in that cubin (default: the compiled kernel's mangled name) |

## Tor-only networking

Pool traffic never leaves the machine directly. What the code enforces:

- **Proxy only.** `src/net/tor_stream.cpp` has no direct connection path: the only socket the
  program opens goes to the SOCKS5 proxy, and the pool host name is resolved by the proxy
  (SOCKS5 domain-name address type), never locally. If the proxy is missing, unreachable or
  refuses, the error propagates; there is no fallback.
- **Loopback proxy only.** `parse_proxy` accepts only a literal IPv4 address in `127.0.0.0/8` and a
  port; a host name or a remote address is refused (covered by `test_net`).
- **Exit verified.** Before anything is sent to the pool, the miner fetches
  `https://check.torproject.org/api/ip` through the proxy and requires `"IsTor":true` (3 tries);
  otherwise it stops. `miner --check-tor` runs the same check alone.
- **TLS** to the pool by default, with certificate and host name verification.
- **Bundled Tor** (`PEARL_TOR_BUNDLE`): the miner starts its own Tor client with a generated torrc
  (`ClientOnly 1`, `UseBridges 1`, SOCKS port on a free `127.0.0.1` port), reaching the network
  only through the WebTunnel bridges of `PEARL_BRIDGES` (the `lyrebird` transport of the bundle).
  It refuses to start without at least one usable bridge, and restarts a stalled bootstrap a few
  times before giving up.
- **Kill switch.** With the bundled Tor, the engine checks that the Tor process is alive; if it dies,
  mining stops (`Tor stopped: mining halted`). With an external `PEARL_PROXY`, a dead proxy simply
  means no route: connections fail and nothing is sent.

## Repository layout

| path | content |
|---|---|
| `src/core/` | CPU reference of pearlhash V3, BLAKE3, Merkle proofs, gzip |
| `src/cuda/gpu_miner.cu` | Tensor (sm_80+), Turing (sm_75) and scalar kernels, hand-SASS loader, host side |
| `src/cuda/prep_kernels.cu` | per-attempt preparation kernels (A permutation, A/B noise) |
| `src/net/` | SOCKS5/TLS stream, bundled Tor process, Stratum messages |
| `src/apps/` | `miner` / `pearl-miner` (Linux), `gui_win.cpp` (Windows), `bench`, mining engine (`engine.h`, `engine.cpp`) |
| `src/tui/`, `src/linux/` | terminal dashboard; Linux session directory, embedded files, settings file, NVML |
| `linux/` | distributable Linux build (`build-dist.sh`, embedded-file table) |
| `tests/` | `test_core` (vectors from the official code), `test_net`, `test_gpu` |
| `tools/sass/` | hand-SASS pipeline and its gate |
| `tools/oracle/` | Rust test oracle calling the official Pearl code |
| `tools/pwr.sh` | throughput + power A/B measurement |
| `linux/` | build script and embedding template of the Linux program |
| `windows/`, `assets/` | Windows resources, icon, WebTunnel bridge list |

## Known limits

- **V3 certificate only.** Pearl has announced a hard fork to a V4 ("FP8") certificate. Once it is
  active the pool sends V4 jobs and this miner stops with a message; RTX 40 cards have no native
  FP8 Tensor Core path.
- Measured on one card only (RTX 4080 Super). The RTX 30 and RTX 50 paths are compiled but were
  never run; the RTX 20 kernel was only run on an RTX 40.
- One GPU per process (the first CUDA device). One pool dialect (the one published by Kryptex),
  fixed share difficulty set by the pool password.
- No prebuilt binary and no bridge list are shipped: `assets/bridges.txt` is yours to provide (see
  `assets/bridges.example.txt`; it is embedded in the Windows and distributable Linux builds, so
  do not hand out a build that contains bridges you want to keep private), and the hand-SASS cubin
  for those two builds must be exported from a Linux build (`windows/export_hand_cubin.sh`).
  Without it they run the compiled kernel.
- The kill switch is at application level (no code path to the pool without the local Tor proxy);
  it is not a firewall rule. Tor hides your IP address from the pool, not your payout address.
- Binaries are not signed.

## Disclaimer

Use this software only on hardware you own, or with the explicit agreement of the owner of the
machine. Mining loads the graphics card continuously: watch its temperature and power. The
software is provided as is, without warranty of any kind (see `LICENSE`); mining may be
unprofitable, and mining or Tor may be regulated where you live. This project is independent and
not affiliated with, or endorsed by, the Pearl project.

## Documentation

| Document | Contents |
|----------|----------|
| [`THIRD_PARTY.md`](THIRD_PARTY.md) | Third-party code and the components needed to build or run |
| [`SECURITY.md`](SECURITY.md) | How to report a vulnerability |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | How to contribute |
| [`CHANGELOG.md`](CHANGELOG.md) | Release history |
| [`LICENSE`](LICENSE) | MIT license terms |

## License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.

Copyright (c) 2026 Lucas Fagioli.
