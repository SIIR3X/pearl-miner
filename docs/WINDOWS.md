# Windows application

`PearlMiner.exe` is a single self-contained executable: the miner, a small native
window, the official Tor client with the WebTunnel pluggable transport, a list of
WebTunnel bridges, and the prebuilt hand-SASS kernel for RTX 40 cards.

## Using it

1. Start `PearlMiner.exe`. On first launch the Settings window opens.
2. Enter the payout address (`prl1...`, checked as a bech32/bech32m address with
   the `prl` prefix, or a Kryptex account name), and optionally a worker name.
3. Press **Start mining**.

What happens then:

- **Tor.** By default the built-in Tor starts privately with the WebTunnel bridges
  only (unpacked into `%TEMP%\PearlMiner-<random>`, removed when the program closes).
  Alternatively, Settings -> *Existing Tor SOCKS5 proxy* uses a Tor you already run
  (`IP:port`, for example `127.0.0.1:9050` for a Tor service or `127.0.0.1:9150`
  for Tor Browser).
- **Exit check.** Before any pool traffic, the miner asks `check.torproject.org`
  through that proxy whether the connection exits through Tor. If not, it stops.
- **Pool.** It then connects to the Kryptex Pearl pool (TLS) through the same
  SOCKS port. There is no code path to the pool that bypasses the proxy.
- **Kill switch.** If the built-in Tor process stops, or the external SOCKS proxy
  stops answering (probed every 5 s), mining stops immediately.

A `bridges.txt` file next to the executable replaces the built-in bridge list
(one `webtunnel ...` bridge line per line).

### Window

- **Start/Stop** button and an overall state (Stopped, Starting Tor, Verifying Tor
  exit, Connecting to pool, Mining, Stopping).
- **Tor** line: bootstrap progress, connected, and whether the exit was verified.
- **Pool** line: connected, current job height and share difficulty.
- **Hashrate**: current (2 s) and rolling 10 s / 1 min averages.
- **Shares**: accepted, rejected, stale (refused as stale by the pool, or found
  after the job changed and therefore not sent), latency of the last share
  (queued -> pool answer, including the Tor round trip).
- **Uptime**, expected time between shares at the current difficulty, and which
  gemm kernel runs (hand-SASS or compiled).
- **GPU**: name, temperature, power draw / limit, SM and memory clocks, fan,
  load. Read through NVML (`nvml.dll` from the NVIDIA driver), loaded at run
  time; if it is missing, the values are simply not shown.
- **Log** pane: select lines and press Ctrl+C (Ctrl+A selects all), use the *Copy
  log* button, or right-click for *Copy all* / *Clear*.

The window follows the Windows light/dark app setting (switching live), is
per-monitor DPI-aware, and can minimize to the notification area (Settings).
Closing the window stops mining and Tor first.

### Settings

Stored in `%APPDATA%\PearlMiner\settings.ini`: payout address, worker name, Tor
mode and SOCKS address, *start mining when Pearl Miner opens*, *minimize to the
notification area*. Nothing else is written (no log file). Delete the file to
reset.

### Command line

| Command | Effect |
|---|---|
| `PearlMiner.exe --selftest <dir>` | No window. Mines a made-up job offline (no network) and writes `report.txt`, `proofN.b64` and `job.txt` into `<dir>` (verifiable with `tools/oracle`). Exit code 0 = proofs found and GPU/CPU agree. |
| `PearlMiner.exe --selfcheck <file>` | No window. Starts the built-in Tor, checks the Tor exit, stops Tor and checks that nothing gets through any more (kill switch); report in `<file>`. Does not contact the pool. |
| `PearlMiner.exe --autostart <address> [worker]` | Uses that address for this run only (not saved) and starts mining. |
| `PearlMiner.exe --settings <file.ini>` | Uses another settings file. |

### Supported cards

RTX 30, 40 and 50 series use the Tensor Core kernel; on RTX 40 (sm_89) the
hand-SASS version of that kernel is loaded. RTX 20 uses a simpler Tensor Core
kernel; any other CUDA card a scalar fallback that works (the self-test passes)
but is far too slow to be worth mining with. The executable contains code for
sm_50, 61, 75, 86, 89 and 120.

## Hand-SASS kernel on Windows

The hand-SASS `gemm_kernel<false>` is produced on Linux only (CuAssembler
pipeline, CMake target `hand_cubin`, see `docs/SASS_PIPELINE.md`). The Windows
build embeds a copy exported from a Linux build. These files are generated and are not
shipped in the repository; without them the executable uses the compiled kernel only:

| File | Content |
|---|---|
| `kernels/gemm_sm89_hand.cubin` | the cubin (sm_89) |
| `kernels/gemm_sm89_hand.cubin.sha256` | its SHA-256; CMake refuses to build if it does not match |
| `kernels/gemm_sm89_hand.info` | `function=` mangled kernel name in the cubin, `source_sha256=` of the `src/cuda/gpu_miner.cu` it was built from, `nvcc=` version |

At start-up, on an sm_89 card, the program writes the cubin into its session
directory and points the loader at it (`PEARL_SASS_CUBIN`, plus `PEARL_SASS_FUNC`
because the anonymous-namespace part of the mangled name differs between the
Linux and Windows compilers). The loader validates the ELF image and the
parameter layout against the compiled kernel; if the driver rejects the cubin
or anything differs, it logs the reason and uses the compiled kernel. The log
shows which one runs (`[sass] ... <- hand cubin ...` or `... falling back ...`), and so
does the *kernel* line in the window. A `PEARL_SASS_CUBIN` set in the
environment (path, or `off`) takes precedence.

The cubin must come from the same `gpu_miner.cu` as the Windows build: CMake
prints a warning when `source_sha256` differs from the current file. To
refresh it, on the Linux GPU host:

```sh
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=89 && cmake --build build -j   # builds hand_cubin
windows/export_hand_cubin.sh build                                            # copies it to kernels/
```

The three `kernels/gemm_sm89_hand.*` files stay local (ignored by Git).

## Building

Requirements on the Windows build machine:

- Visual Studio 2022 or its Build Tools, with the C++ workload
- CUDA Toolkit 12.x (12.9 tested). CUDA 13 no longer targets sm_50/sm_61: pass
  `-Archs "75;86;89;120"` with it.
- CMake >= 3.22 and Ninja (`winget install Kitware.CMake Ninja-build.Ninja`)
- vcpkg with OpenSSL, static: `vcpkg install openssl:x64-windows-static`
- the official **Tor Expert Bundle** for Windows (x86_64) from torproject.org,
  signature verified, unpacked (it must contain `tor\tor.exe` and
  `tor\pluggable_transports\lyrebird.exe`)

Then, from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File windows\build.ps1 -TorBundle C:\path\to\tor-bundle -Vcpkg C:\path\to\vcpkg
```

Parameters (all optional): `-TorBundle` (default `$env:TOR_BUNDLE_DIR` or
`C:\dev\tor-bundle`), `-Vcpkg` (`$env:VCPKG_ROOT` or `C:\dev\vcpkg`), `-Cuda`
(`$env:CUDA_PATH` or the CUDA 12.9 install directory), `-BuildDir`
(`build-win`), `-Archs` (`50;61;75;86;89;120`), `-NoHandCubin`, `-Clean`.

The result is `build-win\PearlMiner.exe` (static C and CUDA runtimes, statically
linked OpenSSL, embedded Tor, about 36 MB) and `build-win\PearlMiner.exe.sha256`.

### Environment variables (testing)

| Variable | Effect |
|---|---|
| `PEARL_SASS_CUBIN` | path of a hand cubin to load instead of the embedded one, or `off` for the compiled kernel |
| `PEARL_SASS_FUNC` | kernel name to look up in that cubin |
| `PEARL_THEME` | `dark` or `light`: overrides the Windows app theme |
| `PEARL_SNAPSHOT_DIR` | the window renders itself into `<dir>\main.bmp` (and `settings.bmp` while Settings is open) every 5 s; used for screenshots on machines without a visible desktop, such as an SSH session |

### Validation status

Tested on a Windows build machine with an old Quadro (sm_50, scalar kernel):
`--selftest` (proofs accepted by the official verifier), `--selfcheck` (Tor
exit verified, nothing gets through after Tor stops), GUI start/stop with a dead
SOCKS proxy (stops by itself), and a full run through the built-in Tor and
WebTunnel bridges up to a Kryptex login and live jobs, then Stop and close (no
leftover Tor process or session directory). Not yet run on Windows: an sm_89
card loading the embedded hand cubin (the same files and loader settings were
checked on the Linux RTX 40 host, including the fallback on a wrong kernel
name), and RTX 30/50 cards.

Source files: `src/apps/gui_win.cpp` (window, Tor/engine control, CLI modes),
`src/gui/settings.*` (settings file and validation), `src/gui/gpu_monitor.*`
(NVML), `windows/gui_win.rc.in` (embedded files), `windows/app.manifest`,
`assets/bridges.txt`, `assets/pearl.ico` (generated by `windows/make_icon.py`).
