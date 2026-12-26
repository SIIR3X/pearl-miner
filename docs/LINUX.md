# Linux and WSL2 application

`pearl-miner` is a single self-contained Linux x86_64 executable with the same logic as the
Windows application (docs/WINDOWS.md): the miner, a full-screen terminal dashboard, the official
Tor client with the WebTunnel pluggable transport (lyrebird), a list of WebTunnel bridges, and the
prebuilt hand-SASS kernel for RTX 40 cards. It runs on native Linux and on WSL2.

## Requirements

- An NVIDIA card (RTX 20 / 30 / 40 / 50; RTX 40 uses the hand-SASS kernel) and its driver.
  - **WSL2:** install the normal NVIDIA driver on Windows; WSL exposes it as
    `/usr/lib/wsl/lib/libcuda.so.1`. Do not install a Linux NVIDIA driver inside WSL. No CUDA
    toolkit is needed.
  - **Native Linux:** the proprietary driver (it provides `libcuda.so.1` and `libnvidia-ml.so.1`).
- glibc 2.38 or newer (Ubuntu 24.04, Debian 13, Fedora 39 and later), and `libz.so.1` (zlib,
  installed on every common distribution; used by Tor).
- The system CA certificates (`ca-certificates` package) for the TLS checks of the pool and of
  check.torproject.org.

Everything else is inside the file: libstdc++, OpenSSL and the CUDA runtime are linked statically;
`ldd pearl-miner` lists only `libcuda.so.1` and glibc.

## Install and run

```sh
sha256sum -c pearl-miner.sha256          # in the directory holding both files
chmod +x pearl-miner
./pearl-miner
```

On the first run, in a terminal, the program asks for:

1. the **payout address**: a `prl1...` address (checked as a bech32/bech32m string with the `prl`
   prefix, checksum included) or, for anything else, a Kryptex account name;
2. the **worker name** (default `rig1`; letters, digits, `-`, `_`, `.`);
3. which **Tor** to use: Enter for the built-in Tor, or the SOCKS port of a Tor you already run.

It saves them and starts mining. Later runs start mining directly. `./pearl-miner --setup` asks
again.

What happens then (identical to Windows):

- **Tor.** By default the built-in Tor starts privately with the WebTunnel bridges only
  (`UseBridges 1`, `ClientOnly 1`, SOCKS on a free `127.0.0.1` port). Tor and lyrebird are unpacked
  into a private session directory (`mkdtemp`, mode 0700, under `$TMPDIR` or `/tmp`), each file
  checked against the SHA-256 recorded at build time, and the directory is removed when the
  program ends. A directory left behind by a run that was killed is removed at the next start.
  Tor dies with the program (it gets SIGTERM if the miner ends, even on `kill -9`).
- **Existing Tor.** `--socks 127.0.0.1:9050` (Tor service) or `127.0.0.1:9150` (Tor Browser) uses a
  Tor you run instead. Only `127.x.x.x` literal addresses are accepted.
- **Exit check.** Before any pool traffic, the miner asks `check.torproject.org` through that proxy
  whether the connection exits through Tor. If not, it stops.
- **Pool.** It then connects to the Kryptex Pearl pool (TLS) through the same SOCKS port. There is no
  code path to the pool that bypasses the proxy.
- **Kill switch.** If the built-in Tor process stops, or the external SOCKS proxy stops answering
  (probed every 5 s), mining stops immediately.

## Dashboard

```
 Pearl Miner 1.0.0  .  NVIDIA GeForce RTX 4080 SUPER                    * Mining   up 00:02:10
 ---------------------------------------------------------------------------------------------
  Tor       * Connected through 17 WebTunnel bridges  (bootstrap 100%)  -  exit verified
  Pool      * prl-eu.kryptex.network:8048 (TLS)  -  job height ...  -  difficulty ...
  Payout      prl1...abcd  -  worker rig1
  Hashrate  191.20 TH/s  10 s avg  .  1 min 191.05 TH/s  .  2 s 192.3 TH/s
  Shares    accepted 3   rejected 0   stale 0  .  last 640 ms  .  one share every ~45 s
  Kernel    hand-SASS (sm_89)  .  GPU/CPU mismatches 0
  GPU       68 C  .  318 / 320 W  .  SM 2745 MHz  .  mem 11501 MHz  .  fan 80%  .  load 100%
 -- Log --------------------------------------------------------------------------------------
 [12:00:01] ...
```

(shown here in ASCII; the program uses box-drawing characters, a degree sign and a sparkline of
the 10 s average when the locale is UTF-8, and colours unless `NO_COLOR` is set.)

- **State**: Starting Tor, Verifying Tor exit, Connecting to pool, Mining, Waiting for work,
  Stopping, Stopped (with the reason in red when it stopped by itself).
- **Tor**: number of bridges, bootstrap progress, whether the exit was verified; or the external
  SOCKS proxy and whether it answers.
- **Pool**: host, current job height, share difficulty.
- **Payout**: the address with its middle hidden, and the worker.
- **Hashrate**: the main number is the **10 s average**, with the 1 min average and the engine's
  own 2 s figure next to it (the 2 s figure moves by a few percent because it counts whole
  attempts of ~26 ms), and a sparkline of the last minutes.
- **Shares**: accepted, rejected, stale (refused as stale by the pool, or found after the job
  changed and therefore not sent), latency of the last share (queued -> pool answer, including the
  Tor round trip), and the expected time between shares at the current difficulty.
- **Kernel**: hand-SASS or compiled, and the count of GPU results the CPU did not confirm (always 0
  on a healthy card).
- **GPU**: temperature, power draw / limit, SM and memory clocks, fan, load, read through NVML
  (`libnvidia-ml.so.1`, loaded at run time). Values the driver does not report (some are missing on
  WSL) are left out; without NVML the line says so.
- **Log**: the most recent lines.

Keys: `q` quit (clean stop: the engine waits a few seconds for the pool's answers to shares
already sent, then Tor stops and the session directory is removed), `l` show or hide the log, `r`
restart after mining stopped by itself. Ctrl+C is the same as `q`; a second Ctrl+C leaves at once.
The terminal is restored on every exit path, including crashes. The screen adapts to the window
size (best at 100 x 30 or larger).

### Plain mode

`--plain`, or automatically when stdout is not a terminal (pipes, `nohup`, systemd): one log line
per event, a `state:` line on every state change, a `status:` line every minute (averages, shares,
GPU), and a `SUMMARY` line at the end. SIGINT / SIGTERM stop cleanly. The exit code is 0 after a
requested stop or `--minutes`, 1 if mining stopped by itself (Tor lost, pool refused the login,
...), 2 for a usage or configuration error.

Example systemd user unit (`~/.config/systemd/user/pearl-miner.service`):

```ini
[Unit]
Description=Pearl miner

[Service]
ExecStart=%h/pearl-miner --plain
Restart=on-failure
RestartSec=30

[Install]
WantedBy=default.target
```

## Command line

| Command | Effect |
|---|---|
| `pearl-miner` | mines with the saved settings; asks for them on the first run |
| `--address ADDR` | payout for this run only (not saved): `prl1...` or a Kryptex account |
| `--worker NAME` | worker name for this run only |
| `--socks IP:PORT` | use your own Tor (SOCKS5 on `127.x.x.x`) instead of the built-in one |
| `--bridges FILE` | WebTunnel bridge lines for the built-in Tor, replacing the built-in list |
| `--minutes N` | stops after N minutes |
| `--plain` | line log instead of the dashboard |
| `--setup` | asks for the settings again and saves them |
| `--selftest [DIR]` | mines a made-up job offline (no network) and writes `report.txt`, `proofN.b64` and `job.txt` into `DIR` (default `./pearl-selftest`), verifiable with `tools/oracle` (docs/TESTING.md). Exit code 0 = proofs found and GPU/CPU agree |
| `--selfcheck [FILE]` (or `--check-tor`) | starts the built-in Tor, checks the Tor exit, stops Tor and checks that nothing gets through any more (kill switch); optional report file. With `--socks`, checks the exit of that Tor only. Does not contact the pool |
| `--gpu` | detected card and the kernel it uses |
| `--version`, `--help` | |

## Settings

Stored in `$XDG_CONFIG_HOME/pearl-miner/config` (default `~/.config/pearl-miner/config`), directory
0700, file 0600:

```
address=prl1...
worker=rig1
socks=
```

`socks=` empty means the built-in Tor. Nothing else is written (no log file, no Tor state outside
the session directory). Command-line flags are never saved. Delete the file to reset.

A `bridges.txt` in the same directory (one `webtunnel ...` line per bridge) replaces the built-in
bridge list, as `bridges.txt` next to `PearlMiner.exe` does on Windows.

Advanced variables (tests): `PEARL_POOL` (`host:port`, default `prl-eu.kryptex.network:8048`),
`PEARL_TLS`, `PEARL_PASSWORD`, `PEARL_KERNEL`, `PEARL_M` / `PEARL_N` / `PEARL_K`,
`PEARL_SASS_CUBIN` (`off` = compiled kernel, or a path), `PEARL_SASS_FUNC`, and the run-time knobs
listed in README.md. `PRL_ADDRESS` / `PEARL_ACCOUNT`, `PEARL_WORKER` and `PEARL_PROXY` act like
`--address`, `--worker` and `--socks`. `--env FILE` reads them from a file.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `no CUDA-capable device` / `CUDA driver ... insufficient` | WSL: update the Windows NVIDIA driver, run `wsl --update`, and check that `/usr/lib/wsl/lib/libcuda.so.1` exists. Native: install the proprietary driver. |
| `error while loading shared libraries: libcuda.so.1` | no NVIDIA driver visible; on WSL check `ldconfig -p \| grep libcuda` (WSL writes `/etc/ld.so.conf.d/ld.wsl.conf`). |
| `GLIBC_2.38 not found` | the distribution is too old (glibc < 2.38): use Ubuntu 24.04 or newer, or build from source (below). |
| Tor stays at a low bootstrap percentage, then "Tor could not connect through the bridges" | the bridges are blocked or down on this network: put fresh WebTunnel bridges (https://bridges.torproject.org, transport *webtunnel*) into `~/.config/pearl-miner/bridges.txt` or pass `--bridges FILE`; or use `--socks` with a Tor that works here. Check with `pearl-miner --selfcheck`. |
| `Tor exited: ...` right away | `libz.so.1` missing (install zlib), or the session directory is on a `noexec` file system: the program skips those automatically (`$TMPDIR`, `/tmp`, `$XDG_RUNTIME_DIR`, `~/.cache`); set `TMPDIR` to a directory that allows executing programs. |
| `traffic does not exit through Tor` | the SOCKS port given with `--socks` is not a Tor client, or check.torproject.org could not be reached through it. |
| `TLS: certificate authorities not found` / certificate errors | install `ca-certificates`; or set `SSL_CERT_FILE` to your CA bundle. |
| `no SOCKS proxy answers at 127.0.0.1:9050` | your Tor is not running, or listens on another port (`ss -ltn`). |
| GPU line: `sensors unavailable` | `libnvidia-ml.so.1` not found (WSL: `/usr/lib/wsl/lib`). Mining is not affected. |
| kernel line: `compiled (hand-SASS rejected)` | the driver refused the hand cubin (log shows why); the compiled kernel runs, a little slower. |
| the screen looks garbled | the terminal does not understand ANSI sequences: use `--plain`; `NO_COLOR=1` removes colours, `LANG=C` uses ASCII only. |
| started from a script under `timeout` or in the background | the dashboard still draws but does not read keys (it is not the terminal's foreground job); stop it with Ctrl+C / SIGTERM, or use `--plain`. |

## Building

On a Linux machine with the CUDA toolkit (12.x or 13.x; tested: Ubuntu 24.04 under WSL2, CUDA
13.3, g++ 13), CMake >= 3.22, and `libssl-dev` (static `libssl.a` / `libcrypto.a`):

1. Download the **Tor Expert Bundle** for `linux-x86_64` from
   `https://dist.torproject.org/torbrowser/<version>/` (the same version family as the Windows
   build; 16.0.1 with Tor 0.4.9.16 was used), together with its `.asc` signature and the
   `sha256sums-signed-build.txt` (+ `.asc`) of that release.
2. Verify it as for Windows: import the Tor Browser Developers signing key, fingerprint
   `EF6E 286D DA85 EA2A 4BA7 DE68 4E2C 6E87 9329 8290`
   (`gpg --keyserver hkps://keys.openpgp.org --recv-keys EF6E286DDA85EA2A4BA7DE684E2C6E8793298290`,
   or by WKD as described on support.torproject.org), then
   `gpg --verify tor-expert-bundle-linux-x86_64-<version>.tar.gz.asc tor-expert-bundle-linux-x86_64-<version>.tar.gz`
   and `gpg --verify sha256sums-signed-build.txt.asc sha256sums-signed-build.txt`, and compare
   `sha256sum tor-expert-bundle-linux-x86_64-<version>.tar.gz` with its line in that file.
3. Unpack it outside the repository: `mkdir tor-bundle && tar -xzf tor-expert-bundle-linux-x86_64-<version>.tar.gz -C tor-bundle`.
4. From the repository root:

```sh
linux/build-dist.sh /path/to/tor-bundle            # -> build-dist/pearl-miner and pearl-miner.sha256
```

Arguments: `TOR_BUNDLE_DIR [BUILD_DIR] [OUT_DIR]`; environment `CUDA_ARCHS` (default
`75;86;89;120`; CUDA 13 no longer targets sm_50 / sm_61, a CUDA 12 toolkit can add `50;61` as in the
Windows build), `NVCC`, `JOBS`. The script configures CMake with `-DPEARL_DIST=ON
-DTOR_BUNDLE_DIR=...`, which:

- embeds `tor/tor`, its three libraries (`libcrypto.so.3`, `libssl.so.3`, `libevent-2.1.so.7`),
  `tor/pluggable_transports/lyrebird`, `assets/bridges.txt`, and `kernels/gemm_sm89_hand.cubin`
  + `.info` (checked against `kernels/gemm_sm89_hand.cubin.sha256`; a warning if it was built from
  another `src/cuda/gpu_miner.cu`, see docs/WINDOWS.md for refreshing it) through a generated
  source using the assembler's `.incbin`, with each file's SHA-256;
- links libstdc++, libgcc, OpenSSL and the CUDA runtime statically, strips the binary, and turns
  the hand-SASS build pipeline off (the exported cubin in `kernels/`, if present, is used, as on
  Windows; without it the program runs the compiled kernel).

The hand-SASS cubin is loaded the same way as on Windows: on an sm_89 card it is unpacked into the
session directory and handed to the loader through `PEARL_SASS_CUBIN` and `PEARL_SASS_FUNC` (from
the `.info` file); if the driver or the loader's checks reject it, the compiled kernel runs and
the kernel line says so.

A normal development build (`cmake -S . -B build && cmake --build build`) builds the same program as
`build/miner`, without embedded files: it uses `--socks` / `PEARL_PROXY` or an unpacked bundle in
`PEARL_TOR_BUNDLE`, reads `./.env` like the older command-line miner, and loads the hand cubin the
build produced.

## Validation status

Tested on WSL2 (Ubuntu 24.04, RTX 4080 SUPER, Windows NVIDIA driver): `--selftest` (hand-SASS
cubin loaded from the embedded copy, 3 proofs accepted by the official verifier, a corrupted one
rejected), `--selfcheck` with the built-in Tor (exit verified, nothing gets through after Tor
stops) and with an external Tor service, refusal of a non-loopback SOCKS address, the dashboard
against the Kryptex pool through the built-in Tor and WebTunnel bridges (login, live jobs, shares
accepted, clean stop with no Tor process or session directory left behind), `kill -9` (Tor ends
with the miner, the session directory is removed at the next start).

Source files: `src/apps/miner.cpp` (program, Tor/engine control, modes), `src/tui/` (terminal and
dashboard), `src/linux/` (session directory, embedded files, settings file, NVML),
`linux/embed.cpp.in`, `linux/build-dist.sh`; shared with Windows: `src/apps/engine.*`, `src/net/`,
`src/gui/settings.cpp` (address / worker / SOCKS validation), `assets/bridges.txt`.
