# Testing

The miner is only useful if every proof it sends is valid. The tests check three things: the CPU
reference agrees with the official Pearl code, the GPU kernels agree bit for bit with the CPU
reference, and the proofs the miner writes are accepted by the official verifier.

## 1. ctest

```sh
cmake --build build -j
ctest --test-dir build --output-on-failure
```

| test | binary | checks |
|---|---|---|
| `core` | `test_core tests/vectors/*.txt` | the CPU reference (`src/core`) against vectors produced by the official code through `tools/oracle` (`pearl-oracle gen`): configuration, job key, Merkle roots, seeds, noise of A and B, jackpot words and hashes of all tiles, bounds, serialized proof and its base64 form (each vector also records that the official verifier accepts it); several shapes and tile patterns (16 x 16, 8 x 16 lane tiles, 8 x 32 pair tiles, rank 256) |
| `net` | `test_net gztest` + `gzip -dc` | Stratum message parsing and building, login checks and masking, gzip output readable by `gzip`, proxy safety: empty proxy, host name and non-loopback addresses refused, no connection without a proxy, unreachable proxy gives an error and no fallback (not run on Windows) |
| `gpu` | `test_gpu` | every kernel (Tensor, Turing, scalar) against the CPU reference: several shapes, k from 2048 to 65536, generated and constant operands, B' noised on the GPU, the generated-B path; prints `GPU TEST: <n> tiles compared against the CPU reference: ok` |

Environment variables reach `test_gpu`, so the same test covers other settings, for example
`PEARL_GRID=3` (several tiles per CTA) or `PEARL_RASTER=r8s` / `PEARL_RASTER=0` (tile orders).

`test_gpu` prints the `[sass]` line of the loader, so the log shows whether the hand cubin or the
compiled kernel ran.

## 2. Compiled kernel

Run the same tests without the hand-SASS cubin:

```sh
PEARL_SASS_CUBIN=off ctest --test-dir build --output-on-failure
```

Both runs must pass. The log must show `[sass] hand cubin disabled`.

## 3. Multi-tile gate: `tools/sass/gate.sh`

The test shapes of `test_gpu` are small, so with the default grid each persistent CTA computes only
one tile and the cross-tile code paths (peeled first step, cross-tile prefetch, hash of the previous
tile) would not be exercised. `gate.sh` runs `test_gpu` with the default grid and with
`PEARL_GRID=1, 2, 3, 7`, each under a timeout (`T`, default 300 s), for the given number of rounds:

```sh
tools/sass/gate.sh build/test_gpu        # 2 rounds = 10 runs
tools/sass/gate.sh build/test_gpu 4      # 20 runs
```

It prints `GATE test_gpu: <pass>/<total> ok` and exits non-zero on any failure or timeout. A broken
synchronisation edit usually shows up as a hang, which the timeout turns into a failure.

To check that the hand cubin is really executed, build a negative control: a cubin with one `IMMA`
of the steady-state loop replaced by a `NOP`, loaded with `PEARL_SASS_CUBIN=<path>`. `test_gpu` must
then FAIL (with the default grid and with `PEARL_GRID=3`).

## 4. Proofs against the official verifier

`miner --selftest DIR` mines a made-up job offline at the default dimensions (with an easy target),
recomputes every hit on the CPU, and writes:

- `DIR/proof0.b64`, `DIR/proof1.b64`, `DIR/proof2.b64`: plain proofs, base64;
- `DIR/job.txt`: one line `<header_hex> <cert_version> <nbits_hex>`.

It prints `selftest (...): 3 proof(s) in ... s, ... TH/s, GPU/CPU mismatches: 0` and exits 0 only if
it found proofs and had no mismatch.

`tools/oracle` is a small Rust program that calls the official Pearl crates (`zk-pow`,
`pearl-blake3`). Point the two `path =` dependencies of `tools/oracle/Cargo.toml` to your checkout of
the official Pearl repository, then:

```sh
cargo build --release --manifest-path tools/oracle/Cargo.toml
ORACLE=tools/oracle/target/release/pearl-oracle

build/miner --selftest /tmp/st
for p in /tmp/st/proof*.b64; do $ORACLE verify $(tr -d '\r' < /tmp/st/job.txt) "$p"; done   # each prints: ok (tr strips CRLF from Windows runs)
```

The CLI is `pearl-oracle verify <header_hex> <cert_version> <nbits|-> <proof.b64>`; it prints `ok`
or `ERR <reason>` (exit code 1). Always include a negative case: corrupt one proof (for example change
one base64 character in the middle) and check that the oracle rejects it (`ERR ...`, e.g. a hash
mismatch).

`pearl-oracle gen <m> <n> <k> <rank> <rows> <cols> <seed> <cert_version>` regenerates test vectors in
the `key=value` format of `tests/vectors/`.

Repeat the selftest with other settings that change the proofs, for example
`PEARL_A_FILL=rand PEARL_B_FILL=rand` (random operands) or `PEARL_LANETILE=0` builds.

## 5. Pool validation

After any change to the kernel, the tile geometry, k, or the operand policy, do a short real run
before mining for long:

```sh
build/miner --minutes 10
```

Check in the log:

- `Tor exit confirmed` before any pool connection, then `logged in`;
- `share N found ... queued` followed by `share N ACCEPTED after X ms`;
- the final `SUMMARY`: shares sent / accepted / rejected, and `GPU/CPU mismatches: 0`.

Expect about `rate x seconds / (TH per share)` shares; the log prints the TH per share of each job
(9007 TH at difficulty 2097152, so ~13 shares in 10 minutes at 192 TH/s). Short runs follow Poisson
statistics, so a 10-minute run validates correctness (no rejection, no mismatch), not the rate. Any
rejected share or mismatch is a bug: stop and investigate.

## 6. Before keeping a kernel change

1. `ctest` with the hand cubin and with `PEARL_SASS_CUBIN=off`;
2. `tools/sass/gate.sh build/test_gpu` (all runs ok, no timeout);
3. the negative control for any SASS change;
4. `miner --selftest` with 0 mismatches, and the oracle accepting all proofs and rejecting a corrupted one;
5. measurement per [PERFORMANCE.md](PERFORMANCE.md);
6. a short pool run if proofs could have changed.
