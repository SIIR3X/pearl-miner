# Performance

All numbers below were measured on our RTX 4080 Super test card (80 SMs, 64 MB L2, power limit
raised to 400 W, core clock not locked: ~2595 MHz boost) with CUDA 13.x. Every kept version was
bit-exact against the CPU reference before it was measured. Numbers measured in different sessions
can differ by ~0.5 TH/s for the same binary; each comparison below was made within one session.

## 1. Version history

TH/s = wall clock (`bench m n k seconds`, mean of alternating rounds). IMMA % = ncu Tensor pipe
activity at 7680 x 8192 x 4096 unless noted. W = board power (nvidia-smi) where it was recorded.

| version | change | shape (m x n x k) | TH/s | W | IMMA % |
|---|---|---|---|---|---|
| v0 | starting point: 128 x 256 tile, NBUF = 3 lock-free pipeline, CUDA only | 16384 x 8192 x 4096 | 158.5 | - | ~85 (ncu, k = 4096) |
| v1 | k limit lifted (16-bit progress counters) | 16384 x 8192 x 65536 | 138.9 | - | - |
| v3 | prep/compute streams, double-buffered A' | 16384 x 8192 x 4096 | 158.0 | 331 | - |
| v4 | register spills removed (255 -> 208 regs), 32-bit shared addressing, `--register-usage-level=8` | 16384 x 8192 x 4096 | ~159 | 323 | ~82 |
| v5 | hand-SASS poll rewrite, built and loaded by default | 24576 x 8192 x 4096 | 170.0-170.3 (compiled 162.3-165.4) | ~335 | 84.1 (at this shape) |
| v6 | persistent CTAs, cross-tile prefetch, hash of tile i in tile i+1, buffer-reuse race fixed | 24576 x 8192 x 4096 / 24576 x 12288 x 4096 | 177.4 / 178.9 | 361-372 | 87.8 |
| v7 | system: faster A noise kernel, A permutation on the GPU, grid #SMs - 1, B' noised on the GPU, new default dims | 24576 x 12288 x 4096 | 180.2 | 369 | - |
| v8 | swizzled 64-byte smem rows, copies-done posted at slice start, `redux.sync` fold | 24576 x 12288 x 4096 | 185.7 | 311 | 91.4 |
| v9 | NBUF = 4 (jackpot words moved to a per-SM global scratch), reads-done word removed | 24576 x 12288 x 4096 | 189.55 | ~300 | 93.57 |
| v10 | cheaper copies (LDGSTS immediate offsets, rotating buffer register) | 24576 x 12288 x 4096 | 190.7 (noise) | - | 94.05 |
| v11 | fold by 16 independent `redux.sync` | 24576 x 12288 x 4096 | 191.2 | 312-314 | 94.41 |
| v12 | lane tiles (8 x 16 jackpot tile per lane, no cross-lane fold) | 24576 x 12288 x 4096 | 189.6 (noise) | 305-311 | 95.14 |
| v13 | L2-aware tile order (`r8s`), large k | 24576 x 25600 x 8192 | 191.8 | 332 | 95.3 (at 24576 x 25600 x 8192) |
| v14 | operands A = B = 64, tile order `r32s` | 24576 x 25600 x 8192 | 192.2 | 289.6 | - |
| v14b | tile order `r40s`, then `p40` (shipped) | 24576 x 25600 x 8192 | unchanged (100.4 % measured) | ~287 | - |

Notes:

- From v10 on, several kernel gains are visible in ncu cycles (-0.4 to -0.8 % each) but within the
  wall-clock noise (~+-1 %); they were kept because cycles went down, IMMA went up and every gate passed.
- v13 raised throughput by ~1.3 % over the previous default dims but cost ~6 % more power; v14 took
  it back: against a v13-equivalent run in the same session (191.55 TH/s, 325.3 W), v14 gave
  192.2 TH/s at 289.6 W (-35.7 W, TH/W 0.589 -> 0.664). The operands account for ~-20 W, the tile
  order for ~-15.7 W.
- `r40s` measured 287 W against 304 W (`r8s`) and ~290 W (`r32s`) at 100.4 % of the throughput.
  `p40` was neutral against `r40s` at the default memory clock (same kernel time, +-1 W).
- With the memory clock locked at 5001 MHz (`nvidia-smi -lmc 5001,5001`, a host setting not applied by
  the miner) power dropped by a further ~15 W (272.6 W with `r40s`, -0.6 % throughput; 265.0 W with
  `p40`, kernel time +0.23 %).
- Pool runs through Tor at v8, v12, v13 (k = 8192) and v14: no share rejected, no GPU/CPU mismatch
  (one v14 run lost its last answers to a network outage on the test host, not to the proofs).
- Job switch (after v14b): at every pool job the card used to idle ~100-170 ms (job key, both
  Merkle trees and the B seed computed on the CPU with only two attempts queued). That was long
  enough for the driver to drop the clocks (~1590 MHz / 55 W on Windows) and take ~2 s to ramp back:
  ~3-5 % of the throughput lost in a pool run with frequent jobs. The CPU part now runs on a
  background thread while the card keeps mining the previous job; the switch itself is a drain of
  the queued attempts (~26 ms, card busy) plus the B noise on the card, measured idle 0.1-1.4 ms.
  Pool run through Tor, 3 min each, power/clock sampled every 0.2 s (WSL2 host, user clock
  profile ~2700 MHz / 320 W): before, 4 of 4 job changes dropped the clock to 1755-1935 MHz
  (2 samples below 200 W, down to 129 W); after, 0 of 3, clock never below 2700 MHz, power never
  below 263 W, mean 310.9 W vs 304.0 W, 30 s averages 192.5 vs 190.0 TH/s (within the noise).

## 2. Tried and rejected

Measured worse (or no better) and not kept:

| attempt | measured | why |
|---|---|---|
| B generated inside the gemm kernel (single buffer / double-buffered 128 x 128 tile) | 10.4 / 18.0 TH/s vs 80.5 for the DRAM path at 24576 x 25600 x 65536 | B generation is latency-bound scalar work on the threads that issue the `mma` |
| Locking the core clock lower | TH/W flat at ~0.48 from 2000 to 2700 MHz | no efficiency sweet spot (pre-v5 kernel) |
| `__launch_bounds__(256, 2)` / `-O3` / `--allow-expensive-optimizations` | spills, no gain / byte-identical SASS | shared memory allows only 1 CTA/SM anyway |
| 192 x 256 tile (NBUF = 2 or 3) | persistent: 176.1 vs 177.4 TH/s at k = 4096; best point 178.05 vs 180.7 | wins only when B' spills out of L2 (k >= 8192 without a tile map) |
| 192 x 256 with 12 x 16 lane tiles | +11 % cycles (86.0 % IMMA vs 95.65 %) | register pressure forces fold and hash out of the overlapped loop |
| 192 x 256 for power (no fold/hash overlap) | -18 W but 98.3 % of the throughput | does not hold the throughput |
| Larger tile in plain CUDA (forces NBUF = 2 + barriers) | IMMA 82 % -> 60 % | barriers serialize the pipeline |
| NBUF = 3 with a combined poll over both words | -0.1 / -0.4 % | waiting for both words first costs more than the saved round trip |
| Second group's A preloaded into registers, one progress word (`RFIX=2`) | +10.7 % cycles; with copies-done at slice start it is racy (wrong hashes) | ptxas publishes late; option removed |
| Strict reads-done store waiting on all LDSM scoreboards (`t_rdwait`) | +0.7 % cycles | NBUF = 3 only, removed |
| Copies-done posted after the first group instead of slice start | 91.27 vs 91.36 % IMMA (gap 0.75 pt before the `redux` fold) | the early warps wait longer |
| Early poll (read progress words in the previous slice's last row) | 76 % IMMA (-15 %) | breaks the anti-phase of the two warps sharing a tensor pipe |
| Start stagger of warps 4-7 | 0 | warps already self-organize in anti-phase |
| Renaming LDGSTS address registers | 0 | the partner warp already covers that stall |
| Software-pipelined fold | -1.5 % | ptxas schedules it worse |
| Waiting for the copies every other slice | +0.7 to +1.1 % cycles | the grouped check must cover one more slice of reads |
| Poll with a single `LDS.128` | hangs and races on the hardware | two `LDS.64` kept |
| Per-tile fold by row reduction (`FROW=2`) instead of `redux.sync` | +0.37 % cycles | replaced in v11 |
| Jackpot words in registers (lane tiles) | 255 regs with spills, IMMA 62-84 % | global scratch stays best |
| `mbarrier` instead of progress words | -1.6 pt IMMA, ~-1.8 % wall vs hand SASS | sm_89 has no `mbarrier.try_wait`, the wait is still a software poll |
| Cheaper per-tile hash (compress shared by 2 lanes) | +0.3 to +0.6 % cycles | the hash costs latency, not issue slots |
| Fold hand-scheduled into the IMMA gaps in SASS | up to +5.5 % cycles, at best neutral | gaps already used by the partner warp; breaks operand reuse |
| Warp specialization (8 compute + 1 copy warp) | IMMA 44 % | register file sub-partitions cap 9 warps at 168 regs/thread |
| Deferred fold (cross-lane reductions at tile end) | not feasible | needs 256 registers or 256 KB of smem per CTA |
| Noise kernel co-resident with 80 gemm CTAs, sparse A | 190.75 / 190.5 vs 191.05 TH/s | noise steals issue slots wherever it runs |
| Noise kernel grid capped at 80 blocks with the persistent gemm | 169.0 vs 175.6 TH/s (-3.8 %) | noise then only runs in the gemm's tail |
| gemm grid = #SMs (80) instead of #SMs - 1 | -0.9 % (v8), -1.1 % (v9) | no SM left for the next attempt's noise |
| Byte-SIMD noise kernel variant | +7 % instructions, not faster | `vadd4` is emulated on sm_89 |
| Prefetching the previous tile's jackpot words during slice 0 | +0.06 pt IMMA, cycles unchanged | within noise, not merged |
| DEPTH = 3 attempts in flight, CUDA graphs | 173.25 vs 173.30 TH/s / not needed | the host is never on the critical path |
| Large shapes without a tile map | ~80 TH/s at k >= 16384; 24576 x 12288 x 8192: 104.1 TH/s | B' no longer fits in L2 |
| k = 16384 instead of 8192 (with tile map) | 192.1 vs 192.0 TH/s, +15 W | no gain in tensor activity |
| Tile orders `r64s`, `c32s`, `c64s` | 341-350 W | working set over the L2 cliff (48-56 MB) |

## 3. Measurement protocol

- **One measurement at a time** on an otherwise idle card (utilization <= a few % before each
  variant). Build first; never measure while another GPU process runs.
- **Wall clock:** `build/bench m n k seconds` (2 attempts in flight, as the miner). Compare variants in
  **alternating rounds** (A, B, A, B, ...) of 15-30 s within one session and average the rounds.
  Rounds of one series agree within ~0.4 TH/s; between sessions expect up to ~0.5 TH/s.
  Use `PEARL_A_FILL=64 PEARL_B_FILL=64` to reproduce the miner's operand policy (bench defaults to
  random operands).
- **Kernel:** ncu on one launch at a fixed shape, 2 repeats per variant, alternating:
  `sm__pipe_tensor_op_imma_cycles_active.avg.pct_of_peak_sustained_active` (IMMA %) and
  `sm__cycles_elapsed.avg` (cycles). The reference shape 7680 x 8192 x 4096 is seconds long; noise
  is ~+-0.05 pt IMMA and ~+-0.3 % cycles between sessions. Hand cubins are profiled through the
  module loader like at run time.
- **Power:** nvidia-smi sampled every 250 ms during the bench, the first 5 s dropped:

  ```sh
  tools/pwr.sh 20 "v13|PEARL_A_FILL=rand PEARL_B_FILL=rand PEARL_RASTER=r8s" \
                  "default|PEARL_A_FILL=64 PEARL_B_FILL=64"
  ```

  Each argument is `label|ENV=... ENV=...`; the script runs `build/bench 24576 25600 8192 SECONDS`
  per variant and prints TH/s, W, TH/W, MHz and temperature. Run it from the repository root; repeat
  the list for a second round.
- Always record W and MHz with a throughput number: a lower clock (power or thermal limit) shows up
  as lower TH/s, not as a kernel regression.
- Gates before keeping a change: see [TESTING.md](TESTING.md).
