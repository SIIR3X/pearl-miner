# Architecture

This document describes the shipped design. Numbers quoted here were measured on our RTX 4080 Super
test card; [PERFORMANCE.md](PERFORMANCE.md) has the full history and the measurement protocol.

## 1. What one attempt computes

pearlhash V3 (dense, rank 128): for an m x k matrix A and an n x k matrix B (int8, values in
[-64, 64]), the miner computes C = A' . B'^T, where A' = A + noise(a_seed) and
B' = B + noise(b_seed) (noise values u1 - u2 in [-63, 63]). Every 128 columns of k (one "rank
step") each 16-cell jackpot tile folds its running int32 sums into a 16-word queue; at the end of k
the 16 words of each tile are hashed with BLAKE3 and compared against the bound. A tile whose
hash is below the bound is a hit, which becomes a plain proof (Merkle proofs of the tile's rows of
A and columns of B).

B is fixed for a job; A changes per attempt (a nonce prefix in its first row), so a new a_seed,
a new A permutation and a new A' are needed for every attempt.

## 2. The Tensor kernel (`gemm_kernel<false>`, sm_80 and up)

### Tile and warps

- One CTA computes a **128 x 256** output tile with **8 warps**; each warp owns a **64 x 64**
  sub-tile (2 row bands of 64 x 4 column quarters of 64).
- Products use INT8 `mma.sync.m16n8k32` with operands loaded by `ldmatrix`. Each thread holds
  4 x 8 x 4 = 128 int32 accumulators, which live for the whole of k (they are never reset, so k
  cannot be split into panels).
- k is consumed in **slices of 64 columns** (KC = 64). Two slices make one rank step of 128 columns.
- 1 CTA per SM: 224 registers per thread, no spills, 98336 bytes of dynamic shared memory.

### Persistent CTAs

- The grid is 1-D with **#SMs - 1** CTAs by default (79 on an 80-SM card). The free SM runs the
  preparation kernels of the next attempt during the gemm (section 5). `PEARL_GRID=<n>` overrides it.
- Each CTA walks its tiles t = cta, cta + grid, ... The per-warp progress counters count slices
  **across** the CTA's tiles (one global slice counter, 16 bits), so the pipeline never drains
  between tiles: the first slices of tile i+1 are prefetched while tile i finishes. If
  (tiles per CTA) x (k / 64) would overflow the counter, the host raises the grid.
- The BLAKE3 hash of tile i runs inside tile i+1, overlapped with its tensor work.

### Operand pipeline: NBUF = 4, barrier-free

- Four rotating shared-memory operand buffers, each holding one slice of A' (128 rows) and B'
  (256 rows), 64 bytes per row.
- At the start of slice g a warp issues the `cp.async` copies of slice **g + 2** (2-slice-ahead
  prefetch) into buffer (g + 2) % 4.
- There is no `__syncthreads` in the main loop. Each warp publishes a 16-bit **copies-done word**
  cw = g + 1 at the **start** of slice g, right after its prefetch commit and `cp.async.wait_group 1`
  ("my copies of slices <= g + 1 are complete"). Before reading slice g a warp polls until every
  warp's cw >= g.
- Invariants:
  - (I1) a warp reads slice g only after every warp's copies of slice g are complete;
  - (I2) a warp overwrites a buffer only after every warp has finished reading its previous content.
- **Why no reads-done word is needed at NBUF = 4.** The prefetch of slice g + 2 goes into buffer
  (g + 2) % 4 = (g - 2) % 4, issued after the poll for slice g has seen cw >= g from every warp.
  A warp posts cw = g at the start of slice g - 1, so in program order all its reads of slice g - 2
  are already issued (shared-memory accesses of a warp are processed in order). Hence every warp has
  finished slice g - 2, the old content of that buffer: (I1) implies (I2). With 3 buffers this does
  not hold and a second, reads-done word per warp would be required (an earlier 3-buffer kernel had a
  real race there, found with injected delays and fixed before the 4-buffer design replaced it).
  Both counters only grow, and no warp waits for progress beyond what it has itself awaited, so the
  scheme is deadlock-free.
- The poll loops are the hot spot of the synchronisation; on sm_89 they are rewritten in SASS
  ([SASS_PIPELINE.md](SASS_PIPELINE.md)).

### Shared-memory layout: swizzled 64-byte rows

- Rows are 64 bytes with no padding. The 16-byte chunk c of row r is stored at chunk
  **c ^ ((r >> 1) & 3)**.
- A quarter-warp of `cp.async` then writes one aligned 128-byte line (2 rows), and `ldmatrix` stays
  bank-conflict-free (the swizzle is a per-thread constant).
- The previous padded 80-byte stride split every copy across two 128-byte lines: 24 L2 sectors and
  15 requests per copy instead of 16 and 4, with the L2 tag lookups at ~97 % of peak, which was the
  real limiter of the kernel. The swizzle took the Tensor pipe activity from 87.8 % to 90.2 % (ncu)
  and cut the operand buffers from 92160 to 73728 bytes per 3 buffers, which later made room for
  the fourth buffer.

### Copies

- Warp w copies a contiguous block of rows; the copies of one thread are 512 bytes apart, which fits
  the signed 12-bit immediate offset of `LDGSTS`. So each slice needs one 64-bit global pointer per
  matrix, and the destination buffer offset is a rotating register.

### Fold and jackpot queue

- Every rank step (128 columns of k, i.e. every second slice) each jackpot tile XORs its running
  sums into one word v, pushed into the tile's 16-word queue: word s % 16 becomes v for the first 16
  steps, then rotl(word, 13) ^ v.
- **Lane tiles** (`PEARL_LANETILE=1`, CMake default): a jackpot tile is exactly the 8 x 16 cells that
  one lane holds in its accumulators (rows {g + 8j}, columns {2t + e + 8f}). The fold is then purely
  per thread (no cross-lane reduction) and each of the 32 lanes hashes its own tile. The proof pattern
  is rows {0, 8, ..., 56} x columns {0, 1, 8, 9, ..., 56, 57}; the host derives the patterns, the CPU
  check and the proof rows from `GpuMiner::tile_rows()` / `tile_cols()`. The pool accepts these proofs.
- `PEARL_LANETILE=0`: contiguous 16 x 16 tiles; the fold reduces across lanes with 16 independent
  `redux.sync.xor` and a 15-SEL selection tree. Must be set for both CUDA and C++ (CMake checks it).
- The 16 jackpot words of each lane live in a **per-SM global scratch** (`g_jack[smid][warp][word][lane]`,
  exclusive because only one CTA fits per SM), addressed through a pointer hidden behind an inline
  `mov` so that ptxas treats it as opaque memory. This frees the shared memory needed by the fourth
  operand buffer while keeping the kernel spill-free. The read-modify-write word of the next fold is
  loaded one step early.
- After the last step, each tile's 16 words are hashed with BLAKE3 (keyed by the attempt seed) and
  compared against the bound; hits are appended with `atomicAdd` to a small hit list.

### L2-aware tile order (`PEARL_RASTER`)

The host builds a tile map (row-block << 16 | column-block, every tile exactly once, checked on the
host), passes it to the kernel, which reads the entry of its next tile one tile ahead. Tile origins,
hits and proofs come from the map entry, so the order never changes the result. Patterns:

| pattern | order |
|---|---|
| `0` / `none` | linear order, no map (also selects the smaller default dims) |
| `lin` | linear order through the map (overhead check) |
| `rG[s]` | groups of G row-blocks; a group walks the columns, its G rows of a column consecutive; `s` = serpentine |
| `pG[:S]` | **default `p40`**: skewed `rG`; the G-row window slides by S rows (default S = G) while the group walks the columns, so new A' row-blocks arrive one at a time instead of all at once at each group start |
| `cH[s]` | groups of H column-blocks, walking the rows |

Why 40: with ~79 CTAs in flight, 40 row-blocks keep the working set around 40 MB, inside the 64 MB L2
(throughput and power fall off a cliff between 48 and 56 MB). DRAM traffic drops to a floor
(1.47 GB read per launch against 5.28 GB for `r8s`); the L2 -> SM traffic (61.8 GB per launch) is
fixed by the tile shape. Without a map, B' (n x k) must fit in L2 or the throughput collapses
(~80 TH/s at k >= 16384).

### Operand policy: A = B = 64

The protocol only requires A, B in [-64, 64]; the noise is fixed after the Merkle commitment. The
miner uses **A = B = 64 constants** (except the nonce prefix of A), so A' and B' stay positive
(1..127) and the tensor datapath toggles fewer bits: about -20 W at the same throughput, measured.
The A noise kernel then does not read or generate A. `PEARL_A_FILL` / `PEARL_B_FILL` = c in
[-64, 64] or `rand` restore other policies; proofs with either policy are accepted by the official
verifier.

## 3. Other kernels

- **`gemm_genb_kernel`** (sm_80+, generated-B path, `bench` with `PEARL_GEN_B=1` only): 128 x 128
  tile, B' generated in the kernel from a resident uniform table instead of being read from DRAM.
  Bit-exact but much slower (18 TH/s against ~80 TH/s for the DRAM path at the same large shape):
  B generation is latency-bound scalar work done by the threads that must issue the `mma`. Not used
  by the miner.
- **Turing kernel** (sm_75): 128 x 128 tile, 8 warps of 32 x 64, `mma` m8n8k16, synchronous copies,
  no pipelining. Validated on an RTX 40 card (same instructions), not on a real RTX 20.
- **Scalar kernel** (any card): one block per 16 x 16 tile, one thread per cell, plain integer
  multiply-adds. For correctness on old cards only.

`miner --gpu` prints which one is selected (compute capability >= 8.0: Tensor; 7.5: Turing; else
scalar). `PEARL_KERNEL` forces one.

## 4. Default dimensions

| card | m x n x k |
|---|---|
| Tensor kernel, L2 >= 60 MB, tile map active | 24576 x 25600 x 8192 (~27.6 ms per attempt on the test card) |
| Tensor kernel, L2 >= 60 MB, `PEARL_RASTER=0` | 24576 x 12288 x 4096 |
| Tensor kernel, smaller L2 | 16384 x 8192 x 4096 |
| Turing | 8192 x 8192 x 2048 |
| scalar | 512 x 512 x 2048 |

`PEARL_M`, `PEARL_N`, `PEARL_K` override them (m a multiple of 128, n a multiple of 256 for the Tensor kernel,
k a multiple of 2048).
k = 16384 was measured at the same throughput as k = 8192 for +15 W.

## 5. System pipeline (host and streams)

- **Two attempts in flight.** The engine always keeps 2 attempts queued, so the card never waits for
  the host; A' is double-buffered.
- **Preparation stream** (high priority): for attempt N + 1, `perm_a_kernel` computes the A
  permutation on the card (k/8 keyed BLAKE3 hashes) and `noise_a_tensor_kernel` writes A' directly in
  the kernel's slice layout (8 rows per block, 16-byte stores). With the persistent gemm holding 79
  SMs, this runs on the free SM during the gemm; the gap between two gemms is ~1-23 us and the wall
  throughput is ~99.6 % of the gemm alone.
- **Hit read-back** on its own copy stream after each gemm, so the compute stream chains gemms.
- **Per job**: B is uploaded once; at each job B' = B + noise(b_seed) is computed on the card
  (< 1 ms). The job key, both Merkle trees, b_seed and the B permutation are computed while the
  previous job's attempts are still running; the card idles < 1 ms per job change.
- **CPU re-verification**: for every hit, the CPU recomputes the tile from scratch (noises the 16 rows
  of A and B it needs with the reference code) and only sends the share if it matches.
- The network thread flushes queued shares at least every 10 ms. If the pool is silent for 10 minutes
  the connection is dropped and re-opened (through Tor).
