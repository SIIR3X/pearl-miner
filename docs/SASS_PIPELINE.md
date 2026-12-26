# Hand-SASS pipeline (sm_89)

On RTX 40 cards (sm_89) the miner runs a hand-tuned SASS version of the Tensor kernel
`gemm_kernel<false>`. It is not hand-written from scratch: ptxas compiles the kernel normally, the
build then rewrites a few instruction sequences of the compiled cubin, and at run time the result is
loaded as a separate module in place of the compiled kernel. Any problem, at build time or at run
time, falls back to the compiled kernel. The cubin never replaces code inside the executables.

Only the shipped layout is supported: **128 x 256 tile, NBUF = 4, swizzled shared memory, no
reads-done word** (see [ARCHITECTURE.md](ARCHITECTURE.md)).

## 1. Build

`cmake --build build` also builds the target `hand_cubin`, part of `all`. It is enabled only when
`89` is in `CMAKE_CUDA_ARCHITECTURES`, `PEARL_SASS=ON` (default) and the host is not Windows.

```
hand_cubin (CMake)
  -> tools/sass/make_hand_cubin.sh  libpearl_gpu.a  build/  TRANSFORM  build/gemm_hand.sm_89.cubin
       -> tools/sass/build_hand.sh
            (a) cuobjdump -xelf: extract the sm_89 cubin that defines gemm_kernel<false>
            (b) CuAssembler: cubin -> build/sass/orig.cuasm
            (c) transform:   orig.cuasm -> hand.cuasm   (tools/sass/transforms/tp_poll.py)
            (d) CuAssembler: hand.cuasm -> cubin
            (e) tools/sass/rawpatch.py: restore the instructions CuAssembler cannot encode
       -> sanity checks, then build/gemm_hand.sm_89.cubin + .status
```

- The target depends on `pearl_gpu` and on `tools/sass/*`, so it reruns after every kernel change.
- The extracted cubin is byte-identical to the one inside the executables.
- The pipeline is deterministic: same compiled cubin + same transform = same output bytes.
- Log: `build/sass_build.log`. Work files: `build/sass/` (`orig.cuasm`, `hand.cuasm`, `kernel.name`).

CMake options:

| option | default | role |
|---|---|---|
| `PEARL_SASS` | `ON` | `OFF` disables the target and the compiled-in default path |
| `PEARL_CUASM_DIR` | `$HOME/CuAssembler` | CuAssembler checkout (used read-only) |
| `PEARL_SASS_TRANSFORM` | `tools/sass/transforms/tp_poll.py` | transform applied in step (c) |
| `PEARL_SASS_CUBIN` | empty | another compiled-in default cubin path |

CuAssembler must be able to disassemble and reassemble sm_89 cubins produced by your CUDA toolkit.
If it cannot, the build reports it and the compiled kernel is used.

### `rawpatch.py`

The jackpot words live in a global scratch reached through a generic 64-bit pointer, and
CuAssembler cannot reproduce the encoding of those generic 64-bit `LD` / `ST` instructions. The
transform replaces each of them by a marker instruction (`IADD3 RZ, RZ, 0x5eedNNNN, RZ`) and lists
the original 16-byte encodings in `hand.cuasm.raw`. After reassembly `rawpatch.py` writes the
original encodings back, then checks with `cuobjdump` that each patched instruction disassembles to
exactly its original text and that no marker is left; otherwise it fails.

## 2. The transform: `transforms/tp_poll.py`

The wrapper `tools/sass/transforms/tp_poll.py` drives the core rewrite `tools/sass/tp_poll.py` over
the progress-word poll loops of `gemm_kernel<false>`.

- **Shape-based.** Each ptxas poll loop is found by its shape (an `LDS.64 [imm]` at a loop label, the
  dependent ALU chain, the backward `BRA`), not by offset or label number, so unrelated changes in the
  kernel or new labels do not matter.
- **Layout detection.** The lowest `LDS.64 [imm]` address at a poll-loop head is the copies-done array.
  Its value identifies the layout; for the shipped kernel it is `0x18000` (4 operand buffers of
  (128 + 256) rows x 64 bytes), with no reads-done array. An unknown address is refused.
- **Exact count.** The transform requires exactly the expected number of rewritten polls for the
  layout (4 copies-done polls: the peeled first step and the steady-state loop, two slices each) and
  refuses otherwise.
- **Before (ptxas):** per 64-bit word, an `LDS.64`, then 9 dependent 64-bit `IMAD.WIDE` operations,
  then a `BRA`; the second word is read only after the first. 23-24 instructions.
- **After:** both `LDS.64` are independent. Each 32-bit half w (two 16-bit counters) is tested as
  `t = (w | 0x80008000) - ch * 0x10001`, and "some warp is behind" is
  `(t0 & t1 & t2 & t3 & 0x80008000) != 0x80008000`, computed with 3-input `LOP3`. 15-16 instructions,
  no extra register (`IMAD Rd, Rch, -0x10001, Rd`). This is exactly the source's test for
  counters <= 32767 (checked by brute force).
- **Safety asserts.** The loop may only name its data registers, the target register and pure
  temporaries; a liveness analysis over the control-flow graph (branches followed, predicated writes
  handled) proves that all of them are dead after the loop.
- Removed instructions become `NOP`s at the end of the kernel; CuAssembler regenerates labels and
  `nv.info` offsets.
- Two lessons kept in `tools/sass/sasslib.py`: a removed instruction must hand its stall count and its
  yield bit to the instruction before it (without the yield bit a kernel spun forever), and the poll
  does not use a single `LDS.128` (it caused hangs and races on the hardware).

`tools/sass/transforms/identity.py` is the no-op transform, useful to check that a round trip through
CuAssembler is byte-identical and runs at the compiled kernel's speed.

## 3. Build-time safety

`make_hand_cubin.sh` **never fails the build**. On any problem it deletes the cubin (including a stale
one from a previous build), writes `FAILED: <reason>` to `build/gemm_hand.sm_89.cubin.status`, prints
`-- [sass] WARNING: hand cubin NOT built (...)` and exits 0. Reasons include: `python3`, `cuobjdump` or
CuAssembler missing, a transform assertion (ptxas output changed), or a failed check below.

Checks on the reassembled cubin, done with `cuobjdump`, independently of CuAssembler:

- it disassembles;
- it differs from the compiled cubin (the transform did something);
- the number of `IMMA` instructions is unchanged;
- the counts of memory operations are unchanged (generic 64-bit `LD` / `ST`, `LDG`, `STG`, `ATOMG`),
  which catches a 64-bit address re-encoded as 32-bit.

On success the status file holds `ok: tp_poll.py on <kernel> from libpearl_gpu.a, <size> B, sha256 ...`.

## 4. Loading at run time (`load_hand_gemm` in `src/cuda/gpu_miner.cu`)

- Needs a CUDA >= 12.4 build (driver API calls for parameter introspection); otherwise
  `PEARL_SASS_CUBIN` is ignored with a message.
- Default path: `build/gemm_hand.sm_89.cubin`, compiled into the executables as an absolute path.
- `PEARL_SASS_CUBIN=<path>` loads another cubin; `PEARL_SASS_CUBIN=off` (or `0`, `none`) disables it.
- `PEARL_SASS_FUNC=<name>` sets the kernel name to look up in the cubin (default: the mangled name of
  the compiled `gemm_kernel<false>`; useful for a cubin built from another build whose anonymous
  namespace hash differs).
- Once per process, at the first Tensor `GpuMiner`, with `cuModuleLoadData` in the runtime's primary
  context. Before use:
  - the file must be a complete little-endian ELF64 `EM_CUDA` object (headers, sections and segments
    in bounds), since `cuModuleLoadData` takes no size;
  - the function must exist, with exactly the compiled kernel's parameter count (11) and the same
    offset and size for every parameter;
  - the maximum dynamic shared memory is set to the kernel's size and at least 256 threads per block
    must be allowed.
- Launch: `cuLaunchKernel` with the same grid, block, shared memory, stream and arguments as the
  compiled launch.
- Log on stderr:
  - success: `[sass] gemm_kernel<false> <- hand cubin <path> (<size> bytes; regs 224, local 0 B, ...)`;
  - failure: `[sass] cannot use hand cubin <path>: <reason>; falling back to the compiled gemm_kernel<false>`
    (if the cubin is missing, the reason comes from the `.status` file of the build);
  - disabled: `[sass] hand cubin disabled (PEARL_SASS_CUBIN=off) ...`.
- On a card other than sm_89, `cuModuleLoadData` fails, the failure is logged and the compiled kernel
  is used.

## 5. Measured gain

When the poll rewrite was first introduced (on an earlier, non-persistent kernel, 24576 x 8192 x 4096,
RTX 4080 Super test card):

| | compiled | hand SASS |
|---|---|---|
| ncu Tensor pipe activity | 81.5 % | 84.1 % |
| ncu cycles | 12.45-12.48 M | 12.07-12.09 M (-3.0 %) |
| wall clock (`bench ... 30`, alternating) | 162.3 / 165.4 TH/s | 170.0 / 170.3 TH/s (+3 to +4.7 %) |

The rewrite has been carried through every later kernel version; a build that falls back runs about
3 % slower, with no risk of wrong results.

## 6. After a ptxas or kernel change

If the poll loops keep their shape, nothing is needed. If the build prints the WARNING:

1. Read the assertion in `build/sass_build.log` and look at `build/sass/orig.cuasm`.
2. Find the poll loops: `LDS.64 Rx, [0x18000]` at a `.L_x_N` label, the `0x80008000` constant, the
   backward `BRA`.
3. Adapt the shape matching in `tools/sass/tp_poll.py`, or the expected count in
   `tools/sass/transforms/tp_poll.py` if the number of polls changed for a good reason.
4. Rebuild, then run the gates of [TESTING.md](TESTING.md) (`ctest`, `tools/sass/gate.sh`, selftest +
   oracle). An editing mistake usually shows up as a **hang**, not a wrong value: always run the GPU
   tests under `timeout` (`gate.sh` does).

Negative control: a cubin in which one `IMMA` of the main loop is replaced by a `NOP` must make
`test_gpu` fail (this proves the hand cubin is really executed). Target the steady-state loop or run
with `PEARL_GRID=3`: the peeled first step only runs from a CTA's second tile on.
