// CUDA kernels of the miner (pearlhash V3 dense, rank 128). See docs/ARCHITECTURE.md.
//
//  noise_a_kernel      : A' = A + noise(a_seed), one row per block (reference / fallback path).
//  gemm_kernel<false>  : the Tensor Core kernel (sm_80+, tuned for sm_89): C = A' * B'^T in 128x256
//                        tiles, INT8 mma.sync m16n8k32 (operands via ldmatrix), XOR fold of every
//                        jackpot tile every 128 columns of k, BLAKE3 hash of the jackpot, comparison
//                        with the bound. Persistent CTAs, 4 rotating cp.async operand buffers.
//  gemm_genb_kernel    : variant with B' generated in-kernel (base B = 0).
//  gemm_turing_kernel  : RTX 20 (sm_75) kernel.
//  gemm_scalar_kernel  : fallback for cards without usable Tensor Cores.
#include "gpu_miner.h"
#include "prep_kernels.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/agen.h"
#include "../core/blake3.h"

namespace pearl {

namespace {

constexpr int RANK = GpuMiner::RANK;
constexpr int BM = 128, BN = 256;    // output block per CTA (gen-B kernel, B' slice layout)
constexpr int WARPS = 8, AF = 4;     // 2 bands of 64 rows x 4 quarters of 64 columns; AF row fragments of 16 per warp
constexpr int KC = 64;               // slice of k loaded into shared memory
constexpr int STRIDE = KC + 16;      // padded row stride in shared memory (gen-B kernel)
constexpr int NBUF = 3;              // rotating A buffers of the gen-B kernel

// ---- gemm_kernel<false> tile configuration: 128x256 output tile per CTA, 4 operand buffers.
// FBM = 2 row bands * FAF * 16 rows (8 warps: wr = warp / 4 -> 2 bands, wc = warp % 4 -> 4 column quarters of 64).
constexpr int FBN = 256;                           // columns per CTA (4 quarters of 64)
constexpr int FAF = 4;                             // row fragments of 16 per warp band
constexpr int FBM = 32 * FAF;                      // rows per CTA
constexpr int FNBUF = 4;                           // rotating operand buffers
constexpr int FTW = FAF * 4;                       // tiles per warp (FAF row frags * 4 col frags of 16)
// Rows of 64 bytes (no padding) with the four 16-byte chunks of a row XOR-swizzled: chunk c of row r is
// stored at chunk c ^ ((r >> 1) & 3). Each quarter-warp cp.async then writes one aligned 128-byte line and
// ldmatrix stays conflict-free. With a padded 80-byte stride every 64-byte row crossed a 128-byte line,
// which split the copies: 24 L2 sectors instead of 16 and ~4x the L2 tag lookups per LDGSTS (measured:
// L2 tag-request rate at 96.7 % of peak, the kernel's bottleneck at the time).
constexpr int FSTRIDE = KC;                        // gemm_kernel<false> row stride in shared memory
constexpr int FBUF_BYTES = (FBM + FBN) * FSTRIDE;  // one operand buffer: A (FBM rows) then B (FBN rows)
// Jackpot words: in a static per-SM global scratch g_jack[smid][warp][word][lane] (16 KB per SM, one
// coalesced 128-byte line per warp access), not in shared memory: that is what lets 128x256 run 4 operand
// buffers. Exclusive per SM: FSMEM_BYTES (> half of the SM's shared memory) allows one gemm_kernel<false>
// CTA per SM at a time, and a CTA re-reads all its own words (hash) before it exits; the first 16 steps of
// every tile overwrite without reading. ptxas treats it as opaque memory, like shared memory (registers or
// a local array instead make it spill the main loop: measured).
constexpr int JG_SM = 256;              // > %smid of any sm_89 part
// Shared memory: FNBUF operand buffers, then the per-warp 16-bit copies-done progress words (16 bytes for
// 8 warps; 32 bytes are reserved, the layout the hand-SASS transform recognises).
constexpr int FSMEM_BYTES = FNBUF * FBUF_BYTES + 4 * WARPS;
static_assert(FSMEM_BYTES <= 101376, "gemm_kernel<false> shared memory above the 99 KB per-block limit of sm_89");
static_assert(2 * FSMEM_BYTES > 100 * 1024, "the per-SM jackpot scratch relies on one gemm_kernel<false> CTA per SM (shared memory)");
static_assert(FBM == (int)GpuMiner::TENSOR_BM, "keep GpuMiner::TENSOR_BM in sync with FBM = 32*FAF");
// Overlapped generated-B kernel (gemm_genb_kernel): a 128x128 column tile so B can be double-buffered
// (generation of slice c+1 overlaps the mma of slice c) while the resident uniform table still fits.
// 8 warps, each 64 rows x 32 columns (4 row fragments x 2 column pairs = 8 tiles/warp).
constexpr int BNG = 128;
constexpr int GB_AF = AF;                               // 4 row fragments of 16 (64 rows/warp)
constexpr int GB_NP = 2;                                // 2 column pairs of 16 (32 cols/warp)
constexpr int GB_TW = GB_AF * GB_NP;                    // 8 tiles per warp
constexpr int GABUF = BM * STRIDE;                      // one A buffer (128 rows)
constexpr int GAPOOL = NBUF * GABUF;                    // A pool, triple-buffered
constexpr int GBBUF = BNG * STRIDE;                     // one B buffer (128 rows)
constexpr int GNBUF_B = 2;                              // B double-buffered
constexpr int GBPOOL = GNBUF_B * GBBUF;
constexpr int GUB = BNG * RANK;                         // resident uniform table for B
constexpr int GJACK = WARPS * GB_TW * 16 * 4;           // jackpot words
constexpr int SMEM_GENB = GAPOOL + GBPOOL + GUB + GJACK + 2 * WARPS;
constexpr uint32_t MAX_HITS = 4096;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA ") + what + ": " + cudaGetErrorString(e));
}

struct SeedWords {
    uint32_t w[8];
};
struct BoundWords {
    uint32_t w[8];  // little-endian: w[7] = most significant
};

// ---------------------------------------------------------------- noise of A
// One block per row. The first 4 threads compute the 4 hashes that
// give the 128 uniform values of the row; all then apply
// noise[l] = u[p1[l]] - u[p2[l]].
struct PrefixWords { uint32_t w[4]; };

// slice_rows = 0: A' is written row by row. Otherwise in the layout gemm_kernel
// reads: by blocks of slice_rows rows, and inside a block slice by slice.
__device__ uint32_t g_jack[JG_SM][WARPS][16][32];
__global__ void noise_a_kernel(const int8_t* __restrict__ A, int8_t* __restrict__ An, const uint8_t* __restrict__ perm,
                               SeedWords seed, int k, int slice_rows, int gen, uint32_t gen_seed, PrefixWords prefix) {
    __shared__ int8_t u[RANK];
    const int row = blockIdx.x;
    if (threadIdx.x < RANK / 32) {
        uint32_t msg[16];
        for (int i = 0; i < 16; i++) msg[i] = 0;
        msg[0] = 1u + (uint32_t)row * (RANK / 32) + threadIdx.x;
        msg[8] = 0x65745f41u;  // "A_te"
        msg[9] = 0x726f736eu;  // "nsor"
        uint32_t out[8];
        b3::compress(seed.w, msg, 0, 64, b3::KEYED_HASH | b3::CHUNK_START | b3::CHUNK_END | b3::ROOT, out);
        for (int i = 0; i < 32; i++)
            u[threadIdx.x * 32 + i] = (int8_t)(((out[i / 4] >> (8 * (i % 4))) & 63) - 32);
    }
    __syncthreads();
    // Four bytes per thread and per step: one 32-bit read of A, eight bytes of
    // the permutation, one 32-bit write.
    const uint32_t* a = (const uint32_t*)(A + (size_t)row * k);
    uint32_t* o = (uint32_t*)(An + (size_t)row * k);
    for (int w = threadIdx.x; w < k / 4; w += blockDim.x) {
        // gen = 0: A is read. 1: A is computed (core/agen.h). 2: computed, except
        // its first 16 bytes, which carry the nonce and come as arguments.
        uint32_t av;
        if (gen == 0) av = a[w];
        else if ((gen == 2 || gen == 3) && row == 0 && w < 4) av = prefix.w[w];
        else if (gen == 3) av = gen_seed;   // constant A (set_a_fill): gen_seed = fill byte x4
        else av = gen_a_word(gen_seed, (uint32_t)row, (uint32_t)w);
        const uint32_t p0 = *(const uint32_t*)(perm + 8 * w), p1 = *(const uint32_t*)(perm + 8 * w + 4);
        uint32_t out = 0;
        for (int j = 0; j < 4; j++) {
            const uint32_t pp = j < 2 ? p0 >> (16 * j) : p1 >> (16 * (j - 2));  // (first, second) index of column 4w+j
            const int v = (int)(int8_t)(av >> (8 * j)) + u[pp & 0xff] - u[(pp >> 8) & 0xff];
            out |= (uint32_t)(v & 0xff) << (8 * j);
        }
        if (slice_rows)   // block of slice_rows rows, then slice of 64 columns, then row
            ((uint32_t*)An)[(size_t)(row / slice_rows) * slice_rows * (k / 4) + (size_t)(w / 16) * slice_rows * 16 + (row % slice_rows) * 16 + (w % 16)] = out;
        else o[w] = out;
    }
}

// Device code is compiled once per target architecture. HAS(x) is true when
// the architecture being compiled supports the instructions of generation x
// (and on the host pass, where it does not matter).
#ifdef __CUDA_ARCH__
#define PEARL_ARCH __CUDA_ARCH__
#else
#define PEARL_ARCH 9999
#endif
#define PEARL_HAS(arch) (PEARL_ARCH >= (arch))

// Hash of a finished jackpot, comparison with the bound, recording of a hit.
__device__ __forceinline__ void report_tile(const SeedWords& seed, const uint32_t jack[16], uint32_t trow, uint32_t tcol,
                                            const BoundWords& bound, uint32_t* hits, uint32_t* dump, int tiles_per_row) {
    uint32_t h[8];
    b3::compress(seed.w, jack, 0, 64, b3::KEYED_HASH | b3::CHUNK_START | b3::CHUNK_END | b3::ROOT, h);
    if (dump) {
        uint32_t* d = dump + ((size_t)(trow / 16) * tiles_per_row + tcol / 16) * 8;
        for (int i = 0; i < 8; i++) d[i] = h[i];
    }
    bool le = true;  // hash <= bound, comparison from the most significant word
    for (int i = 7; i >= 0; i--)
        if (h[i] != bound.w[i]) {
            le = h[i] < bound.w[i];
            break;
        }
    if (le) {
        uint32_t slot = atomicAdd(&hits[0], 1u);
        if (slot < MAX_HITS) {
            hits[1 + 2 * slot] = trow;
            hits[2 + 2 * slot] = tcol;
        }
    }
}

__device__ __forceinline__ uint32_t rotl(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

// ---------------------------------------------------------------- scalar kernel (any card)
// Fallback for cards without usable Tensor Cores (anything before the RTX 20
// series). One block per 16x16 tile, one thread per cell, plain integer
// multiply-adds. Orders of magnitude slower than the Tensor Core kernels.
__global__ void __launch_bounds__(256)
gemm_scalar_kernel(const int8_t* __restrict__ An, const int8_t* __restrict__ Bn, int k, SeedWords seed, BoundWords bound,
                   uint32_t* __restrict__ hits, uint32_t* __restrict__ dump, int tiles_per_row) {
    __shared__ __align__(16) int8_t sa[16][RANK];
    __shared__ __align__(16) int8_t sb[16][RANK];
    __shared__ uint32_t warp_x[8];
    __shared__ uint32_t jack[16];
    const int tid = threadIdx.x, r = tid / 16, c = tid % 16, lane = tid % 32;
    const int row0 = blockIdx.y * 16, col0 = blockIdx.x * 16;
    if (tid < 16) jack[tid] = 0;
    int32_t acc = 0;
    for (int l0 = 0, step = 0; l0 + RANK <= k; l0 += RANK, step++) {
        // 16 rows of A' and 16 rows of B'^T, 128 bytes each: one 16-byte copy per thread.
        {
            const int x = tid & 127, rr = x / 8, q = x % 8;
            if (tid < 128) *(uint4*)&sa[rr][q * 16] = *(const uint4*)(An + (size_t)(row0 + rr) * k + l0 + q * 16);
            else *(uint4*)&sb[rr][q * 16] = *(const uint4*)(Bn + (size_t)(col0 + rr) * k + l0 + q * 16);
        }
        __syncthreads();
        for (int l = 0; l < RANK; l++) acc += (int32_t)sa[r][l] * (int32_t)sb[c][l];
        // XOR of the 256 running sums: within each warp, then across the 8 warps.
        uint32_t x = (uint32_t)acc;
        for (int o = 16; o > 0; o >>= 1) x ^= __shfl_xor_sync(0xffffffffu, x, o);
        if (lane == 0) warp_x[tid / 32] = x;
        __syncthreads();                      // sums written; sa and sb free for the next slice
        if (tid == 0) {
            uint32_t t = 0;
            for (int w = 0; w < 8; w++) t ^= warp_x[w];
            jack[step & 15] = rotl(jack[step & 15], 13) ^ t;
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t j[16];
        for (int i = 0; i < 16; i++) j[i] = jack[i];
        report_tile(seed, j, row0, col0, bound, hits, dump, tiles_per_row);
    }
}

// Loads 4 matrices of 8 rows x 16 bytes from shared memory. Thread
// (g = lane/4, t = lane%4) receives, for each matrix, bytes 4t..4t+3 of its
// row g: the layout mma.sync expects.
#if PEARL_HAS(750)
__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const uint8_t* p) {
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
// Same, but the caller already holds the 32-bit shared-window address. Keeping
// shared pointers as 32-bit addresses (not 64-bit generic pointers, re-cvta'd
// per use) halves their register footprint and removes the per-call cvta in the
// inner loop -- the addressing that otherwise spills in gemm_kernel.
__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// XOR-reduces 8 per-thread words (one per tile) across the 32 threads of the
// warp with 8 shuffles. At each stage a thread hands over the tiles owned by
// the other half and keeps the rest: 4 + 2 + 1 shuffles, then 2 to merge the
// last four threads. On return, threads 4t to 4t+3 hold the full XOR for tile t.
__device__ __forceinline__ uint32_t warp_xor8(const uint32_t x[8], int lane) {
    uint32_t y[4], z[2];
    const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
    for (int j = 0; j < 4; j++)
        y[j] = (b4 ? x[4 + j] : x[j]) ^ __shfl_xor_sync(0xffffffffu, b4 ? x[j] : x[4 + j], 16);
    for (int j = 0; j < 2; j++)
        z[j] = (b3 ? y[2 + j] : y[j]) ^ __shfl_xor_sync(0xffffffffu, b3 ? y[j] : y[2 + j], 8);
    uint32_t v = (b2 ? z[1] : z[0]) ^ __shfl_xor_sync(0xffffffffu, b2 ? z[0] : z[1], 4);
    v ^= __shfl_xor_sync(0xffffffffu, v, 2);
    return v ^ __shfl_xor_sync(0xffffffffu, v, 1);
}
#endif

// ---------------------------------------------------------------- RTX 20 kernel (Turing, sm_75)
// Turing has INT8 Tensor Cores but only the small mma format (8x8x16), no
// cp.async and less shared memory. Block of 128x128 outputs per CTA, 8 warps
// of 32 rows x 64 columns, plain synchronous copies, no pipelining: correct
// first. Not run on a real RTX 20 card yet; validated on an RTX 40, which
// executes the same instructions.
constexpr int T_BM = 128, T_BN = 128, T_WARPS = 8, T_STRIDE = 80;
__global__ void __launch_bounds__(T_WARPS * 32)
gemm_turing_kernel(const int8_t* __restrict__ An, const int8_t* __restrict__ Bn, int k, SeedWords seed, BoundWords bound,
                   uint32_t* __restrict__ hits, uint32_t* __restrict__ dump, int tiles_per_row) {
#if PEARL_HAS(750)
    __shared__ __align__(16) uint8_t sA[T_BM][T_STRIDE];   // stride 80: no bank conflict for ldmatrix
    __shared__ __align__(16) uint8_t sB[T_BN][T_STRIDE];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int wr = warp / 2, wc = warp % 2;   // band of 32 rows, half of 64 columns
    const int mat = lane / 8, r8 = lane % 8;  // role of the thread in ldmatrix
    const int row0 = blockIdx.y * T_BM, col0 = blockIdx.x * T_BN;
    // ldmatrix: matrix j holds 8 rows x 16 bytes, i.e. one 8x16 operand fragment.
    const uint8_t* pa = &sA[wr * 32 + mat * 8 + r8][0];   // 4 row fragments
    const uint8_t* pb = &sB[wc * 64 + mat * 8 + r8][0];   // column fragments 0-3; +32 rows for 4-7

    int32_t c[4][8][2];                       // [row fragment][column fragment], 2 sums per thread
    for (int i = 0; i < 4; i++)
        for (int f = 0; f < 8; f++) c[i][f][0] = c[i][f][1] = 0;
    uint32_t jack[16];                        // rotating queue, as in the main kernel
    for (int i = 0; i < 16; i++) jack[i] = 0;

    for (int l0 = 0, chunk = 0; l0 + 64 <= k; l0 += 64, chunk++) {
        // 256 rows x 64 bytes = 1024 copies of 16 bytes, 4 per thread.
        for (int j = 0; j < 2; j++) {
            const int rr = tid / 4 + 64 * j, q = tid % 4;
            *(uint4*)&sA[rr][q * 16] = *(const uint4*)(An + (size_t)(row0 + rr) * k + l0 + q * 16);
            *(uint4*)&sB[rr][q * 16] = *(const uint4*)(Bn + (size_t)(col0 + rr) * k + l0 + q * 16);
        }
        __syncthreads();
        for (int kk = 0; kk < 64; kk += 16) {
            uint32_t a[4], b[8];
            ldmatrix_x4(a, pa + kk);
            ldmatrix_x4(b, pb + kk);
            ldmatrix_x4(b + 4, pb + 32 * T_STRIDE + kk);
            for (int i = 0; i < 4; i++)
                for (int f = 0; f < 8; f++)
                    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                                 : "+r"(c[i][f][0]), "+r"(c[i][f][1])
                                 : "r"(a[i]), "r"(b[f]));
        }
        if (chunk & 1) {
            // Fold every 128 columns of k. Tile (ti, tj) = row fragments 2ti, 2ti+1
            // and column fragments 2tj, 2tj+1.
            uint32_t x[8];
            for (int ti = 0; ti < 2; ti++)
                for (int tj = 0; tj < 4; tj++) {
                    uint32_t t = 0;
                    for (int i = 2 * ti; i < 2 * ti + 2; i++)
                        for (int f = 2 * tj; f < 2 * tj + 2; f++) t ^= (uint32_t)c[i][f][0] ^ (uint32_t)c[i][f][1];
                    x[ti * 4 + tj] = t;
                }
            const uint32_t head = rotl(jack[0], 13) ^ warp_xor8(x, lane);
            for (int i = 0; i < 15; i++) jack[i] = jack[i + 1];
            jack[15] = head;
        }
        __syncthreads();                      // everyone has read this slice
    }
    if ((lane & 3) == 0) {
        const int tl = lane >> 2;             // tile owned by this thread (see warp_xor8)
        report_tile(seed, jack, row0 + wr * 32 + (tl / 4) * 16, col0 + wc * 64 + (tl % 4) * 16, bound, hits, dump, tiles_per_row);
    }
#endif
}

// ---------------------------------------------------------------- GEMM + jackpot (RTX 30 and later)
#if PEARL_HAS(800)
__device__ __forceinline__ void mma_s8(int32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Asynchronous copy of 16 bytes, global memory to shared memory.
__device__ __forceinline__ void cp_async16(uint8_t* dst, const int8_t* src) {
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(addr), "l"(src) : "memory");
}
// The same copy with compile-time immediate offsets on both addresses ([sreg+SO], [greg.64+GO]).
// LDGSTS (sm_80/89) encodes a 20-bit shared and a signed 12-bit global immediate (-2048..2047,
// checked with ptxas), so GO must stay in that range.
template <int SO, int GO>
__device__ __forceinline__ void cp_async16_imm(uint32_t addr, const int8_t* src) {
    static_assert(GO >= -2048 && GO <= 2047, "LDGSTS global immediate is 12-bit signed");
    asm volatile("cp.async.cg.shared.global [%0+%2], [%1+%3], 16;\n" : : "r"(addr), "l"(src), "n"(SO), "n"(GO) : "memory");
}
// N copies at row strides SS (shared) / GS (global) from one base pair.
template <int J, int N, int SS, int GS>
__device__ __forceinline__ void cp_async16_rows(uint32_t addr, const int8_t* src) {
    if constexpr (J < N) { cp_async16_imm<J * SS, J * GS>(addr, src); cp_async16_rows<J + 1, N, SS, GS>(addr, src); }
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" : : : "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" : : : "memory"); }
__device__ __forceinline__ void cp_async_wait_all_but_one() { asm volatile("cp.async.wait_group 1;\n" : : : "memory"); }

// XOR-reduces 16 per-thread words (one per tile) across the 32 lanes: tile lane/2's XOR, valid on
// lanes 2t and 2t+1, from 16 independent redux.sync.xor (sm_80+) and a 15-SEL selection tree
// (instead of a 5-level dependent shuffle butterfly: 16 SHFL + ~46 SEL/XOR). Used by the
// contiguous 16x16 tiles (PEARL_LANETILE=0).
__device__ __forceinline__ uint32_t warp_xor16_redux(uint32_t x[16], int lane) {
#if PEARL_HAS(800)
    uint32_t r[16];
#pragma unroll
    for (int t = 0; t < 16; t++) r[t] = __reduce_xor_sync(0xffffffffu, x[t]);
    const int t = lane >> 1;
#pragma unroll
    for (int j = 0; j < 8; j++) r[j] = (t & 1) ? r[2 * j + 1] : r[2 * j];
#pragma unroll
    for (int j = 0; j < 4; j++) r[j] = (t & 2) ? r[2 * j + 1] : r[2 * j];
#pragma unroll
    for (int j = 0; j < 2; j++) r[j] = (t & 4) ? r[2 * j + 1] : r[2 * j];
    return (t & 8) ? r[1] : r[0];
#else
    return 0;
#endif
}

// Final per-tile jackpot hash + bound test (contiguous 16x16 tiles).
__device__ __forceinline__ void emit_tile_r(const SeedWords& seed, const BoundWords& bound, const uint32_t jack[16],
                                            uint32_t trow, uint32_t tcol, uint32_t* dump, int tiles_per_row, uint32_t* hits) {
    uint32_t h[8];
    b3::compress(seed.w, jack, 0, 64, b3::KEYED_HASH | b3::CHUNK_START | b3::CHUNK_END | b3::ROOT, h);
    if (dump) {
        uint32_t* d = dump + ((size_t)(trow / 16) * tiles_per_row + tcol / 16) * 8;
        for (int i = 0; i < 8; i++) d[i] = h[i];
    }
    bool le = true;  // hash <= bound, from the most significant word
    for (int i = 7; i >= 0; i--)
        if (h[i] != bound.w[i]) { le = h[i] < bound.w[i]; break; }
    if (le) {
        uint32_t slot = atomicAdd(&hits[0], 1u);
        if (slot < MAX_HITS) { hits[1 + 2 * slot] = trow; hits[2 + 2 * slot] = tcol; }
    }
}
// Lane tile (PEARL_LANETILE=1): origin (trow, tcol) with trow % 64 < 8 and tcol % 64 in {0,2,4,6}; dump index =
// rank of the tile in (row offset, column offset) order: R = (trow/64)*8 + trow%64, C = (tcol/64)*4 + (tcol%64)/2,
// tiles_per_row = n/16 column offsets.
__device__ __forceinline__ void emit_tile_lt(const SeedWords& seed, const BoundWords& bound, const uint32_t jack[16],
                                             uint32_t trow, uint32_t tcol, uint32_t* dump, int tiles_per_row, uint32_t* hits) {
    uint32_t h[8];
    b3::compress(seed.w, jack, 0, 64, b3::KEYED_HASH | b3::CHUNK_START | b3::CHUNK_END | b3::ROOT, h);
    if (dump) {
        uint32_t* d = dump + ((size_t)((trow >> 6) * 8 + (trow & 63)) * tiles_per_row + (tcol >> 6) * 4 + ((tcol & 63) >> 1)) * 8;
        for (int i = 0; i < 8; i++) d[i] = h[i];
    }
    bool le = true;
    for (int i = 7; i >= 0; i--)
        if (h[i] != bound.w[i]) { le = h[i] < bound.w[i]; break; }
    if (le) {
        uint32_t slot = atomicAdd(&hits[0], 1u);
        if (slot < MAX_HITS) { hits[1 + 2 * slot] = trow; hits[2 + 2 * slot] = tcol; }
    }
}

#endif

// The Tensor Core kernel. B' is read from DRAM (Bn), interleaved with A' in FNBUF buffers. Only the
// GEN_B=false instantiation exists: the template parameter is kept because the hand-SASS pipeline and
// the loader identify the kernel by its mangled name (gemm_kernelILb0E...). permB carries the optional
// L2-aware tile map (PEARL_RASTER), bseed is unused; the parameter list is part of the hand-SASS contract.
template <bool GEN_B>
__global__ void __launch_bounds__(WARPS * 32, 1)
gemm_kernel(const int8_t* __restrict__ An, const int8_t* __restrict__ Bn, int k, SeedWords seed, BoundWords bound,
            uint32_t* __restrict__ hits, uint32_t* __restrict__ dump, int tiles_per_row,
            const uint8_t* __restrict__ permB, SeedWords bseed, int ntiles) {
    static_assert(!GEN_B, "only gemm_kernel<false> exists (B' read from DRAM)");
#if PEARL_HAS(800)
    // FNBUF buffers, each: A (FBM rows) then B (FBN rows), swizzled rows of 64 bytes (see FSTRIDE).
    extern __shared__ __align__(16) uint8_t smem[];

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int wr = warp / 4, wc = warp % 4;   // band of 64 rows, quarter of 64 columns
    const int mat = lane / 8, r8 = lane % 8;  // role of the thread in ldmatrix

    constexpr int ST = FSTRIDE;               // row stride
    const int PB_BASE = FBM * ST;             // where B rows start in a buffer

    // Base addresses for ldmatrix (see ldmatrix_x4), in buffer 0. Carried as
    // 32-bit shared-window addresses (not 64-bit generic pointers): the whole
    // smem block lives in the shared window, so one cvta of the base and plain
    // 32-bit offsets give the same address with half the register footprint.
    const uint32_t smem_s = (uint32_t)__cvta_generic_to_shared(smem);
    // A, row fragment: matrices (rows +0, k +0), (+8, +0), (+0, +16), (+8, +16).
    // Every ldmatrix row index is (8-row aligned base) + r8, so the swizzle is the per-thread
    // constant sw = (r8 >> 1) & 3. The slice's second group (k + 32, i.e. chunks + 2) is then at
    // chunk ^ 2: +32 or -32 bytes depending on the thread (GA2 for A, GB2 for B).
    const int sw = (r8 >> 1) & 3;
    const uint32_t pa = smem_s + (wr * FAF * 16 + (mat & 1) * 8 + r8) * ST + (((mat >> 1) ^ sw) * 16);
    const int GA2 = (((mat >> 1) ^ sw) & 2) ? -32 : 32;
    // B, pair of column fragments: (col +0, k +0), (+0, +16), (+8, +0), (+8, +16).
    const uint32_t pb = smem_s + PB_BASE + (wc * 64 + (mat >> 1) * 8 + r8) * ST + (((mat & 1) ^ sw) * 16);
    const int GB2 = (((mat & 1) ^ sw) & 2) ? -32 : 32;

    // Copies: in global memory A' is stored by blocks of FBM rows and, inside a block, slice by slice:
    // the KC columns of slice 0 for the FBM rows, then slice 1, and so on (B' likewise by blocks of FBN
    // rows). Warp w copies the contiguous rows [w*FBM/8, (w+1)*FBM/8) of A (and [w*FBN/8, ...) of B),
    // 8 rows = 512 contiguous global bytes per LDGSTS (4 L2 lines, one aligned 128-byte smem line per
    // quarter-warp). The copies of one thread are 512 bytes apart, which fits LDGSTS' signed 12-bit
    // global immediate: one 64-bit pointer per matrix and slice serves all its copies.
    const int csw = ((tid / 4) >> 1) & 3;    // swizzle term of the row a thread copies into
    const int RP = WARPS * 8;                 // rows covered by one copy per thread

    int32_t c[FAF][8][4];                     // [row fragment][column fragment]
    for (int i = 0; i < FAF; i++)
        for (int f = 0; f < 8; f++)
            for (int x = 0; x < 4; x++) c[i][f][x] = 0;
    const int JACK_OFF = FNBUF * FBUF_BYTES;  // end of the operand buffers (progress words follow)
    // Lanes per tile of the contiguous-tile fold: warp_xor16_redux lands tile t in lanes 2t and 2t+1.
    constexpr int LPT = 32 / FTW;

    uint32_t a[4], b[4][4];                   // operands of the current group of 32 columns of k
    uint32_t x[FTW];                          // per-tile XOR of this thread's sums, for the fold
    // A's row fragment is used only during its own row of the i-loop, so it is
    // loaded just in time (one a[4], reused) instead of holding all AF fragments
    // live at once. With the 128 accumulators resident, the extra 12 registers
    // are exactly what used to push the loop-invariant global pointers into
    // local-memory spill. B stays prefetched (b[4][4]) because every b[p] is
    // reused across all rows.
    // The steps below are macros and not functions: the compiler refused to
    // inline lambdas called three times, and then placed the accumulators in
    // local memory (throughput divided by two).

    // A row fragment i, loaded just in time at the top of row i (see GROUP_GENERIC).
#define LOAD_A(i, offa) ldmatrix_x4(a, pa + (offa) + (i) * 16 * ST);
    // All four B column-pairs of a group, held live across the whole i-loop.
#define LOAD_B(offb)    for (int p = 0; p < 4; p++) ldmatrix_x4(b[p], pb + (offb) + p * 16 * ST);
    // Fold, every RANK columns of k: XOR of the 256 running sums of each tile. Word s % 16 of the
    // tile's jackpot receives step s: written once when k = 16 x RANK.
    const int otile = lane / LPT;             // contiguous tiles: tile whose jackpot this lane owns
    // PEARL_LANETILE=1: the jackpot tile is the 8x16 set of C cells this thread's accumulators hold
    // (rows g + 8j, columns 2t + e + 8f inside the warp's 64x64 block, g = lane/4, t = lane%4; mma
    // m16n8k32 C fragment): row pattern {0,8,..,56}, column pattern {0,1,8,9,..,56,57}. The per-step
    // fold is then purely per thread (no warp reduction, no select), running XOR in one register
    // (xlt); every lane owns its own 16 jackpot words and hashes its own tile.
    // PEARL_LANETILE=0: contiguous 16x16 tiles, x[16] reduced with warp_xor16_redux.
    constexpr int LANETILE = PEARL_LANETILE;
    static_assert(LANETILE == 0 || LANETILE == 1, "PEARL_LANETILE must be 0 or 1");
    uint32_t xlt = 0;
    // Unused lane-derived values, kept on purpose: without them NVVM orders a few register copies of the
    // main loop differently and ptxas emits a different schedule. The default build's gemm_kernel<false>
    // SASS is kept byte-identical to the measured kernel (docs/SASS_PIPELINE.md), so do not remove them.
    [[maybe_unused]] const bool jown = (lane % LPT == 0 || LPT >= 2) && otile < FTW;
    [[maybe_unused]] const int orow = otile >> 2, ocol = otile & 3;
    [[maybe_unused]] const uint32_t fm0 = 0u - ((uint32_t)otile & 1u), fm1 = 0u - (((uint32_t)otile >> 1) & 1u);
    [[maybe_unused]] const uint32_t fm2 = 0u - (((uint32_t)otile >> 2) & 1u), fm3 = 0u - (((uint32_t)otile >> 3) & 1u);
    uint32_t smid_;
    // %smid read together with the lane (a non-uniform result): ptxas then emits S2R (which CuAssembler can
    // encode) instead of S2UR ... SR_VIRTUALSMID (which it cannot). smid_ = %smid * 32 + lane.
    asm volatile("{ .reg .u32 t_; mov.u32 t_, %%smid; mad.lo.u32 %0, t_, 32, %1; }" : "=r"(smid_) : "r"(lane));
    smid_ >>= 5;
    // The pointer goes through an asm move so that the compiler does not see its address space: with a known
    // global (or local) pointer, ptxas spills the main loop (accumulator reshuffles at the step boundary, 150-370 B
    // of spills, measured); with this opaque one it emits generic ST/LD and stays spill-free.
    uint32_t* jg_;
    asm volatile("mov.b64 %0, %1;" : "=l"(jg_) : "l"(&g_jack[smid_ % JG_SM][warp][0][lane]));
    uint32_t* const jg = jg_;
    uint32_t jnext = 0;                     // prefetched word for the next push (see JPUSH)
    // The loads are volatile asm: pinned in program order (ptxas otherwise hoists these long-latency loads far
    // ahead, which made it spill the loop's pointers).
#define JG_LD(r, p) asm volatile("ld.u32 %0, [%1];" : "=r"(r) : "l"(p))
#define JG_ST(p, v) asm volatile("st.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory")
    // Push of the step's value v into word steps % 16. The word the next push combines with (word
    // (steps+1) % 16, written 16 steps earlier and not touched by this push) is loaded right after this
    // push's store, a whole step before it is needed (loading it right before the store waits for L2 once
    // per step: measured slower).
#define JPUSH(v) { uint32_t* const w_ = jg + (steps & 15) * 32; JG_ST(w_, steps < 16 ? (v) : rotl(jnext, 13) ^ (v)); \
        if (steps + 1 >= 16) JG_LD(jnext, jg + ((steps + 1) & 15) * 32); }
#define FOLD_REDUCE()                                              \
    {                                                              \
        if constexpr (LANETILE == 1) {                             \
            JPUSH(xlt) xlt = 0;                                    \
        } else {                                                   \
            const uint32_t v = warp_xor16_redux(x, lane);          \
            JPUSH(v)                                               \
        }                                                          \
        steps++;                                                   \
    }
#define TILE_XOR(i, p)                                                                             \
    {                                                                                              \
        uint32_t t = 0;                                                                            \
        for (int q = 0; q < 4; q++) t ^= (uint32_t)c[i][2 * (p)][q] ^ (uint32_t)c[i][2 * (p) + 1][q]; \
        if (LANETILE == 1) xlt ^= t; else x[(i) * 4 + (p)] = t;                                    \
    }
    // A group: 32 mma on the current operands. GROUP_FOLD is the first group
    // of a step: the fold of the previous step is not done right after its
    // last mma (the warp would have to wait for those mma to leave the Tensor
    // Cores before reading the accumulators: 15% of the Tensor Core time,
    // measured). Instead each tile is XORed just before its accumulators are
    // reused: its own mma, issued a whole group earlier, are long finished.
    // Which groups fold is known at compile time (see the loop), so the other
    // three groups of a step carry no fold code at all.
#define RELOAD_B(p, off) ldmatrix_x4(b[p], pb + (off) + (p) * 16 * ST);
    // GROUP_AND_RELOAD prefetches the next group's B column-pairs, each one right
    // after its last use in this group (during the last row). A's row fragment is
    // loaded just in time at the top of each row (LOAD_A): the previous row's
    // eight mma are still draining the Tensor Cores, so that ldmatrix overlaps
    // them. Reading all operands in a burst before the group left every warp
    // without an mma to issue at the same moment (11% of the Tensor Core time,
    // measured on a kernel reduced to its mma).
#define GROUP_GENERIC(FOLD, RELOAD, boff, aoff)                            \
    for (int i = 0; i < FAF; i++) {                                        \
        LOAD_A(i, aoff)                                                    \
        for (int p = 0; p < 4; p++) {                                      \
            if (FOLD) TILE_XOR(i, p)                                       \
            mma_s8(c[i][2 * p], a, b[p][0], b[p][1]);                      \
            mma_s8(c[i][2 * p + 1], a, b[p][2], b[p][3]);                  \
            if (RELOAD && i == FAF - 1) { RELOAD_B(p, boff) }              \
        }                                                                  \
    }
    // Fold of all tiles straight from the accumulators (after the last mma of a run).
#define FOLD_ALL()                                                         \
    {                                                                      \
        for (int i = 0; i < FAF; i++) {                                    \
            for (int p = 0; p < 4; p++) TILE_XOR(i, p)                     \
        }                                                                  \
        FOLD_REDUCE()                                                      \
    }
    // Second group of a slice (the k + 32 half), A loaded just in time.
#define GROUP2(aoff)                                                       \
    for (int i = 0; i < FAF; i++) {                                        \
        LOAD_A(i, aoff)                                                    \
        for (int p = 0; p < 4; p++) {                                      \
            mma_s8(c[i][2 * p], a, b[p][0], b[p][1]);                      \
            mma_s8(c[i][2 * p + 1], a, b[p][2], b[p][3]);                  \
        }                                                                  \
    }
#define GROUP_AND_RELOAD(boff, aoff) GROUP_GENERIC(0, 1, boff, aoff)
#define GROUP_FOLD_AND_RELOAD(boff, aoff) GROUP_GENERIC(1, 1, boff, aoff) FOLD_REDUCE()

    // Synchronisation between warps, without a barrier. Every warp copies
    // part of every row, so a warp may read slice g only once all eight have
    // seen their copies of it complete. Each warp publishes, in a 16-bit word
    // of shared memory, a slice number meaning "my copies of the slices before
    // it are complete" (PUBLISH, see the INVARIANT below). At the start of
    // slice g a warp checks that all eight words have reached g (AWAIT):
    // unless a warp is far behind, it does not wait. A __syncthreads() here
    // stopped all the warps at every slice and cost 14% of the Tensor Core
    // time (measured).
    // Copies are issued two slices ahead: under load they take more than
    // half a slice to arrive (measured: 9% of the Tensor Core time was lost
    // waiting for them with one slice of advance).
    // The words are 16-bit lanes, 4 warps per 64-bit word, compared with one SWAR test per word; the
    // clamp at 32767 is far above the protocol's own ceiling (k <= 65536, i.e. at most 1024 slices
    // per tile; the host keeps (tiles per CTA) * slices <= 32766).
    constexpr int PWORDS = (WARPS + 3) / 4;    // 64-bit words needed, 4 warps (16-bit lanes) per word
    volatile uint64_t* const progress = (volatile uint64_t*)(smem + JACK_OFF);   // PWORDS words
    uint16_t* const mine = (uint16_t*)progress + warp;
    const uint64_t HI = 0x8000800080008000ull, ONES = 0x0001000100010001ull;
    float pause = (float)tid;
#define BEHIND(w, ch) ((((progress[w] | HI) - ONES * (uint64_t)(ch)) & HI) != HI)        // some lane of word w < ch (< 32768)
    // Between two polls a waiting warp runs a short chain of slow dependent
    // instructions. A tight polling loop issues an instruction at nearly
    // every cycle and slows the other warp of its scheduler partition, which
    // then falls behind in turn (83.5% activity against 81.2%, measured).
    constexpr int SPIN = 6;
    // One word covers 4 warps; check every word that exists (PWORDS <= 4 for WARPS <= 16).
#define BEHIND_ANY(ch) (BEHIND(0, (ch)) || (PWORDS > 1 && BEHIND(1, (ch))) || (PWORDS > 2 && BEHIND(2, (ch))) || (PWORDS > 3 && BEHIND(3, (ch))))
#define AWAIT(ch) while (BEHIND_ANY(ch)) { for (int z = 0; z < SPIN; z++) pause = sqrtf(pause + 1.0f); }
#define PUBLISH(ch) { cp_async_wait_all_but_one(); *mine = (uint16_t)((ch) < 32767 ? (ch) : 32767); }
    const int chunks = k / KC;                // even: k is a multiple of RANK = 2 x KC; at most 1024 for k <= 65536 (checked by the host)
    // The loop body covers one step (two slices, four groups). The step's
    // first group folds the previous step; at the very first slice the
    // accumulators are still zero and that fold writes a zero into word 15
    // (steps = -1), which step 15 overwrites.
    //
    // INVARIANT (buffer reuse; g = global slice index, buffer g % 4, cw = per-warp copies-done word):
    //   (I1) a warp reads slice g only after every warp's copies of slice g are complete;
    //   (I2) a warp issues the copies of slice g+2 (into buffer (g+2) % 4 == (g-2) % 4) only after every
    //        warp has issued AND completed its last shared-memory read of slice g-2.
    // At the start of slice g a warp awaits every cw >= g (AWAIT), issues the 2-ahead prefetch of slice
    // g+2 and one commit group (always one per slice, also when empty), then posts cw = g+1 after
    // wait_group 1 (PUBLISH: "my copies of slices <= g+1 are complete") -> (I1).
    // (I1) implies (I2) with 4 buffers: warp X posts cw = h+1 at the START of slice h, i.e. after (program
    // order, in-order shared memory) all its reads of slices <= h-1. A warp that prefetches slice g+2 does
    // so at the start of slice g, after AWAIT(g) = every cw >= g = every warp has started slice g-1 =
    // every warp is done reading slice g-2, the previous content of that buffer. (Equivalently: while the
    // slowest warp is in slice s, no warp is past s+1, so the furthest prefetch, s+3, goes into buffer
    // (s-1) % 4, already fully read.) With 3 buffers a second, reads-done word would be needed.
    // The words only grow and each is advanced without waiting on another warp's progress past what the
    // publishing warp itself awaited, so the scheme is deadlock-free.
    // Ordering assumptions: a warp's shared-memory instructions are processed in issue order, and
    // cp.async data is visible to the other warps once wait_group returned in the copying warp.
    //
    // Persistent CTAs: gridDim.x CTAs loop over the output tiles t = blockIdx.x + i*gridDim.x. One
    // global slice counter gc runs across the CTA's tiles, so buffers, progress words and the 2-ahead
    // prefetch never restart: the last two slices of tile i prefetch slices 0 and 1 of tile i+1 (no
    // pipeline fill after the first tile). The last step of tile i is folded inside tile i+1's first
    // group (TILE_XOR then zero the accumulators), and tile i is hashed at the end of tile i+1's first
    // slice, while tile i+1's slices are already resident (its jackpot words stay valid until tile i+1
    // folds its step 0, one step later). The host keeps (tiles per CTA) * chunks <= 32766.
    {
    const int nbx = tiles_per_row / (FBN / 16);
    const int lane_ = tid % 32, warp_ = tid / 32;
    const uint32_t dA = smem_s + (warp_ * (FBM / 8) + lane_ / 4) * ST + (((lane_ % 4) ^ csw) * 16);
    const uint32_t dB = smem_s + PB_BASE + (warp_ * (FBN / 8) + lane_ / 4) * ST + (((lane_ % 4) ^ csw) * 16);
    const size_t toaA = (size_t)warp_ * (FBM / 8) * KC + lane_ * 16;
    const size_t toaB = (size_t)warp_ * (FBN / 8) * KC + lane_ * 16;
    static_assert(FBM % (WARPS * 8) == 0 && FBN % (WARPS * 8) == 0 && 8 * KC * (FBN / (WARPS * 8) - 1) <= 2047,
                  "per-warp contiguous copies with LDGSTS immediate offsets");
    // The prefetch's buffer offset ((g+2) % FNBUF) * FBUF_BYTES lives in a rotating register pfb (ptxas
    // keeps it uniform) instead of being recomputed per slice.
    uint32_t pfb = 2 * FBUF_BYTES;
    auto load_at = [&](const int8_t* a_, const int8_t* b_, int ch, int g) {   // a_/b_ carry the per-warp offsets
        const int buf = g < 0 ? (int)pfb : (g % FNBUF) * FBUF_BYTES;
        cp_async16_rows<0, FBM / RP, 8 * ST, 8 * KC>(dA + buf, a_ + ch * (FBM * KC));
        cp_async16_rows<0, FBN / RP, 8 * ST, 8 * KC>(dB + buf, b_ + ch * (FBN * KC));
    };
    // L2-aware tile order (PEARL_RASTER): the kernel never reads a B permutation, so the host passes in
    // permB an optional tile map (ntiles words, row-block << 16 | col-block, a permutation of the tiles);
    // nullptr = the linear order (row-block = t / nbx, col-block = t % nbx). The next tile's entry is
    // loaded a whole tile ahead (with nA/nB), and the current one is carried packed in tcur.
    const uint32_t* const tmap = reinterpret_cast<const uint32_t*>(permB);
    auto tmapf = [&](int t) -> uint32_t {
        return tmap ? __ldg(tmap + t) : ((uint32_t)(t / nbx) << 16) | (uint32_t)(t % nbx);
    };
    int tile = blockIdx.x;
    uint32_t tcur = tmapf(tile), tnxt = tcur;
    const int8_t* gA = An + (size_t)(tcur >> 16) * FBM * k + toaA;
    const int8_t* gB = Bn + (size_t)(tcur & 0xffff) * FBN * k + toaB;
    int ntile = tile + gridDim.x;
    const int8_t* nA = gA; const int8_t* nB = gB;
    if (ntile < ntiles) { tnxt = tmapf(ntile); nA = An + (size_t)(tnxt >> 16) * FBM * k + toaA; nB = Bn + (size_t)(tnxt & 0xffff) * FBN * k + toaB; }
    int steps = -1;
    int gc = 0;
    load_at(gA, gB, 0, 0);
    load_at(gA, gB, 1, 1);
    cp_async_commit();
    cp_async_wait_all();
    *mine = 0;
    __syncthreads();                          // the only barrier: slices 0 and 1 of the first tile are in place
    uint32_t prow = 0, pcol = 0;              // origin of the previous tile (hashed inside this one)
    // P_PREFETCH(g, ch): copies of slice g+2 (= chunk ch+2 of this tile, or of the next tile) into
    // buffer (g+2) % 4, then one commit group (always one per slice, also when empty, so wait_group 1
    // in PUBLISH keeps meaning "copies <= g+1 complete").
#define P_PREFETCH(g, ch) {                                                                 \
        if ((ch) + 2 < chunks) load_at(gA, gB, (ch) + 2, -1);                               \
        else if (ntile < ntiles) load_at(nA, nB, (ch) + 2 - chunks, -1);                    \
        pfb = pfb == (FNBUF - 1) * FBUF_BYTES ? 0u : pfb + FBUF_BYTES;                      \
        cp_async_commit(); }
#define P_SLICE_START(g, ch) { if ((g) > 0) AWAIT(g) P_PREFETCH(g, ch) PUBLISH((g) + 1) }
#define ZERO_TILE(i, p) { for (int q = 0; q < 4; q++) c[i][2 * (p)][q] = 0, c[i][2 * (p) + 1][q] = 0; }
    // First group of a tile after the first one: folds the previous tile's last step and zeroes the
    // accumulators tile by tile, right before their first mma of the new tile.
#define GROUP_FOLDZ_AND_RELOAD(boff, aoff)                                 \
    for (int i = 0; i < FAF; i++) {                                        \
        LOAD_A(i, aoff)                                                    \
        for (int p = 0; p < 4; p++) {                                      \
            TILE_XOR(i, p) ZERO_TILE(i, p)                                 \
            mma_s8(c[i][2 * p], a, b[p][0], b[p][1]);                      \
            mma_s8(c[i][2 * p + 1], a, b[p][2], b[p][3]);                  \
            if (i == FAF - 1) { RELOAD_B(p, boff) }                        \
        }                                                                  \
    }                                                                      \
    FOLD_REDUCE()
#if PEARL_LANETILE
    // The lane-tile hash sits behind an opaque always-true branch (as the hash of the contiguous tiles does
    // behind lane % 2 == 0), so that ptxas keeps it out of the surrounding IMMA stream.
    uint32_t ltgate_ = 1;
    asm volatile("mov.u32 %0, 1;" : "=r"(ltgate_));
#define P_EMIT(r0, c0) { if (ltgate_) { uint32_t jk_[16]; for (int j = 0; j < 16; j++) JG_LD(jk_[j], jg + j * 32); \
        emit_tile_lt(seed, bound, jk_, (r0) + wr * 64 + (lane >> 2), (c0) + wc * 64 + 2 * (lane & 3), dump, tiles_per_row, hits); } }
#else
#define P_EMIT(r0, c0) { if (lane % LPT == 0 && otile < FTW) { uint32_t jk_[16]; for (int j = 0; j < 16; j++) JG_LD(jk_[j], jg + j * 32); \
        emit_tile_r(seed, bound, jk_, (r0) + wr * FAF * 16 + (otile / 4) * 16, (c0) + wc * 64 + (otile % 4) * 16, dump, tiles_per_row, hits); } }
#endif
    // The previous tile is hashed at the end of slice 0 of the next one (P_EMIT in the peeled step): its
    // jackpot words are all written by then (its last step was pushed by GROUP_FOLDZ_AND_RELOAD) and are
    // only overwritten by the new tile's step 0 push, one step later. Keeping the hash out of the first
    // group keeps its registers off the accumulators' peak.
    for (;;) {
        const uint32_t trow = (tcur >> 16) * FBM, tcol = (tcur & 0xffff) * FBN;
        int chunk = 0;
        if (gc > 0) {                         // not the first tile: peeled first step
            P_SLICE_START(gc, 0)
            const int buf0 = (gc % FNBUF) * FBUF_BYTES;
            LOAD_B(buf0)
            GROUP_FOLDZ_AND_RELOAD(buf0 + GB2, buf0)
            steps = 0;
            GROUP2(buf0 + GA2)
            P_EMIT(prow, pcol)
            P_SLICE_START(gc + 1, 1)
            const int buf1 = ((gc + 1) % FNBUF) * FBUF_BYTES;
            LOAD_B(buf1)
            GROUP_AND_RELOAD(buf1 + GB2, buf1)
            GROUP2(buf1 + GA2)
            chunk = 2; gc += 2;
        }
        for (; chunk < chunks; chunk += 2, gc += 2) {
            P_SLICE_START(gc, chunk)
            const int buf0 = (gc % FNBUF) * FBUF_BYTES;
            LOAD_B(buf0)
            GROUP_FOLD_AND_RELOAD(buf0 + GB2, buf0)
            GROUP2(buf0 + GA2)
            P_SLICE_START(gc + 1, chunk + 1)
            const int buf1 = ((gc + 1) % FNBUF) * FBUF_BYTES;
            LOAD_B(buf1)
            GROUP_AND_RELOAD(buf1 + GB2, buf1)
            GROUP2(buf1 + GA2)
        }
        prow = trow; pcol = tcol;
        if (ntile >= ntiles) break;
        tile = ntile; gA = nA; gB = nB; tcur = tnxt;
        ntile = tile + gridDim.x;
        if (ntile < ntiles) { tnxt = tmapf(ntile); nA = An + (size_t)(tnxt >> 16) * FBM * k + toaA; nB = Bn + (size_t)(tnxt & 0xffff) * FBN * k + toaB; }
    }
    // Fold of the last step: nothing follows, so read the accumulators directly.
    FOLD_ALL()
    P_EMIT(prow, pcol)
#undef P_SLICE_START
#undef P_PREFETCH
#undef ZERO_TILE
#undef GROUP_FOLDZ_AND_RELOAD
#undef P_EMIT
    }
#undef PUBLISH
#undef AWAIT
#undef BEHIND_ANY
#undef BEHIND
#undef LOAD_A
#undef LOAD_B
#undef GROUP2
#undef GROUP_GENERIC
#undef GROUP_AND_RELOAD
#undef GROUP_FOLD_AND_RELOAD
#undef RELOAD_B
#undef TILE_XOR
#undef FOLD_ALL
#undef FOLD_REDUCE
#undef JPUSH
#undef JG_LD
#undef JG_ST
#endif  // PEARL_HAS(800)
}

// Overlapped generated-B kernel (sm_80+). 128x128 output block, 8 warps of
// 64x32. A is cp.async'd from DRAM (triple-buffered, as in gemm_kernel); B' is
// never read from DRAM: a resident uniform table (built once from bseed) feeds a
// double-buffered generator so slice c+1's B is produced while slice c's mma run.
// Base B = 0, so B' = B-noise; bit-exact against the CPU reference (test_gpu).
__global__ void __launch_bounds__(WARPS * 32, 1)
gemm_genb_kernel(const int8_t* __restrict__ An, int k, SeedWords seed, BoundWords bound,
                 uint32_t* __restrict__ hits, uint32_t* __restrict__ dump, int tiles_per_row,
                 const uint8_t* __restrict__ permB, SeedWords bseed) {
#if PEARL_HAS(800)
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int wr = warp / 4, wc = warp % 4;        // 2 row bands of 64, 4 column groups of 32
    const int mat = lane / 8, r8 = lane % 8;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BNG;

    int8_t* const uB = (int8_t*)(smem + GAPOOL + GBPOOL);
    uint32_t* const jsm = (uint32_t*)(smem + GAPOOL + GBPOOL + GUB) + (warp * GB_TW + lane / (32 / GB_TW)) * 16;

    const uint8_t* pa0 = smem + (wr * GB_AF * 16 + (mat & 1) * 8 + r8) * STRIDE + (mat >> 1) * 16;
    const uint8_t* pb0 = smem + GAPOOL + (wc * 32 + (mat >> 1) * 8 + r8) * STRIDE + (mat & 1) * 16;

    const int8_t* ga = An + (size_t)blockIdx.y * BM * k + (tid / 4) * KC + (tid % 4) * 16;
    uint8_t* da = smem + (tid / 4) * STRIDE + (tid % 4) * 16;
    const int RP = WARPS * 8;
    auto load_a = [&](int chunk) {
        const int buf = (chunk % NBUF) * GABUF;
        for (int j = 0; j < BM / RP; j++) cp_async16(da + buf + j * RP * STRIDE, ga + chunk * (BM * KC) + j * RP * KC);
    };

    // Resident uniform table: BNG rows x (RANK/32) keyed-BLAKE3 blocks, "B_tensor".
    for (int hb = tid; hb < BNG * (RANK / 32); hb += WARPS * 32) {
        const int row = hb / (RANK / 32), sub = hb % (RANK / 32);
        const uint32_t grow = col0 + row;
        uint32_t msg[16];
        for (int i = 0; i < 16; i++) msg[i] = 0;
        msg[0] = 1u + grow * (RANK / 32) + sub;
        msg[8] = 0x65745f42u;  // "B_te"
        msg[9] = 0x726f736eu;  // "nsor"
        uint32_t out[8];
        b3::compress(bseed.w, msg, 0, 64, b3::KEYED_HASH | b3::CHUNK_START | b3::CHUNK_END | b3::ROOT, out);
        for (int i = 0; i < 32; i++) uB[row * RANK + sub * 32 + i] = (int8_t)(((out[i / 4] >> (8 * (i % 4))) & 63) - 32);
    }
    __syncthreads();   // uB must be fully built before any thread reads it in gen_b (rows are written by other threads)
    // Generate slice `chunk` of B' into B buffer `bbuf`: each thread writes 32 of
    // the slice's bytes (row = tid/2, 32-byte half = tid%2).
    auto gen_b = [&](int chunk, int bbuf) {
        const int row = tid / 2, half = (tid % 2) * 32;
        const int8_t* u = uB + row * RANK;
        uint8_t* o = (uint8_t*)(smem + GAPOOL + bbuf * GBBUF) + row * STRIDE + half;
        const uint8_t* pm = permB + (size_t)(chunk * KC + half) * 2;
        for (int l = 0; l < 32; l++) o[l] = (uint8_t)((int)u[pm[2 * l]] - (int)u[pm[2 * l + 1]]);
    };

    int32_t c[GB_AF][2 * GB_NP][4];
    for (int i = 0; i < GB_AF; i++)
        for (int f = 0; f < 2 * GB_NP; f++)
            for (int q = 0; q < 4; q++) c[i][f][q] = 0;
    uint32_t a[GB_AF][4], b[GB_NP][4], x[GB_TW];

    const int chunks = k / KC;
    int steps = 0;
    gen_b(0, 0);
    load_a(0);
    load_a(1);
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();
    for (int chunk = 0; chunk < chunks; chunk++) {
        const int offa = (chunk % NBUF) * GABUF, offb = (chunk & 1) * GBBUF;
        for (int grp = 0; grp < 2; grp++) {       // two groups of 32 k-columns = one slice
            const int oa = offa + grp * 32, ob = offb + grp * 32;
            for (int i = 0; i < GB_AF; i++) ldmatrix_x4(a[i], pa0 + oa + i * 16 * STRIDE);
            for (int p = 0; p < GB_NP; p++) ldmatrix_x4(b[p], pb0 + ob + p * 16 * STRIDE);
            for (int i = 0; i < GB_AF; i++)
                for (int p = 0; p < GB_NP; p++) {
                    mma_s8(c[i][2 * p], a[i], b[p][0], b[p][1]);
                    mma_s8(c[i][2 * p + 1], a[i], b[p][2], b[p][3]);
                }
        }
        if (chunk & 1) {                          // fold once per RANK (two slices)
            for (int i = 0; i < GB_AF; i++)
                for (int p = 0; p < GB_NP; p++) {
                    uint32_t t = 0;
                    for (int q = 0; q < 4; q++) t ^= (uint32_t)c[i][2 * p][q] ^ (uint32_t)c[i][2 * p + 1][q];
                    x[i * GB_NP + p] = t;
                }
            const uint32_t v = warp_xor8(x, lane);
            uint32_t* const w = jsm + (steps & 15);
            *w = steps < 16 ? v : rotl(*w, 13) ^ v;
            steps++;
        }
        // Overlap: generate B[chunk+1] into the alternate buffer and prefetch
        // A[chunk+2] while this slice's mma drain. Different buffers -> no hazard.
        if (chunk + 2 < chunks) load_a(chunk + 2);
        cp_async_commit();
        if (chunk + 1 < chunks) gen_b(chunk + 1, (chunk + 1) & 1);
        cp_async_wait_all();
        __syncthreads();
    }
    if (lane % (32 / GB_TW) == 0) {
        const int tl = lane / (32 / GB_TW);
        uint32_t h[8], jack[16];
        for (int i = 0; i < 16; i++) jack[i] = jsm[i];
        b3::compress(seed.w, jack, 0, 64, b3::KEYED_HASH | b3::CHUNK_START | b3::CHUNK_END | b3::ROOT, h);
        const uint32_t trow = row0 + wr * GB_AF * 16 + (tl / GB_NP) * 16, tcol = col0 + wc * 32 + (tl % GB_NP) * 16;
        if (dump) {
            uint32_t* d = dump + ((size_t)(trow / 16) * tiles_per_row + tcol / 16) * 8;
            for (int i = 0; i < 8; i++) d[i] = h[i];
        }
        bool le = true;
        for (int i = 7; i >= 0; i--)
            if (h[i] != bound.w[i]) { le = h[i] < bound.w[i]; break; }
        if (le) {
            uint32_t slot = atomicAdd(&hits[0], 1u);
            if (slot < MAX_HITS) { hits[1 + 2 * slot] = trow; hits[2 + 2 * slot] = tcol; }
        }
    }
#endif
}

SeedWords seed_words(const Hash& h) {
    SeedWords s;
    memcpy(s.w, h.b, 32);  // little-endian host
    return s;
}

// ---------------------------------------------------------------- hand-SASS override
// The default build compiles in PEARL_SASS_CUBIN_DEFAULT = build/gemm_hand.sm_89.cubin,
// produced by the CMake target hand_cubin (tools/sass/make_hand_cubin.sh: transforms/tp_poll.py
// on the freshly compiled kernel, see docs/SASS_PIPELINE.md). PEARL_SASS_CUBIN=<path>
// overrides it; PEARL_SASS_CUBIN=off (or 0, none, empty) disables it. The cubin's
// gemm_kernel<false> replaces the compiled one.
// It is loaded once per process with the driver API, in the primary context the
// runtime uses, and launched with exactly the same grid/block/smem/stream/args.
// The function is looked up under the compiled kernel's own mangled name
// (PEARL_SASS_FUNC overrides), and its parameter layout (offset and size of every
// parameter) must equal the compiled kernel's. Any failure is logged and the
// compiled kernel is used instead.
#ifndef PEARL_SASS_CUBIN_DEFAULT
#define PEARL_SASS_CUBIN_DEFAULT ""
#endif
#if CUDA_VERSION >= 12040
std::string cu_err(CUresult r) {
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    return s ? s : "unknown driver error";
}

// cuModuleLoadData takes no size and crashes on a truncated image: check that
// the file is a complete ELF64 CUDA object first (headers and every section in bounds).
std::string elf_problem(const std::vector<char>& img) {
    auto rd = [&](size_t off, size_t n) -> uint64_t {
        uint64_t v = 0;
        if (off + n <= img.size()) memcpy(&v, img.data() + off, n);
        return v;
    };
    const size_t size = img.size();
    if (size < 64 || memcmp(img.data(), "\x7f" "ELF", 4) != 0) return "not an ELF file";
    if (img[4] != 2 || img[5] != 1) return "not a little-endian ELF64 file";
    if (rd(18, 2) != 190) return "not a CUDA object (e_machine != EM_CUDA)";
    const uint64_t phoff = rd(32, 8), shoff = rd(40, 8), phent = rd(54, 2), phnum = rd(56, 2), shent = rd(58, 2), shnum = rd(60, 2);
    if (phoff + phent * phnum > size || shoff + shent * shnum > size || shent < 64 || (phnum && phent < 56))
        return "truncated ELF (headers out of bounds)";
    for (uint64_t i = 0; i < shnum; i++) {
        const size_t h = shoff + i * shent;
        if (rd(h + 4, 4) != 8 /*SHT_NOBITS*/ && rd(h + 24, 8) + rd(h + 32, 8) > size) return "truncated ELF (section out of bounds)";
    }
    for (uint64_t i = 0; i < phnum; i++) {
        const size_t h = phoff + i * phent;
        if (rd(h + 8, 8) + rd(h + 32, 8) > size) return "truncated ELF (segment out of bounds)";
    }
    return "";
}

CUfunction load_hand_gemm() {
    const char* env = getenv("PEARL_SASS_CUBIN");
    const std::string path = env ? env : PEARL_SASS_CUBIN_DEFAULT;
    if (path.empty() || path == "0" || path == "off" || path == "OFF" || path == "none") {
        if (env && *PEARL_SASS_CUBIN_DEFAULT)
            fprintf(stderr, "[sass] hand cubin disabled (PEARL_SASS_CUBIN=%s); using the compiled gemm_kernel<false>\n", env);
        return nullptr;
    }
    CUmodule mod = nullptr;
    auto fail = [&](const std::string& why) -> CUfunction {
        fprintf(stderr, "[sass] cannot use hand cubin %s: %s; falling back to the compiled gemm_kernel<false>\n",
                path.c_str(), why.c_str());
        if (mod) cuModuleUnload(mod);
        return nullptr;
    };
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        // The build writes <cubin>.status; when the cubin is missing it says why
        // (pipeline tools missing, or the transform no longer matches ptxas's output).
        std::ifstream st(path + ".status");
        std::string why;
        if (st && std::getline(st, why) && !why.empty()) return fail("not built: " + why);
        return fail("cannot open the file");
    }
    std::vector<char> img((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const std::string bad = elf_problem(img);
    if (!bad.empty()) return fail(bad);

    // The compiled kernel: its mangled name and parameter layout are the reference.
    cudaFunction_t ref_rt = nullptr;
    if (cudaGetFuncBySymbol(&ref_rt, (const void*)gemm_kernel<false>) != cudaSuccess) return fail("cudaGetFuncBySymbol");
    CUfunction ref = (CUfunction)ref_rt;
    cuFuncLoad(ref);
    const char* ref_name = nullptr;
    CUresult r = cuFuncGetName(&ref_name, ref);
    if (r != CUDA_SUCCESS || !ref_name) return fail("cuFuncGetName: " + cu_err(r));
    const char* fname = getenv("PEARL_SASS_FUNC") ? getenv("PEARL_SASS_FUNC") : ref_name;

    if ((r = cuModuleLoadData(&mod, img.data())) != CUDA_SUCCESS) return fail("cuModuleLoadData: " + cu_err(r));
    CUfunction fn = nullptr;
    if ((r = cuModuleGetFunction(&fn, mod, fname)) != CUDA_SUCCESS)
        return fail(std::string("cuModuleGetFunction(") + fname + "): " + cu_err(r));
    size_t np = 0;
    for (;; np++) {
        size_t o1 = 0, s1 = 0, o2 = 0, s2 = 0;
        const CUresult a = cuFuncGetParamInfo(ref, np, &o1, &s1), b = cuFuncGetParamInfo(fn, np, &o2, &s2);
        if (a != CUDA_SUCCESS && b != CUDA_SUCCESS) break;
        if (a != b || o1 != o2 || s1 != s2)
            return fail("parameter layout differs from the compiled kernel at parameter " + std::to_string(np));
    }
    if (np != 11) return fail("unexpected parameter count " + std::to_string(np));
    if ((r = cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, FSMEM_BYTES)) != CUDA_SUCCESS)
        return fail("max dynamic shared memory: " + cu_err(r));
    int regs = 0, maxthr = 0, ssmem = 0, lmem = 0;
    cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn);
    cuFuncGetAttribute(&maxthr, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn);
    cuFuncGetAttribute(&ssmem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn);
    cuFuncGetAttribute(&lmem, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn);
    if (maxthr < WARPS * 32) return fail("max threads per block " + std::to_string(maxthr) + " < " + std::to_string(WARPS * 32));
    fprintf(stderr, "[sass] gemm_kernel<false> <- hand cubin %s (%zu bytes; regs %d, local %d B, static smem %d B, dynamic smem %d B)\n",
            path.c_str(), img.size(), regs, lmem, ssmem, FSMEM_BYTES);
    return fn;  // the module stays loaded for the life of the process
}
#endif

// Once per process (thread-safe static); nullptr = use the compiled kernel.
void* hand_gemm() {
#if CUDA_VERSION >= 12040
    static CUfunction fn = load_hand_gemm();
    return (void*)fn;
#else
    static bool warned = false;
    if (!warned && getenv("PEARL_SASS_CUBIN")) fprintf(stderr, "[sass] built with CUDA < 12.4: PEARL_SASS_CUBIN ignored\n");
    warned = true;
    return nullptr;
#endif
}

}  // namespace

GpuInfo query_gpu() {
    GpuInfo g;
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e == cudaErrorInsufficientDriver) {
        g.error = "the NVIDIA driver is too old: please update it";
        return g;
    }
    if (e != cudaSuccess || count == 0) {
        g.error = "no NVIDIA graphics card with a working driver was found";
        return g;
    }
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) {
        g.error = "cannot read the graphics card properties";
        return g;
    }
    g.found = true;
    g.name = p.name;
    g.major = p.major;
    g.minor = p.minor;
    const int cc = p.major * 10 + p.minor;
    g.kernel = cc >= 80 ? GpuKernel::Tensor : cc >= 75 ? GpuKernel::Turing : GpuKernel::Scalar;
    g.supported = true;
    g.note = g.kernel == GpuKernel::Tensor   ? "Tensor Core kernel"
             : g.kernel == GpuKernel::Turing ? "RTX 20 kernel (slower, never run on a real RTX 20 card)"
                                             : "no usable Tensor Cores: scalar kernel, very slow";
    return g;
}

GpuKernel kernel_from_name(const char* name) {
    const std::string s = name ? name : "";
    return s == "scalar" ? GpuKernel::Scalar : s == "turing" ? GpuKernel::Turing : s == "tensor" ? GpuKernel::Tensor : GpuKernel::Auto;
}
const char* kernel_name(GpuKernel k) {
    return k == GpuKernel::Scalar ? "scalar" : k == GpuKernel::Turing ? "turing" : k == GpuKernel::Tensor ? "tensor" : "auto";
}

void GpuMiner::default_dims(GpuKernel kernel, uint32_t& m, uint32_t& n, uint32_t& k) {
    if (kernel == GpuKernel::Auto) kernel = query_gpu().kernel;
    // An attempt should last a few milliseconds to a few seconds: jobs change every 20 seconds or so.
    k = 2048;
    // Tensor kernel: k = 4096. The target grows with k, so a tile is worth
    // twice as much and costs twice as much; but each block ends with a hash
    // per tile during which its Tensor Cores idle, and a longer dot product
    // halves that share (77% to 81% activity, measured; the pool accepts the
    // larger proofs). B' (n x k) must stay resident in L2.
    // n: the noise of A costs m*k per attempt against m*n*k of gemm, so a wider B dilutes it. Without
    // the tile map B' (n*k) must stay resident in L2 (RTX 4080 Super, 64 MB L2: 48 MB is the sweet spot,
    // 64 MB loses 2-3 %, 96 MB and more collapse; measured, docs/PERFORMANCE.md).
    if (kernel == GpuKernel::Tensor) {
        m = ((16384 + FBM - 1) / FBM) * FBM, n = 8192, k = 4096;   // small-L2 cards: ~16384 rows, multiple of the row tile FBM
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, 0) == cudaSuccess && p.l2CacheSize >= 60 * 1024 * 1024)
            m = ((24576 + FBM - 1) / FBM) * FBM, n = 12288;
        // With the L2-aware tile order (PEARL_RASTER, default on) B' no longer has to stay in L2, so the
        // larger shapes stop collapsing: 24576x25600x8192 (27 ms/attempt) beats 24576x12288x4096 by ~1 %
        // wall clock (ncu: -1.0 % cycles per m*n*k). PEARL_RASTER=0 keeps the L2-resident dims.
        const char* r = getenv("PEARL_RASTER");
        const bool raster = !(r && (!*r || !strcmp(r, "0") || !strcmp(r, "none")));
        if (raster && n == 12288) n = 25600, k = 8192;
    }
    else if (kernel == GpuKernel::Turing) m = 8192, n = 8192;
    else m = 512, n = 512;
}

constexpr uint32_t FAST_HITS = 62;   // hits read back with every attempt; more than that is rare

GpuMiner::GpuMiner(uint32_t m, uint32_t n, uint32_t k, GpuKernel kernel) : m_(m), n_(n), k_(k), kernel_(kernel) {
    if (kernel_ == GpuKernel::Auto) kernel_ = query_gpu().kernel;
    if (kernel_ == GpuKernel::Auto) throw std::runtime_error("GpuMiner: no usable graphics card");
    // The <false> tensor path tiles rows by FBM, the gen-B path by BM (128). The
    // kernel is chosen after construction (set_b_noised/set_b_generated), so accept
    // m divisible by either tile; each caller uses an m valid for its own path.
    if ((m % FBM && m % BM) || n % BNG || k % (16 * RANK) || k == 0)
        throw std::runtime_error("GpuMiner: m multiple of the row tile (FBM or 128), n multiple of 128, k multiple of 2048");
    // The progress words are 16 bits per warp (see gemm_kernel), so the ceiling is 32767 chunks;
    // the protocol's own limit (k <= 65536, i.e. <= 1024 chunks of KC=64) binds first, so this
    // check is only a safety margin.
    if (kernel_ == GpuKernel::Tensor && k / KC > 32767)
        throw std::runtime_error("GpuMiner: k too large for the Tensor Core kernel's progress counter");
    check(cudaMalloc(&d_a_, (size_t)m * k), "malloc A");
    check(cudaMalloc(&d_bn_, (size_t)n * k), "malloc B'");
    // System knobs (docs/ARCHITECTURE.md). Defaults = the measured best.
    if (const char* e = getenv("PEARL_HOST_PERM")) host_perm_ = atoi(e) != 0;
    if (const char* e = getenv("PEARL_NOISE_ROWS")) noise_rows_ = atoi(e);   // 0 = old one-row-per-block kernel
    if (const char* e = getenv("PEARL_NOISE_V")) noise_variant_ = atoi(e);   // 1 = per-byte, 2 = byte-SIMD
    if (const char* e = getenv("PEARL_NOISE_BLOCKS")) noise_blocks_ = atoi(e);   // grid cap of the tensor noise kernel (0 = none)
    bool copy_stream = true;   // PEARL_COPY_STREAM=0: hit read-back on the compute stream (old)
    if (const char* e = getenv("PEARL_COPY_STREAM")) copy_stream = atoi(e) != 0;
    int prio = -1;  // PEARL_PREP_PRIO: -1 = prep stream at high priority (default), 1 = compute stream high, 0 = both default
    if (const char* e = getenv("PEARL_PREP_PRIO")) prio = atoi(e);
    int lo = 0, hi = 0;
    check(cudaDeviceGetStreamPriorityRange(&lo, &hi), "stream priorities");   // lo = least (0), hi = greatest (negative)
    cudaStream_t st, ps;
    check(cudaStreamCreateWithPriority(&st, cudaStreamDefault, prio > 0 ? hi : 0), "stream");
    check(cudaStreamCreateWithPriority(&ps, cudaStreamDefault, prio < 0 ? hi : 0), "prep stream");
    stream_ = st;
    prep_stream_ = ps;
    if (copy_stream) {
        cudaStream_t cs;
        check(cudaStreamCreate(&cs), "copy stream");
        copy_stream_ = cs;
    }
    {
        cudaEvent_t bev;
        check(cudaEventCreateWithFlags(&bev, cudaEventDisableTiming), "B event");
        b_done_ = bev;
    }
    for (int s = 0; s < DEPTH; s++) {
        cudaEvent_t ev, nev;
        check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "event");
        check(cudaEventCreateWithFlags(&nev, cudaEventDisableTiming), "noise event");
        done_[s] = ev;
        noise_done_[s] = nev;
        check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "gemm event");
        gemm_done_[s] = ev;
        check(cudaMalloc(&d_an_[s], (size_t)m * k), "malloc A'");
        check(cudaMalloc(&d_perm_[s], (size_t)k * 2), "malloc perm");
        check(cudaMalloc(&d_hits_[s], (1 + 2 * MAX_HITS) * sizeof(uint32_t)), "malloc hits");
        // Page-locked host memory: only then are the copies truly asynchronous.
        check(cudaMallocHost(&h_perm_[s], (size_t)k * 2), "host perm");
        check(cudaMallocHost(&h_prefix_[s], 16), "host prefix");
        check(cudaMallocHost(&h_hits_[s], (1 + 2 * FAST_HITS) * sizeof(uint32_t)), "host hits");
    }
    {
        int dev = 0, smc = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&smc, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && smc > 0) sm_count_ = smc;
        // Persistent grid (tensor kernel): #SMs-1 CTAs (see below). Env PEARL_GRID=<n> forces n CTAs (test hook:
        // several tiles per CTA on small shapes; also e.g. #SMs-1 to leave an SM to other kernels);
        // PEARL_PERSIST=0 launches one CTA per tile (the pre-persistent scheduling, fallback switch).
        // The launch still raises the grid if (tiles per CTA) x (k/64) would overflow the 16-bit
        // progress counter.
        // Default #SMs-1 (measured): a persistent CTA keeps its SM for the
        // whole gemm, so the noise kernel of the next attempt (prep stream) only gets SMs at the gemm's
        // tail and the gap between gemms was ~160-330 us; with one SM left free it runs during the gemm
        // (gap ~23 us) for +2.5 % wall clock at 24576x8192x4096 despite 1/80 fewer gemm CTAs.
        grid_ = sm_count_ > 1 ? sm_count_ - 1 : sm_count_;
        if (const char* e = getenv("PEARL_GRID")) if (atoi(e) > 0) grid_ = atoi(e);
        if (const char* e = getenv("PEARL_PERSIST")) if (atoi(e) == 0) grid_ = 1 << 30;
    }
    if (kernel_ == GpuKernel::Tensor) {
        check(cudaFuncSetAttribute(gemm_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, FSMEM_BYTES), "smem");
        check(cudaFuncSetAttribute(gemm_genb_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_GENB), "smem gen-b");
        hand_gemm_ = hand_gemm();  // PEARL_SASS_CUBIN: hand-SASS gemm_kernel<false>, or nullptr
        // Tile order (measured, docs/PERFORMANCE.md): at 24576x25600x8192 B' (210 MB) does not fit in L2;
        // grouping row blocks keeps DRAM traffic low instead of the linear order's collapse. Groups of 40
        // row blocks reach the DRAM floor (1.47 GB read per launch vs 5.28 GB with groups of 8) at ~17 W
        // less for the same TH/s; the working set is ~40 MB, groups of 48-64 fall off a cliff. Default p40
        // (skewed groups of 40, below); PEARL_RASTER=0 restores the linear order.
        const char* e = getenv("PEARL_RASTER");
        build_tile_map(e ? e : "p40");
    }
}

// PEARL_RASTER=<pattern>: order of the persistent kernel's tiles (L2-aware rasterization, the
// CUTLASS threadblock-swizzle idea). Tile t (CTA t % grid, its (t / grid)-th tile; with one CTA per
// tile, block t) computes the output block map[t]. The ~grid concurrently running CTAs work on ~grid
// consecutive t, so a pattern that keeps consecutive t in a compact patch shares both A' row-blocks
// and B' column-blocks in L2.
//   0 / none : linear order (row-block t / nbx, col-block t % nbx), no map
//   lin      : the same order through the map (overhead check)
//   rG[s]    : groups of G row-blocks; inside a group walk the columns, the G rows of a column
//              consecutive (patch of G rows x grid/G columns); s = serpentine (odd groups walk
//              the columns backwards: the last B' column-blocks are reused across groups)
//   cH[s]    : groups of H column-blocks; inside a group walk the rows, the H columns of a row
//              consecutive; s = serpentine over the rows
//   pG[:S]   : skewed rG (default p40, see below)
void GpuMiner::build_tile_map(const char* pat) {
    const std::string p(pat);
    if (p.empty() || p == "0" || p == "none") return;
    if (kernel_ != GpuKernel::Tensor) return;
    const int nbx = (int)(n_ / FBN), nby = (int)(m_ / FBM), nt = nbx * nby;
    std::vector<uint32_t> map;
    map.reserve(nt);
    auto put = [&](int r, int c) { map.push_back(((uint32_t)r << 16) | (uint32_t)c); };
    const bool serp = p.size() > 1 && p.back() == 's';
    const int g = p.size() > 1 ? atoi(p.c_str() + 1) : 0;
    if (p == "lin") {
        for (int t = 0; t < nt; t++) put(t / nbx, t % nbx);
    } else if (p[0] == 'r' && g > 0) {
        for (int r0 = 0, gi = 0; r0 < nby; r0 += g, gi++) {
            const int gr = nby - r0 < g ? nby - r0 : g;
            for (int cc = 0; cc < nbx; cc++) {
                const int c = (serp && (gi & 1)) ? nbx - 1 - cc : cc;
                for (int r = 0; r < gr; r++) put(r0 + r, c);
            }
        }
    } else if (p[0] == 'p' && g > 0) {
        // pG[:S]: skewed rG on a cylinder. Row r of column c belongs to group
        // ((r - sh(c)) mod nby) / G, sh(c) = c * S / nbx (S = G by default); a group walks the
        // columns, its rows of a column consecutive. The G-row window slides by S rows over a group
        // walk, so new A' row-blocks arrive one at a time (~1 per nbx/S columns) instead of all G at
        // each group start, and a group ends on exactly the rows the next one starts with.
        const size_t colon = p.find(':');
        const int S = colon != std::string::npos ? atoi(p.c_str() + colon + 1) : g;
        for (int r0 = 0; r0 < nby; r0 += g) {
            const int gr = nby - r0 < g ? nby - r0 : g;
            for (int c = 0; c < nbx; c++) {
                const int sh = (int)((long long)c * S / nbx);
                for (int r = 0; r < gr; r++) put((r0 + r + sh) % nby, c);
            }
        }
    } else if (p[0] == 'c' && g > 0) {
        for (int c0 = 0, gi = 0; c0 < nbx; c0 += g, gi++) {
            const int gc = nbx - c0 < g ? nbx - c0 : g;
            for (int rr = 0; rr < nby; rr++) {
                const int r = (serp && (gi & 1)) ? nby - 1 - rr : rr;
                for (int c = 0; c < gc; c++) put(r, c0 + c);
            }
        }
    } else {
        throw std::runtime_error("PEARL_RASTER: unknown pattern '" + p + "' (0, lin, rG[s], pG[:S], cH[s])");
    }
    // every tile exactly once
    std::vector<uint8_t> seen((size_t)nt, 0);
    if ((int)map.size() != nt) throw std::runtime_error("PEARL_RASTER: map size");
    for (uint32_t v : map) {
        const int r = (int)(v >> 16), c = (int)(v & 0xffff);
        if (r >= nby || c >= nbx || seen[(size_t)r * nbx + c]++) throw std::runtime_error("PEARL_RASTER: not a permutation");
    }
    check(cudaMalloc(&d_tmap_, (size_t)nt * 4), "malloc tile map");
    check(cudaMemcpy(d_tmap_, map.data(), (size_t)nt * 4, cudaMemcpyHostToDevice), "copy tile map");
    fprintf(stderr, "[raster] PEARL_RASTER=%s: %d x %d tiles\n", pat, nby, nbx);
}

GpuMiner::~GpuMiner() {
    if (stream_) cudaStreamSynchronize((cudaStream_t)stream_);
    if (prep_stream_) cudaStreamSynchronize((cudaStream_t)prep_stream_);
    if (copy_stream_) cudaStreamSynchronize((cudaStream_t)copy_stream_);
    cudaFree(d_a_); cudaFree(d_bn_); cudaFree(d_dump_); cudaFree(d_tmap_); cudaFree(d_permb_); cudaFree(d_b_); cudaFree(d_perm_bn_);
    if (b_done_) cudaEventDestroy((cudaEvent_t)b_done_);
    for (int s = 0; s < DEPTH; s++) {
        cudaFree(d_an_[s]); cudaFree(d_perm_[s]); cudaFree(d_hits_[s]);
        cudaFreeHost(h_perm_[s]); cudaFreeHost(h_prefix_[s]); cudaFreeHost(h_hits_[s]);
        if (done_[s]) cudaEventDestroy((cudaEvent_t)done_[s]);
        if (noise_done_[s]) cudaEventDestroy((cudaEvent_t)noise_done_[s]);
        if (gemm_done_[s]) cudaEventDestroy((cudaEvent_t)gemm_done_[s]);
    }
    if (copy_stream_) cudaStreamDestroy((cudaStream_t)copy_stream_);
    if (stream_) cudaStreamDestroy((cudaStream_t)stream_);
    if (prep_stream_) cudaStreamDestroy((cudaStream_t)prep_stream_);
}

// The three functions below must not be called with attempts in flight.
// Row-major to the layout the Tensor Core kernel reads (blocks of `blk` rows,
// each stored slice by slice) and back.
static std::vector<int8_t> to_slices(const int8_t* src, size_t rows, size_t k, size_t blk) {
    std::vector<int8_t> v(rows * k);
    for (size_t r = 0; r < rows; r++)
        for (size_t c = 0; c < k / KC; c++)
            memcpy(&v[(r / blk) * blk * k + (c * blk + r % blk) * KC], src + r * k + c * KC, KC);
    return v;
}
static std::vector<int8_t> from_slices(const int8_t* src, size_t rows, size_t k, size_t blk) {
    std::vector<int8_t> v(rows * k);
    for (size_t r = 0; r < rows; r++)
        for (size_t c = 0; c < k / KC; c++)
            memcpy(&v[r * k + c * KC], src + (r / blk) * blk * k + (c * blk + r % blk) * KC, KC);
    return v;
}

void GpuMiner::set_b_noised(const int8_t* bt) {
    if (kernel_ == GpuKernel::Tensor) {
        const std::vector<int8_t> v = to_slices(bt, n_, k_, BN);
        check(cudaMemcpy(d_bn_, v.data(), v.size(), cudaMemcpyHostToDevice), "copy B'");
    } else
        check(cudaMemcpy(d_bn_, bt, (size_t)n_ * k_, cudaMemcpyHostToDevice), "copy B'");
}
// GPU B noise (Tensor kernel): base B^T uploaded once, B' = B + noise(b_seed) computed on
// the card per job, directly in the layout gemm_kernel<false> reads (slices of BN rows).
void GpuMiner::set_b_base(const int8_t* bt) {
    if (kernel_ != GpuKernel::Tensor) throw std::runtime_error("GpuMiner: set_b_base needs the Tensor kernel");
    if (!d_b_) check(cudaMalloc(&d_b_, (size_t)n_ * k_), "malloc B");
    if (!d_perm_bn_) check(cudaMalloc(&d_perm_bn_, (size_t)k_ * 2), "malloc perm B");
    check(cudaMemcpy(d_b_, bt, (size_t)n_ * k_, cudaMemcpyHostToDevice), "copy B");
}
void GpuMiner::noise_b(const Hash& b_seed) {
    if (!d_b_) throw std::runtime_error("GpuMiner: noise_b without set_b_base");
    if (in_flight_) throw std::runtime_error("GpuMiner: noise_b with attempts in flight");
    const cudaStream_t ps = (cudaStream_t)prep_stream_;
    const SeedWords sw = seed_words(b_seed);
    const uint32_t none[4] = {0, 0, 0, 0};
    launch_perm_a(sw.w, (int)k_, d_perm_bn_, ps, 'B');
    if (!launch_noise_a_tensor(8, 1, 0, d_b_, d_bn_, d_perm_bn_, sw.w, (int)n_, (int)k_, BN, 0, 0, none, ps, 'B'))
        throw std::runtime_error("GpuMiner: noise_b launch");
    check(cudaGetLastError(), "noise B launch");
    // Ordered before the next attempt: enqueue() puts its prep work on the same stream, and
    // gemm waits for that prep. b_noise_event_ lets the caller overlap host work and then wait.
    check(cudaEventRecord((cudaEvent_t)b_done_, ps), "noise B event");
}
void GpuMiner::wait_b() { check(cudaEventSynchronize((cudaEvent_t)b_done_), "wait noise B"); }
void GpuMiner::set_a_generated(uint32_t seed) { a_fill_ = false, a_generated_ = true, a_gen_seed_ = seed; }
void GpuMiner::set_a_fill(int8_t c) { a_fill_ = true, a_generated_ = false, a_fill_word_ = 0x01010101u * (uint8_t)c; }
void GpuMiner::set_b_generated(const Hash& b_seed) {
    if (kernel_ != GpuKernel::Tensor) throw std::runtime_error("GpuMiner: set_b_generated needs the Tensor kernel");
    b_generated_ = true;
    for (int i = 0; i < 8; i++)
        bseed_[i] = (uint32_t)b_seed.b[4 * i] | (uint32_t)b_seed.b[4 * i + 1] << 8 |
                    (uint32_t)b_seed.b[4 * i + 2] << 16 | (uint32_t)b_seed.b[4 * i + 3] << 24;
    if (!d_permb_) check(cudaMalloc(&d_permb_, (size_t)k_ * 2), "malloc permB");
    auto perm = permutation('B', b_seed, k_, RANK);
    std::vector<uint8_t> h(k_ * 2);
    for (uint32_t l = 0; l < k_; l++) { h[2 * l] = (uint8_t)perm[l][0]; h[2 * l + 1] = (uint8_t)perm[l][1]; }
    check(cudaMemcpy(d_permb_, h.data(), (size_t)k_ * 2, cudaMemcpyHostToDevice), "copy permB");
}
void GpuMiner::set_a(const int8_t* a) { a_fill_ = false, a_generated_ = false; check(cudaMemcpy(d_a_, a, (size_t)m_ * k_, cudaMemcpyHostToDevice), "copy A"); }
void GpuMiner::update_a(size_t offset, const int8_t* data, size_t len) {
    check(cudaMemcpy(d_a_ + offset, data, len, cudaMemcpyHostToDevice), "partial copy A");
}

void GpuMiner::enqueue(const Hash& a_seed, const U256& bound, const int8_t* a_prefix, bool dump) {
    if (in_flight_ >= DEPTH) throw std::runtime_error("GpuMiner: too many attempts in flight");
    const int s = next_;
    last_an_slot_ = s;
    const cudaStream_t st = (cudaStream_t)stream_;          // compute: gemm + hit read-back
    const cudaStream_t ps = (cudaStream_t)prep_stream_;     // preparation: perm, nonce, noise
    if (host_perm_) {   // PEARL_HOST_PERM=1: old path, permutation on the CPU + H2D copy
        auto perm = permutation('A', a_seed, k_, RANK);
        for (uint32_t l = 0; l < k_; l++) {
            h_perm_[s][2 * l] = (uint8_t)perm[l][0];
            h_perm_[s][2 * l + 1] = (uint8_t)perm[l][1];
        }
    }
    SeedWords sw = seed_words(a_seed);
    BoundWords bw;
    Hash ble = bound.to_le();
    memcpy(bw.w, ble.b, 32);

    uint32_t* const dp = dump ? d_dump_ : nullptr;
    const int tpr = (int)(n_ / TILE);
    SeedWords bsw;
    for (int i = 0; i < 8; i++) bsw.w[i] = bseed_[i];

    // Two streams so attempt N+1's preparation (perm upload, nonce, noise
    // kernel) overlaps attempt N's gemm, which is what fills the gaps that kept
    // wall-clock Tensor-Core activity below the isolated kernel's. The prep
    // stream must wait on done_[s] first: it reuses this slot's buffers
    // (d_an_[s], d_perm_[s], d_hits_[s]), still read by the previous attempt in
    // this slot until its gemm + read-back finished. A fresh event counts as
    // already elapsed, so the first DEPTH attempts do not block.
    // d_a_ and d_bn_ are shared across slots but only ever read by the noise
    // kernel / gemm and written (nonce) earlier on the same prep stream in
    // order, so no cross-stream hazard. Only d_an_ needed per-slot buffers.
    check(cudaStreamWaitEvent(ps, (cudaEvent_t)done_[s], 0), "prep waits slot free");
    if (host_perm_) check(cudaMemcpyAsync(d_perm_[s], h_perm_[s], (size_t)k_ * 2, cudaMemcpyHostToDevice, ps), "copy perm");
    else launch_perm_a(sw.w, (int)k_, d_perm_[s], ps);
    PrefixWords pw = {};
    const int gen = a_fill_ ? 3 : !a_generated_ ? 0 : a_prefix ? 2 : 1;
    const uint32_t gen_seed = a_fill_ ? a_fill_word_ : a_gen_seed_;
    if (a_fill_) {   // constant A: nothing in d_a_ is read; row 0's first 16 bytes = prefix (or the fill itself)
        for (int w = 0; w < 4; w++) pw.w[w] = a_fill_word_;
        if (a_prefix) memcpy(pw.w, a_prefix, 16);
    } else if (a_prefix && a_generated_) {
        memcpy(pw.w, a_prefix, 16);
    } else if (a_prefix) {
        memcpy(h_prefix_[s], a_prefix, 16);
        check(cudaMemcpyAsync(d_a_, h_prefix_[s], 16, cudaMemcpyHostToDevice, ps), "copy nonce");
    }
    check(cudaMemsetAsync(d_hits_[s], 0, sizeof(uint32_t), ps), "reset hits");
    const int slice_rows = kernel_ == GpuKernel::Tensor ? (b_generated_ ? BM : FBM) : 0;
    if (!(slice_rows && noise_rows_ > 0 &&
          launch_noise_a_tensor(noise_rows_, noise_variant_, noise_blocks_, d_a_, d_an_[s], d_perm_[s], sw.w, (int)m_, (int)k_, slice_rows, gen, gen_seed, pw.w, ps)))
        noise_a_kernel<<<m_, 256, 0, ps>>>(d_a_, d_an_[s], d_perm_[s], sw, (int)k_, slice_rows, gen, gen_seed, pw);
    check(cudaEventRecord((cudaEvent_t)noise_done_[s], ps), "noise event");

    // Compute stream: wait for this slot's noised A, run the gemm, read hits.
    check(cudaStreamWaitEvent(st, (cudaEvent_t)noise_done_[s], 0), "gemm waits noise");
    if (kernel_ == GpuKernel::Tensor && b_generated_)
        gemm_genb_kernel<<<dim3(n_ / BNG, m_ / BM), WARPS * 32, SMEM_GENB, st>>>(d_an_[s], (int)k_, sw, bw, d_hits_[s], dp, tpr, d_permb_, bsw);
    else if (kernel_ == GpuKernel::Tensor) {
        const int ntiles = (int)((n_ / FBN) * (m_ / FBM));
        unsigned gx = n_ / FBN, gy = m_ / FBM;
        {
            // One CTA per SM (1 CTA/SM by registers and smem), more if needed so that
            // (tiles per CTA) * (k / KC) fits the 16-bit progress counter (<= 32766).
            // When the 16-bit counter would force more CTAs than SMs (large k: 1024 slices per tile
            // at k=65536), launch one CTA per tile instead: the per-tile fixed cost is negligible
            // there, and hardware scheduling balances best. Measured at 24576x8192x65536, 128 tile:
            // 199 CTAs (2.49 waves) 128 TH/s, 240 CTAs (3 waves) 147, one per tile 165.
            const long chunks = (long)(k_ / KC), maxt = 32766 / chunks;
            long g = grid_;
            if (g * maxt < ntiles) g = ntiles;
            gx = (unsigned)(g < ntiles ? g : ntiles);
            gy = 1;
        }
        if (hand_gemm_) {
            // Same launch through the driver API: the argument order/types are those of
            // gemm_kernel<false> (layout checked at load time).
            const int8_t* a_an = d_an_[s];
            const int8_t* a_bn = d_bn_;
            int a_k = (int)k_;
            uint32_t* a_hits = d_hits_[s];
            uint32_t* a_dump = dp;
            int a_tpr = tpr;
            const uint8_t* a_permb = (const uint8_t*)d_tmap_;   // GEN_B=false: the PEARL_RASTER tile map
            int a_ntiles = ntiles;
            void* args[] = {&a_an, &a_bn, &a_k, &sw, &bw, &a_hits, &a_dump, &a_tpr, &a_permb, &bsw, &a_ntiles};
            const CUresult r = cuLaunchKernel((CUfunction)hand_gemm_, gx, gy, 1, WARPS * 32, 1, 1, FSMEM_BYTES,
                                              (CUstream)st, args, nullptr);
            if (r != CUDA_SUCCESS) {
                const char* es = nullptr;
                cuGetErrorString(r, &es);
                throw std::runtime_error(std::string("CUDA hand gemm launch: ") + (es ? es : "?"));
            }
        } else
            gemm_kernel<false><<<dim3(gx, gy), WARPS * 32, FSMEM_BYTES, st>>>(d_an_[s], d_bn_, (int)k_, sw, bw, d_hits_[s], dp, tpr, (const uint8_t*)d_tmap_, bsw, ntiles);
    }
    else if (kernel_ == GpuKernel::Turing)
        gemm_turing_kernel<<<dim3(n_ / T_BN, m_ / T_BM), T_WARPS * 32, 0, st>>>(d_an_[s], d_bn_, (int)k_, sw, bw, d_hits_[s], dp, tpr);
    else
        gemm_scalar_kernel<<<dim3(n_ / TILE, m_ / TILE), 256, 0, st>>>(d_an_[s], d_bn_, (int)k_, sw, bw, d_hits_[s], dp, tpr);
    if (copy_stream_) {   // hit read-back on its own stream: the compute stream chains gemm -> gemm directly
        const cudaStream_t cs = (cudaStream_t)copy_stream_;
        check(cudaEventRecord((cudaEvent_t)gemm_done_[s], st), "gemm event");
        check(cudaStreamWaitEvent(cs, (cudaEvent_t)gemm_done_[s], 0), "copy waits gemm");
        check(cudaMemcpyAsync(h_hits_[s], d_hits_[s], (1 + 2 * FAST_HITS) * sizeof(uint32_t), cudaMemcpyDeviceToHost, cs), "read hits");
        check(cudaEventRecord((cudaEvent_t)done_[s], cs), "event");
    } else {
        check(cudaMemcpyAsync(h_hits_[s], d_hits_[s], (1 + 2 * FAST_HITS) * sizeof(uint32_t), cudaMemcpyDeviceToHost, st), "read hits");
        check(cudaEventRecord((cudaEvent_t)done_[s], st), "event");
    }
    next_ = (next_ + 1) % DEPTH;
    in_flight_++;
}

void GpuMiner::submit(const Hash& a_seed, const U256& bound, const int8_t* a_prefix) { enqueue(a_seed, bound, a_prefix, false); }

std::vector<GpuHit> GpuMiner::collect() {
    if (in_flight_ == 0) throw std::runtime_error("GpuMiner: nothing in flight");
    const int s = oldest_;
    check(cudaEventSynchronize((cudaEvent_t)done_[s]), "wait");
    check(cudaGetLastError(), "kernels");
    oldest_ = (oldest_ + 1) % DEPTH;
    in_flight_--;
    std::vector<GpuHit> out;
    const uint32_t cnt = h_hits_[s][0] < MAX_HITS ? h_hits_[s][0] : MAX_HITS;
    if (cnt <= FAST_HITS) {
        for (uint32_t i = 0; i < cnt; i++) out.push_back({h_hits_[s][1 + 2 * i], h_hits_[s][2 + 2 * i]});
    } else {
        // Rare: more hits than the fast read-back holds. The device buffer of
        // this slot is not reused before the next submit().
        std::vector<uint32_t> h(1 + 2 * cnt);
        check(cudaMemcpy(h.data(), d_hits_[s], h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "read all hits");
        for (uint32_t i = 0; i < cnt; i++) out.push_back({h[1 + 2 * i], h[2 + 2 * i]});
    }
    return out;
}

std::vector<GpuHit> GpuMiner::attempt(const Hash& a_seed, const U256& bound, std::vector<uint8_t>* dump_hashes) {
    if (in_flight_) throw std::runtime_error("GpuMiner: attempt() with attempts in flight");
    const size_t tiles = this->tiles();
    if (dump_hashes && !d_dump_) check(cudaMalloc(&d_dump_, tiles * 8 * sizeof(uint32_t)), "malloc dump");
    enqueue(a_seed, bound, nullptr, dump_hashes != nullptr);
    std::vector<GpuHit> out = collect();
    if (dump_hashes) {
        dump_hashes->resize(tiles * 32);
        check(cudaMemcpy(dump_hashes->data(), d_dump_, tiles * 32, cudaMemcpyDeviceToHost), "read dump");
    }
    return out;
}

std::vector<int8_t> GpuMiner::read_a_noised() {
    std::vector<int8_t> v((size_t)m_ * k_);
    check(cudaMemcpy(v.data(), d_an_[last_an_slot_], v.size(), cudaMemcpyDeviceToHost), "read A'");
    if (kernel_ == GpuKernel::Tensor) return from_slices(v.data(), m_, k_, b_generated_ ? BM : FBM);
    return v;
}

}  // namespace pearl
