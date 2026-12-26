// Attempt-preparation kernels kept OUT of gpu_miner.cu on purpose: the hand-SASS
// pipeline (tools/sass) matches labels of the cubin that holds gemm_kernel<false>, and
// any kernel added to that translation unit renumbers them. See docs/ARCHITECTURE.md.
//
//  perm_a_kernel          : the A permutation of an attempt, on the card (was CPU + H2D copy).
//  noise_a_tensor_kernel  : A' = A + noise in the Tensor layout, NR rows per block, 16-byte stores
//                           (bit-identical to noise_a_kernel; ~2x faster at 24576x4096).
#include "prep_kernels.h"

#include <cuda_runtime.h>

#include "../core/agen.h"
#include "../core/blake3.h"

namespace pearl {
namespace {
constexpr int RANK = 128;   // GpuMiner::RANK
constexpr int KC = 64;      // k slice of the Tensor layout (gpu_miner.cu): 4 chunks of 16 bytes
static_assert(KC == 4 * 16, "noise_a_tensor_kernel maps chunk c to slice c/4");
struct SeedWords { uint32_t w[8]; };
struct PrefixWords { uint32_t w[4]; };

// ---------------------------------------------------------------- A permutation on the card
// Same values as pearl::permutation('A', seed, k, RANK): pair l comes from word l%8
// of the keyed hash of block l/8 (message word 1 = 1 + l/8, words 8..9 = "A_tensor").
// One thread per hash; writes (first, second) bytes for 8 columns. Replaces the host
// computation + H2D copy of every attempt.
__global__ void perm_a_kernel(SeedWords seed, int k, uint8_t* __restrict__ perm, uint32_t label) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i * 8 >= k) return;
    uint32_t msg[16];
    for (int j = 0; j < 16; j++) msg[j] = 0;
    msg[1] = 1u + (uint32_t)i;
    msg[8] = label;        // "A_te" or "B_te"
    msg[9] = 0x726f736eu;  // "nsor"
    uint32_t h[8];
    b3::compress(seed.w, msg, 0, 64, b3::KEYED_HASH | b3::CHUNK_START | b3::CHUNK_END | b3::ROOT, h);
    uint32_t o[4];
    for (int j = 0; j < 8; j++) {
        const uint32_t x = h[j];
        const uint32_t first = x & (RANK - 1);
        const uint32_t second = first ^ (1u + (uint32_t)(((uint64_t)(RANK - 1) * x) >> 32));
        const uint32_t pr = first | second << 8;
        if (j & 1) o[j / 2] |= pr << 16; else o[j / 2] = pr;
    }
    *(uint4*)(perm + 16 * (size_t)i) = make_uint4(o[0], o[1], o[2], o[3]);
}

// Tensor-layout noise of A (slice_rows > 0), 16 bytes per thread and per step.
// One block = NR consecutive rows (inside one slice_rows block): NR*4 threads hash
// in parallel (instead of 4 per row), then each thread writes 16-byte chunks. Bit-identical to
// noise_a_kernel; about the DRAM write bound instead of block-launch/hash bound.
template <int NR, int V>
__global__ void __launch_bounds__(256)
noise_a_tensor_kernel(const int8_t* __restrict__ A, int8_t* __restrict__ An, const uint8_t* __restrict__ perm,
                      SeedWords seed, int k, int m, int slice_rows, int gen, uint32_t gen_seed, PrefixWords prefix, uint32_t label) {
    __shared__ int8_t u[NR][RANK];
  for (int r0 = blockIdx.x * NR; r0 < m; r0 += gridDim.x * NR) {   // grid-stride over row groups (grid may be capped)
    __syncthreads();   // previous group's lookups done before u is overwritten
    if (threadIdx.x < NR * (RANK / 32)) {
        const int rr = threadIdx.x / (RANK / 32), hb = threadIdx.x % (RANK / 32);
        uint32_t msg[16];
        for (int i = 0; i < 16; i++) msg[i] = 0;
        msg[0] = 1u + (uint32_t)(r0 + rr) * (RANK / 32) + hb;
        msg[8] = label;        // "A_te" or "B_te"
        msg[9] = 0x726f736eu;  // "nsor"
        uint32_t out[8];
        b3::compress(seed.w, msg, 0, 64, b3::KEYED_HASH | b3::CHUNK_START | b3::CHUNK_END | b3::ROOT, out);
        uint32_t* uw = (uint32_t*)&u[rr][hb * 32];
        for (int i = 0; i < 8; i++) {  // per byte: (b & 63) - 32 = 6-bit two's complement of (b&63)^32, sign-extended
            const uint32_t t = (out[i] & 0x3f3f3f3fu) ^ 0x20202020u, sg = t & 0x20202020u;
            uw[i] = t | sg << 1 | sg << 2;
        }
    }
    __syncthreads();
    // Items = (row, 16-byte chunk) in row order: k/16 is a multiple of 32, so a warp
    // stays inside one row and its u lookups never conflict (one 128-byte row = the 32
    // banks). Its 512 bytes land as 8 aligned 64-byte runs, one per slice.
    const int cpr = k / 16;  // chunks per row
    const int items = NR * cpr;
    const size_t kw = (size_t)k / 4;
    for (int it = threadIdx.x; it < items; it += blockDim.x) {
        const int rr = it / cpr, c = it % cpr, q = c & 3, s = c >> 2;
        const int row = r0 + rr;
        const int w0 = s * 16 + q * 4;  // first word (of 4) in the row
        uint32_t av[4];
        if (gen == 0) {
            const uint4 x = __ldg((const uint4*)(A + (size_t)row * k + 4 * w0));
            av[0] = x.x, av[1] = x.y, av[2] = x.z, av[3] = x.w;
        } else if (gen == 3) {   // constant A (set_a_fill): gen_seed = the fill byte x4, row 0's first 16 bytes = prefix
            const bool head = row == 0 && w0 == 0;
            for (int j = 0; j < 4; j++) av[j] = head ? prefix.w[j] : gen_seed;
        } else {
            for (int j = 0; j < 4; j++) av[j] = gen_a_word(gen_seed, (uint32_t)row, (uint32_t)(w0 + j));
            if (gen == 2 && row == 0 && w0 == 0)
                for (int j = 0; j < 4; j++) av[j] = prefix.w[j];
        }
        const uint4 pa = __ldg((const uint4*)(perm + 8 * w0)), pb = __ldg((const uint4*)(perm + 8 * w0 + 16));
        const uint32_t pw[8] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
        const int8_t* ur = u[rr];
        uint32_t o[4];
        if (V == 2) {   // byte-SIMD: pack the 4+4 looked-up bytes with PRMT, one vadd4/vsub4 per word
            const uint8_t* uu = (const uint8_t*)ur;
            for (int j = 0; j < 4; j++) {
                const uint32_t x = pw[2 * j], y = pw[2 * j + 1];   // columns 4w+j*.. : (p1,p2) bytes of 2 columns each
                const uint32_t a0 = uu[x & 0xff], a1 = uu[(x >> 16) & 0xff], a2 = uu[y & 0xff], a3 = uu[(y >> 16) & 0xff];
                const uint32_t b0 = uu[(x >> 8) & 0xff], b1 = uu[x >> 24], b2 = uu[(y >> 8) & 0xff], b3 = uu[y >> 24];
                const uint32_t u1 = __byte_perm(__byte_perm(a0, a1, 0x0040), __byte_perm(a2, a3, 0x0040), 0x5410);
                const uint32_t u2 = __byte_perm(__byte_perm(b0, b1, 0x0040), __byte_perm(b2, b3, 0x0040), 0x5410);
                o[j] = __vsub4(__vadd4(av[j], u1), u2);
            }
        } else
        for (int j = 0; j < 4; j++) {
            uint32_t out = 0;
            for (int b = 0; b < 4; b++) {
                const uint32_t pp = pw[2 * j + (b >> 1)] >> (16 * (b & 1));
                const int v = (int)(int8_t)(av[j] >> (8 * b)) + ur[pp & 0xff] - ur[(pp >> 8) & 0xff];
                out |= (uint32_t)(v & 0xff) << (8 * b);
            }
            o[j] = out;
        }
        const size_t idx = (size_t)(row / slice_rows) * slice_rows * kw + (size_t)s * slice_rows * 16 + (row % slice_rows) * 16 + q * 4;
        *(uint4*)((uint32_t*)An + idx) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
}

// Shared-memory-free variant (variant 3): one warp per row, the row's 128 uniform bytes live
// in registers (lane i holds bytes 4i..4i+3) and are looked up with __shfl_sync. Needs no smem
// at all, so a block can co-reside with a gemm CTA as soon as the SM has the 1 KB per-block
// reservation free.
__global__ void __launch_bounds__(256)
noise_a_tensor_shfl_kernel(const int8_t* __restrict__ A, int8_t* __restrict__ An, const uint8_t* __restrict__ perm,
                           SeedWords seed, int k, int m, int slice_rows, int gen, uint32_t gen_seed, PrefixWords prefix, uint32_t label) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t kw = (size_t)k / 4;
    const int cpr = k / 16;  // chunks per row: a multiple of 32, so every lane runs the same number of steps
    for (int row = blockIdx.x * 8 + warp; row < m; row += gridDim.x * 8) {
        uint32_t out[8];
        if (lane < RANK / 32) {
            uint32_t msg[16];
            for (int i = 0; i < 16; i++) msg[i] = 0;
            msg[0] = 1u + (uint32_t)row * (RANK / 32) + lane;
            msg[8] = label;
            msg[9] = 0x726f736eu;  // "nsor"
            b3::compress(seed.w, msg, 0, 64, b3::KEYED_HASH | b3::CHUNK_START | b3::CHUNK_END | b3::ROOT, out);
        } else
            for (int i = 0; i < 8; i++) out[i] = 0;
        uint32_t uw = 0;   // u bytes 4*lane .. 4*lane+3 = word (lane & 7) of hash (lane >> 3)
        for (int j = 0; j < 8; j++) {
            const uint32_t v = __shfl_sync(0xffffffffu, out[j], lane >> 3);
            if ((lane & 7) == j) uw = v;
        }
        {
            const uint32_t t = (uw & 0x3f3f3f3fu) ^ 0x20202020u, sg = t & 0x20202020u;
            uw = t | sg << 1 | sg << 2;
        }
        for (int c = lane; c < cpr; c += 32) {
            const int q = c & 3, s = c >> 2, w0 = s * 16 + q * 4;
            uint32_t av[4];
            if (gen == 0) {
                const uint4 x = __ldg((const uint4*)(A + (size_t)row * k + 4 * w0));
                av[0] = x.x, av[1] = x.y, av[2] = x.z, av[3] = x.w;
            } else if (gen == 3) {   // constant A (set_a_fill)
                const bool head = row == 0 && w0 == 0;
                for (int j = 0; j < 4; j++) av[j] = head ? prefix.w[j] : gen_seed;
            } else {
                for (int j = 0; j < 4; j++) av[j] = gen_a_word(gen_seed, (uint32_t)row, (uint32_t)(w0 + j));
                if (gen == 2 && row == 0 && w0 == 0)
                    for (int j = 0; j < 4; j++) av[j] = prefix.w[j];
            }
            const uint4 pa = __ldg((const uint4*)(perm + 8 * w0)), pb = __ldg((const uint4*)(perm + 8 * w0 + 16));
            const uint32_t pw[8] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
            uint32_t o[4];
            for (int j = 0; j < 4; j++) {
                uint32_t r = 0;
                for (int b = 0; b < 4; b++) {
                    const uint32_t pp = pw[2 * j + (b >> 1)] >> (16 * (b & 1));
                    const uint32_t i1 = pp & 0xff, i2 = (pp >> 8) & 0xff;
                    const int u1 = (int8_t)(__shfl_sync(0xffffffffu, uw, i1 >> 2) >> (8 * (i1 & 3)));
                    const int u2 = (int8_t)(__shfl_sync(0xffffffffu, uw, i2 >> 2) >> (8 * (i2 & 3)));
                    const int v = (int)(int8_t)(av[j] >> (8 * b)) + u1 - u2;
                    r |= (uint32_t)(v & 0xff) << (8 * b);
                }
                o[j] = r;
            }
            const size_t idx = (size_t)(row / slice_rows) * slice_rows * kw + (size_t)s * slice_rows * 16 + (row % slice_rows) * 16 + q * 4;
            *(uint4*)((uint32_t*)An + idx) = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }
}

}  // namespace

static uint32_t label_word(char which) { return which == 'B' ? 0x65745f42u : 0x65745f41u; }  // "A_te" / "B_te"

void launch_perm_a(const uint32_t seed[8], int k, uint8_t* perm, cudaStream_t st, char which) {
    SeedWords sw;
    for (int i = 0; i < 8; i++) sw.w[i] = seed[i];
    perm_a_kernel<<<(k / 8 + 127) / 128, 128, 0, st>>>(sw, k, perm, label_word(which));
}

bool launch_noise_a_tensor(int nr, int variant, int max_blocks, const int8_t* A, int8_t* An, const uint8_t* perm, const uint32_t seed[8], int m, int k,
                           int slice_rows, int gen, uint32_t gen_seed, const uint32_t prefix[4], cudaStream_t st, char which) {
    const uint32_t label = label_word(which);
    if (slice_rows <= 0 || slice_rows % nr || m % nr) return false;
    SeedWords sw;
    PrefixWords pw;
    for (int i = 0; i < 8; i++) sw.w[i] = seed[i];
    for (int i = 0; i < 4; i++) pw.w[i] = prefix[i];
    auto grid = [&](int g) { return max_blocks > 0 && max_blocks < g ? max_blocks : g; };
    if (variant == 3) {   // rows-per-block fixed at 8 (one warp per row)
        noise_a_tensor_shfl_kernel<<<grid(m / 8), 256, 0, st>>>(A, An, perm, sw, k, m, slice_rows, gen, gen_seed, pw, label);
        return true;
    }
    if (variant == 2) switch (nr) {
        case 4: noise_a_tensor_kernel<4, 2><<<grid(m / 4), 256, 0, st>>>(A, An, perm, sw, k, m, slice_rows, gen, gen_seed, pw, label); return true;
        case 8: noise_a_tensor_kernel<8, 2><<<grid(m / 8), 256, 0, st>>>(A, An, perm, sw, k, m, slice_rows, gen, gen_seed, pw, label); return true;
        case 16: noise_a_tensor_kernel<16, 2><<<grid(m / 16), 256, 0, st>>>(A, An, perm, sw, k, m, slice_rows, gen, gen_seed, pw, label); return true;
        default: return false;
    }
    switch (nr) {
        case 4: noise_a_tensor_kernel<4, 1><<<grid(m / 4), 256, 0, st>>>(A, An, perm, sw, k, m, slice_rows, gen, gen_seed, pw, label); break;
        case 8: noise_a_tensor_kernel<8, 1><<<grid(m / 8), 256, 0, st>>>(A, An, perm, sw, k, m, slice_rows, gen, gen_seed, pw, label); break;
        case 16: noise_a_tensor_kernel<16, 1><<<grid(m / 16), 256, 0, st>>>(A, An, perm, sw, k, m, slice_rows, gen, gen_seed, pw, label); break;
        case 32: noise_a_tensor_kernel<32, 1><<<grid(m / 32), 256, 0, st>>>(A, An, perm, sw, k, m, slice_rows, gen, gen_seed, pw, label); break;
        default: return false;
    }
    return true;
}

}  // namespace pearl
