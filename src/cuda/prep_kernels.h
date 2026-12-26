// Attempt-preparation kernels (see prep_kernels.cu).
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace pearl {
// perm[2l], perm[2l+1] = pearl::permutation('A', seed, k, 128)[l] (seed = the 8 little-endian words of a_seed).
// which = 'B': the B permutation / B noise instead (label "B_tensor").
void launch_perm_a(const uint32_t seed[8], int k, uint8_t* perm, cudaStream_t st, char which = 'A');
// Tensor-layout A' (slice_rows > 0), nr rows per block (8, 16 or 32). false = not launched
// (unsupported nr or shape): the caller falls back to noise_a_kernel. max_blocks > 0 caps the
// grid (grid-stride over the m/nr row groups), so the kernel occupies only part of the card.
// variant 1 = per-byte arithmetic, 2 = byte-SIMD (PRMT + vadd4/vsub4), 3 = no shared memory (shfl lookups, 8 rows/block).
bool launch_noise_a_tensor(int nr, int variant, int max_blocks, const int8_t* A, int8_t* An, const uint8_t* perm, const uint32_t seed[8], int m, int k,
                           int slice_rows, int gen, uint32_t gen_seed, const uint32_t prefix[4], cudaStream_t st, char which = 'A');
}  // namespace pearl
