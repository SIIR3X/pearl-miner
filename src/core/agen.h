// Generated matrix A: the same values on the host and inside the noise kernel.
//
// A is the miner's own matrix: any values in [-64, 64] are valid. Reading it
// from GPU memory cost half of the noise kernel's time (the kernel is limited
// by memory bandwidth), so the Tensor Core path computes it instead: four
// bytes per call, each in [-32, 31].
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#ifdef __CUDACC__
#define AGEN_FN __host__ __device__ __forceinline__
#else
#define AGEN_FN inline
#endif

namespace pearl {

// Bytes 4w to 4w+3 of row `row` (little-endian in the returned word).
AGEN_FN uint32_t gen_a_word(uint32_t seed, uint32_t row, uint32_t w) {
    uint32_t x = seed + row * 0x9E3779B1u + w * 0x85EBCA6Bu;
    x ^= x >> 15;
    x *= 0x2C1B3C6Du;
    x ^= x >> 12;
    x *= 0x297A2D39u;
    x ^= x >> 15;
    x &= 0x3f3f3f3fu;                       // six bits per byte...
    const uint32_t s = x & 0x20202020u;     // ...sign-extended to eight
    return x | (s << 1) | (s << 2);
}

#ifndef __CUDA_ARCH__
// Operand-value power policy (docs/ARCHITECTURE.md). The protocol only requires A, B in [-64, 64]
// (zk-pow verify_plain_proof); A' = A + noise, B' = B + noise, noise in [-63, 63]. Tensor-core
// power follows the bit activity of A', B', so a constant A / B costs fewer watts than random ones.
// fill_policy(var, def): the env var (or def) as a fill value in [-64, 64], or FILL_RANDOM = the
// old random matrix (value "rand" or anything out of range).
constexpr int FILL_RANDOM = 1000;
inline int fill_policy(const char* var, int def) {
    const char* e = std::getenv(var);
    if (!e) return def;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    return end != e && v >= -64 && v <= 64 ? (int)v : FILL_RANDOM;
}

// Fills rows [row_begin, row_end) of A (m x k, k multiple of 4).
inline void fill_generated_a(uint32_t seed, int8_t* a, size_t k, size_t row_begin, size_t row_end) {
    for (size_t r = row_begin; r < row_end; r++)
        for (size_t w = 0; w < k / 4; w++) {
            const uint32_t x = gen_a_word(seed, (uint32_t)r, (uint32_t)w);
            int8_t* p = a + r * k + 4 * w;
            p[0] = (int8_t)x, p[1] = (int8_t)(x >> 8), p[2] = (int8_t)(x >> 16), p[3] = (int8_t)(x >> 24);
        }
}
#endif

}  // namespace pearl
