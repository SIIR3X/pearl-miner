// Deterministic test data, shared by the CPU and GPU tests, and
// reproduced identically by tools/oracle (splitmix64).
#pragma once
#include <cstdint>
#include <vector>

#include "pearl.h"

namespace pearl {

struct SplitMix {
    uint64_t s;
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    int8_t signal() { return (int8_t)((int64_t)(next() % 129) - 64); }
};

// A (mxk) then B^T (nxk), values in [-64, 64].
inline void test_matrices(uint64_t seed, size_t m, size_t n, size_t k, std::vector<int8_t>& a, std::vector<int8_t>& bt) {
    SplitMix g{seed};
    a.resize(m * k);
    bt.resize(n * k);
    for (auto& x : a) x = g.signal();
    for (auto& x : bt) x = g.signal();
}

// Full noise of A (mxk) and of B^T (nxk) by the CPU reference.
inline void full_noise(const Hash& a_seed, const Hash& b_seed, size_t m, size_t n, size_t k, size_t rank,
                       std::vector<int8_t>& na, std::vector<int8_t>& nb) {
    na.resize(m * k);
    nb.resize(n * k);
    std::vector<int8_t> u(rank);
    auto pa = permutation('A', a_seed, (uint32_t)k, (uint32_t)rank);
    auto pb = permutation('B', b_seed, (uint32_t)k, (uint32_t)rank);
    for (size_t i = 0; i < m; i++) {
        uniform_row('A', a_seed, (uint32_t)i, (uint32_t)rank, u.data());
        noise_row(u.data(), pa, &na[i * k]);
    }
    for (size_t j = 0; j < n; j++) {
        uniform_row('B', b_seed, (uint32_t)j, (uint32_t)rank, u.data());
        noise_row(u.data(), pb, &nb[j * k]);
    }
}

}  // namespace pearl
