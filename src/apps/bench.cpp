// Measures the kernel throughput. Usage: bench [m n k [seconds]]
// 1 hash = 1 multiply-accumulate of the noised GEMM (at rank 128).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "../core/agen.h"
#include "../core/testgen.h"
#include "../cuda/gpu_miner.h"

using namespace pearl;

int main(int argc, char** argv) {
    uint32_t m = argc > 3 ? atoi(argv[1]) : 4096, n = argc > 3 ? atoi(argv[2]) : 8192, k = argc > 3 ? atoi(argv[3]) : 2048;
    double seconds = argc > 4 ? atof(argv[4]) : 5.0;
    std::vector<int8_t> a, bt;
    test_matrices(1, m, n, k, a, bt);  // the throughput does not depend on the values: no noise on B here
    GpuMiner gpu(m, n, k, kernel_from_name(getenv("PEARL_KERNEL")));  // PEARL_KERNEL=scalar|turing forces a kernel
    // As the miner does on the Tensor Core path: A computed by the card (PEARL_READ_A=1: read instead).
    // Power policy probes: PEARL_A_FILL=c: constant A (A' = c + noise). PEARL_B_FILL=c|rand: B base
    // noised on the card as the miner does (set_b_base + noise_b); unset: B' = random B, no noise (old bench).
    const int afill = fill_policy("PEARL_A_FILL", FILL_RANDOM), bfill = fill_policy("PEARL_B_FILL", 2 * FILL_RANDOM);
    if (getenv("PEARL_READ_A")) gpu.set_a(a.data());
    else if (afill != FILL_RANDOM) gpu.set_a_fill((int8_t)afill);
    else {
        fill_generated_a(1, a.data(), k, 0, m);
        gpu.set_a_generated(1);
    }
    // PEARL_GEN_B=1: generate B' in-kernel (base B = 0) instead of uploading/reading it from DRAM.
    if (getenv("PEARL_GEN_B")) {
        Hash b_seed;
        SplitMix gb{0x1234567u};
        for (auto& x : b_seed.b) x = (uint8_t)gb.next();
        gpu.set_b_generated(b_seed);
    } else if (getenv("PEARL_B_FILL")) {
        if (bfill != FILL_RANDOM) std::fill(bt.begin(), bt.end(), (int8_t)bfill);
        gpu.set_b_base(bt.data());
        Hash b_seed;
        SplitMix gb{0x7654321u};
        for (auto& x : b_seed.b) x = (uint8_t)gb.next();
        gpu.noise_b(b_seed);
        gpu.wait_b();
    } else {
        gpu.set_b_noised(bt.data());
    }
    SplitMix g{42};
    Hash seed;
    U256 bound;  // zero bound: no detection
    auto next_seed = [&] { for (auto& x : seed.b) x = (uint8_t)g.next(); };
    next_seed();
    gpu.attempt(seed, bound);  // warm-up
    // Same queueing as the miner: two attempts in flight, so the card never waits for the host.
    auto t0 = std::chrono::steady_clock::now();
    uint64_t attempts = 0;
    double dt = 0;
    do {
        while (gpu.in_flight() < GpuMiner::DEPTH) {
            next_seed();
            gpu.submit(seed, bound, a.data());
        }
        gpu.collect();
        attempts++;
        dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    } while (dt < seconds);
    while (gpu.in_flight()) gpu.collect();
    double hs = (double)attempts * gpu.macs_per_attempt() / dt;
    printf("m=%u n=%u k=%u: %llu attempts in %.2f s, %.2f ms/attempt, %.1f TH/s\n", m, n, k,
           (unsigned long long)attempts, dt, 1e3 * dt / attempts, hs / 1e12);
    return 0;
}
