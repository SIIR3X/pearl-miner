// Validity of the CUDA kernel: results bit-for-bit identical to the CPU reference.
// Without arguments: full set (more than 1,000 random tiles).
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <set>

#include "../src/core/agen.h"
#include "../src/core/testgen.h"
#include "../src/cuda/gpu_miner.h"

using namespace pearl;

static int g_fail = 0;

// One configuration: `attempts` attempts with different seeds.
static size_t run_case(GpuKernel kernel, uint32_t m, uint32_t n, uint32_t k, uint64_t seed, int attempts, bool generated = false, bool gen_b = false,
                       bool gpu_noise_b = false, int fill = FILL_RANDOM) {
    const uint32_t rank = GpuMiner::RANK;
    std::vector<int8_t> a, bt, na, nb;
    test_matrices(seed, m, n, k, a, bt);
    if (gen_b) std::fill(bt.begin(), bt.end(), (int8_t)0);  // generated-B path: base B = 0, so B' = B-noise
    SplitMix g{seed ^ 0xABCDEFull};
    Hash b_seed;
    for (auto& x : b_seed.b) x = (uint8_t)g.next();

    GpuMiner gpu(m, n, k, kernel);
    if (fill != FILL_RANDOM) {   // power policy: constant A and B (set_a_fill, base B noised as usual)
        std::fill(a.begin(), a.end(), (int8_t)fill);
        std::fill(bt.begin(), bt.end(), (int8_t)fill);
        gpu.set_a_fill((int8_t)fill);
    } else if (generated) {
        fill_generated_a((uint32_t)seed, a.data(), k, 0, m);
        gpu.set_a_generated((uint32_t)seed);
    } else
        gpu.set_a(a.data());
    size_t tiles = 0, bad_noise = 0, bad_hash = 0, bad_hits = 0;
    for (int at = 0; at < attempts; at++) {
        Hash a_seed;
        for (auto& x : a_seed.b) x = (uint8_t)g.next();
        full_noise(a_seed, b_seed, m, n, k, rank, na, nb);
        std::vector<int8_t> an(a.size()), bn(bt.size());
        for (size_t i = 0; i < a.size(); i++) an[i] = (int8_t)(a[i] + na[i]);
        for (size_t i = 0; i < bt.size(); i++) bn[i] = (int8_t)(bt[i] + nb[i]);
        if (at == 0) {
            if (gen_b) gpu.set_b_generated(b_seed);
            else if (gpu_noise_b) { gpu.set_b_base(bt.data()); gpu.noise_b(b_seed); }   // B' computed on the card
            else gpu.set_b_noised(bn.data());
        }

        // CPU reference: hash of each tile (the miner's tile geometry: 16x16 or 8x16 lane tiles),
        // tiles in (row offset, column offset) order of the pattern's valid origins.
        const auto tr = gpu.tile_rows(), tc = gpu.tile_cols();
        const Pattern pr = Pattern::from_list(tr), pc = Pattern::from_list(tc);
        std::vector<uint32_t> ros, cos;
        for (uint32_t r = 0; r < m; r++) if (pr.offset_is_valid(r)) ros.push_back(r);
        for (uint32_t c = 0; c < n; c++) if (pc.offset_is_valid(c)) cos.push_back(c);
        if (ros.size() * cos.size() != gpu.tiles()) { printf("tile count mismatch\n"); g_fail++; }
        std::vector<Hash> ref(ros.size() * cos.size());
        parallel_for(ros.size(), [&](size_t b, size_t e) {
            for (size_t ri = b; ri < e; ri++)
                for (size_t ci = 0; ci < cos.size(); ci++) {
                    std::vector<const int8_t*> ar, br;
                    for (uint32_t i : tr) ar.push_back(&an[(size_t)(ros[ri] + i) * k]);
                    for (uint32_t i : tc) br.push_back(&bn[(size_t)(cos[ci] + i) * k]);
                    ref[ri * cos.size() + ci] = jackpot_hash(tile_jackpot(ar, br, k, rank), a_seed);
                }
        });
        // Bound = approximate median, to exercise hit detection.
        U256 bound = U256::max();
        bound.w[3] >>= 1 + at % 3;
        std::set<std::pair<uint32_t, uint32_t>> want;
        for (size_t i = 0; i < ref.size(); i++)
            if (U256::from_le(ref[i].b).le(bound)) want.insert({ros[i / cos.size()], cos[i % cos.size()]});

        std::vector<uint8_t> dump;
        auto hits = gpu.attempt(a_seed, bound, &dump);
        if (gpu.read_a_noised() != an) bad_noise++;
        for (size_t i = 0; i < ref.size(); i++) bad_hash += memcmp(ref[i].b, &dump[i * 32], 32) != 0;
        if (getenv("PEARL_TEST_VERBOSE"))
            for (size_t i = 0; i < ref.size(); i++)
                if (memcmp(ref[i].b, &dump[i * 32], 32) != 0) printf("  differs: tile row %u, col %u\n", ros[i / cos.size()], cos[i % cos.size()]);
        std::set<std::pair<uint32_t, uint32_t>> got;
        for (auto& h : hits) got.insert({h.row, h.col});
        if (got != want || hits.size() != want.size()) bad_hits++;
        tiles += ref.size();
    }
    printf("m=%u n=%u k=%u%s: %d attempts, %zu tiles, noise %s, differing hashes %zu, hits %s\n", m, n, k, gpu.lane_tiles() ? " (lane tiles)" : "", attempts,
           tiles, bad_noise ? "FAILED" : "ok", bad_hash, bad_hits ? "FAILED" : "ok");
    g_fail += (bad_noise != 0) + (bad_hash != 0) + (bad_hits != 0);
    return tiles;
}

int main() {
    // Every kernel this card can run is checked: the Tensor Core kernel, the
    // RTX 20 kernel (same instructions on newer cards) and the scalar fallback.
    const GpuInfo info = query_gpu();
    if (!info.found) {
        printf("GPU TEST: %s\n", info.error.c_str());
        return 1;
    }
    printf("card: %s (%d.%d), default kernel: %s\n", info.name.c_str(), info.major, info.minor, kernel_name(info.kernel));
    size_t tiles = 0;
    if (info.kernel == GpuKernel::Tensor) {
        printf("-- tensor kernel\n");
        const uint32_t FM = GpuMiner::TENSOR_BM;    // row tile of gemm_kernel<false>; m must be a multiple
        tiles += run_case(GpuKernel::Tensor, 128, 128, 2048, 99, 1, false, true);  // gen-B, single 128x128 block
        tiles += run_case(GpuKernel::Tensor, FM, 256, 2048, 11, 4);
        tiles += run_case(GpuKernel::Tensor, FM, 768, 2048, 12, 3);
        tiles += run_case(GpuKernel::Tensor, 3 * FM, 256, 4096, 13, 2);
        tiles += run_case(GpuKernel::Tensor, FM, 256, 8192, 14, 1);
        tiles += run_case(GpuKernel::Tensor, 2 * FM, 512, 2048, 15, 2, true);   // A computed by the noise kernel
        tiles += run_case(GpuKernel::Tensor, 2 * FM, 512, 2048, 25, 2, true, false, true);   // + B' noised on the card (noise_b)
        tiles += run_case(GpuKernel::Tensor, FM, 768, 4096, 26, 1, false, false, true);
        // Power policy: constant A = B = c (A' = c + noise), B' noised on the card or uploaded.
        tiles += run_case(GpuKernel::Tensor, 2 * FM, 512, 2048, 27, 2, false, false, true, 64);
        tiles += run_case(GpuKernel::Tensor, FM, 768, 8192, 28, 1, false, false, false, -64);
        tiles += run_case(GpuKernel::Tensor, FM, 256, 2048, 29, 1, false, false, true, 48);
        // v2: k beyond the old one-byte-per-warp ceiling (8192), up to the protocol's own max (65536).
        tiles += run_case(GpuKernel::Tensor, FM, 256, 16384, 16, 1);
        tiles += run_case(GpuKernel::Tensor, FM, 256, 65536, 17, 1);
        // v2: B' generated in-kernel (base B = 0), bit-exact at small and max k.
        tiles += run_case(GpuKernel::Tensor, 128, 256, 2048, 18, 2, false, true);
        tiles += run_case(GpuKernel::Tensor, 256, 512, 8192, 19, 1, false, true);
        tiles += run_case(GpuKernel::Tensor, 128, 256, 65536, 20, 1, false, true);
    }
    if (info.kernel == GpuKernel::Tensor || info.kernel == GpuKernel::Turing) {
        printf("-- turing kernel (RTX 20)\n");
        tiles += run_case(GpuKernel::Turing, 128, 256, 2048, 21, 4);
        tiles += run_case(GpuKernel::Turing, 384, 256, 2048, 22, 3);
        tiles += run_case(GpuKernel::Turing, 128, 512, 4096, 23, 2);
        tiles += run_case(GpuKernel::Turing, 128, 256, 8192, 24, 1);
        tiles += run_case(GpuKernel::Turing, 128, 256, 2048, 34, 1, false, false, false, 64);
    }
    printf("-- scalar kernel\n");
    tiles += run_case(GpuKernel::Scalar, 128, 256, 2048, 31, 3);
    tiles += run_case(GpuKernel::Scalar, 128, 256, 4096, 32, 1);
    tiles += run_case(GpuKernel::Scalar, 128, 256, 2048, 33, 1, false, false, false, 64);
    printf("GPU TEST: %zu tiles compared against the CPU reference: %s\n", tiles, g_fail ? "FAILED" : "ok");
    return g_fail != 0;
}
