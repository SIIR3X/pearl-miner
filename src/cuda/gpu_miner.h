// Host interface of the GPU miner (pearlhash V3 dense, rank 128).
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "../core/pearl.h"

// PEARL_LANETILE (0 or 1): 1 = the Tensor kernel's jackpot tiles are the 8x16 lane tiles (row pattern
// {0,8,..,56}, column pattern {0,1,8,9,..,56,57}), 0 = contiguous 16x16 tiles. See gpu_miner.cu. The CMake
// build sets it (cache option PEARL_LANETILE, default 1, for both CUDA and C++); this fallback only covers
// compilations outside it.
#ifndef PEARL_LANETILE
#define PEARL_LANETILE 0
#endif

namespace pearl {

struct GpuHit {
    uint32_t row;  // first row of the tile in A
    uint32_t col;  // first column of the tile in B
};

// Which kernel computes the noisy product.
enum class GpuKernel {
    Auto,    // chosen from the card
    Scalar,  // any CUDA card, plain integer arithmetic: very slow
    Turing,  // RTX 20 series (compute capability 7.5): small Tensor Core format
    Tensor,  // RTX 30 and later (8.0 and above): the optimised kernel
};

// First CUDA device and the kernel it will use.
struct GpuInfo {
    bool found = false;      // a CUDA device answered
    bool supported = false;  // and a kernel exists for it
    GpuKernel kernel = GpuKernel::Auto;
    std::string name;
    int major = 0, minor = 0;
    std::string note;        // which kernel, in words
    std::string error;       // why not found
};
GpuInfo query_gpu();
// "scalar", "turing", "tensor"; anything else (or null) gives Auto. Used to force a kernel in tests.
GpuKernel kernel_from_name(const char* name);
const char* kernel_name(GpuKernel k);

class GpuMiner {
   public:
    static constexpr uint32_t RANK = 128, TILE = 16;
    static constexpr uint32_t TENSOR_BM = 128;   // row tile of gemm_kernel<false> (kept in sync via static_assert in the .cu)

    // m multiple of TENSOR_BM (128), n multiple of 256, k multiple of 2048.
    GpuMiner(uint32_t m, uint32_t n, uint32_t k, GpuKernel kernel = GpuKernel::Auto);
    // Sensible dimensions for a kernel (slow kernels need small attempts).
    static void default_dims(GpuKernel kernel, uint32_t& m, uint32_t& n, uint32_t& k);
    GpuKernel kernel() const { return kernel_; }
    ~GpuMiner();
    GpuMiner(const GpuMiner&) = delete;
    GpuMiner& operator=(const GpuMiner&) = delete;

    // Noised B^T (nxk), computed once per job.
    void set_b_noised(const int8_t* bt_noised);
    // Tensor kernel: base B^T (nxk, row-major) uploaded once; noise_b() then computes
    // B' = B + noise(b_seed) on the card (per job, asynchronously, ordered before the next
    // attempt). wait_b() blocks until it is done. Nothing may be in flight.
    void set_b_base(const int8_t* bt);
    void noise_b(const Hash& b_seed);
    void wait_b();
    // B is generated in-kernel from this seed (base B = 0, so B' = B-noise):
    // nothing multi-GB is uploaded or re-read from DRAM. Tensor kernel only.
    void set_b_generated(const Hash& b_seed);
    // A without noise (mxk). update_a replaces a byte range.
    void set_a(const int8_t* a);
    // A is the generated matrix of core/agen.h for this seed: nothing is
    // uploaded, the noise kernel computes it (about twice as fast as reading it).
    void set_a_generated(uint32_t seed);
    // Constant A (power policy, PEARL_A_FILL): A = c everywhere except the per-attempt 16-byte prefix
    // (the nonce). Nothing is read or generated: A' = c + noise. Any c in [-64, 64] is valid.
    void set_a_fill(int8_t c);
    void update_a(size_t offset, const int8_t* data, size_t len);

    // Attempts are queued so that the card never waits for the host: submit()
    // only enqueues the work, collect() waits for the oldest queued attempt
    // and returns the tiles whose hash is <= bound. Up to DEPTH attempts may
    // be in flight. `a_prefix` holds the first 16 bytes of A for this attempt
    // (the nonce); the rest of A is whatever set_a() installed.
    static constexpr int DEPTH = 2;
    void submit(const Hash& a_seed, const U256& bound, const int8_t* a_prefix);
    std::vector<GpuHit> collect();
    int in_flight() const { return in_flight_; }

    // One attempt, start to finish (tests, benchmark). Nothing may be in
    // flight. If `dump_hashes` is not null, it receives the hash of each tile
    // (32 bytes, row then column order): test mode, slower.
    std::vector<GpuHit> attempt(const Hash& a_seed, const U256& bound, std::vector<uint8_t>* dump_hashes = nullptr);

    // Noised A of the last attempt (for the tests).
    std::vector<int8_t> read_a_noised();

    // Jackpot tile geometry: offsets of the tile's rows (in A) and columns (in B^T) relative to the tile
    // origin. 16x16 contiguous, or the 8x16 lane tile (PEARL_LANETILE, Tensor kernel with B' read from DRAM).
    // Tiles partition C; hits and dumps are in (row offset, column offset) order of the valid origins.
    bool lane_tiles() const { return PEARL_LANETILE && kernel_ == GpuKernel::Tensor && !b_generated_; }
    std::vector<uint32_t> tile_rows() const {
        std::vector<uint32_t> v;
        for (uint32_t i = 0; i < (lane_tiles() ? 8u : TILE); i++) v.push_back(lane_tiles() ? 8 * i : i);
        return v;
    }
    std::vector<uint32_t> tile_cols() const {
        std::vector<uint32_t> v;
        for (uint32_t i = 0; i < TILE; i++) v.push_back(lane_tiles() ? 8 * (i / 2) + i % 2 : i);
        return v;
    }
    size_t tiles() const { return (size_t)m_ * n_ / (tile_rows().size() * tile_cols().size()); }

    uint64_t macs_per_attempt() const { return (uint64_t)m_ * n_ * k_; }
    uint32_t m() const { return m_; }
    uint32_t n() const { return n_; }
    uint32_t k() const { return k_; }

   private:
    void build_tile_map(const char* pattern);   // PEARL_RASTER (see the .cu)
    uint32_t m_, n_, k_;
    GpuKernel kernel_;
    int8_t *d_a_ = nullptr, *d_bn_ = nullptr;
    int8_t* d_an_[DEPTH] = {};               // noised A, one buffer per slot: prep of N+1 writes a free slot while compute of N reads its own
    int last_an_slot_ = 0;                   // slot of the most recently enqueued attempt (for read_a_noised)
    void enqueue(const Hash& a_seed, const U256& bound, const int8_t* a_prefix, bool dump);
    void* stream_ = nullptr;                 // cudaStream_t, compute (gemm + hit read-back)
    void* prep_stream_ = nullptr;            // cudaStream_t, preparation (perm upload, nonce, noise kernel)
    void* copy_stream_ = nullptr;            // cudaStream_t, hit read-back (PEARL_COPY_STREAM, default on)
    void* gemm_done_[DEPTH] = {};            // cudaEvent_t: slot's gemm finished (compute -> copy)
    void* noise_done_[DEPTH] = {};           // cudaEvent_t: slot's noised A ready (prep -> compute)
    void* done_[DEPTH] = {};                 // cudaEvent_t: slot finished
    uint8_t* d_perm_[DEPTH] = {};            // k pairs of indices (bytes)
    uint32_t* d_hits_[DEPTH] = {};           // [0] = counter, then (row, col) pairs
    uint8_t* h_perm_[DEPTH] = {};            // page-locked host copies, one per slot
    int8_t* h_prefix_[DEPTH] = {};
    bool host_perm_ = false;                 // PEARL_HOST_PERM=1: A permutation on the CPU + copy (old path)
    int noise_variant_ = 1;                  // PEARL_NOISE_V: 1 per-byte arithmetic, 2 byte-SIMD, 3 no smem (shfl)
    int noise_blocks_ = 0;                   // PEARL_NOISE_BLOCKS: grid cap of that kernel (0 = m/rows blocks; a cap is harmful with the persistent gemm)
    int noise_rows_ = 8;                     // PEARL_NOISE_ROWS: rows per block of the tensor noise kernel (0 = old kernel)
    bool a_generated_ = false;
    bool a_fill_ = false;                    // set_a_fill: constant A
    uint32_t a_fill_word_ = 0;
    uint32_t a_gen_seed_ = 0;
    bool b_generated_ = false;               // B' generated in-kernel (set_b_generated)
    uint32_t bseed_[8] = {};                 // B noise seed words, for the generated path
    int8_t* d_b_ = nullptr;                  // base B^T (set_b_base)
    uint8_t* d_perm_bn_ = nullptr;           // B permutation for noise_b
    void* b_done_ = nullptr;                 // cudaEvent_t: noise_b finished
    uint8_t* d_permb_ = nullptr;             // B permutation (k pairs of bytes), job-fixed
    uint32_t* h_hits_[DEPTH] = {};
    int next_ = 0, oldest_ = 0, in_flight_ = 0;
    int sm_count_ = 80;                       // SMs of the device
    int grid_ = 80;                           // CTAs of the persistent tensor kernel (see the constructor)
    uint32_t* d_dump_ = nullptr;    // 8 words per tile, test mode
    uint32_t* d_tmap_ = nullptr;    // PEARL_RASTER tile map (row-block << 16 | col-block per tile), nullptr = linear order
    void* hand_gemm_ = nullptr;     // CUfunction of a hand-SASS gemm_kernel<false> (PEARL_SASS_CUBIN), else compiled kernel
};

}  // namespace pearl
