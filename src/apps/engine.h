// Mining engine shared by the command-line miner and the Windows interface.
//
//   Miner   one GPU, one job at a time: prepares a job, runs attempts, returns
//           plain proofs that the CPU reference has confirmed.
//   Engine  Miner + pool connection, on background threads, with start/stop
//           and a status snapshot. All pool traffic goes through the SOCKS5
//           proxy given in the configuration, and the engine first checks that
//           this proxy really exits through Tor.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <map>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "../core/agen.h"
#include "../core/gzip.h"
#include "../core/testgen.h"
#include "../cuda/gpu_miner.h"
#include "../net/stratum.h"
#include "../net/tor_stream.h"

namespace app {

using namespace pearl;
using Clock = std::chrono::steady_clock;
inline double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// Log lines go to a sink chosen by the program (console, or the window).
void set_log_sink(std::function<void(const std::string&)> sink);
void logf(const char* fmt, ...)
#ifdef __GNUC__
    __attribute__((format(printf, 1, 2)))
#endif
    ;

// ------------------------------------------------------------------ mining
// Target rounded down to the compact format (nbits), as done by the
// official verifier on the pool side: a share must pass below that target.
inline pearl::U256 compact_floor(const pearl::U256& t, uint32_t* nbits_out = nullptr) {
    Hash le = t.to_le();
    int top = 31;
    while (top >= 0 && le.b[top] == 0) top--;
    if (top < 0) return U256();
    uint32_t size = (uint32_t)top + 1;
    auto byte = [&](int i) -> uint32_t { return i >= 0 ? le.b[i] : 0; };
    uint32_t mant = byte(top) << 16 | byte(top - 1) << 8 | byte(top - 2);
    if (mant & 0x00800000) {
        mant >>= 8;
        size++;
    }
    uint32_t nbits = size << 24 | mant;
    if (nbits_out) *nbits_out = nbits;
    return U256::from_nbits(nbits);
}

class Miner {
   public:
    Miner(uint32_t m, uint32_t n, uint32_t k, GpuKernel kernel = GpuKernel::Auto) : m_(m), n_(n), k_(k), gpu_(m, n, k, kernel) {
        cfg_.k = k;
        cfg_.rank = GpuMiner::RANK;
        // Tile geometry of the kernel (16x16, or the 8x16 lane tiles of PEARL_LANETILE).
        trows_ = gpu_.tile_rows();
        tcols_ = gpu_.tile_cols();
        cfg_.rows = Pattern::from_list(trows_);
        cfg_.cols = Pattern::from_list(tcols_);
        // Matrices drawn once. B: random values in [-64, 64]. A: generated
        // from a random seed (core/agen.h), so that the card can compute it
        // instead of reading it.
        std::random_device rd;
        SplitMix g{((uint64_t)rd() << 32) ^ rd()};
        // Power policy (docs/ARCHITECTURE.md): A = B = 64 everywhere (A' = 64 + noise, B' = 64 + noise, all in
        // [1, 127]): same work, ~-7 % W versus random A, B (fewer sign/bit toggles in the tensor datapath).
        // The protocol only requires values in [-64, 64]. PEARL_A_FILL / PEARL_B_FILL = c in [-64, 64], or
        // "rand" for the old random matrices.
        const int afill = fill_policy("PEARL_A_FILL", 64), bfill = fill_policy("PEARL_B_FILL", 64);
        a_.resize((size_t)m * k);
        bt_.resize((size_t)n * k);
        const uint32_t a_seed = (uint32_t)g.next();
        if (afill != FILL_RANDOM) std::fill(a_.begin(), a_.end(), (int8_t)afill);
        else parallel_for(m, [&](size_t r0, size_t r1) { fill_generated_a(a_seed, a_.data(), k, r0, r1); });
        if (bfill != FILL_RANDOM) std::fill(bt_.begin(), bt_.end(), (int8_t)bfill);
        else for (auto& x : bt_) x = g.signal();
        nonce_ = g.next() >> 4;
        if (afill != FILL_RANDOM) gpu_.set_a_fill((int8_t)afill);
        else gpu_.set_a_generated(a_seed);
        // Tensor kernel: B is uploaded once and noised on the card at each job (set_job), and
        // the CPU only noises the 16 rows of B it needs to confirm a hit (PEARL_CPU_NOISE_B=1:
        // old path, whole B' on the CPU + upload).
        gpu_b_ = gpu_.kernel() == GpuKernel::Tensor && !getenv("PEARL_CPU_NOISE_B");
        if (gpu_b_) gpu_.set_b_base(bt_.data());
    }

    ~Miner() {   // the background preparation reads a_ and bt_: let it finish before they go
        if (prep_.valid()) prep_.wait();
    }

    // Prepares a job synchronously (first job, selftest, bench): key, commitment and noise of B, tree of A.
    void set_job(const net::Job& job) {
        prep_t0_ = Clock::now();
        Prepared p = prepare(job, false);
        const double t_cpu = p.cpu_s;
        install(std::move(p));
        logf("job prepared in %.3f s (trees+seeds %.3f s)", since(prep_t0_), t_cpu);
    }

    // Job change without stopping the card: the CPU part (job key, both Merkle trees, B seed and
    // permutation; ~0.1-0.25 s) runs on a background thread while attempt() keeps the card busy with
    // the previous job (results dropped by the caller). A short idle period here made the card drop
    // its clocks and need ~2 s to ramp back up. Then finish_job() swaps everything in.
    void prepare_job_async(const net::Job& job) {
        if (prep_.valid()) prep_.wait();
        prep_t0_ = Clock::now();
        prep_ = std::async(std::launch::async, [this, job]() { return prepare(job, true); });
    }
    bool preparing() const { return prep_.valid(); }
    bool job_ready() const { return prep_.valid() && prep_.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }
    void finish_job() {
        Prepared p = prep_.get();
        const double t_bg = since(prep_t0_), t_cpu = p.cpu_s;
        const Switch sw = install(std::move(p));
        // Refill the queue at once: from the end of the drain to here the card has nothing queued
        // except the B noise, so this is the real idle time of the switch.
        while (gpu_.in_flight() < GpuMiner::DEPTH) submit_next();
        const double idle_ms = std::chrono::duration<double, std::milli>(Clock::now() - sw.drained).count();
        logf("job switched: prepared in %.3f s in the background (CPU %.3f s) while the card kept mining the previous job; "
             "drain of the queued attempts %.1f ms, card idle %.2f ms",
             t_bg, t_cpu, sw.drain_ms, idle_ms);
    }
    bool has_job() const { return ta_ != nullptr; }

    // One attempt. Returns the plain proofs (bincode) of the winning tiles.
    // Two attempts are kept queued on the card: the next one is submitted
    // before the result of the current one is read, so the card never idles
    // while the host prepares or reads back.
    std::vector<std::vector<uint8_t>> attempt() {
        while (gpu_.in_flight() < GpuMiner::DEPTH) submit_next();
        const std::vector<GpuHit> hits = gpu_.collect();
        const Pending done = pending_.front();
        pending_.pop_front();
        attempts_++;
        std::vector<std::vector<uint8_t>> proofs;
        if (hits.empty()) return proofs;

        // A hit belongs to an older nonce than the one now in A: put that
        // nonce back for the check and the Merkle proof, then restore.
        write_nonce(done.nonce);
        ta_->update_leaf(0);
        for (const GpuHit& h : hits) {
            if (!cpu_check(h, done.a_seed)) {
                logf("ERROR: a tile reported by the GPU is not confirmed by the CPU reference; share ignored");
                mismatches_++;
                continue;
            }
            std::vector<size_t> rows, cols;
            for (uint32_t i : trows_) rows.push_back(h.row + i);
            for (uint32_t i : tcols_) cols.push_back(h.col + i);
            proofs.push_back(serialize_plain_proof(m_, n_, k_, cfg_.rank, matrix_proof(*ta_, (const uint8_t*)a_.data(), rows, k_),
                                                   matrix_proof(*tb_, (const uint8_t*)bt_.data(), cols, k_)));
        }
        write_nonce(nonce_);
        ta_->update_leaf(0);
        return proofs;
    }

    uint64_t hashes_per_attempt() const { return gpu_.macs_per_attempt(); }
    uint64_t attempts() const { return attempts_; }
    double last_job_seconds() const { return last_job_s_; }
    uint64_t mismatches() const { return mismatches_; }
    GpuKernel kernel() const { return gpu_.kernel(); }

   private:
    struct Prepared {
        net::Job job;
        Hash jk, b_seed;
        std::unique_ptr<MerkleTree> ta, tb;
        std::vector<std::array<uint32_t, 2>> perm_b;
        std::vector<int8_t> bn;   // whole B' (CPU-noise path only)
        double cpu_s = 0;
    };
    // CPU-only part of a job change. Reads a_ and bt_ only (never written while a job is mined, except
    // the nonce bytes in leaf 0 of A); with `background`, leaf 0 is skipped and recomputed in install().
    Prepared prepare(const net::Job& job, bool background) const {
        auto t0 = Clock::now();
        Prepared p;
        p.job = job;
        p.jk = job_key(job.header, cfg_);
        p.tb = std::make_unique<MerkleTree>((const uint8_t*)bt_.data(), bt_.size(), p.jk);
        p.ta = std::make_unique<MerkleTree>((const uint8_t*)a_.data(), a_.size(), p.jk, background);
        p.b_seed = b_noise_seed(p.jk, p.tb->root(), n_, job.cert_version);
        p.perm_b = permutation('B', p.b_seed, k_, cfg_.rank);
        if (!gpu_b_) {   // old path: whole B' on the CPU (slow), off the card's critical path too
            p.bn.resize(bt_.size());
            parallel_for(n_, [&](size_t begin, size_t end) {
                std::vector<int8_t> u(cfg_.rank), nz(k_);
                for (size_t j = begin; j < end; j++) {
                    uniform_row('B', p.b_seed, (uint32_t)j, cfg_.rank, u.data());
                    noise_row(u.data(), p.perm_b, nz.data());
                    const int8_t* src = &bt_[j * k_];
                    int8_t* dst = &p.bn[j * k_];
                    for (uint32_t l = 0; l < k_; l++) dst[l] = (int8_t)(src[l] + nz[l]);
                }
            });
        }
        p.cpu_s = since(t0);
        return p;
    }
    // Card part of a job change: drain the queued attempts (previous job, results dropped; the card
    // stays busy meanwhile), then noise B on the card. No wait for the noise: the next attempt is
    // ordered after it on the card (GpuMiner::noise_b).
    struct Switch {
        double drain_ms = 0;
        Clock::time_point drained;
    };
    Switch install(Prepared p) {
        Switch sw;
        const auto t0 = Clock::now();
        while (gpu_.in_flight()) gpu_.collect();
        pending_.clear();
        sw.drained = Clock::now();
        sw.drain_ms = std::chrono::duration<double, std::milli>(sw.drained - t0).count();
        job_ = p.job;
        jk_ = p.jk;
        tb_ = std::move(p.tb);
        ta_ = std::move(p.ta);
        ta_->update_leaf(0);   // leaf 0 holds the nonce; required after a background build
        b_seed_ = p.b_seed;
        perm_b_ = std::move(p.perm_b);
        if (gpu_b_) gpu_.noise_b(b_seed_);
        else {
            bn_.swap(p.bn);
            gpu_.set_b_noised(bn_.data());
        }
        bound_ = jackpot_bound(compact_floor(p.job.target), cfg_);
        last_job_s_ = since(prep_t0_);
        return sw;
    }

    // Recomputes the tile with the CPU reference before sending anything.
    struct Pending {
        uint64_t nonce;
        Hash a_seed;
    };
    // The nonce lives in the first 10 bytes of A (base-64 digits).
    void write_nonce(uint64_t nonce) {
        for (int i = 0; i < 10; i++) a_[i] = (int8_t)((nonce >> (6 * i)) & 63);
    }
    void submit_next() {
        nonce_++;
        write_nonce(nonce_);
        ta_->update_leaf(0);
        Hash seed = a_noise_seed(b_seed_, ta_->root(), m_, job_.cert_version);
        gpu_.submit(seed, bound_, a_.data());
        pending_.push_back({nonce_, seed});
    }

    bool cpu_check(const GpuHit& h, const Hash& a_seed_) {
        auto perm = permutation('A', a_seed_, k_, cfg_.rank);
        std::vector<int8_t> u(cfg_.rank), rows((size_t)trows_.size() * k_);
        std::vector<const int8_t*> ar, br;
        for (uint32_t i = 0; i < trows_.size(); i++) {
            int8_t* dst = &rows[(size_t)i * k_];
            uniform_row('A', a_seed_, h.row + trows_[i], cfg_.rank, u.data());
            noise_row(u.data(), perm, dst);
            const int8_t* src = &a_[(size_t)(h.row + trows_[i]) * k_];
            for (uint32_t l = 0; l < k_; l++) dst[l] = (int8_t)(dst[l] + src[l]);
            ar.push_back(dst);
        }
        std::vector<int8_t> bcols;
        if (gpu_b_) {   // B' is on the card only: noise the 16 rows of B^T this tile needs
            bcols.resize((size_t)tcols_.size() * k_);
            for (uint32_t i = 0; i < tcols_.size(); i++) {
                int8_t* dst = &bcols[(size_t)i * k_];
                uniform_row('B', b_seed_, h.col + tcols_[i], cfg_.rank, u.data());
                noise_row(u.data(), perm_b_, dst);
                const int8_t* src = &bt_[(size_t)(h.col + tcols_[i]) * k_];
                for (uint32_t l = 0; l < k_; l++) dst[l] = (int8_t)(dst[l] + src[l]);
                br.push_back(dst);
            }
        } else
            for (uint32_t i : tcols_) br.push_back(&bn_[(size_t)(h.col + i) * k_]);
        Hash jh = jackpot_hash(tile_jackpot(ar, br, k_, cfg_.rank), a_seed_);
        return U256::from_le(jh.b).le(bound_);
    }

    uint32_t m_, n_, k_;
    GpuMiner gpu_;
    MiningConfig cfg_;
    std::vector<uint32_t> trows_, tcols_;    // tile row / column offsets (cfg_.rows / cfg_.cols as lists)
    std::vector<int8_t> a_, bt_, bn_;        // bn_ (whole B') only on the CPU-noise path
    std::vector<std::array<uint32_t, 2>> perm_b_;
    bool gpu_b_ = false;                     // B' noised on the card
    double last_job_s_ = 0;
    std::future<Prepared> prep_;             // background job preparation (prepare_job_async)
    Clock::time_point prep_t0_ = Clock::now();
    net::Job job_;
    Hash jk_, b_seed_;
    std::deque<Pending> pending_;            // attempts queued on the card, oldest first
    U256 bound_;
    std::unique_ptr<MerkleTree> ta_, tb_;
    uint64_t nonce_ = 0, attempts_ = 0, mismatches_ = 0;
};

// Offline check of the card: mines a made-up job with an easy target, writes up
// to three plain proofs (proofN.b64) and job.txt into `dir` for the official
// verifier (tools/oracle), and reports one summary line. Returns 0 on success.
int run_selftest(const std::string& dir, GpuKernel kernel, uint32_t m, uint32_t n, uint32_t k,
                 const std::function<void(const std::string&)>& say);

// "127.3 TH/s", or "9.4 GH/s" for the slow kernels.
std::string format_rate(double hashes_per_second);

// Expected hashes per share for a pool target: 2^256 / target. The pool's
// "difficulty" is this value divided by 2^32.
double share_work(const pearl::U256& target);

// Asks check.torproject.org, through the proxy, whether we exit through Tor.
// Returns true and the exit IP, or false and the reason.
bool check_tor_exit(const net::ProxyConfig& proxy, std::string& detail);

struct EngineConfig {
    std::string address;                            // public prl1... address
    std::string worker = "rig1";
    std::string pool_host = "prl-eu.kryptex.network";
    int pool_port = 8048;
    bool tls = true;
    std::string password = "d=2097152";
    std::string device = "NVIDIA GPU";
    net::ProxyConfig proxy;                         // loopback SOCKS5 port of Tor
    uint32_t m = 0, n = 0, k = 0;                   // 0: chosen from the card (GpuMiner::default_dims)
    GpuKernel kernel = GpuKernel::Auto;             // forced only in tests
};

struct EngineStatus {
    std::string phase;       // short human-readable state
    bool connected = false;  // authenticated on the pool
    double hashrate = 0;     // hashes per second, recent average
    uint64_t submitted = 0, accepted = 0, rejected = 0, mismatches = 0, height = 0;
    double share_work = 0;  // expected hashes per share at the pool's current target
    // Extra counters for the Windows interface (additive; the CLI ignores them).
    bool tor_verified = false;     // check.torproject.org confirmed the Tor exit
    uint64_t hashes = 0;           // hashes computed since start (for rolling averages)
    uint64_t stale = 0;            // of `rejected`: refused with a stale/unknown-job error
    uint64_t dropped = 0;          // found after the job changed, never sent
    double last_latency_ms = -1;   // queued -> pool answer of the last share, -1 = none yet
};

class Engine {
   public:
    Engine() = default;
    ~Engine();
    // Kill switch: called often by both threads. If it returns a non-empty
    // string, the engine stops at once and reports that string as the reason.
    std::function<std::string()> guard;

    void start(const EngineConfig& cfg);
    void stop();
    bool running() const { return running_ && !stop_; }
    EngineStatus status();
    std::string stop_reason();  // empty if stopped on request

   private:
    void net_loop();
    void mine_loop();
    void fail(const std::string& reason);
    bool should_stop();

    EngineConfig cfg_;
    std::thread net_, mine_;
    std::atomic<bool> stop_{false}, running_{false};
    std::mutex mu_;
    net::Job job_;
    uint64_t job_gen_ = 0;
    bool has_job_ = false, gzip_ = false, connected_ = false;
    std::deque<std::string> outbox_;
    long long next_id_ = 2;
    std::map<long long, Clock::time_point> share_t0_;   // id -> when the share was queued (submit latency log)
    EngineStatus st_;
    std::string reason_;
};

}  // namespace app
