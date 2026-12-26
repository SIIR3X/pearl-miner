#include "engine.h"
#include <cctype>
#include <cmath>

#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace app {

static std::mutex g_log_mu;
static std::function<void(const std::string&)> g_sink;

void set_log_sink(std::function<void(const std::string&)> sink) {
    std::lock_guard<std::mutex> lk(g_log_mu);
    g_sink = std::move(sink);
}

void logf(const char* fmt, ...) {
    char msg[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    time_t now = time(nullptr);
    char ts[16];
    strftime(ts, sizeof ts, "%H:%M:%S", localtime(&now));
    std::string line = std::string("[") + ts + "] " + msg;
    std::lock_guard<std::mutex> lk(g_log_mu);
    if (g_sink) g_sink(line);
    else {
        printf("%s\n", line.c_str());
        fflush(stdout);
    }
}

double share_work(const pearl::U256& t) {
    double v = 0;
    for (int i = 3; i >= 0; i--) v = v * 18446744073709551616.0 + (double)t.w[i];
    return v > 0 ? std::ldexp(1.0, 256) / v : 0;
}

std::string format_rate(double h) {
    char buf[48];
    if (h >= 1e12) snprintf(buf, sizeof buf, "%.1f TH/s", h / 1e12);
    else snprintf(buf, sizeof buf, "%.1f GH/s", h / 1e9);
    return buf;
}

bool check_tor_exit(const net::ProxyConfig& proxy, std::string& detail) {
    try {
        net::TorStream s;
        s.connect(proxy, "check.torproject.org", 443, true);
        s.write_all("GET /api/ip HTTP/1.1\r\nHost: check.torproject.org\r\nUser-Agent: curl/8\r\nConnection: close\r\n\r\n");
        std::string line, body;
        try {
            while (s.read_line(line, 20000)) body = line;
        } catch (const std::exception&) {
        }
        detail = body;
        return body.find("\"IsTor\":true") != std::string::npos;
    } catch (const std::exception& e) {
        detail = e.what();
        return false;
    }
}

int run_selftest(const std::string& dir, GpuKernel kernel, uint32_t m, uint32_t n, uint32_t k,
                 const std::function<void(const std::string&)>& say) {
    if (!m || !n || !k) GpuMiner::default_dims(kernel, m, n, k);
    Miner miner(m, n, k, kernel);
    net::Job job;
    job.job_id = "selftest";
    job.cert_version = 3;
    SplitMix g{12345};
    for (auto& b : job.header) b = (uint8_t)g.next();
    // Targets easy enough for a hit every few attempts: 2^215 for the Tensor
    // Core kernel (4096 times easier than the Kryptex minimum), 2^223 and
    // 2^226 for the slower ones.
    const uint32_t nbits = miner.kernel() == GpuKernel::Tensor ? 0x1d000080 : miner.kernel() == GpuKernel::Turing ? 0x1e000080 : 0x1f000004;
    for (int i = 0; i < 4; i++) job.header[72 + i] = (uint8_t)(0x207fffffu >> (8 * i));  // block nbits: unused here
    job.target = U256::from_nbits(nbits);
    miner.set_job(job);
    auto t0 = Clock::now();
    int found = 0;
    while (found < 3 && since(t0) < 180) {
        for (auto& proof : miner.attempt()) {
            if (found >= 3) break;
            std::string base = dir + "/proof" + std::to_string(found);
            std::ofstream(base + ".b64") << base64(proof) << "\n";
            found++;
        }
    }
    {
        char hex[16];
        snprintf(hex, sizeof hex, "%x", nbits);
        std::ofstream(dir + "/job.txt") << to_hex(job.header.data(), HEADER_LEN) << " 3 " << hex << "\n";
    }
    const double dt = since(t0);
    char line[256];
    snprintf(line, sizeof line, "selftest (%s kernel, %ux%ux%u): %d proof(s) in %.1f s, %llu attempts, %.3f TH/s, GPU/CPU mismatches: %llu",
             kernel_name(miner.kernel()), m, n, k, found, dt, (unsigned long long)miner.attempts(),
             miner.attempts() * (double)miner.hashes_per_attempt() / dt / 1e12, (unsigned long long)miner.mismatches());
    say(line);
    return found > 0 && miner.mismatches() == 0 ? 0 : 1;
}

Engine::~Engine() { stop(); }

void Engine::start(const EngineConfig& cfg) {
    stop();
    cfg_ = cfg;
    {
        std::lock_guard<std::mutex> lk(mu_);
        st_ = EngineStatus();
        st_.phase = "starting";
        reason_.clear();
        has_job_ = connected_ = gzip_ = false;
        outbox_.clear();
        job_gen_ = 0;
        next_id_ = 2;
    }
    stop_ = false;
    running_ = true;
    // The network thread is started by the mining thread, once the GPU is
    // ready: nothing is sent to the pool if the card cannot mine.
    mine_ = std::thread(&Engine::mine_loop, this);
}

void Engine::stop() {
    stop_ = true;
    if (mine_.joinable()) mine_.join();
    if (net_.joinable()) net_.join();
    running_ = false;
}

EngineStatus Engine::status() {
    std::lock_guard<std::mutex> lk(mu_);
    EngineStatus s = st_;
    s.connected = connected_;
    return s;
}

std::string Engine::stop_reason() {
    std::lock_guard<std::mutex> lk(mu_);
    return reason_;
}

void Engine::fail(const std::string& reason) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (reason_.empty()) reason_ = reason;
        st_.phase = "stopped: " + reason_;
    }
    logf("STOP: %s", reason.c_str());
    stop_ = true;
}

bool Engine::should_stop() {
    if (stop_) return true;
    if (guard) {
        std::string why = guard();
        if (!why.empty()) {
            fail(why);
            return true;
        }
    }
    return false;
}

void Engine::net_loop() {
    // Before anything is sent to the pool: does this proxy really exit through Tor?
    {
        std::lock_guard<std::mutex> lk(mu_);
        st_.phase = "checking the Tor exit";
    }
    std::string detail;
    bool is_tor = false;
    for (int attempt = 0; attempt < 3 && !is_tor && !should_stop(); attempt++) is_tor = check_tor_exit(cfg_.proxy, detail);
    if (stop_) return;
    if (!is_tor) {
        fail("traffic does not exit through Tor (" + detail + ")");
        return;
    }
    logf("Tor exit confirmed: %s", detail.c_str());
    {
        std::lock_guard<std::mutex> lk(mu_);
        st_.tor_verified = true;
    }

    while (!should_stop()) {
        try {
            net::TorStream s;
            {
                std::lock_guard<std::mutex> lk(mu_);
                st_.phase = "connecting to the pool";
            }
            logf("connecting to %s:%d through Tor (%s)", cfg_.pool_host.c_str(), cfg_.pool_port, cfg_.tls ? "TLS" : "no TLS");
            s.connect(cfg_.proxy, cfg_.pool_host, cfg_.pool_port, cfg_.tls);
            s.write_all(net::authorize_line(1, cfg_.address, cfg_.worker, "pearl-miner/1.0", cfg_.password, cfg_.device));
            {
                std::lock_guard<std::mutex> lk(mu_);
                outbox_.clear();  // shares from a previous session are stale
                share_t0_.clear();
            }
            auto last_rx = Clock::now();
            while (!should_stop()) {
                for (;;) {
                    std::string out;
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (outbox_.empty()) break;
                        out = std::move(outbox_.front());
                        outbox_.pop_front();
                    }
                    s.write_all(out);
                }
                std::string line;
                // 10 ms (was 100): the outbox is only flushed between two reads, so this bounds the
                // submit latency of a share.
                if (!s.read_line(line, 10)) {
                    if (since(last_rx) > 600) throw std::runtime_error("no message from the pool for 10 minutes");
                    continue;
                }
                last_rx = Clock::now();
                if (line.empty()) continue;
                net::Message m = net::parse_line(line);
                std::unique_lock<std::mutex> lk(mu_);
                if (m.kind == net::Message::Notify) {
                    job_ = m.job;
                    job_gen_++;
                    has_job_ = true;
                    st_.height = m.job.height;
                    const double work = share_work(m.job.target);
                    st_.share_work = work;
                    lk.unlock();
                    logf("job %s, height %llu, certificate v%d, difficulty %.0f (%.0f TH per share)", m.job.job_id.c_str(),
                         (unsigned long long)m.job.height, m.job.cert_version, work / 4294967296.0, work / 1e12);
                } else if (m.kind == net::Message::Result && m.id == 1) {
                    lk.unlock();
                    if (!m.ok) {
                        fail("the pool refused the login: " + m.error);
                        return;
                    }
                    {
                        std::lock_guard<std::mutex> lk2(mu_);
                        gzip_ = m.type == "v2";
                        connected_ = true;
                    }
                    logf("logged in (%s)", m.type == "v2" ? "gzip proofs, type v2" : "uncompressed proofs");
                } else if (m.kind == net::Message::Result) {
                    if (m.ok) st_.accepted++;
                    else st_.rejected++;
                    if (!m.ok) {   // stale: the pool already moved to another job
                        std::string e = m.error;
                        for (auto& c : e) c = (char)tolower((unsigned char)c);
                        if (e.find("stale") != std::string::npos || e.find("job not found") != std::string::npos) st_.stale++;
                    }
                    uint64_t acc = st_.accepted, rej = st_.rejected;
                    double ms = -1;   // queued -> pool answer (includes the Tor round trip)
                    if (auto it = share_t0_.find(m.id); it != share_t0_.end()) {
                        ms = std::chrono::duration<double, std::milli>(Clock::now() - it->second).count();
                        share_t0_.erase(it);
                        st_.last_latency_ms = ms;
                    }
                    lk.unlock();
                    if (m.ok) logf("share %lld ACCEPTED after %.0f ms (%llu accepted, %llu rejected)", m.id, ms, (unsigned long long)acc,
                                   (unsigned long long)rej);
                    else logf("share %lld REJECTED after %.0f ms: %s (%llu accepted, %llu rejected)", m.id, ms, m.error.c_str(),
                              (unsigned long long)acc, (unsigned long long)rej);
                }
            }
        } catch (const std::exception& e) {
            logf("network: %s", e.what());
            {
                std::lock_guard<std::mutex> lk(mu_);
                has_job_ = connected_ = false;
                st_.phase = "pool connection lost, retrying through Tor";
            }
            for (int i = 0; i < 150 && !should_stop(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
}

void Engine::mine_loop() {
    std::unique_ptr<Miner> miner;
    try {
        uint32_t m = cfg_.m, n = cfg_.n, k = cfg_.k;
        if (!m || !n || !k) GpuMiner::default_dims(cfg_.kernel, m, n, k);
        miner = std::make_unique<Miner>(m, n, k, cfg_.kernel);
    } catch (const std::exception& e) {
        fail(std::string("GPU: ") + e.what());
        return;
    }
    net_ = std::thread(&Engine::net_loop, this);
    uint64_t gen = 0, last_attempts = 0;   // gen: job generation the card is mining now
    uint64_t prep_gen = 0;                  // generation being prepared on the background thread
    std::string job_id, prep_job_id;
    auto last_report = Clock::now(), last_log = last_report;
    while (!should_stop()) {
        bool have, newer = false, gzip;
        uint64_t latest = 0;
        net::Job job;
        {
            std::lock_guard<std::mutex> lk(mu_);
            have = has_job_;
            latest = job_gen_;
            if (have && latest != gen && latest != prep_gen) {
                job = job_;
                newer = true;
            }
            gzip = gzip_;
            if (!have) st_.hashrate = 0;
        }
        if (!have) {
            last_report = Clock::now();
            last_attempts = miner->attempts();
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }
        try {
            if (newer && !miner->preparing()) {
                if (job.cert_version != 3) {
                    fail("the pool asks for certificate v" + std::to_string(job.cert_version) +
                         "; this miner only handles v3 (the FP8 fork is probably active)");
                    return;
                }
                if (!miner->has_job()) {   // first job: nothing to keep the card busy with
                    miner->set_job(job);
                    gen = latest;
                    job_id = job.job_id;
                } else {                   // later jobs: prepared while the card mines the previous one
                    miner->prepare_job_async(job);
                    prep_gen = latest;
                    prep_job_id = job.job_id;
                }
                std::lock_guard<std::mutex> lk(mu_);
                st_.phase = "mining";
            }
            if (miner->job_ready()) {
                miner->finish_job();
                gen = prep_gen;
                job_id = prep_job_id;
                prep_gen = 0;
            }
            std::vector<std::vector<uint8_t>> proofs = miner->attempt();
            {   // after every attempt, so rolling averages (GUI / TUI) are not quantized to the 2 s report
                std::lock_guard<std::mutex> lk(mu_);
                st_.hashes = miner->attempts() * miner->hashes_per_attempt();
            }
            for (auto& proof : proofs) {
                std::string payload = base64(gzip ? gzip_stored(proof) : proof);
                long long id;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (job_gen_ != gen) {  // the job changed during the attempt: stale share
                        st_.dropped++;
                        continue;
                    }
                    id = next_id_++;
                    share_t0_[id] = Clock::now();
                    outbox_.push_back(net::submit_line(id, job_id, payload));
                    st_.submitted++;
                }
                logf("share %lld found (job %s), queued", id, job_id.c_str());
            }
        } catch (const std::exception& e) {
            fail(std::string("GPU: ") + e.what());
            return;
        }
        if (since(last_report) > 2) {
            std::lock_guard<std::mutex> lk(mu_);
            st_.hashrate = (miner->attempts() - last_attempts) * (double)miner->hashes_per_attempt() / since(last_report);
            st_.mismatches = miner->mismatches();
            last_attempts = miner->attempts();
            last_report = Clock::now();
        }
        if (since(last_log) > 30) {
            EngineStatus s = status();
            logf("%s | shares: %llu sent, %llu accepted, %llu rejected", format_rate(s.hashrate).c_str(), (unsigned long long)s.submitted,
                 (unsigned long long)s.accepted, (unsigned long long)s.rejected);
            last_log = Clock::now();
        }
    }
}

}  // namespace app
