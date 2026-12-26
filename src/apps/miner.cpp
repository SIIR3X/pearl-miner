// Linux / WSL Pearl miner (pearlhash V3) for NVIDIA cards, with a full-screen terminal dashboard.
// Same logic as the Windows application (src/apps/gui_win.cpp):
//
//   1. Tor: the Tor client and its WebTunnel transport (lyrebird) embedded in this executable are
//      unpacked into a private session directory and started with bridges only (SOCKS on a free
//      loopback port), or a Tor the user already runs is used (--socks 127.0.0.1:PORT);
//   2. the engine checks that traffic exits through Tor (check.torproject.org), then connects to
//      the pool through that SOCKS port only;
//   3. kill switch: if the built-in Tor process stops, or the external SOCKS proxy stops answering,
//      mining stops. There is no code path to the pool without Tor.
//
// Run `pearl-miner --help` for the command line, docs/LINUX.md for the details. A development
// build (no embedded files) also accepts the variables of the older command-line miner
// (PEARL_PROXY, PEARL_TOR_BUNDLE, PRL_ADDRESS, ..., see .env.example) and reads ./.env.
#include <fcntl.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <poll.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

#include <openssl/x509.h>

#include "../gui/gpu_monitor.h"
#include "../gui/settings.h"
#include "../linux/config.h"
#include "../linux/embedded.h"
#include "../linux/session.h"
#include "../net/tor_process.h"
#include "../tui/dashboard.h"
#include "../tui/term.h"
#include "engine.h"

using namespace app;

// CUDA runtime (linked statically through the engine), declared here to keep the CUDA headers out
// of this file. Used to match the CUDA device with NVML.
extern "C" int cudaDeviceGetPCIBusId(char* pci_bus_id, int len, int device);

#ifndef PEARL_VERSION
#define PEARL_VERSION "1.0.0"
#endif
static const char* const VERSION = PEARL_VERSION;

// ------------------------------------------------------------------ settings from the environment
// Environment variables, then a .env file (development builds, or --env FILE).
static std::map<std::string, std::string> g_dotenv;
static void load_dotenv(const std::string& path) {
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        auto eq = line.find('=');
        if (line.empty() || line[0] == '#' || eq == std::string::npos) continue;
        std::string v = line.substr(eq + 1);
        while (!v.empty() && (v.back() == '\r' || v.back() == ' ')) v.pop_back();
        if (v.size() >= 2 && (v.front() == '"' || v.front() == '\'') && v.back() == v.front()) v = v.substr(1, v.size() - 2);
        g_dotenv[line.substr(0, eq)] = v;
    }
}
static std::string env(const std::string& key, const std::string& def = "") {
    if (const char* e = getenv(key.c_str())) return e;
    auto it = g_dotenv.find(key);
    return it == g_dotenv.end() ? def : it->second;
}

// ------------------------------------------------------------------ log
// Every line (engine log, and whatever the GPU code or the CUDA driver prints on stdout/stderr) goes
// through push_log: kept for the dashboard, or written at once in plain mode.
static std::mutex g_mu;
static std::deque<std::string> g_log;
static bool g_plain = true;
static int g_out_fd = 1, g_err_fd = 2;          // the real stdout / stderr while they are captured
static std::string g_kernel_text;               // which gemm kernel runs
static std::function<void(const std::string&)> g_tee;   // selftest / selfcheck: also to a report file

static void write_fd(int fd, const std::string& s) {
    size_t done = 0;
    while (done < s.size()) {
        const ssize_t n = write(fd, s.data() + done, s.size() - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return;
        done += (size_t)n;
    }
}

static void push_log(const std::string& line) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_tee) g_tee(line);
    if (g_plain) write_fd(g_out_fd, line + "\n");
    g_log.push_back(line);
    if (g_log.size() > 1000) g_log.pop_front();
}

static void stdio_line(std::string line) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
    if (line.empty()) return;
    if (line.rfind("[sass]", 0) == 0) {
        std::lock_guard<std::mutex> lk(g_mu);
        if (line.find("<- hand cubin") != std::string::npos) g_kernel_text = "hand-SASS (sm_89)";
        else if (line.find("falling back") != std::string::npos || line.find("disabled") != std::string::npos)
            g_kernel_text = "compiled (hand-SASS rejected)";
    }
    if (line.size() > 10 && line[0] == '[' && line[3] == ':' && line[6] == ':') {   // already timestamped
        push_log(line);
        return;
    }
    time_t now = time(nullptr);
    char ts[16];
    strftime(ts, sizeof ts, "%H:%M:%S", localtime(&now));
    push_log(std::string("[") + ts + "] " + line);
}

// stdout and stderr of this process go into a pipe read by a thread: the dashboard owns the
// terminal (through a duplicate of the original stdout), and the [sass] lines of the loader tell
// which kernel runs.
static std::thread g_stdio_reader;
static void capture_stdio() {
    int p[2];
    if (pipe2(p, O_CLOEXEC) != 0) return;
    fflush(stdout);
    fflush(stderr);
    g_out_fd = fcntl(1, F_DUPFD_CLOEXEC, 3);
    g_err_fd = fcntl(2, F_DUPFD_CLOEXEC, 3);
    dup2(p[1], 1);
    dup2(p[1], 2);
    close(p[1]);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    g_stdio_reader = std::thread([rd = p[0]]() {
        std::string acc;
        char buf[4096];
        ssize_t n;
        while ((n = read(rd, buf, sizeof buf)) != 0) {
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            acc.append(buf, (size_t)n);
            size_t nl;
            while ((nl = acc.find('\n')) != std::string::npos) {
                stdio_line(acc.substr(0, nl));
                acc.erase(0, nl + 1);
            }
        }
        if (!acc.empty()) stdio_line(acc);
        close(rd);
    });
}
static void release_stdio() {
    if (!g_stdio_reader.joinable()) return;
    fflush(stdout);
    fflush(stderr);
    dup2(g_out_fd, 1);   // closes the pipe's last write ends: the reader sees end of file
    dup2(g_err_fd, 2);
    g_stdio_reader.join();
    close(g_out_fd);
    close(g_err_fd);
    g_out_fd = 1;
    g_err_fd = 2;
}

// ------------------------------------------------------------------ TLS certificate authorities
// OpenSSL is linked statically: it looks for the system CA store where the build machine's OpenSSL
// had it. If that does not exist here, point it at the bundle of the usual distributions.
static void setup_ca_store() {
    if (getenv("SSL_CERT_FILE") || getenv("SSL_CERT_DIR")) return;
    struct stat st;
    const char* def_file = X509_get_default_cert_file();
    const char* def_dir = X509_get_default_cert_dir();
    if ((def_file && stat(def_file, &st) == 0) || (def_dir && stat(def_dir, &st) == 0 && S_ISDIR(st.st_mode))) return;
    for (const char* f : {"/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/ca-bundle.pem",
                          "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem", "/etc/ssl/cert.pem"})
        if (stat(f, &st) == 0) {
            setenv("SSL_CERT_FILE", f, 1);
            return;
        }
}

// ------------------------------------------------------------------ command line
enum class Mode { Mine, Selftest, Selfcheck, Gpu, Help, Version };

struct Options {
    Mode mode = Mode::Mine;
    std::string address, worker, socks, bridges, env_file, selftest_dir = "pearl-selftest", report;
    bool plain = false, tui = false, setup = false;
    double minutes = 0;
};

static void usage(FILE* f) {
    fprintf(f,
            "Pearl miner %s for NVIDIA GPUs (Linux, WSL2). All pool traffic goes through Tor.\n"
            "\n"
            "usage: pearl-miner [options]\n"
            "\n"
            "  (no option)          mine with the saved settings; the first run asks for them\n"
            "  --address ADDR       payout for this run: a prl1... address or a Kryptex account name\n"
            "  --worker NAME        worker name for this run (default: saved, else rig1)\n"
            "  --socks IP:PORT      use a Tor you run (SOCKS5 port on this machine, 127.x.x.x only)\n"
            "                       instead of the built-in Tor\n"
            "  --bridges FILE       WebTunnel bridge lines for the built-in Tor (replaces the built-in list)\n"
            "  --minutes N          stop after N minutes\n"
            "  --plain              line log instead of the dashboard (automatic when stdout is not a terminal)\n"
            "  --setup              ask for the settings again and save them\n"
            "  --selftest [DIR]     mine a made-up job offline, write report.txt, proofN.b64 and job.txt\n"
            "                       into DIR (default ./pearl-selftest); exit code 0 = GPU and CPU agree\n"
            "  --selfcheck [FILE]   start Tor, verify the Tor exit, stop Tor and check that nothing gets\n"
            "                       through any more (kill switch); no pool contact. Also --check-tor\n"
            "  --gpu                show the detected card and the kernel it uses\n"
            "  --version, --help\n"
            "\n"
            "Settings: %s (address, worker, socks). Flags apply to one run and are never saved.\n"
            "Dashboard keys: q quit (clean stop), l show/hide the log, r restart after a stop.\n",
            VERSION, plinux::config_path().c_str());
}

static bool parse_args(int argc, char** argv, Options& o) {
    auto value = [&](int& i, std::string& dst) {
        if (i + 1 >= argc) {
            fprintf(stderr, "pearl-miner: %s needs a value (see --help)\n", argv[i]);
            return false;
        }
        dst = argv[++i];
        return true;
    };
    auto optional = [&](int& i, std::string& dst) {
        if (i + 1 < argc && argv[i + 1][0] != '-') dst = argv[++i];
    };
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        std::string v;
        if (a == "--help" || a == "-h") o.mode = Mode::Help;
        else if (a == "--version" || a == "-V") o.mode = Mode::Version;
        else if (a == "--gpu") o.mode = Mode::Gpu;
        else if (a == "--selftest") {
            o.mode = Mode::Selftest;
            optional(i, o.selftest_dir);
        } else if (a == "--selfcheck" || a == "--check-tor") {
            o.mode = Mode::Selfcheck;
            optional(i, o.report);
        } else if (a == "--address") {
            if (!value(i, o.address)) return false;
        } else if (a == "--worker") {
            if (!value(i, o.worker)) return false;
        } else if (a == "--socks") {
            if (!value(i, o.socks)) return false;
        } else if (a == "--bridges") {
            if (!value(i, o.bridges)) return false;
        } else if (a == "--env") {
            if (!value(i, o.env_file)) return false;
        } else if (a == "--minutes") {
            if (!value(i, v)) return false;
            char* end = nullptr;
            o.minutes = strtod(v.c_str(), &end);
            if (!end || *end || o.minutes < 0) {
                fprintf(stderr, "pearl-miner: --minutes needs a number\n");
                return false;
            }
        } else if (a == "--plain") o.plain = true;
        else if (a == "--tui") o.tui = true;
        else if (a == "--setup") o.setup = true;
        else {
            fprintf(stderr, "pearl-miner: unknown option %s (see --help)\n", a.c_str());
            return false;
        }
    }
    return true;
}

// ------------------------------------------------------------------ Tor
static bool has_embedded_tor() { return plinux::find_embedded("tor/tor") && plinux::find_embedded("tor/lyrebird"); }

static std::string read_text(const std::string& path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Where the bridge lines come from: --bridges, PEARL_BRIDGES, <config dir>/bridges.txt, the built-in
// list (or assets/bridges.txt in a development build).
static std::vector<std::string> load_bridges(const std::string& file, std::string& source) {
    std::vector<std::string> b;
    const std::string user = !file.empty() ? file : env("PEARL_BRIDGES");
    if (!user.empty()) {
        b = net::parse_bridges(read_text(user));
        if (b.empty()) throw std::runtime_error("no usable WebTunnel bridge line in " + user);
        source = user;
        return b;
    }
    const std::string cfg = plinux::config_dir() + "/bridges.txt";
    b = net::parse_bridges(read_text(cfg));
    if (!b.empty()) {
        source = cfg;
        return b;
    }
    if (const plinux::EmbeddedFile* f = plinux::find_embedded("bridges.txt")) {
        source = "built-in list";
        return net::parse_bridges(f->text());
    }
    source = "assets/bridges.txt";
    return net::parse_bridges(read_text("assets/bridges.txt"));
}

// Unpacks Tor (or uses an unpacked Tor Expert Bundle in a development build) and returns how to
// start it. Its state directory is inside the private session directory.
static net::TorOptions prepare_tor(const Options& o) {
    net::TorOptions opt;
    const std::string dir = plinux::Session::dir();
    opt.data_dir = env("PEARL_TOR_DATA", dir + "/data");
    if (mkdir(opt.data_dir.c_str(), 0700) != 0 && errno != EEXIST) throw std::runtime_error("cannot create " + opt.data_dir);
    if (has_embedded_tor()) {
        for (const char* lib : {"tor/libcrypto.so.3", "tor/libssl.so.3", "tor/libevent-2.1.so.7"})
            if (plinux::find_embedded(lib)) plinux::Session::extract(lib);
        opt.tor_exe = plinux::Session::extract("tor/tor");
        opt.pt_exe = plinux::Session::extract("tor/lyrebird");   // next to tor: one LD_LIBRARY_PATH, one working dir
    } else {
        const std::string bundle = env("PEARL_TOR_BUNDLE");
        if (bundle.empty())
            throw std::runtime_error("this build has no built-in Tor: use --socks IP:PORT, or set PEARL_TOR_BUNDLE to an unpacked Tor Expert Bundle");
        opt.tor_exe = bundle + "/tor/tor";
        opt.pt_exe = bundle + "/tor/pluggable_transports/lyrebird";
    }
    std::string source;
    opt.bridges = load_bridges(o.bridges, source);
    logf("%zu WebTunnel bridges (%s)", opt.bridges.size(), source.c_str());
    return opt;
}

// TCP connect to the SOCKS port, with a timeout. Only checks that something listens.
static bool tcp_probe(const std::string& host, int port, int timeout_ms) {
    const int s = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (s < 0) return false;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &a.sin_addr);
    bool ok = false;
    if (connect(s, (sockaddr*)&a, sizeof a) == 0) ok = true;
    else if (errno == EINPROGRESS) {
        pollfd p{s, POLLOUT, 0};
        int err = 0;
        socklen_t len = sizeof err;
        ok = poll(&p, 1, timeout_ms) == 1 && getsockopt(s, SOL_SOCKET, SO_ERROR, &err, &len) == 0 && err == 0;
    }
    close(s);
    return ok;
}

// ------------------------------------------------------------------ hand-SASS kernel
// The sm_89 hand-SASS gemm kernel (kernels/gemm_sm89_hand.cubin) is embedded; it is unpacked into the
// session directory (SHA-256 checked) and handed to the GPU code's loader through PEARL_SASS_CUBIN /
// PEARL_SASS_FUNC, exactly as on Windows. The loader validates it and falls back to the compiled
// kernel if the driver rejects it. A PEARL_SASS_CUBIN already set in the environment wins.
static GpuInfo g_gpu;
static void setup_hand_cubin() {
    std::lock_guard<std::mutex> lk(g_mu);
    if (getenv("PEARL_SASS_CUBIN")) {
        g_kernel_text = "set by PEARL_SASS_CUBIN";
        return;
    }
    if (!g_gpu.found) return;
    if (g_gpu.kernel != GpuKernel::Tensor || g_gpu.major != 8 || g_gpu.minor != 9) {
        g_kernel_text = "compiled";
        return;
    }
    if (!plinux::find_embedded("gemm_sm89_hand.cubin")) {
        g_kernel_text = "compiled";   // a development build: the loader may still use the build's own cubin
        return;
    }
    std::string fn;
    if (const plinux::EmbeddedFile* info = plinux::find_embedded("gemm_sm89_hand.info")) {
        std::istringstream in(info->text());
        std::string l;
        while (std::getline(in, l)) {
            while (!l.empty() && (l.back() == '\r' || l.back() == ' ')) l.pop_back();
            if (l.rfind("function=", 0) == 0) fn = l.substr(9);
        }
    }
    try {
        const std::string path = plinux::Session::extract("gemm_sm89_hand.cubin");
        setenv("PEARL_SASS_CUBIN", path.c_str(), 1);
        if (!fn.empty() && !getenv("PEARL_SASS_FUNC")) setenv("PEARL_SASS_FUNC", fn.c_str(), 1);
        g_kernel_text = "hand-SASS (pending load)";
    } catch (const std::exception& e) {
        g_kernel_text = "compiled (cannot unpack the hand-SASS cubin)";
    }
}
static std::string kernel_text() {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_kernel_text.empty() ? g_gpu.note : g_kernel_text;
}

// ------------------------------------------------------------------ mining control
enum class Stage { Off, TorStarting, TorBootstrapping, SocksCheck, Engine, Stopping };

struct Run {
    std::string address, worker, socks;   // socks empty: built-in Tor
};

// Start-up sequence (Tor, then the engine) on its own thread, as in the Windows program. The thread
// lives until Tor is stopped: the Tor child is tied to it (it gets SIGTERM if its parent thread ends).
class Controller {
   public:
    net::TorProcess tor;
    Engine engine;
    std::atomic<int> stage{(int)Stage::Off};
    std::atomic<bool> want{false}, busy{false}, socks_ok{false};
    std::atomic<size_t> bridges{0};
    Clock::time_point started = Clock::now();
    Run run;

    ~Controller() {
        stop();
        join();
    }
    void start(const Options& o, const Run& r) {
        join();
        run = r;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_text_.clear();
        }
        want = true;
        busy = true;
        started = Clock::now();
        thread_ = std::thread(&Controller::body, this, o, r);
    }
    void stop() { want = false; }
    void join() {
        if (thread_.joinable()) thread_.join();
    }
    std::string stop_text() {
        std::lock_guard<std::mutex> lk(mu_);
        return stop_text_;
    }

   private:
    void body(Options o, Run r) {
        try {
            net::ProxyConfig proxy;
            std::string socks_host;
            int socks_port = 0;
            if (r.socks.empty()) {
                stage = (int)Stage::TorStarting;
                logf("starting the built-in Tor through WebTunnel bridges");
                net::TorOptions opt = prepare_tor(o);
                bridges = opt.bridges.size();
                stage = (int)Stage::TorBootstrapping;
                tor.start_and_wait(opt, [this]() { return !want.load(); });
                if (!want) throw std::runtime_error("");
                logf("Tor ready (SOCKS port %d on loopback)", tor.socks_port());
                proxy = net::ProxyConfig{"127.0.0.1", tor.socks_port()};
                // Kill switch: no Tor process, no mining.
                engine.guard = [this]() { return tor.alive() ? std::string() : std::string("Tor stopped: mining halted"); };
            } else {
                stage = (int)Stage::SocksCheck;
                const std::string bad = gui::validate_socks(r.socks, &socks_host, &socks_port);
                if (!bad.empty()) throw std::runtime_error(bad);
                logf("using the Tor SOCKS5 proxy at %s", r.socks.c_str());
                socks_ok = tcp_probe(socks_host, socks_port, 3000);
                if (!socks_ok) throw std::runtime_error("no SOCKS proxy answers at " + r.socks);
                proxy = net::ProxyConfig{socks_host, socks_port};
                // Kill switch: the proxy is probed every 5 s below.
                engine.guard = [this]() {
                    return socks_ok ? std::string() : std::string("the Tor SOCKS proxy stopped answering: mining halted");
                };
            }
            EngineConfig ec;
            ec.address = r.address;
            ec.worker = r.worker.empty() ? "rig1" : r.worker;
            ec.device = g_gpu.name;
            ec.proxy = proxy;
            const std::string pool = env("PEARL_POOL", "prl-eu.kryptex.network:8048");
            const auto colon = pool.rfind(':');
            if (colon == std::string::npos || atoi(pool.c_str() + colon + 1) <= 0)
                throw std::runtime_error("invalid PEARL_POOL, expected host:port");
            ec.pool_host = pool.substr(0, colon);
            ec.pool_port = atoi(pool.c_str() + colon + 1);
            ec.tls = env("PEARL_TLS", "1") != "0";
            ec.password = env("PEARL_PASSWORD", "d=2097152");
            ec.kernel = kernel_from_name(env("PEARL_KERNEL").c_str());
            ec.m = (uint32_t)atoi(env("PEARL_M", "0").c_str());
            ec.n = (uint32_t)atoi(env("PEARL_N", "0").c_str());
            ec.k = (uint32_t)atoi(env("PEARL_K", "0").c_str());
            stage = (int)Stage::Engine;
            engine.start(ec);
            auto last_probe = Clock::now();
            while (want && engine.running()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                if (!r.socks.empty() && since(last_probe) > 5) {
                    socks_ok = tcp_probe(socks_host, socks_port, 2000) || tcp_probe(socks_host, socks_port, 2000);
                    last_probe = Clock::now();
                }
            }
            stage = (int)Stage::Stopping;
            // Stop requested: give the pool a few seconds to answer the shares already sent.
            for (int i = 0; i < 50 && !want && engine.running(); i++) {
                const EngineStatus s = engine.status();
                if (s.accepted + s.rejected >= s.submitted) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            std::string reason = engine.stop_reason();
            engine.stop();
            if (!reason.empty()) throw std::runtime_error(reason);
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(mu_);
            stop_text_ = want ? e.what() : "";
            if (!stop_text_.empty()) logf("mining stopped: %s", e.what());
        }
        stage = (int)Stage::Stopping;
        engine.stop();
        tor.stop();
        want = false;
        stage = (int)Stage::Off;
        busy = false;
    }

    std::thread thread_;
    std::mutex mu_;
    std::string stop_text_;
};

// ------------------------------------------------------------------ statistics
// Rolling hashrate from EngineStatus::hashes. The engine updates that counter about every 2 s (in
// whole attempts); the dashboard polls it every 50 ms and keeps the moments it changed, so an
// average is taken between two update points and is not skewed by the polling.
class RateTracker {
   public:
    void reset() { pts_.clear(); }
    void observe(double t, uint64_t h) {
        if (!pts_.empty() && h < pts_.back().h) pts_.clear();   // engine restarted
        last_t_ = t;
        // The first update covers an unknown span (Tor exit check, login, first job): the series
        // starts at the first non-zero value.
        if (h == 0) return;
        if (pts_.empty() || h != pts_.back().h) pts_.push_back({t, h});
        while (pts_.size() > 2 && t - pts_.front().t > 200) pts_.pop_front();
    }
    // Average over about `window` seconds (at least 1.5 s of data); -1 if not available.
    double rate(double window) const {
        if (pts_.size() < 2) return -1;
        const Pt& last = pts_.back();
        if (last_t_ - last.t > 6) return 0;   // the counter stopped moving: no work
        const Pt* first = &pts_.front();
        for (const Pt& p : pts_)
            if (last.t - p.t <= window + 0.5) {
                first = &p;
                break;
            }
        if (last.t - first->t < 1.5) return -1;
        return (double)(last.h - first->h) / (last.t - first->t);
    }

   private:
    struct Pt {
        double t;
        uint64_t h;
    };
    std::deque<Pt> pts_;
    double last_t_ = 0;
};

static std::string fmt_rate(double h) {
    char b[48];
    if (h < 0) return "-";
    if (h >= 1e12) snprintf(b, sizeof b, "%.2f TH/s", h / 1e12);
    else if (h >= 1e9) snprintf(b, sizeof b, "%.2f GH/s", h / 1e9);
    else snprintf(b, sizeof b, "%.1f MH/s", h / 1e6);
    return b;
}
static std::string fmt_duration(double s) {
    const unsigned long long sec = (unsigned long long)s, days = sec / 86400;
    char b[48];
    if (days) snprintf(b, sizeof b, "%llud %02llu:%02llu:%02llu", days, sec / 3600 % 24, sec / 60 % 60, sec % 60);
    else snprintf(b, sizeof b, "%02llu:%02llu:%02llu", sec / 3600, sec / 60 % 60, sec % 60);
    return b;
}
static std::string fmt_interval(double s) {
    char b[48];
    if (s < 120) snprintf(b, sizeof b, "%.0f s", s);
    else if (s < 7200) snprintf(b, sizeof b, "%.0f min", s / 60);
    else snprintf(b, sizeof b, "%.1f h", s / 3600);
    return b;
}
static std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
static std::string fmt(const char* f, ...) {
    char b[256];
    va_list ap;
    va_start(ap, f);
    vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return b;
}

// Everything the dashboard and the plain status line show, from one snapshot.
static tui::View build_view(Controller& c, const RateTracker& rt, const gui::GpuSample& g, const std::string& run_address) {
    using tui::Color;
    tui::View v;
    const EngineStatus st = c.engine.status();
    const bool busy = c.busy;
    const Stage stage = (Stage)c.stage.load();
    const bool mining = busy && stage == Stage::Engine && c.engine.running();
    const std::string stop = c.stop_text();
    v.title = std::string("Pearl Miner ") + VERSION;
    v.device = g_gpu.found ? g_gpu.name : "no CUDA GPU";

    if (!busy) v.state = {"Stopped", stop.empty() ? Color::Dim : Color::Red};
    else if (stage == Stage::Stopping || !c.want) v.state = {"Stopping", Color::Yellow};
    else if (stage != Stage::Engine)   // also Off: the control thread has not set its first stage yet
        v.state = {"Starting Tor", Color::Yellow};
    else if (!st.tor_verified) v.state = {"Verifying Tor exit", Color::Yellow};
    else if (!st.connected) v.state = {"Connecting to pool", Color::Yellow};
    else if (st.hashrate > 0 || rt.rate(10) > 0) v.state = {"Mining", Color::Green};
    else v.state = {"Waiting for work", Color::Yellow};
    v.uptime = busy ? fmt_duration(since(c.started)) : "";
    if (!busy && !stop.empty()) v.notice = "Mining stopped: " + stop;

    // Tor.
    const bool embedded = c.run.socks.empty();
    if (!busy) v.tor = {embedded ? "Off (built-in Tor, WebTunnel bridges)" : "Off (SOCKS proxy " + c.run.socks + ")", Color::Dim};
    else if (embedded) {
        const int pct = c.tor.bootstrap_percent();
        const std::string nb = c.bridges ? fmt("%zu WebTunnel bridges", c.bridges.load()) : "WebTunnel bridges";
        if (!c.tor.alive()) v.tor = {"Starting the built-in Tor (" + nb + ")", Color::Yellow};
        else if (pct < 100) v.tor = {fmt("Bootstrapping %d%%", pct) + " through " + nb, Color::Yellow};
        else v.tor = {"Connected through " + nb + "  (bootstrap 100%)", Color::Green};
    } else {
        v.tor = {"SOCKS proxy " + c.run.socks + (c.socks_ok ? " reachable" : " not reachable"), c.socks_ok ? Color::Green : Color::Red};
    }
    if (busy && st.tor_verified) v.tor.s += "  -  exit verified";
    else if (busy && stage == Stage::Engine) v.tor.s += "  -  exit not yet verified";

    // Pool.
    const std::string pool = env("PEARL_POOL", "prl-eu.kryptex.network:8048");
    if (!busy || stage != Stage::Engine) v.pool = {pool + "  -  not connected", Color::Dim};
    else if (st.connected) {
        v.pool = {pool + (env("PEARL_TLS", "1") != "0" ? " (TLS)" : ""), Color::Green};
        if (st.height) v.pool.s += fmt("  -  job height %llu", (unsigned long long)st.height);
        if (st.share_work > 0) v.pool.s += fmt("  -  difficulty %.0f", st.share_work / 4294967296.0);
    } else
        v.pool = {pool + "  -  " + st.phase, Color::Yellow};
    const std::string shown = run_address.empty() ? "" : net::mask_login(run_address);
    v.payout = shown.empty() ? "not set" : shown + "  -  worker " + (c.run.worker.empty() ? "rig1" : c.run.worker);

    // Hashrate.
    const double r10 = mining ? rt.rate(10) : -1, r60 = mining ? rt.rate(60) : -1;
    v.rate_live = mining && r10 > 0;
    v.rate_main = fmt_rate(r10);
    v.rate_1m = fmt_rate(r60);
    v.rate_2s = fmt_rate(mining ? st.hashrate : -1);

    // Shares (as on Windows: "stale" = refused as stale + found after the job changed).
    v.accepted = st.accepted;
    v.stale = st.stale + st.dropped;
    v.rejected = st.rejected - std::min(st.rejected, st.stale);
    v.mismatches = st.mismatches;
    v.latency = st.last_latency_ms >= 0 ? fmt("%.0f ms", st.last_latency_ms) : "-";
    const double now_rate = r10 > 0 ? r10 : st.hashrate;
    v.expect = mining && now_rate > 0 && st.share_work > 0 ? "one share every ~" + fmt_interval(st.share_work / now_rate) : "expected share: -";
    v.kernel = kernel_text();

    // GPU.
    if (!g.nvml) v.gpu_note = "sensors unavailable" + (g.error.empty() ? std::string() : " (" + g.error + ")");
    else {
        const std::string deg = tui::Terminal::utf8() ? "\xc2\xb0" "C" : " C";
        if (g.temp_c >= 0) v.gpu.push_back(std::to_string(g.temp_c) + deg);
        if (g.power_w >= 0) v.gpu.push_back(g.power_limit_w > 0 ? fmt("%.0f / %.0f W", g.power_w, g.power_limit_w) : fmt("%.0f W", g.power_w));
        if (g.sm_mhz >= 0) v.gpu.push_back(fmt("SM %d MHz", g.sm_mhz));
        if (g.mem_mhz >= 0) v.gpu.push_back(fmt("mem %d MHz", g.mem_mhz));
        if (g.fan_pct >= 0) v.gpu.push_back(fmt("fan %d%%", g.fan_pct));
        if (g.util_pct >= 0) v.gpu.push_back(fmt("load %d%%", g.util_pct));
        if (v.gpu.empty()) v.gpu_note = "no sensor readings from NVML";
    }
    return v;
}

// ------------------------------------------------------------------ modes
static int show_gpu() {
    GpuInfo g = query_gpu();
    if (!g.found) {
        printf("GPU: %s\n", g.error.c_str());
        return 1;
    }
    printf("GPU: %s (compute capability %d.%d): %s\n", g.name.c_str(), g.major, g.minor, g.note.c_str());
    return g.supported ? 0 : 1;
}

static int selftest(const std::string& dir) {
    if (mkdir(dir.c_str(), 0755) != 0 && errno != EEXIST) {
        fprintf(stderr, "pearl-miner: cannot create %s: %s\n", dir.c_str(), strerror(errno));
        return 2;
    }
    std::ofstream out(dir + "/report.txt", std::ios::trunc);
    std::mutex out_mu;
    auto say = [&](const std::string& s) {
        std::lock_guard<std::mutex> lk(out_mu);
        out << s << "\n" << std::flush;
    };
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_tee = say;   // the captured stderr (hand-SASS loader) goes to the report too
    }
    set_log_sink(push_log);
    int rc = 1;
    try {
        g_gpu = query_gpu();
        logf("gpu: %s", g_gpu.found ? (g_gpu.name + " (cc " + std::to_string(g_gpu.major) + "." + std::to_string(g_gpu.minor) + ", " + g_gpu.note + ")").c_str()
                                    : g_gpu.error.c_str());
        setup_hand_cubin();
        logf("gemm kernel: %s", kernel_text().c_str());
        rc = run_selftest(dir, kernel_from_name(env("PEARL_KERNEL").c_str()), (uint32_t)atoi(env("PEARL_M", "0").c_str()),
                          (uint32_t)atoi(env("PEARL_N", "0").c_str()), (uint32_t)atoi(env("PEARL_K", "0").c_str()),
                          [](const std::string& s) { logf("%s", s.c_str()); });
    } catch (const std::exception& e) {
        logf("FAILED: %s", e.what());
    }
    fflush(stderr);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));   // let the stderr reader catch up
    logf("gemm kernel used: %s", kernel_text().c_str());
    logf("%s", rc == 0 ? "SELFTEST: ok" : "SELFTEST: FAILED");
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_tee = nullptr;
    }
    return rc;
}

static int selfcheck(const Options& o, const std::string& socks) {
    std::ofstream out;
    if (!o.report.empty()) out.open(o.report, std::ios::trunc);
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (out) g_tee = [&out](const std::string& s) { out << s << "\n" << std::flush; };
    }
    set_log_sink(push_log);
    int rc = 1;
    try {
        if (!socks.empty()) {
            // A Tor run by the user: check the exit; it cannot be stopped from here.
            std::string host;
            int port = 0;
            const std::string bad = gui::validate_socks(socks, &host, &port);
            if (!bad.empty()) throw std::runtime_error(bad);
            std::string detail;
            bool ok = false;
            for (int attempt = 0; attempt < 3 && !ok; attempt++) ok = check_tor_exit(net::ProxyConfig{host, port}, detail);
            logf("tor exit check through %s: %s %s", socks.c_str(), ok ? "ok" : "FAILED", detail.c_str());
            logf("kill-switch part skipped: this Tor is not run by the miner (it stops mining when the proxy stops answering)");
            rc = ok ? 0 : 1;
        } else {
            net::TorOptions opt = prepare_tor(o);
            logf("tor: starting with %zu bridges", opt.bridges.size());
            net::TorProcess tor;
            tor.start_and_wait(opt, []() { return tui::quit_requested(); });
            logf("tor: bootstrapped 100%% on port %d", tor.socks_port());
            std::string detail;
            bool ok = false;   // a single Tor exit can fail: try a few circuits, as the engine does
            for (int attempt = 0; attempt < 3 && !ok; attempt++) ok = check_tor_exit(net::ProxyConfig{"127.0.0.1", tor.socks_port()}, detail);
            logf("tor exit check: %s %s", ok ? "ok" : "FAILED", detail.c_str());
            // Kill switch: stop Tor, then the same check must fail.
            const int port = tor.socks_port();
            tor.stop();
            std::string after;
            const bool leak = check_tor_exit(net::ProxyConfig{"127.0.0.1", port}, after);
            logf("after Tor stop: %s", leak ? "STILL CONNECTED (bad)" : ("no connection possible (" + after + ")").c_str());
            rc = ok && !leak ? 0 : 1;
        }
    } catch (const std::exception& e) {
        logf("FAILED: %s", e.what());
    }
    logf("%s", rc == 0 ? "SELFCHECK: ok" : "SELFCHECK: FAILED");
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_tee = nullptr;
    }
    return rc;
}

// Mining with the dashboard (tui) or a line log (plain). Returns the exit code.
static int mine(const Options& o, const Run& run) {
    Controller ctl;
    gui::GpuMonitor mon;
    char bus[32] = {};
    mon.start(g_gpu.found && cudaDeviceGetPCIBusId(bus, sizeof bus, 0) == 0 ? bus : "");

    tui::Terminal term;
    if (!g_plain && !term.enter(g_out_fd)) {
        std::lock_guard<std::mutex> lk(g_mu);
        g_plain = true;
    }
    logf("GPU: %s (compute capability %d.%d) - %s", g_gpu.name.c_str(), g_gpu.major, g_gpu.minor, g_gpu.note.c_str());
    logf("gemm kernel: %s; payout %s, worker %s", kernel_text().c_str(),
         net::mask_login(run.address).c_str(),
         run.worker.empty() ? "rig1" : run.worker.c_str());

    RateTracker rt;
    std::vector<double> history;
    ctl.start(o, run);
    const auto t0 = Clock::now();
    auto last_draw = Clock::now() - std::chrono::seconds(1), last_hist = Clock::now(), last_status = Clock::now();
    bool quitting = false, show_log = true, failed = false;
    std::string last_state;
    int last_pct = -1;
    for (;;) {
        if (tui::quit_requested() && !quitting) {
            quitting = true;
            ctl.stop();
            logf("stopping (clean stop: engine, then Tor)");
        }
        if (o.minutes > 0 && !quitting && since(t0) >= o.minutes * 60) {
            quitting = true;
            ctl.stop();
            logf("%.1f minutes elapsed: stopping", o.minutes);
        }
        // Tor bootstrap progress in the log (Tor's own lines are not shown).
        if (const int pct = ctl.tor.alive() ? ctl.tor.bootstrap_percent() : -1; pct != last_pct) {
            if (pct >= 0 && pct > last_pct) logf("Tor: %s", ctl.tor.last_message().c_str());
            last_pct = pct;
        }
        const EngineStatus st = ctl.engine.status();
        if ((Stage)ctl.stage.load() == Stage::Engine) rt.observe(since(t0), st.hashes);
        if (since(last_hist) >= 2) {
            const double r = rt.rate(10);
            if (r > 0) history.push_back(r);
            if (history.size() > 300) history.erase(history.begin());
            last_hist = Clock::now();
        }
        const bool stopped = !ctl.busy;
        if (stopped) {
            failed = !ctl.stop_text().empty();
            if (quitting || g_plain || (failed && o.minutes > 0 && since(t0) >= o.minutes * 60)) break;
        }

        const gui::GpuSample gs = mon.sample();
        if (g_plain) {
            tui::View v = build_view(ctl, rt, gs, run.address);
            if (v.state.s != last_state) {
                logf("state: %s", v.state.s.c_str());
                last_state = v.state.s;
            }
            if (since(last_status) >= 60 && v.rate_live) {
                std::string g;
                for (const std::string& x : v.gpu) g += (g.empty() ? "" : ", ") + x;
                logf("status: 10 s %s, 1 min %s | shares %llu accepted, %llu rejected, %llu stale | %s | GPU %s", v.rate_main.c_str(),
                     v.rate_1m.c_str(), v.accepted, v.rejected, v.stale, v.expect.c_str(), g.empty() ? "-" : g.c_str());
                last_status = Clock::now();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }

        const int key = term.read_key(50);
        bool redraw = tui::take_resized() || since(last_draw) >= 0.25;
        if (key == 'q' || key == 'Q') {
            if (stopped) break;
            if (!quitting) {
                quitting = true;
                ctl.stop();
                logf("stopping (clean stop: engine, then Tor)");
            }
            redraw = true;
        } else if (key == 'l' || key == 'L') {
            show_log = !show_log;
            redraw = true;
        } else if ((key == 'r' || key == 'R') && stopped && !quitting) {
            rt.reset();
            history.clear();
            ctl.start(o, run);
            redraw = true;
        }
        if (redraw) {
            tui::View v = build_view(ctl, rt, gs, run.address);
            v.history = history;
            v.show_log = show_log;
            {
                std::lock_guard<std::mutex> lk(g_mu);
                v.log.assign(g_log.begin(), g_log.end());
            }
            v.keys = stopped ? "q quit   r restart   l log" : quitting ? "stopping...   (Ctrl+C again: leave at once)" : "q quit   l log";
            if (o.minutes > 0 && !stopped) v.keys += fmt("   (stops after %.1f min)", o.minutes);
            int cols, rows;
            term.size(cols, rows);
            term.frame(tui::render(v, cols, rows), rows);
            last_draw = Clock::now();
        }
    }
    ctl.stop();
    ctl.join();
    mon.stop();
    term.leave();
    const EngineStatus s = ctl.engine.status();
    const std::string reason = ctl.stop_text();
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_plain = true;   // from here on, lines go straight to the terminal
    }
    logf("SUMMARY: %.1f min, 1 min average %s, shares: %llu sent, %llu accepted, %llu rejected, %llu stale, GPU/CPU mismatches: %llu%s%s",
         since(t0) / 60, fmt_rate(rt.rate(60)).c_str(), (unsigned long long)s.submitted, (unsigned long long)s.accepted,
         (unsigned long long)s.rejected, (unsigned long long)(s.stale + s.dropped), (unsigned long long)s.mismatches,
         reason.empty() ? "" : "; stopped: ", reason.c_str());
    return reason.empty() ? 0 : 1;
}

int main(int argc, char** argv) {
    Options o;
    if (!parse_args(argc, argv, o)) return 2;
    if (o.mode == Mode::Help) {
        usage(stdout);
        return 0;
    }
    if (o.mode == Mode::Version) {
        printf("pearl-miner %s\n", VERSION);
        return 0;
    }
    // .env: only when asked for, or in a development build (no embedded Tor) for the old workflow.
    if (!o.env_file.empty()) load_dotenv(o.env_file);
    else if (!has_embedded_tor()) load_dotenv(".env");
    setup_ca_store();
    if (o.mode == Mode::Gpu) return show_gpu();

    // Settings: flags (this run only) > environment (PRL_ADDRESS, ...) > saved file.
    plinux::Config cfg;
    const std::string cfg_path = plinux::config_path();
    plinux::load_config(cfg_path, cfg);
    std::string socks = !o.socks.empty() ? o.socks : !env("PEARL_PROXY").empty() ? env("PEARL_PROXY") : cfg.socks;
    if (!socks.empty()) {
        const std::string bad = gui::validate_socks(socks);
        if (!bad.empty()) {
            fprintf(stderr, "pearl-miner: %s\n", bad.c_str());
            return 2;
        }
    }

    tui::install_signal_handlers();
    plinux::Session::remove_leftovers();

    if (o.mode == Mode::Selftest || o.mode == Mode::Selfcheck) {
        capture_stdio();
        const int rc = o.mode == Mode::Selftest ? selftest(o.selftest_dir) : selfcheck(o, socks);
        set_log_sink(nullptr);
        release_stdio();
        plinux::Session::remove();
        return rc;
    }

    // Mining.
    std::string address = !o.address.empty() ? o.address : !env("PRL_ADDRESS").empty() ? env("PRL_ADDRESS") : env("PEARL_ACCOUNT");
    const bool from_run = !address.empty();
    if (address.empty()) address = cfg.address;
    std::string worker = !o.worker.empty() ? o.worker : !env("PEARL_WORKER").empty() ? env("PEARL_WORKER") : cfg.worker;
    if (o.setup || address.empty()) {
        if (!isatty(0) || !isatty(1) || tcgetpgrp(0) != getpgrp()) {
            fprintf(stderr, "pearl-miner: no payout address: run pearl-miner once in a terminal to set it up, or pass --address\n");
            return 2;
        }
        if (from_run) cfg.address = address;   // offered as the default, saved only if confirmed
        if (!plinux::prompt_config(cfg)) return 2;
        const std::string err = plinux::save_config(cfg_path, cfg);
        if (!err.empty()) fprintf(stderr, "pearl-miner: %s (settings used for this run only)\n", err.c_str());
        else printf("Settings saved to %s\n", cfg_path.c_str());
        address = cfg.address;
        worker = cfg.worker;
        if (o.socks.empty() && env("PEARL_PROXY").empty()) socks = cfg.socks;
    }
    if (const std::string why = gui::validate_address(address); !why.empty()) {
        fprintf(stderr, "pearl-miner: payout address: %s\n", why.c_str());
        return 2;
    }
    if (const std::string why = gui::validate_worker(worker); !why.empty()) {
        fprintf(stderr, "pearl-miner: %s\n", why.c_str());
        return 2;
    }
    if (socks.empty() && !has_embedded_tor() && env("PEARL_TOR_BUNDLE").empty()) {
        fprintf(stderr, "pearl-miner: this build has no built-in Tor: use --socks IP:PORT (or PEARL_TOR_BUNDLE)\n");
        return 2;
    }

    g_gpu = query_gpu();
    if (!g_gpu.supported) {
        fprintf(stderr, "pearl-miner: %s\n", g_gpu.found ? ("unsupported GPU " + g_gpu.name + ": " + g_gpu.note).c_str() : g_gpu.error.c_str());
        return 2;
    }
    g_plain = o.plain || (!o.tui && !isatty(1));
    capture_stdio();
    set_log_sink(push_log);
    setup_hand_cubin();
    const int rc = mine(o, Run{address, worker.empty() ? "rig1" : worker, socks});
    set_log_sink(nullptr);
    release_stdio();
    plinux::Session::remove();
    return rc;
}
