// Runs a private Tor instance that reaches the network ONLY through the given
// bridges (WebTunnel), and exposes its SOCKS5 port on loopback.
//
// The miner talks to this port and to nothing else, so if this process dies
// or cannot bootstrap, there is simply no route to the pool.
#pragma once
#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace net {

struct TorOptions {
    std::string tor_exe;               // path to tor / tor.exe
    std::string pt_exe;                // path to the pluggable transport client (lyrebird)
    std::string data_dir;              // writable directory for Tor state
    std::vector<std::string> bridges;  // "webtunnel [addr]:port FINGERPRINT url=... ver=..."
};

// Keeps the lines that look like usable WebTunnel bridges (non-empty url=).
std::vector<std::string> parse_bridges(const std::string& text);

class TorProcess {
   public:
    TorProcess() = default;
    ~TorProcess();
    TorProcess(const TorProcess&) = delete;
    TorProcess& operator=(const TorProcess&) = delete;

    // Writes a torrc and launches Tor. Throws std::runtime_error on failure.
    void start(const TorOptions& opt);
    // start(), then waits until Tor is fully connected. A start-up that makes no
    // bootstrap progress for `stall_seconds` (typically a bad bridge picked for the
    // first download, stuck at 55 %) is restarted with a different subset of the
    // bridges, up to `attempts` times; the last attempt waits longer (100 s) in case
    // every bridge is just slow. `cancelled` is polled; returning true aborts.
    // Throws std::runtime_error if Tor could not connect.
    void start_and_wait(const TorOptions& opt, const std::function<bool()>& cancelled, int attempts = 4,
                        int stall_seconds = 35);
    void stop();
    bool alive() const { return alive_; }
    int bootstrap_percent() const { return percent_; }  // 0..100
    int socks_port() const { return port_; }
    std::string last_message();

   private:
    void reader();
    void set_message(const std::string& s);
    std::atomic<bool> alive_{false};
    std::atomic<int> percent_{0};
    int port_ = 0;
    std::thread reader_;
    std::mutex mu_;
    std::string message_;
#ifdef _WIN32
    void* process_ = nullptr;  // HANDLE
    void* job_ = nullptr;      // HANDLE, kills Tor when this program exits
    void* pipe_ = nullptr;     // HANDLE, read end of Tor's stdout
#else
    int pid_ = -1;
    int pipe_ = -1;
#endif
};

}  // namespace net
