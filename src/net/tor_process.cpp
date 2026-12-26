#include "tor_process.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

#include <algorithm>
#include <chrono>
#include <cstring>
#include <random>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace net {

std::vector<std::string> parse_bridges(const std::string& text) {
    std::vector<std::string> out;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        size_t start = line.find_first_not_of(" \t");
        if (start == std::string::npos) continue;
        line = line.substr(start);
        if (line.rfind("Bridge ", 0) == 0) line = line.substr(7);
        if (line.rfind("webtunnel ", 0) != 0) continue;
        size_t url = line.find(" url=https://");
        if (url == std::string::npos) continue;  // no url: unusable
        // Only plain printable characters: the line goes into a torrc.
        bool clean = true;
        for (char c : line) clean = clean && c >= 0x20 && c < 0x7f && c != '"';
        if (clean) out.push_back(line);
    }
    return out;
}

// Asks the OS for a free loopback port.
static int free_loopback_port() {
#ifdef _WIN32
    WSADATA w;
    WSAStartup(MAKEWORD(2, 2), &w);
    SOCKET s = socket(AF_INET, SOCK_STREAM, 0);
    if (s == INVALID_SOCKET) throw std::runtime_error("cannot create socket");
#else
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) throw std::runtime_error("cannot create socket");
#endif
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof sa;
    int port = 0;
    if (bind(s, (sockaddr*)&sa, sizeof sa) == 0 && getsockname(s, (sockaddr*)&sa, &len) == 0) port = ntohs(sa.sin_port);
#ifdef _WIN32
    closesocket(s);
#else
    close(s);
#endif
    if (!port) throw std::runtime_error("no free loopback port");
    return port;
}

// Tor reads quoted strings with C escapes: use forward slashes everywhere.
static std::string torrc_path(std::string p) {
    for (char& c : p)
        if (c == '\\') c = '/';
    return "\"" + p + "\"";
}

static std::string dir_name(const std::string& p) {
    size_t i = p.find_last_of("/\\");
    return i == std::string::npos ? "." : p.substr(0, i);
}
static std::string base_name(const std::string& p) {
    size_t i = p.find_last_of("/\\");
    return i == std::string::npos ? p : p.substr(i + 1);
}

static std::string write_torrc(const TorOptions& opt, int port) {
    if (opt.bridges.empty()) throw std::runtime_error("no usable WebTunnel bridge: refusing to start Tor");
    const std::string path = opt.data_dir + "/torrc";
    std::ofstream f(path, std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << "SocksPort 127.0.0.1:" << port << "\n"
      << "DataDirectory " << torrc_path(opt.data_dir) << "\n"
      << "ClientOnly 1\n"
      // Bridges only: Tor never contacts a public relay or directory directly.
      << "UseBridges 1\n"
      // Tor does not accept quotes or spaces in this path, so Tor is started
      // in the plugin's directory and the plugin is named relative to it.
      << "ClientTransportPlugin webtunnel exec ./" << base_name(opt.pt_exe) << "\n"
      << "Log notice stdout\n";
    for (const std::string& b : opt.bridges) f << "Bridge " << b << "\n";
    return path;
}

void TorProcess::set_message(const std::string& s) {
    std::lock_guard<std::mutex> lk(mu_);
    message_ = s;
}
std::string TorProcess::last_message() {
    std::lock_guard<std::mutex> lk(mu_);
    return message_;
}

TorProcess::~TorProcess() { stop(); }

// Bridges for start-up attempt `a`: all of them first; after a stall, alternate halves
// of a shuffled order, so a restart does not pick the same stuck bridge again.
static std::vector<std::string> bridge_subset(const std::vector<std::string>& all, int a, std::vector<std::string>& order) {
    if (a == 0 || all.size() < 2) return all;
    if (a % 2 == 1) {   // new shuffle every two restarts
        order = all;
        std::shuffle(order.begin(), order.end(), std::mt19937(std::random_device{}()));
    }
    const size_t half = (order.size() + 1) / 2;
    if (a % 2 == 1) return std::vector<std::string>(order.begin(), order.begin() + half);
    return std::vector<std::string>(order.begin() + half, order.end());
}

void TorProcess::start_and_wait(const TorOptions& opt, const std::function<bool()>& cancelled, int attempts, int stall_seconds) {
    std::string why = "Tor could not connect through the bridges";
    std::vector<std::string> order;
    for (int a = 0; a < attempts; a++) {
        TorOptions o = opt;
        o.bridges = bridge_subset(opt.bridges, a, order);
        const int stall = a == attempts - 1 ? std::max(stall_seconds, 100) : stall_seconds;
        start(o);
        int last = -1;
        auto progress_at = std::chrono::steady_clock::now();
        for (;;) {
            if (cancelled && cancelled()) {
                stop();
                throw std::runtime_error("");
            }
            const int p = bootstrap_percent();
            if (p >= 100) return;
            if (!alive()) {
                why = "Tor exited: " + last_message();
                break;
            }
            const auto now = std::chrono::steady_clock::now();
            if (p != last) {
                last = p;
                progress_at = now;
            } else if (std::chrono::duration<double>(now - progress_at).count() > stall) {
                why = "Tor could not connect through the bridges (stalled at " + std::to_string(p) + "%)";
                set_message("stalled at " + std::to_string(p) + "% for " + std::to_string(stall) + " s, restarting with other bridges");
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        stop();
    }
    throw std::runtime_error(why);
}

static void handle_line(const std::string& line, std::atomic<int>& percent, std::string& message) {
    size_t b = line.find("Bootstrapped ");
    if (b != std::string::npos) {
        percent = atoi(line.c_str() + b + 13);
        message = line.substr(b);
    } else if (line.find("[err]") != std::string::npos && line.find("Managed proxy") == std::string::npos) {
        message = line.substr(line.find("[err]"));
    }
}

#ifdef _WIN32

static std::wstring widen(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w(n ? n - 1 : 0, L'\0');
    if (n) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    return w;
}

void TorProcess::start(const TorOptions& opt) {
    stop();
    port_ = free_loopback_port();
    const std::string torrc = write_torrc(opt, port_);

    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) throw std::runtime_error("cannot create pipe");
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);

    // The job object kills Tor (and its transport plugin) if this program exits for any reason.
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION lim{};
    lim.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(job, JobObjectExtendedLimitInformation, &lim, sizeof lim);

    std::wstring cmd = L"\"" + widen(opt.tor_exe) + L"\" -f \"" + widen(torrc) + L"\" --defaults-torrc \"" + widen(torrc) + L".none\" --ignore-missing-torrc";
    STARTUPINFOW si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr;
    si.hStdError = wr;
    PROCESS_INFORMATION pi{};
    const std::wstring cwd = widen(dir_name(opt.pt_exe));
    BOOL ok = CreateProcessW(nullptr, &cmd[0], nullptr, nullptr, TRUE, CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr, cwd.c_str(), &si, &pi);
    CloseHandle(wr);
    if (!ok) {
        CloseHandle(rd);
        CloseHandle(job);
        throw std::runtime_error("cannot start Tor (error " + std::to_string(GetLastError()) + ")");
    }
    AssignProcessToJobObject(job, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    process_ = pi.hProcess;
    job_ = job;
    pipe_ = rd;
    percent_ = 0;
    alive_ = true;
    reader_ = std::thread(&TorProcess::reader, this);
}

void TorProcess::reader() {
    std::string buf;
    char tmp[4096];
    DWORD n = 0;
    while (ReadFile((HANDLE)pipe_, tmp, sizeof tmp, &n, nullptr) && n > 0) {
        buf.append(tmp, n);
        size_t nl;
        while ((nl = buf.find('\n')) != std::string::npos) {
            std::string msg;
            handle_line(buf.substr(0, nl), percent_, msg);
            if (!msg.empty()) set_message(msg);
            buf.erase(0, nl + 1);
        }
    }
    alive_ = false;
    percent_ = 0;
}

void TorProcess::stop() {
    if (job_) {
        TerminateJobObject((HANDLE)job_, 0);
        CloseHandle((HANDLE)job_);
        job_ = nullptr;
    }
    if (reader_.joinable()) reader_.join();
    if (process_) {
        CloseHandle((HANDLE)process_);
        process_ = nullptr;
    }
    if (pipe_) {
        CloseHandle((HANDLE)pipe_);
        pipe_ = nullptr;
    }
    alive_ = false;
    percent_ = 0;
}

#else  // POSIX

void TorProcess::start(const TorOptions& opt) {
    stop();
    port_ = free_loopback_port();
    const std::string torrc = write_torrc(opt, port_);
    const std::string none = torrc + ".none";
    // Everything the child needs is built before fork(): after fork() in a threaded program the child
    // may only call async-signal-safe functions (no malloc, no setenv).
    // The official Linux bundle ships its libraries next to the binary.
    const std::string libdir = opt.tor_exe.substr(0, opt.tor_exe.rfind('/'));
    const std::string cwd = dir_name(opt.pt_exe);
    std::vector<std::string> envs;
    for (char** e = environ; *e; e++)
        if (strncmp(*e, "LD_LIBRARY_PATH=", 16) != 0) envs.push_back(*e);
    envs.push_back("LD_LIBRARY_PATH=" + libdir);
    std::vector<char*> envp;
    for (auto& e : envs) envp.push_back(&e[0]);
    envp.push_back(nullptr);
    const char* argv[] = {opt.tor_exe.c_str(), "-f", torrc.c_str(), "--defaults-torrc", none.c_str(), "--ignore-missing-torrc", nullptr};
    int fds[2];
    // Close-on-exec: other programs started by this one must not inherit Tor's pipe (dup2 below
    // clears the flag on the child's stdout/stderr).
    if (pipe2(fds, O_CLOEXEC) != 0) throw std::runtime_error("cannot create pipe");
    pid_t pid = fork();
    if (pid < 0) {
        close(fds[0]);
        close(fds[1]);
        throw std::runtime_error("cannot fork");
    }
    if (pid == 0) {
        prctl(PR_SET_PDEATHSIG, SIGTERM);  // Tor dies with this program
        dup2(fds[1], 1);
        dup2(fds[1], 2);
        if (chdir(cwd.c_str()) != 0) _exit(126);
        execve(argv[0], (char* const*)argv, envp.data());
        _exit(127);
    }
    close(fds[1]);
    pid_ = pid;
    pipe_ = fds[0];
    percent_ = 0;
    alive_ = true;
    reader_ = std::thread(&TorProcess::reader, this);
}

void TorProcess::reader() {
    std::string buf;
    char tmp[4096];
    ssize_t n;
    while ((n = read(pipe_, tmp, sizeof tmp)) > 0) {
        buf.append(tmp, (size_t)n);
        size_t nl;
        while ((nl = buf.find('\n')) != std::string::npos) {
            std::string msg;
            handle_line(buf.substr(0, nl), percent_, msg);
            if (!msg.empty()) set_message(msg);
            buf.erase(0, nl + 1);
        }
    }
    alive_ = false;
    percent_ = 0;
}

void TorProcess::stop() {
    if (pid_ > 0) {
        kill(pid_, SIGTERM);
        int st;
        waitpid(pid_, &st, 0);
        pid_ = -1;
    }
    if (reader_.joinable()) reader_.join();
    if (pipe_ >= 0) {
        close(pipe_);
        pipe_ = -1;
    }
    alive_ = false;
    percent_ = 0;
}

#endif

}  // namespace net
