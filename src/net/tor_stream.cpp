#include "tor_stream.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif
#include <openssl/err.h>
#include <openssl/ssl.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace net {

// Small portability layer: POSIX sockets on Linux, Winsock on Windows.
#ifdef _WIN32
typedef SOCKET sock_t;
static const int SEND_FLAGS = 0;
static void net_init() {
    static bool done = false;
    if (!done) {
        WSADATA w;
        WSAStartup(MAKEWORD(2, 2), &w);
        done = true;
    }
}
static void close_socket(long long fd) { closesocket((sock_t)fd); }
static std::string last_error() { return "socket error " + std::to_string(WSAGetLastError()); }
static void set_timeouts(sock_t fd, int seconds) {
    DWORD ms = (DWORD)seconds * 1000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const char*)&ms, sizeof ms);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, (const char*)&ms, sizeof ms);
}
static int poll_readable(sock_t fd, int timeout_ms) {
    WSAPOLLFD p{fd, POLLIN, 0};
    return WSAPoll(&p, 1, timeout_ms);
}
#else
typedef int sock_t;
static const int SEND_FLAGS = MSG_NOSIGNAL;
static void net_init() {}
static void close_socket(long long fd) { ::close((int)fd); }
static std::string last_error() { return strerror(errno); }
static void set_timeouts(sock_t fd, int seconds) {
    timeval tv{seconds, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
}
static int poll_readable(sock_t fd, int timeout_ms) {
    pollfd p{fd, POLLIN, 0};
    return ::poll(&p, 1, timeout_ms);
}
#endif

static std::runtime_error fail(const std::string& what) { return std::runtime_error(what); }

ProxyConfig parse_proxy(const std::string& s) {
    if (s.empty())
        throw fail("no SOCKS5 proxy configured: refusing to connect (set PEARL_PROXY=127.0.0.1:9050)");
    auto colon = s.rfind(':');
    if (colon == std::string::npos) throw fail("invalid proxy, expected ip:port: " + s);
    ProxyConfig p;
    p.host = s.substr(0, colon);
    p.port = atoi(s.c_str() + colon + 1);
    in_addr tmp;
    if (p.port <= 0 || p.port > 65535 || inet_pton(AF_INET, p.host.c_str(), &tmp) != 1)
        throw fail("invalid proxy, expected an IPv4 address and a port: " + s);
    // Loopback only: the proxy must be a Tor instance on this machine. A remote
    // "proxy" would be a direct connection to someone else.
    if ((ntohl(tmp.s_addr) >> 24) != 127)
        throw fail("proxy must be on this machine (127.x.x.x), refusing: " + s);
    return p;
}

TorStream::~TorStream() { close(); }

void TorStream::close() {
    if (ssl_) {
        SSL_shutdown(ssl_);
        SSL_free(ssl_);
        ssl_ = nullptr;
    }
    if (ctx_) {
        SSL_CTX_free(ctx_);
        ctx_ = nullptr;
    }
    if (fd_ >= 0) {
        close_socket(fd_);
        fd_ = -1;
    }
    pending_.clear();
}

static void send_exact(long long fd, const uint8_t* p, size_t n) {
    while (n) {
        long w = (long)::send((sock_t)fd, (const char*)p, (int)n, SEND_FLAGS);
        if (w <= 0) throw fail(std::string("proxy: cannot write: ") + last_error());
        p += w;
        n -= (size_t)w;
    }
}
static void recv_exact(long long fd, uint8_t* p, size_t n) {
    while (n) {
        long r = (long)::recv((sock_t)fd, (char*)p, (int)n, 0);
        if (r <= 0) throw fail("proxy: connection closed or timeout exceeded during the SOCKS5 negotiation");
        p += r;
        n -= (size_t)r;
    }
}

void TorStream::connect(const ProxyConfig& proxy, const std::string& host, int port, bool tls, int timeout_s) {
    close();
    if (proxy.host.empty() || proxy.port <= 0) throw fail("no SOCKS5 proxy configured: refusing to connect");
    {
        // Enforced here too, whatever the caller: the only socket we open goes to a loopback proxy.
        in_addr pa;
        if (inet_pton(AF_INET, proxy.host.c_str(), &pa) != 1 || (ntohl(pa.s_addr) >> 24) != 127)
            throw fail("proxy must be on this machine (127.x.x.x), refusing: " + proxy.host);
    }
    if (host.empty() || host.size() > 255) throw fail("invalid host name");

    // Only connect() of the program: to the proxy.
    net_init();
    sock_t sk = ::socket(AF_INET, SOCK_STREAM, 0);
#ifdef _WIN32
    if (sk == INVALID_SOCKET) throw fail("cannot create socket");
#endif
    fd_ = (long long)sk;
    if (fd_ < 0) throw fail("cannot create socket");
    set_timeouts(sk, timeout_s);
    int one = 1;
    setsockopt(sk, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof one);
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)proxy.port);
    inet_pton(AF_INET, proxy.host.c_str(), &sa.sin_addr);
    if (::connect(sk, (sockaddr*)&sa, sizeof sa) != 0) {
        std::string e = last_error();
        close();
        throw fail("SOCKS5 proxy unreachable (" + proxy.host + ":" + std::to_string(proxy.port) + "): " + e +
                   ". No direct connection is attempted.");
    }
    try {
        // SOCKS5 negotiation without authentication.
        const uint8_t hello[3] = {5, 1, 0};
        send_exact(fd_, hello, 3);
        uint8_t rep[4];
        recv_exact(fd_, rep, 2);
        if (rep[0] != 5 || rep[1] != 0) throw fail("proxy: SOCKS5 without authentication refused");
        // CONNECT with domain name (type 3): DNS resolution is done by the proxy.
        std::string req = {5, 1, 0, 3, (char)host.size()};
        req += host;
        req += (char)(port >> 8);
        req += (char)(port & 0xff);
        send_exact(fd_, (const uint8_t*)req.data(), req.size());
        recv_exact(fd_, rep, 4);
        if (rep[0] != 5) throw fail("proxy: invalid SOCKS5 response");
        if (rep[1] != 0) throw fail("proxy: connection to " + host + " refused (SOCKS5 code " + std::to_string(rep[1]) + ")");
        uint8_t skip[256 + 2];
        if (rep[3] == 1) recv_exact(fd_, skip, 4 + 2);
        else if (rep[3] == 4) recv_exact(fd_, skip, 16 + 2);
        else if (rep[3] == 3) {
            recv_exact(fd_, skip, 1);
            recv_exact(fd_, skip + 1, (size_t)skip[0] + 2);
        } else throw fail("proxy: unknown address type");

        if (tls) {
            ctx_ = SSL_CTX_new(TLS_client_method());
            if (!ctx_) throw fail("TLS: cannot create context");
            SSL_CTX_set_min_proto_version(ctx_, TLS1_2_VERSION);
            SSL_CTX_set_verify(ctx_, SSL_VERIFY_PEER, nullptr);
#ifdef _WIN32
            // OpenSSL has no default CA directory on Windows: use the system root store.
            if (SSL_CTX_load_verify_store(ctx_, "org.openssl.winstore://") != 1)
                throw fail("TLS: cannot open the Windows certificate store");
#else
            if (SSL_CTX_set_default_verify_paths(ctx_) != 1) throw fail("TLS: certificate authorities not found");
#endif
            ssl_ = SSL_new(ctx_);
            SSL_set_tlsext_host_name(ssl_, host.c_str());
            SSL_set1_host(ssl_, host.c_str());
            SSL_set_fd(ssl_, (int)fd_);
            if (SSL_connect(ssl_) != 1) {
                long v = SSL_get_verify_result(ssl_);
                std::string why = v != X509_V_OK ? X509_verify_cert_error_string(v) : "negotiation failed";
                throw fail("TLS: " + why);
            }
        }
    } catch (...) {
        close();
        throw;
    }
}

void TorStream::write_all(const std::string& data) {
    if (fd_ < 0) throw fail("connection closed");
    size_t off = 0;
    while (off < data.size()) {
        long w = ssl_ ? SSL_write(ssl_, data.data() + off, (int)(data.size() - off))
                      : (long)::send((sock_t)fd_, data.data() + off, (int)(data.size() - off), SEND_FLAGS);
        if (w <= 0) throw fail("cannot write: connection lost");
        off += (size_t)w;
    }
}

long TorStream::raw_read(char* buf, size_t len, int timeout_ms) {
    if (!(ssl_ && SSL_pending(ssl_) > 0)) {
        int r = poll_readable((sock_t)fd_, timeout_ms);
        if (r == 0) return 0;
        if (r < 0) throw fail("poll: error");
    }
    long n = ssl_ ? SSL_read(ssl_, buf, (int)len) : (long)::recv((sock_t)fd_, buf, (int)len, 0);
    if (n <= 0) {
        if (ssl_ && SSL_get_error(ssl_, (int)n) == SSL_ERROR_WANT_READ) return 0;
        throw fail("connection closed by the server");
    }
    return n;
}

bool TorStream::read_line(std::string& line, int timeout_ms) {
    if (fd_ < 0) throw fail("connection closed");
    for (;;) {
        auto nl = pending_.find('\n');
        if (nl != std::string::npos) {
            line = pending_.substr(0, nl);
            pending_.erase(0, nl + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            return true;
        }
        if (pending_.size() > (64u << 20)) throw fail("line too long");
        char buf[16384];
        long n;
        try {
            n = raw_read(buf, sizeof buf, timeout_ms);
        } catch (const std::exception&) {
            // Close: returns the last line, even without a final newline.
            if (pending_.empty()) throw;
            line.swap(pending_);
            pending_.clear();
            return true;
        }
        if (n == 0) return false;
        pending_.append(buf, (size_t)n);
    }
}

}  // namespace net
