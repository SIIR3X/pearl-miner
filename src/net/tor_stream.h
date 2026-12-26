// Outbound connection, ALWAYS through a SOCKS5 proxy (Tor).
//
// Project security rule: no traffic to a pool leaves directly.
// This class therefore has no direct connection path: the only connect()
// call of the program targets the proxy, and the pool name is resolved by
// the proxy (SOCKS5, "domain name" address type), never locally.
// If the proxy is absent, unreachable or refuses, the error propagates: there
// is no fallback.
#pragma once
#include <string>

typedef struct ssl_st SSL;
typedef struct ssl_ctx_st SSL_CTX;

namespace net {

struct ProxyConfig {
    std::string host;  // literal IP address of the proxy, for example 127.0.0.1
    int port = 0;
};

// Reads "ip:port". Throws std::runtime_error if the string is empty or invalid.
ProxyConfig parse_proxy(const std::string& s);

class TorStream {
   public:
    TorStream() = default;
    ~TorStream();
    TorStream(const TorStream&) = delete;
    TorStream& operator=(const TorStream&) = delete;

    // Opens proxy -> host:port, then TLS if `tls` (certificate and name verified).
    // Throws std::runtime_error on failure.
    void connect(const ProxyConfig& proxy, const std::string& host, int port, bool tls, int timeout_s = 60);
    void write_all(const std::string& data);
    // Reads a line terminated by '\n' (removed). Returns false if nothing
    // arrived before `timeout_ms`. Throws std::runtime_error if the connection drops.
    bool read_line(std::string& line, int timeout_ms);
    void close();
    bool is_open() const { return fd_ >= 0; }

   private:
    long raw_read(char* buf, size_t len, int timeout_ms);  // 0 = timeout elapsed
    long long fd_ = -1;  // socket handle (int on POSIX, SOCKET on Windows)
    SSL_CTX* ctx_ = nullptr;
    SSL* ssl_ = nullptr;
    std::string pending_;
};

}  // namespace net
