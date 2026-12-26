// Offline tests: protocol messages, gzip, refusal without a proxy.
#include <cstdio>
#include <fstream>

#include "../src/core/gzip.h"
#include "../src/net/stratum.h"
#include "../src/net/tor_stream.h"

static int g_fail = 0;
static void expect(bool ok, const char* what) {
    if (!ok) { printf("  FAILED: %s\n", what); g_fail++; }
}

int main(int argc, char** argv) {
    using namespace net;
    // Examples from the Kryptex specification.
    std::string hdr(152, 'a'), tgt = std::string(8, '0') + std::string(56, 'f');
    Message n = parse_line(R"({"id":null,"method":"mining.notify","params":{"header":")" + hdr + R"(","height":100000,"job_id":"1234abcd_2097152","target":")" + tgt + R"(","cert_version":3}})");
    expect(n.kind == Message::Notify && n.job.job_id == "1234abcd_2097152" && n.job.cert_version == 3 && n.job.height == 100000, "notify");
    expect(n.job.header[0] == 0xaa && n.job.target.w[3] == 0x00000000ffffffffull && n.job.target.w[0] == ~0ull, "notify: big-endian target");
    Message a = parse_line(R"({"id":1,"result":true,"error":null,"type":"v2"})");
    expect(a.kind == Message::Result && a.id == 1 && a.ok && a.type == "v2" && a.error.empty(), "authentication response");
    Message r = parse_line(R"({"id":7,"result":null,"error":{"code":23,"msg":"low difficulty"}})");
    expect(r.kind == Message::Result && r.id == 7 && !r.ok && r.error.find("low difficulty") != std::string::npos, "rejection");
    expect(parse_line(R"({"foo":1})").kind == Message::Other, "unknown message ignored");
    bool threw = false;
    try { parse_line("not json"); } catch (const std::exception&) { threw = true; }
    expect(threw, "invalid JSON rejected");
    threw = false;
    try { parse_line(R"({"method":"mining.notify","params":{"header":"00","target":"00","job_id":"x"}})"); } catch (const std::exception&) { threw = true; }
    expect(threw, "malformed job rejected");
    std::string au = authorize_line(1, "prl1xyz", "rig1", "pearl-miner/0.1", "d=2097152", "NVIDIA RTX 4080 SUPER");
    expect(au.find(R"("wallet":"prl1xyz/rig1")") != std::string::npos && au.find(R"("type":"v2")") != std::string::npos && au.back() == '\n', "authorize");
    std::string su = submit_line(2, "1234abcd_2097152", "QUJD");
    expect(su.find(R"("plain_proof":"QUJD")") != std::string::npos && su.find(R"("job_id":"1234abcd_2097152")") != std::string::npos, "submit");

    // Logins: a Pearl address or a pool account.
    expect(check_login("prl1" + std::string(58, 'q')).empty(), "Pearl address accepted");   // synthetic, length of a real one
    expect(check_login("someone@example.org").empty() && check_login("some_user").empty(), "pool account accepted");
    expect(!check_login("").empty() && !check_login("prl1short").empty() && !check_login("a b@example.org").empty() &&
               !check_login("user/worker").empty(), "bad logins refused");
    expect(mask_login("someone@example.org") == "some....org", "login masked");
    expect(authorize_line(1, "someone@example.org", "rig1", "a", "p", "d").find(R"("wallet":"someone@example.org/rig1")") != std::string::npos, "authorize with an account");

    // Known CRC32, and gzip file read back by the system tool (see CMake).
    expect(pearl::crc32((const uint8_t*)"123456789", 9) == 0xCBF43926u, "crc32");
    if (argc > 1) {
        std::vector<uint8_t> data(200000);
        for (size_t i = 0; i < data.size(); i++) data[i] = (uint8_t)(i * 31 + i / 7);
        auto gz = pearl::gzip_stored(data);
        std::ofstream(std::string(argv[1]) + ".gz", std::ios::binary).write((const char*)gz.data(), gz.size());
        std::ofstream(std::string(argv[1]) + ".ref", std::ios::binary).write((const char*)data.data(), data.size());
    }

    // Safety: without a proxy, or with an unreachable proxy, no connection.
    threw = false;
    try { parse_proxy(""); } catch (const std::exception&) { threw = true; }
    expect(threw, "empty proxy rejected");
    threw = false;
    try { parse_proxy("example.com:9050"); } catch (const std::exception&) { threw = true; }
    expect(threw, "non-IPv4 proxy rejected");
    threw = false;
    try { parse_proxy("203.0.113.10:9050"); } catch (const std::exception&) { threw = true; }
    expect(threw, "non-loopback proxy refused");
    threw = false;
    try { TorStream s; s.connect(ProxyConfig{}, "example.invalid", 443, true, 3); } catch (const std::exception&) { threw = true; }
    expect(threw, "connection without proxy refused");
    threw = false;
    std::string msg;
    try { TorStream s; s.connect(parse_proxy("127.0.0.1:1"), "example.invalid", 443, true, 3); } catch (const std::exception& e) { threw = true; msg = e.what(); }
    expect(threw && msg.find("unreachable") != std::string::npos, "unreachable proxy: error, no fallback");

    printf(g_fail ? "NET TEST: %d FAILURE(S)\n" : "NET TEST: ok\n", g_fail);
    return g_fail != 0;
}
