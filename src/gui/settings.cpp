#include "settings.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../net/stratum.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shlobj.h>
#endif

namespace gui {

// ------------------------------------------------------------------ validation
namespace {

const char* const BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l";

uint32_t bech32_polymod(const std::vector<uint8_t>& v) {
    static const uint32_t G[5] = {0x3b6a57b2, 0x26508e6d, 0x1ea119fa, 0x3d4233dd, 0x2a1462b3};
    uint32_t c = 1;
    for (uint8_t x : v) {
        const uint32_t b = c >> 25;
        c = (c & 0x1ffffff) << 5 ^ x;
        for (int i = 0; i < 5; i++)
            if ((b >> i) & 1) c ^= G[i];
    }
    return c;
}

}  // namespace

bool is_pearl_address(const std::string& a) {
    if (a.size() < 14 || a.size() > 90 || a.rfind("prl1", 0) != 0) return false;
    const std::string hrp = "prl", data = a.substr(4);
    std::vector<uint8_t> v;
    for (char c : hrp) v.push_back((uint8_t)c >> 5);
    v.push_back(0);
    for (char c : hrp) v.push_back((uint8_t)c & 31);
    for (char c : data) {
        const char* p = c ? strchr(BECH32_CHARSET, c) : nullptr;
        if (!p) return false;   // also rejects upper case (mixed case is invalid anyway)
        v.push_back((uint8_t)(p - BECH32_CHARSET));
    }
    const uint32_t pm = bech32_polymod(v);
    return pm == 1 /*bech32*/ || pm == 0x2bc830a3 /*bech32m*/;
}

std::string validate_address(const std::string& a) {
    if (a.empty()) return "enter a payout address";
    if (a.rfind("prl1", 0) == 0 || a.rfind("PRL1", 0) == 0)
        return is_pearl_address(a) ? "" : "not a valid Pearl address (bad characters or checksum)";
    const std::string why = net::check_login(a);
    return why.empty() ? "" : why;
}

std::string validate_worker(const std::string& w) {
    if (w.empty()) return "";   // the default worker name is used
    if (w.size() > 32) return "worker name: at most 32 characters";
    for (char c : w)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.'))
            return "worker name: letters, digits, '-', '_' and '.' only";
    return "";
}

std::string validate_socks(const std::string& hp, std::string* host, int* port) {
    const size_t colon = hp.rfind(':');
    if (colon == std::string::npos) return "SOCKS address: use IP:port, for example 127.0.0.1:9050";
    const std::string h = hp.substr(0, colon), p = hp.substr(colon + 1);
    int parts = 0, val = -1;
    for (size_t i = 0; i <= h.size(); i++) {
        if (i == h.size() || h[i] == '.') {
            if (val < 0 || val > 255) return "SOCKS address: the host must be an IPv4 address";
            parts++;
            val = -1;
        } else if (h[i] >= '0' && h[i] <= '9') {
            val = (val < 0 ? 0 : val * 10) + (h[i] - '0');
            if (val > 255) return "SOCKS address: the host must be an IPv4 address";
        } else
            return "SOCKS address: the host must be an IPv4 address";
    }
    if (parts != 4) return "SOCKS address: the host must be an IPv4 address";
    if (h.compare(0, 4, "127.") != 0) return "SOCKS address: the Tor proxy must run on this PC (127.x.x.x)";
    if (p.empty() || p.size() > 5 || p.find_first_not_of("0123456789") != std::string::npos) return "SOCKS address: invalid port";
    const int pn = atoi(p.c_str());
    if (pn < 1 || pn > 65535) return "SOCKS address: invalid port";
    if (host) *host = h;
    if (port) *port = pn;
    return "";
}

// ------------------------------------------------------------------ storage
#ifdef _WIN32
namespace {

std::wstring widen(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w(n ? n - 1 : 0, L'\0');
    if (n) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    return w;
}
std::string narrow(const std::wstring& w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string s(n ? n - 1 : 0, '\0');
    if (n) WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, &s[0], n, nullptr, nullptr);
    return s;
}
const wchar_t* const SECTION = L"miner";

std::string read(const std::wstring& path, const wchar_t* key, const std::string& def) {
    wchar_t buf[512];
    GetPrivateProfileStringW(SECTION, key, widen(def).c_str(), buf, 512, path.c_str());
    return narrow(buf);
}
bool write(const std::wstring& path, const wchar_t* key, const std::string& value) {
    return WritePrivateProfileStringW(SECTION, key, widen(value).c_str(), path.c_str()) != 0;
}

}  // namespace

std::wstring settings_path() {
    wchar_t* p = nullptr;
    std::wstring dir;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_RoamingAppData, 0, nullptr, &p))) dir = std::wstring(p) + L"\\PearlMiner";
    CoTaskMemFree(p);
    if (dir.empty()) return L"";
    return dir + L"\\settings.ini";
}

Settings load_settings(const std::wstring& path) {
    Settings s;
    if (path.empty()) return s;
    s.address = read(path, L"address", s.address);
    s.worker = read(path, L"worker", s.worker);
    s.tor_mode = read(path, L"tor_mode", "embedded") == "socks" ? TorMode::LocalSocks : TorMode::Embedded;
    s.socks = read(path, L"socks", s.socks);
    s.start_on_launch = read(path, L"start_on_launch", "0") == "1";
    s.minimize_to_tray = read(path, L"minimize_to_tray", "0") == "1";
    return s;
}

bool save_settings(const std::wstring& path, const Settings& s) {
    if (path.empty()) return false;
    const std::wstring dir = path.substr(0, path.find_last_of(L'\\'));
    CreateDirectoryW(dir.c_str(), nullptr);
    bool ok = write(path, L"address", s.address);
    ok &= write(path, L"worker", s.worker);
    ok &= write(path, L"tor_mode", s.tor_mode == TorMode::LocalSocks ? "socks" : "embedded");
    ok &= write(path, L"socks", s.socks);
    ok &= write(path, L"start_on_launch", s.start_on_launch ? "1" : "0");
    ok &= write(path, L"minimize_to_tray", s.minimize_to_tray ? "1" : "0");
    return ok;
}
#endif

}  // namespace gui
