// Settings of the Windows interface and their validation.
//
// Stored in %APPDATA%\PearlMiner\settings.ini (plain INI, UTF-8 values). Only
// what is listed here is stored: no keys, no logs, no history.
#pragma once
#include <string>

namespace gui {

enum class TorMode { Embedded = 0, LocalSocks = 1 };

struct Settings {
    std::string address;                     // payout: prl1... address, or a Kryptex account
    std::string worker = "rig1";
    TorMode tor_mode = TorMode::Embedded;
    std::string socks = "127.0.0.1:9050";    // LocalSocks: Tor SOCKS5 port on this PC (127.x.x.x only), literal IP
    bool start_on_launch = false;
    bool minimize_to_tray = false;
};

// Validation: empty string = valid, otherwise a short message for the user.
// A "prl1..." address must be a well-formed bech32/bech32m string with the
// "prl" prefix (checksum verified). Anything else is accepted as a pool
// account name if net::check_login accepts it.
std::string validate_address(const std::string& address);
bool is_pearl_address(const std::string& address);   // prl1... with a valid checksum
std::string validate_worker(const std::string& worker);
// "a.b.c.d:port" (IPv4 literal; the SOCKS client takes literal addresses only).
std::string validate_socks(const std::string& hostport, std::string* host = nullptr, int* port = nullptr);

#ifdef _WIN32
std::wstring settings_path();                       // %APPDATA%\PearlMiner\settings.ini
Settings load_settings(const std::wstring& path);
bool save_settings(const std::wstring& path, const Settings& s);
#endif

}  // namespace gui
