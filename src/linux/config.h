// Settings of the Linux miner, stored in $XDG_CONFIG_HOME/pearl-miner/config
// (default ~/.config/pearl-miner/config), mode 0600, plain "key=value" lines:
//
//   address=prl1...        payout: prl1 address, or a Kryptex account name
//   worker=rig1
//   socks=                 empty: built-in Tor; otherwise 127.x.x.x:port of a Tor you run
//
// Nothing else is written (no keys, no logs). Command-line flags apply to one run only and are
// never saved; --setup asks again and saves.
#pragma once
#include <string>

namespace plinux {

struct Config {
    std::string address;
    std::string worker = "rig1";
    std::string socks;
};

std::string config_dir();    // .../pearl-miner
std::string config_path();   // .../pearl-miner/config
// Missing file: defaults, returns false.
bool load_config(const std::string& path, Config& c);
// Writes atomically (temporary file + rename), directory 0700, file 0600. Empty string = ok.
std::string save_config(const std::string& path, const Config& c);
// Interactive setup on the terminal (stdin/stdout): asks for the payout address (validated, asked
// again until valid), the worker name and the Tor to use. Returns false on end of input.
bool prompt_config(Config& c);

}  // namespace plinux
