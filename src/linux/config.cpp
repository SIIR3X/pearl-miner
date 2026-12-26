#include "config.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>

#include "../gui/settings.h"
#include "../net/stratum.h"

namespace plinux {

std::string config_dir() {
    const char* x = getenv("XDG_CONFIG_HOME");
    std::string base;
    if (x && x[0] == '/') base = x;
    else if (const char* h = getenv("HOME")) base = std::string(h) + "/.config";
    else base = ".config";
    return base + "/pearl-miner";
}

std::string config_path() { return config_dir() + "/config"; }

static std::string trim(std::string s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
    size_t i = s.find_first_not_of(" \t");
    return i == std::string::npos ? "" : s.substr(i);
}

bool load_config(const std::string& path, Config& c) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    while (std::getline(f, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = trim(line.substr(0, eq)), v = trim(line.substr(eq + 1));
        if (k == "address") c.address = v;
        else if (k == "worker") c.worker = v.empty() ? "rig1" : v;
        else if (k == "socks") c.socks = v;
    }
    return true;
}

std::string save_config(const std::string& path, const Config& c) {
    const std::string dir = path.substr(0, path.rfind('/'));
    // Parent (~/.config) with default permissions, our own directory private.
    const std::string parent = dir.substr(0, dir.rfind('/'));
    if (!parent.empty()) mkdir(parent.c_str(), 0755);
    if (mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) return "cannot create " + dir + ": " + strerror(errno);
    const std::string tmp = path + ".tmp";
    unlink(tmp.c_str());
    const int fd = open(tmp.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return "cannot write " + tmp + ": " + strerror(errno);
    const std::string body = "# Pearl miner settings (see pearl-miner --help)\naddress=" + c.address + "\nworker=" + c.worker +
                             "\nsocks=" + c.socks + "\n";
    const bool ok = write(fd, body.data(), body.size()) == (ssize_t)body.size() && fsync(fd) == 0;
    close(fd);
    if (!ok || rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
        return "cannot write " + path;
    }
    chmod(path.c_str(), 0600);
    return "";
}

static bool ask(const std::string& question, std::string& answer) {
    std::cout << question << std::flush;
    if (!std::getline(std::cin, answer)) return false;
    answer = trim(answer);
    return true;
}

bool prompt_config(Config& c) {
    std::cout << "\nPearl miner setup. The settings are saved in " << config_path() << " (readable by you only).\n\n";
    std::cout << "Payout: a Pearl address (prl1...) or a Kryptex account name.\n";
    for (;;) {
        std::string a;
        const std::string cur = c.address.empty() ? "" : " [" + net::mask_login(c.address) + "]";
        if (!ask("  payout address" + cur + ": ", a)) return false;
        if (a.empty() && !c.address.empty()) a = c.address;
        const std::string why = gui::validate_address(a);
        if (why.empty()) {
            c.address = a;
            if (!gui::is_pearl_address(a)) std::cout << "  (not a prl1 address: used as a Kryptex account name)\n";
            break;
        }
        std::cout << "  " << why << "\n";
    }
    for (;;) {
        std::string w;
        if (!ask("  worker name [" + (c.worker.empty() ? std::string("rig1") : c.worker) + "]: ", w)) return false;
        if (w.empty()) w = c.worker.empty() ? "rig1" : c.worker;
        const std::string why = gui::validate_worker(w);
        if (why.empty()) {
            c.worker = w;
            break;
        }
        std::cout << "  " << why << "\n";
    }
    std::cout << "\nTor: the built-in Tor (WebTunnel bridges) is used by default. To use a Tor you already run,\n"
                 "enter its SOCKS port on this machine (for example 127.0.0.1:9050), or press Enter for the built-in one.\n";
    for (;;) {
        std::string s;
        if (!ask("  Tor SOCKS proxy [" + (c.socks.empty() ? std::string("built-in") : c.socks) + "]: ", s)) return false;
        if (s.empty()) break;
        if (s == "built-in" || s == "builtin" || s == "-") {
            c.socks.clear();
            break;
        }
        const std::string why = gui::validate_socks(s);
        if (why.empty()) {
            c.socks = s;
            break;
        }
        std::cout << "  " << why << "\n";
    }
    std::cout << "\n";
    return true;
}

}  // namespace plinux
