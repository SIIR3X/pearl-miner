// Full-screen dashboard of the Linux miner (nvidia-smi / htop style). The program fills a View
// with already formatted values; render() lays it out for the current terminal size.
#pragma once
#include <deque>
#include <string>
#include <vector>

#include "term.h"

namespace tui {

struct Text {
    std::string s;
    Color c = Color::Default;
};

struct View {
    std::string title;                 // "Pearl Miner 1.0.0"
    std::string device;                // GPU name
    Text state;                        // "Mining", "Starting Tor", ...
    std::string uptime;
    std::string notice;                // red line under the header (why mining stopped), may be empty
    // Status rows: a coloured dot + text.
    Text tor, pool;
    std::string payout;
    // Hashrate.
    std::string rate_main;             // 10 s average
    bool rate_live = false;
    std::string rate_1m, rate_2s;
    std::vector<double> history;       // 10 s averages, oldest first (sparkline)
    // Shares.
    unsigned long long accepted = 0, rejected = 0, stale = 0, mismatches = 0;
    std::string latency, expect;
    std::string kernel;
    // GPU sensors, already formatted ("71 C", "317 / 320 W", ...); empty = not available.
    std::vector<std::string> gpu;
    std::string gpu_note;              // shown when no sensor is available
    // Log.
    bool show_log = true;
    std::vector<std::string> log;      // newest last
    std::string keys;                  // key help at the bottom
};

std::vector<std::string> render(const View& v, int cols, int rows);

}  // namespace tui
