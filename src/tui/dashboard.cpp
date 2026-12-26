#include "dashboard.h"

#include <algorithm>
#include <cstdio>

namespace tui {

namespace {

const int LABEL = 12;   // width of the label column

std::string rule_char() { return Terminal::utf8() ? "\xe2\x94\x80" : "-"; }   // U+2500
std::string dot() { return Terminal::utf8() ? "\xe2\x97\x8f" : "*"; }          // U+25CF
std::string sep() { return Terminal::utf8() ? "  \xc2\xb7  " : "  |  "; }       // U+00B7

int visible(const std::string& s) {
    int w = 0;
    for (unsigned char c : s)
        if ((c & 0xc0) != 0x80) w++;
    return w;
}

std::string rule(int cols, const std::string& title = "") {
    std::string r;
    int w = 0;
    if (!title.empty()) {
        r = rule_char() + rule_char() + " " + title + " ";
        w = 4 + visible(title);
    }
    for (; w < cols; w++) r += rule_char();
    return r;
}

std::string spark(const std::vector<double>& h, int width, double& lo, double& hi) {
    std::vector<double> v(h.end() - std::min<size_t>(h.size(), (size_t)std::max(width, 0)), h.end());
    lo = 1e300, hi = 0;
    for (double x : v) {
        lo = std::min(lo, x);
        hi = std::max(hi, x);
    }
    static const char* UTF[8] = {"\xe2\x96\x81", "\xe2\x96\x82", "\xe2\x96\x83", "\xe2\x96\x84",
                                 "\xe2\x96\x85", "\xe2\x96\x86", "\xe2\x96\x87", "\xe2\x96\x88"};   // U+2581..U+2588
    static const char ASC[8] = {'_', '.', '-', '~', '=', '+', '*', '#'};
    // Scale: from a little below the minimum to the maximum, so that small variations show.
    const double base = lo - std::max((hi - lo) * 0.25, hi * 0.002);
    std::string s;
    for (double x : v) {
        int i = hi > base ? (int)((x - base) / (hi - base) * 7.999) : 7;
        i = std::clamp(i, 0, 7);
        if (Terminal::utf8()) s += UTF[i];
        else s += ASC[i];
    }
    return s;
}

}  // namespace

std::vector<std::string> render(const View& v, int cols, int rows) {
    std::vector<std::string> out;
    auto push = [&](const Line& l) { out.push_back(l.str()); };
    const int W = std::max(cols, 20);

    // Header: title and device on the left, state and uptime on the right.
    {
        Line right(W);
        right.add(dot() + " ", v.state.c).add(v.state.s, Color::Bold);
        if (!v.uptime.empty()) right.add("   up " + v.uptime, Color::Dim);
        Line l(W);
        l.add(" " + v.title, Color::Bold);
        if (!v.device.empty()) l.add(sep() + v.device, Color::Dim);
        const int room = W - 1 - right.width();
        if (l.width() + 2 > room) {   // narrow: state on its own line
            push(l);
            Line r2(W);
            r2.add(" ").add(dot() + " ", v.state.c).add(v.state.s, Color::Bold);
            if (!v.uptime.empty()) r2.add("   up " + v.uptime, Color::Dim);
            push(r2);
        } else {
            l.pad_to(room);
            out.push_back(l.str() + right.str());
        }
    }
    push(Line(W).add(rule(W), Color::Dim));
    if (!v.notice.empty()) push(Line(W).add("  " + v.notice, Color::Red));

    auto label = [&](const std::string& name) {
        Line l(W);
        l.add("  " + name, Color::Dim).pad_to(LABEL);
        return l;
    };
    {
        Line l = label("Tor");
        l.add(dot() + " ", v.tor.c).add(v.tor.s);
        push(l);
    }
    {
        Line l = label("Pool");
        l.add(dot() + " ", v.pool.c).add(v.pool.s);
        push(l);
    }
    {
        Line l = label("Payout");
        l.add("  " + v.payout);
        push(l);
    }
    out.emplace_back();

    {
        Line l = label("Hashrate");
        l.add(v.rate_main, v.rate_live ? Color::Bold : Color::Dim);
        l.add("  10 s avg", Color::Dim);
        l.add(sep()).add("1 min ", Color::Dim).add(v.rate_1m);
        l.add(sep()).add("2 s ", Color::Dim).add(v.rate_2s);
        push(l);
    }
    if (v.history.size() >= 2) {
        Line l = label("");
        double lo, hi;
        const int width = std::min(W - LABEL - 30, 90);
        const std::string s = spark(v.history, width, lo, hi);
        if (width >= 10) {
            l.add(s, Color::Cyan);
            char buf[96];
            snprintf(buf, sizeof buf, "  %.1f - %.1f TH/s", lo / 1e12, hi / 1e12);
            l.add(buf, Color::Dim);
            push(l);
        }
    }
    {
        Line l = label("Shares");
        l.add("accepted ", Color::Dim).add(std::to_string(v.accepted), v.accepted ? Color::Green : Color::Default);
        l.add("   rejected ", Color::Dim).add(std::to_string(v.rejected), v.rejected ? Color::Red : Color::Default);
        l.add("   stale ", Color::Dim).add(std::to_string(v.stale), v.stale ? Color::Yellow : Color::Default);
        l.add(sep()).add("last ", Color::Dim).add(v.latency);
        l.add(sep()).add(v.expect);
        push(l);
    }
    {
        Line l = label("Kernel");
        l.add(v.kernel);
        l.add(sep()).add("GPU/CPU mismatches ", Color::Dim).add(std::to_string(v.mismatches), v.mismatches ? Color::Red : Color::Default);
        push(l);
    }
    {
        Line l = label("GPU");
        if (v.gpu.empty()) l.add(v.gpu_note, Color::Dim);
        for (size_t i = 0; i < v.gpu.size(); i++) {
            if (i) l.add(sep());
            l.add(v.gpu[i]);
        }
        push(l);
    }

    // Log: everything that is left, minus the rule and the key line.
    const int left = rows - (int)out.size() - 1;
    if (v.show_log && left >= 2) {
        push(Line(W).add(rule(W, "Log"), Color::Dim));
        const int n = left - 1;
        const size_t first = v.log.size() > (size_t)n ? v.log.size() - (size_t)n : 0;
        for (size_t i = first; i < v.log.size(); i++) {
            const std::string& s = v.log[i];
            Color c = Color::Default;
            if (s.find("ERROR") != std::string::npos || s.find("STOP") != std::string::npos || s.find("REJECTED") != std::string::npos)
                c = Color::Red;
            else if (s.find("ACCEPTED") != std::string::npos) c = Color::Green;
            push(Line(W).add(" " + s, c));
        }
    } else if (left >= 1) {
        push(Line(W).add(rule(W), Color::Dim));
    }
    while ((int)out.size() < rows - 1) out.emplace_back();
    if ((int)out.size() > rows - 1) out.resize((size_t)std::max(rows - 1, 0));
    out.push_back(Line(W - 1).add(" " + v.keys, Color::Dim).str());
    return out;
}

}  // namespace tui
