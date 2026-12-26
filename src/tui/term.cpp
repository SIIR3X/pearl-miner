#include "term.h"

#include <poll.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>

namespace tui {

// ------------------------------------------------------------------ state shared with signal handlers
static volatile sig_atomic_t g_quit = 0, g_resized = 0, g_active = 0;
static int g_out = -1;
static struct termios g_saved;
static volatile sig_atomic_t g_have_saved = 0;

// Leave the synchronized update, reset colours, wrap on, cursor on, main screen.
static const char RESTORE[] = "\x1b[?2026l\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l";

static void write_all(int fd, const char* p, size_t n) {
    while (n) {
        const ssize_t w = write(fd, p, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return;
        p += w;
        n -= (size_t)w;
    }
}

// Async-signal-safe: only write() and tcsetattr().
static void restore_now() {
    if (!g_active) return;
    g_active = 0;
    if (g_out >= 0) write_all(g_out, RESTORE, sizeof RESTORE - 1);
    if (g_have_saved) tcsetattr(0, TCSANOW, &g_saved);
}

static void on_quit(int sig) {
    if (g_quit && sig == SIGINT) {   // second Ctrl+C: leave now
        restore_now();
        _exit(130);
    }
    g_quit = 1;
}
static void on_winch(int) { g_resized = 1; }
static void on_fatal(int sig) {
    restore_now();
    signal(sig, SIG_DFL);
    raise(sig);
}

void install_signal_handlers() {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sigemptyset(&sa.sa_mask);
    sa.sa_handler = on_quit;   // no SA_RESTART: poll() and sleeps return early
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGHUP, &sa, nullptr);
    sa.sa_handler = on_winch;
    sigaction(SIGWINCH, &sa, nullptr);
    sa.sa_handler = on_fatal;
    for (int s : {SIGSEGV, SIGABRT, SIGBUS, SIGFPE, SIGILL}) sigaction(s, &sa, nullptr);
    signal(SIGPIPE, SIG_IGN);
}
bool quit_requested() { return g_quit != 0; }
void clear_quit() { g_quit = 0; }
bool take_resized() {
    const bool r = g_resized != 0;
    g_resized = 0;
    return r;
}

// ------------------------------------------------------------------ capabilities
bool Terminal::utf8() {
    static const int v = [] {
        for (const char* k : {"LC_ALL", "LC_CTYPE", "LANG"}) {
            const char* e = getenv(k);
            if (e && *e) {
                std::string s = e;
                for (auto& c : s) c = (char)toupper((unsigned char)c);
                return s.find("UTF-8") != std::string::npos || s.find("UTF8") != std::string::npos ? 1 : 0;
            }
        }
        return 0;
    }();
    return v != 0;
}
bool Terminal::color() {
    static const int v = [] {
        if (getenv("NO_COLOR") && *getenv("NO_COLOR")) return 0;
        const char* t = getenv("TERM");
        return t && strcmp(t, "dumb") == 0 ? 0 : 1;
    }();
    return v != 0;
}

// ------------------------------------------------------------------ Line
static const char* sgr(Color c) {
    switch (c) {
        case Color::Dim: return "\x1b[2m";
        case Color::Bold: return "\x1b[1m";
        case Color::Green: return "\x1b[32m";
        case Color::Yellow: return "\x1b[33m";
        case Color::Red: return "\x1b[31m";
        case Color::Cyan: return "\x1b[36m";
        case Color::Blue: return "\x1b[34m";
        default: return nullptr;
    }
}

Line& Line::add(const std::string& text, Color c) {
    if (width_ >= max_ || text.empty()) return *this;
    const char* code = Terminal::color() ? sgr(c) : nullptr;
    if (code) s_ += code;
    for (size_t i = 0; i < text.size() && width_ < max_;) {
        const unsigned char b = (unsigned char)text[i];
        size_t len = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 1;
        if (i + len > text.size()) break;
        if (b < 0x20) {   // control characters (from log lines) are shown as spaces
            s_ += ' ';
            i++;
        } else {
            s_.append(text, i, len);
            i += len;
        }
        width_++;
    }
    if (code) s_ += "\x1b[0m";
    return *this;
}

Line& Line::pad_to(int col) {
    if (col > max_) col = max_;
    if (width_ < col) {
        s_.append((size_t)(col - width_), ' ');
        width_ = col;
    }
    return *this;
}

// ------------------------------------------------------------------ Terminal
bool Terminal::enter(int out_fd) {
    if (out_fd < 0 || !isatty(out_fd)) return false;
    out_ = g_out = out_fd;
    // Keyboard input only when this process group owns the terminal: changing the terminal mode
    // from a background group (e.g. under timeout(1)) would stop the process with SIGTTOU. Without
    // it the dashboard still draws; Ctrl+C / SIGTERM still stop cleanly.
    if (isatty(0) && tcgetpgrp(0) == getpgrp() && tcgetattr(0, &g_saved) == 0) {
        g_have_saved = 1;
        struct termios raw = g_saved;
        raw.c_lflag &= ~(tcflag_t)(ICANON | ECHO);   // ISIG stays: Ctrl+C still sends SIGINT
        raw.c_cc[VMIN] = 0;
        raw.c_cc[VTIME] = 0;
        tcsetattr(0, TCSANOW, &raw);
    }
    // Alternate screen, cursor hidden, no auto-wrap, cleared once.
    static const char ENTER[] = "\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[H\x1b[2J";
    write_all(out_, ENTER, sizeof ENTER - 1);
    g_active = 1;
    active_ = true;
    static bool registered = false;
    if (!registered) {
        atexit(restore_now);
        registered = true;
    }
    return true;
}

void Terminal::leave() {
    if (!active_) return;
    restore_now();
    active_ = false;
}

void Terminal::size(int& cols, int& rows) const {
    struct winsize ws;
    if (ioctl(out_, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) {
        cols = ws.ws_col;
        rows = ws.ws_row;
    } else {
        cols = 80;
        rows = 24;
    }
}

void Terminal::frame(const std::vector<std::string>& lines, int rows) {
    std::string out = "\x1b[?2026h\x1b[H";
    for (int i = 0; i < rows; i++) {
        if (i < (int)lines.size()) out += lines[(size_t)i];
        out += "\x1b[0m\x1b[K";
        if (i + 1 < rows) out += "\r\n";
    }
    out += "\x1b[?2026l";
    write_all(out_, out.data(), out.size());
}

int Terminal::read_key(int timeout_ms) {
    struct pollfd p{0, POLLIN, 0};
    if (!g_have_saved || stdin_eof_) {   // no keyboard: just wait
        poll(nullptr, 0, timeout_ms);
        return -1;
    }
    if (poll(&p, 1, timeout_ms) <= 0 || !(p.revents & POLLIN)) return -1;
    unsigned char buf[32];
    const ssize_t n = read(0, buf, sizeof buf);
    if (n == 0) stdin_eof_ = true;   // keyboard gone (terminal closed): stop polling it
    if (n <= 0) return -1;
    if (buf[0] == 0x1b) return -1;   // escape sequences (arrows, function keys): ignored
    return buf[0];
}

}  // namespace tui
