// Windows interface of the Pearl miner: one small window (native Win32, DPI-aware,
// follows the system light/dark setting).
//
// What happens on "Start mining":
//   1. Tor: either the Tor and WebTunnel client embedded in this executable are
//      unpacked to a session directory under %TEMP% and started with bridges only,
//      or an existing Tor SOCKS5 proxy chosen in the settings is used;
//   2. the engine checks that traffic really exits through Tor (check.torproject.org),
//      then connects to the pool through that SOCKS port only;
//   3. kill switch: if the embedded Tor process stops, or the external SOCKS proxy
//      stops answering, mining stops. There is no code path to the pool without Tor.
//
// Threads: the window thread only reads snapshots (engine status, GPU telemetry,
// log queue) on a 500 ms timer. Tor start-up, the engine and NVML each run on
// their own threads; nothing in the message loop blocks on them.
//
// Command line (no window for the first two):
//   PearlMiner.exe --selftest <dir>     mines a made-up job offline (card check), writes <dir>\report.txt
//   PearlMiner.exe --selfcheck <file>   starts the embedded Tor, checks the exit and the kill switch, writes a report
//   PearlMiner.exe --autostart <address> [worker]   uses that address for this run (not saved) and starts mining
//   PearlMiner.exe --settings <file.ini>            uses another settings file
#ifndef UNICODE
#define UNICODE
#define _UNICODE
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <commctrl.h>
#include <dwmapi.h>
#include <fcntl.h>
#include <io.h>
#include <shellapi.h>
#include <shlobj.h>
#include <uxtheme.h>
#include <windowsx.h>

#include <cctype>
#include <deque>
#include <fstream>
#include <sstream>

#include "../gui/gpu_monitor.h"
#include "../gui/settings.h"
#include "../net/tor_process.h"
#include "engine.h"

using namespace app;

// CUDA runtime (linked statically through the engine); declared here to keep the
// CUDA headers out of this file. Used to match the CUDA device with NVML.
extern "C" int cudaDeviceGetPCIBusId(char* pci_bus_id, int len, int device);

#ifndef PEARL_VERSION
#define PEARL_VERSION "1.0.0"
#endif

// Resource identifiers (see windows/gui_win.rc.in).
#define IDI_APP 1
#define IDR_TOR 101
#define IDR_PT 102
#define IDR_BRIDGES 103
#define IDR_HAND_CUBIN 104
#define IDR_HAND_INFO 105

enum {
    ID_START = 1001, ID_SETTINGS, ID_COPY, ID_LOG, ID_TIMER, ID_QUIT_TIMER,
    // settings window
    ID_S_ADDRESS = 1101, ID_S_HINT, ID_S_WORKER, ID_S_EMBEDDED, ID_S_SOCKS_MODE, ID_S_SOCKS, ID_S_AUTOSTART, ID_S_TRAY, ID_S_SAVE,
    ID_S_CANCEL, ID_S_NOTE,
    // menus
    ID_M_SHOW = 1201, ID_M_TOGGLE, ID_M_EXIT, ID_M_COPY_SEL, ID_M_COPY_ALL, ID_M_CLEAR,
};
static const UINT WM_APP_STOPPED = WM_APP + 1;
static const UINT WM_APP_TRAY = WM_APP + 2;
static const UINT WM_APP_AFTER_SHOW = WM_APP + 3;

static std::wstring widen(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w(n ? n - 1 : 0, L'\0');
    if (n) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    return w;
}
static std::string narrow(const std::wstring& w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string s(n ? n - 1 : 0, '\0');
    if (n) WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, &s[0], n, nullptr, nullptr);
    return s;
}
static std::wstring wfmt(const wchar_t* fmt, ...) {
    wchar_t buf[512];
    va_list ap;
    va_start(ap, fmt);
    _vsnwprintf_s(buf, _countof(buf), _TRUNCATE, fmt, ap);
    va_end(ap);
    return buf;
}

// ------------------------------------------------------------------ files
// Tor (and the hand-SASS cubin) are unpacked into a session directory under
// %TEMP% that is removed when the program closes (Windows needs a file on disk
// to start a program). What a session killed abruptly left behind is removed at
// the next launch. The only persistent file is the settings file (gui/settings.h).
static void remove_tree(const std::wstring& dir) {
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW((dir + L"\\*").c_str(), &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (!wcscmp(fd.cFileName, L".") || !wcscmp(fd.cFileName, L"..")) continue;
            const std::wstring path = dir + L"\\" + fd.cFileName;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) remove_tree(path);
            else {
                SetFileAttributesW(path.c_str(), FILE_ATTRIBUTE_NORMAL);
                DeleteFileW(path.c_str());
            }
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
    RemoveDirectoryW(dir.c_str());
}
static std::wstring temp_root() {
    wchar_t buf[MAX_PATH + 1];
    DWORD n = GetTempPathW(MAX_PATH + 1, buf);
    std::wstring t(buf, n);
    while (!t.empty() && t.back() == L'\\') t.pop_back();
    return t;
}
static const wchar_t* const SESSION_PREFIX = L"PearlMiner-";
static HANDLE g_session_lock = INVALID_HANDLE_VALUE;   // held open for the life of the process
static std::wstring g_session_dir;
static std::mutex g_session_mu;
// The session directory of this process, created at first use.
static std::string session_dir() {
    std::lock_guard<std::mutex> lk(g_session_mu);
    if (g_session_dir.empty()) {
        std::random_device rd;
        wchar_t name[64];
        swprintf(name, 64, L"%ls%08x%08x", SESSION_PREFIX, (unsigned)rd(), (unsigned)rd());
        g_session_dir = temp_root() + L"\\" + name;
        CreateDirectoryW(g_session_dir.c_str(), nullptr);
        // While this file is open, other instances leave the directory alone.
        g_session_lock = CreateFileW((g_session_dir + L"\\lock").c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                                     FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    }
    return narrow(g_session_dir);
}
// Removes this session's directory (Tor must be stopped). Files may stay
// locked for a moment after a process ends: a few tries.
static void remove_session_dir() {
    std::lock_guard<std::mutex> lk(g_session_mu);
    if (g_session_dir.empty()) return;
    if (g_session_lock != INVALID_HANDLE_VALUE) CloseHandle(g_session_lock);
    g_session_lock = INVALID_HANDLE_VALUE;
    for (int i = 0; i < 20 && GetFileAttributesW(g_session_dir.c_str()) != INVALID_FILE_ATTRIBUTES; i++) {
        remove_tree(g_session_dir);
        if (GetFileAttributesW(g_session_dir.c_str()) != INVALID_FILE_ATTRIBUTES) Sleep(100);
    }
    g_session_dir.clear();
}
// Removes session directories whose owner is gone.
static void remove_leftovers() {
    WIN32_FIND_DATAW fd;
    const std::wstring root = temp_root();
    HANDLE h = FindFirstFileW((root + L"\\" + SESSION_PREFIX + L"*").c_str(), &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
            const std::wstring dir = root + L"\\" + fd.cFileName;
            // A live instance holds its lock file open: it cannot be deleted.
            if (GetFileAttributesW((dir + L"\\lock").c_str()) != INVALID_FILE_ATTRIBUTES && !DeleteFileW((dir + L"\\lock").c_str())) continue;
            remove_tree(dir);
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
}
static std::string exe_dir() {
    wchar_t buf[MAX_PATH];
    GetModuleFileNameW(nullptr, buf, MAX_PATH);
    std::string p = narrow(buf);
    return p.substr(0, p.find_last_of('\\'));
}
static bool resource_bytes(int id, const void*& data, DWORD& size) {
    HRSRC r = FindResourceW(nullptr, MAKEINTRESOURCEW(id), RT_RCDATA);
    if (!r) return false;
    HGLOBAL g = LoadResource(nullptr, r);
    data = LockResource(g);
    size = SizeofResource(nullptr, r);
    return data && size;
}
// Writes an embedded file to disk (unless this session already did).
static void extract(int id, const std::string& path) {
    const void* data;
    DWORD size;
    if (!resource_bytes(id, data, size)) throw std::runtime_error("embedded file missing from the executable");
    WIN32_FILE_ATTRIBUTE_DATA fa;
    if (GetFileAttributesExW(widen(path).c_str(), GetFileExInfoStandard, &fa) && fa.nFileSizeHigh == 0 && fa.nFileSizeLow == size) return;
    HANDLE f = CreateFileW(widen(path).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot write " + path);
    DWORD written = 0;
    BOOL ok = WriteFile(f, data, size, &written, nullptr);
    CloseHandle(f);
    if (!ok || written != size) throw std::runtime_error("cannot write " + path);
}
static std::string read_file(const std::string& path) {
    std::ifstream f(widen(path).c_str(), std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Unpacks Tor and returns how to start it. bridges.txt next to the executable
// replaces the built-in bridge list.
static net::TorOptions prepare_tor() {
    const std::string dir = session_dir();
    CreateDirectoryW(widen(dir + "\\data").c_str(), nullptr);
    net::TorOptions opt;
    opt.tor_exe = dir + "\\tor.exe";
    opt.pt_exe = dir + "\\lyrebird.exe";
    opt.data_dir = dir + "\\data";
    extract(IDR_TOR, opt.tor_exe);
    extract(IDR_PT, opt.pt_exe);
    std::string text = read_file(exe_dir() + "\\bridges.txt");
    if (net::parse_bridges(text).empty()) {
        const void* data;
        DWORD size;
        if (resource_bytes(IDR_BRIDGES, data, size)) text.assign((const char*)data, size);
    }
    opt.bridges = net::parse_bridges(text);
    return opt;
}

// ------------------------------------------------------------------ log
static std::mutex g_mu;
static std::deque<std::string> g_log;            // lines waiting to be shown
static std::function<void(const std::string&)> g_log_tee;   // CLI modes: also to a report file
static std::string g_kernel_text;                // which gemm kernel runs (from the loader's [sass] line)

static void push_log(const std::string& line) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_log_tee) g_log_tee(line);
    g_log.push_back(line);
    if (g_log.size() > 2000) g_log.pop_front();
}

// The GPU code reports to stderr (for example the hand-SASS loader). A window
// program has no console: stdout and stderr are redirected into a pipe whose
// lines go to the log.
static void stdio_line(std::string line) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
    if (line.empty()) return;
    if (line.rfind("[sass]", 0) == 0) {
        std::lock_guard<std::mutex> lk(g_mu);
        if (line.find("<- hand cubin") != std::string::npos) g_kernel_text = "hand-SASS (sm_89)";
        else if (line.find("falling back") != std::string::npos || line.find("disabled") != std::string::npos)
            g_kernel_text = "compiled (hand-SASS rejected)";
    }
    time_t now = time(nullptr);
    char ts[16];
    strftime(ts, sizeof ts, "%H:%M:%S", localtime(&now));
    push_log(std::string("[") + ts + "] " + line);
}
static void capture_stdio() {
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, nullptr, 1 << 16)) return;
    const int fd = _open_osfhandle((intptr_t)wr, _O_WRONLY | _O_TEXT);
    if (fd < 0) return;
    FILE* f;
    freopen_s(&f, "NUL", "w", stdout);
    freopen_s(&f, "NUL", "w", stderr);
    _dup2(fd, _fileno(stdout));
    _dup2(fd, _fileno(stderr));
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    SetStdHandle(STD_OUTPUT_HANDLE, wr);
    SetStdHandle(STD_ERROR_HANDLE, wr);
    std::thread([rd]() {
        std::string acc;
        char buf[1024];
        DWORD n = 0;
        while (ReadFile(rd, buf, sizeof buf, &n, nullptr) && n) {
            acc.append(buf, n);
            size_t p;
            while ((p = acc.find('\n')) != std::string::npos) {
                stdio_line(acc.substr(0, p));
                acc.erase(0, p + 1);
            }
        }
    }).detach();
}

// ------------------------------------------------------------------ hand-SASS kernel
// The sm_89 hand-SASS gemm kernel is built on Linux (CuAssembler) and embedded
// as a resource. It is written to the session directory and handed to the GPU
// code's loader through PEARL_SASS_CUBIN / PEARL_SASS_FUNC (the kernel's mangled
// name differs between the Linux and the Windows compiler). The loader checks the
// image and the parameter layout, and falls back to the compiled kernel if the
// driver rejects it. A PEARL_SASS_CUBIN already set in the environment wins.
static GpuInfo g_gpu;
static void setup_hand_cubin() {
    std::lock_guard<std::mutex> lk(g_mu);
    if (getenv("PEARL_SASS_CUBIN")) {
        g_kernel_text = "set by PEARL_SASS_CUBIN";
        return;
    }
    if (!g_gpu.found) return;
    if (g_gpu.kernel != GpuKernel::Tensor || g_gpu.major != 8 || g_gpu.minor != 9) {
        g_kernel_text = "compiled";
        return;
    }
    const void* data;
    DWORD size;
    if (!resource_bytes(IDR_HAND_CUBIN, data, size)) {
        g_kernel_text = "compiled (no hand-SASS cubin in this build)";
        return;
    }
    std::string fn;
    const void* info;
    DWORD info_size;
    if (resource_bytes(IDR_HAND_INFO, info, info_size)) {
        std::istringstream in(std::string((const char*)info, info_size));
        std::string l;
        while (std::getline(in, l)) {
            while (!l.empty() && (l.back() == '\r' || l.back() == ' ')) l.pop_back();
            if (l.rfind("function=", 0) == 0) fn = l.substr(9);
        }
    }
    try {
        const std::string path = session_dir() + "\\gemm_sm89_hand.cubin";
        extract(IDR_HAND_CUBIN, path);
        _putenv_s("PEARL_SASS_CUBIN", path.c_str());
        if (!fn.empty() && !getenv("PEARL_SASS_FUNC")) _putenv_s("PEARL_SASS_FUNC", fn.c_str());
        g_kernel_text = "hand-SASS (pending load)";
    } catch (const std::exception&) {
        g_kernel_text = "compiled (cannot unpack the hand-SASS cubin)";
    }
}

// ------------------------------------------------------------------ mining control
enum class Stage { Off, TorStarting, TorBootstrapping, SocksCheck, Engine, Stopping };

static gui::Settings g_settings;
static std::wstring g_settings_file;
static net::TorProcess g_tor;
static Engine g_engine;
static gui::GpuMonitor g_mon;
static std::thread g_control;                 // start-up sequence (Tor, then engine)
static std::atomic<bool> g_want{false};       // the user wants to mine
static std::atomic<bool> g_busy{false};       // the control thread is running
static std::atomic<int> g_stage{(int)Stage::Off};
static std::atomic<bool> g_socks_ok{false};   // external SOCKS proxy still answers (kill switch)
static gui::Settings g_run;                   // settings of the current run
static std::string g_stop_text;               // why mining stopped by itself
static HWND g_wnd, g_swnd;                    // main window, settings window

// TCP connect to the SOCKS port, with a timeout. Only checks that something listens.
static bool tcp_probe(const std::string& host, int port, int timeout_ms) {
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return false;
    u_long nb = 1;
    ioctlsocket(s, FIONBIO, &nb);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons((u_short)port);
    inet_pton(AF_INET, host.c_str(), &a.sin_addr);
    bool ok = false;
    if (connect(s, (sockaddr*)&a, sizeof a) == 0) ok = true;
    else if (WSAGetLastError() == WSAEWOULDBLOCK) {
        fd_set w, e;
        FD_ZERO(&w);
        FD_ZERO(&e);
        FD_SET(s, &w);
        FD_SET(s, &e);
        timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
        ok = select(0, nullptr, &w, &e, &tv) > 0 && FD_ISSET(s, &w);
    }
    closesocket(s);
    return ok;
}

// Start-up sequence, off the window thread. Any failure leaves mining off.
static void control_thread(gui::Settings s) {
    try {
        net::ProxyConfig proxy;
        std::string socks_host;
        int socks_port = 0;
        if (s.tor_mode == gui::TorMode::Embedded) {
            g_stage = (int)Stage::TorStarting;
            logf("starting the built-in Tor through WebTunnel bridges");
            net::TorOptions opt = prepare_tor();
            logf("%zu bridges available", opt.bridges.size());
            g_stage = (int)Stage::TorBootstrapping;
            g_tor.start_and_wait(opt, []() { return !g_want.load(); });
            if (!g_want) throw std::runtime_error("");
            logf("Tor ready (SOCKS port %d on loopback)", g_tor.socks_port());
            proxy = net::ProxyConfig{"127.0.0.1", g_tor.socks_port()};
            // Kill switch: no Tor process, no mining.
            g_engine.guard = []() { return g_tor.alive() ? std::string() : std::string("Tor stopped: mining halted"); };
        } else {
            g_stage = (int)Stage::SocksCheck;
            const std::string bad = gui::validate_socks(s.socks, &socks_host, &socks_port);
            if (!bad.empty()) throw std::runtime_error(bad);
            logf("using the Tor SOCKS5 proxy at %s", s.socks.c_str());
            g_socks_ok = tcp_probe(socks_host, socks_port, 3000);
            if (!g_socks_ok) throw std::runtime_error("no SOCKS proxy answers at " + s.socks);
            proxy = net::ProxyConfig{socks_host, socks_port};
            // Kill switch: the proxy is probed every 5 s below.
            g_engine.guard = []() { return g_socks_ok ? std::string() : std::string("the Tor SOCKS proxy stopped answering: mining halted"); };
        }
        EngineConfig ec;
        ec.address = s.address;
        ec.worker = s.worker.empty() ? "rig1" : s.worker;
        ec.device = g_gpu.name;
        ec.proxy = proxy;
        g_stage = (int)Stage::Engine;
        g_engine.start(ec);
        ULONGLONG last_probe = GetTickCount64();
        while (g_want && g_engine.running()) {
            Sleep(200);
            if (s.tor_mode == gui::TorMode::LocalSocks && GetTickCount64() - last_probe > 5000) {
                g_socks_ok = tcp_probe(socks_host, socks_port, 2000) || tcp_probe(socks_host, socks_port, 2000);
                last_probe = GetTickCount64();
            }
        }
        g_stage = (int)Stage::Stopping;
        std::string reason = g_engine.stop_reason();
        g_engine.stop();
        if (!reason.empty()) throw std::runtime_error(reason);
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(g_mu);
        g_stop_text = g_want ? e.what() : "";
    }
    g_stage = (int)Stage::Stopping;
    g_engine.stop();
    g_tor.stop();
    g_want = false;
    g_stage = (int)Stage::Off;
    g_busy = false;
    PostMessageW(g_wnd, WM_APP_STOPPED, 0, 0);
}

// ------------------------------------------------------------------ statistics shown
struct RateSample {
    ULONGLONG ms;
    uint64_t hashes;
};
static std::deque<RateSample> g_rates;   // window thread only
static ULONGLONG g_started_ms = 0, g_uptime_ms = 0;

// Average over the last `window_ms` (or over what is available, at least 2 s).
static double rolling_rate(ULONGLONG window_ms) {
    if (g_rates.size() < 2) return -1;
    const RateSample& last = g_rates.back();
    const RateSample* first = &g_rates.front();
    for (const RateSample& r : g_rates)
        if (last.ms - r.ms <= window_ms) {
            first = &r;
            break;
        }
    if (last.ms - first->ms < 2000 || last.hashes < first->hashes) return -1;
    return (last.hashes - first->hashes) * 1000.0 / (double)(last.ms - first->ms);
}
static std::wstring fmt_rate(double h) {
    if (h < 0) return L"—";
    if (h >= 1e12) return wfmt(L"%.2f TH/s", h / 1e12);
    if (h >= 1e9) return wfmt(L"%.2f GH/s", h / 1e9);
    return wfmt(L"%.1f MH/s", h / 1e6);
}
static std::wstring fmt_duration(ULONGLONG ms) {
    const unsigned long long sec = ms / 1000, days = sec / 86400;
    if (days) return wfmt(L"%llud %02llu:%02llu:%02llu", days, sec / 3600 % 24, sec / 60 % 60, sec % 60);
    return wfmt(L"%02llu:%02llu:%02llu", sec / 3600, sec / 60 % 60, sec % 60);
}
static std::wstring fmt_interval(double s) {
    if (s < 120) return wfmt(L"%.0f s", s);
    if (s < 7200) return wfmt(L"%.0f min", s / 60);
    return wfmt(L"%.1f h", s / 3600);
}

// ------------------------------------------------------------------ theme and DPI
struct Palette {
    COLORREF bg, card, border, text, dim, accent, accent_text, green, amber, red;
};
static const Palette LIGHT{RGB(243, 243, 243), RGB(255, 255, 255), RGB(222, 222, 222), RGB(27, 27, 27), RGB(95, 99, 104),
                           RGB(10, 100, 216), RGB(255, 255, 255), RGB(30, 142, 62), RGB(178, 106, 0), RGB(198, 40, 40)};
static const Palette DARK{RGB(30, 31, 34), RGB(43, 45, 49), RGB(60, 63, 68), RGB(230, 230, 230), RGB(154, 160, 166),
                          RGB(79, 163, 255), RGB(16, 18, 20), RGB(60, 207, 122), RGB(240, 180, 41), RGB(239, 83, 80)};
static bool g_dark = false;
static Palette P = LIGHT;
static HBRUSH g_br_bg, g_br_card;
static UINT g_dpi = 96;
static HFONT g_font, g_font_bold, g_font_big, g_font_title, g_font_small, g_font_mono;
static HICON g_icon_big, g_icon_small;

static int S(int v) { return MulDiv(v, (int)g_dpi, 96); }

static bool system_uses_dark() {
    // PEARL_THEME=dark|light overrides the system setting.
    if (const char* t = getenv("PEARL_THEME")) {
        if (!_stricmp(t, "dark")) return true;
        if (!_stricmp(t, "light")) return false;
    }
    DWORD v = 1, sz = sizeof v;
    if (RegGetValueW(HKEY_CURRENT_USER, L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize", L"AppsUseLightTheme",
                     RRF_RT_REG_DWORD, nullptr, &v, &sz) != ERROR_SUCCESS)
        return false;
    return v == 0;
}
// Undocumented uxtheme entry points for dark scroll bars and menus (Windows 10
// 1809 and later); absent elsewhere, which only leaves those parts light.
static void allow_dark_mode_app(bool dark) {
    static HMODULE ux = LoadLibraryExW(L"uxtheme.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!ux) return;
    using SetPreferredAppMode = int(WINAPI*)(int);
    using Flush = void(WINAPI*)();
    auto set_mode = (SetPreferredAppMode)GetProcAddress(ux, MAKEINTRESOURCEA(135));
    auto flush = (Flush)GetProcAddress(ux, MAKEINTRESOURCEA(136));
    if (set_mode) set_mode(dark ? 2 /*ForceDark*/ : 3 /*ForceLight*/);
    if (flush) flush();
}
static void apply_window_theme(HWND w) {
    BOOL dark = g_dark;
    if (FAILED(DwmSetWindowAttribute(w, 20 /*DWMWA_USE_IMMERSIVE_DARK_MODE*/, &dark, sizeof dark)))
        DwmSetWindowAttribute(w, 19 /*same, before Windows 10 20H1*/, &dark, sizeof dark);
}
static void load_theme() {
    g_dark = system_uses_dark();
    P = g_dark ? DARK : LIGHT;
    if (g_br_bg) DeleteObject(g_br_bg);
    if (g_br_card) DeleteObject(g_br_card);
    g_br_bg = CreateSolidBrush(P.bg);
    g_br_card = CreateSolidBrush(P.card);
    allow_dark_mode_app(g_dark);
}
// Child controls: dark edit/list scroll bars, and classic (themeless) check boxes in
// dark mode so that their text colour follows WM_CTLCOLORSTATIC.
static void theme_child(HWND c) {
    wchar_t cls[32];
    GetClassNameW(c, cls, 32);
    const LONG style = GetWindowLongW(c, GWL_STYLE);
    const LONG type = style & BS_TYPEMASK;
    if (!_wcsicmp(cls, L"Button") && (type == BS_AUTOCHECKBOX || type == BS_AUTORADIOBUTTON))
        SetWindowTheme(c, g_dark ? L"" : nullptr, g_dark ? L"" : nullptr);
    else if (!_wcsicmp(cls, L"Edit"))
        SetWindowTheme(c, g_dark ? L"DarkMode_CFD" : L"Explorer", nullptr);
    else if (!_wcsicmp(cls, L"ListBox"))
        SetWindowTheme(c, g_dark ? L"DarkMode_Explorer" : L"Explorer", nullptr);
    InvalidateRect(c, nullptr, TRUE);
}
static BOOL CALLBACK theme_child_cb(HWND c, LPARAM) {
    theme_child(c);
    return TRUE;
}

static HFONT make_font(const LOGFONTW& base, double scale, int weight, const wchar_t* face = nullptr) {
    LOGFONTW lf = base;
    lf.lfHeight = (LONG)(base.lfHeight * scale);
    lf.lfWeight = weight;
    lf.lfQuality = CLEARTYPE_QUALITY;
    if (face) wcscpy_s(lf.lfFaceName, face);
    return CreateFontIndirectW(&lf);
}
static void load_fonts() {
    for (HFONT* f : {&g_font, &g_font_bold, &g_font_big, &g_font_title, &g_font_small, &g_font_mono})
        if (*f) DeleteObject(*f), *f = nullptr;
    NONCLIENTMETRICSW ncm{};
    ncm.cbSize = sizeof ncm;
    SystemParametersInfoForDpi(SPI_GETNONCLIENTMETRICS, sizeof ncm, &ncm, 0, g_dpi);
    const LOGFONTW& b = ncm.lfMessageFont;
    g_font = make_font(b, 1.0, FW_NORMAL);
    g_font_bold = make_font(b, 1.0, FW_SEMIBOLD);
    g_font_small = make_font(b, 0.9, FW_NORMAL);
    g_font_title = make_font(b, 1.35, FW_SEMIBOLD);
    g_font_big = make_font(b, 2.1, FW_SEMIBOLD);
    g_font_mono = make_font(b, 1.0, FW_NORMAL, L"Consolas");
    if (g_icon_big) DestroyIcon(g_icon_big);
    if (g_icon_small) DestroyIcon(g_icon_small);
    g_icon_big = (HICON)LoadImageW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(IDI_APP), IMAGE_ICON, GetSystemMetricsForDpi(SM_CXICON, g_dpi),
                                   GetSystemMetricsForDpi(SM_CYICON, g_dpi), 0);
    g_icon_small = (HICON)LoadImageW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(IDI_APP), IMAGE_ICON,
                                     GetSystemMetricsForDpi(SM_CXSMICON, g_dpi), GetSystemMetricsForDpi(SM_CYSMICON, g_dpi), 0);
}

// ------------------------------------------------------------------ drawing helpers
static void fill_round(HDC dc, const RECT& r, COLORREF fill, COLORREF border, int radius) {
    HBRUSH b = CreateSolidBrush(fill);
    HPEN p = CreatePen(PS_SOLID, 1, border);
    HGDIOBJ ob = SelectObject(dc, b), op = SelectObject(dc, p);
    RoundRect(dc, r.left, r.top, r.right, r.bottom, radius, radius);
    SelectObject(dc, ob);
    SelectObject(dc, op);
    DeleteObject(b);
    DeleteObject(p);
}
static void text_at(HDC dc, HFONT f, COLORREF c, const std::wstring& s, RECT r, UINT flags = DT_LEFT | DT_TOP | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX) {
    SelectObject(dc, f);
    SetTextColor(dc, c);
    DrawTextW(dc, s.c_str(), (int)s.size(), &r, flags);
}
static int text_width(HDC dc, HFONT f, const std::wstring& s) {
    SelectObject(dc, f);
    SIZE sz{};
    GetTextExtentPoint32W(dc, s.c_str(), (int)s.size(), &sz);
    return sz.cx;
}
static void dot(HDC dc, int x, int cy, COLORREF c) {
    const int r = S(4);
    HBRUSH b = CreateSolidBrush(c);
    HPEN p = CreatePen(PS_SOLID, 1, c);
    HGDIOBJ ob = SelectObject(dc, b), op = SelectObject(dc, p);
    Ellipse(dc, x, cy - r, x + 2 * r, cy + r);
    SelectObject(dc, ob);
    SelectObject(dc, op);
    DeleteObject(b);
    DeleteObject(p);
}
static void draw_button(const DRAWITEMSTRUCT* d) {
    const bool disabled = d->itemState & ODS_DISABLED, pressed = d->itemState & ODS_SELECTED, focus = d->itemState & ODS_FOCUS;
    wchar_t text[64];
    GetWindowTextW(d->hwndItem, text, 64);
    COLORREF fill = P.card, fg = P.text, border = P.border;
    if (d->CtlID == ID_START) {
        fill = g_want ? P.red : P.accent;
        fg = g_dark ? P.accent_text : RGB(255, 255, 255);
        border = fill;
    }
    if (disabled) {
        fill = P.card;
        fg = P.dim;
        border = P.border;
    }
    if (pressed) fill = RGB(GetRValue(fill) * 85 / 100, GetGValue(fill) * 85 / 100, GetBValue(fill) * 85 / 100);
    FillRect(d->hDC, &d->rcItem, g_br_bg);
    RECT r = d->rcItem;
    fill_round(d->hDC, r, fill, focus ? P.accent : border, S(8));
    SetBkMode(d->hDC, TRANSPARENT);
    text_at(d->hDC, d->CtlID == ID_START ? g_font_bold : g_font, fg, text, r, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
}

// ------------------------------------------------------------------ main window
struct Layout {
    RECT status, cards, gpu, log_head, log;
};
static Layout g_lay;
static HWND g_log_box;
static int g_log_extent = 0;

static HWND make(HWND parent, const wchar_t* cls, const wchar_t* text, DWORD style, int id, DWORD ex = 0) {
    HWND c = CreateWindowExW(ex, cls, text, WS_CHILD | WS_VISIBLE | style, 0, 0, 10, 10, parent, (HMENU)(INT_PTR)id,
                             GetModuleHandleW(nullptr), nullptr);
    SendMessageW(c, WM_SETFONT, (WPARAM)g_font, TRUE);
    return c;
}
static void layout_main() {
    RECT cr;
    GetClientRect(g_wnd, &cr);
    const int m = S(16), w = cr.right - cr.left;
    SetWindowPos(GetDlgItem(g_wnd, ID_START), nullptr, m, S(14), S(150), S(36), SWP_NOZORDER);
    SetWindowPos(GetDlgItem(g_wnd, ID_SETTINGS), nullptr, m + S(160), S(14), S(100), S(36), SWP_NOZORDER);
    g_lay.status = {m, S(62), w - m, S(132)};
    g_lay.cards = {m, S(140), w - m, S(250)};
    g_lay.gpu = {m, S(260), w - m, S(326)};
    g_lay.log_head = {m, S(336), w - m, S(364)};
    SetWindowPos(GetDlgItem(g_wnd, ID_COPY), nullptr, w - m - S(90), S(336), S(90), S(26), SWP_NOZORDER);
    const int log_top = S(370), log_bottom = std::max<int>(cr.bottom - m, log_top + S(60));
    g_lay.log = {m, log_top, w - m, log_bottom};
    SetWindowPos(g_log_box, nullptr, m, log_top, w - 2 * m, log_bottom - log_top, SWP_NOZORDER);
    for (int id : {ID_START, ID_SETTINGS, ID_COPY}) SendMessageW(GetDlgItem(g_wnd, id), WM_SETFONT, (WPARAM)g_font, FALSE);
    SendMessageW(g_log_box, WM_SETFONT, (WPARAM)g_font_mono, FALSE);
    InvalidateRect(g_wnd, nullptr, TRUE);
}

static void paint_main(HDC out) {
    RECT cr;
    GetClientRect(g_wnd, &cr);
    HDC dc = CreateCompatibleDC(out);
    HBITMAP bmp = CreateCompatibleBitmap(out, cr.right, cr.bottom);
    HGDIOBJ old_bmp = SelectObject(dc, bmp);
    FillRect(dc, &cr, g_br_bg);
    SetBkMode(dc, TRANSPARENT);

    EngineStatus st = g_engine.status();
    const bool busy = g_busy, mining = busy && g_engine.running() && (Stage)g_stage.load() == Stage::Engine;
    const Stage stage = (Stage)g_stage.load();
    std::string kernel_text;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        kernel_text = g_kernel_text;
    }

    // State pill, right of the buttons.
    std::wstring state;
    COLORREF state_c = P.dim;
    if (!busy) state = L"Stopped";
    else if (stage == Stage::Stopping || !g_want) state = L"Stopping…", state_c = P.amber;
    else if (stage != Stage::Engine) state = L"Starting Tor…", state_c = P.amber;
    else if (!st.connected) state = st.tor_verified ? L"Connecting to pool…" : L"Verifying Tor exit…", state_c = P.amber;
    else if (st.hashrate > 0) state = L"Mining", state_c = P.green;
    else state = L"Waiting for work", state_c = P.amber;
    {
        const int tw = text_width(dc, g_font_title, state);
        const int right = cr.right - S(16);
        RECT r{right - tw, S(14), right, S(50)};
        text_at(dc, g_font_title, P.text, state, r, DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
        dot(dc, right - tw - S(16), S(32), state_c);
    }

    // Status lines: Tor, pool, payout.
    {
        const RECT& b = g_lay.status;
        const int lh = S(22), lx = b.left, vx = b.left + S(64);
        std::wstring tor;
        COLORREF tor_c = P.dim;
        const bool embedded = (busy ? g_run.tor_mode : g_settings.tor_mode) == gui::TorMode::Embedded;
        if (!busy) tor = embedded ? L"Off (built-in Tor, WebTunnel bridges)" : L"Off (SOCKS proxy " + widen(g_settings.socks) + L")";
        else if (embedded) {
            const int pct = g_tor.bootstrap_percent();
            if (!g_tor.alive()) tor = L"Starting", tor_c = P.amber;
            else if (pct < 100) tor = wfmt(L"Bootstrapping %d%% through WebTunnel bridges", pct), tor_c = P.amber;
            else tor = L"Connected through WebTunnel bridges", tor_c = P.green;
        } else {
            tor = L"SOCKS proxy " + widen(g_run.socks) + (g_socks_ok ? L" reachable" : L" not reachable");
            tor_c = g_socks_ok ? P.green : P.red;
        }
        if (busy && st.tor_verified) tor += L"  ·  exit verified";
        else if (busy && stage == Stage::Engine) tor += L"  ·  exit not yet verified";
        std::wstring pool;
        COLORREF pool_c = P.dim;
        if (!busy || stage != Stage::Engine) pool = L"Not connected";
        else if (st.connected) {
            pool = L"Connected to Kryptex";
            if (st.height) pool += wfmt(L"  ·  job height %llu", (unsigned long long)st.height);
            if (st.share_work > 0) pool += wfmt(L"  ·  difficulty %.0f", st.share_work / 4294967296.0);
            pool_c = P.green;
        } else
            pool = widen(st.phase), pool_c = P.amber;
        const gui::Settings& cfg = busy ? g_run : g_settings;
        const bool payout_set = !cfg.address.empty();
        std::wstring payout = !payout_set ? L"not set — open Settings"
                                          : widen(net::mask_login(cfg.address)) + L"  ·  worker " +
                                                widen(cfg.worker.empty() ? "rig1" : cfg.worker);
        struct Row {
            const wchar_t* label;
            std::wstring value;
            COLORREF c;
            bool dotted;
        } rows[] = {{L"Tor", tor, tor_c, true}, {L"Pool", pool, pool_c, true}, {L"Payout", payout, payout_set ? P.text : P.amber, false}};
        for (int i = 0; i < 3; i++) {
            const int y = b.top + i * lh;
            text_at(dc, g_font, P.dim, rows[i].label, {lx, y, vx, y + lh}, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
            int x = vx;
            if (rows[i].dotted) {
                dot(dc, x, y + lh / 2, rows[i].c);
                x += S(16);
            }
            text_at(dc, g_font, rows[i].dotted ? P.text : rows[i].c, rows[i].value, {x, y, b.right, y + lh},
                    DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
        }
    }

    // Three cards: hashrate, shares, session.
    {
        const RECT& b = g_lay.cards;
        const int gap = S(10), cw = (b.right - b.left - 2 * gap) / 3;
        const int pad = S(12);
        auto card = [&](int i, const wchar_t* title, const std::wstring& big, COLORREF big_c, const std::wstring& l1, const std::wstring& l2) {
            RECT r{b.left + i * (cw + gap), b.top, b.left + i * (cw + gap) + cw, b.bottom};
            fill_round(dc, r, P.card, P.border, S(10));
            RECT t{r.left + pad, r.top + S(8), r.right - pad, r.top + S(26)};
            text_at(dc, g_font_small, P.dim, title, t);
            RECT v{r.left + pad, r.top + S(26), r.right - pad, r.top + S(64)};
            text_at(dc, g_font_big, big_c, big, v, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
            RECT a{r.left + pad, r.top + S(66), r.right - pad, r.top + S(86)};
            text_at(dc, g_font_small, P.dim, l1, a);
            RECT c2{r.left + pad, r.top + S(86), r.right - pad, r.bottom - S(4)};
            text_at(dc, g_font_small, P.dim, l2, c2);
        };
        const double now_rate = mining ? st.hashrate : -1;
        card(0, L"HASHRATE", mining ? fmt_rate(st.hashrate) : L"—", mining && st.hashrate > 0 ? P.text : P.dim,
             L"10 s: " + fmt_rate(mining ? rolling_rate(10000) : -1), L"1 min: " + fmt_rate(mining ? rolling_rate(60000) : -1));
        const uint64_t stale = st.stale + st.dropped, rejected = st.rejected - std::min(st.rejected, st.stale);
        std::wstring lat = st.last_latency_ms >= 0 ? wfmt(L"last share: %.0f ms", st.last_latency_ms) : L"last share: —";
        if (st.mismatches) lat += wfmt(L"  ·  %llu GPU errors", (unsigned long long)st.mismatches);
        card(1, L"SHARES ACCEPTED", wfmt(L"%llu", (unsigned long long)st.accepted), st.accepted ? P.green : P.text,
             wfmt(L"rejected %llu  ·  stale %llu", (unsigned long long)rejected, (unsigned long long)stale), lat);
        std::wstring expect = L"expected share: —";
        if (now_rate > 0 && st.share_work > 0) expect = L"one share every ~" + fmt_interval(st.share_work / now_rate);
        card(2, L"UPTIME", fmt_duration(g_uptime_ms), busy ? P.text : P.dim, expect, L"kernel: " + widen(kernel_text.empty() ? g_gpu.note : kernel_text));
    }

    // GPU strip.
    {
        const RECT& b = g_lay.gpu;
        fill_round(dc, b, P.card, P.border, S(10));
        const int pad = S(12);
        gui::GpuSample g = g_mon.sample();
        std::wstring name = widen(g_gpu.found ? g_gpu.name : "No CUDA GPU: " + g_gpu.error);
        text_at(dc, g_font_bold, g_gpu.supported ? P.text : P.red, name, {b.left + pad, b.top + S(8), b.right - pad, b.top + S(30)});
        std::wstring m;
        auto add = [&](const std::wstring& s) {
            if (!m.empty()) m += L"   ·   ";
            m += s;
        };
        if (!g.nvml) m = L"GPU sensors unavailable" + (g.error.empty() ? L"" : L" (" + widen(g.error) + L")");
        else {
            add(g.temp_c >= 0 ? wfmt(L"%d °C", g.temp_c) : L"temp n/a");
            if (g.power_w >= 0) add(g.power_limit_w > 0 ? wfmt(L"%.0f / %.0f W", g.power_w, g.power_limit_w) : wfmt(L"%.0f W", g.power_w));
            else add(L"power n/a");
            add(g.sm_mhz >= 0 ? wfmt(L"SM %d MHz", g.sm_mhz) : L"SM n/a");
            add(g.mem_mhz >= 0 ? wfmt(L"mem %d MHz", g.mem_mhz) : L"mem n/a");
            add(g.fan_pct >= 0 ? wfmt(L"fan %d%%", g.fan_pct) : L"fan n/a");
            if (g.util_pct >= 0) add(wfmt(L"load %d%%", g.util_pct));
        }
        text_at(dc, g_font_small, P.dim, m, {b.left + pad, b.top + S(34), b.right - pad, b.bottom - S(6)});
    }

    // Log header.
    text_at(dc, g_font_bold, P.text, L"Log", g_lay.log_head, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

    BitBlt(out, 0, 0, cr.right, cr.bottom, dc, 0, 0, SRCCOPY);
    SelectObject(dc, old_bmp);
    DeleteObject(bmp);
    DeleteDC(dc);
}

// Log list: Ctrl+C copies the selection (or everything), Ctrl+A selects all.
static void copy_log(bool selection_only) {
    const int n = (int)SendMessageW(g_log_box, LB_GETCOUNT, 0, 0);
    std::vector<int> idx;
    if (selection_only) {
        const int k = (int)SendMessageW(g_log_box, LB_GETSELCOUNT, 0, 0);
        if (k > 0) {
            idx.resize(k);
            SendMessageW(g_log_box, LB_GETSELITEMS, k, (LPARAM)idx.data());
        }
    }
    if (idx.empty())
        for (int i = 0; i < n; i++) idx.push_back(i);
    std::wstring text;
    for (int i : idx) {
        const int len = (int)SendMessageW(g_log_box, LB_GETTEXTLEN, i, 0);
        if (len <= 0) continue;
        std::wstring l(len, L'\0');
        SendMessageW(g_log_box, LB_GETTEXT, i, (LPARAM)&l[0]);
        text += l + L"\r\n";
    }
    if (!OpenClipboard(g_wnd)) return;
    EmptyClipboard();
    HGLOBAL h = GlobalAlloc(GMEM_MOVEABLE, (text.size() + 1) * sizeof(wchar_t));
    if (h) {
        memcpy(GlobalLock(h), text.c_str(), (text.size() + 1) * sizeof(wchar_t));
        GlobalUnlock(h);
        if (!SetClipboardData(CF_UNICODETEXT, h)) GlobalFree(h);
    }
    CloseClipboard();
}

static void append_log_lines() {
    std::deque<std::string> lines;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        lines.swap(g_log);
    }
    if (lines.empty()) return;
    int n = (int)SendMessageW(g_log_box, LB_GETCOUNT, 0, 0);
    RECT rc;
    GetClientRect(g_log_box, &rc);
    const int ih = std::max(1, (int)SendMessageW(g_log_box, LB_GETITEMHEIGHT, 0, 0));
    const int top = (int)SendMessageW(g_log_box, LB_GETTOPINDEX, 0, 0);
    const bool at_bottom = top + rc.bottom / ih >= n - 1;
    HDC dc = GetDC(g_log_box);
    SendMessageW(g_log_box, WM_SETREDRAW, FALSE, 0);
    for (const std::string& l : lines) {
        const std::wstring w = widen(l);
        SendMessageW(g_log_box, LB_ADDSTRING, 0, (LPARAM)w.c_str());
        g_log_extent = std::max(g_log_extent, text_width(dc, g_font_mono, w) + S(8));
        if (++n > 3000) SendMessageW(g_log_box, LB_DELETESTRING, 0, 0), n--;
    }
    ReleaseDC(g_log_box, dc);
    SendMessageW(g_log_box, LB_SETHORIZONTALEXTENT, g_log_extent, 0);
    if (at_bottom) SendMessageW(g_log_box, LB_SETTOPINDEX, n - 1, 0);
    SendMessageW(g_log_box, WM_SETREDRAW, TRUE, 0);
    InvalidateRect(g_log_box, nullptr, TRUE);
}

// ------------------------------------------------------------------ tray
static bool g_in_tray = false;
static void tray_tip(NOTIFYICONDATAW& n) {
    EngineStatus st = g_engine.status();
    std::wstring tip = L"Pearl Miner — " + (g_busy && st.hashrate > 0 ? fmt_rate(st.hashrate) : std::wstring(g_busy ? L"starting" : L"stopped"));
    wcsncpy_s(n.szTip, tip.c_str(), _TRUNCATE);
}
static UINT g_taskbar_created = 0;   // broadcast when Explorer (re)starts: the icon must be added again
static bool tray_update(DWORD msg) {
    NOTIFYICONDATAW n{};
    n.cbSize = sizeof n;
    n.hWnd = g_wnd;
    n.uID = 1;
    n.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
    n.uCallbackMessage = WM_APP_TRAY;
    n.hIcon = g_icon_small;
    tray_tip(n);
    return Shell_NotifyIconW(msg, &n) != FALSE;
}
static void to_tray() {
    if (g_in_tray) return;
    if (!tray_update(NIM_ADD)) return;   // no notification area (no shell): stay a normal minimized window
    g_in_tray = true;
    ShowWindow(g_wnd, SW_HIDE);
}
static void from_tray() {
    if (g_in_tray) tray_update(NIM_DELETE);
    g_in_tray = false;
    ShowWindow(g_wnd, SW_SHOW);
    ShowWindow(g_wnd, SW_RESTORE);
    SetForegroundWindow(g_wnd);
}

// ------------------------------------------------------------------ actions
static void open_settings();
static bool g_quitting = false;

static void update_buttons() {
    HWND b = GetDlgItem(g_wnd, ID_START);
    const wchar_t* t = !g_busy ? L"▶  Start mining" : g_want ? L"■  Stop mining" : L"Stopping…";
    wchar_t cur[64];
    GetWindowTextW(b, cur, 64);
    if (wcscmp(cur, t)) SetWindowTextW(b, t);
    EnableWindow(b, (!g_busy && g_gpu.supported) || (g_busy && g_want));
    EnableWindow(GetDlgItem(g_wnd, ID_SETTINGS), !g_busy && !g_swnd);
}

static void start_mining() {
    if (g_busy || !g_gpu.supported) return;
    if (!gui::validate_address(g_settings.address).empty()) {
        logf("set a valid payout address first (Settings)");
        open_settings();
        return;
    }
    if (g_control.joinable()) g_control.join();
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_stop_text.clear();
    }
    g_run = g_settings;
    g_rates.clear();
    g_started_ms = GetTickCount64();
    g_uptime_ms = 0;
    g_socks_ok = false;
    g_want = true;
    g_busy = true;
    g_stage = (int)Stage::TorStarting;
    g_control = std::thread(control_thread, g_run);
    update_buttons();
}
static void stop_mining() {
    if (!g_busy || !g_want) return;
    g_want = false;   // the control thread stops the engine and Tor
    logf("stopping");
    update_buttons();
}

// Developer hook: with PEARL_SNAPSHOT_DIR=<dir> set, the client areas of the
// main and settings windows are rendered into <dir>\main.bmp / settings.bmp
// every 5 s (for documentation, and for tests on machines without a visible
// desktop, where screen capture does not work).
static void snapshot(HWND w, const std::wstring& path) {
    RECT cr;
    GetClientRect(w, &cr);
    const int width = cr.right, height = cr.bottom;
    if (width <= 0 || height <= 0) return;
    BITMAPINFO bi{};
    bi.bmiHeader.biSize = sizeof bi.bmiHeader;
    bi.bmiHeader.biWidth = width;
    bi.bmiHeader.biHeight = height;   // bottom-up, as stored in a .bmp file
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    void* bits = nullptr;
    HDC screen = GetDC(nullptr);
    HDC dc = CreateCompatibleDC(screen);
    HBITMAP bmp = CreateDIBSection(screen, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
    ReleaseDC(nullptr, screen);
    if (!bmp) {
        DeleteDC(dc);
        return;
    }
    HGDIOBJ old = SelectObject(dc, bmp);
    SendMessageW(w, WM_PRINTCLIENT, (WPARAM)dc, PRF_CLIENT | PRF_ERASEBKGND);
    for (HWND c = GetWindow(w, GW_CHILD); c; c = GetWindow(c, GW_HWNDNEXT)) {
        RECT r;
        GetWindowRect(c, &r);
        MapWindowPoints(nullptr, w, (POINT*)&r, 2);
        POINT org;
        SetViewportOrgEx(dc, r.left, r.top, &org);
        SendMessageW(c, WM_PRINT, (WPARAM)dc, PRF_CLIENT | PRF_NONCLIENT | PRF_ERASEBKGND | PRF_CHILDREN);
        SetViewportOrgEx(dc, org.x, org.y, nullptr);
    }
    GdiFlush();
    BITMAPFILEHEADER fh{};
    fh.bfType = 0x4D42;
    fh.bfOffBits = sizeof fh + sizeof bi.bmiHeader;
    fh.bfSize = fh.bfOffBits + (DWORD)width * height * 4;
    HANDLE f = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f != INVALID_HANDLE_VALUE) {
        DWORD n;
        WriteFile(f, &fh, sizeof fh, &n, nullptr);
        WriteFile(f, &bi.bmiHeader, sizeof bi.bmiHeader, &n, nullptr);
        WriteFile(f, bits, (DWORD)width * height * 4, &n, nullptr);
        CloseHandle(f);
    }
    SelectObject(dc, old);
    DeleteObject(bmp);
    DeleteDC(dc);
}
static void maybe_snapshot() {
    static const char* dir = getenv("PEARL_SNAPSHOT_DIR");
    static ULONGLONG last = 0;
    if (!dir || GetTickCount64() - last < 5000) return;
    last = GetTickCount64();
    snapshot(g_wnd, widen(dir) + L"\\main.bmp");
    if (g_swnd) snapshot(g_swnd, widen(dir) + L"\\settings.bmp");
}

static void refresh() {
    maybe_snapshot();
    append_log_lines();
    if (g_busy) {
        EngineStatus st = g_engine.status();
        const ULONGLONG now = GetTickCount64();
        g_uptime_ms = now - g_started_ms;
        if ((Stage)g_stage.load() == Stage::Engine) {
            g_rates.push_back({now, st.hashes});
            while (g_rates.size() > 2 && now - g_rates.front().ms > 65000) g_rates.pop_front();
        }
    }
    RECT r{0, 0, 0, g_lay.log_head.bottom};
    RECT cr;
    GetClientRect(g_wnd, &cr);
    r.right = cr.right;
    InvalidateRect(g_wnd, &r, FALSE);
    update_buttons();
    if (g_in_tray) tray_update(NIM_MODIFY);
}

static LRESULT CALLBACK wnd_proc(HWND wnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == g_taskbar_created && g_taskbar_created) {
        if (g_in_tray && !tray_update(NIM_ADD)) from_tray();
        return 0;
    }
    switch (msg) {
        case WM_CREATE: {
            g_wnd = wnd;
            g_taskbar_created = RegisterWindowMessageW(L"TaskbarCreated");
            g_dpi = GetDpiForWindow(wnd);
            load_fonts();
            SendMessageW(wnd, WM_SETICON, ICON_BIG, (LPARAM)g_icon_big);
            SendMessageW(wnd, WM_SETICON, ICON_SMALL, (LPARAM)g_icon_small);
            apply_window_theme(wnd);
            make(wnd, L"BUTTON", L"", BS_OWNERDRAW | WS_TABSTOP, ID_START);
            make(wnd, L"BUTTON", L"Settings", BS_OWNERDRAW | WS_TABSTOP, ID_SETTINGS);
            make(wnd, L"BUTTON", L"Copy log", BS_OWNERDRAW | WS_TABSTOP, ID_COPY);
            g_log_box = make(wnd, L"LISTBOX", L"",
                             WS_BORDER | WS_VSCROLL | WS_HSCROLL | WS_TABSTOP | LBS_NOINTEGRALHEIGHT | LBS_EXTENDEDSEL | LBS_WANTKEYBOARDINPUT | LBS_NOTIFY,
                             ID_LOG, 0);
            EnumChildWindows(wnd, theme_child_cb, 0);
            layout_main();
            SetTimer(wnd, ID_TIMER, 500, nullptr);
            update_buttons();
            return 0;
        }
        case WM_SIZE:
            if (wp == SIZE_MINIMIZED) {
                if (g_settings.minimize_to_tray) to_tray();
                return 0;
            }
            layout_main();
            return 0;
        case WM_GETMINMAXINFO: {
            auto* mm = (MINMAXINFO*)lp;
            RECT r{0, 0, S(560), S(500)};
            AdjustWindowRectExForDpi(&r, WS_OVERLAPPEDWINDOW, FALSE, 0, g_dpi);
            mm->ptMinTrackSize = {r.right - r.left, r.bottom - r.top};
            return 0;
        }
        case WM_DPICHANGED: {
            g_dpi = HIWORD(wp);
            load_fonts();
            SendMessageW(wnd, WM_SETICON, ICON_BIG, (LPARAM)g_icon_big);
            SendMessageW(wnd, WM_SETICON, ICON_SMALL, (LPARAM)g_icon_small);
            const RECT* r = (const RECT*)lp;
            SetWindowPos(wnd, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top, SWP_NOZORDER | SWP_NOACTIVATE);
            g_log_extent = 0;
            layout_main();
            return 0;
        }
        case WM_SETTINGCHANGE:
            if (lp && !wcscmp((const wchar_t*)lp, L"ImmersiveColorSet")) {
                load_theme();
                apply_window_theme(wnd);
                EnumChildWindows(wnd, theme_child_cb, 0);
                if (g_swnd) {
                    apply_window_theme(g_swnd);
                    EnumChildWindows(g_swnd, theme_child_cb, 0);
                    InvalidateRect(g_swnd, nullptr, TRUE);
                }
                InvalidateRect(wnd, nullptr, TRUE);
            }
            return 0;
        case WM_ERASEBKGND:
            return 1;
        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC dc = BeginPaint(wnd, &ps);
            paint_main(dc);
            EndPaint(wnd, &ps);
            return 0;
        }
        case WM_PRINTCLIENT:   // PrintWindow / screen readers / animations
            paint_main((HDC)wp);
            return 0;
        case WM_DRAWITEM:
            draw_button((const DRAWITEMSTRUCT*)lp);
            return TRUE;
        case WM_CTLCOLORLISTBOX:
            SetTextColor((HDC)wp, P.text);
            SetBkColor((HDC)wp, P.card);
            return (LRESULT)g_br_card;
        case WM_VKEYTOITEM:
            if ((HWND)lp == g_log_box && (GetKeyState(VK_CONTROL) & 0x8000)) {
                if (LOWORD(wp) == 'C') {
                    copy_log(true);
                    return -2;
                }
                if (LOWORD(wp) == 'A') {
                    SendMessageW(g_log_box, LB_SELITEMRANGEEX, 0, SendMessageW(g_log_box, LB_GETCOUNT, 0, 0) - 1);
                    return -2;
                }
            }
            return -1;
        case WM_CONTEXTMENU:
            if ((HWND)wp == g_log_box) {
                HMENU m = CreatePopupMenu();
                AppendMenuW(m, MF_STRING, ID_M_COPY_SEL, L"Copy selected lines\tCtrl+C");
                AppendMenuW(m, MF_STRING, ID_M_COPY_ALL, L"Copy all");
                AppendMenuW(m, MF_SEPARATOR, 0, nullptr);
                AppendMenuW(m, MF_STRING, ID_M_CLEAR, L"Clear");
                POINT pt{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
                if (pt.x == -1) GetCursorPos(&pt);
                TrackPopupMenu(m, TPM_RIGHTBUTTON, pt.x, pt.y, 0, wnd, nullptr);
                DestroyMenu(m);
                return 0;
            }
            break;
        case WM_COMMAND:
            switch (LOWORD(wp)) {
                case ID_START:
                case ID_M_TOGGLE:
                    if (g_busy) stop_mining();
                    else start_mining();
                    return 0;
                case ID_SETTINGS:
                    open_settings();
                    return 0;
                case ID_COPY:
                    copy_log(true);
                    return 0;
                case ID_M_COPY_SEL:
                    copy_log(true);
                    return 0;
                case ID_M_COPY_ALL:
                    copy_log(false);
                    return 0;
                case ID_M_CLEAR:
                    SendMessageW(g_log_box, LB_RESETCONTENT, 0, 0);
                    g_log_extent = 0;
                    SendMessageW(g_log_box, LB_SETHORIZONTALEXTENT, 0, 0);
                    return 0;
                case ID_M_SHOW:
                    from_tray();
                    return 0;
                case ID_M_EXIT:
                    from_tray();
                    PostMessageW(wnd, WM_CLOSE, 0, 0);
                    return 0;
            }
            return 0;
        case WM_APP_TRAY:
            if (LOWORD(lp) == WM_LBUTTONUP || LOWORD(lp) == WM_LBUTTONDBLCLK) from_tray();
            else if (LOWORD(lp) == WM_RBUTTONUP) {
                HMENU m = CreatePopupMenu();
                AppendMenuW(m, MF_STRING, ID_M_SHOW, L"Show Pearl Miner");
                AppendMenuW(m, MF_STRING | ((!g_busy && !g_gpu.supported) || (g_busy && !g_want) ? MF_GRAYED : 0), ID_M_TOGGLE,
                            g_busy ? L"Stop mining" : L"Start mining");
                AppendMenuW(m, MF_SEPARATOR, 0, nullptr);
                AppendMenuW(m, MF_STRING, ID_M_EXIT, L"Exit");
                POINT pt;
                GetCursorPos(&pt);
                SetForegroundWindow(wnd);
                TrackPopupMenu(m, TPM_RIGHTBUTTON, pt.x, pt.y, 0, wnd, nullptr);
                DestroyMenu(m);
            }
            return 0;
        case WM_TIMER:
            if (wp == ID_TIMER) refresh();
            else if (wp == ID_QUIT_TIMER) {
                // The engine did not stop in time (a connection through Tor can take a
                // while to time out): leave anyway. Tor is in a job object and ends with us.
                remove_session_dir();
                ExitProcess(0);
            }
            return 0;
        case WM_APP_AFTER_SHOW: {
            // First launch: ask for the address. Otherwise honour "start on launch".
            const bool valid = gui::validate_address(g_settings.address).empty();
            if (!valid) open_settings();
            else if (wp || g_settings.start_on_launch) start_mining();
            return 0;
        }
        case WM_APP_STOPPED: {
            if (g_control.joinable()) g_control.join();
            std::string why;
            {
                std::lock_guard<std::mutex> lk(g_mu);
                why = g_stop_text;
            }
            if (why.empty()) logf("stopped");
            else logf("mining stopped: %s", why.c_str());
            refresh();
            if (g_quitting) DestroyWindow(wnd);
            return 0;
        }
        case WM_CLOSE:
            if (g_busy) {
                // Stop first (off this thread), close when the control thread reports back.
                g_quitting = true;
                stop_mining();
                ShowWindow(wnd, SW_HIDE);
                if (g_in_tray) tray_update(NIM_DELETE), g_in_tray = false;
                SetTimer(wnd, ID_QUIT_TIMER, 20000, nullptr);
                return 0;
            }
            DestroyWindow(wnd);
            return 0;
        case WM_DESTROY:
            if (g_in_tray) tray_update(NIM_DELETE);
            g_mon.stop();
            g_tor.stop();
            remove_session_dir();
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(wnd, msg, wp, lp);
}

// ------------------------------------------------------------------ settings window
static bool g_hint_ok = true;

static std::wstring ctl_text(HWND parent, int id) {
    wchar_t buf[512] = {0};   // stays empty if there is no such control
    GetDlgItemTextW(parent, id, buf, 512);
    return buf;
}
static std::string trimmed(const std::wstring& w) {
    std::string s = narrow(w);
    while (!s.empty() && isspace((unsigned char)s.back())) s.pop_back();
    while (!s.empty() && isspace((unsigned char)s.front())) s.erase(0, 1);
    return s;
}
static void settings_validate_hint() {
    const std::string a = trimmed(ctl_text(g_swnd, ID_S_ADDRESS));
    std::string why = gui::validate_address(a);
    g_hint_ok = why.empty();
    std::wstring hint;
    if (a.empty()) hint = L"Required. Payouts go to this address.";
    else if (g_hint_ok) hint = gui::is_pearl_address(a) ? L"✓ Valid Pearl address" : L"✓ Kryptex account name";
    else hint = widen(why);
    SetDlgItemTextW(g_swnd, ID_S_HINT, hint.c_str());
    EnableWindow(GetDlgItem(g_swnd, ID_S_SOCKS), IsDlgButtonChecked(g_swnd, ID_S_SOCKS_MODE) == BST_CHECKED);
}
static void layout_settings() {
    const int m = S(18), w = S(500) - 2 * m;
    struct Pos {
        int id, x, y, w, h;
    } pos[] = {
        {ID_S_ADDRESS, m, S(40), w, S(26)},          {ID_S_HINT, m, S(70), w, S(20)},
        {ID_S_WORKER, m, S(120), S(200), S(26)},     {ID_S_EMBEDDED, m, S(180), w, S(22)},
        {ID_S_SOCKS_MODE, m, S(206), S(210), S(22)}, {ID_S_SOCKS, m + S(214), S(204), S(160), S(26)},
        {ID_S_AUTOSTART, m, S(264), w, S(22)},       {ID_S_TRAY, m, S(290), w, S(22)},
        {ID_S_NOTE, m, S(324), w, S(36)},            {ID_S_SAVE, S(500) - m - S(200), S(370), S(96), S(32)},
        {ID_S_CANCEL, S(500) - m - S(96), S(370), S(96), S(32)},
    };
    for (const Pos& p : pos) {
        HWND c = GetDlgItem(g_swnd, p.id);
        SetWindowPos(c, nullptr, p.x, p.y, p.w, p.h, SWP_NOZORDER);
        SendMessageW(c, WM_SETFONT, (WPARAM)(p.id == ID_S_NOTE || p.id == ID_S_HINT ? g_font_small : g_font), FALSE);
    }
    InvalidateRect(g_swnd, nullptr, TRUE);
}
static void settings_close() {
    EnableWindow(g_wnd, TRUE);
    DestroyWindow(g_swnd);
    g_swnd = nullptr;
    SetForegroundWindow(g_wnd);
    update_buttons();
    InvalidateRect(g_wnd, nullptr, FALSE);
}
static void settings_save() {
    gui::Settings s = g_settings;
    s.address = trimmed(ctl_text(g_swnd, ID_S_ADDRESS));
    s.worker = trimmed(ctl_text(g_swnd, ID_S_WORKER));
    s.tor_mode = IsDlgButtonChecked(g_swnd, ID_S_SOCKS_MODE) == BST_CHECKED ? gui::TorMode::LocalSocks : gui::TorMode::Embedded;
    s.socks = trimmed(ctl_text(g_swnd, ID_S_SOCKS));
    s.start_on_launch = IsDlgButtonChecked(g_swnd, ID_S_AUTOSTART) == BST_CHECKED;
    s.minimize_to_tray = IsDlgButtonChecked(g_swnd, ID_S_TRAY) == BST_CHECKED;
    std::string why = gui::validate_address(s.address);
    int focus = ID_S_ADDRESS;
    if (why.empty()) why = gui::validate_worker(s.worker), focus = ID_S_WORKER;
    if (why.empty() && s.tor_mode == gui::TorMode::LocalSocks) why = gui::validate_socks(s.socks), focus = ID_S_SOCKS;
    if (!why.empty()) {
        MessageBoxW(g_swnd, widen(why).c_str(), L"Pearl Miner", MB_ICONWARNING);
        SetFocus(GetDlgItem(g_swnd, focus));
        return;
    }
    g_settings = s;
    if (!gui::save_settings(g_settings_file, g_settings)) logf("could not write the settings file");
    settings_close();
}
static LRESULT CALLBACK settings_proc(HWND wnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_CREATE: {
            g_swnd = wnd;
            apply_window_theme(wnd);
            auto mk = [&](const wchar_t* cls, const wchar_t* text, DWORD style, int id, DWORD ex = 0) { return make(wnd, cls, text, style, id, ex); };
            mk(L"EDIT", widen(g_settings.address).c_str(), ES_AUTOHSCROLL | WS_TABSTOP | WS_BORDER, ID_S_ADDRESS);
            mk(L"STATIC", L"", SS_LEFT | SS_NOPREFIX, ID_S_HINT);
            mk(L"EDIT", widen(g_settings.worker).c_str(), ES_AUTOHSCROLL | WS_TABSTOP | WS_BORDER, ID_S_WORKER);
            SendDlgItemMessageW(wnd, ID_S_WORKER, EM_SETLIMITTEXT, 32, 0);
            mk(L"BUTTON", L"Built-in Tor through WebTunnel bridges (recommended)", BS_AUTORADIOBUTTON | WS_TABSTOP | WS_GROUP, ID_S_EMBEDDED);
            mk(L"BUTTON", L"Existing Tor SOCKS5 proxy:", BS_AUTORADIOBUTTON, ID_S_SOCKS_MODE);
            mk(L"EDIT", widen(g_settings.socks).c_str(), ES_AUTOHSCROLL | WS_TABSTOP | WS_BORDER | WS_GROUP, ID_S_SOCKS);
            mk(L"BUTTON", L"Start mining when Pearl Miner opens", BS_AUTOCHECKBOX | WS_TABSTOP, ID_S_AUTOSTART);
            mk(L"BUTTON", L"Minimize to the notification area", BS_AUTOCHECKBOX | WS_TABSTOP, ID_S_TRAY);
            mk(L"STATIC", L"Pool traffic always goes through Tor; if Tor stops, mining stops. Settings are saved in %APPDATA%\\PearlMiner\\settings.ini.",
               SS_LEFT | SS_NOPREFIX, ID_S_NOTE);
            mk(L"BUTTON", L"Save", BS_OWNERDRAW | WS_TABSTOP, ID_S_SAVE);
            mk(L"BUTTON", L"Cancel", BS_OWNERDRAW | WS_TABSTOP, ID_S_CANCEL);
            CheckDlgButton(wnd, g_settings.tor_mode == gui::TorMode::LocalSocks ? ID_S_SOCKS_MODE : ID_S_EMBEDDED, BST_CHECKED);
            CheckDlgButton(wnd, ID_S_AUTOSTART, g_settings.start_on_launch ? BST_CHECKED : BST_UNCHECKED);
            CheckDlgButton(wnd, ID_S_TRAY, g_settings.minimize_to_tray ? BST_CHECKED : BST_UNCHECKED);
            SendDlgItemMessageW(wnd, ID_S_ADDRESS, EM_SETCUEBANNER, TRUE, (LPARAM)L"prl1...");
            SendDlgItemMessageW(wnd, ID_S_WORKER, EM_SETCUEBANNER, TRUE, (LPARAM)L"rig1");
            EnumChildWindows(wnd, theme_child_cb, 0);
            layout_settings();
            settings_validate_hint();
            return 0;
        }
        case WM_DPICHANGED: {
            const RECT* r = (const RECT*)lp;
            SetWindowPos(wnd, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top, SWP_NOZORDER | SWP_NOACTIVATE);
            layout_settings();
            return 0;
        }
        case WM_ERASEBKGND: {
            RECT r;
            GetClientRect(wnd, &r);
            FillRect((HDC)wp, &r, g_br_bg);
            return 1;
        }
        case WM_PAINT:
        case WM_PRINTCLIENT: {
            PAINTSTRUCT ps;
            HDC dc = msg == WM_PAINT ? BeginPaint(wnd, &ps) : (HDC)wp;
            if (msg == WM_PRINTCLIENT) {
                RECT r;
                GetClientRect(wnd, &r);
                FillRect(dc, &r, g_br_bg);
            }
            SetBkMode(dc, TRANSPARENT);
            const int m = S(18);
            text_at(dc, g_font_bold, P.text, L"Payout address (prl1…) or Kryptex account", {m, S(16), S(482), S(38)});
            text_at(dc, g_font_bold, P.text, L"Worker name", {m, S(96), S(482), S(118)});
            text_at(dc, g_font_bold, P.text, L"Tor connection", {m, S(156), S(482), S(178)});
            text_at(dc, g_font_bold, P.text, L"Behaviour", {m, S(240), S(482), S(262)});
            if (msg == WM_PAINT) EndPaint(wnd, &ps);
            return 0;
        }
        case WM_CTLCOLORSTATIC: {
            HDC dc = (HDC)wp;
            const int id = GetDlgCtrlID((HWND)lp);
            SetBkColor(dc, P.bg);
            SetTextColor(dc, id == ID_S_HINT ? (g_hint_ok ? P.green : P.red) : id == ID_S_NOTE ? P.dim : P.text);
            if (id == ID_S_HINT && trimmed(ctl_text(wnd, ID_S_ADDRESS)).empty()) SetTextColor(dc, P.dim);
            return (LRESULT)g_br_bg;
        }
        case WM_CTLCOLOREDIT: {
            HDC dc = (HDC)wp;
            SetTextColor(dc, P.text);
            SetBkColor(dc, P.card);
            return (LRESULT)g_br_card;
        }
        case WM_DRAWITEM: {
            // Save is the primary button.
            auto* d = (DRAWITEMSTRUCT*)lp;
            const bool pressed = d->itemState & ODS_SELECTED;
            wchar_t text[32];
            GetWindowTextW(d->hwndItem, text, 32);
            const bool primary = d->CtlID == ID_S_SAVE;
            COLORREF fill = primary ? P.accent : P.card;
            if (pressed) fill = RGB(GetRValue(fill) * 85 / 100, GetGValue(fill) * 85 / 100, GetBValue(fill) * 85 / 100);
            FillRect(d->hDC, &d->rcItem, g_br_bg);
            fill_round(d->hDC, d->rcItem, fill, (d->itemState & ODS_FOCUS) ? P.accent : primary ? fill : P.border, S(8));
            SetBkMode(d->hDC, TRANSPARENT);
            text_at(d->hDC, primary ? g_font_bold : g_font, primary ? (g_dark ? P.accent_text : RGB(255, 255, 255)) : P.text, text, d->rcItem,
                    DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            return TRUE;
        }
        case WM_COMMAND:
            switch (LOWORD(wp)) {
                case ID_S_ADDRESS:
                    if (HIWORD(wp) == EN_CHANGE) {
                        settings_validate_hint();
                        InvalidateRect(GetDlgItem(wnd, ID_S_HINT), nullptr, TRUE);
                    }
                    return 0;
                case ID_S_EMBEDDED:
                case ID_S_SOCKS_MODE:
                    settings_validate_hint();
                    return 0;
                case ID_S_SAVE:
                case IDOK:
                    settings_save();
                    return 0;
                case ID_S_CANCEL:
                case IDCANCEL:
                    settings_close();
                    return 0;
            }
            return 0;
        case WM_CLOSE:
            settings_close();
            return 0;
    }
    return DefWindowProcW(wnd, msg, wp, lp);
}
static void open_settings() {
    if (g_swnd) {
        SetForegroundWindow(g_swnd);
        return;
    }
    if (g_busy) return;   // settings apply to the next start; changing them while mining is not offered
    if (g_in_tray) from_tray();
    const DWORD style = WS_POPUP | WS_CAPTION | WS_SYSMENU;
    RECT r{0, 0, S(500), S(418)};
    AdjustWindowRectExForDpi(&r, style, FALSE, WS_EX_DLGMODALFRAME, g_dpi);
    RECT pr;
    GetWindowRect(g_wnd, &pr);
    const int w = r.right - r.left, h = r.bottom - r.top;
    const int x = pr.left + ((pr.right - pr.left) - w) / 2, y = pr.top + S(40);
    EnableWindow(g_wnd, FALSE);
    CreateWindowExW(WS_EX_DLGMODALFRAME, L"PearlMinerSettings", L"Pearl Miner — Settings", style | WS_VISIBLE, x, y, w, h, g_wnd, nullptr,
                    GetModuleHandleW(nullptr), nullptr);
    SetFocus(GetDlgItem(g_swnd, ID_S_ADDRESS));
}

// ------------------------------------------------------------------ CLI modes (no window)
static int selfcheck(const std::string& report) {
    std::ofstream out(widen(report).c_str(), std::ios::trunc);
    auto say = [&](const std::string& s) { out << s << "\n" << std::flush; };
    set_log_sink([&](const std::string& s) { say(s); });
    int rc = 1;
    try {
        GpuInfo g = query_gpu();
        say("gpu: found=" + std::to_string(g.found) + " name=" + g.name + " cc=" + std::to_string(g.major) + "." + std::to_string(g.minor) +
            " kernel=" + kernel_name(g.kernel) + " note=" + g.note + g.error);
        net::TorOptions opt = prepare_tor();
        say("tor files: " + opt.tor_exe + " | bridges=" + std::to_string(opt.bridges.size()));
        net::TorProcess tor;
        tor.start_and_wait(opt, nullptr);
        say("tor: bootstrapped 100% on port " + std::to_string(tor.socks_port()));
        std::string detail;
        bool ok = false;   // a single Tor exit can fail: try a few circuits, as the engine does
        for (int attempt = 0; attempt < 3 && !ok; attempt++) ok = check_tor_exit(net::ProxyConfig{"127.0.0.1", tor.socks_port()}, detail);
        say(std::string("tor exit check: ") + (ok ? "ok " : "FAILED ") + detail);
        // Kill switch: stop Tor, then the same check must fail.
        tor.stop();
        std::string after;
        bool leak = check_tor_exit(net::ProxyConfig{"127.0.0.1", tor.socks_port()}, after);
        say(std::string("after Tor stop: ") + (leak ? "STILL CONNECTED (bad)" : "no connection possible (" + after + ")"));
        rc = ok && !leak ? 0 : 1;
    } catch (const std::exception& e) {
        say(std::string("FAILED: ") + e.what());
    }
    say(rc == 0 ? "SELFCHECK: ok" : "SELFCHECK: FAILED");
    set_log_sink(nullptr);
    return rc;
}

static int selftest(const std::string& dir) {
    std::ofstream out(widen(dir + "\\report.txt").c_str(), std::ios::trunc);
    std::mutex out_mu;
    auto say = [&](const std::string& s) {
        std::lock_guard<std::mutex> lk(out_mu);
        out << s << "\n" << std::flush;
    };
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_log_tee = say;   // captured stderr (hand-SASS loader) goes to the report too
    }
    set_log_sink(say);
    int rc = 1;
    try {
        g_gpu = query_gpu();
        say("gpu: " + (g_gpu.found ? g_gpu.name + " (cc " + std::to_string(g_gpu.major) + "." + std::to_string(g_gpu.minor) + ", " + g_gpu.note + ")" : g_gpu.error));
        setup_hand_cubin();
        say("gemm kernel: " + g_kernel_text);
        rc = run_selftest(dir, GpuKernel::Auto, 0, 0, 0, say);
    } catch (const std::exception& e) {
        say(std::string("FAILED: ") + e.what());
    }
    fflush(stderr);
    Sleep(200);   // let the stderr reader flush its last lines
    say(rc == 0 ? "SELFTEST: ok" : "SELFTEST: FAILED");
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_log_tee = nullptr;
    }
    set_log_sink(nullptr);
    return rc;
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int show) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);   // also in the manifest
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
    remove_leftovers();
    capture_stdio();

    if (argc >= 3 && !wcscmp(argv[1], L"--selfcheck")) {
        const int rc = selfcheck(narrow(argv[2]));
        remove_session_dir();
        return rc;
    }
    if (argc >= 3 && !wcscmp(argv[1], L"--selftest")) {
        const int rc = selftest(narrow(argv[2]));
        remove_session_dir();
        return rc;
    }

    g_settings_file = gui::settings_path();
    bool autostart = false;
    std::string cli_address, cli_worker;
    for (int i = 1; i < argc; i++) {
        if (!wcscmp(argv[i], L"--settings") && i + 1 < argc) g_settings_file = argv[++i];
        else if (!wcscmp(argv[i], L"--autostart") && i + 1 < argc) {
            autostart = true;
            cli_address = narrow(argv[++i]);
            if (i + 1 < argc && argv[i + 1][0] != L'-') cli_worker = narrow(argv[++i]);
        }
    }
    g_settings = gui::load_settings(g_settings_file);
    if (autostart) {   // this run only: not written to the settings file unless saved from Settings
        g_settings.address = cli_address;
        if (!cli_worker.empty()) g_settings.worker = cli_worker;
    }

    INITCOMMONCONTROLSEX icc{sizeof icc, ICC_STANDARD_CLASSES};
    InitCommonControlsEx(&icc);
    set_log_sink(push_log);
    load_theme();
    g_gpu = query_gpu();
    setup_hand_cubin();
    if (g_gpu.found) {
        logf("GPU: %s (compute capability %d.%d) - %s", g_gpu.name.c_str(), g_gpu.major, g_gpu.minor, g_gpu.note.c_str());
        char bus[32] = {};
        g_mon.start(cudaDeviceGetPCIBusId(bus, sizeof bus, 0) == 0 ? bus : "");
    } else {
        logf("no usable CUDA GPU: %s", g_gpu.error.c_str());
        g_mon.start("");
    }
    std::string kernel_text;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        kernel_text = g_kernel_text;
    }
    if (!kernel_text.empty()) logf("gemm kernel: %s", kernel_text.c_str());

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof wc;
    wc.lpfnWndProc = wnd_proc;
    wc.hInstance = inst;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = nullptr;
    wc.lpszClassName = L"PearlMinerWindow";
    wc.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(IDI_APP));
    wc.hIconSm = wc.hIcon;
    RegisterClassExW(&wc);
    WNDCLASSEXW sc = wc;
    sc.lpfnWndProc = settings_proc;
    sc.lpszClassName = L"PearlMinerSettings";
    RegisterClassExW(&sc);

    // Initial size for the DPI of the primary monitor; WM_DPICHANGED adjusts it on other monitors.
    g_dpi = GetDpiForSystem();
    RECT r{0, 0, S(640), S(640)};
    const DWORD style = WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN;
    AdjustWindowRectExForDpi(&r, style, FALSE, 0, g_dpi);
    HWND wnd = CreateWindowExW(0, wc.lpszClassName, L"Pearl Miner", style, CW_USEDEFAULT, CW_USEDEFAULT, r.right - r.left, r.bottom - r.top,
                               nullptr, nullptr, inst, nullptr);
    ShowWindow(wnd, show);
    UpdateWindow(wnd);
    PostMessageW(wnd, WM_APP_AFTER_SHOW, autostart ? 1 : 0, 0);

    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        if (g_swnd && IsDialogMessageW(g_swnd, &msg)) continue;
        if (!g_swnd && IsDialogMessageW(wnd, &msg)) continue;
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    g_mon.stop();
    WSACleanup();
    return 0;
}
