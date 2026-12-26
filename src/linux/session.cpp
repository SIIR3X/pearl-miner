#include "session.h"

#include <dirent.h>
#include <fcntl.h>
#include <ftw.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <vector>

#include <openssl/evp.h>

#include "embedded.h"

namespace plinux {

// ------------------------------------------------------------------ hashing
std::string sha256_hex(const void* data, size_t size) {
    unsigned char md[EVP_MAX_MD_SIZE];
    unsigned int n = 0;
    if (EVP_Digest(data, size, md, &n, EVP_sha256(), nullptr) != 1) return "";
    static const char* hex = "0123456789abcdef";
    std::string s;
    for (unsigned i = 0; i < n; i++) {
        s += hex[md[i] >> 4];
        s += hex[md[i] & 15];
    }
    return s;
}

std::string sha256_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return sha256_hex(b.data(), b.size());
}

// ------------------------------------------------------------------ directories
static const char* const PREFIX = "pearl-miner-";

static int rm_entry(const char* p, const struct stat*, int, struct FTW*) {
    ::remove(p);   // unlink or rmdir; symbolic links are removed, never followed (FTW_PHYS)
    return 0;
}
void remove_tree(const std::string& path) { nftw(path.c_str(), rm_entry, 16, FTW_DEPTH | FTW_PHYS); }

// Candidate parent directories, in order of preference.
static std::vector<std::string> roots() {
    std::vector<std::string> r;
    auto add = [&](const char* p, const char* sub = nullptr) {
        if (!p || p[0] != '/') return;
        std::string s = p;
        while (s.size() > 1 && s.back() == '/') s.pop_back();
        if (sub) s += sub;
        for (const std::string& x : r)
            if (x == s) return;
        r.push_back(s);
    };
    add(getenv("TMPDIR"));
    add("/tmp");
    add(getenv("XDG_RUNTIME_DIR"));
    add(getenv("HOME"), "/.cache");
    return r;
}

static bool usable_root(const std::string& root) {
    struct statvfs v;
    if (statvfs(root.c_str(), &v) != 0) return false;
    if (v.f_flag & ST_NOEXEC) return false;   // Tor could not be executed from there
    return access(root.c_str(), W_OK | X_OK) == 0;
}

static std::mutex g_mu;
static std::string g_dir;
static int g_lock = -1;

std::string Session::dir() {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_dir.empty()) return g_dir;
    std::string tried;
    for (const std::string& root : roots()) {
        if (root.find("/.cache") != std::string::npos) mkdir(root.c_str(), 0700);
        if (!usable_root(root)) {
            tried += (tried.empty() ? "" : ", ") + root;
            continue;
        }
        std::string tmpl = root + "/" + PREFIX + "XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        if (!mkdtemp(buf.data())) {   // mkdtemp creates the directory with mode 0700
            tried += (tried.empty() ? "" : ", ") + root;
            continue;
        }
        const std::string d = buf.data();
        g_lock = open((d + "/lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (g_lock >= 0) flock(g_lock, LOCK_EX);
        g_dir = d;
        return g_dir;
    }
    throw std::runtime_error("cannot create a private directory for Tor (tried " + tried +
                             "; set TMPDIR to a writable directory that allows executing programs)");
}

std::string Session::extract(const std::string& name) {
    const EmbeddedFile* f = find_embedded(name);
    if (!f) throw std::runtime_error(name + " is not embedded in this build");
    const std::string d = dir();
    std::string path = d + "/" + name;
    // Sub-directories (e.g. "tor/").
    for (size_t p = d.size() + 1; (p = path.find('/', p)) != std::string::npos; p++) mkdir(path.substr(0, p).c_str(), 0700);
    struct stat st;
    if (lstat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && (size_t)st.st_size == f->size() && sha256_file(path) == f->sha256)
        return path;   // already unpacked in this session
    unlink(path.c_str());
    const int fd = open(path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, f->mode & 0700);
    if (fd < 0) throw std::runtime_error("cannot write " + path + ": " + strerror(errno));
    size_t done = 0;
    while (done < f->size()) {
        const ssize_t n = write(fd, f->begin + done, f->size() - done);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            close(fd);
            throw std::runtime_error("cannot write " + path);
        }
        done += (size_t)n;
    }
    fchmod(fd, f->mode & 0700);
    close(fd);
    const std::string got = sha256_file(path);
    if (got != f->sha256) throw std::runtime_error("unpacked " + name + " does not match its SHA-256 (" + got + ")");
    return path;
}

void Session::remove() {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_dir.empty()) return;
    remove_tree(g_dir);
    if (g_lock >= 0) close(g_lock);
    g_lock = -1;
    g_dir.clear();
}

void Session::remove_leftovers() {
    const uid_t me = getuid();
    for (const std::string& root : roots()) {
        DIR* d = opendir(root.c_str());
        if (!d) continue;
        while (dirent* e = readdir(d)) {
            if (strncmp(e->d_name, PREFIX, strlen(PREFIX)) != 0) continue;
            const std::string p = root + "/" + e->d_name;
            struct stat st;
            if (lstat(p.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != me) continue;
            {
                std::lock_guard<std::mutex> lk(g_mu);
                if (p == g_dir) continue;
            }
            const int fd = open((p + "/lock").c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
            if (fd >= 0) {
                const bool free = flock(fd, LOCK_EX | LOCK_NB) == 0;   // the owner is gone
                close(fd);
                if (!free) continue;
            } else if (time(nullptr) - st.st_mtime < 60) {
                continue;   // no lock file yet: possibly a session being created right now
            }
            remove_tree(p);
        }
        closedir(d);
    }
}

}  // namespace plinux
