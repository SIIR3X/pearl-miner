#include "pearl.h"

#ifdef _MSC_VER
#include <intrin.h>
#endif

#include <cstring>
#include <set>
#include <stdexcept>
#include <thread>

namespace pearl {

// ------------------------------------------------------------------ patterns
Pattern Pattern::from_list(const std::vector<uint32_t>& pattern) {
    if (pattern.empty() || pattern[0] != 0) throw std::runtime_error("pattern: must start at 0");
    for (size_t i = 1; i < pattern.size(); i++)
        if (pattern[i - 1] >= pattern[i]) throw std::runtime_error("pattern: must be strictly increasing");
    std::vector<uint32_t> p = pattern;
    std::vector<std::pair<uint32_t, uint32_t>> shape;
    while (p.size() > 1) {
        bool found = false;
        for (size_t period = 1; period < p.size(); period++) {
            if (p.size() % period) continue;
            uint32_t s = p[period];
            bool periodic = true;
            for (size_t i = 0; i + period < p.size() && periodic; i++) periodic = p[i] + s == p[i + period];
            if (periodic) {
                shape.push_back({s, (uint32_t)(p.size() / period)});
                p.resize(period);
                found = true;
                break;
            }
        }
        if (!found) throw std::runtime_error("pattern: not periodic");
    }
    std::vector<std::pair<uint32_t, uint32_t>> rev(shape.rbegin(), shape.rend());
    if (rev.size() > 3) throw std::runtime_error("pattern: more than 3 dimensions");
    uint32_t period = rev.empty() ? 1 : rev.back().first * rev.back().second;
    while (rev.size() < 3) rev.push_back({period, 1});
    Pattern out;
    for (int i = 0; i < 3; i++) out.shape[i] = rev[i];
    return out;
}

std::vector<uint32_t> Pattern::to_list() const {
    std::vector<uint32_t> res = {0};
    for (auto [stride, length] : shape) {
        std::vector<uint32_t> next;
        for (uint32_t i = 0; i < length; i++)
            for (uint32_t r : res) next.push_back(r + i * stride);
        res = next;
    }
    return res;
}

std::array<uint8_t, 6> Pattern::to_bytes() const {
    std::array<uint8_t, 6> d{};
    uint32_t min_stride = 1;
    for (int i = 0; i < 3; i++) {
        auto [stride, length] = shape[i];
        d[2 * i] = (uint8_t)(stride / min_stride - 1);
        d[2 * i + 1] = (uint8_t)(length - 1);
        min_stride = stride * length;
    }
    return d;
}

bool Pattern::offset_is_valid(uint32_t offset) const {
    for (int i = 2; i >= 0; i--) {
        offset %= shape[i].first * shape[i].second;
        if (offset >= shape[i].first) return false;
    }
    return true;
}

// ------------------------------------------------------------------ configuration
static void put_le32(uint8_t* p, uint32_t v) {
    for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i));
}

std::array<uint8_t, CONFIG_LEN> MiningConfig::to_bytes() const {
    std::array<uint8_t, CONFIG_LEN> b{};
    put_le32(&b[0], k);
    b[4] = (uint8_t)rank;
    b[5] = (uint8_t)(rank >> 8);
    // b[6..8]: MMA type = 0 (Int7xInt7ToInt32).
    auto r = rows.to_bytes(), c = cols.to_bytes();
    memcpy(&b[8], r.data(), 6);
    memcpy(&b[14], c.data(), 6);
    // b[20..52]: reserved (MoE), zero in dense mode.
    return b;
}

uint32_t header_nbits(const HeaderBytes& h) {
    return (uint32_t)h[72] | (uint32_t)h[73] << 8 | (uint32_t)h[74] << 16 | (uint32_t)h[75] << 24;
}

Hash job_key(const HeaderBytes& header, const MiningConfig& cfg) {
    uint8_t buf[HEADER_LEN + CONFIG_LEN];
    auto c = cfg.to_bytes();
    memcpy(buf, header.data(), HEADER_LEN);
    memcpy(buf + HEADER_LEN, c.data(), CONFIG_LEN);
    return b3::hash(buf, sizeof buf);
}

// ------------------------------------------------------------------ seeds
// blake3("pearl/cert-v3/noise-seed/A") and .../B, recomputed on the first call.
static Hash bind_root(const Hash& root, uint32_t dim, const char* label) {
    Hash salt = b3::hash((const uint8_t*)label, strlen(label));
    uint8_t msg[64] = {0};
    memcpy(msg, root.b, 32);
    put_le32(msg + 32, dim);
    return b3::hash(msg, 64, &salt);
}
Hash bind_root_a(const Hash& hash_a, uint32_t m) { return bind_root(hash_a, m, "pearl/cert-v3/noise-seed/A"); }
Hash bind_root_b(const Hash& hash_b, uint32_t n) { return bind_root(hash_b, n, "pearl/cert-v3/noise-seed/B"); }

static Hash hash2(const Hash& x, const Hash& y) {
    uint8_t buf[64];
    memcpy(buf, x.b, 32);
    memcpy(buf + 32, y.b, 32);
    return b3::hash(buf, 64);
}
Hash b_noise_seed(const Hash& jk, const Hash& hash_b, uint32_t n, int cert_version) {
    return hash2(jk, cert_version >= 3 ? bind_root_b(hash_b, n) : hash_b);
}
Hash a_noise_seed(const Hash& b_seed, const Hash& hash_a, uint32_t m, int cert_version) {
    return hash2(b_seed, cert_version >= 3 ? bind_root_a(hash_a, m) : hash_a);
}

// ------------------------------------------------------------------ noise
// Random hash: message = 8 i32 words (including (1 + index) at position
// `slot`) followed by the 32-byte label; key = noise seed.
static Hash random_hash(uint32_t index, char which, const Hash& key, int slot) {
    uint8_t msg[64] = {0};
    put_le32(msg + 4 * slot, 1 + index);
    memcpy(msg + 32, which == 'A' ? "A_tensor" : "B_tensor", 8);
    return b3::hash(msg, 64, &key);
}

void uniform_row(char which, const Hash& seed, uint32_t row, uint32_t rank, int8_t* out) {
    // rank is a multiple of 32: the row covers whole hashes.
    uint32_t first_block = (uint32_t)(((uint64_t)row * rank) / 32);
    for (uint32_t b = 0; b < rank / 32; b++) {
        Hash h = random_hash(first_block + b, which, seed, 0);
        for (int i = 0; i < 32; i++) out[b * 32 + i] = (int8_t)((h.b[i] & 63) - 32);
    }
}

std::vector<std::array<uint32_t, 2>> permutation(char which, const Hash& seed, uint32_t k, uint32_t rank) {
    std::vector<std::array<uint32_t, 2>> res(k);
    for (uint32_t i = 0; i * 8 < k; i++) {
        Hash h = random_hash(i, which, seed, 1);
        for (uint32_t j = 0; j < 8 && i * 8 + j < k; j++) {
            uint32_t x = (uint32_t)h.b[4 * j] | (uint32_t)h.b[4 * j + 1] << 8 | (uint32_t)h.b[4 * j + 2] << 16 |
                         (uint32_t)h.b[4 * j + 3] << 24;
            uint32_t first = x & (rank - 1);
            uint32_t second = first ^ (1 + (uint32_t)(((uint64_t)(rank - 1) * x) >> 32));
            res[i * 8 + j] = {first, second};
        }
    }
    return res;
}

void noise_row(const int8_t* u, const std::vector<std::array<uint32_t, 2>>& perm, int8_t* out) {
    for (size_t l = 0; l < perm.size(); l++) out[l] = (int8_t)((int)u[perm[l][0]] - (int)u[perm[l][1]]);
}

// ------------------------------------------------------------------ jackpot
std::array<uint32_t, JACKPOT_WORDS> tile_jackpot(const std::vector<const int8_t*>& a_rows,
                                                  const std::vector<const int8_t*>& b_rows, uint32_t k,
                                                  uint32_t rank) {
    std::vector<int32_t> tile(a_rows.size() * b_rows.size(), 0);
    std::array<uint32_t, JACKPOT_WORDS> words{};
    for (uint32_t ll = rank; ll <= k; ll += rank) {
        uint32_t x = 0;
        for (size_t u = 0; u < a_rows.size(); u++)
            for (size_t v = 0; v < b_rows.size(); v++) {
                int32_t s = tile[u * b_rows.size() + v];
                for (uint32_t l = ll - rank; l < ll; l++) s += (int32_t)a_rows[u][l] * (int32_t)b_rows[v][l];
                tile[u * b_rows.size() + v] = s;
                x ^= (uint32_t)s;
            }
        uint32_t tid = (ll / rank - 1) % JACKPOT_WORDS;
        words[tid] = ((words[tid] << LROT_PER_TILE) | (words[tid] >> (32 - LROT_PER_TILE))) ^ x;
    }
    return words;
}

Hash jackpot_hash(const std::array<uint32_t, JACKPOT_WORDS>& words, const Hash& a_seed) {
    uint8_t msg[64];
    for (int i = 0; i < JACKPOT_WORDS; i++) put_le32(msg + 4 * i, words[i]);
    return b3::hash(msg, 64, &a_seed);
}

// ------------------------------------------------------------------ U256
U256 U256::from_le(const uint8_t* b) {
    U256 r;
    for (int i = 0; i < 32; i++) r.w[i / 8] |= (uint64_t)b[i] << (8 * (i % 8));
    return r;
}
U256 U256::max() {
    U256 r;
    for (auto& x : r.w) x = ~0ull;
    return r;
}
U256 U256::from_nbits(uint32_t nbits) {
    uint32_t exponent = nbits >> 24, mantissa = nbits & 0x00ffffff;
    U256 r;
    if (mantissa == 0 || exponent == 0 || (mantissa & 0x00800000)) return r;
    if (exponent <= 3) {
        r.w[0] = mantissa >> (8 * (3 - exponent));
        return r;
    }
    // mantissa << 8 * (exponent - 3); bits beyond 256 are lost.
    uint32_t shift = 8 * (exponent - 3);
    for (int bit = 0; bit < 24; bit++)
        if ((mantissa >> bit) & 1) {
            uint32_t pos = shift + bit;
            if (pos < 256) r.w[pos / 64] |= 1ull << (pos % 64);
        }
    return r;
}
// 64 x 64 -> 128-bit product, portable (GCC/Clang and MSVC).
static uint64_t mul64(uint64_t a, uint64_t b, uint64_t& hi) {
#ifdef _MSC_VER
    return _umul128(a, b, &hi);
#else
    unsigned __int128 t = (unsigned __int128)a * b;
    hi = (uint64_t)(t >> 64);
    return (uint64_t)t;
#endif
}
U256 U256::mul_sat(uint64_t f) const {
    U256 r;
    uint64_t carry = 0;
    for (int i = 0; i < 4; i++) {
        uint64_t hi, lo = mul64(w[i], f, hi);
        r.w[i] = lo + carry;
        carry = hi + (r.w[i] < lo ? 1 : 0);  // hi <= 2^64 - 2, so this cannot overflow
    }
    return carry ? max() : r;
}
bool U256::le(const U256& o) const {
    for (int i = 3; i >= 0; i--)
        if (w[i] != o.w[i]) return w[i] < o.w[i];
    return true;
}
Hash U256::to_le() const {
    Hash h;
    for (int i = 0; i < 32; i++) h.b[i] = (uint8_t)(w[i / 8] >> (8 * (i % 8)));
    return h;
}

U256 jackpot_bound(const U256& target, const MiningConfig& cfg) {
    uint64_t tile = (uint64_t)cfg.h() * cfg.w();
    U256 plain = target.mul_sat(tile * cfg.dot_len());
    U256 penalized = target.mul_sat(tile * (cfg.dot_len() / cfg.rank) * PENALTY_BASE_RANK);
    return plain.le(penalized) ? plain : penalized;
}

// ------------------------------------------------------------------ threads
void parallel_for(size_t n, const std::function<void(size_t, size_t)>& body) {
    size_t threads = std::thread::hardware_concurrency();
    if (threads > 8) threads = 8;
    if (threads < 2 || n < 4096) {
        body(0, n);
        return;
    }
    std::vector<std::thread> pool;
    for (size_t t = 0; t < threads; t++) pool.emplace_back(body, n * t / threads, n * (t + 1) / threads);
    for (auto& th : pool) th.join();
}

// ------------------------------------------------------------------ Merkle
MerkleTree::MerkleTree(const uint8_t* data, size_t len, const Hash& key, bool skip_leaf0) : data_(data), mode_(b3::keyed_mode(key)) {
    if (len % b3::CHUNK_LEN || len < 2 * b3::CHUNK_LEN)
        throw std::runtime_error("Merkle: length not aligned or less than 2 chunks");
    size_t n = len / b3::CHUNK_LEN;
    layers_.emplace_back(n);
    // The leaves are independent: hash them on several threads.
    parallel_for(n, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; i++)
            layers_[0][i] = (skip_leaf0 && i == 0) ? Hash{} : b3::chunk_cv(mode_, data + i * b3::CHUNK_LEN, b3::CHUNK_LEN, i, false);
    });
    while (layers_.back().size() > 2) {
        const auto& prev = layers_.back();
        std::vector<Hash> next((prev.size() + 1) / 2);
        // Large layers on several threads too (parallel_for runs small ones inline).
        parallel_for(next.size(), [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; i++)
                next[i] = 2 * i + 1 < prev.size() ? b3::parent_cv(mode_, prev[2 * i], prev[2 * i + 1], false) : prev[2 * i];
        });
        layers_.push_back(std::move(next));
    }
    finish();
}
void MerkleTree::finish() { root_ = b3::parent_cv(mode_, layers_.back()[0], layers_.back()[1], true); }

void MerkleTree::update_leaf(size_t leaf) {
    layers_[0][leaf] = b3::chunk_cv(mode_, data_ + leaf * b3::CHUNK_LEN, b3::CHUNK_LEN, leaf, false);
    size_t i = leaf;
    for (size_t level = 0; level + 1 < layers_.size(); level++) {
        const auto& prev = layers_[level];
        size_t p = i / 2;
        layers_[level + 1][p] = 2 * p + 1 < prev.size() ? b3::parent_cv(mode_, prev[2 * p], prev[2 * p + 1], false) : prev[2 * p];
        i = p;
    }
    finish();
}

std::vector<Hash> MerkleTree::siblings(const std::vector<size_t>& leaf_indices) const {
    std::vector<Hash> out;
    std::set<size_t> cur(leaf_indices.begin(), leaf_indices.end());
    size_t level_len = leaves();
    // The last stored layer has 2 nodes; the root is not a layer.
    for (size_t level = 0; level_len > 1 && !cur.empty(); level++) {
        const auto& nodes = layers_[level];
        for (size_t i : cur) {
            if (i % 2 == 1) {
                if (!cur.count(i - 1)) out.push_back(nodes[i - 1]);
            } else if (!cur.count(i + 1) && i + 1 < level_len) {
                out.push_back(nodes[i + 1]);
            }
        }
        std::set<size_t> next;
        for (size_t i : cur) next.insert(i / 2);
        cur = std::move(next);
        level_len = (level_len + 1) / 2;
    }
    return out;
}

MatrixProof matrix_proof(const MerkleTree& tree, const uint8_t* data, const std::vector<size_t>& rows, size_t k) {
    std::set<size_t> leaves;
    for (size_t row : rows)
        for (size_t i = row * k / b3::CHUNK_LEN; i <= ((row + 1) * k - 1) / b3::CHUNK_LEN; i++) leaves.insert(i);
    MatrixProof p;
    p.leaf_indices.assign(leaves.begin(), leaves.end());
    for (size_t i : p.leaf_indices) p.leaf_data.push_back(data + i * b3::CHUNK_LEN);
    p.total_leaves = tree.leaves();
    p.root = tree.root();
    p.siblings = tree.siblings(p.leaf_indices);
    p.row_indices = rows;
    return p;
}

// bincode 1.x, little-endian fixed integers: usize -> u64, Vec -> u64 length.
static void put_u64(std::vector<uint8_t>& o, uint64_t v) {
    for (int i = 0; i < 8; i++) o.push_back((uint8_t)(v >> (8 * i)));
}
static void put_matrix_proof(std::vector<uint8_t>& o, const MatrixProof& p) {
    put_u64(o, p.leaf_data.size());
    for (const uint8_t* leaf : p.leaf_data) {
        put_u64(o, b3::CHUNK_LEN);
        o.insert(o.end(), leaf, leaf + b3::CHUNK_LEN);
    }
    put_u64(o, p.leaf_indices.size());
    for (size_t i : p.leaf_indices) put_u64(o, i);
    put_u64(o, p.total_leaves);
    o.insert(o.end(), p.root.b, p.root.b + 32);
    put_u64(o, p.siblings.size());
    for (const Hash& s : p.siblings) o.insert(o.end(), s.b, s.b + 32);
    put_u64(o, p.row_indices.size());
    for (size_t i : p.row_indices) put_u64(o, i);
}
std::vector<uint8_t> serialize_plain_proof(size_t m, size_t n, size_t k, size_t rank, const MatrixProof& a,
                                           const MatrixProof& bt) {
    std::vector<uint8_t> o;
    put_u64(o, m);
    put_u64(o, n);
    put_u64(o, k);
    put_u64(o, rank);
    put_matrix_proof(o, a);
    put_matrix_proof(o, bt);
    o.push_back(0);  // moe: None
    return o;
}

// ------------------------------------------------------------------ utilities
std::string to_hex(const uint8_t* p, size_t n) {
    static const char* d = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < n; i++) {
        s += d[p[i] >> 4];
        s += d[p[i] & 15];
    }
    return s;
}
std::vector<uint8_t> from_hex(const std::string& s) {
    auto val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        throw std::runtime_error("invalid hex");
    };
    if (s.size() % 2) throw std::runtime_error("odd-length hex");
    std::vector<uint8_t> v(s.size() / 2);
    for (size_t i = 0; i < v.size(); i++) v[i] = (uint8_t)(val(s[2 * i]) << 4 | val(s[2 * i + 1]));
    return v;
}
std::string base64(const std::vector<uint8_t>& v) {
    static const char* t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string s;
    size_t i = 0;
    for (; i + 2 < v.size(); i += 3) {
        uint32_t x = v[i] << 16 | v[i + 1] << 8 | v[i + 2];
        s += t[x >> 18]; s += t[(x >> 12) & 63]; s += t[(x >> 6) & 63]; s += t[x & 63];
    }
    if (i + 1 == v.size()) {
        uint32_t x = v[i] << 16;
        s += t[x >> 18]; s += t[(x >> 12) & 63]; s += "==";
    } else if (i + 2 == v.size()) {
        uint32_t x = v[i] << 16 | v[i + 1] << 8;
        s += t[x >> 18]; s += t[(x >> 12) & 63]; s += t[(x >> 6) & 63]; s += '=';
    }
    return s;
}

}  // namespace pearl
