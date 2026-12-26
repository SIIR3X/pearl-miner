// CPU reference of pearlhash (V3 certificate, dense mode).
// Port of the official code github.com/pearl-research-labs/pearl (zk-pow,
// pearl-blake3). Simple and slow: it serves as the yardstick for the CUDA kernel.
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "blake3.h"

namespace pearl {

using Hash = b3::Digest;

constexpr int JACKPOT_WORDS = 16;
constexpr int LROT_PER_TILE = 13;
constexpr int PENALTY_BASE_RANK = 128;
constexpr size_t HEADER_LEN = 76, CONFIG_LEN = 52;

// Generalized 3-dimensional arithmetic progression (stride, length).
struct Pattern {
    std::array<std::pair<uint32_t, uint32_t>, 3> shape;
    static Pattern from_list(const std::vector<uint32_t>& sorted_indices);  // throws std::runtime_error
    std::vector<uint32_t> to_list() const;
    std::array<uint8_t, 6> to_bytes() const;
    uint32_t period() const { return shape[2].first * shape[2].second; }
    uint32_t size() const { return shape[0].second * shape[1].second * shape[2].second; }
    bool offset_is_valid(uint32_t offset) const;
};

struct MiningConfig {
    uint32_t k = 0;     // common dimension
    uint16_t rank = 0;  // noise rank = length of one slice of the dot product
    Pattern rows, cols;
    std::array<uint8_t, CONFIG_LEN> to_bytes() const;
    uint32_t dot_len() const { return k - k % rank; }
    uint32_t h() const { return rows.size(); }
    uint32_t w() const { return cols.size(); }
};

// Incomplete block header, as serialized (76 bytes): version(4) |
// prev_block(32) | merkle_root(32) | timestamp(4) | nbits(4), little-endian.
using HeaderBytes = std::array<uint8_t, HEADER_LEN>;
uint32_t header_nbits(const HeaderBytes& h);

Hash job_key(const HeaderBytes& header, const MiningConfig& cfg);

// Derivation of the noise seeds. cert_version 3: salted roots.
struct Seeds {
    Hash b_seed, a_seed;
};
Hash bind_root_a(const Hash& hash_a, uint32_t m);
Hash bind_root_b(const Hash& hash_b, uint32_t n);
Hash b_noise_seed(const Hash& job_key, const Hash& hash_b, uint32_t n, int cert_version);
Hash a_noise_seed(const Hash& b_seed, const Hash& hash_a, uint32_t m, int cert_version);

// Noise. `which` = 'A' or 'B'.
// uniform_row: row `row` of the uniform matrix (rank values in [-32, 31]).
// permutation: k pairs (i1, i2); the noise is u[i1] - u[i2].
void uniform_row(char which, const Hash& seed, uint32_t row, uint32_t rank, int8_t* out);
std::vector<std::array<uint32_t, 2>> permutation(char which, const Hash& seed, uint32_t k, uint32_t rank);
void noise_row(const int8_t* uniform, const std::vector<std::array<uint32_t, 2>>& perm, int8_t* out);

// Jackpot of a tile: noised rows of A and of B^T, already selected.
std::array<uint32_t, JACKPOT_WORDS> tile_jackpot(const std::vector<const int8_t*>& a_rows,
                                                  const std::vector<const int8_t*>& b_rows, uint32_t k,
                                                  uint32_t rank);
Hash jackpot_hash(const std::array<uint32_t, JACKPOT_WORDS>& words, const Hash& a_seed);

// Unsigned 256-bit integer, little-endian 64-bit words.
struct U256 {
    uint64_t w[4] = {0, 0, 0, 0};
    static U256 from_le(const uint8_t* b32);
    static U256 from_nbits(uint32_t nbits);
    static U256 max();
    U256 mul_sat(uint64_t f) const;  // saturates at 2^256 - 1
    bool le(const U256& o) const;    // this <= o
    Hash to_le() const;
};
// Jackpot bound for a given target: min(plain bound, bound with
// rank penalty). A share is valid if hash (little-endian) <= bound.
U256 jackpot_bound(const U256& target, const MiningConfig& cfg);

// Runs body(begin, end) over [0, n) split across a few threads.
void parallel_for(size_t n, const std::function<void(size_t, size_t)>& body);

// Keyed BLAKE3 Merkle tree over data aligned to 1024 bytes.
class MerkleTree {
   public:
    // len multiple of 1024, >= 2048. skip_leaf0: leaf 0 is not read (its data may be changing on another
    // thread); the root is invalid until the caller runs update_leaf(0).
    MerkleTree(const uint8_t* data, size_t len, const Hash& key, bool skip_leaf0 = false);
    const Hash& root() const { return root_; }
    size_t leaves() const { return layers_[0].size(); }
    // Recomputes leaf `leaf` (the data changed) and its path.
    void update_leaf(size_t leaf);
    // Siblings needed to prove the leaves (sorted, unique).
    std::vector<Hash> siblings(const std::vector<size_t>& leaf_indices) const;

   private:
    void finish();
    const uint8_t* data_;
    b3::Mode mode_;
    std::vector<std::vector<Hash>> layers_;
    Hash root_;
};

// Plain proof (official PlainProof), serialized as bincode then base64.
struct MatrixProof {
    std::vector<size_t> leaf_indices;
    std::vector<const uint8_t*> leaf_data;  // 1024 bytes each
    size_t total_leaves = 0;
    Hash root;
    std::vector<Hash> siblings;
    std::vector<size_t> row_indices;
};
// Builds the proof of rows `rows` of a matrix (rows of k bytes).
MatrixProof matrix_proof(const MerkleTree& tree, const uint8_t* data, const std::vector<size_t>& rows, size_t k);
std::vector<uint8_t> serialize_plain_proof(size_t m, size_t n, size_t k, size_t rank, const MatrixProof& a,
                                           const MatrixProof& bt);

std::string to_hex(const uint8_t* p, size_t n);
std::vector<uint8_t> from_hex(const std::string& s);
std::string base64(const std::vector<uint8_t>& v);

}  // namespace pearl
