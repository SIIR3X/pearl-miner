// Minimal BLAKE3 (plain or keyed hashing), written to be read.
// The compression function is usable on CPU and in a CUDA kernel.
// Reference: BLAKE3 specification (https://github.com/BLAKE3-team/BLAKE3-specs).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define B3_FN __host__ __device__ __forceinline__
#else
#define B3_FN inline
#endif

namespace b3 {

enum : uint32_t { CHUNK_START = 1, CHUNK_END = 2, PARENT = 4, ROOT = 8, KEYED_HASH = 16 };
constexpr size_t BLOCK_LEN = 64, CHUNK_LEN = 1024, OUT_LEN = 32;

B3_FN uint32_t iv(int i) {
    const uint32_t v[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                           0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
    return v[i];
}

B3_FN uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

#define B3_G(a, b, c, d, x, y)      \
    a = a + b + (x); d = rotr(d ^ a, 16); \
    c = c + d;       b = rotr(b ^ c, 12); \
    a = a + b + (y); d = rotr(d ^ a, 8);  \
    c = c + d;       b = rotr(b ^ c, 7);

// Compression: cv (8 words), message block m (16 little-endian words).
// Writes the first 8 output words (the chaining value) into out.
B3_FN void compress(const uint32_t cv[8], const uint32_t m_in[16], uint64_t counter, uint32_t block_len,
                    uint32_t flags, uint32_t out[8]) {
    uint32_t m[16];
    for (int i = 0; i < 16; i++) m[i] = m_in[i];
    uint32_t v0 = cv[0], v1 = cv[1], v2 = cv[2], v3 = cv[3], v4 = cv[4], v5 = cv[5], v6 = cv[6], v7 = cv[7];
    uint32_t v8 = iv(0), v9 = iv(1), v10 = iv(2), v11 = iv(3);
    uint32_t v12 = (uint32_t)counter, v13 = (uint32_t)(counter >> 32), v14 = block_len, v15 = flags;
    for (int r = 0; r < 7; r++) {
        B3_G(v0, v4, v8, v12, m[0], m[1]);
        B3_G(v1, v5, v9, v13, m[2], m[3]);
        B3_G(v2, v6, v10, v14, m[4], m[5]);
        B3_G(v3, v7, v11, v15, m[6], m[7]);
        B3_G(v0, v5, v10, v15, m[8], m[9]);
        B3_G(v1, v6, v11, v12, m[10], m[11]);
        B3_G(v2, v7, v8, v13, m[12], m[13]);
        B3_G(v3, v4, v9, v14, m[14], m[15]);
        if (r < 6) {
            // Message permutation: 2 6 3 10 7 0 4 13 1 11 12 5 9 14 15 8.
            uint32_t t[16] = {m[2], m[6], m[3], m[10], m[7], m[0], m[4], m[13],
                              m[1], m[11], m[12], m[5], m[9], m[14], m[15], m[8]};
            for (int i = 0; i < 16; i++) m[i] = t[i];
        }
    }
    out[0] = v0 ^ v8;  out[1] = v1 ^ v9;  out[2] = v2 ^ v10; out[3] = v3 ^ v11;
    out[4] = v4 ^ v12; out[5] = v5 ^ v13; out[6] = v6 ^ v14; out[7] = v7 ^ v15;
}

// ----- Host part -----

struct Digest {
    uint8_t b[32];
    bool operator==(const Digest& o) const { return memcmp(b, o.b, 32) == 0; }
    bool operator!=(const Digest& o) const { return !(*this == o); }
};

struct Mode {
    uint32_t key[8];
    uint32_t flags;
};
Mode plain_mode();
Mode keyed_mode(const Digest& key);

// Chaining value of a chunk (at most 1024 bytes) of index `chunk_index`.
Digest chunk_cv(const Mode& m, const uint8_t* data, size_t len, uint64_t chunk_index, bool root);
Digest parent_cv(const Mode& m, const Digest& left, const Digest& right, bool root);

// Full hash. key == nullptr: plain mode; otherwise keyed mode.
Digest hash(const uint8_t* data, size_t len, const Digest* key = nullptr);

}  // namespace b3
