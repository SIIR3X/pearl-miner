#include "blake3.h"

#include <cstring>
#include <vector>

namespace b3 {

static void load_words(const uint8_t* p, size_t len, uint32_t w[16]) {
    uint8_t block[64] = {0};
    memcpy(block, p, len);
    for (int i = 0; i < 16; i++)
        w[i] = (uint32_t)block[4 * i] | (uint32_t)block[4 * i + 1] << 8 | (uint32_t)block[4 * i + 2] << 16 |
               (uint32_t)block[4 * i + 3] << 24;
}
static Digest to_digest(const uint32_t cv[8]) {
    Digest d;
    for (int i = 0; i < 8; i++) {
        d.b[4 * i] = (uint8_t)cv[i];
        d.b[4 * i + 1] = (uint8_t)(cv[i] >> 8);
        d.b[4 * i + 2] = (uint8_t)(cv[i] >> 16);
        d.b[4 * i + 3] = (uint8_t)(cv[i] >> 24);
    }
    return d;
}

Mode plain_mode() {
    Mode m;
    for (int i = 0; i < 8; i++) m.key[i] = iv(i);
    m.flags = 0;
    return m;
}
Mode keyed_mode(const Digest& key) {
    Mode m;
    uint32_t w[16];
    load_words(key.b, 32, w);
    for (int i = 0; i < 8; i++) m.key[i] = w[i];
    m.flags = KEYED_HASH;
    return m;
}

Digest chunk_cv(const Mode& m, const uint8_t* data, size_t len, uint64_t chunk_index, bool root) {
    uint32_t cv[8];
    memcpy(cv, m.key, sizeof cv);
    size_t blocks = len == 0 ? 1 : (len + BLOCK_LEN - 1) / BLOCK_LEN;
    for (size_t b = 0; b < blocks; b++) {
        size_t off = b * BLOCK_LEN;
        size_t blen = len - off < BLOCK_LEN ? len - off : BLOCK_LEN;
        uint32_t w[16];
        load_words(data + off, blen, w);
        uint32_t flags = m.flags;
        if (b == 0) flags |= CHUNK_START;
        if (b == blocks - 1) flags |= CHUNK_END | (root ? (uint32_t)ROOT : 0u);
        compress(cv, w, chunk_index, (uint32_t)blen, flags, cv);
    }
    return to_digest(cv);
}

Digest parent_cv(const Mode& m, const Digest& left, const Digest& right, bool root) {
    uint8_t block[64];
    memcpy(block, left.b, 32);
    memcpy(block + 32, right.b, 32);
    uint32_t w[16], cv[8];
    load_words(block, 64, w);
    compress(m.key, w, 0, 64, m.flags | PARENT | (root ? (uint32_t)ROOT : 0u), cv);
    return to_digest(cv);
}

// Subtree covering `len` bytes starting at chunk `first_chunk`.
// BLAKE3 tree shape: the left child takes the largest power of
// two of chunks strictly less than the total.
static Digest subtree(const Mode& m, const uint8_t* data, size_t len, uint64_t first_chunk, bool root) {
    if (len <= CHUNK_LEN) return chunk_cv(m, data, len, first_chunk, root);
    size_t chunks = (len + CHUNK_LEN - 1) / CHUNK_LEN;
    size_t left_chunks = 1;
    while (left_chunks * 2 < chunks) left_chunks *= 2;
    size_t left_len = left_chunks * CHUNK_LEN;
    Digest l = subtree(m, data, left_len, first_chunk, false);
    Digest r = subtree(m, data + left_len, len - left_len, first_chunk + left_chunks, false);
    return parent_cv(m, l, r, root);
}

Digest hash(const uint8_t* data, size_t len, const Digest* key) {
    Mode m = key ? keyed_mode(*key) : plain_mode();
    return subtree(m, data, len, 0, true);
}

}  // namespace b3
