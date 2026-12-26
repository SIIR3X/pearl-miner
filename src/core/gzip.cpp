#include "gzip.h"

namespace pearl {

uint32_t crc32(const uint8_t* p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int b = 0; b < 8; b++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1)));
    }
    return ~c;
}

std::vector<uint8_t> gzip_stored(const std::vector<uint8_t>& d) {
    std::vector<uint8_t> o = {0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff};  // header: deflate, no date, unknown OS
    size_t off = 0;
    do {
        size_t len = d.size() - off < 65535 ? d.size() - off : 65535;
        bool last = off + len == d.size();
        o.push_back(last ? 1 : 0);  // BFINAL, BTYPE = 00 (stored)
        o.push_back((uint8_t)len);
        o.push_back((uint8_t)(len >> 8));
        o.push_back((uint8_t)~len);
        o.push_back((uint8_t)(~len >> 8));
        o.insert(o.end(), d.begin() + off, d.begin() + off + len);
        off += len;
    } while (off < d.size());
    uint32_t c = crc32(d.data(), d.size()), n = (uint32_t)d.size();
    for (int i = 0; i < 4; i++) o.push_back((uint8_t)(c >> (8 * i)));
    for (int i = 0; i < 4; i++) o.push_back((uint8_t)(n >> (8 * i)));
    return o;
}

}  // namespace pearl
