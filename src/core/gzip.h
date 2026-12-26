// Minimal gzip container, "stored" blocks (no compression).
// The Kryptex "v2" protocol expects base64(gzip(proof)). An uncompressed
// gzip stream is valid and avoids depending on zlib.
#pragma once
#include <cstdint>
#include <vector>

namespace pearl {
uint32_t crc32(const uint8_t* p, size_t n);
std::vector<uint8_t> gzip_stored(const std::vector<uint8_t>& data);
}  // namespace pearl
