// Compares the CPU reference against the vectors produced by the official code
// (tools/oracle). Usage: test_core <vector file>...
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

#include "../src/core/pearl.h"
#include "../src/core/testgen.h"

using namespace pearl;

static int g_fail = 0;
static void expect(bool ok, const std::string& what) {
    if (!ok) { printf("  FAILED: %s\n", what.c_str()); g_fail++; }
}
static std::vector<uint32_t> parse_list(const std::string& s) {
    std::vector<uint32_t> v; std::stringstream ss(s); std::string t;
    while (std::getline(ss, t, ',')) v.push_back((uint32_t)std::stoul(t));
    return v;
}

static void run(const char* path) {
    std::map<std::string, std::string> kv;
    std::ifstream f(path); std::string line;
    while (std::getline(f, line)) { auto p = line.find('='); if (p != std::string::npos) kv[line.substr(0, p)] = line.substr(p + 1); }
    if (kv.empty()) { printf("%s: unreadable\n", path); g_fail++; return; }
    int before = g_fail;
    size_t m = std::stoul(kv["m"]), n = std::stoul(kv["n"]), k = std::stoul(kv["k"]), rank = std::stoul(kv["rank"]);
    int cert = std::stoi(kv["cert_version"]);
    auto hx = [&](const char* key) { return kv[key]; };
    auto H = [](const Hash& h) { return to_hex(h.b, 32); };

    MiningConfig cfg; cfg.k = (uint32_t)k; cfg.rank = (uint16_t)rank;
    cfg.rows = Pattern::from_list(parse_list(kv["rows"])); cfg.cols = Pattern::from_list(parse_list(kv["cols"]));
    auto cb = cfg.to_bytes();
    expect(to_hex(cb.data(), cb.size()) == hx("config"), "config");
    auto hv = from_hex(kv["header"]); HeaderBytes header; memcpy(header.data(), hv.data(), HEADER_LEN);

    std::vector<int8_t> a, bt;
    test_matrices(std::stoull(kv["seed"]), m, n, k, a, bt);
    Hash jk = job_key(header, cfg);
    expect(H(jk) == hx("job_key"), "job_key");
    MerkleTree ta((const uint8_t*)a.data(), a.size(), jk), tb((const uint8_t*)bt.data(), bt.size(), jk);
    expect(H(ta.root()) == hx("hash_a"), "hash_a (Merkle)");
    expect(H(tb.root()) == hx("hash_b"), "hash_b (Merkle)");
    expect(H(b3::hash((const uint8_t*)a.data(), a.size(), &jk)) == hx("hash_a"), "hash_a (direct hash)");
    Hash bs = b_noise_seed(jk, tb.root(), (uint32_t)n, cert), as = a_noise_seed(bs, ta.root(), (uint32_t)m, cert);
    expect(H(bs) == hx("b_seed"), "b_seed");
    expect(H(as) == hx("a_seed"), "a_seed");

    std::vector<int8_t> an, bn;
    full_noise(as, bs, m, n, k, rank, an, bn);
    expect(H(b3::hash((const uint8_t*)an.data(), an.size())) == hx("noise_a_digest"), "noise A");
    expect(H(b3::hash((const uint8_t*)bn.data(), bn.size())) == hx("noise_b_digest"), "noise B");
    for (size_t i = 0; i < an.size(); i++) an[i] = (int8_t)(an[i] + a[i]);
    for (size_t i = 0; i < bn.size(); i++) bn[i] = (int8_t)(bn[i] + bt[i]);

    auto rp = cfg.rows.to_list(), cp = cfg.cols.to_list();
    std::vector<uint8_t> words, hashes; Hash best{}; bool have = false; uint32_t bro = 0, bco = 0; size_t tiles = 0;
    for (uint32_t ro = 0; ro < m; ro++) { if (!cfg.rows.offset_is_valid(ro)) continue;
        for (uint32_t co = 0; co < n; co++) { if (!cfg.cols.offset_is_valid(co)) continue;
            std::vector<const int8_t*> ar, br;
            for (uint32_t r : rp) ar.push_back(&an[(size_t)(ro + r) * k]);
            for (uint32_t c : cp) br.push_back(&bn[(size_t)(co + c) * k]);
            auto w = tile_jackpot(ar, br, (uint32_t)k, (uint32_t)rank);
            Hash h = jackpot_hash(w, as);
            for (uint32_t x : w) for (int i = 0; i < 4; i++) words.push_back((uint8_t)(x >> (8 * i)));
            hashes.insert(hashes.end(), h.b, h.b + 32);
            if (tiles == 0) expect(H(h) == hx("tile0_hash"), "hash of tile 0");
            if (!have || !U256::from_le(best.b).le(U256::from_le(h.b))) { best = h; bro = ro; bco = co; have = true; }
            tiles++;
        } }
    expect(tiles == std::stoul(kv["tiles"]), "number of tiles");
    expect(H(b3::hash(words.data(), words.size())) == hx("words_digest"), "jackpot words (all tiles)");
    expect(H(b3::hash(hashes.data(), hashes.size())) == hx("hashes_digest"), "jackpot hashes (all tiles)");
    expect(H(best) == hx("best_hash"), "best hash");

    for (uint32_t nbits : {0x207fffffu, 0x1d00ffffu, 0x1b0404cbu, 0x1e0fffffu}) {
        char key[40]; snprintf(key, sizeof key, nbits == 0x207fffffu ? "bound_nbits_%08x" : "bound_%08x", nbits);
        // The official bound published here is the simple bound (without penalty); at rank 128 the two coincide.
        U256 b = U256::from_nbits(nbits).mul_sat((uint64_t)cfg.h() * cfg.w() * cfg.dot_len());
        expect(H(b.to_le()) == kv[key], std::string("bound ") + key);
    }

    std::vector<size_t> rows, cols;
    for (uint32_t r : rp) rows.push_back(bro + r);
    for (uint32_t c : cp) cols.push_back(bco + c);
    auto proof = serialize_plain_proof(m, n, k, rank, matrix_proof(ta, (const uint8_t*)a.data(), rows, k),
                                       matrix_proof(tb, (const uint8_t*)bt.data(), cols, k));
    expect(proof.size() == std::stoul(kv["proof_len"]), "proof size");
    expect(H(b3::hash(proof.data(), proof.size())) == hx("proof_digest"), "serialized proof");
    expect(base64(proof) == kv["proof_b64"], "base64 proof");
    expect(kv["official_verify"] == "ok", "the official verifier accepts the vector");

    // Incremental update of a leaf = full rebuild.
    a[5] = (int8_t)(a[5] == 3 ? 4 : 3);
    ta.update_leaf(0);
    expect(ta.root() == MerkleTree((const uint8_t*)a.data(), a.size(), jk).root(), "incremental Merkle update");

    printf("%s: m=%zu n=%zu k=%zu rank=%zu h=%u w=%u, %zu tiles: %s\n", path, m, n, k, rank, cfg.h(), cfg.w(), tiles,
           g_fail == before ? "ok" : "FAILED");
}

int main(int argc, char** argv) {
    // Official BLAKE3 vectors (input = bytes i % 251).
    struct { size_t len; const char* hex; } kat[] = {
        {0, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"},
        {1, "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"},
        {1024, "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"},
        {1025, "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"},
        {2048, "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"},
        {5120, "9cadc15fed8b5d854562b26a9536d9707cadeda9b143978f319ab34230535833"},
        {31744, "62b6960e1a44bcc1eb1a611a8d6235b6b4b78f32e7abc4fb4c6cdcce94895c47"},
    };
    for (auto& t : kat) {
        std::vector<uint8_t> in(t.len);
        for (size_t i = 0; i < t.len; i++) in[i] = (uint8_t)(i % 251);
        expect(to_hex(b3::hash(in.data(), in.size()).b, 32) == t.hex, "BLAKE3 KAT length " + std::to_string(t.len));
    }
    printf("BLAKE3: %s\n", g_fail ? "FAILED" : "official vectors ok");
    for (int i = 1; i < argc; i++) run(argv[i]);
    printf(g_fail ? "CORE TEST: %d FAILURE(S)\n" : "CORE TEST: ok\n", g_fail);
    return g_fail != 0;
}
