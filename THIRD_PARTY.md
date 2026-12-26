# Third-party code, data and tools

## In this repository

| Path | What | Origin | Licence |
|---|---|---|---|
| `third_party/nlohmann/json.hpp` | JSON for Modern C++, single header, unmodified | https://github.com/nlohmann/json | MIT (`third_party/nlohmann/LICENSE.MIT`) |
| `src/core/pearl.cpp`, `pearl.h` | C++ port of the pearlhash V3 reference (crates `zk-pow`, `pearl-blake3`) | https://github.com/pearl-research-labs/pearl | ISC (`third_party/licenses/pearl-ISC.txt`) |
| `tests/vectors/*.txt` | Test vectors computed by the official code through `tools/oracle` | same | same |
| `src/core/blake3.*` | BLAKE3 written from the specification; known-answer values in `tests/test_core.cpp` | https://github.com/BLAKE3-team/BLAKE3-specs | specification and reference vectors: CC0 1.0 / Apache-2.0 |
| `src/core/testgen.h`, `tools/oracle/src/main.rs` | splitmix64 generator (test data) | public-domain algorithm by Sebastiano Vigna | public domain |

The pool messages follow the specification published by Kryptex (https://github.com/kryptex/spec);
no code was taken from it.

## Not in this repository, needed to build or run

| Component | Used for | Licence | Note |
|---|---|---|---|
| NVIDIA CUDA toolkit and runtime, NVML | kernels, GPU sensors | NVIDIA EULA (proprietary) | the distributable builds link the CUDA runtime statically: check the EULA's redistribution terms before distributing a binary |
| OpenSSL 3 | TLS | Apache-2.0 | linked statically in the distributable builds |
| Tor, lyrebird (WebTunnel client) and the libraries shipped in the Tor Expert Bundle | network | BSD-3-Clause and the licences listed in the bundle | embedded in `PearlMiner.exe` and in the distributable `pearl-miner` |
| CuAssembler | optional hand-SASS pipeline (`tools/sass`) | see https://github.com/cloudcores/CuAssembler | used as a tool at build time, not included, not linked |
| Official Pearl crates and their Rust dependencies | `tools/oracle` only | ISC; dependencies as listed by `Cargo.lock` | never linked into the miner |

A binary that embeds Tor, lyrebird and OpenSSL must be distributed with their licence texts and
notices.
