# Changelog

## 1.0.0 - 2026-12-26

Initial public release.

- GPU miner for Pearl (pearlhash V3, dense, rank 128): INT8 Tensor Core kernel for RTX 30 and
  later, optional hand-tuned SASS rewrite of its synchronisation loops on RTX 40, simpler kernel
  for RTX 20, scalar fallback.
- CPU reference checked against the official Pearl code; every hit reported by the card is
  recomputed on the CPU before it is sent.
- Pool client (Stratum over TLS, Kryptex dialect) that only connects through a local Tor SOCKS5
  proxy, with a Tor exit check and an application-level kill switch.
- Linux / WSL2 program with a terminal dashboard, Windows program with a window.

The kernel's version history and measurements are in `docs/PERFORMANCE.md`.
