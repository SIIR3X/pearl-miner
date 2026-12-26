# Contributing

This is a small personal project. Bug reports, measurements on other cards and fixes are welcome.

## Before you open a pull request

1. Build and run the tests (`core` and `net` run anywhere, `gpu` needs an NVIDIA card):
   ```sh
   cmake -S . -B build && cmake --build build -j
   ctest --test-dir build --output-on-failure
   ```
   Say in the pull request which tests you ran and on which card.
2. A kernel change must pass the steps of "Before keeping a kernel change" in
   [docs/TESTING.md](docs/TESTING.md): bit-exact against the CPU reference, with and without the
   hand-SASS cubin, and proofs accepted by the official verifier.
3. Do not edit `tests/vectors` by hand: they are produced by the official code (`tools/oracle`).
4. Performance claims need numbers and their conditions (card, driver, dimensions, command, number
   of runs), as in [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Rules

- No network path that bypasses the local Tor proxy.
- No secret in the repository: no payout address, pool account, bridge line, host name or log of
  a real session. `.env` and `assets/bridges.txt` are ignored by Git for that reason.
- No program variant that hides from its user where the payouts go.
- No third-party code or binary without its licence, recorded in `THIRD_PARTY.md`.
- Only code you wrote yourself or code under a compatible open-source licence. Nothing obtained by
  disassembling, decompiling or otherwise analysing software whose licence forbids it.

## Style

C++17, four-space indentation, comments in English that say why. Commit messages:
`type(scope): description`, imperative, in English, at most 72 characters (types: feat, fix, docs,
refactor, test, perf, build, ci, chore, revert).
