# Security

## Reporting a problem

Please do not open a public issue for a vulnerability. Report it privately to
the maintainer through GitHub's private vulnerability reporting (the
repository's Security tab, "Report a vulnerability"), with
what you observed and how to reproduce it. There is no bounty and no
guaranteed response time: this is a personal project.

Of particular interest:

- any way to make the miner contact a pool, or any other host, without going
  through the local Tor proxy, or to leak the real IP address or a local DNS
  query;
- any way to make it send a share or a login other than the configured one;
- memory-safety problems in the parsing of pool messages or of Tor's output.

## What the miner handles

- It never needs a private key, seed or wallet file. Only a public payout
  address or a pool account name is configured. Do not put anything else in
  `.env`.
- `.env` and `assets/bridges.txt` are local files, ignored by Git. Bridge
  lines are sensitive: a published bridge gets blocked.
- The programs save the payout address, the worker name and the Tor choice in
  a settings file readable by your user only (`~/.config/pearl-miner/config`
  on Linux, `%APPDATA%\PearlMiner\settings.ini` on Windows). Logs show the
  address with its middle hidden.
- The Windows program and the distributable Linux program embed the bridge
  list they were built with. Anyone who
  has the executable can extract it, so do not distribute a build that
  contains bridges you want to keep private.

## Limits you should know

- The kill switch is at application level (no code path to the pool without
  the proxy, and mining stops when the miner's own Tor dies). It is not a
  firewall rule and does not cover other programs on the machine.
- Routing through Tor hides the IP address from the pool, not the payout
  address or account, which identifies the miner to the pool by design.
- With `PEARL_PROXY`, the miner trusts whatever listens on that loopback
  port; it only checks that traffic exits through Tor.
- Binaries are not signed and no official build is published: build from
  source, and verify the Tor Expert Bundle signature yourself before
  embedding it.
