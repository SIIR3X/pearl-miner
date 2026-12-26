#!/usr/bin/env python3
"""Generates assets/pearl.ico (the application and tray icon) without third-party modules.

    python3 windows/make_icon.py assets/pearl.ico

A shaded pearl on a transparent background, at 16, 24, 32, 48, 64 and 256 px (PNG entries).
"""
import math
import struct
import sys
import zlib


def png(size: int) -> bytes:
    rows = []
    c = (size - 1) / 2.0
    r = size * 0.44
    for y in range(size):
        row = bytearray([0])  # filter: none
        for x in range(size):
            # 4x4 supersampling for a smooth edge
            acc = [0.0, 0.0, 0.0, 0.0]
            for sy in range(4):
                for sx in range(4):
                    px = x + (sx + 0.5) / 4 - 0.5
                    py = y + (sy + 0.5) / 4 - 0.5
                    dx, dy = (px - c) / r, (py - c) / r
                    d2 = dx * dx + dy * dy
                    if d2 > 1.0:
                        continue
                    nz = math.sqrt(1.0 - d2)
                    # light from the upper left
                    lx, ly, lz = -0.45, -0.55, 0.70
                    diff = max(0.0, dx * lx + dy * ly + nz * lz)
                    spec = max(0.0, diff) ** 24
                    base = (0.62, 0.70, 0.86)  # bluish pearl
                    tint = 0.35 + 0.65 * diff
                    for i in range(3):
                        acc[i] += min(1.0, base[i] * tint + 0.9 * spec + 0.06)
                    acc[3] += 1.0
            a = acc[3] / 16.0
            if acc[3]:
                rgb = [int(255 * v / acc[3]) for v in acc[:3]]
            else:
                rgb = [0, 0, 0]
            row += bytes(rgb + [int(255 * a)])
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 else "assets/pearl.ico"
    sizes = [16, 24, 32, 48, 64, 256]
    images = [png(s) for s in sizes]
    header = struct.pack("<HHH", 0, 1, len(sizes))
    offset = 6 + 16 * len(sizes)
    entries = b""
    for s, img in zip(sizes, images):
        entries += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(img), offset)
        offset += len(img)
    with open(out, "wb") as f:
        f.write(header + entries + b"".join(images))


if __name__ == "__main__":
    main()
