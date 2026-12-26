#!/usr/bin/env python3
"""rawpatch.py CUBIN RAW.json: after CuAssembler, replace each marker instruction IADD3 RZ, RZ, 0x5eedNNNN, RZ
of gemm_kernel<false> by the original 16-byte encoding listed in RAW.json (see generic_raw in
transforms/tp_poll.py), then check with cuobjdump that every patched instruction disassembles exactly to its
original text and that no marker is left. Exits non-zero on any mismatch (=> no hand cubin is shipped)."""
import json, re, struct, subprocess, sys
cub, rawf = sys.argv[1], sys.argv[2]
raw = json.load(open(rawf))
data = bytearray(open(cub, 'rb').read())
# ELF64 section headers -> file offset of the gemm_kernel<false> text section
shoff, = struct.unpack_from('<Q', data, 0x28); shentsize, shnum, shstrndx = struct.unpack_from('<HHH', data, 0x3a)
def sh(i): return struct.unpack_from('<IIQQQQIIQQ', data, shoff + i * shentsize)
strtab = sh(shstrndx)[4]
name = lambda o: data[strtab + o:data.index(0, strtab + o)].decode()
sec = [(name(sh(i)[0]), sh(i)[4]) for i in range(shnum)]
txt = [(n, off) for n, off in sec if n.startswith('.text.') and 'gemm_kernelILb0E' in n]
if len(txt) != 1:
    sys.exit(f"rawpatch: {len(txt)} gemm_kernel<false> text sections")
base = txt[0][1]
def dis():
    out, on = {}, False
    for l in subprocess.run(['cuobjdump', '-sass', cub], capture_output=True, text=True, check=True).stdout.split('\n'):
        if 'Function :' in l: on = 'gemm_kernelILb0E' in l
        m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s*(.*?)\s*;", l) if on else None
        if m: out[int(m.group(1), 16)] = re.sub(r"\s+", " ", m.group(2))
    return out
d = dis()
pos = {}
for off, t in d.items():
    m = re.fullmatch(r"IADD3 RZ, RZ, (0x5eed[0-9a-f]{4}), RZ", t)
    if m: pos[m.group(1)] = off
for r in raw:
    if r['marker'] not in pos:
        sys.exit(f"rawpatch: marker {r['marker']} not found")
    o = base + pos[r['marker']]
    struct.pack_into('<QQ', data, o, int(r['lo'], 16), int(r['hi'], 16))
open(cub, 'wb').write(data)
d = dis()
for r in raw:
    if d.get(pos[r['marker']]) != re.sub(r"\s+", " ", r['text']):
        sys.exit(f"rawpatch: {r['marker']} at {pos[r['marker']]:#x} disassembles to {d.get(pos[r['marker']])!r}, expected {r['text']!r}")
if any(re.fullmatch(r"IADD3 RZ, RZ, 0x5eed[0-9a-f]{4}, RZ", t) for t in d.values()):
    sys.exit("rawpatch: markers left")
print(f"rawpatch: {len(raw)} instructions restored to their compiled encodings")
