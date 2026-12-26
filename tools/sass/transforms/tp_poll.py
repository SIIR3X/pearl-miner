#!/usr/bin/env python3
"""Shipped transform (build_hand.sh convention: IN.cuasm OUT.cuasm [KERNEL_SUBSTR] [addr=count ...]):
the shape-based poll rewrite tools/sass/tp_poll.py applied to every progress-word poll of the
persistent 128x256 NBUF=4 gemm_kernel<false>.

Each ptxas AWAIT loop is found by its SHAPE (LDS.64 [P]; 8 ALU; @P0 BRA; LDS.64 [P+8]; 8 ALU;
@P0 BRA), not by offset or label number, so adding kernels / renumbering .L_x_N labels does not
matter. The progress-word base (the address of the LDS.64 that starts a poll loop) identifies the
shared-memory layout; only the shipped one is accepted:
  128x256 NBUF=4 (swizzled 64-byte rows, jackpot words in a global scratch): base 0x18000
  (= 4 * (128 + 256) * 64), 4 polls (the peeled first step and the steady-state loop, two slices each).
Exits non-zero (=> the build ships no hand cubin, reason in <cubin>.status, the runtime falls back
to the compiled kernel) on an unknown base or unless EXACTLY the expected number of polls was
rewritten.

The kernel's generic 64-bit LD.E/ST.E (jackpot scratch) cannot be expressed in CuAssembler syntax:
they are emitted as marker instructions and restored afterwards by tools/sass/rawpatch.py (see
generic_raw below)."""
import json, os, re, shutil, subprocess, sys, tempfile
here = os.path.dirname(os.path.abspath(__file__))
core = os.path.join(here, '..', 'tp_poll.py')
inp, out = sys.argv[1], sys.argv[2]
rest = sys.argv[3:]
if rest and not re.fullmatch(r"0x[0-9a-fA-F]+=\d+", rest[0]):
    kernel = rest.pop(0)
    if kernel != "gemm_kernelILb0E":
        sys.exit(f"tp_poll: only gemm_kernel<false> is supported (got {kernel})")
def detect(path):
    """Progress-word array of the kernel: the address of the LDS.64 that starts a poll loop (an
    LDS.64 [imm] right after a .L_x label). The shipped kernel has only the copies-done array (cw)."""
    lines = open(path).read().split('\n')
    st = next(i for i, l in enumerate(lines) if '.section' in l and '.text.' in l and 'gemm_kernelILb0E' in l)
    addrs = set()
    for i in range(st + 1, len(lines)):
        if re.match(r'\s*\.section\s', lines[i]):
            break
        m = re.search(r"LDS\.64 R\d+, \[(0x[0-9a-f]+)\]", lines[i])
        if m and lines[i - 1].strip().startswith('.L_x_'):
            addrs.add(int(m.group(1), 16))
    if not addrs:
        sys.exit("tp_poll: no poll loop found (ptxas output changed?)")
    cw = min(addrs)
    if cw not in LAYOUTS:
        sys.exit(f"tp_poll: unknown progress-word base {cw:#x} (ptxas output or FSMEM layout changed?)")
    name, n = LAYOUTS[cw]
    # NBUF=4: no reads-done word at all, (I2) follows from (I1) (gpu_miner.cu INVARIANT)
    if any(a != cw for a in addrs):
        sys.exit(f"tp_poll: unexpected poll addresses {sorted(hex(a) for a in addrs)}")
    print(f"tp_poll: layout {name} (cw {cw:#x})")
    return [(f"{cw:#x}", n)]


LAYOUTS = {0x18000: ("128x256/NBUF4/swizzled, jackpot in global scratch", "4")}


def generic_raw(src, dst, cub, rawout):
    """The kernel keeps the jackpot words in a global scratch behind an opaque pointer: ptxas emits
    generic LD.E/ST.E [Rn.64+imm] for them (with LDG/STG it spills the main loop, measured), and CuAssembler has
    no record for generic (nor global) accesses with a 64-bit address. Those instructions are not edited, so
    each is kept as its exact compiled encoding (opcode, operands and control bits), read with cuobjdump from
    orig.cubin next to the input (build_hand.sh layout) and matched by original offset + text. CuAssembler skips
    directives in kernel text, so the line becomes a unique marker IADD3 RZ, RZ, 0x5eedNNNN, RZ (harmless: writes
    RZ) with the same control field, and <out>.raw lists marker -> encoding: build_hand.sh then patches the
    assembled cubin (tools/sass/rawpatch.py, which checks the result disassembles to the original text).
    Returns the number of instructions emitted raw."""
    lines = open(src).read().split('\n')
    st = next(i for i, l in enumerate(lines) if '.section' in l and '.text.' in l and 'gemm_kernelILb0E' in l)
    todo, raw = [], []
    for i in range(st + 1, len(lines)):
        if re.match(r'\s*\.section\s', lines[i]):
            break
        if re.search(r"\b(LD|ST)\.E\b", lines[i]):
            m = re.search(r"/\*([0-9a-f]{4,})\*/\s*(.*?)\s*;", lines[i])
            if not m or not re.search(r"\[R\d+\.64(\+0x[0-9a-f]+)?\]", m.group(2)):
                sys.exit(f"tp_poll: unexpected generic access {lines[i].strip()!r} (ptxas output changed?)")
            todo.append((i, int(m.group(1), 16), m.group(2)))
    if todo:
        if not os.path.exists(cub):
            sys.exit(f"tp_poll: generic accesses present but no {cub} to take their encodings from")
        sass = subprocess.run(['cuobjdump', '-sass', cub], capture_output=True, text=True, check=True).stdout.split('\n')
        enc, on = {}, False
        for j, l in enumerate(sass):
            if 'Function :' in l:
                on = 'gemm_kernelILb0E' in l
            m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s*(.*?)\s*;\s*/\* (0x[0-9a-f]{16}) \*/", l) if on else None
            if m:
                hi = re.search(r"/\* (0x[0-9a-f]{16}) \*/", sass[j + 1])
                enc[int(m.group(1), 16)] = (m.group(2), m.group(3), hi.group(1))
        for i, off, text in todo:
            t, lo, hi = enc.get(off, (None, None, None))
            if t is None or re.sub(r"\s+", " ", t) != re.sub(r"\s+", " ", text):
                sys.exit(f"tp_poll: no matching encoding for {text!r} at {off:#x} in {cub}")
            k = len(raw)
            raw.append({"marker": f"0x5eed{k:04x}", "lo": lo, "hi": hi, "text": text})
            ctrl = re.match(r"(\s*\[[^\]]*\]\s*/\*[0-9a-f]+\*/\s*)", lines[i]).group(1)
            lines[i] = f"{ctrl}IADD3 RZ, RZ, 0x5eed{k:04x}, RZ ;   // raw: {text}"
    open(dst, 'w').write('\n'.join(lines))
    if raw:
        json.dump(raw, open(rawout, 'w'), indent=0)
    return len(todo)


want = [tuple(a.split('=')) for a in rest] or detect(inp)
tmp = tempfile.mkdtemp()
cur = inp
for i, (addr, n) in enumerate(want):
    nxt = os.path.join(tmp, f"s{i}.cuasm")
    r = subprocess.run([sys.executable, core, cur, nxt, addr], capture_output=True, text=True)
    sys.stdout.write(r.stdout); sys.stderr.write(r.stderr)
    if r.returncode != 0:
        sys.exit(f"tp_poll: rewrite of the polls on {addr} failed")
    m = re.search(r"(\d+) polls rewritten", r.stdout)
    if not m or m.group(1) != n:
        sys.exit(f"tp_poll: expected {n} polls on {addr}, rewrote {m.group(1) if m else 0} (ptxas output changed?)")
    cur = nxt
# last (the poll rewrite's liveness checks must still see these instructions as text)
nxt = os.path.join(tmp, "raw.cuasm")
if os.path.exists(out + '.raw'):
    os.remove(out + '.raw')
ng = generic_raw(cur, nxt, os.path.join(os.path.dirname(os.path.abspath(inp)), 'orig.cubin'), out + '.raw')
if ng:
    print(f"tp_poll: {ng} generic jackpot accesses emitted raw")
cur = nxt
shutil.move(cur, out)
print(f"tp_poll: {', '.join(f'{a}: {n} polls' for a, n in want)} rewritten -> {out}")
