#!/usr/bin/env python3
"""Small library for editing the gemm_kernel<false> section of a CuAssembler .cuasm.

Instructions are addressed by their ORIGINAL byte offset (the /*xxxx*/ comment), so a
transform script written against one ptxas build is checked (asserts on the expected
text) and re-applicable after a rebuild only if the code at those offsets is unchanged;
the `expect` checks make a stale script fail loudly instead of silently mis-editing.

Control field "[B------:R-:W-:Y:S04]":
  B = wait mask over scoreboards 0..5 ('-' or the digit), R = read scoreboard set
  (released when the source registers have been read), W = write scoreboard set
  (released when the result is written), Y = yield hint ('Y' or '-'), S = stall cycles.
"""
import re

KERNEL = "gemm_kernelILb0"
LINE_RE = re.compile(r"^(\s*)\[B([-0-5]{6}):R([-0-5]):W([-0-5]):([Y-]):S(\d\d)\](\s*)/\*([0-9a-f]{4,})\*/(\s*)(.*?)(\s*;.*)$")


class Ins:
    def __init__(self, lineno, m):
        self.lineno = lineno
        (self.ind, wait, self.rsb, self.wsb, self.yld, stall, self.sp1, addr, self.sp2, self.text,
         self.tail) = m.groups()
        self.wait = {int(c) for c in wait if c != '-'}
        self.stall = int(stall)
        self.addr = int(addr, 16)
        self.addrw = len(addr)
        self.deleted = False
        self.after = []          # new Ins objects emitted right after this one

    def ctrl(self):
        w = ''.join(str(i) if i in self.wait else '-' for i in range(6))
        return f"[B{w}:R{self.rsb}:W{self.wsb}:{self.yld}:S{self.stall:02d}]"

    def render(self):
        return f"{self.ind}{self.ctrl()}{self.sp1}/*{self.addr:0{self.addrw}x}*/{self.sp2}{self.text}{self.tail}"

    def __repr__(self):
        return f"{self.addr:05x} {self.ctrl()} {self.text}"


class Cuasm:
    def __init__(self, path, kernel=KERNEL):
        self.lines = open(path).read().split('\n')
        start = next(i for i, l in enumerate(self.lines) if '.section' in l and '.text.' in l and kernel in l)
        end = next((i for i in range(start + 1, len(self.lines)) if re.match(r'\s*\.section\s', self.lines[i])),
                   len(self.lines))
        self.ins = []
        for i in range(start, end):
            m = LINE_RE.match(self.lines[i])
            if m:
                self.ins.append(Ins(i, m))
        self.by_addr = {x.addr: x for x in self.ins}

    def __getitem__(self, addr):
        return self.by_addr[addr]

    def expect(self, addr, substr):
        t = self.by_addr[addr].text
        assert substr in t, f"{addr:#x}: expected {substr!r}, found {t!r} (stale transform for this build?)"
        return self.by_addr[addr]

    def range(self, lo, hi):
        return [x for x in self.ins if lo <= x.addr <= hi]

    def new(self, ctrl, text, like=None):
        """A new instruction (not yet placed). ctrl like '[B-1----:R-:W0:-:S01]'."""
        m = LINE_RE.match(f"      {ctrl}         /*ffff*/                   {text} ;")
        assert m, (ctrl, text)
        x = Ins(-1, m)
        return x

    def insert_after(self, addr, *new):
        self.by_addr[addr].after.extend(new)

    def move_after(self, src, dst):
        """Move instruction at src to right after dst (same instruction count)."""
        x = self.by_addr[src]
        y = Ins.__new__(Ins); y.__dict__.update(x.__dict__); y.after = []; y.deleted = False
        x.deleted = True
        self.by_addr[dst].after.append(y)
        return y

    def delete(self, addr, carry_stall=True):
        """Delete an instruction. Its stall cycles are added to the previous surviving instruction
        (capped at 15) so fixed-latency producer->consumer distances across it are preserved --
        and its yield hint 'Y' is carried too: deleting the tail DEPBAR (the only Y on the
        loop-exit/back-edge path) made a kernel hang deterministically in a 1-CTA test."""
        x = self.by_addr[addr]
        x.deleted = True
        if carry_stall:
            i = self.ins.index(x)
            p = next(y for y in reversed(self.ins[:i]) if not y.deleted)
            p.stall = min(15, p.stall + x.stall)
            if x.yld == 'Y':
                p.yld = 'Y'   # dropping the only yield hint on the loop-exit path livelocked the CTA (measured)

    def count_delta(self):
        return sum(len(x.after) for x in self.ins) - sum(x.deleted for x in self.ins)

    def save(self, path, allow_resize=False):
        d = self.count_delta()
        assert allow_resize or d == 0, f"instruction count changed by {d} (in-place splice needs same size)"
        out = list(self.lines)
        for x in self.ins:
            r = [] if x.deleted else [x.render()]
            r += [y.render() for y in x.after]
            out[x.lineno] = '\n'.join(r) if r else None
        open(path, 'w').write('\n'.join(l for l in out if l is not None))


def regs_of(text):
    """Registers named in an instruction text (R-numbers, ignoring RZ), with .64/.128 and
    multi-register operands NOT expanded (caller handles widths)."""
    return [int(r) for r in re.findall(r"\bR(\d+)\b", text)]


def rename(text, mapping):
    """Rename registers in an instruction text: mapping {old: new}."""
    return re.sub(r"\bR(\d+)\b", lambda m: f"R{mapping.get(int(m.group(1)), int(m.group(1)))}", text)
