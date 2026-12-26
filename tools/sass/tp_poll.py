#!/usr/bin/env python3
"""tp_poll.py: shape-based rewrite of the progress-word poll loops of gemm_kernel<false> (CuAssembler
.cuasm in, .cuasm out). Finds every ptxas AWAIT loop of the shape

  .L_x_N:  LDS.64 Rd, [P]      ; 8 ALU ops (64-bit SWAR compare against ch) ; @P0 BRA .L_x_N
           LDS.64 Rd, [P+8]    ; 8 ALU ops                                   ; @P0 BRA .L_x_N

and replaces the 20 instructions by 15: both words loaded up front (two independent LDS.64 into
Rd..Rd+3), then per 32-bit half  t = (w | 0x80008000) - ch*0x10001  computed as LOP3 + IMAD with
the immediate (no scratch register needed), behind <=> (t0&t1&t2&t3&0x80008000) != 0x80008000.
This is the source's BEHIND_ANY test (checked by brute force for ch <= 32767, see
docs/SASS_PIPELINE.md). The ptxas setup instructions before the loop are left alone (they only
write the loop's own dead registers). Checks (asserts): the old loop names only Rd..Rd+3, ch and
pure scratch registers (written before read inside the loop); all of them are written before
being read on the fall-through path after the loop (scan up to the first branch). The freed slots
become NOPs at the kernel tail (same-size splice).

usage: tp_poll.py in.cuasm out.cuasm P     (P = address of the progress-word array, e.g. 0x18000)
"""
import re, sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sasslib import Cuasm, regs_of

c = Cuasm(sys.argv[1])
P = int(sys.argv[3], 16) if len(sys.argv) > 3 else 0x18800
live = [x for x in c.ins]
removed = 0
WIDTH = [(r"\.128\b|LDSM\.16\.M88\.4|IMMA", 4), (r"\.64\b|\.WIDE", 2)]


def width(op):
    for pat, w in WIDTH:
        if re.search(pat, op):
            return w
    return 1


label_at = {}
for k, x in enumerate(live):
    l = c.lines[x.lineno - 1].strip()
    if l.startswith('.L_x_') and l.endswith(':'):
        label_at[l[:-1]] = k


def parse(x):
    t = re.sub(r"^@!?U?P\w+\s+", "", x.text)
    op, _, rest = t.partition(' ')
    ops = [o.strip() for o in rest.split(',')]
    dst = set()
    if op.startswith('SHFL') and len(ops) > 1 and re.fullmatch(r"!?P[T\d]", ops[0]) and re.fullmatch(r"R\d+", ops[1]):
        ops = ops[1:]; rest = ', '.join(ops)          # SHFL.BFLY Pd, Rd, ...: the register result is the 2nd operand
    if ops and re.fullmatch(r"R\d+", ops[0]) and not op.startswith(('ST', 'RED', 'ATOM', 'BRA', 'ISETP')):
        r0 = int(ops[0][1:]); dst = set(range(r0, r0 + width(op)))
        srcs = regs_of(','.join(ops[1:]))
    else:
        srcs = regs_of(rest)
    rd = set()
    # Address operands [Rn+imm] / [Rn.64+imm] are 1 (2 with .64) registers whatever the op width
    # (an LDSM.16.M88.4 address used to be expanded to 4 registers: false "live" reports).
    addr = re.findall(r"\[([^\]]*)\]", rest)
    aregs = []
    for a in addr:
        for m in re.finditer(r"\bR(\d+)(\.64)?\b", a):
            aregs.append(int(m.group(1)))
            rd |= set(range(int(m.group(1)), int(m.group(1)) + (2 if m.group(2) else 1)))
    nonaddr = re.sub(r"\[[^\]]*\]", "", rest)
    srcs = regs_of(','.join(nonaddr.split(',')[1:])) if dst else regs_of(nonaddr)
    if re.match(r"IMAD\.WIDE\b", op) and dst:
        # IMAD.WIDE(.U32) Rd, Ra, Rb|imm, Rc: Ra/Rb are 32-bit, only the addend Rc is a 64-bit pair (the
        # blanket expansion below made Ra+1 look read: false "live" report)
        so = [o.strip() for o in nonaddr.split(',')[1:]]
        for j, o in enumerate(so):
            mm = re.match(r"-?R(\d+)", o)
            if mm:
                r = int(mm.group(1)); rd |= set(range(r, r + (2 if j == 2 else 1)))
        return op, x.text.startswith('@'), dst, rd
    for r in srcs:                 # conservative: expand every other source by the op width
        rd |= set(range(r, r + width(op)))
    return op, x.text.startswith('@'), dst, rd


def guard(x):
    m = re.match(r"^@(!?U?P\w+)\s+", x.text)
    return m.group(1) if m else None


def preds_written(x):
    t = re.sub(r"^@!?U?P\w+\s+", "", x.text)
    op, _, rest = t.partition(' ')
    if op.startswith(('R2P', 'P2R')) and 'PR' in rest:
        return {'*'}
    first = rest.split(',')[0].strip()
    w = set()
    if op.startswith(('ISETP', 'FSETP', 'PLOP3', 'DSETP', 'HSETP')):
        w |= {o.strip() for o in rest.split(',')[:2] if re.fullmatch(r"U?P\d", o.strip())}
    elif re.search(r"\bP\d\b", rest) and re.fullmatch(r"R\d+", first):
        w |= {o.strip() for o in rest.split(',')[1:2] if re.fullmatch(r"P\d", o.strip())}   # carry-out (IADD3 R, P0, ...)
    return w


def dead_after(i, regs, seen=None, condw=None):
    """True if every register of regs is written before being read on every path from index i+1
    (follows branches through the kernel's labels; EXIT ends a path). A write under @Px followed
    by a read under the same @Px (Px not rewritten in between) counts as written for that read."""
    seen = set() if seen is None else seen
    condw = dict(condw or {})
    todo = set(regs)
    k = i + 1
    while k < len(live) and todo:
        key = (k, frozenset(todo), frozenset(condw.items()))
        if key in seen:
            return True
        seen.add(key)
        x = live[k]
        op, pred, dst, rd = parse(x)
        g = guard(x)
        bad = {r for r in rd & todo if not (g and condw.get(r) == g)}
        if bad:
            print(f"  live: {x}"); return False
        if not pred:
            todo -= dst
        else:
            for r in dst & todo:
                condw[r] = g
        pw = preds_written(x)
        if pw:
            condw = {r: q for r, q in condw.items() if '*' not in pw and q.lstrip('!') not in pw}
        if op == 'EXIT' and not pred:
            return True
        if op.startswith('BRA') or op.startswith('CALL'):
            m = re.search(r"`\((\.L_x_\d+)\)", x.text)
            if not m:
                print(f"  indirect branch: {x}"); return False
            tgt = label_at[m.group(1)]
            if not dead_after(tgt - 1, todo, seen, condw):
                return False
            if not pred:
                return True
        if op.startswith(('RET', 'BRX', 'JMX')):
            print(f"  unhandled control flow: {x}"); return False
        k += 1
    return not todo


i = 0
npoll = 0
while i < len(live):
    x = live[i]
    m = re.fullmatch(rf"LDS\.64 R(\d+), \[{P:#x}\]", x.text)
    lab = c.lines[x.lineno - 1].strip()
    if m and lab.startswith('.L_x_') and lab.endswith(':'):
        d = int(m.group(1)); label = lab[:-1]
        mp = re.fullmatch(rf"@P(\d) BRA `\({label}\)", live[i + 9].text)
        assert mp, live[i + 9]
        pn = mp.group(1)                       # loop predicate (P0 in the shipped kernel)
        # number of 64-bit words checked by this loop: 2 (one progress array of 8 warps) or 4 (two
        # contiguous arrays checked in one loop; not produced by the shipped kernel)
        nseg = 2
        if (i + 39 < len(live) and live[i + 20].text == f"LDS.64 R{d}, [{P + 16:#x}]"
                and live[i + 30].text == f"LDS.64 R{d}, [{P + 24:#x}]"):
            nseg = 4
        N = 10 * nseg
        blk = live[i:i + N]
        for sgm in range(1, nseg):
            assert blk[10 * sgm].text == f"LDS.64 R{d}, [{P + 8 * sgm:#x}]", blk[10 * sgm]
        for sgm in range(nseg):
            assert re.fullmatch(rf"@P{pn} BRA `\({label}\)", blk[10 * sgm + 9].text), blk[10 * sgm + 9]
        chs = {int(mm.group(1)) for y in blk for mm in [re.search(r"IMAD\.WIDE\.U32 R\d+, R(\d+), -0x10001", y.text)] if mm}
        assert len(chs) == 1, chs
        ch = chs.pop()
        used = {r for y in blk for r in regs_of(y.text)}
        # Registers the old loop names besides Rd, Rd+1, ch: compare temporaries (written before
        # read inside the loop) or live-in setup values (ptxas' precomputed high half). The rewrite
        # does not write the temporaries any more, so all of them must be dead after the loop.
        extra = used - {d, d + 1, ch}
        for r in extra:
            first = next(y for y in blk if r in regs_of(y.text))
            _, _, dst, rd = parse(first)
            # live-in (read before written): must never be written inside the loop (the rewrite drops
            # the reads and leaves its value untouched)
            assert (r in dst and r not in rd) or r in (d + 2, d + 3) or not any(r in parse(y)[2] for y in blk), \
                f"poll at {x.addr:#x}: R{r} read before written and also written in the loop: {first}"
        assert dead_after(i + N - 1, {d, d + 1} | extra), f"poll at {x.addr:#x}: R{d},R{d+1}/{extra} live after the loop"
        # Further data pairs (LDS.64 needs an even-aligned pair): Rd+2 if free, else the first free
        # even pairs (not ch, not Rd/Rd+1, dead after the loop).
        qs = []
        for cand in [d + 2] + [r for r in sorted(extra) if r % 2 == 0] + list(range(0, 254, 2)):
            if len(qs) == nseg - 1:
                break
            if {cand, cand + 1} & ({d, d + 1, ch} | {q + o for q in qs for o in (0, 1)}) or cand + 1 > 254:
                continue
            if dead_after(i + N - 1, {cand, cand + 1}):
                qs.append(cand)
        assert len(qs) == nseg - 1, f"poll at {x.addr:#x}: no free register pair"
        q = qs[0]
        R = [d, d + 1] + [q + o for q in qs for o in (0, 1)]
        for y in blk[1:]:
            y.deleted = True
        x.text = f"LDS.64 R{d}, [{P:#x}]"; x.wait = set(); x.rsb = '-'; x.wsb = '1'; x.yld = '-'; x.stall = 2
        seq = [("[B------:R-:W1:-:S02]", f"LDS.64 R{qq}, [{P + 8 * (k + 1):#x}]") for k, qq in enumerate(qs)]
        nv = len(R)
        seq += [("[B-1----:R-:W-:-:S01]" if k == 0 else "[B------:R-:W-:-:S01]", f"LOP3.LUT R{R[k]}, R{R[k]}, 0x80008000, RZ, 0xfc, !PT") for k in range(nv)]
        seq[-1] = ("[B------:R-:W-:-:S02]", seq[-1][1])
        seq += [("[B------:R-:W-:-:S02]", f"IMAD R{R[k]}, R{ch}, -0x10001, R{R[k]}") for k in range(nv)]
        seq[-1] = ("[B------:R-:W-:-:S05]", seq[-1][1])
        if nseg == 2:
            seq += [("[B------:R-:W-:-:S05]", f"LOP3.LUT R{d}, R{d}, R{d+1}, R{q}, 0x80, !PT"),
                    ("[B------:R-:W-:-:S05]", f"LOP3.LUT R{d}, R{d}, 0x80008000, R{q+1}, 0x80, !PT")]
        else:   # 8 values a..h: t1 = a&b&c, t2 = d&e&f, t3 = g&h&HI, t = t1&t2&t3
            seq += [("[B------:R-:W-:-:S02]", f"LOP3.LUT R{R[0]}, R{R[0]}, R{R[1]}, R{R[2]}, 0x80, !PT"),
                    ("[B------:R-:W-:-:S02]", f"LOP3.LUT R{R[3]}, R{R[3]}, R{R[4]}, R{R[5]}, 0x80, !PT"),
                    ("[B------:R-:W-:-:S05]", f"LOP3.LUT R{R[6]}, R{R[6]}, 0x80008000, R{R[7]}, 0x80, !PT"),
                    ("[B------:R-:W-:-:S05]", f"LOP3.LUT R{d}, R{R[0]}, R{R[3]}, R{R[6]}, 0x80, !PT")]
        seq += [("[B------:R-:W-:Y:S13]", f"ISETP.NE.U32.AND P{pn}, PT, R{d}, -0x7fff8000, PT"),
                ("[B------:R-:W-:-:S05]", f"@P{pn} BRA `({label})")]
        c.insert_after(x.addr, *[c.new(a, b) for a, b in seq])
        removed += N - (1 + len(seq))
        npoll += 1
        print(f"poll {npoll} at {x.addr:#x}: {label}, {nseg} words, data {R}, ch R{ch}")
        i += N
        continue
    i += 1

last = c.ins[-1]
assert "NOP" in last.text
c.insert_after(last.addr, *[c.new("[B------:R-:W-:Y:S00]", "NOP") for _ in range(removed)])
c.save(sys.argv[2])
print(f"{npoll} polls rewritten, {removed} instructions removed, padded at the tail")
