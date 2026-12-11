#!/usr/bin/env python3
"""Compare the air fields two UMF runs of the same serial case wrote: compare_fields.py <caseA> <caseB> <time> [region field...].
Prints, per field, the largest cell difference relative to the field's own range in case A.
<time> as lo:hi compares the mean over every time both cases wrote in that range (a case that does not converge).
CENTRES=<a cell-centre field C, from writeCellCentres> adds, per field, the worst cell, where it is, its two values,
and how many cells differ by more than 10% and 1% of the range."""
import os, re, sys

def internal(path):
    s = open(path).read()
    m = re.search(r'internalField\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(', s)
    if not m:
        return None
    n = int(m.group(2)); body = s[m.end():]
    if m.group(1) == 'scalar':
        return [[float(x)] for x in body.split(')')[0].split()][:n]
    return [list(map(float, x.split())) for x in re.findall(r'\(([^()]+)\)', body)[:n]]

def times(case, lo, hi):
    return {d for d in os.listdir(case) if re.fullmatch(r'[0-9.]+', d) and float(lo) <= float(d) <= float(hi)}

def field(case, ts, region, f):   # the mean over the times ts
    acc = None
    for t in ts:
        x = internal(f'{case}/{t}/{region}/{f}')
        if x is None:
            return None
        acc = x if acc is None else [[p + q for p, q in zip(r, s)] for r, s in zip(acc, x)]
    return [[v / len(ts) for v in r] for r in acc]

a, b, t = sys.argv[1:4]
ts = [t]
if ':' in t:
    ts = sorted(times(a, *t.split(':')) & times(b, *t.split(':')), key=float)
    print(f'mean of {len(ts)} times, {ts[0] if ts else "-"} to {ts[-1] if ts else "-"}')
    if len(ts) < 2:
        sys.exit('fewer than two common times in the range')
region = sys.argv[4] if len(sys.argv) > 4 else 'air'
fields = sys.argv[5:] or ['U', 'T', 'p_rgh', 'w', 'k', 'epsilon', 'nut', 'rho']
worst = 0.0
cent = internal(os.environ['CENTRES']) if os.environ.get('CENTRES') else None
for f in fields:
    try:
        x = field(a, ts, region, f); y = field(b, ts, region, f)
    except FileNotFoundError:
        print(f'{f:8s} missing'); continue
    if x is None or y is None or len(x) != len(y):
        print(f'{f:8s} uniform or sizes differ'); continue
    flat = [v for r in x for v in r]
    rng = max(flat) - min(flat) or 1.0
    diffs = [max(abs(p - q) for p, q in zip(r, s)) for r, s in zip(x, y)]
    d = max(diffs)
    mean = sum(abs(p - q) for r, s in zip(x, y) for p, q in zip(r, s)) / len(flat)
    worst = max(worst, d / rng)
    print(f'{f:8s} range {min(flat):.6g}..{max(flat):.6g}  max diff {d:.3e} ({d / rng:.2e} of range)  mean diff {mean:.3e} ({mean / rng:.2e} of range)')
    if cent and len(cent) == len(diffs):
        i = diffs.index(d); v = lambda r: ' '.join(f'{c:.4g}' for c in r)
        print(f'         worst cell {i} at ({v(cent[i])}): {v(x[i])} against {v(y[i])}; '
              f'{sum(e > 0.1 * rng for e in diffs)} cells over 10% of range, {sum(e > 0.01 * rng for e in diffs)} over 1%')
print(f'WORST {worst:.3e}')
