#!/usr/bin/env python3
"""Compare the air fields two UMF runs of the same serial case wrote: compare_fields.py <caseA> <caseB> <time> [region field...].
Prints, per field, the largest cell difference relative to the field's own range in case A."""
import re, sys

def internal(path):
    s = open(path).read()
    m = re.search(r'internalField\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(', s)
    if not m:
        return None
    n = int(m.group(2)); body = s[m.end():]
    if m.group(1) == 'scalar':
        return [[float(x)] for x in body.split(')')[0].split()][:n]
    return [list(map(float, x.split())) for x in re.findall(r'\(([^()]+)\)', body)[:n]]

a, b, t = sys.argv[1:4]
region = sys.argv[4] if len(sys.argv) > 4 else 'air'
fields = sys.argv[5:] or ['U', 'T', 'p_rgh', 'w', 'k', 'epsilon', 'nut', 'rho']
worst = 0.0
for f in fields:
    try:
        x = internal(f'{a}/{t}/{region}/{f}'); y = internal(f'{b}/{t}/{region}/{f}')
    except FileNotFoundError:
        print(f'{f:8s} missing'); continue
    if x is None or y is None or len(x) != len(y):
        print(f'{f:8s} uniform or sizes differ'); continue
    flat = [v for r in x for v in r]
    rng = max(flat) - min(flat) or 1.0
    d = max(abs(p - q) for r, s in zip(x, y) for p, q in zip(r, s))
    mean = sum(abs(p - q) for r, s in zip(x, y) for p, q in zip(r, s)) / len(flat)
    worst = max(worst, d / rng)
    print(f'{f:8s} range {min(flat):.6g}..{max(flat):.6g}  max diff {d:.3e} ({d / rng:.2e} of range)  mean diff {mean:.3e} ({mean / rng:.2e} of range)')
print(f'WORST {worst:.3e}')
