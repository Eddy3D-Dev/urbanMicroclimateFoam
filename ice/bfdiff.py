# bfdiff.py <case A> <case B> <time> <region> fields...: per patch, the largest difference of the
# boundary values two runs wrote (compare_fields.py reads the cells only: a face value that is wrong
# shows there one iteration late)
import re, sys
A, B, T, R = sys.argv[1:5]
def patches(path):
    s = open(path).read(); s = s[s.index('boundaryField'):]
    out = {}
    for m in re.finditer(r'\n    (\w+)\s*\n?\s*\{', s):
        i = m.end(); d = 1; j = i
        while d: d += {'{': 1, '}': -1}.get(s[j], 0); j += 1
        body = s[i:j-1]
        v = re.search(r'\bvalue\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(', body)
        if not v: continue
        n = int(v.group(2)); rest = body[v.end():]
        if v.group(1) == 'scalar': out[m.group(1)] = [(float(x),) for x in rest.split(')')[0].split()[:n]]
        else: out[m.group(1)] = [tuple(map(float, x.split())) for x in re.findall(r'\(([^()]+)\)', rest)[:n]]
    return out
worst = 0.0
for f in sys.argv[5:]:
    a, b = patches(f'{A}/{T}/{R}/{f}'), patches(f'{B}/{T}/{R}/{f}')
    for p in a:
        if p not in b or len(a[p]) != len(b[p]): print(f'{f:8s} {p:10s} not comparable'); continue
        d = [max(abs(x - y) for x, y in zip(u, v)) for u, v in zip(a[p], b[p])]
        i = max(range(len(d)), key=d.__getitem__)
        mean = sum(abs(x) for u in a[p] for x in u)/sum(len(u) for u in a[p])
        worst = max(worst, d[i]/mean if mean else 0.0)
        print(f'{f:8s} {p:10s} {len(d):5d} faces  max diff {d[i]:.3e} ({d[i]/mean if mean else 0:.2e} of mean |value| {mean:.4g})')
print(f'WORST FACE {worst:.3e}')
