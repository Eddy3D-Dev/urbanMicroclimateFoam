import re, sys, collections
# where.py <case A> <case B> [time] [region] fields...: where the cells of the largest differences sit
# (A needs cell centres: postProcess -func writeCellCentres)
A, B = sys.argv[1:3]; TT = sys.argv[3] if len(sys.argv) > 3 else '3600'; REG = sys.argv[4] if len(sys.argv) > 4 else 'air'; FLD = sys.argv[5:] or ['T', 'U', 'p_rgh', 'w', 'k', 'epsilon', 'nut']
def lst(path, key=None):
    s = open(path).read()
    if key:
        m = re.search(key + r'\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(', s)
        if not m: return None
        kind, n = m.group(1), int(m.group(2)); body = s[m.end():]
    else:
        m = re.search(r'\n(\d+)\s*\(', s); kind, n = 'label', int(m.group(1)); body = s[m.end():]
    if kind in ('scalar', 'label'):
        return [float(x) for x in body.split(')')[0].split()[:n]]
    return [tuple(map(float, x.split())) for x in re.findall(r'\(([^()]+)\)', body)[:n]]
pm = f'{A}/constant/{REG}/polyMesh'
own = [int(x) for x in lst(pm + '/owner')]
b = open(pm + '/boundary').read()
patches = [(m.group(1), m.group(2), int(m.group(3)), int(m.group(4))) for m in re.finditer(r'\n\s*(\w+)\s*\{[^}]*?type\s+(\w+);[^}]*?nFaces\s+(\d+);[^}]*?startFace\s+(\d+);', b)]
cellP = collections.defaultdict(set)
for name, typ, n, st in patches:
    for f in range(st, st + n): cellP[own[f]].add(name)
print('patches:', [(p[0], p[1], p[2]) for p in patches])
C = lst(f'{A}/{TT}/{REG}/C', 'internalField')
for f in FLD:
    x = lst(f'{A}/{TT}/{REG}/{f}', 'internalField'); y = lst(f'{B}/{TT}/{REG}/{f}', 'internalField')
    if x is None or y is None: print(f, 'uniform'); continue
    mag = lambda a, c: max(abs(p - q) for p, q in zip(a, c)) if isinstance(a, tuple) else abs(a - c)
    d = [mag(p, q) for p, q in zip(x, y)]
    order = sorted(range(len(d)), key=lambda i: -d[i])
    top = d[order[0]]
    big = [i for i in order if d[i] > 0.1 * top]
    by = collections.Counter(','.join(sorted(cellP[i])) or 'interior' for i in big)
    allby = collections.Counter(','.join(sorted(cellP[i])) or 'interior' for i in range(len(d)))
    print(f'== {f}: max {top:.3e}; {len(big)} cells above 10% of max; by patch: {dict(by)}')
    for i in order[:6]:
        print(f'   cell {i} C=({C[i][0]:.1f} {C[i][1]:.1f} {C[i][2]:.1f}) cpu={x[i]} gpu={y[i]} patches={sorted(cellP[i])}')
print('cells per patch set:', dict(allby))
