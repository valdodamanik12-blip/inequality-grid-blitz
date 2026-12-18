import os

# Futoshiki solver: bitmask domains, queue-driven propagation
# (singleton elimination + inequality bound trimming + hidden singles),
# branching on the cell with fewest remaining values (MRV).

PEERS = {}
UNITS = {}


def tables(n):
    t = PEERS.get(n)
    if t is None:
        peers = []
        for r in range(n):
            for c in range(n):
                p = [r * n + cc for cc in range(n) if cc != c]
                p += [rr * n + c for rr in range(n) if rr != r]
                peers.append(p)
        units = []
        for r in range(n):
            units.append(tuple(r * n + c for c in range(n)))
        for c in range(n):
            units.append(tuple(r * n + c for r in range(n)))
        peers = [tuple(p) for p in peers]
        t = (peers, units)
        PEERS[n] = t
    return t


def propagate(masks, peers, units, less, greater, below, above, stack):
    # stack: cells whose mask just shrank (or was just assigned)
    while True:
        while stack:
            i = stack.pop()
            m = masks[i]
            if m == 0:
                return False
            if m & (m - 1) == 0:
                for p in peers[i]:
                    pm = masks[p]
                    if pm & m:
                        pm &= ~m
                        if pm == 0:
                            return False
                        masks[p] = pm
                        stack.append(p)
            # inequality bounds: i < g  =>  g above min(i);  l < i => l below max(i)
            lo_bit = (m & -m).bit_length()  # min value
            hi_bit = m.bit_length()         # max value
            am = above[lo_bit]
            for g in greater[i]:
                gm = masks[g]
                ng = gm & am
                if ng != gm:
                    if ng == 0:
                        return False
                    masks[g] = ng
                    stack.append(g)
            bm = below[hi_bit]
            for l in less[i]:
                lm = masks[l]
                nl = lm & bm
                if nl != lm:
                    if nl == 0:
                        return False
                    masks[l] = nl
                    stack.append(l)
        # hidden singles: a value that fits in only one cell of a unit
        found = False
        for unit in units:
            once = 0
            twice = 0
            assigned = 0
            for i in unit:
                m = masks[i]
                twice |= once & m
                once |= m
                if m & (m - 1) == 0:
                    assigned |= m
            singles = once & ~twice & ~assigned
            while singles:
                bit = singles & -singles
                singles ^= bit
                for i in unit:
                    if masks[i] & bit:
                        masks[i] = bit
                        stack.append(i)
                        found = True
                        break
        if not found:
            return True


def solve(masks, peers, units, less, greater, below, above, degree):
    # pick MRV cell, tie-break by inequality degree
    best = -1
    best_count = 99
    best_deg = -1
    for i, m in enumerate(masks):
        c = m.bit_count()
        if c > 1 and (c < best_count or (c == best_count and degree[i] > best_deg)):
            best = i
            best_count = c
            best_deg = degree[i]
            if c == 2 and degree[i] >= 4:
                break
    if best < 0:
        return masks
    m = masks[best]
    while m:
        bit = m & -m
        m ^= bit
        trial = masks[:]
        trial[best] = bit
        if propagate(trial, peers, units, less, greater, below, above, [best]):
            got = solve(trial, peers, units, less, greater, below, above, degree)
            if got is not None:
                return got
    return None


def solve_puzzle(n, givens, ineq):
    peers, units = tables(n)
    full = (1 << n) - 1
    below = [0] * (n + 2)   # below[v]: values < v
    above = [0] * (n + 2)   # above[v]: values > v
    above[0] = full
    for v in range(1, n + 2):
        below[v] = (1 << (v - 1)) - 1
        above[v] = full & ~((1 << v) - 1)
    less = [[] for _ in range(n * n)]
    greater = [[] for _ in range(n * n)]
    for a, b in ineq:
        greater[a].append(b)
        less[b].append(a)
    # chain bounds: longest inequality chain ending / starting at each cell
    lo = [1] * (n * n)
    hi = [n] * (n * n)
    for _ in range(n):
        changed = False
        for a, b in ineq:
            if lo[b] < lo[a] + 1:
                lo[b] = lo[a] + 1
                changed = True
            if hi[a] > hi[b] - 1:
                hi[a] = hi[b] - 1
                changed = True
        if not changed:
            break
    masks = []
    stack = []
    for i in range(n * n):
        g = givens[i]
        if g:
            masks.append(1 << (g - 1))
            stack.append(i)
        else:
            m = full & above[lo[i] - 1] & below[hi[i] + 1]
            masks.append(m)
            if m & (m - 1) == 0:
                stack.append(i)
    degree = [len(less[i]) + len(greater[i]) for i in range(n * n)]
    if not propagate(masks, peers, units, less, greater, below, above, stack):
        return None
    return solve(masks, peers, units, less, greater, below, above, degree)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = [f for f in os.listdir(in_dir) if f.endswith(".in")][0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        givens = nums[pos:pos + n * n]
        pos += n * n
        ineq = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineq.append((r1 * n + c1, r2 * n + c2))
        masks = solve_puzzle(n, givens, ineq)
        vals = [m.bit_length() for m in masks]
        for r in range(n):
            out_lines.append(" ".join(map(str, vals[r * n:(r + 1) * n])))
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(out_lines) + "\n")


main()
