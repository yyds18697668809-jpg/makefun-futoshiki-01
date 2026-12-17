"""Futoshiki Blitz solver.

Reads the batch from the single file in /input, writes solved grids to the
matching file in /output. (With no /input file it falls back to stdin/stdout
so the public sample can be checked by hand.)

Method: each cell keeps a bitmask of candidate values. A work queue
propagates every shrink: a settled value leaves its row and column, and each
inequality pushes the other cell's bound (the smaller cell stays below the
larger cell's maximum, the larger stays above the smaller cell's minimum).
When the queue empties, hidden singles in each row/column are settled too.
Search branches on the cell with the fewest candidates left.
"""
import os
import sys

_peers_cache = {}


def peers_for(n):
    """Row+column peers and row/column units for an n x n grid."""
    got = _peers_cache.get(n)
    if got is not None:
        return got
    peers = []
    for r in range(n):
        for c in range(n):
            ps = [r * n + cc for cc in range(n) if cc != c]
            ps += [rr * n + c for rr in range(n) if rr != r]
            peers.append(ps)
    units = [[r * n + c for c in range(n)] for r in range(n)]
    units += [[r * n + c for r in range(n)] for c in range(n)]
    _peers_cache[n] = (peers, units)
    return peers, units


def propagate(masks, queue, peers, greater, smaller, units):
    """Propagate shrinks until fixed point. False on contradiction.

    queue holds cells whose mask just shrank (all cells at the start).
    greater[i]: cells that must exceed i; smaller[i]: cells below i.
    """
    in_queue = bytearray(len(masks))
    for i in queue:
        in_queue[i] = 1
    head = 0
    while True:
        while head < len(queue):
            i = queue[head]
            head += 1
            in_queue[i] = 0
            m = masks[i]
            if m == 0:
                return False
            lo = (m & -m).bit_length()        # smallest candidate value
            hi = m.bit_length()               # largest candidate value
            if m & (m - 1) == 0:              # settled: leave row/column
                for p in peers[i]:
                    pm = masks[p]
                    if pm & m:
                        pm &= ~m
                        if pm == 0:
                            return False
                        masks[p] = pm
                        if not in_queue[p]:
                            in_queue[p] = 1
                            queue.append(p)
            # i < g  =>  g > lo(i), and i < hi(g) is handled from g's side
            keep_above = ~((1 << lo) - 1)
            for g in greater[i]:
                gm = masks[g]
                ng = gm & keep_above
                if ng != gm:
                    if ng == 0:
                        return False
                    masks[g] = ng
                    if not in_queue[g]:
                        in_queue[g] = 1
                        queue.append(g)
            # s < i  =>  s < hi(i)
            keep_below = (1 << (hi - 1)) - 1
            for s in smaller[i]:
                sm = masks[s]
                ns = sm & keep_below
                if ns != sm:
                    if ns == 0:
                        return False
                    masks[s] = ns
                    if not in_queue[s]:
                        in_queue[s] = 1
                        queue.append(s)
        # hidden singles: a value with one home in a row/column settles it
        changed = False
        for unit in units:
            once = twice = 0
            for i in unit:
                m = masks[i]
                twice |= once & m
                once |= m
            singles = once & ~twice
            if singles:
                for i in unit:
                    m = masks[i]
                    hit = m & singles
                    if hit and hit != m:
                        if hit & (hit - 1):
                            return False     # two singles, one cell
                        masks[i] = hit
                        changed = True
                        if not in_queue[i]:
                            in_queue[i] = 1
                            queue.append(i)
        if not changed:
            return True


def solve(n, givens, inequalities):
    peers, units = peers_for(n)
    full = (1 << n) - 1
    masks = [1 << (v - 1) if v else full for v in givens]
    greater = [[] for _ in range(n * n)]
    smaller = [[] for _ in range(n * n)]
    degree = [0] * (n * n)
    for a, b in inequalities:                # a < b
        greater[a].append(b)
        smaller[b].append(a)
        degree[a] += 1
        degree[b] += 1

    nodes = [0]

    def search(masks):
        nodes[0] += 1
        if nodes[0] > 150:
            # thrashing (measured: easy grids settle in far fewer nodes,
            # the sparse hard ones blow past this): caller probes instead
            raise TimeoutError
        # branch on fewest candidates; inequality degree breaks ties
        best, best_count, best_deg = -1, n + 1, -1
        for i, m in enumerate(masks):
            cnt = m.bit_count()
            if 1 < cnt < best_count or (cnt == best_count
                                        and degree[i] > best_deg):
                best, best_count, best_deg = i, cnt, degree[i]
                if cnt == 2 and degree[i] >= 4:
                    break
        if best < 0:
            return masks                     # every cell settled
        m = masks[best]
        while m:
            bit = m & -m
            m ^= bit
            child = masks[:]
            child[best] = bit
            if propagate(child, [best], peers, greater, smaller, units):
                done = search(child)
                if done is not None:
                    return done
        return None

    if not propagate(masks, list(range(n * n)), peers, greater, smaller,
                     units):
        return None
    try:
        solved = search(masks[:])
        return [m.bit_length() for m in solved]
    except TimeoutError:
        pass
    # probing: try each candidate of each open cell under propagation;
    # a candidate that contradicts is ruled out, to a fixed point. This
    # cracks the sparse, inequality-heavy grids where plain branching
    # thrashes. Only reached when search already proved itself slow, so
    # easy grids never pay for it.
    for _ in range(4):
        unresolved = [i for i, m in enumerate(masks) if m & (m - 1)]
        if not unresolved:
            break
        ruled_out = False
        for i in unresolved:
            m = masks[i]
            while m:
                bit = m & -m
                m ^= bit
                trial = masks[:]
                trial[i] = bit
                if not propagate(trial, [i], peers, greater, smaller,
                                 units):
                    masks[i] &= ~bit
                    ruled_out = True
                    if masks[i] == 0:
                        return None
        if not ruled_out:
            break
        if not propagate(masks, list(range(n * n)), peers, greater,
                         smaller, units):
            return None
    nodes[0] = -10 ** 9                 # probed grid: search without cap
    solved = search(masks)
    return [m.bit_length() for m in solved]


def run(data):
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n, k = nums[pos], nums[pos + 1]
        pos += 2
        givens = nums[pos:pos + n * n]
        pos += n * n
        inequalities = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            inequalities.append((r1 * n + c1, r2 * n + c2))
        grid = solve(n, givens, inequalities)
        for r in range(n):
            out_lines.append(" ".join(map(str, grid[r * n:(r + 1) * n])))
    return "\n".join(out_lines) + "\n"


def main():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    names = []
    if os.path.isdir(in_dir):
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    if names:
        name = sorted(names)[0]
        with open(os.path.join(in_dir, name), "rb") as f:
            data = f.read()
        out_dir = os.environ.get("OUTPUT_DIR", "/output")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
            f.write(run(data))
    else:
        sys.stdout.write(run(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
