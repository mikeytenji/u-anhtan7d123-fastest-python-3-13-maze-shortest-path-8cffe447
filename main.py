"""Fastest maze shortest-path solver (Python 3.13, stdlib only).

Input : first /input/*.in file; several mazes separated by blank lines.
Output: /output/<stem>.out, one integer per maze (shortest S->E length, -1
        if unreachable).

Why a hybrid?  No single BFS variant wins everywhere in CPython:

* Open mazes (few walls): A* with a Manhattan heuristic and Dial buckets
  (f = g + h is integral, so buckets replace a heap) expands only a thin
  corridor of cells toward the goal instead of the whole BFS ball.
* Medium density: bitset BFS.  The whole maze is one big int, one bit per
  cell plus a guard column; expanding a frontier level is four shifts and
  a few AND/ORs executed in C over the whole grid at once.  Bidirectional
  (alternating sides) so an unreachable maze with one tiny component ends
  as soon as that side's frontier dies.
* Dense / corridor mazes: bidirectional per-cell BFS on a padded grid,
  always expanding the smaller frontier.  Bitset levels cost O(area) each
  regardless of frontier width, so narrow-frontier mazes (snakes, perfect
  mazes) belong to per-cell BFS.

Every speculative path has an abort cap that falls back to a safe solver,
so a misclassified maze loses a bounded amount of work, never correctness:

* A* aborts when expansions run far ahead of f-progress (deceptive open
  maze / huge start component); fallback is bitset BFS from E (the side
  A* proved nothing about -- if E's component is tiny it ends at once).
* Bitset BFS aborts when the frontier is still narrow after 96 expansions
  (corridor maze in disguise); fallback is per-cell BFS.

Correctness notes:
* Bidirectional level expansion (either representation): after each
  expansion the two search radii sum to one more than before.  The first
  time the radii sum reaches the true distance L, the middle cell of a
  shortest path lies in both frontiers/visited sets, and before that no
  meeting is possible (it would imply a path shorter than L).  So the
  radius sum at first meeting is exactly L, whatever order sides expand.
  For the bitset version it is enough to test the new frontier against
  the other side's current frontier: at first meeting the shared cell is
  at exactly the other side's current radius.
* A* uses the consistent Manhattan heuristic; the first time E is popped
  from the lowest non-empty f bucket its g is optimal.  Stale bucket
  entries (superseded by a better g) are skipped via the g-score table.
"""

import os

# Byte translation tables (built once).
# Cell grid: wall=0, free=1, S=2, E=3.
_CELL_TAB = bytes(
    0 if i == 35 else 1 if i == 46 else 2 if i == 83 else 3 if i == 69 else 0
    for i in range(256)
)
# A* grid: wall=0, everything else=1.
_OPEN_TAB = bytes(0 if i == 35 else 1 for i in range(256))
# Bitset: '#' and '\n' -> '0', everything else -> '1'.  The newline at the
# end of each row becomes the guard bit that stops left/right shifts from
# wrapping into the neighbouring row.
_BIT_TAB = bytes(48 if i in (35, 10) else 49 for i in range(256))


def solve_cell(lines, width, height, s_off, e_off):
    """Bidirectional per-cell BFS on a padded grid (smaller frontier first).

    Padding border cells are 0 = wall, so neighbour checks need no
    bounds tests.  Values: 0 wall, 1 free, 2 visited-from-S, 3 visited-
    from-E.  Meeting the other side's mark returns da + 1 + db, exact by
    the radius-sum argument in the module docstring.  For large grids a
    list of ints indexes faster than bytearray in the inner loop, enough
    to pay for the conversion; small grids stay bytearray.
    """
    wp = width + 2
    grid = bytearray(wp * (height + 2))
    for r, line in enumerate(lines):
        base = (r + 1) * wp + 1
        grid[base:base + width] = line.translate(_CELL_TAB)
    if len(grid) >= 40000:
        grid = list(grid)
    sr, sc = divmod(s_off, width + 1)
    er, ec = divmod(e_off, width + 1)
    front_a = [(sr + 1) * wp + sc + 1]
    front_b = [(er + 1) * wp + ec + 1]
    da = db = 0
    g = grid
    while front_a and front_b:
        if len(front_a) <= len(front_b):
            nxt = []
            append = nxt.append
            answer = da + db + 1
            for i in front_a:
                n = i - 1
                v = g[n]
                if v == 1:
                    g[n] = 2
                    append(n)
                elif v == 3:
                    return answer
                n = i + 1
                v = g[n]
                if v == 1:
                    g[n] = 2
                    append(n)
                elif v == 3:
                    return answer
                n = i - wp
                v = g[n]
                if v == 1:
                    g[n] = 2
                    append(n)
                elif v == 3:
                    return answer
                n = i + wp
                v = g[n]
                if v == 1:
                    g[n] = 2
                    append(n)
                elif v == 3:
                    return answer
            front_a = nxt
            da += 1
        else:
            nxt = []
            append = nxt.append
            answer = da + db + 1
            for i in front_b:
                n = i - 1
                v = g[n]
                if v == 1:
                    g[n] = 3
                    append(n)
                elif v == 2:
                    return answer
                n = i + 1
                v = g[n]
                if v == 1:
                    g[n] = 3
                    append(n)
                elif v == 2:
                    return answer
                n = i - wp
                v = g[n]
                if v == 1:
                    g[n] = 3
                    append(n)
                elif v == 2:
                    return answer
                n = i + wp
                v = g[n]
                if v == 1:
                    g[n] = 3
                    append(n)
                elif v == 2:
                    return answer
            front_b = nxt
            db += 1
    return -1


def _bit_mask(block):
    """Free-cell bitmask for a maze block, plus total bit count.

    Translating the raw block turns each row into width '0'/'1' chars
    followed by the newline as a '0' guard bit; appending one final '0'
    guards the last row.  int(..., 2) parses this in C at linear cost.
    Bit position of byte offset k is (total - 1 - k).
    """
    bits = block.translate(_BIT_TAB) + b"0"
    return int(bits, 2), len(bits)


def solve_bit_uni(block, width, start_off, target_off):
    """Unidirectional bitset BFS from start_off toward target_off."""
    wp = width + 1  # row stride in bits, guard column included
    free, total = _bit_mask(block)
    frontier = 1 << (total - 1 - start_off)
    target = 1 << (total - 1 - target_off)
    open_cells = free ^ frontier  # free cells not yet visited
    dist = 0
    while frontier:
        nxt = ((frontier << 1) | (frontier >> 1)
               | (frontier << wp) | (frontier >> wp)) & open_cells
        dist += 1
        if nxt & target:
            return dist
        open_cells ^= nxt  # nxt is a subset of open_cells
        frontier = nxt
    return -1


def solve_bit_bi(block, width, height, s_off, e_off, width_abort,
                 cap_expansions=None):
    """Bidirectional bitset BFS, alternating sides.

    Returns None if width_abort is set and the frontier is still narrow
    after 96 expansions (corridor maze: per-cell BFS will be faster), or
    if expansions exceed cap_expansions.  Meeting test is new-frontier
    vs other-frontier, exact by the radius-sum argument.
    """
    wp = width + 1
    free, total = _bit_mask(block)
    front_a = 1 << (total - 1 - s_off)
    front_b = 1 << (total - 1 - e_off)
    open_a = free ^ front_a
    open_b = free ^ front_b
    ra = rb = 0
    expansions = 0
    narrow = (width * height) // 4096
    while front_a and front_b:
        nxt = ((front_a << 1) | (front_a >> 1)
               | (front_a << wp) | (front_a >> wp)) & open_a
        ra += 1
        expansions += 1
        if nxt & front_b:
            return ra + rb
        open_a ^= nxt
        front_a = nxt
        if not front_a:
            break
        nxt = ((front_b << 1) | (front_b >> 1)
               | (front_b << wp) | (front_b >> wp)) & open_b
        rb += 1
        expansions += 1
        if nxt & front_a:
            return ra + rb
        open_b ^= nxt
        front_b = nxt
        if width_abort and expansions == 96:
            if max(front_a.bit_count(), front_b.bit_count()) < narrow:
                return None
        if cap_expansions is not None and expansions > cap_expansions:
            return None
    return -1


def solve_astar(lines, width, height, s_off, e_off):
    """A* with Manhattan heuristic and Dial buckets; None on abort.

    Grid width is padded to a power of two so row/col come from a shift
    and a mask.  Buckets are indexed by f = g + h and popped LIFO, which
    prefers deeper nodes on f ties and keeps expansions near the goal
    corridor.  Aborts when expansions exceed 8192 while running more
    than 12x ahead of f (deceptive maze: A* is flooding, not guiding).
    """
    wp = 1
    while wp < width + 2:
        wp <<= 1
    shift = wp.bit_length() - 1
    mask = wp - 1
    grid0 = bytearray(wp * (height + 2))
    for r, line in enumerate(lines):
        base = (r + 1) * wp + 1
        grid0[base:base + width] = line.translate(_OPEN_TAB)
    grid = list(grid0)
    sr, sc = divmod(s_off, width + 1)
    er, ec = divmod(e_off, width + 1)
    start = ((sr + 1) << shift) | (sc + 1)
    goal = ((er + 1) << shift) | (ec + 1)
    er += 1
    ec += 1
    row_dist = [abs(r - er) for r in range(height + 2)]
    col_dist = [abs(c - ec) for c in range(wp)]
    gscore = [1 << 30] * len(grid)
    gscore[start] = 0
    h0 = row_dist[sr + 1] + col_dist[sc + 1]
    buckets = [None] * (h0 + 2048)
    buckets[h0] = [start]
    n_buckets = len(buckets)
    f = h0
    g = grid
    expansions = 0
    while True:
        while f < n_buckets and not buckets[f]:
            f += 1
        if f >= n_buckets:
            return -1
        i = buckets[f].pop()
        expansions += 1
        if expansions > 8192 and not expansions & 1023 and expansions > 12 * f:
            return None
        r = i >> shift
        c = i & mask
        gi = f - row_dist[r] - col_dist[c]
        if gi != gscore[i] or not g[i]:
            continue  # stale entry, or already closed with optimal g
        if i == goal:
            return gi
        g[i] = 0  # close: consistent heuristic => g is optimal now
        ng = gi + 1
        rdist = row_dist[r]
        cdist = col_dist[c]
        n = i - 1
        if g[n] and ng < gscore[n]:
            gscore[n] = ng
            nf = ng + rdist + col_dist[c - 1]
            if nf >= n_buckets:
                buckets.extend([None] * (nf - n_buckets + 2048))
                n_buckets = len(buckets)
            bucket = buckets[nf]
            if bucket is None:
                buckets[nf] = [n]
            else:
                bucket.append(n)
        n = i + 1
        if g[n] and ng < gscore[n]:
            gscore[n] = ng
            nf = ng + rdist + col_dist[c + 1]
            if nf >= n_buckets:
                buckets.extend([None] * (nf - n_buckets + 2048))
                n_buckets = len(buckets)
            bucket = buckets[nf]
            if bucket is None:
                buckets[nf] = [n]
            else:
                bucket.append(n)
        n = i - wp
        if g[n] and ng < gscore[n]:
            gscore[n] = ng
            nf = ng + row_dist[r - 1] + cdist
            if nf >= n_buckets:
                buckets.extend([None] * (nf - n_buckets + 2048))
                n_buckets = len(buckets)
            bucket = buckets[nf]
            if bucket is None:
                buckets[nf] = [n]
            else:
                bucket.append(n)
        n = i + wp
        if g[n] and ng < gscore[n]:
            gscore[n] = ng
            nf = ng + row_dist[r + 1] + cdist
            if nf >= n_buckets:
                buckets.extend([None] * (nf - n_buckets + 2048))
                n_buckets = len(buckets)
            bucket = buckets[nf]
            if bucket is None:
                buckets[nf] = [n]
            else:
                bucket.append(n)


def solve_block(block):
    """Dispatch one maze block to the solver its shape calls for."""
    lines = block.split(b"\n")
    height = len(lines)
    width = len(lines[0])
    if len(set(map(len, lines))) > 1:
        # Ragged rows (defensive; spec examples are rectangular): pad
        # short rows with walls and rebuild a rectangular block.
        width = max(map(len, lines))
        lines = [line.ljust(width, b"#") for line in lines]
        block = b"\n".join(lines)
    s_off = block.find(b"S")
    e_off = block.find(b"E")
    if s_off < 0 or e_off < 0:
        return -1
    if height == 1 or width == 1:
        # One-dimensional: reachable iff no wall between S and E.
        lo, hi = (s_off, e_off) if s_off < e_off else (e_off, s_off)
        if b"#" in block[lo:hi]:
            return -1
        return (hi - lo) // (width + 1) if width == 1 else hi - lo
    walls = block.count(35)  # b'#'
    if walls == 0:
        sr, sc = divmod(s_off, width + 1)
        er, ec = divmod(e_off, width + 1)
        return abs(sr - er) + abs(sc - ec)
    area = width * height
    density = walls / area
    if area < 20000:
        if density <= 0.45:
            result = solve_bit_bi(block, width, height, s_off, e_off,
                                  width_abort=False,
                                  cap_expansions=6 * (width + height) + 256)
            if result is not None:
                return result
        return solve_cell(lines, width, height, s_off, e_off)
    if density <= 0.32:
        sr, sc = divmod(s_off, width + 1)
        er, ec = divmod(e_off, width + 1)
        if abs(sr - er) + abs(sc - ec) <= 40:
            return solve_cell(lines, width, height, s_off, e_off)
        result = solve_astar(lines, width, height, s_off, e_off)
        if result is None:
            # A* flooded: bitset BFS from E, the unproven side.
            result = solve_bit_uni(block, width, e_off, s_off)
        return result
    if density <= 0.45:
        result = solve_bit_bi(block, width, height, s_off, e_off,
                              width_abort=True)
        if result is None:
            result = solve_cell(lines, width, height, s_off, e_off)
        return result
    return solve_cell(lines, width, height, s_off, e_off)


def solve_all(data):
    """Solve every maze in the input bytes; return answer lines."""
    if b"\r" in data:
        data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    if b" " in data or b"\t" in data:
        # Defensive slow path: strip stray whitespace from each line.
        data = b"\n".join(line.strip() for line in data.split(b"\n"))
    answers = []
    for block in data.split(b"\n\n"):
        block = block.strip(b"\n")
        if block:
            answers.append(str(solve_block(block)))
    return answers


def main():
    names = sorted(name for name in os.listdir("/input")
                   if name.endswith(".in"))
    if not names:
        return
    name = names[0]
    with open(os.path.join("/input", name), "rb") as fh:
        data = fh.read()
    answers = solve_all(data)
    os.makedirs("/output", exist_ok=True)
    out_path = os.path.join("/output", name[:-3] + ".out")
    with open(out_path, "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
