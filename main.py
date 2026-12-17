import os


def solve(block):
    rows = block.split(b"\n")
    if rows and rows[-1] == b"":
        rows.pop()
    R = len(rows)
    C = len(rows[0])
    W = C + 2
    g = bytearray(b"#" * (W * (R + 2)))
    s = e = -1
    for r, row in enumerate(rows):
        base = (r + 1) * W + 1
        g[base:base + C] = row
        i = row.find(83)
        if i >= 0:
            s = base + i
        i = row.find(69)
        if i >= 0:
            e = base + i
    # Bidirectional BFS on the padded grid: the sentinel wall border
    # removes every bounds check, and always expanding the smaller
    # frontier keeps the searched area near the S-E corridor. Marks:
    # 1 = reached from S, 2 = reached from E, 35 = wall. When a step
    # lands on the other side's mark, da + db + 1 is the exact shortest
    # length (any shorter path would already have joined the frontiers).
    g[s] = 1
    g[e] = 2
    fa = [s]
    fb = [e]
    da = db = 0
    ma = 1
    mb = 2
    while fa and fb:
        if len(fb) < len(fa):
            fa, fb = fb, fa
            da, db = db, da
            ma, mb = mb, ma
        nxt = []
        ap = nxt.append
        nd = da + 1
        for u in fa:
            v = u - W
            c = g[v]
            if c != 35 and c != ma:
                if c == mb:
                    return nd + db
                g[v] = ma
                ap(v)
            v = u + W
            c = g[v]
            if c != 35 and c != ma:
                if c == mb:
                    return nd + db
                g[v] = ma
                ap(v)
            v = u - 1
            c = g[v]
            if c != 35 and c != ma:
                if c == mb:
                    return nd + db
                g[v] = ma
                ap(v)
            v = u + 1
            c = g[v]
            if c != 35 and c != ma:
                if c == mb:
                    return nd + db
                g[v] = ma
                ap(v)
        fa = nxt
        da = nd
    return -1


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        data = f.read().strip()
    blocks = data.split(b"\n\n")
    out = [str(solve(b)) for b in blocks if b]
    stem = name[:-3] if name.endswith(".in") else name.rsplit(".", 1)[0]
    with open("/output/" + stem + ".out", "w") as f:
        f.write(chr(10).join(out) + chr(10))


main()
