#!/usr/bin/env python3
"""Triangle Counting MapReduce — Stage 1 Mapper.

Reads undirected edges "u v" (skipping header line if present or reading edge chunks),
ignores self-loops, and orients each edge canonically as min(u, v) -> max(u, v):
    <min_v:010d>\t<max_v>

Canonical orientation guarantees every triangle {a, b, c} (a < b < c) generates
EXACTLY ONE candidate wedge (b, c) at pivot a, eliminating double-counting.
"""

import sys


def main() -> None:
    out = sys.stdout
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            continue
        u, v = int(parts[0]), int(parts[1])
        if u == v:
            continue
        lo, hi = (u, v) if u < v else (v, u)
        out.write(f"{lo:010d}\t{hi}\n")


if __name__ == "__main__":
    main()
