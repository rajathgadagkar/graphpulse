#!/usr/bin/env python3
"""Triangle Counting MapReduce — Stage 1 Reducer (Edge & Wedge Emitter).

Receives sorted pairs "<u:010d>\t<v>" (all v > u) grouped by pivot vertex u.
Deduplicates neighbors N^+(u) = [v_1 < v_2 < ... < v_k] and emits:
  1. Original edges:   "<u:010d>,<v:010d>\tE"
  2. Candidate wedges: "<v_i:010d>,<v_j:010d>\tW"  for all 0 <= i < j < k
"""

import sys
from typing import List


def emit_pivot(u: int, neighbors: List[int]) -> None:
    uniq = sorted(set(neighbors))
    out = sys.stdout
    u_fmt = f"{u:010d}"
    for v in uniq:
        out.write(f"{u_fmt},{v:010d}\tE\n")
    k = len(uniq)
    for i in range(k):
        vi_fmt = f"{uniq[i]:010d}"
        for j in range(i + 1, k):
            out.write(f"{vi_fmt},{uniq[j]:010d}\tW\n")


def main() -> None:
    cur_u = None
    nbrs: List[int] = []
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        k_str, v_str = line.split("\t", 1)
        u = int(k_str)
        v = int(v_str)
        if cur_u is None:
            cur_u = u
            nbrs = [v]
        elif u == cur_u:
            nbrs.append(v)
        else:
            emit_pivot(cur_u, nbrs)
            cur_u = u
            nbrs = [v]
    if cur_u is not None:
        emit_pivot(cur_u, nbrs)


if __name__ == "__main__":
    main()
