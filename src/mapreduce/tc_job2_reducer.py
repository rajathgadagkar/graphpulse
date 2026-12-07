#!/usr/bin/env python3
"""Triangle Counting MapReduce — Stage 2 Reducer (Triangle Closure & Count).

Receives sorted pairs "<a:010d>,<b:010d>\t<E|W>" grouped by canonical edge (a, b).
If marker "E" is present (meaning edge (a, b) exists in the graph), every "W"
marker for (a, b) closes a UNIQUE triangle {pivot, a, b} with pivot < a < b.
Emits the summed triangle count for this reducer partition.
"""

import sys


def main() -> None:
    cur_key = None
    has_edge = False
    wedge_count = 0
    total_triangles = 0

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        key, tag = line.split("\t", 1)
        if key == cur_key:
            if tag == "E":
                has_edge = True
            else:
                wedge_count += 1
        else:
            if cur_key is not None and has_edge:
                total_triangles += wedge_count
            cur_key = key
            has_edge = (tag == "E")
            wedge_count = 0 if tag == "E" else 1

    if cur_key is not None and has_edge:
        total_triangles += wedge_count

    sys.stdout.write(f"{total_triangles}\n")


if __name__ == "__main__":
    main()
