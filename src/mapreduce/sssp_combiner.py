#!/usr/bin/env python3
"""Iterative MapReduce SSSP — Combiner.

Reduces intermediate shuffle traffic by collapsing multiple "D" distance
candidates for the same target node within a mapper partition to their minimum,
while passing "S" topology records through untouched.
"""

import sys


def main() -> None:
    out = sys.stdout
    cur_key = None
    best_dist = None

    def flush() -> None:
        if cur_key is not None and best_dist is not None:
            out.write(f"{cur_key}\tD\t{best_dist}\n")

    for raw in sys.stdin:
        line = raw.rstrip("\n")
        if not line:
            continue
        parts = line.split("\t")
        key = parts[0]
        tag = parts[1]

        if key != cur_key:
            flush()
            cur_key = key
            best_dist = None

        if tag == "S":
            out.write(line + "\n")
        else:
            d = int(parts[2])
            if best_dist is None or d < best_dist:
                best_dist = d

    flush()


if __name__ == "__main__":
    main()
