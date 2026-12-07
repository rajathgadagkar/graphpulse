#!/usr/bin/env python3
"""Iterative MapReduce SSSP — Reducer.

Combines the node's topology record "S" with all incoming candidate distances "D",
updates the node's shortest distance to min(old_dist, incoming_dists), and tracks
whether any distance strictly improved during this iteration (written to --flag-file
or stderr counter for convergence detection).
"""

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Iterative MapReduce SSSP Reducer")
    parser.add_argument("--updates-file", help="Path to write number of relaxed nodes")
    args = parser.parse_args()

    out = sys.stdout
    cur_key = None
    old_dist = None
    best_dist = None
    adj_str = ""
    updates = 0

    def flush() -> None:
        nonlocal updates
        if cur_key is None:
            return
        if best_dist is not None:
            if old_dist is None or best_dist < old_dist:
                updates += 1
            dist_out = str(best_dist)
        else:
            dist_out = "INF"
        out.write(f"{cur_key}\t{dist_out}\t{adj_str}\n")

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
            old_dist = None
            best_dist = None
            adj_str = ""

        if tag == "S":
            d_str = parts[2]
            adj_str = parts[3] if len(parts) > 3 else ""
            if d_str != "INF":
                d = int(d_str)
                old_dist = d
                if best_dist is None or d < best_dist:
                    best_dist = d
        else:
            d = int(parts[2])
            if best_dist is None or d < best_dist:
                best_dist = d

    flush()

    if args.updates_file:
        with open(args.updates_file, "w", encoding="utf-8") as fh:
            fh.write(f"{updates}\n")


if __name__ == "__main__":
    main()
