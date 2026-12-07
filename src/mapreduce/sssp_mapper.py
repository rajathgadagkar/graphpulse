#!/usr/bin/env python3
"""Iterative MapReduce SSSP — Mapper.

Input record format (one node per line):
    <node_id:010d>\t<current_dist_or_INF>\t<v1:w1,v2:w2,...>

Emits:
  1. Graph topology preservation: "<node_id:010d>\tS\t<current_dist>\t<adj_list>"
  2. Distance propagation:        "<neighbor_id:010d>\tD\t<current_dist + w>"
     (only when current_dist != INF)
"""

import sys


def main() -> None:
    out = sys.stdout
    for raw in sys.stdin:
        line = raw.rstrip("\n")
        if not line:
            continue
        parts = line.split("\t")
        node_key = parts[0]
        dist_str = parts[1]
        adj_str = parts[2] if len(parts) > 2 else ""

        # Preserve node structure and previous distance
        out.write(f"{node_key}\tS\t{dist_str}\t{adj_str}\n")

        if dist_str != "INF" and adj_str:
            dist_u = int(dist_str)
            for item in adj_str.split(","):
                v_str, w_str = item.split(":")
                v_id = int(v_str)
                w = int(w_str)
                out.write(f"{v_id:010d}\tD\t{dist_u + w}\n")


if __name__ == "__main__":
    main()
