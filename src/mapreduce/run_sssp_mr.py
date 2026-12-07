#!/usr/bin/env python3
"""Iterative MapReduce Driver for Single-Source Shortest Path (Source = Node 0).

Converts edge list (V E; u v w) into distributed adjacency-state partitions and runs
iterative Map -> Local Sort -> Combiner -> Shuffle/Sort -> Reduce rounds until zero
distances change (global fixed-point convergence).
"""

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
MAPPER = SCRIPT_DIR / "sssp_mapper.py"
COMBINER = SCRIPT_DIR / "sssp_combiner.py"
REDUCER = SCRIPT_DIR / "sssp_reducer.py"


def fnv1a_64_list(vals: List[int]) -> str:
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for v in vals:
        h ^= (v & mask)
        h = (h * 1099511628211) & mask
    return f"{h:x}"


def _run_map_combine(in_path: str, out_path: str) -> None:
    with open(in_path, "r", encoding="utf-8") as fin:
        p1 = subprocess.run([sys.executable, str(MAPPER)], stdin=fin, text=True, capture_output=True, check=True)
    lines = p1.stdout.splitlines(keepends=True)
    lines.sort()
    p2 = subprocess.run(
        [sys.executable, str(COMBINER)],
        input="".join(lines),
        text=True,
        capture_output=True,
        check=True,
    )
    with open(out_path, "w", encoding="utf-8") as fout:
        fout.write(p2.stdout)


def _run_reduce(in_path: str, out_path: str, upd_path: str) -> int:
    with open(in_path, "r", encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        subprocess.run(
            [sys.executable, str(REDUCER), "--updates-file", upd_path],
            stdin=fin,
            stdout=fout,
            check=True,
        )
    with open(upd_path, "r", encoding="utf-8") as fu:
        return int(fu.read().strip() or "0")


def run_sssp_mr(V: int, edges: List[Tuple[int, int, int]], num_workers: int = 4) -> Tuple[List[str], dict]:
    num_workers = max(1, min(num_workers, V))
    adj: List[List[str]] = [[] for _ in range(V)]
    for u, v, w in edges:
        adj[u].append(f"{v}:{w}")

    work_dir = tempfile.mkdtemp(prefix="graphpulse_sssp_mr_")
    try:
        # Initial state partitioned across workers
        part_files: List[str] = []
        base = V // num_workers
        rem = V % num_workers
        u = 0
        for wid in range(num_workers):
            cnt = base + (1 if wid < rem else 0)
            if cnt == 0:
                continue
            p = os.path.join(work_dir, f"state_0_{wid:03d}.tsv")
            with open(p, "w", encoding="utf-8") as fh:
                for _ in range(cnt):
                    d_str = "0" if u == 0 else "INF"
                    fh.write(f"{u:010d}\t{d_str}\t{','.join(adj[u])}\n")
                    u += 1
            part_files.append(p)

        t0 = time.perf_counter()
        iterations = 0
        t_map_total = 0.0
        t_shuf_total = 0.0
        t_red_total = 0.0

        while True:
            iterations += 1
            # Map + Combiner in parallel
            tm0 = time.perf_counter()
            comb_files = [os.path.join(work_dir, f"comb_{iterations}_{i:03d}.tsv") for i in range(len(part_files))]
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(part_files)) as ex:
                futs = [ex.submit(_run_map_combine, pf, cf) for pf, cf in zip(part_files, comb_files)]
                for f in futs:
                    f.result()
            t_map_total += time.perf_counter() - tm0

            # Shuffle & range-partition by node_id
            ts0 = time.perf_counter()
            buckets: List[List[str]] = [[] for _ in range(num_workers)]
            for cf in comb_files:
                with open(cf, "r", encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        nid = int(line.split("\t", 1)[0])
                        buckets[nid % num_workers].append(line)
            red_inputs = []
            for wid in range(num_workers):
                if not buckets[wid]:
                    continue
                buckets[wid].sort()
                ri = os.path.join(work_dir, f"shuf_{iterations}_{wid:03d}.tsv")
                ro = os.path.join(work_dir, f"state_{iterations}_{wid:03d}.tsv")
                uf = os.path.join(work_dir, f"upd_{iterations}_{wid:03d}.txt")
                with open(ri, "w", encoding="utf-8") as fh:
                    fh.writelines(buckets[wid])
                red_inputs.append((ri, ro, uf))
            t_shuf_total += time.perf_counter() - ts0

            # Reduce in parallel
            tr0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(red_inputs)) as ex:
                futs = [ex.submit(_run_reduce, ri, ro, uf) for ri, ro, uf in red_inputs]
                total_updates = sum(f.result() for f in futs)
            t_red_total += time.perf_counter() - tr0

            part_files = [ro for _, ro, _ in red_inputs]
            if total_updates == 0:
                break

        t_total = time.perf_counter() - t0

        # Collect final distances sorted by node_id
        dists: Dict[int, str] = {}
        for pf in part_files:
            with open(pf, "r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    parts = line.rstrip("\n").split("\t")
                    dists[int(parts[0])] = parts[1]

        ordered = [dists.get(i, "INF") for i in range(V)]
        norm = [-1 if d == "INF" else int(d) for d in ordered]
        metrics = {
            "algo": "sssp_mapreduce",
            "V": V,
            "E": len(edges),
            "workers": num_workers,
            "iterations": iterations,
            "map_s": round(t_map_total, 6),
            "shuffle_s": round(t_shuf_total, 6),
            "reduce_s": round(t_red_total, 6),
            "total_s": round(t_total, 6),
            "checksum": fnv1a_64_list(norm),
        }
        return ordered, metrics
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def read_weighted_graph(stream) -> Tuple[int, List[Tuple[int, int, int]]]:
    lines = [ln.strip() for ln in stream if ln.strip()]
    V, E = map(int, lines[0].split())
    edges = []
    for ln in lines[1 : 1 + E]:
        u, v, w = map(int, ln.split())
        edges.append((u, v, w))
    return V, edges


def main() -> None:
    parser = argparse.ArgumentParser(description="Iterative MapReduce SSSP Driver")
    parser.add_argument("--input", help="Weighted directed graph file")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()

    if args.input:
        with open(args.input, "r", encoding="utf-8") as fh:
            V, edges = read_weighted_graph(fh)
    else:
        V, edges = read_weighted_graph(sys.stdin)

    ordered, metrics = run_sssp_mr(V, edges, num_workers=args.workers)
    if args.bench:
        print(json.dumps(metrics))
    else:
        for i, d in enumerate(ordered):
            print(f"{i} {d}")


if __name__ == "__main__":
    main()
