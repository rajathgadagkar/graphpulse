#!/usr/bin/env python3
"""Multi-process 2-Stage MapReduce Runner for Undirected Triangle Counting.

Executes Stage 1 (parallel Mappers -> Shuffle/Sort -> parallel Reducers emitting E & W)
and Stage 2 (partitioned Shuffle/Sort -> parallel Reducers closing triangles -> global sum).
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
from typing import List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
J1_MAPPER = SCRIPT_DIR / "tc_job1_mapper.py"
J1_REDUCER = SCRIPT_DIR / "tc_job1_reducer.py"
J2_REDUCER = SCRIPT_DIR / "tc_job2_reducer.py"


def _run_pipe(script: Path, in_path: str, out_path: str) -> None:
    with open(in_path, "r", encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        subprocess.run([sys.executable, str(script)], stdin=fin, stdout=fout, check=True)


def run_triangle_mr(edges: List[Tuple[int, int]], num_mappers: int = 4, num_reducers: int = 4) -> Tuple[int, dict]:
    num_mappers = max(1, num_mappers)
    num_reducers = max(1, num_reducers)
    work_dir = tempfile.mkdtemp(prefix="graphpulse_tc_mr_")
    try:
        # Partition input edge list across mappers
        total_e = len(edges)
        base = total_e // num_mappers
        rem = total_e % num_mappers
        idx = 0
        map_jobs = []
        for m in range(num_mappers):
            cnt = base + (1 if m < rem else 0)
            if cnt == 0:
                continue
            sp = os.path.join(work_dir, f"edges_{m:03d}.txt")
            mo = os.path.join(work_dir, f"j1_map_{m:03d}.tsv")
            with open(sp, "w", encoding="utf-8") as fh:
                for u, v in edges[idx : idx + cnt]:
                    fh.write(f"{u} {v}\n")
            idx += cnt
            map_jobs.append((sp, mo))

        t0 = time.perf_counter()

        # Stage 1 Map
        tm0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(map_jobs))) as ex:
            futs = [ex.submit(_run_pipe, J1_MAPPER, sp, mo) for sp, mo in map_jobs]
            for f in futs:
                f.result()
        t_j1_map = time.perf_counter() - tm0

        # Stage 1 Shuffle & hash-partition by pivot key u
        ts0 = time.perf_counter()
        j1_buckets: List[List[str]] = [[] for _ in range(num_reducers)]
        for _, mo in map_jobs:
            with open(mo, "r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    key = line.split("\t", 1)[0]
                    j1_buckets[hash(key) % num_reducers].append(line)
        j1_red_jobs = []
        for r in range(num_reducers):
            if not j1_buckets[r]:
                continue
            j1_buckets[r].sort()
            ri = os.path.join(work_dir, f"j1_shuf_{r:03d}.tsv")
            ro = os.path.join(work_dir, f"j1_red_{r:03d}.tsv")
            with open(ri, "w", encoding="utf-8") as fh:
                fh.writelines(j1_buckets[r])
            j1_red_jobs.append((ri, ro))
        t_j1_shuf = time.perf_counter() - ts0

        # Stage 1 Reduce
        tr0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(j1_red_jobs))) as ex:
            futs = [ex.submit(_run_pipe, J1_REDUCER, ri, ro) for ri, ro in j1_red_jobs]
            for f in futs:
                f.result()
        t_j1_red = time.perf_counter() - tr0

        # Stage 2 Shuffle & hash-partition by canonical pair (a, b)
        ts2 = time.perf_counter()
        j2_buckets: List[List[str]] = [[] for _ in range(num_reducers)]
        for _, ro in j1_red_jobs:
            with open(ro, "r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    key = line.split("\t", 1)[0]
                    j2_buckets[hash(key) % num_reducers].append(line)
        j2_red_jobs = []
        for r in range(num_reducers):
            if not j2_buckets[r]:
                continue
            j2_buckets[r].sort()
            ri = os.path.join(work_dir, f"j2_shuf_{r:03d}.tsv")
            ro = os.path.join(work_dir, f"j2_red_{r:03d}.txt")
            with open(ri, "w", encoding="utf-8") as fh:
                fh.writelines(j2_buckets[r])
            j2_red_jobs.append((ri, ro))
        t_j2_shuf = time.perf_counter() - ts2

        # Stage 2 Reduce
        tr2 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(j2_red_jobs))) as ex:
            futs = [ex.submit(_run_pipe, J2_REDUCER, ri, ro) for ri, ro in j2_red_jobs]
            for f in futs:
                f.result()
        t_j2_red = time.perf_counter() - tr2

        total_triangles = 0
        for _, ro in j2_red_jobs:
            with open(ro, "r", encoding="utf-8") as fh:
                val = fh.read().strip()
                if val:
                    total_triangles += int(val)

        t_total = time.perf_counter() - t0
        metrics = {
            "algo": "triangle_mapreduce",
            "E": total_e,
            "mappers": num_mappers,
            "reducers": num_reducers,
            "triangles": total_triangles,
            "j1_map_s": round(t_j1_map, 6),
            "j1_shuf_s": round(t_j1_shuf, 6),
            "j1_red_s": round(t_j1_red, 6),
            "j2_shuf_s": round(t_j2_shuf, 6),
            "j2_red_s": round(t_j2_red, 6),
            "total_s": round(t_total, 6),
        }
        return total_triangles, metrics
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def read_edge_list(stream) -> Tuple[int, List[Tuple[int, int]]]:
    lines = [ln.strip() for ln in stream if ln.strip()]
    v, e = map(int, lines[0].split())
    edges = []
    for ln in lines[1 : 1 + e]:
        a, b = map(int, ln.split())
        edges.append((a, b))
    return v, edges


def main() -> None:
    parser = argparse.ArgumentParser(description="Distributed MapReduce Triangle Counting")
    parser.add_argument("--input", help="Edge list input file")
    parser.add_argument("--mappers", type=int, default=4)
    parser.add_argument("--reducers", type=int, default=4)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()

    if args.input:
        with open(args.input, "r", encoding="utf-8") as fh:
            V, edges = read_edge_list(fh)
    else:
        V, edges = read_edge_list(sys.stdin)

    tris, metrics = run_triangle_mr(edges, num_mappers=args.mappers, num_reducers=args.reducers)
    metrics["V"] = V
    if args.bench:
        print(json.dumps(metrics))
    else:
        print(tris)


if __name__ == "__main__":
    main()
