#!/usr/bin/env python3
"""Reproducible Benchmark Harness for GraphPulse (MPI & MapReduce Graph Algorithms).

Benchmarks across P = 1, 2, 4, 8:
  1. MPI Triangle Counting (V up to 100,000, E up to 1,000,000)
  2. MPI Floyd-Warshall APSP (N = 200, 400, 600, 800)
  3. MPI Connected Components (V up to 100,000, E up to 1,000,000)
  4. MPI vs. MapReduce Triangle Counting comparison
  5. Iterative MapReduce SSSP scaling (V = 100..2000)
"""

import argparse
import csv
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
RESULTS = ROOT / "benchmarks" / "results"
TC_MR = ROOT / "src" / "mapreduce" / "run_triangle_mr.py"
SSSP_MR = ROOT / "src" / "mapreduce" / "run_sssp_mr.py"


def run_json(cmd):
    p = subprocess.run(cmd, text=True, capture_output=True, check=True)
    return json.loads(p.stdout.strip().splitlines()[-1])


def median_json(cmd, repeats: int):
    runs = [run_json(cmd) for _ in range(repeats)]
    runs.sort(key=lambda r: r["total_s"])
    med = runs[len(runs) // 2].copy()
    med["total_s"] = round(statistics.median(r["total_s"] for r in runs), 6)
    if "compute_s" in med:
        med["compute_s"] = round(statistics.median(r["compute_s"] for r in runs), 6)
        med["comm_s"] = round(statistics.median(r["comm_s"] for r in runs), 6)
        med["comm_pct"] = round(100.0 * med["comm_s"] / med["total_s"], 2) if med["total_s"] > 0 else 0.0
    return med


def mpi_cmd(np: int):
    cpus = os.cpu_count() or 1
    cmd = ["mpirun"]
    if np > cpus:
        cmd.append("--oversubscribe")
    cmd.extend(["-np", str(np)])
    return cmd


def bench_triangle_mpi(procs, repeats):
    configs = [
        ("Small (V=5K, E=50K)", 5000, 50000),
        ("Medium (V=20K, E=200K)", 20000, 200000),
        ("Large (V=50K, E=500K)", 50000, 500000),
        ("Very Large (V=100K, E=1M)", 100000, 1000000),
    ]
    rows = []
    for label, V, E in configs:
        seq = median_json([str(BUILD / "triangle_seq"), "--gen", str(V), str(E), "--seed", "42", "--bench"], repeats)
        print(f"[Triangle MPI] {label}: seq={seq['total_s']:.4f}s (tris={seq['triangles']})")
        t1 = None
        for np in procs:
            res = median_json(mpi_cmd(np) + [str(BUILD / "triangle_mpi"), "--gen", str(V), str(E), "--seed", "42", "--bench"], repeats)
            assert res["triangles"] == seq["triangles"]
            if np == 1:
                t1 = res["total_s"]
            sp = t1 / res["total_s"] if res["total_s"] > 0 else 0.0
            ef = sp / np
            rows.append({
                "size_label": label, "V": V, "E": res["E"], "procs": np,
                "triangles": res["triangles"], "seq_s": seq["total_s"],
                "total_s": res["total_s"], "compute_s": res["compute_s"],
                "comm_s": res["comm_s"], "comm_pct": res["comm_pct"],
                "speedup": round(sp, 3), "efficiency": round(ef, 3),
            })
            print(f"  P={np}: {res['total_s']:.4f}s (S={sp:.2f}x, E={ef:.2f}, comm={res['comm_pct']:.1f}%)")
    write_csv(RESULTS / "triangle_mpi_benchmarks.csv", rows)


def bench_floyd_warshall_mpi(procs, repeats):
    configs = [
        ("Small (N=200)", 200, 2000),
        ("Medium (N=400)", 400, 8000),
        ("Large (N=600)", 600, 18000),
        ("Very Large (N=800)", 800, 32000),
    ]
    rows = []
    for label, N, E in configs:
        seq = median_json([str(BUILD / "floyd_warshall_seq"), "--gen", str(N), str(E), "--seed", "42", "--bench"], repeats)
        print(f"[Floyd-Warshall MPI] {label}: seq={seq['total_s']:.4f}s")
        t1 = None
        for np in procs:
            res = median_json(mpi_cmd(np) + [str(BUILD / "floyd_warshall_mpi"), "--gen", str(N), str(E), "--seed", "42", "--bench"], repeats)
            assert res["checksum"] == seq["checksum"]
            if np == 1:
                t1 = res["total_s"]
            sp = t1 / res["total_s"] if res["total_s"] > 0 else 0.0
            ef = sp / np
            rows.append({
                "size_label": label, "N": N, "E": E, "procs": np,
                "seq_s": seq["total_s"], "total_s": res["total_s"],
                "compute_s": res["compute_s"], "comm_s": res["comm_s"],
                "comm_pct": res["comm_pct"], "speedup": round(sp, 3),
                "efficiency": round(ef, 3),
            })
            print(f"  P={np}: {res['total_s']:.4f}s (S={sp:.2f}x, E={ef:.2f}, comm={res['comm_pct']:.1f}%)")
    write_csv(RESULTS / "floyd_warshall_mpi_benchmarks.csv", rows)


def bench_cc_mpi(procs, repeats):
    configs = [
        ("Small (V=10K, E=50K)", 10000, 50000),
        ("Medium (V=25K, E=200K)", 25000, 200000),
        ("Large (V=50K, E=500K)", 50000, 500000),
        ("Very Large (V=100K, E=1M)", 100000, 1000000),
    ]
    rows = []
    for label, V, E in configs:
        seq = median_json([str(BUILD / "cc_seq"), "--gen", str(V), str(E), "--components", "20", "--seed", "42", "--bench"], repeats)
        print(f"[Connected Components MPI] {label}: seq={seq['total_s']:.4f}s")
        t1 = None
        for np in procs:
            res = median_json(mpi_cmd(np) + [str(BUILD / "cc_mpi"), "--gen", str(V), str(E), "--components", "20", "--seed", "42", "--bench"], repeats)
            assert res["checksum"] == seq["checksum"]
            if np == 1:
                t1 = res["total_s"]
            sp = t1 / res["total_s"] if res["total_s"] > 0 else 0.0
            ef = sp / np
            rows.append({
                "size_label": label, "V": V, "E": res["E"], "procs": np,
                "rounds": res["rounds"], "seq_s": seq["total_s"],
                "total_s": res["total_s"], "compute_s": res["compute_s"],
                "comm_s": res["comm_s"], "comm_pct": res["comm_pct"],
                "speedup": round(sp, 3), "efficiency": round(ef, 3),
            })
            print(f"  P={np}: {res['total_s']:.4f}s (rounds={res['rounds']}, S={sp:.2f}x, comm={res['comm_pct']:.1f}%)")
    write_csv(RESULTS / "cc_mpi_benchmarks.csv", rows)


def bench_triangle_mpi_vs_mr():
    configs = [
        ("V=500, E=2.5K", 500, 2500),
        ("V=1K, E=5K", 1000, 5000),
        ("V=2K, E=10K", 2000, 10000),
        ("V=4K, E=20K", 4000, 20000),
    ]
    rows = []
    for label, V, target_E in configs:
        rng = random.Random(42)
        edges = set()
        k = max(2, target_E // V)
        for u in range(V):
            for step in range(1, k + 1):
                v = (u + step) % V
                edges.add((min(u, v), max(u, v)))
        while len(edges) < target_E:
            u, v = rng.randrange(V), rng.randrange(V)
            if u != v:
                edges.add((min(u, v), max(u, v)))
        edge_list = sorted(edges)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
            tf.write(f"{V} {len(edge_list)}\n")
            for u, v in edge_list:
                tf.write(f"{u} {v}\n")
            tpath = tf.name
        try:
            mpi_res = run_json(mpi_cmd(4) + [str(BUILD / "triangle_mpi"), "--input", tpath, "--bench"])
            mr_res = run_json([sys.executable, str(TC_MR), "--input", tpath, "--mappers", "4", "--reducers", "4", "--bench"])
            assert mpi_res["triangles"] == mr_res["triangles"]
            rows.append({
                "size_label": label, "V": V, "E": len(edge_list),
                "triangles": mpi_res["triangles"],
                "mpi_total_s": mpi_res["total_s"],
                "mr_total_s": mr_res["total_s"],
                "mr_j1_map_s": mr_res["j1_map_s"],
                "mr_j1_red_s": mr_res["j1_red_s"],
                "mr_j2_red_s": mr_res["j2_red_s"],
            })
            print(f"[TC MPI vs MR] {label}: tris={mpi_res['triangles']} | MPI={mpi_res['total_s']:.4f}s | MR={mr_res['total_s']:.4f}s")
        finally:
            os.unlink(tpath)
    write_csv(RESULTS / "triangle_mpi_vs_mr.csv", rows)


def bench_sssp_mr():
    configs = [
        ("V=200, E=1K", 200, 1000),
        ("V=500, E=3K", 500, 3000),
        ("V=1000, E=8K", 1000, 8000),
        ("V=2000, E=16K", 2000, 16000),
    ]
    rows = []
    for label, V, E in configs:
        rng = random.Random(42)
        edges = [(i, (i + 1) % V, rng.randint(1, 50)) for i in range(V)]
        while len(edges) < E:
            u, v = rng.randrange(V), rng.randrange(V)
            if u != v:
                edges.append((u, v, rng.randint(1, 200)))
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
            tf.write(f"{V} {len(edges)}\n")
            for u, v, w in edges:
                tf.write(f"{u} {v} {w}\n")
            tpath = tf.name
        try:
            seq_res = run_json([str(BUILD / "sssp_seq"), "--input", tpath, "--bench"])
            for w in [1, 2, 4]:
                mr_res = run_json([sys.executable, str(SSSP_MR), "--input", tpath, "--workers", str(w), "--bench"])
                assert mr_res["checksum"] == seq_res["checksum"]
                rows.append({
                    "size_label": label, "V": V, "E": len(edges), "workers": w,
                    "iterations": mr_res["iterations"],
                    "seq_dijkstra_s": seq_res["total_s"],
                    "mr_total_s": mr_res["total_s"],
                    "mr_map_s": mr_res["map_s"],
                    "mr_shuffle_s": mr_res["shuffle_s"],
                    "mr_reduce_s": mr_res["reduce_s"],
                })
                print(f"[SSSP MR] {label} W={w}: iters={mr_res['iterations']}, MR={mr_res['total_s']:.4f}s, Seq={seq_res['total_s']:.5f}s")
        finally:
            os.unlink(tpath)
    write_csv(RESULTS / "sssp_mr_benchmarks.csv", rows)


def write_csv(path: Path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GraphPulse benchmarks")
    parser.add_argument("--procs", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    bench_triangle_mpi(args.procs, args.repeats)
    bench_floyd_warshall_mpi(args.procs, args.repeats)
    bench_cc_mpi(args.procs, args.repeats)
    bench_triangle_mpi_vs_mr()
    bench_sssp_mr()


if __name__ == "__main__":
    main()
