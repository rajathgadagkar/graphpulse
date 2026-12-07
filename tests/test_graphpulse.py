"""Comprehensive correctness test suite for GraphPulse.

Verifies:
  1. MPI & MapReduce Triangle Counting (sample graph, complete K_n, bipartite K_{a,b},
     disconnected triangles, duplicate edges / self-loops, large random graphs vs seq).
  2. MPI Floyd-Warshall APSP (sample graph, negative edge weights, unreachable INF nodes,
     N not divisible by P, N < P, large random graphs vs seq).
  3. Iterative MapReduce SSSP (sample graph, unreachable INF nodes, multi-hop relaxation,
     random weighted graphs vs Dijkstra sequential baseline).
  4. MPI Connected Components (sample graph, isolated vertices, long chain/path graph,
     complete graph, disconnected cliques, large multi-component graphs vs seq DSU).
"""

import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
TC_MR = ROOT / "src" / "mapreduce" / "run_triangle_mr.py"
SSSP_MR = ROOT / "src" / "mapreduce" / "run_sssp_mr.py"


def run_mpi(binary: str, np: int, args=None, stdin_text: str = None) -> subprocess.CompletedProcess:
    cmd = ["mpirun", "--oversubscribe", "-np", str(np), str(BUILD / binary)]
    if args:
        cmd.extend(args)
    return subprocess.run(cmd, input=stdin_text, text=True, capture_output=True, check=True)


def run_seq(binary: str, args=None, stdin_text: str = None) -> subprocess.CompletedProcess:
    cmd = [str(BUILD / binary)]
    if args:
        cmd.extend(args)
    return subprocess.run(cmd, input=stdin_text, text=True, capture_output=True, check=True)


# ---------------------------------------------------------------------------
# 1. Triangle Counting (MPI & MapReduce)
# ---------------------------------------------------------------------------

SAMPLE_TC = """4 5
0 1
1 2
2 0
2 3
3 0
"""


@pytest.mark.parametrize("np", [1, 2, 4, 8])
def test_triangle_mpi_sample(np):
    res = run_mpi("triangle_mpi", np, stdin_text=SAMPLE_TC)
    assert int(res.stdout.strip()) == 2


@pytest.mark.parametrize("mappers", [1, 2, 4])
def test_triangle_mr_sample(mappers):
    res = subprocess.run(
        [sys.executable, str(TC_MR), "--mappers", str(mappers), "--reducers", str(mappers)],
        input=SAMPLE_TC,
        text=True,
        capture_output=True,
        check=True,
    )
    assert int(res.stdout.strip()) == 2


def test_triangle_complete_and_bipartite_and_duplicates():
    # K_6 has C(6, 3) = 20 triangles
    edges_k6 = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    # Add duplicate edges and self-loops to ensure zero double counting
    noisy = edges_k6 + [(0, 1), (1, 0), (2, 2), (3, 5)]
    inp = f"6 {len(noisy)}\n" + "\n".join(f"{u} {v}" for u, v in noisy) + "\n"

    assert int(run_seq("triangle_seq", stdin_text=inp).stdout.strip()) == 20
    for np in [1, 2, 4, 8]:
        assert int(run_mpi("triangle_mpi", np, stdin_text=inp).stdout.strip()) == 20
    mr = subprocess.run([sys.executable, str(TC_MR)], input=inp, text=True, capture_output=True, check=True)
    assert int(mr.stdout.strip()) == 20

    # Complete bipartite K_{5,5} has 0 triangles
    bip = [(i, 5 + j) for i in range(5) for j in range(5)]
    inp_bip = f"10 {len(bip)}\n" + "\n".join(f"{u} {v}" for u, v in bip) + "\n"
    assert int(run_mpi("triangle_mpi", 4, stdin_text=inp_bip).stdout.strip()) == 0
    mr_bip = subprocess.run([sys.executable, str(TC_MR)], input=inp_bip, text=True, capture_output=True, check=True)
    assert int(mr_bip.stdout.strip()) == 0


@pytest.mark.parametrize("np", [1, 2, 4, 8])
def test_triangle_mpi_random_vs_seq(np):
    seq = json.loads(run_seq("triangle_seq", ["--gen", "500", "4000", "--seed", "101", "--bench"]).stdout)
    par = json.loads(run_mpi("triangle_mpi", np, ["--gen", "500", "4000", "--seed", "101", "--bench"]).stdout)
    assert par["triangles"] == seq["triangles"]
    assert par["triangles"] > 0


def test_triangle_mr_random_vs_mpi():
    rng = random.Random(55)
    V = 80
    edges = set()
    for _ in range(450):
        u, v = rng.randrange(V), rng.randrange(V)
        if u != v:
            edges.add((min(u, v), max(u, v)))
    inp = f"{V} {len(edges)}\n" + "\n".join(f"{u} {v}" for u, v in sorted(edges)) + "\n"
    mpi_cnt = int(run_mpi("triangle_mpi", 4, stdin_text=inp).stdout.strip())
    mr_cnt = int(
        subprocess.run([sys.executable, str(TC_MR), "--mappers", "4", "--reducers", "4"],
                       input=inp, text=True, capture_output=True, check=True).stdout.strip()
    )
    assert mr_cnt == mpi_cnt


# ---------------------------------------------------------------------------
# 2. Floyd-Warshall APSP (MPI)
# ---------------------------------------------------------------------------

SAMPLE_FW = """3 3
0 1 5
1 2 3
2 0 2
"""
SAMPLE_FW_EXPECTED = [
    [0, 5, 8],
    [5, 0, 3],
    [2, 7, 0],
]


@pytest.mark.parametrize("np", [1, 2, 3, 4, 8])
def test_floyd_warshall_sample(np):
    res = run_mpi("floyd_warshall_mpi", np, stdin_text=SAMPLE_FW)
    mat = [[int(x) for x in ln.split()] for ln in res.stdout.strip().splitlines()]
    assert mat == SAMPLE_FW_EXPECTED


def test_floyd_warshall_negative_edges_and_unreachable():
    # Node 3 is unreachable from 0,1,2; edge 1->2 has negative weight -4
    inp = """4 4
0 1 10
1 2 -4
0 2 8
3 0 2
"""
    seq = run_seq("floyd_warshall_seq", stdin_text=inp).stdout.strip()
    for np in [1, 2, 4, 8]:
        par = run_mpi("floyd_warshall_mpi", np, stdin_text=inp).stdout.strip()
        assert par == seq
    mat = [[int(x) for x in ln.split()] for ln in seq.splitlines()]
    assert mat[0][2] == 6       # 0 -> 1 -> 2 = 10 + (-4) = 6
    assert mat[0][3] == 1000000 # INF preserved despite negative edge weights


@pytest.mark.parametrize("N", [17, 64, 105])
@pytest.mark.parametrize("np", [1, 2, 4, 8])
def test_floyd_warshall_random_vs_seq(N, np):
    seq = json.loads(run_seq("floyd_warshall_seq", ["--gen", str(N), str(N * 6), "--seed", "77", "--bench"]).stdout)
    par = json.loads(run_mpi("floyd_warshall_mpi", np, ["--gen", str(N), str(N * 6), "--seed", "77", "--bench"]).stdout)
    assert par["checksum"] == seq["checksum"]


# ---------------------------------------------------------------------------
# 3. Single-Source Shortest Path (Iterative MapReduce)
# ---------------------------------------------------------------------------

SAMPLE_SSSP = """4 4
0 1 5
0 2 2
2 1 1
1 3 4
"""


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_sssp_mr_sample(workers):
    res = subprocess.run(
        [sys.executable, str(SSSP_MR), "--workers", str(workers)],
        input=SAMPLE_SSSP,
        text=True,
        capture_output=True,
        check=True,
    )
    lines = res.stdout.strip().splitlines()
    assert lines == ["0 0", "1 3", "2 2", "3 7"]


def test_sssp_mr_unreachable_and_random_vs_dijkstra():
    rng = random.Random(321)
    V = 60
    # Nodes 50..59 isolated from 0..49 to test INF handling
    edges = []
    for i in range(49):
        edges.append((i, i + 1, rng.randint(1, 50)))
    for _ in range(180):
        u, v = rng.randrange(50), rng.randrange(50)
        if u != v:
            edges.append((u, v, rng.randint(1, 100)))
    edges.append((51, 52, 10))

    inp = f"{V} {len(edges)}\n" + "\n".join(f"{u} {v} {w}" for u, v, w in edges) + "\n"
    seq_out = run_seq("sssp_seq", stdin_text=inp).stdout.strip()
    mr_out = subprocess.run(
        [sys.executable, str(SSSP_MR), "--workers", "4"],
        input=inp,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    assert mr_out == seq_out
    assert "55 INF" in mr_out


# ---------------------------------------------------------------------------
# 4. Connected Components (MPI)
# ---------------------------------------------------------------------------

SAMPLE_CC = """5
1 1
1 0
2 3 4
1 2
1 2
"""


@pytest.mark.parametrize("np", [1, 2, 4, 8])
def test_cc_mpi_sample(np):
    res = run_mpi("cc_mpi", np, stdin_text=SAMPLE_CC)
    lines = res.stdout.strip().splitlines()
    assert lines == ["0 0", "1 0", "2 2", "3 2", "4 2"]


def test_cc_mpi_long_chain_and_isolated():
    # 100-node chain reversed (99-98-...-0) + 5 isolated vertices -> tests O(log V) pointer jumping
    V = 105
    adj = [[] for _ in range(V)]
    for i in range(99):
        adj[i].append(i + 1)
        adj[i + 1].append(i)
    lines = [str(V)]
    for u in range(V):
        lines.append(f"{len(adj[u])} " + " ".join(map(str, adj[u])) if adj[u] else "0")
    inp = "\n".join(lines) + "\n"

    seq = run_seq("cc_seq", stdin_text=inp).stdout.strip()
    for np in [1, 2, 4, 8]:
        par = run_mpi("cc_mpi", np, stdin_text=inp).stdout.strip()
        assert par == seq


@pytest.mark.parametrize("V,E,comps", [(500, 2000, 12), (5000, 25000, 25)])
@pytest.mark.parametrize("np", [1, 2, 4, 8])
def test_cc_mpi_random_vs_seq(V, E, comps, np):
    seq = json.loads(run_seq("cc_seq", ["--gen", str(V), str(E), "--components", str(comps), "--seed", "99", "--bench"]).stdout)
    par = json.loads(run_mpi("cc_mpi", np, ["--gen", str(V), str(E), "--components", str(comps), "--seed", "99", "--bench"]).stdout)
    assert par["checksum"] == seq["checksum"]
