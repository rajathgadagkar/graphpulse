# GraphPulse — Distributed Graph Analytics Engine (MPI & MapReduce)

[![GraphPulse CI](https://github.com/rajathgadagkar/graphpulse/actions/workflows/ci.yml/badge.svg)](https://github.com/rajathgadagkar/graphpulse/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)
![OpenMPI](https://img.shields.io/badge/MPI-OpenMPI%205-orange.svg)
![Python](https://img.shields.io/badge/Python-3.11%2B-green.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

**GraphPulse** is a distributed graph processing suite implementing large-scale graph analytics across **MPI (C++17)** and **MapReduce (Hadoop Streaming / multi-process)**. It covers exact triangle counting with zero double-counting, all-pairs and single-source shortest paths, and logarithmic-round connected components — complete with sequential baselines, deterministic graph generators, automated correctness verification, and multi-core scalability benchmarks.

---

## Implemented Algorithms

| Algorithm | Paradigm | Distributed Strategy | Scale & Guarantees |
|---|---|---|---|
| **Triangle Counting** | MPI (`C++17`) | Edge-partitioned degree-oriented DAG (`MPI_Scatterv` + `MPI_Allreduce` + CSR `MPI_Allgatherv`) | $V \le 10^5, E \le 10^6$; guaranteed zero double-counting; $O(E^{3/2})$ total work. |
| **Triangle Counting** | MapReduce (2-Stage) | Canonical $u < v$ wedge enumeration (`E`/`W` tags) + distributed closure reduction | Zero double-counting via unique pivot $u < v < w$; Hadoop Streaming compatible. |
| **All-Pairs Shortest Path** | MPI (`C++17`) | Row-partitioned Floyd-Warshall with pivot-row `MPI_Bcast` per iteration $k$ | $N \le 1000$; handles negative edges without cycles and `1000000` ($\infty$) safely. |
| **Single-Source Shortest Path** | Iterative MapReduce | Graph-state message passing + local `Combiner` min-distance reduction | $V \le 10^4$, source node 0, `INF` for unreachable nodes; fixed-point convergence. |
| **Connected Components** | MPI (`C++17`) | Vertex/CSR-partitioned Shiloach-Vishkin Hooking + `MPI_Allreduce(MPI_MIN)` + Pointer Jumping | $V \le 10^5, E \le 10^6$; $O(\log V)$ supersteps; exact minimum vertex ID per component. |

---

## Architecture Overview

```mermaid
flowchart TB
    subgraph TC["Zero-Double-Count Triangle Counting"]
        E1[Undirected Edge List] --> O1["Degree/ID Orientation (DAG)"]
        O1 -->|MPI: Disjoint Edge Partitions| I1["Two-Pointer CSR Intersection<br/>N+(u) ∩ N+(v) + MPI_Reduce"]
        O1 -->|MapReduce Stage 1| W1["Emit Edges (E) & Wedges (W)"]
        W1 -->|MapReduce Stage 2| C1["Group by (v,w): Count W if E exists"]
    end

    subgraph SP["Shortest Path Solvers"]
        FW["MPI Floyd-Warshall (APSP)<br/>Block-Row Partition + k-th Row Bcast"]
        SSSP["Iterative MapReduce SSSP<br/>Map(Relax) → Combiner(Min) → Reduce(Converge)"]
    end

    subgraph CC["MPI Connected Components"]
        CSR[Partitioned CSR Adjacency] --> HOOK["Local Min-Root Hooking"]
        HOOK --> SYNC["MPI_Allreduce(MPI_MIN)"]
        SYNC --> PJ["Pointer Jumping (Path Flattening)"]
        PJ -->|Changed?| HOOK
    end
```

---

## Quick Start

### Build
```bash
make all
```
Builds all sequential baselines (`triangle_seq`, `floyd_warshall_seq`, `sssp_seq`, `cc_seq`) and MPI binaries (`triangle_mpi`, `floyd_warshall_mpi`, `cc_mpi`) in `build/`.

### Run Examples

```bash
# 1. MPI Triangle Counting (sample graph -> 2 triangles)
printf "4 5\n0 1\n1 2\n2 0\n2 3\n3 0\n" | mpirun -np 4 ./build/triangle_mpi

# 2. MapReduce Triangle Counting (2-stage zero-double-counting)
printf "4 5\n0 1\n1 2\n2 0\n2 3\n3 0\n" | python3 src/mapreduce/run_triangle_mr.py --mappers 4 --reducers 4

# 3. MPI Floyd-Warshall APSP
printf "3 3\n0 1 5\n1 2 3\n2 0 2\n" | mpirun -np 3 ./build/floyd_warshall_mpi

# 4. Iterative MapReduce SSSP (source = node 0)
printf "4 4\n0 1 5\n0 2 2\n2 1 1\n1 3 4\n" | python3 src/mapreduce/run_sssp_mr.py --workers 4

# 5. MPI Connected Components (adjacency list input)
printf "5\n1 1\n1 0\n2 3 4\n1 2\n1 2\n" | mpirun -np 4 ./build/cc_mpi
```

### Verification & Benchmarks
```bash
# Run all 48 automated correctness tests (MPI + MapReduce + Sequential parity)
pytest -v tests/

# Run full 8-core benchmark suite & regenerate plots
python3 benchmarks/run_benchmarks.py --procs 1 2 4 8 --repeats 3
python3 benchmarks/plot_results.py
```

---

## Performance Highlights

![MPI Graph Scaling](docs/plots/mpi_graph_scaling.png)
![MPI Communication vs Computation](docs/plots/comm_vs_comp.png)
![MapReduce Graph Analysis](docs/plots/mapreduce_graph_analysis.png)

- **Floyd-Warshall APSP ($N=800$)**: Achieves **3.42× speedup at $P=4$** (`60.0 ms` vs `205.2 ms`, **85.5% parallel efficiency**, only `11.4%` MPI communication).
- **Triangle Counting ($V=100\text{K}, E=1\text{M}$, 4.5M triangles)**: Counts 4.5 million triangles in **14.8 ms** at $P=2$ with exact zero double-counting.
- **Connected Components ($V=100\text{K}, E=1\text{M}$)**: Shiloach-Vishkin pointer jumping converges in just **2 MPI supersteps** (`3.6 ms` at $P=4$, **1.80× speedup**).
- **Iterative MapReduce SSSP**: Combiner-assisted relaxation matches Dijkstra bit-for-bit across all graphs including disconnected `INF` components.

See [REPORT.md](REPORT.md) for complete speedup, runtime, efficiency, and communication analysis tables.

## License

MIT License — see [LICENSE](LICENSE).
