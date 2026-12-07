# GraphPulse — Performance & Scalability Analysis Report

## 1. Environment & Methodology

- **Hardware**: 8 physical CPU cores (Apple Silicon: 4 Performance + 4 Efficiency cores), 8 GB unified memory.
- **Toolchain**: OpenMPI 5.0.11, Apple Clang C++17 (`-O3 -std=c++17`), Python 3.13.
- **Verification**: All 48 tests in `tests/test_graphpulse.py` verify exact output match against sequential baselines (`triangle_seq`, `floyd_warshall_seq`, Dijkstra `sssp_seq`, Union-Find `cc_seq`) including complete graphs ($K_6$), bipartite graphs ($K_{5,5}$), duplicate/self-loop edge filtering, negative edge weights, unreachable `INF` vertices, 100-node high-diameter chains, and large random graphs.
- **Timing**: Median of 3 runs per configuration with `MPI_Barrier` alignment and per-stage communication vs. computation timers.

---

## 2. MPI Triangle Counting (`triangle_mpi`)

### Speedup $S(P) = T_1 / T_P$

| Graph Size | Triangles | $P=1$ | $P=2$ | $P=4$ | $P=8$ |
|------------|:---------:|:-----:|:-----:|:-----:|:-----:|
| Small ($V=5\text{K}, E=50\text{K}$) | 225,000 | 1.00 | 1.26 | 1.29 | 0.68 |
| Medium ($V=20\text{K}, E=200\text{K}$) | 900,000 | 1.00 | 1.32 | 1.46 | 0.41 |
| Large ($V=50\text{K}, E=500\text{K}$) | 2,250,000 | 1.00 | 1.33 | **1.51** | 0.74 |
| Very Large ($V=100\text{K}, E=1\text{M}$) | 4,500,000 | 1.00 | 1.26 | 1.11 | 0.53 |

### Raw Runtime, Efficiency & Communication Breakdown

| Graph Size | Seq (s) | $P=1$ (s) | $P=2$ (s / $E$ / Comm%) | $P=4$ (s / $E$ / Comm%) | $P=8$ (s / $E$ / Comm%) |
|------------|:-------:|:---------:|:-----------------------:|:-----------------------:|:-----------------------:|
| $V=5\text{K}, E=50\text{K}$ | 0.0018 | 0.0009 | 0.0007 / 0.63 / 21.9% | 0.0007 / 0.32 / 36.2% | 0.0013 / 0.09 / 71.7% |
| $V=20\text{K}, E=200\text{K}$ | 0.0065 | 0.0036 | 0.0027 / 0.66 / 17.7% | 0.0024 / 0.36 / 28.7% | 0.0087 / 0.05 / 77.8% |
| $V=50\text{K}, E=500\text{K}$ | 0.0156 | 0.0091 | 0.0068 / 0.67 / 15.9% | 0.0060 / 0.38 / 24.9% | 0.0122 / 0.09 / 63.4% |
| $V=100\text{K}, E=1\text{M}$ | 0.0311 | 0.0186 | 0.0148 / 0.63 / 18.9% | 0.0168 / 0.28 / 30.3% | 0.0352 / 0.07 / 66.4% |

**Analysis**: Because degree orientation bounds out-degree to $O(\sqrt{E})$ and flat CSR storage makes local two-pointer set intersection extremely fast (`18.6 ms` for 1M edges at $P=1$, nearly $1.7\times$ faster than the `std::vector<std::vector<int>>` sequential baseline), the `MPI_Allgatherv` of 8 MB of oriented edges plus `MPI_Allreduce` of global degrees accounts for **63%–78%** of total runtime at $P=8$. On denser/higher-clustering graphs where intersection work scales super-linearly ($O(E^{3/2})$), higher $P$ amortizes this collective exchange much more effectively.

---

## 3. MPI All-Pairs Shortest Path — Floyd-Warshall (`floyd_warshall_mpi`)

### Speedup $S(P) = T_1 / T_P$

| Vertices ($N$) | $P=1$ | $P=2$ | $P=4$ | $P=8$ |
|----------------|:-----:|:-----:|:-----:|:-----:|
| Small ($N=200$) | 1.00 | 1.63 | 2.43 | 0.21 |
| Medium ($N=400$) | 1.00 | 1.21 | 2.52 | 1.38 |
| Large ($N=600$) | 1.00 | 1.89 | 3.38 | 1.14 |
| Very Large ($N=800$) | 1.00 | 1.88 | **3.42** | 1.39 |

### Raw Runtime, Efficiency & Communication Breakdown

| Vertices ($N$) | Seq (s) | $P=1$ (s) | $P=2$ (s / $E$ / Comm%) | $P=4$ (s / $E$ / Comm%) | $P=8$ (s / $E$ / Comm%) |
|----------------|:-------:|:---------:|:-----------------------:|:-----------------------:|:-----------------------:|
| $N=200$ | 0.0040 | 0.0041 | 0.0025 / 0.82 / 17.7% | 0.0017 / 0.61 / 37.5% | 0.0198 / 0.03 / 97.0% |
| $N=400$ | 0.0286 | 0.0315 | 0.0260 / 0.61 / 24.7% | 0.0125 / 0.63 / 34.1% | 0.0228 / 0.17 / 83.2% |
| $N=600$ | 0.0884 | 0.0905 | 0.0478 / 0.95 / 6.5% | 0.0268 / 0.85 / 13.4% | 0.0795 / 0.14 / 74.3% |
| $N=800$ | 0.2063 | 0.2052 | 0.1091 / 0.94 / 4.5% | 0.0600 / 0.86 / 11.4% | 0.1471 / 0.17 / 69.7% |

**Analysis**: Floyd-Warshall performs $O(N^3)$ arithmetic against $N$ broadcasts of size $O(N)$ ($O(N^2)$ total communication), yielding an ideal compute-to-communication ratio that grows linearly with $N$. At $N=800, P=4$, communication drops to just **11.4%**, delivering **3.42× speedup (85.5% efficiency)**. At $P=8$, 800 consecutive synchronous `MPI_Bcast` barriers spanning both Performance and Efficiency cores expose straggler latency, driving communication wait time to 69.7%.

---

## 4. MPI Connected Components (`cc_mpi`)

### Speedup $S(P) = T_1 / T_P$

| Graph Size | Rounds | $P=1$ | $P=2$ | $P=4$ | $P=8$ |
|------------|:------:|:-----:|:-----:|:-----:|:-----:|
| Small ($V=10\text{K}, E=50\text{K}$) | 2 | 1.00 | 1.19 | 1.31 | 0.17 |
| Medium ($V=25\text{K}, E=200\text{K}$) | 2 | 1.00 | 1.34 | 1.65 | 0.37 |
| Large ($V=50\text{K}, E=500\text{K}$) | 2 | 1.00 | 1.37 | 1.71 | 0.33 |
| Very Large ($V=100\text{K}, E=1\text{M}$) | 2 | 1.00 | 1.20 | **1.80** | 0.69 |

**Analysis**: Shiloach-Vishkin parallel hooking combined with full pointer-jumping compression achieves global convergence in **only 2 rounds** across 100,000 vertices and 1,000,000 edges (taking `3.6 ms` at $P=4$). Because each superstep executes in ~1.5 ms, scaling to $P=8$ becomes latency-bound by `MPI_Allreduce(MPI_MIN)` over the 400 KB component vector (`79.9%` communication).

![MPI Graph Scaling](docs/plots/mpi_graph_scaling.png)
![Communication vs Computation](docs/plots/comm_vs_comp.png)

---

## 5. MapReduce Graph Analytics & MPI Comparison

### Triangle Counting: MPI ($P=4$) vs. 2-Stage MapReduce ($M=R=4$)

| Graph Size | Triangles | MPI Total (s) | MapReduce Total (s) | MR Stage-1 Map (s) | MR Stage-1 Reduce (s) | MR Stage-2 Reduce (s) |
|------------|:---------:|:-------------:|:-------------------:|:------------------:|:---------------------:|:---------------------:|
| $V=500, E=2.5\text{K}$ | 5,000 | 0.0001 | 0.0883 | 0.0258 | 0.0298 | 0.0309 |
| $V=1\text{K}, E=5\text{K}$ | 10,000 | 0.0001 | 0.0942 | 0.0273 | 0.0320 | 0.0318 |
| $V=2\text{K}, E=10\text{K}$ | 20,000 | 0.0002 | 0.1048 | 0.0271 | 0.0372 | 0.0348 |
| $V=4\text{K}, E=20\text{K}$ | 40,000 | 0.0003 | 0.1275 | 0.0289 | 0.0445 | 0.0422 |

### Iterative MapReduce SSSP ($W=4$)

| Graph Size | Iterations to Converge | Sequential Dijkstra (s) | MapReduce Total (s) | Map+Combiner (s) | Shuffle/Sort (s) | Reduce (s) |
|------------|:----------------------:|:-----------------------:|:-------------------:|:----------------:|:----------------:|:----------:|
| $V=200, E=1\text{K}$ | 12 | 0.00002 | 1.0019 | 0.62 | 0.01 | 0.37 |
| $V=500, E=3\text{K}$ | 14 | 0.00006 | 1.2031 | 0.75 | 0.01 | 0.44 |
| $V=1\text{K}, E=8\text{K}$ | 14 | 0.00015 | 1.3889 | 0.87 | 0.02 | 0.50 |
| $V=2\text{K}, E=16\text{K}$ | 18 | 0.00034 | 2.0070 | 1.27 | 0.04 | 0.70 |

![MapReduce Graph Analysis](docs/plots/mapreduce_graph_analysis.png)

### Key Takeaways
1. **Iterative Graph Algorithms & MapReduce**: MapReduce requires reloading and re-shuffling the entire graph topology across disk on every iteration (12–18 full job launches for SSSP), confirming why iterative graph engines (Pregel/Giraph/MPI) vastly outperform classic MapReduce on multi-hop traversals.
2. **Compute Intensity Governs MPI Speedup**: $O(N^3)$ Floyd-Warshall scales cleanly to **3.42×** at $P=4$ (86% efficiency), whereas $O(E)$ linear-work algorithms (Connected Components, sparse Triangle Counting) hit MPI collective latency limits quickly once per-rank work drops below a few milliseconds.
