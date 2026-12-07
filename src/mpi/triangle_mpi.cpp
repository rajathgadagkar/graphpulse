#include "../common/graph_io.hpp"

#include <mpi.h>
#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

/**
 * Distributed Triangle Counting — MPI Edge-Partitioned Degree-Oriented Algorithm
 *
 * Design:
 *   1. Distinct undirected edges are partitioned equally across all P MPI ranks
 *      via MPI_Scatterv (each process stores an equal-sized subset of distinct edges).
 *   2. Each rank computes local vertex degrees; MPI_Allreduce(MPI_SUM) yields global degrees.
 *   3. Each rank orients its assigned edges from lower (deg, id) -> higher (deg, id),
 *      forming a DAG in which every triangle {a, b, c} (a < b < c in degree-order)
 *      has a UNIQUE representation: edges (a->b), (a->c), (b->c).
 *   4. Oriented edges are synchronized via MPI_Allgatherv to construct a compact sorted CSR
 *      out-adjacency structure (avg out-degree <= sqrt(2E), tiny memory footprint).
 *   5. Each rank intersects out_adj[u] and out_adj[v] ONLY for its own disjoint partition
 *      of oriented edges (u -> v), guaranteeing ZERO double-counting across processes.
 *   6. Global triangle count is summed via MPI_Reduce(MPI_SUM).
 */
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    bool gen_mode = false, bench_mode = false, print_out = true;
    int V = 0, E_gen = 0;
    uint64_t seed = 42;
    std::string input_file;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--gen" && i + 2 < argc) {
            gen_mode = true;
            V = std::stoi(argv[++i]);
            E_gen = std::stoi(argv[++i]);
            print_out = false;
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = std::stoull(argv[++i]);
        } else if (arg == "--input" && i + 1 < argc) {
            input_file = argv[++i];
        } else if (arg == "--bench") {
            bench_mode = true;
            print_out = false;
        } else if (arg == "--print") {
            print_out = true;
        }
    }

    int meta[2] = {0, 0}; // V, total_E
    std::vector<int> flat_edges;
    if (rank == 0) {
        graphpulse::UndirectedGraph g;
        if (gen_mode) {
            g = graphpulse::generate_undirected_graph(V, E_gen, seed);
        } else if (!input_file.empty()) {
            g = graphpulse::read_undirected_file(input_file);
        } else {
            g = graphpulse::read_undirected_edges(std::cin);
        }
        meta[0] = g.V;
        meta[1] = static_cast<int>(g.edges.size());
        flat_edges.resize(static_cast<size_t>(meta[1]) * 2);
        for (int i = 0; i < meta[1]; ++i) {
            flat_edges[2 * i] = g.edges[i].u;
            flat_edges[2 * i + 1] = g.edges[i].v;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_total_0 = MPI_Wtime();
    double t_comm = 0.0, t_comp = 0.0;

    // Broadcast V, E and scatter equal-sized edge subsets across ranks
    double tc0 = MPI_Wtime();
    MPI_Bcast(meta, 2, MPI_INT, 0, MPI_COMM_WORLD);
    V = meta[0];
    const int E = meta[1];

    std::vector<int> edge_counts(size), send_counts(size), send_displs(size);
    int base = E / size;
    int rem = E % size;
    int off = 0;
    for (int r = 0; r < size; ++r) {
        edge_counts[r] = base + (r < rem ? 1 : 0);
        send_counts[r] = edge_counts[r] * 2;
        send_displs[r] = off * 2;
        off += edge_counts[r];
    }

    const int local_E = edge_counts[rank];
    std::vector<int> local_edges(static_cast<size_t>(local_E) * 2);
    MPI_Scatterv(rank == 0 ? flat_edges.data() : nullptr,
                 send_counts.data(), send_displs.data(), MPI_INT,
                 local_edges.data(), send_counts[rank], MPI_INT,
                 0, MPI_COMM_WORLD);
    t_comm += (MPI_Wtime() - tc0);

    // Step 1: Local degree count + Global degree reduction
    double tcomp0 = MPI_Wtime();
    std::vector<int> local_deg(V, 0);
    for (int i = 0; i < local_E; ++i) {
        ++local_deg[local_edges[2 * i]];
        ++local_deg[local_edges[2 * i + 1]];
    }
    t_comp += (MPI_Wtime() - tcomp0);

    tc0 = MPI_Wtime();
    std::vector<int> global_deg(V, 0);
    MPI_Allreduce(local_deg.data(), global_deg.data(), V, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    t_comm += (MPI_Wtime() - tc0);

    // Step 2: Orient each rank's local edges from lower (deg, id) -> higher (deg, id)
    tcomp0 = MPI_Wtime();
    std::vector<int> local_oriented(static_cast<size_t>(local_E) * 2);
    for (int i = 0; i < local_E; ++i) {
        int u = local_edges[2 * i];
        int v = local_edges[2 * i + 1];
        bool u_first = (global_deg[u] < global_deg[v]) ||
                       (global_deg[u] == global_deg[v] && u < v);
        local_oriented[2 * i] = u_first ? u : v;
        local_oriented[2 * i + 1] = u_first ? v : u;
    }
    t_comp += (MPI_Wtime() - tcomp0);

    // Step 3: Gather oriented edges to build compact sorted CSR out-adjacency
    tc0 = MPI_Wtime();
    std::vector<int> all_oriented(static_cast<size_t>(E) * 2);
    MPI_Allgatherv(local_oriented.data(), send_counts[rank], MPI_INT,
                   all_oriented.data(), send_counts.data(), send_displs.data(), MPI_INT,
                   MPI_COMM_WORLD);
    t_comm += (MPI_Wtime() - tc0);

    // Step 4: Build CSR out-adjacency and count triangles over this rank's disjoint edge slice
    tcomp0 = MPI_Wtime();
    std::vector<int> out_deg(V, 0);
    for (int i = 0; i < E; ++i) {
        ++out_deg[all_oriented[2 * i]];
    }
    std::vector<int> offsets(V + 1, 0);
    for (int u = 0; u < V; ++u) {
        offsets[u + 1] = offsets[u] + out_deg[u];
    }
    std::vector<int> out_neighbors(E);
    std::vector<int> cursor = offsets;
    for (int i = 0; i < E; ++i) {
        int u = all_oriented[2 * i];
        int v = all_oriented[2 * i + 1];
        out_neighbors[cursor[u]++] = v;
    }
    for (int u = 0; u < V; ++u) {
        if (offsets[u + 1] - offsets[u] > 1) {
            std::sort(out_neighbors.begin() + offsets[u],
                      out_neighbors.begin() + offsets[u + 1]);
        }
    }

    // Intersect out_adj[u] and out_adj[v] ONLY for rank's disjoint oriented edges
    int64_t local_triangles = 0;
    for (int idx = 0; idx < local_E; ++idx) {
        int u = local_oriented[2 * idx];
        int v = local_oriented[2 * idx + 1];
        int i = offsets[u], i_end = offsets[u + 1];
        int j = offsets[v], j_end = offsets[v + 1];
        while (i < i_end && j < j_end) {
            int nu = out_neighbors[i];
            int nv = out_neighbors[j];
            if (nu == nv) {
                ++local_triangles;
                ++i;
                ++j;
            } else if (nu < nv) {
                ++i;
            } else {
                ++j;
            }
        }
    }
    t_comp += (MPI_Wtime() - tcomp0);

    // Step 5: Global sum reduction
    tc0 = MPI_Wtime();
    int64_t global_triangles = 0;
    MPI_Reduce(&local_triangles, &global_triangles, 1, MPI_INT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    t_comm += (MPI_Wtime() - tc0);

    double t_total = MPI_Wtime() - t_total_0;
    double max_total = 0.0, max_comp = 0.0, max_comm = 0.0;
    MPI_Reduce(&t_total, &max_total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comp, &max_comp, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comm, &max_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        if (print_out) {
            std::cout << global_triangles << '\n';
        }
        if (bench_mode) {
            double comm_pct = (max_total > 0.0) ? (100.0 * max_comm / max_total) : 0.0;
            std::cout << std::fixed << std::setprecision(6)
                      << "{\"algo\":\"triangle_mpi\",\"V\":" << V
                      << ",\"E\":" << E
                      << ",\"procs\":" << size
                      << ",\"triangles\":" << global_triangles
                      << ",\"total_s\":" << max_total
                      << ",\"compute_s\":" << max_comp
                      << ",\"comm_s\":" << max_comm
                      << ",\"comm_pct\":" << std::setprecision(2) << comm_pct << "}\n";
        }
    }

    MPI_Finalize();
    return 0;
}
