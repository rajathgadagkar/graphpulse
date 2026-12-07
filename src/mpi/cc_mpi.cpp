#include "../common/graph_io.hpp"

#include <mpi.h>
#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

/**
 * Distributed Connected Components — MPI Shiloach-Vishkin Hook & Pointer-Jumping
 *
 * Partitioning:
 *   - Vertices [0, V) and their CSR adjacency lists are partitioned across P MPI ranks.
 *   - Each rank only stores and traverses the adjacency lists of its owned vertex slice.
 * Algorithm:
 *   - Maintains component ID array comp[0..V-1] initialized to comp[v] = v.
 *   - In each superstep (converges in O(log V) rounds even on worst-case chain graphs):
 *       1. Local Hooking: for every owned vertex u and neighbor v, hook the larger
 *          component root to the smaller component root (preserving min-ID invariant).
 *       2. Global Sync: MPI_Allreduce(MPI_MIN) merges hooks discovered across all ranks.
 *       3. Pointer Jumping: full path compression comp[v] = comp[comp[v]] until flat.
 *       4. Termination: stop when zero vertices change component ID.
 * Output:
 *   - V lines of "vertex_id component_id" sorted ascending by vertex_id, where
 *     component_id is guaranteed to be the minimum vertex ID in the component.
 */
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    bool gen_mode = false, bench_mode = false, print_out = true;
    int V = 0, E_gen = 0, num_comps = 10;
    uint64_t seed = 42;
    std::string input_file;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--gen" && i + 2 < argc) {
            gen_mode = true;
            V = std::stoi(argv[++i]);
            E_gen = std::stoi(argv[++i]);
            print_out = false;
        } else if (arg == "--components" && i + 1 < argc) {
            num_comps = std::stoi(argv[++i]);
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

    graphpulse::AdjListGraph global_g;
    int meta[2] = {0, 0}; // V, total directed adj entries
    if (rank == 0) {
        if (gen_mode) {
            global_g = graphpulse::generate_adj_list_graph(V, E_gen, num_comps, seed);
        } else if (!input_file.empty()) {
            global_g = graphpulse::read_adj_list_file(input_file);
        } else {
            global_g = graphpulse::read_adj_list(std::cin);
        }
        meta[0] = global_g.V;
        meta[1] = static_cast<int>(global_g.neighbors.size());
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_total_0 = MPI_Wtime();
    double t_comm = 0.0, t_comp = 0.0;

    double tc0 = MPI_Wtime();
    MPI_Bcast(meta, 2, MPI_INT, 0, MPI_COMM_WORLD);
    V = meta[0];
    const int total_adj = meta[1];

    // Partition vertices [0..V) across ranks
    std::vector<int> v_counts(size), v_starts(size);
    int base = V / size;
    int rem = V % size;
    int off = 0;
    for (int r = 0; r < size; ++r) {
        v_counts[r] = base + (r < rem ? 1 : 0);
        v_starts[r] = off;
        off += v_counts[r];
    }

    // Scatter local vertex degrees and CSR neighbor slices
    std::vector<int> deg_all;
    std::vector<int> adj_counts(size, 0), adj_displs(size, 0);
    if (rank == 0) {
        deg_all.resize(V);
        for (int u = 0; u < V; ++u) {
            deg_all[u] = global_g.offsets[u + 1] - global_g.offsets[u];
        }
        for (int r = 0; r < size; ++r) {
            int s = v_starts[r];
            int e = s + v_counts[r];
            adj_displs[r] = global_g.offsets[s];
            adj_counts[r] = global_g.offsets[e] - global_g.offsets[s];
        }
    }

    const int local_V = v_counts[rank];
    const int v_start = v_starts[rank];
    std::vector<int> local_deg(local_V);
    MPI_Scatterv(rank == 0 ? deg_all.data() : nullptr,
                 v_counts.data(), v_starts.data(), MPI_INT,
                 local_deg.data(), local_V, MPI_INT,
                 0, MPI_COMM_WORLD);

    int local_adj_cnt = 0;
    MPI_Scatter(rank == 0 ? adj_counts.data() : nullptr, 1, MPI_INT,
                &local_adj_cnt, 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<int> local_neighbors(local_adj_cnt);
    MPI_Scatterv(rank == 0 ? global_g.neighbors.data() : nullptr,
                 adj_counts.data(), adj_displs.data(), MPI_INT,
                 local_neighbors.data(), local_adj_cnt, MPI_INT,
                 0, MPI_COMM_WORLD);
    t_comm += (MPI_Wtime() - tc0);

    // Build local CSR offsets
    double tcomp0 = MPI_Wtime();
    std::vector<int> local_offsets(local_V + 1, 0);
    for (int i = 0; i < local_V; ++i) {
        local_offsets[i + 1] = local_offsets[i] + local_deg[i];
    }

    std::vector<int> comp(V);
    std::iota(comp.begin(), comp.end(), 0);
    std::vector<int> next_comp(V);
    t_comp += (MPI_Wtime() - tcomp0);

    // Superstep loop: Shiloach-Vishkin Hooking + MPI_Allreduce(MPI_MIN) + Pointer Jumping
    int rounds = 0;
    while (true) {
        ++rounds;
        tcomp0 = MPI_Wtime();
        next_comp = comp;
        int local_changed = 0;

        for (int li = 0; li < local_V; ++li) {
            int u = v_start + li;
            for (int eidx = local_offsets[li]; eidx < local_offsets[li + 1]; ++eidx) {
                int v = local_neighbors[eidx];
                int ru = next_comp[u];
                int rv = next_comp[v];
                if (ru != rv) {
                    int lo = (ru < rv) ? ru : rv;
                    int hi = (ru < rv) ? rv : ru;
                    if (lo < next_comp[hi]) {
                        next_comp[hi] = lo;
                        local_changed = 1;
                    }
                }
            }
        }
        t_comp += (MPI_Wtime() - tcomp0);

        tc0 = MPI_Wtime();
        int global_changed = 0;
        MPI_Allreduce(&local_changed, &global_changed, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if (!global_changed) {
            t_comm += (MPI_Wtime() - tc0);
            break;
        }
        MPI_Allreduce(next_comp.data(), comp.data(), V, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        t_comm += (MPI_Wtime() - tc0);

        // Pointer jumping (full flattening of component forest)
        tcomp0 = MPI_Wtime();
        bool jumping = true;
        while (jumping) {
            jumping = false;
            for (int v = 0; v < V; ++v) {
                int p = comp[v];
                int gp = comp[p];
                if (gp < p) {
                    comp[v] = gp;
                    jumping = true;
                }
            }
        }
        t_comp += (MPI_Wtime() - tcomp0);
    }

    double t_total = MPI_Wtime() - t_total_0;
    double max_total = 0.0, max_comp = 0.0, max_comm = 0.0;
    MPI_Reduce(&t_total, &max_total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comp, &max_comp, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comm, &max_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        if (print_out) {
            for (int u = 0; u < V; ++u) {
                std::cout << u << ' ' << comp[u] << '\n';
            }
        }
        if (bench_mode) {
            double comm_pct = (max_total > 0.0) ? (100.0 * max_comm / max_total) : 0.0;
            uint64_t csum = graphpulse::fnv1a_hash(comp);
            std::cout << std::fixed << std::setprecision(6)
                      << "{\"algo\":\"cc_mpi\",\"V\":" << V
                      << ",\"E\":" << (total_adj / 2)
                      << ",\"procs\":" << size
                      << ",\"rounds\":" << rounds
                      << ",\"total_s\":" << max_total
                      << ",\"compute_s\":" << max_comp
                      << ",\"comm_s\":" << max_comm
                      << ",\"comm_pct\":" << std::setprecision(2) << comm_pct
                      << ",\"checksum\":\"" << std::hex << csum << std::dec << "\"}\n";
        }
    }

    MPI_Finalize();
    return 0;
}
