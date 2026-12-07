#include "../common/graph_io.hpp"

#include <mpi.h>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

/**
 * All-Pairs Shortest Path — MPI Row-Partitioned Floyd-Warshall Algorithm
 *
 * Partitioning:
 *   - Rows of the N x N distance matrix are partitioned across P MPI ranks via MPI_Scatterv.
 *   - Handles arbitrary N (divisible or not divisible by P, including N < P).
 * Computation:
 *   - Over N iterations k = 0..N-1:
 *       * The rank owning row k broadcasts row k to all ranks via MPI_Bcast.
 *       * Each rank relaxes all entries in its local row block, guarding against INF overflow.
 * Collection:
 *   - Root gathers all updated rows via MPI_Gatherv.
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

    int meta[2] = {0, 0}; // N, E
    std::vector<int64_t> global_dist;
    if (rank == 0) {
        graphpulse::WeightedDirectedGraph g;
        if (gen_mode) {
            g = graphpulse::generate_weighted_directed(V, E_gen, seed, true);
        } else if (!input_file.empty()) {
            g = graphpulse::read_weighted_directed_file(input_file);
        } else {
            g = graphpulse::read_weighted_directed(std::cin);
        }
        meta[0] = g.V;
        meta[1] = static_cast<int>(g.edges.size());
        global_dist.assign(static_cast<size_t>(g.V) * g.V, graphpulse::FW_INF);
        for (int i = 0; i < g.V; ++i) global_dist[static_cast<size_t>(i) * g.V + i] = 0;
        for (const auto &e : g.edges) {
            if (e.w < graphpulse::FW_INF) {
                auto &cell = global_dist[static_cast<size_t>(e.u) * g.V + e.v];
                if (e.w < cell) cell = e.w;
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_total_0 = MPI_Wtime();
    double t_comm = 0.0, t_comp = 0.0;

    double tc0 = MPI_Wtime();
    MPI_Bcast(meta, 2, MPI_INT, 0, MPI_COMM_WORLD);
    const int N = meta[0];
    const int E = meta[1];

    // Row partition across ranks
    std::vector<int> row_counts(size), row_starts(size);
    std::vector<int> send_counts(size), send_displs(size);
    std::vector<int> row_owner(N);
    int base = N / size;
    int rem = N % size;
    int off = 0;
    for (int r = 0; r < size; ++r) {
        row_counts[r] = base + (r < rem ? 1 : 0);
        row_starts[r] = off;
        send_counts[r] = row_counts[r] * N;
        send_displs[r] = off * N;
        for (int row = off; row < off + row_counts[r]; ++row) {
            row_owner[row] = r;
        }
        off += row_counts[r];
    }

    const int local_rows = row_counts[rank];
    std::vector<int64_t> local_dist(static_cast<size_t>(local_rows) * N);
    MPI_Scatterv(rank == 0 ? global_dist.data() : nullptr,
                 send_counts.data(), send_displs.data(), MPI_INT64_T,
                 local_dist.data(), send_counts[rank], MPI_INT64_T,
                 0, MPI_COMM_WORLD);
    t_comm += (MPI_Wtime() - tc0);

    std::vector<int64_t> pivot_row(N);

    // Main Floyd-Warshall k-loop
    for (int k = 0; k < N; ++k) {
        const int owner = row_owner[k];
        if (rank == owner) {
            const int local_k = k - row_starts[rank];
            const int64_t *src = &local_dist[static_cast<size_t>(local_k) * N];
            std::copy(src, src + N, pivot_row.begin());
        }

        tc0 = MPI_Wtime();
        MPI_Bcast(pivot_row.data(), N, MPI_INT64_T, owner, MPI_COMM_WORLD);
        t_comm += (MPI_Wtime() - tc0);

        double tcomp0 = MPI_Wtime();
        for (int i = 0; i < local_rows; ++i) {
            int64_t *row_i = &local_dist[static_cast<size_t>(i) * N];
            const int64_t dik = row_i[k];
            if (dik == graphpulse::FW_INF) continue;
            for (int j = 0; j < N; ++j) {
                const int64_t dkj = pivot_row[j];
                if (dkj == graphpulse::FW_INF) continue;
                const int64_t cand = dik + dkj;
                if (cand < row_i[j]) row_i[j] = cand;
            }
        }
        t_comp += (MPI_Wtime() - tcomp0);
    }

    tc0 = MPI_Wtime();
    MPI_Gatherv(local_dist.data(), send_counts[rank], MPI_INT64_T,
                rank == 0 ? global_dist.data() : nullptr,
                send_counts.data(), send_displs.data(), MPI_INT64_T,
                0, MPI_COMM_WORLD);
    t_comm += (MPI_Wtime() - tc0);

    double t_total = MPI_Wtime() - t_total_0;
    double max_total = 0.0, max_comp = 0.0, max_comm = 0.0;
    MPI_Reduce(&t_total, &max_total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comp, &max_comp, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comm, &max_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        if (print_out) {
            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < N; ++j) {
                    if (j > 0) std::cout << ' ';
                    std::cout << global_dist[static_cast<size_t>(i) * N + j];
                }
                std::cout << '\n';
            }
        }
        if (bench_mode) {
            double comm_pct = (max_total > 0.0) ? (100.0 * max_comm / max_total) : 0.0;
            uint64_t csum = graphpulse::fnv1a_hash(global_dist);
            std::cout << std::fixed << std::setprecision(6)
                      << "{\"algo\":\"floyd_warshall_mpi\",\"N\":" << N
                      << ",\"E\":" << E
                      << ",\"procs\":" << size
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
