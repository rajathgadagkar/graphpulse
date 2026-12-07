#include "../common/graph_io.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    bool gen_mode = false, bench_mode = false, print_out = true;
    int V = 0, E = 0;
    uint64_t seed = 42;
    std::string input_file;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--gen" && i + 2 < argc) {
            gen_mode = true;
            V = std::stoi(argv[++i]);
            E = std::stoi(argv[++i]);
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

    graphpulse::WeightedDirectedGraph g;
    if (gen_mode) {
        g = graphpulse::generate_weighted_directed(V, E, seed, true);
    } else if (!input_file.empty()) {
        g = graphpulse::read_weighted_directed_file(input_file);
    } else {
        g = graphpulse::read_weighted_directed(std::cin);
    }

    const int N = g.V;
    std::vector<int64_t> dist(static_cast<size_t>(N) * N, graphpulse::FW_INF);
    for (int i = 0; i < N; ++i) dist[static_cast<size_t>(i) * N + i] = 0;
    for (const auto &e : g.edges) {
        if (e.w < graphpulse::FW_INF) {
            auto &cell = dist[static_cast<size_t>(e.u) * N + e.v];
            if (e.w < cell) cell = e.w;
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < N; ++k) {
        const int64_t *row_k = &dist[static_cast<size_t>(k) * N];
        for (int i = 0; i < N; ++i) {
            int64_t *row_i = &dist[static_cast<size_t>(i) * N];
            const int64_t dik = row_i[k];
            if (dik == graphpulse::FW_INF) continue;
            for (int j = 0; j < N; ++j) {
                const int64_t dkj = row_k[j];
                if (dkj == graphpulse::FW_INF) continue;
                const int64_t cand = dik + dkj;
                if (cand < row_i[j]) row_i[j] = cand;
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (print_out) {
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                if (j > 0) std::cout << ' ';
                std::cout << dist[static_cast<size_t>(i) * N + j];
            }
            std::cout << '\n';
        }
    }
    if (bench_mode) {
        uint64_t csum = graphpulse::fnv1a_hash(dist);
        std::cout << std::fixed << std::setprecision(6)
                  << "{\"algo\":\"floyd_warshall_seq\",\"N\":" << N
                  << ",\"E\":" << g.edges.size()
                  << ",\"procs\":1,\"total_s\":" << elapsed
                  << ",\"compute_s\":" << elapsed
                  << ",\"comm_s\":0.000000,\"comm_pct\":0.00"
                  << ",\"checksum\":\"" << std::hex << csum << std::dec << "\"}\n";
    }
    return 0;
}
