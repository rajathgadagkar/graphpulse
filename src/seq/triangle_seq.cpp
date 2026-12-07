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

    graphpulse::UndirectedGraph g;
    if (gen_mode) {
        g = graphpulse::generate_undirected_graph(V, E, seed);
    } else if (!input_file.empty()) {
        g = graphpulse::read_undirected_file(input_file);
    } else {
        g = graphpulse::read_undirected_edges(std::cin);
    }

    auto t0 = std::chrono::steady_clock::now();

    std::vector<int> deg(g.V, 0);
    for (const auto &e : g.edges) {
        ++deg[e.u];
        ++deg[e.v];
    }

    // Orient edges from lower (deg, id) to higher (deg, id) -> DAG with unique triangle encoding
    std::vector<std::vector<int>> out_adj(g.V);
    std::vector<graphpulse::Edge> oriented;
    oriented.reserve(g.edges.size());
    for (const auto &e : g.edges) {
        bool u_before_v = (deg[e.u] < deg[e.v]) || (deg[e.u] == deg[e.v] && e.u < e.v);
        int src = u_before_v ? e.u : e.v;
        int dst = u_before_v ? e.v : e.u;
        out_adj[src].push_back(dst);
        oriented.push_back({src, dst});
    }
    for (int u = 0; u < g.V; ++u) {
        std::sort(out_adj[u].begin(), out_adj[u].end());
    }

    int64_t triangles = 0;
    for (const auto &e : oriented) {
        const auto &au = out_adj[e.u];
        const auto &av = out_adj[e.v];
        size_t i = 0, j = 0;
        while (i < au.size() && j < av.size()) {
            if (au[i] == av[j]) {
                ++triangles;
                ++i;
                ++j;
            } else if (au[i] < av[j]) {
                ++i;
            } else {
                ++j;
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (print_out) {
        std::cout << triangles << '\n';
    }
    if (bench_mode) {
        std::cout << std::fixed << std::setprecision(6)
                  << "{\"algo\":\"triangle_seq\",\"V\":" << g.V
                  << ",\"E\":" << g.edges.size()
                  << ",\"procs\":1,\"triangles\":" << triangles
                  << ",\"total_s\":" << elapsed
                  << ",\"compute_s\":" << elapsed
                  << ",\"comm_s\":0.000000,\"comm_pct\":0.00}\n";
    }
    return 0;
}
