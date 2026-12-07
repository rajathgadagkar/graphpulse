#include "../common/graph_io.hpp"

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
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
        g = graphpulse::generate_weighted_directed(V, E, seed, false);
    } else if (!input_file.empty()) {
        g = graphpulse::read_weighted_directed_file(input_file);
    } else {
        g = graphpulse::read_weighted_directed(std::cin);
    }

    std::vector<std::vector<std::pair<int, int64_t>>> adj(g.V);
    for (const auto &e : g.edges) {
        adj[e.u].push_back({e.v, e.w});
    }

    auto t0 = std::chrono::steady_clock::now();
    constexpr int64_t INF = std::numeric_limits<int64_t>::max() / 4;
    std::vector<int64_t> dist(g.V, INF);
    dist[0] = 0;
    using State = std::pair<int64_t, int>;
    std::priority_queue<State, std::vector<State>, std::greater<State>> pq;
    pq.push({0, 0});

    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();
        if (d > dist[u]) continue;
        for (const auto &[v, w] : adj[u]) {
            if (d + w < dist[v]) {
                dist[v] = d + w;
                pq.push({dist[v], v});
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (print_out) {
        for (int u = 0; u < g.V; ++u) {
            std::cout << u << ' ';
            if (dist[u] >= INF) std::cout << "INF\n";
            else std::cout << dist[u] << '\n';
        }
    }
    if (bench_mode) {
        std::vector<int64_t> norm(g.V);
        for (int i = 0; i < g.V; ++i) norm[i] = (dist[i] >= INF) ? -1 : dist[i];
        uint64_t csum = graphpulse::fnv1a_hash(norm);
        std::cout << std::fixed << std::setprecision(6)
                  << "{\"algo\":\"sssp_seq\",\"V\":" << g.V
                  << ",\"E\":" << g.edges.size()
                  << ",\"procs\":1,\"total_s\":" << elapsed
                  << ",\"checksum\":\"" << std::hex << csum << std::dec << "\"}\n";
    }
    return 0;
}
