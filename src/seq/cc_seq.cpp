#include "../common/graph_io.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

struct DSU {
    std::vector<int> parent;
    explicit DSU(int n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
    int find(int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    void unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a != b) {
            if (a < b) parent[b] = a;
            else parent[a] = b;
        }
    }
};

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    bool gen_mode = false, bench_mode = false, print_out = true;
    int V = 0, E = 0, comps = 10;
    uint64_t seed = 42;
    std::string input_file;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--gen" && i + 2 < argc) {
            gen_mode = true;
            V = std::stoi(argv[++i]);
            E = std::stoi(argv[++i]);
            print_out = false;
        } else if (arg == "--components" && i + 1 < argc) {
            comps = std::stoi(argv[++i]);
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

    graphpulse::AdjListGraph g;
    if (gen_mode) {
        g = graphpulse::generate_adj_list_graph(V, E, comps, seed);
    } else if (!input_file.empty()) {
        g = graphpulse::read_adj_list_file(input_file);
    } else {
        g = graphpulse::read_adj_list(std::cin);
    }

    auto t0 = std::chrono::steady_clock::now();
    DSU dsu(g.V);
    for (int u = 0; u < g.V; ++u) {
        for (int idx = g.offsets[u]; idx < g.offsets[u + 1]; ++idx) {
            dsu.unite(u, g.neighbors[idx]);
        }
    }
    std::vector<int> comp(g.V);
    for (int u = 0; u < g.V; ++u) comp[u] = dsu.find(u);
    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (print_out) {
        for (int u = 0; u < g.V; ++u) {
            std::cout << u << ' ' << comp[u] << '\n';
        }
    }
    if (bench_mode) {
        uint64_t csum = graphpulse::fnv1a_hash(comp);
        std::cout << std::fixed << std::setprecision(6)
                  << "{\"algo\":\"cc_seq\",\"V\":" << g.V
                  << ",\"E\":" << (g.neighbors.size() / 2)
                  << ",\"procs\":1,\"total_s\":" << elapsed
                  << ",\"compute_s\":" << elapsed
                  << ",\"comm_s\":0.000000,\"comm_pct\":0.00"
                  << ",\"checksum\":\"" << std::hex << csum << std::dec << "\"}\n";
    }
    return 0;
}
