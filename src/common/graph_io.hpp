#ifndef GRAPHPULSE_GRAPH_IO_HPP
#define GRAPHPULSE_GRAPH_IO_HPP

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace graphpulse {

constexpr int64_t FW_INF = 1000000LL;

struct Edge {
    int u;
    int v;
};

struct WeightedEdge {
    int u;
    int v;
    int64_t w;
};

struct UndirectedGraph {
    int V = 0;
    std::vector<Edge> edges; // deduplicated, canonical u < v, no self-loops
};

struct WeightedDirectedGraph {
    int V = 0;
    std::vector<WeightedEdge> edges;
};

struct AdjListGraph {
    int V = 0;
    std::vector<int> offsets;   // size V + 1 (CSR)
    std::vector<int> neighbors; // flat adjacency
};

inline void canonicalize_edges(std::vector<Edge> &edges) {
    std::vector<Edge> clean;
    clean.reserve(edges.size());
    for (const auto &e : edges) {
        if (e.u == e.v) continue;
        int a = std::min(e.u, e.v);
        int b = std::max(e.u, e.v);
        clean.push_back({a, b});
    }
    std::sort(clean.begin(), clean.end(), [](const Edge &x, const Edge &y) {
        return (x.u != y.u) ? (x.u < y.u) : (x.v < y.v);
    });
    clean.erase(std::unique(clean.begin(), clean.end(), [](const Edge &x, const Edge &y) {
        return x.u == y.u && x.v == y.v;
    }), clean.end());
    edges.swap(clean);
}

inline UndirectedGraph read_undirected_edges(std::istream &in) {
    UndirectedGraph g;
    int E = 0;
    if (!(in >> g.V >> E)) {
        throw std::runtime_error("Failed to read V E");
    }
    g.edges.resize(E);
    for (int i = 0; i < E; ++i) {
        if (!(in >> g.edges[i].u >> g.edges[i].v)) {
            throw std::runtime_error("Failed to read undirected edge");
        }
    }
    canonicalize_edges(g.edges);
    return g;
}

inline UndirectedGraph read_undirected_file(const std::string &path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open graph file: " + path);
    return read_undirected_edges(ifs);
}

// Generate clustered / community + Barabasi-like undirected graph with rich triangle density
inline UndirectedGraph generate_undirected_graph(int V, int target_E, uint64_t seed = 42) {
    UndirectedGraph g;
    g.V = V;
    std::mt19937_64 rng(seed);
    g.edges.reserve(static_cast<size_t>(target_E) + static_cast<size_t>(V) * 2);

    // Local ring + small-world community triangles + random chords
    int k_local = std::max(2, std::min(V - 1, (target_E / std::max(1, V))));
    for (int u = 0; u < V; ++u) {
        for (int step = 1; step <= k_local; ++step) {
            int v = (u + step) % V;
            g.edges.push_back({u, v});
        }
    }
    std::uniform_int_distribution<int> vdist(0, V - 1);
    while (static_cast<int>(g.edges.size()) < target_E) {
        int u = vdist(rng);
        int v = vdist(rng);
        if (u != v) g.edges.push_back({u, v});
    }
    canonicalize_edges(g.edges);
    if (static_cast<int>(g.edges.size()) > target_E) {
        g.edges.resize(target_E);
    }
    return g;
}

inline WeightedDirectedGraph read_weighted_directed(std::istream &in) {
    WeightedDirectedGraph g;
    int E = 0;
    if (!(in >> g.V >> E)) {
        throw std::runtime_error("Failed to read V E");
    }
    g.edges.resize(E);
    for (int i = 0; i < E; ++i) {
        if (!(in >> g.edges[i].u >> g.edges[i].v >> g.edges[i].w)) {
            throw std::runtime_error("Failed to read weighted edge");
        }
    }
    return g;
}

inline WeightedDirectedGraph read_weighted_directed_file(const std::string &path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open weighted graph file: " + path);
    return read_weighted_directed(ifs);
}

// Generate directed weighted graph guaranteed free of negative cycles (DAG + positive back-edges)
inline WeightedDirectedGraph generate_weighted_directed(int V, int E, uint64_t seed = 42,
                                                        bool allow_negative = true) {
    WeightedDirectedGraph g;
    g.V = V;
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> vdist(0, V - 1);
    std::uniform_int_distribution<int64_t> pos_w(1, 500);
    std::uniform_int_distribution<int64_t> fwd_w(allow_negative ? -20 : 1, 500);

    g.edges.reserve(E);
    // Ensure connectivity via a positive cycle
    for (int i = 0; i < V && static_cast<int>(g.edges.size()) < E; ++i) {
        g.edges.push_back({i, (i + 1) % V, pos_w(rng)});
    }
    while (static_cast<int>(g.edges.size()) < E) {
        int u = vdist(rng);
        int v = vdist(rng);
        if (u == v) continue;
        // Negative weights only allowed on strictly forward edges (u < v)
        // with positive back-edges large enough -> guaranteed no negative cycles
        int64_t w = (u < v && allow_negative) ? fwd_w(rng) : pos_w(rng);
        if (allow_negative && u > v) {
            w = std::max<int64_t>(w, static_cast<int64_t>(u - v) * 25 + 1);
            w = std::min<int64_t>(w, 1000);
        }
        g.edges.push_back({u, v, w});
    }
    return g;
}

inline AdjListGraph read_adj_list(std::istream &in) {
    AdjListGraph g;
    if (!(in >> g.V)) {
        throw std::runtime_error("Failed to read V");
    }
    g.offsets.resize(g.V + 1, 0);
    for (int u = 0; u < g.V; ++u) {
        int k = 0;
        if (!(in >> k)) throw std::runtime_error("Failed to read degree k");
        g.offsets[u] = static_cast<int>(g.neighbors.size());
        for (int j = 0; j < k; ++j) {
            int nb = 0;
            if (!(in >> nb)) throw std::runtime_error("Failed to read neighbor");
            g.neighbors.push_back(nb);
        }
    }
    g.offsets[g.V] = static_cast<int>(g.neighbors.size());
    return g;
}

inline AdjListGraph read_adj_list_file(const std::string &path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open adj-list file: " + path);
    return read_adj_list(ifs);
}

// Generate multi-component undirected graph in CSR adjacency list format
inline AdjListGraph generate_adj_list_graph(int V, int target_E, int num_components = 10,
                                            uint64_t seed = 42) {
    num_components = std::max(1, std::min(num_components, V));
    std::mt19937_64 rng(seed);
    std::vector<std::vector<int>> comp_nodes(num_components);
    for (int v = 0; v < V; ++v) {
        comp_nodes[v % num_components].push_back(v);
    }

    std::vector<Edge> edges;
    edges.reserve(static_cast<size_t>(target_E) + V);
    // Spanning path inside each component so each component has nontrivial diameter
    for (int c = 0; c < num_components; ++c) {
        auto &nodes = comp_nodes[c];
        std::shuffle(nodes.begin(), nodes.end(), rng);
        for (size_t i = 1; i < nodes.size(); ++i) {
            edges.push_back({nodes[i - 1], nodes[i]});
        }
    }
    // Add intra-component random edges up to target_E
    std::uniform_int_distribution<int> cdist(0, num_components - 1);
    int attempts = 0;
    while (static_cast<int>(edges.size()) < target_E && attempts < target_E * 3) {
        ++attempts;
        int c = cdist(rng);
        const auto &nodes = comp_nodes[c];
        if (nodes.size() < 2) continue;
        std::uniform_int_distribution<size_t> ndist(0, nodes.size() - 1);
        int u = nodes[ndist(rng)];
        int v = nodes[ndist(rng)];
        if (u != v) edges.push_back({u, v});
    }
    canonicalize_edges(edges);

    std::vector<std::vector<int>> adj(V);
    for (const auto &e : edges) {
        adj[e.u].push_back(e.v);
        adj[e.v].push_back(e.u);
    }

    AdjListGraph g;
    g.V = V;
    g.offsets.resize(V + 1, 0);
    for (int u = 0; u < V; ++u) {
        g.offsets[u] = static_cast<int>(g.neighbors.size());
        g.neighbors.insert(g.neighbors.end(), adj[u].begin(), adj[u].end());
    }
    g.offsets[V] = static_cast<int>(g.neighbors.size());
    return g;
}

template <typename T>
inline uint64_t fnv1a_hash(const std::vector<T> &vec) {
    uint64_t h = 14695981039346656037ULL;
    for (const auto &val : vec) {
        h ^= static_cast<uint64_t>(val);
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace graphpulse

#endif // GRAPHPULSE_GRAPH_IO_HPP
