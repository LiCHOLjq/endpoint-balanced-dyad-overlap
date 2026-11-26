// Mark individually unavoidable dyad splits in exactly balanced two-fold data.
// Input: L R M followed by M unique ordered dyads "sender recipient weight".
// IDs are zero-based within their role. Output: M binary lines in input order.
// With --minority, output the exact minimum of min(x, w-x) for each dyad.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <string_view>
#include <vector>

using Weight = std::int64_t;

struct Edge {
    int u, v;
    Weight w;
};

class Components {
    std::vector<int> parent, size;
    int find(int u) {
        while (parent[u] != u) {
            parent[u] = parent[parent[u]];
            u = parent[u];
        }
        return u;
    }
public:
    explicit Components(int n) : parent(n), size(n, 1) {
        std::iota(parent.begin(), parent.end(), 0);
    }
    bool join(int u, int v) {
        u = find(u);
        v = find(v);
        if (u == v) return false;
        if (size[u] < size[v]) std::swap(u, v);
        parent[v] = u;
        size[u] += size[v];
        return true;
    }
};

class ThresholdFlow {
    const std::vector<Edge>& edges;
    std::vector<std::vector<int>> adjacency;
    std::vector<int> dest, level, queue, touched, path;
    std::vector<size_t> cursor;
    std::vector<Weight> residual;

    bool build_levels(int s, int t) {
        for (int u : queue) level[u] = -1;
        queue.clear();
        queue.push_back(s);
        level[s] = 0;
        cursor[s] = 0;
        for (size_t j = 0; j < queue.size(); ++j) {
            int u = queue[j];
            for (int a : adjacency[u]) {
                int v = dest[a];
                if (residual[a] == 0 || level[v] >= 0) continue;
                level[v] = level[u] + 1;
                cursor[v] = 0;
                queue.push_back(v);
                if (v == t) return true;
            }
        }
        return false;
    }

    Weight augment(int s, int t, Weight limit) {
        path.clear();
        int u = s;
        while (u != t) {
            auto& i = cursor[u];
            const auto& adj = adjacency[u];
            while (i < adj.size()) {
                int a = adj[i];
                if (residual[a] > 0 && level[dest[a]] == level[u] + 1) break;
                ++i;
            }
            if (i == adj.size()) {
                level[u] = -1;
                if (path.empty()) return 0;
                u = dest[path.back() ^ 1];
                path.pop_back();
                ++cursor[u];
            } else {
                int a = adj[i];
                path.push_back(a);
                u = dest[a];
            }
        }
        for (int a : path) limit = std::min(limit, residual[a]);
        for (int a : path) {
            if (residual[a] == edges[a/2].w) touched.push_back(a/2);
            residual[a] -= limit;
            residual[a ^ 1] += limit;
        }
        return limit;
    }
public:
    ThresholdFlow(const std::vector<Edge>& input, int n)
        : edges(input), adjacency(n), level(n, -1), cursor(n) {
        for (size_t i = 0; i < input.size(); ++i) {
            auto e = input[i];
            int a = static_cast<int>(2*i);
            dest.push_back(e.v);
            dest.push_back(e.u);
            residual.push_back(e.w);
            residual.push_back(e.w);
            adjacency[e.u].push_back(a);
            adjacency[e.v].push_back(a ^ 1);
        }
    }
    Weight bypass_capacity(int i, Weight limit) {
        const auto& e = edges[i];
        residual[2*i] = residual[2*i+1] = 0;
        touched.clear();
        touched.push_back(i);
        Weight need = limit;
        while (need && build_levels(e.u, e.v)) {
            while (need) {
                Weight sent = augment(e.u, e.v, need);
                if (sent == 0) break;
                need -= sent;
            }
        }
        for (int j : touched) residual[2*j] = residual[2*j+1] = edges[j].w;
        return limit - need;
    }
};

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    bool minority = argc == 2 && std::string_view(argv[1]) == "--minority";
    if (argc > 1 && !minority) {
        std::cerr << "Usage: forced [--minority]\n";
        return 2;
    }
    int left, right, m;
    if (!(std::cin >> left >> right >> m) || left < 0 || right < 0 || m < 0 ||
        static_cast<Weight>(left) + right + 2 > std::numeric_limits<int>::max()) {
        std::cerr << "Invalid header\n";
        return 2;
    }
    const int ds = left + right, dt = ds + 1, n = dt + 1;
    std::vector<Edge> edges;
    std::vector<Weight> degree(n, 0);
    Weight total = 0;
    auto add = [&](int u, int v, Weight w) {
        edges.push_back({u,v,w});
        degree[u] += w;
        degree[v] += w;
    };
    for (int i = 0; i < m; ++i) {
        int s, r;
        Weight w;
        if (!(std::cin >> s >> r >> w) || s < 0 || s >= left || r < 0 ||
            r >= right || w <= 0 || w > std::numeric_limits<Weight>::max()/2 - total) {
            std::cerr << "Invalid dyad or total weight exceeds supported range\n";
            return 2;
        }
        total += w;
        add(s, left+r, w);
    }
    for (int v = 0; v < ds; ++v)
        if (degree[v] % 2) add(v, v < left ? ds : dt, 1);
    if (total % 2) add(ds, dt, 1);
    if (edges.size() > static_cast<size_t>(std::numeric_limits<int>::max()/2)) {
        std::cerr << "Too many augmented edges\n";
        return 2;
    }
    std::vector<int> order(edges.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
        [&](int a, int b) { return edges[a].w > edges[b].w; });
    Components components(n);
    std::vector<char> path_witness(edges.size(), 0);
    for (int i : order) {
        // A path in the already-built forest has bottleneck >= w_i.
        const auto& e = edges[i];
        path_witness[i] = !components.join(e.u, e.v);
    }
    ThresholdFlow flow(edges, n);
    for (int i = 0; i < m; ++i) {
        const auto& e = edges[i];
        Weight label = 0;
        if (e.w > 1 && !path_witness[i]) {
            const Weight room = std::min(degree[e.u], degree[e.v]) - e.w;
            if (room < e.w && !minority) {
                label = 1;
            } else {
                // Every separating cut in the augmented graph has even capacity,
                // so w and the cut without this dyad have the same parity.
                Weight bypass = flow.bypass_capacity(i, std::min(room, e.w));
                if ((e.w - bypass) % 2 != 0) {
                    std::cerr << "Unexpected parity in minimum cut\n";
                    return 1;
                }
                label = minority ? (e.w - bypass)/2 : (bypass < e.w);
            }
        }
        std::cout << label << '\n';
    }
}
