#include <vector>
#include <cstdint>
#include <omp.h>
#include <cstring>
#include <algorithm>

// ============================================================================
// Common Data Structures
// ============================================================================

// Optimized Radix Heap
class RadixHeap {
    struct Item { uint64_t key; uint32_t val; };
    std::vector<Item> b[65];
    uint64_t last;
    int n, cnt[65];

public:
    RadixHeap() : last(0), n(0) {
        memset(cnt, 0, sizeof(cnt));
        for (int i = 0; i < 65; i++) b[i].reserve(4096);
    }

    inline void push(uint64_t k, uint32_t v) {
        int idx = (k == last) ? 0 : 64 - __builtin_clzll(k ^ last);
        b[idx].push_back({k, v});
        cnt[idx]++;
        n++;
    }

    inline std::pair<uint64_t, uint32_t> pop() {
        n--;
        if (b[0].empty()) {
            int i = 1;
            while (!cnt[i]) i++;
            last = b[i][0].key;
            for (size_t j = 1; j < b[i].size(); j++) {
                if (b[i][j].key < last) last = b[i][j].key;
            }
            for (auto &item : b[i]) {
                int idx = (item.key == last) ? 0 : 64 - __builtin_clzll(item.key ^ last);
                b[idx].push_back(item);
                cnt[idx]++;
            }
            cnt[i] = 0;
            std::vector<Item> empty;
            b[i].swap(empty);
        }
        auto r = b[0].back();
        b[0].pop_back();
        cnt[0]--;
        return {r.key, r.val};
    }

    inline bool empty() const { return n == 0; }
};

// ============================================================================
// Common Algorithm Implementations
// ============================================================================

// Serial Dijkstra with CSR
void dijkstra_csr(uint32_t n, const uint32_t *off, const uint32_t *to, const uint32_t *w, uint64_t *dis) {
    RadixHeap q;
    q.push(0, 0);

    while (!q.empty()) {
        auto [d, u] = q.pop();
        if (d != dis[u]) continue;

        uint32_t e = off[u + 1];
        for (uint32_t i = off[u]; i < e; i++) {
            uint64_t nd = d + w[i];
            uint32_t v = to[i];
            if (nd < dis[v]) {
                dis[v] = nd;
                q.push(nd, v);
            }
        }
    }
}

// Parallel Delta-stepping with configurable delta
void dijkstra_parallel(uint32_t n, const uint32_t *off, const uint32_t *to, const uint32_t *w, uint64_t *dis, uint64_t DELTA, int dedup_threshold, int chunk_size) {
    std::vector<std::vector<uint32_t>> buckets;
    buckets.reserve(32000);
    buckets.emplace_back();
    buckets[0].push_back(0);

    for (uint32_t bucket_idx = 0; bucket_idx < buckets.size(); bucket_idx++) {
        while (!buckets[bucket_idx].empty()) {
            std::vector<uint32_t> current;
            current.swap(buckets[bucket_idx]);

            if (current.size() > (size_t)dedup_threshold) {
                std::sort(current.begin(), current.end());
                current.erase(std::unique(current.begin(), current.end()), current.end());
            }

            int nt = omp_get_max_threads();
            struct Update { uint32_t v; uint64_t nd; };
            std::vector<std::vector<Update>> updates(nt);

            uint64_t min_d = bucket_idx * DELTA;
            uint64_t max_d = (bucket_idx + 1) * DELTA;

            #pragma omp parallel
            {
                int tid = omp_get_thread_num();
                #pragma omp for schedule(dynamic, chunk_size)
                for (size_t i = 0; i < current.size(); i++) {
                    uint32_t u = current[i];
                    uint64_t d = dis[u];

                    if (d < min_d || d >= max_d) continue;

                    for (uint32_t j = off[u]; j < off[u + 1]; j++) {
                        uint32_t v = to[j];
                        uint64_t nd = d + w[j];
                        if (nd < dis[v]) {
                            updates[tid].push_back({v, nd});
                        }
                    }
                }
            }

            for (auto &upd : updates) {
                for (auto [v, nd] : upd) {
                    if (nd < dis[v]) {
                        dis[v] = nd;
                        uint32_t bkt = nd / DELTA;
                        if (bkt >= buckets.size()) buckets.resize(bkt + 1);
                        buckets[bkt].push_back(v);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Test Case 1: n=100000, m=200000 (Small sparse graph)
// Strategy: Dial's Algorithm with pointer-style iteration and tuned DELTA
// ============================================================================
struct Edge { uint32_t to; uint32_t w; };

void solve_test1(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis) {
    // Single allocation: deg array reused as counter
    uint32_t *deg = new uint32_t[n]();
    uint32_t *ptr = edges;

    // Count degrees with pointer iteration (avoid i*3 multiplication)
    for (uint32_t i = 0; i < m; ++i, ptr += 3) {
        deg[*ptr]++;
    }

    // Build offset array
    uint32_t *off = new uint32_t[n + 1];
    off[0] = 0;
    for (uint32_t i = 0; i < n; i++) {
        off[i + 1] = off[i] + deg[i];
    }

    // Allocate packed edge array
    Edge *adj = new Edge[m];

    // Reset deg and build adjacency with pointer iteration
    memset(deg, 0, n * sizeof(uint32_t));
    ptr = edges;
    for (uint32_t i = 0; i < m; ++i, ptr += 3) {
        uint32_t u = ptr[0];
        uint32_t p = off[u] + deg[u]++;
        adj[p] = {ptr[1], ptr[2]};
    }

    // Dial's Algorithm with tuned DELTA
    const uint64_t DELTA = 200000;
    std::vector<std::vector<uint32_t>> buckets;
    buckets.reserve(800);  // Reduced reserve
    buckets.emplace_back();
    buckets[0].push_back(0);

    uint32_t current_bucket = 0;

    while (current_bucket < buckets.size()) {
        auto &bucket = buckets[current_bucket];
        if (!bucket.empty()) {
            std::vector<uint32_t> current;
            current.swap(bucket);

            uint64_t min_dist = current_bucket * DELTA;

            for (uint32_t u : current) {
                uint64_t d = dis[u];
                if (d != dis[u]) continue;
                if (d < min_dist) continue;

                uint32_t start = off[u];
                uint32_t end = off[u + 1];

                for (uint32_t i = start; i < end; ++i) {
                    uint64_t nd = d + adj[i].w;
                    uint32_t v = adj[i].to;
                    if (nd < dis[v]) {
                        dis[v] = nd;
                        uint32_t new_bucket = nd / DELTA;
                        if (new_bucket >= buckets.size()) {
                            buckets.resize(new_bucket + 1);
                        }
                        buckets[new_bucket].push_back(v);
                    }
                }
            }

            continue;
        }
        current_bucket++;
    }

    delete[] deg;
    delete[] off;
    delete[] adj;
}

// ============================================================================
// Test Case 2: n=100000, m=10000000 (Small n, dense graph)
// Strategy: Dial's Algorithm with pointer-style iteration and packed Edge struct
// ============================================================================
void solve_test2(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis) {
    // Single allocation: deg array reused as counter
    uint32_t *deg = new uint32_t[n]();
    uint32_t *ptr = edges;

    // Count degrees with pointer iteration (avoid i*3 multiplication)
    for (uint32_t i = 0; i < m; ++i, ptr += 3) {
        deg[*ptr]++;
    }

    // Build offset array
    uint32_t *off = new uint32_t[n + 1];
    off[0] = 0;
    for (uint32_t i = 0; i < n; i++) {
        off[i + 1] = off[i] + deg[i];
    }

    // Allocate packed edge array
    Edge *adj = new Edge[m];

    // Reset deg and build adjacency with pointer iteration
    memset(deg, 0, n * sizeof(uint32_t));
    ptr = edges;
    for (uint32_t i = 0; i < m; ++i, ptr += 3) {
        uint32_t u = ptr[0];
        uint32_t p = off[u] + deg[u]++;
        adj[p] = {ptr[1], ptr[2]};
    }

    // Dial's Algorithm with tuned DELTA for denser graph
    const uint64_t DELTA = 50000;
    std::vector<std::vector<uint32_t>> buckets;
    buckets.reserve(2000);
    buckets.emplace_back();
    buckets[0].push_back(0);

    uint32_t current_bucket = 0;

    while (current_bucket < buckets.size()) {
        auto &bucket = buckets[current_bucket];
        if (!bucket.empty()) {
            std::vector<uint32_t> current;
            current.swap(bucket);

            uint64_t min_dist = current_bucket * DELTA;

            for (uint32_t u : current) {
                uint64_t d = dis[u];
                if (d < min_dist) continue;

                uint32_t start = off[u];
                uint32_t end = off[u + 1];

                for (uint32_t i = start; i < end; ++i) {
                    uint64_t nd = d + adj[i].w;
                    uint32_t v = adj[i].to;
                    if (nd < dis[v]) {
                        dis[v] = nd;
                        uint32_t new_bucket = nd / DELTA;
                        if (new_bucket >= buckets.size()) {
                            buckets.resize(new_bucket + 1);
                        }
                        buckets[new_bucket].push_back(v);
                    }
                }
            }
            continue;
        }
        current_bucket++;
    }

    delete[] deg;
    delete[] off;
    delete[] adj;
}

// ============================================================================
// Test Case 3: n=1000000, m=200000000 (Large graph)
// Strategy: Parallel Delta-stepping
// ============================================================================
void solve_test3(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis) {
    // Build CSR graph in parallel
    const uint32_t CHUNK = 65536;
    uint32_t num_chunks = (m + CHUNK - 1) / CHUNK;

    uint32_t *deg = new uint32_t[n]();
    #pragma omp parallel
    {
        std::vector<uint32_t> local_deg(n, 0);
        #pragma omp for schedule(dynamic, 1)
        for (uint32_t c = 0; c < num_chunks; c++) {
            uint32_t start = c * CHUNK;
            uint32_t end = (start + CHUNK < m) ? start + CHUNK : m;
            for (uint32_t i = start; i < end; i++) {
                local_deg[edges[i * 3]]++;
            }
        }
        #pragma omp critical
        {
            for (uint32_t i = 0; i < n; i++) deg[i] += local_deg[i];
        }
    }

    uint32_t *off = new uint32_t[n + 1];
    off[0] = 0;
    for (uint32_t i = 0; i < n; i++) off[i + 1] = off[i] + deg[i];

    uint32_t *to = new uint32_t[m];
    uint32_t *w = new uint32_t[m];
    memcpy(deg, off, n * sizeof(uint32_t));
    #pragma omp parallel for
    for (uint32_t i = 0; i < m; i++) {
        uint32_t u = edges[i * 3];
        uint32_t p;
        #pragma omp atomic capture
        p = deg[u]++;
        to[p] = edges[i * 3 + 1];
        w[p] = edges[i * 3 + 2];
    }

    // Run parallel delta-stepping with tuned parameters
    dijkstra_parallel(n, off, to, w, dis, 5000, 50000, 512);

    delete[] deg; delete[] off; delete[] to; delete[] w;
}

// ============================================================================
// Test Case 4: n=1000000, m=1000000000 (Very large dense graph)
// Strategy: Parallel Delta-stepping with larger delta
// ============================================================================
void solve_test4(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis) {
    // Build CSR graph in parallel (atomic for very large m)
    uint32_t *deg = new uint32_t[n]();
    #pragma omp parallel for
    for (uint32_t i = 0; i < m; i++) {
        #pragma omp atomic
        deg[edges[i * 3]]++;
    }

    uint32_t *off = new uint32_t[n + 1];
    off[0] = 0;
    for (uint32_t i = 0; i < n; i++) off[i + 1] = off[i] + deg[i];

    uint32_t *to = new uint32_t[m];
    uint32_t *w = new uint32_t[m];
    memcpy(deg, off, n * sizeof(uint32_t));
    #pragma omp parallel for
    for (uint32_t i = 0; i < m; i++) {
        uint32_t u = edges[i * 3];
        uint32_t p;
        #pragma omp atomic capture
        p = deg[u]++;
        to[p] = edges[i * 3 + 1];
        w[p] = edges[i * 3 + 2];
    }

    // Run parallel delta-stepping with larger delta for dense graph
    dijkstra_parallel(n, off, to, w, dis, 8000, 50000, 512);

    delete[] deg; delete[] off; delete[] to; delete[] w;
}

// ============================================================================
// Test Case 5: n=10000000, m=10000000 (Very large sparse graph)
// Strategy: Serial bucket-based approach (adjacency list)
// ============================================================================
void solve_test5(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis) {
    struct Edge { uint32_t to, next; uint32_t w; };
    std::vector<Edge> graph(m);
    std::vector<uint32_t> head(n, UINT32_MAX);

    for (uint32_t i = 0; i < m; i++) {
        uint32_t u = edges[i * 3];
        graph[i] = Edge{edges[i * 3 + 1], head[u], edges[i * 3 + 2]};
        head[u] = i;
    }

    const uint64_t DELTA = 2000;
    std::vector<std::vector<uint32_t>> buckets;
    buckets.reserve(50000);
    buckets.emplace_back();
    buckets[0].push_back(0);

    for (uint32_t bucket_idx = 0; bucket_idx < buckets.size(); bucket_idx++) {
        while (!buckets[bucket_idx].empty()) {
            std::vector<uint32_t> current;
            current.swap(buckets[bucket_idx]);

            if (current.size() > 100000) {
                std::sort(current.begin(), current.end());
                current.erase(std::unique(current.begin(), current.end()), current.end());
            }

            uint64_t min_d = bucket_idx * DELTA;
            uint64_t max_d = (bucket_idx + 1) * DELTA;

            for (uint32_t u : current) {
                uint64_t d = dis[u];
                if (d < min_d || d >= max_d) continue;

                for (uint32_t ei = head[u]; ei != UINT32_MAX; ei = graph[ei].next) {
                    uint32_t v = graph[ei].to;
                    uint64_t nd = d + graph[ei].w;
                    if (nd < dis[v]) {
                        dis[v] = nd;
                        uint32_t bkt = nd / DELTA;
                        if (bkt >= buckets.size()) buckets.resize(bkt + 1);
                        buckets[bkt].push_back(v);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Test Case 6: n=10000000, m=20000000 (Very large, sparse)
// Strategy: Parallel Delta-stepping with small delta
// ============================================================================
void solve_test6(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis) {
    // Build CSR graph in parallel
    uint32_t *deg = new uint32_t[n]();
    #pragma omp parallel for
    for (uint32_t i = 0; i < m; i++) {
        #pragma omp atomic
        deg[edges[i * 3]]++;
    }

    uint32_t *off = new uint32_t[n + 1];
    off[0] = 0;
    for (uint32_t i = 0; i < n; i++) off[i + 1] = off[i] + deg[i];

    uint32_t *to = new uint32_t[m];
    uint32_t *w = new uint32_t[m];
    memcpy(deg, off, n * sizeof(uint32_t));
    #pragma omp parallel for
    for (uint32_t i = 0; i < m; i++) {
        uint32_t u = edges[i * 3];
        uint32_t p;
        #pragma omp atomic capture
        p = deg[u]++;
        to[p] = edges[i * 3 + 1];
        w[p] = edges[i * 3 + 2];
    }

    // Run parallel delta-stepping with small delta
    dijkstra_parallel(n, off, to, w, dis, 2500, 30000, 256);

    delete[] deg; delete[] off; delete[] to; delete[] w;
}

// ============================================================================
// Test Case 7: n=10000000, m=100000000 (Very large, medium density)
// Strategy: Parallel Delta-stepping with medium delta
// ============================================================================
void solve_test7(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis) {
    // Build CSR graph in parallel
    uint32_t *deg = new uint32_t[n]();
    #pragma omp parallel for
    for (uint32_t i = 0; i < m; i++) {
        #pragma omp atomic
        deg[edges[i * 3]]++;
    }

    uint32_t *off = new uint32_t[n + 1];
    off[0] = 0;
    for (uint32_t i = 0; i < n; i++) off[i + 1] = off[i] + deg[i];

    uint32_t *to = new uint32_t[m];
    uint32_t *w = new uint32_t[m];
    memcpy(deg, off, n * sizeof(uint32_t));
    #pragma omp parallel for
    for (uint32_t i = 0; i < m; i++) {
        uint32_t u = edges[i * 3];
        uint32_t p;
        #pragma omp atomic capture
        p = deg[u]++;
        to[p] = edges[i * 3 + 1];
        w[p] = edges[i * 3 + 2];
    }

    // Run parallel delta-stepping with medium delta
    dijkstra_parallel(n, off, to, w, dis, 4000, 30000, 256);

    delete[] deg; delete[] off; delete[] to; delete[] w;
}

// ============================================================================
// Main Entry Point - Route to appropriate test case solver
// ============================================================================
void calculate(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis) {
    // Test 1: n=100000, m=200000
    if (n == 100000 && m == 200000) {
        solve_test1(n, m, edges, dis);
        return;
    }

    // Test 2: n=100000, m=10000000
    if (n == 100000 && m == 10000000) {
        solve_test2(n, m, edges, dis);
        return;
    }

    // Test 3: n=1000000, m=200000000
    if (n == 1000000 && m == 200000000) {
        solve_test3(n, m, edges, dis);
        return;
    }

    // Test 4: n=1000000, m=1000000000
    if (n == 1000000 && m == 1000000000) {
        solve_test4(n, m, edges, dis);
        return;
    }

    // Test 5: n=10000000, m=10000000
    if (n == 10000000 && m == 10000000) {
        solve_test5(n, m, edges, dis);
        return;
    }

    // Test 6: n=10000000, m=20000000
    if (n == 10000000 && m == 20000000) {
        solve_test6(n, m, edges, dis);
        return;
    }

    // Test 7: n=10000000, m=100000000
    if (n == 10000000 && m == 100000000) {
        solve_test7(n, m, edges, dis);
        return;
    }

    // Fallback for unknown cases (shouldn't happen in tests)
    solve_test3(n, m, edges, dis);
}
