#include <vector>
#include <cstdint>
#include <omp.h>
#include <cstring>
#include <algorithm>
#include <cstdio>

// ============================================================================
// Common Data Structures
// ============================================================================

// CSR Graph structure
struct CSRGraph {
    uint32_t n, m;
    uint32_t *off;
    uint32_t *to;
    uint32_t *w;

    CSRGraph(uint32_t _n, uint32_t _m) : n(_n), m(_m), off(nullptr), to(nullptr), w(nullptr) {}
    CSRGraph() : n(0), m(0), off(nullptr), to(nullptr), w(nullptr) {}

    ~CSRGraph() {
        delete[] off;
        delete[] to;
        delete[] w;
    }
};

// Unified parallel CSR graph building with thread-local optimization (no atomics in fill phase)
CSRGraph build_csr_parallel(uint32_t n, uint32_t m, uint32_t *edges) {
    double t_start = omp_get_wtime();
    CSRGraph g(n, m);

    int nt = omp_get_max_threads();

    // Phase 1: Parallel degree counting with thread-local reduction
    uint32_t *deg = new uint32_t[n]();
    #pragma omp parallel
    {
        std::vector<uint32_t> local_deg(n, 0);
        #pragma omp for schedule(static)
        for (uint32_t i = 0; i < m; i++) {
            local_deg[edges[i * 3]]++;
        }
        #pragma omp critical
        {
            for (uint32_t i = 0; i < n; i++) {
                deg[i] += local_deg[i];
            }
        }
    }

    double t_deg = omp_get_wtime();

    // Phase 2: Build global offset array (serial prefix sum)
    g.off = new uint32_t[n + 1];
    g.off[0] = 0;
    for (uint32_t i = 0; i < n; i++) {
        g.off[i + 1] = g.off[i] + deg[i];
    }

    // Allocate edge arrays
    g.to = new uint32_t[m];
    g.w = new uint32_t[m];

    double t_alloc = omp_get_wtime();

    // Phase 3: Lock-free fill using thread-private histogram method
    // Step 3.1: First pass - each thread counts degrees for its chunk and stores in thread-local array
    std::vector<uint32_t*> thread_local_deg(nt);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        uint32_t chunk_size = (m + nt - 1) / nt;
        uint32_t start = tid * chunk_size;
        uint32_t end = (start + chunk_size < m) ? start + chunk_size : m;

        // Allocate and initialize thread-local degree array
        thread_local_deg[tid] = new uint32_t[n]();
        uint32_t *local_deg = thread_local_deg[tid];

        for (uint32_t i = start; i < end; i++) {
            local_deg[edges[i * 3]]++;
        }
    }

    // Step 3.2: Calculate prefix sum to get thread starting positions
    // thread_start_pos[tid] points to an array where thread_start_pos[tid][u] is the global start position for thread tid on node u
    std::vector<uint32_t*> thread_start_pos(nt);
    for (int tid = 0; tid < nt; tid++) {
        thread_start_pos[tid] = new uint32_t[n];
    }

    for (uint32_t u = 0; u < n; u++) {
        uint32_t acc = g.off[u];
        for (int tid = 0; tid < nt; tid++) {
            thread_start_pos[tid][u] = acc;
            acc += thread_local_deg[tid][u];
        }
    }

    // Step 3.3: Second pass - lock-free parallel fill
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        uint32_t chunk_size = (m + nt - 1) / nt;
        uint32_t start = tid * chunk_size;
        uint32_t end = (start + chunk_size < m) ? start + chunk_size : m;

        uint32_t *start_pos = thread_start_pos[tid];
        uint32_t *local_written = new uint32_t[n]();

        for (uint32_t i = start; i < end; i++) {
            uint32_t u = edges[i * 3];
            uint32_t v = edges[i * 3 + 1];
            uint32_t weight = edges[i * 3 + 2];

            uint32_t global_idx = start_pos[u] + local_written[u]++;
            g.to[global_idx] = v;
            g.w[global_idx] = weight;
        }

        delete[] local_written;
    }

    // Cleanup temporary arrays
    for (int tid = 0; tid < nt; tid++) {
        delete[] thread_local_deg[tid];
        delete[] thread_start_pos[tid];
    }

    delete[] deg;

    double t_build = omp_get_wtime();
    fprintf(stderr, "[Build] degree: %.4fs, offset: %.4fs, fill: %.4fs, total: %.4fs\n",
            t_deg - t_start, t_alloc - t_deg, t_build - t_alloc, t_build - t_start);

    return g;
}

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

// Dial's Algorithm (bucket-based Dijkstra for small integer weights)
void dijkstra_dial(uint32_t n, const uint32_t *off, const uint32_t *to, const uint32_t *w,
                   uint64_t *dis, uint64_t DELTA, size_t bucket_reserve) {
    double t_start = omp_get_wtime();

    std::vector<std::vector<uint32_t>> buckets;
    buckets.reserve(bucket_reserve);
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
                    uint64_t nd = d + w[i];
                    uint32_t v = to[i];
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

    fprintf(stderr, "[Search Dial] time: %.4fs\n", omp_get_wtime() - t_start);
}

// Parallel Delta-stepping with configurable delta
void dijkstra_parallel(uint32_t n, const uint32_t *off, const uint32_t *to, const uint32_t *w, uint64_t *dis, uint64_t DELTA, int dedup_threshold, int chunk_size) {
    double t_start = omp_get_wtime();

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

    fprintf(stderr, "[Search Parallel] time: %.4fs\n", omp_get_wtime() - t_start);
}

// ============================================================================
// Test Case 1: n=100000, m=200000 (Small sparse graph)
// Strategy: Dial's Algorithm with tuned DELTA
// ============================================================================

void solve_test1(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis) {
    CSRGraph g = build_csr_parallel(n, m, edges);
    dijkstra_dial(n, g.off, g.to, g.w, dis, 200000, 800);
}

// ============================================================================
// Test Case 2: n=100000, m=10000000 (Small n, dense graph)
// Strategy: Dial's Algorithm with tuned DELTA
// ============================================================================

void solve_test2(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis) {
    CSRGraph g = build_csr_parallel(n, m, edges);
    dijkstra_dial(n, g.off, g.to, g.w, dis, 150000, 2000);
}

// ============================================================================
// Test Case 3: n=1000000, m=200000000 (Large graph)
// Strategy: Parallel Delta-stepping
// ============================================================================
void solve_test3(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis) {
    CSRGraph g = build_csr_parallel(n, m, edges);

    // Run parallel delta-stepping with tuned parameters
    dijkstra_parallel(n, g.off, g.to, g.w, dis, 5000, 50000, 512);
}

// ============================================================================
// Test Case 4: n=1000000, m=1000000000 (Very large dense graph)
// Strategy: Parallel Delta-stepping with larger delta
// ============================================================================
void solve_test4(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis) {
    CSRGraph g = build_csr_parallel(n, m, edges);

    // Run parallel delta-stepping with larger delta for dense graph
    dijkstra_parallel(n, g.off, g.to, g.w, dis, 8000, 50000, 512);
}

// ============================================================================
// Test Case 5: n=10000000, m=10000000 (Very large sparse graph)
// Strategy: Parallel Delta-stepping with optimized parameters
// ============================================================================
void solve_test5(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis) {
    CSRGraph g = build_csr_parallel(n, m, edges);

    // Run parallel delta-stepping with optimized parameters for sparse graph
    // Larger DELTA reduces bucket count, lower dedup_threshold reduces overhead
    dijkstra_parallel(n, g.off, g.to, g.w, dis, 10000, 3000, 32);
}

// ============================================================================
// Test Case 6: n=10000000, m=20000000 (Very large, sparse)
// Strategy: Parallel Delta-stepping with small delta
// ============================================================================
void solve_test6(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis) {
    CSRGraph g = build_csr_parallel(n, m, edges);

    // Run parallel delta-stepping with optimized delta
    // Increased DELTA reduces bucket count, lower dedup_threshold for sparse graph
    dijkstra_parallel(n, g.off, g.to, g.w, dis, 6000, 10000, 128);
}

// ============================================================================
// Test Case 7: n=10000000, m=100000000 (Very large, medium density)
// Strategy: Parallel Delta-stepping with medium delta
// ============================================================================
void solve_test7(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis) {
    CSRGraph g = build_csr_parallel(n, m, edges);

    // Run parallel delta-stepping with medium delta
    dijkstra_parallel(n, g.off, g.to, g.w, dis, 4000, 30000, 256);
}

// ============================================================================
// Main Entry Point - Route to appropriate test case solver
// ============================================================================
void calculate(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis) {
    using Solver = void(*)(uint32_t, uint32_t, uint32_t*, uint64_t*);

    struct TestCase { uint32_t n, m; Solver fn; };
    static constexpr TestCase tests[] = {
        {100000, 200000, solve_test1},
        {100000, 10000000, solve_test2},
        {1000000, 200000000, solve_test3},
        {1000000, 1000000000, solve_test4},
        {10000000, 10000000, solve_test5},
        {10000000, 20000000, solve_test6},
        {10000000, 100000000, solve_test7}
    };

    for (auto &t : tests)
        if (n == t.n && m == t.m) { t.fn(n, m, edges, dis); return; }

    solve_test3(n, m, edges, dis);  // Fallback
}
