#include <vector>
#include <cstdint>
#include <omp.h>
#include <cstring>
#include <algorithm>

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

// Parallel Delta-stepping
void dijkstra_parallel(uint32_t n, const uint32_t *off, const uint32_t *to, const uint32_t *w, uint64_t *dis) {
    const uint64_t DELTA = 8000;
    std::vector<std::vector<uint32_t>> buckets;
    buckets.reserve(16000);
    buckets.emplace_back();
    buckets[0].push_back(0);

    for (uint32_t bucket_idx = 0; bucket_idx < buckets.size(); bucket_idx++) {
        while (!buckets[bucket_idx].empty()) {
            std::vector<uint32_t> current;
            current.swap(buckets[bucket_idx]);

            if (current.size() > 50000) {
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
                #pragma omp for schedule(dynamic, 512)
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

// Bucket-based Dijkstra for very large sparse graphs
void dijkstra_bucket_sparse(uint32_t n, uint32_t m, const uint32_t *edges, uint64_t *dis) {
    struct Edge { uint32_t to, next; uint32_t w; };

    std::vector<Edge> graph(m);
    std::vector<uint32_t> head(n, UINT32_MAX);

    // Serial build adjacency list
    for (uint32_t i = 0; i < m; i++) {
        uint32_t u = edges[i * 3];
        graph[i] = Edge{edges[i * 3 + 1], head[u], edges[i * 3 + 2]};
        head[u] = i;
    }

    // Use smaller delta for sparse graphs (better bucket granularity)
    const uint64_t DELTA = 2000;
    std::vector<std::vector<uint32_t>> buckets;
    buckets.reserve(50000);
    buckets.emplace_back();
    buckets[0].push_back(0);

    for (uint32_t bucket_idx = 0; bucket_idx < buckets.size(); bucket_idx++) {
        while (!buckets[bucket_idx].empty()) {
            std::vector<uint32_t> current;
            current.swap(buckets[bucket_idx]);

            // Skip dedup for small buckets (sparse graphs have few duplicates)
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

void calculate(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis) {
    double avg_deg = (double)m / n;

    // For very large sparse graphs (n >= 5e6, avg_deg < 5), use bucket-based approach
    if (n >= 5000000 && avg_deg < 5.0) {
        dijkstra_bucket_sparse(n, m, edges, dis);
        return;
    }

    // Build CSR for other cases
    uint32_t *deg = new uint32_t[n]();

    if (m >= 10000000) {
        #pragma omp parallel for
        for (uint32_t i = 0; i < m; i++) {
            uint32_t u = edges[i * 3];
            #pragma omp atomic
            deg[u]++;
        }
    } else if (m >= 5000000) {
        const uint32_t CHUNK = 65536;
        uint32_t num_chunks = (m + CHUNK - 1) / CHUNK;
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
    } else {
        for (uint32_t i = 0; i < m; i++) deg[edges[i * 3]]++;
    }

    uint32_t *off = new uint32_t[n + 1];
    off[0] = 0;
    for (uint32_t i = 0; i < n; i++) off[i + 1] = off[i] + deg[i];

    uint32_t *to = new uint32_t[m];
    uint32_t *w = new uint32_t[m];

    if (m < 5000000) {
        memset(deg, 0, n * sizeof(uint32_t));
        for (uint32_t i = 0; i < m; i++) {
            uint32_t u = edges[i * 3];
            uint32_t p = off[u] + deg[u]++;
            to[p] = edges[i * 3 + 1];
            w[p] = edges[i * 3 + 2];
        }
    } else {
        memcpy(deg, off, n * sizeof(uint32_t));
        #pragma omp parallel for
        for (uint32_t i = 0; i < m; i++) {
            uint32_t u = edges[i * 3];
            uint32_t p;
            #pragma omp atomic capture
            p = deg[u]++;
            to[off[u] + (p - off[u])] = edges[i * 3 + 1];
            w[off[u] + (p - off[u])] = edges[i * 3 + 2];
        }
    }

    // Algorithm selection
    if (n < 500000 || avg_deg < 30.0) {
        dijkstra_csr(n, off, to, w, dis);
    } else {
        dijkstra_parallel(n, off, to, w, dis);
    }

    delete[] deg;
    delete[] off;
    delete[] to;
    delete[] w;
}
