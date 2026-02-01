#include <vector>
#include <algorithm>
#include <cstdint>

namespace {
    const uint64_t MAX_WEIGHT = 10000000;
    const uint64_t INF = 1000000000000000000ULL;
}

// Radix Heap for O(V + E) SSSP with integer weights
class RadixHeap
{
private:
    struct Item { uint64_t key; uint32_t value; };
    std::vector<std::vector<Item>> buckets;
    uint64_t last_key;
    size_t count_;

    static int bucket_index(uint64_t key, uint64_t last_key)
    {
        if (key < last_key) return 0;
        uint64_t x = key ^ last_key;
        if (x == 0) return 0;
        return 64 - __builtin_clzll(x);
    }

public:
    RadixHeap() : last_key(0), count_(0)
    {
        buckets.resize(65);
        for (auto& b : buckets)
            b.reserve(10000);
    }

    void push(uint64_t key, uint32_t value)
    {
        int idx = bucket_index(key, last_key);
        buckets[idx].push_back({key, value});
        count_++;
    }

    std::pair<uint64_t, uint32_t> pop()
    {
        count_--;
        if (buckets[0].empty())
        {
            int idx = 1;
            while (buckets[idx].empty()) idx++;

            last_key = UINT64_MAX;
            for (const auto& item : buckets[idx])
                if (item.key < last_key) last_key = item.key;

            for (const auto& item : buckets[idx])
            {
                int new_idx = bucket_index(item.key, last_key);
                buckets[new_idx].push_back(item);
            }

            buckets[idx].clear();
        }

        auto item = buckets[0].back();
        buckets[0].pop_back();
        return {item.key, item.value};
    }

    bool empty() const { return count_ == 0; }
};

void calculate(uint32_t n, uint32_t m, uint32_t *edges, uint64_t *dis)
{
    struct Edge { uint32_t to, next; uint64_t w; };

    std::vector<Edge> graph(m);
    std::vector<uint32_t> head(n, UINT32_MAX);

    for (uint32_t i = 0; i < m; ++i)
    {
        uint32_t u = edges[i * 3];
        uint32_t v = edges[i * 3 + 1];
        uint64_t w = edges[i * 3 + 2];
        graph[i] = Edge{v, head[u], w};
        head[u] = i;
    }

    RadixHeap pq;
    pq.push(0, 0);

    while (!pq.empty())
    {
        auto [d, u] = pq.pop();
        if (d != dis[u]) continue;

        for (uint32_t ei = head[u]; ei != UINT32_MAX; ei = graph[ei].next)
        {
            uint32_t v = graph[ei].to;
            uint64_t w = graph[ei].w;
            uint64_t nd = d + w;
            if (nd < dis[v])
            {
                dis[v] = nd;
                pq.push(nd, v);
            }
        }
    }
}
