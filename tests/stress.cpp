// Build an index with many threads, then search it from many threads, under the
// thread checker (TSan) and the memory checker (ASan/UBSan). See `make check`.
#include "../src/vecdb.h"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main() {
    const int dim = 24, n = 30000, nq = 500, k = 10;
    std::mt19937 rng(1);
    std::normal_distribution<float> g;
    std::vector<float> base((size_t)n * dim), q((size_t)nq * dim);
    for (auto& x : base) x = g(rng);
    for (auto& x : q) x = g(rng);
    for (int metric = 0; metric < 2; metric++) {
        vdb_t* db = vdb_create(dim, metric, 8, 60, 3);
        vdb_add(db, base.data(), n / 3, 8);            // three batches: growth + rebuild of locks
        vdb_add(db, base.data() + (size_t)(n / 3) * dim, n / 3, 8);
        vdb_add(db, base.data() + (size_t)(2 * (n / 3)) * dim, n - 2 * (n / 3), 8);
        std::vector<int64_t> a((size_t)nq * k), b((size_t)nq * k);
        std::vector<float> da((size_t)nq * k), dbb((size_t)nq * k);
        vdb_search(db, q.data(), nq, k, 100, nullptr, a.data(), da.data(), 8);
        vdb_search_exact(db, q.data(), nq, k, nullptr, b.data(), dbb.data(), 8);
        size_t hit = 0;
        for (int i = 0; i < nq; i++)
            for (int x = 0; x < k; x++)
                for (int y = 0; y < k; y++)
                    if (a[i * k + x] == b[i * k + y]) { hit++; break; }
        double recall = (double)hit / (nq * k);
        uint64_t st[4];
        vdb_stats(db, st);
        printf("metric %d: recall@10 %.4f, reachable %llu/%d\n", metric, recall,
               (unsigned long long)st[3], n);
        if (recall < 0.85 || st[3] != (uint64_t)n) return 1;
        if (vdb_save(db, "/tmp/vecdb_stress.vdb") != 0) return 1;
        vdb_t* back = vdb_load("/tmp/vecdb_stress.vdb");
        if (!back || vdb_size(back) != (size_t)n) return 1;
        vdb_free(back);
        vdb_free(db);
    }
    remove("/tmp/vecdb_stress.vdb");
    puts("stress ok");
    return 0;
}
