// vecdb: HNSW graph index + exact scan. See vecdb.h for the interface.
//
// Layout notes
//  * Bottom layer: one fixed-size record per node = [link count][2M link slots][vector].
//    Keeping the links and the vector side by side means one cache miss per visited node.
//  * Upper layers: only ~1/M of nodes reach them, so each of those nodes owns a small
//    separately allocated block of (level) * [count][M slots].
//  * Build is multi-threaded. A thread never holds two node locks at once, so it cannot
//    deadlock: it writes the new node's own links, lets go, then updates each neighbour
//    one at a time.
#include "vecdb.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace {

using u32 = uint32_t;
using Pair = std::pair<float, u32>;  // (distance, node id)

thread_local std::string g_err;

// ---------------------------------------------------------------- distances
#if defined(__aarch64__)
inline float l2sq(const float* a, const float* b, int d) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 16 <= d; i += 16) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        float32x4_t d2 = vsubq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        float32x4_t d3 = vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        s0 = vfmaq_f32(s0, d0, d0);
        s1 = vfmaq_f32(s1, d1, d1);
        s2 = vfmaq_f32(s2, d2, d2);
        s3 = vfmaq_f32(s3, d3, d3);
    }
    for (; i + 4 <= d; i += 4) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        s0 = vfmaq_f32(s0, d0, d0);
    }
    float r = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < d; i++) {
        float t = a[i] - b[i];
        r += t * t;
    }
    return r;
}
inline float dot(const float* a, const float* b, int d) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 16 <= d; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= d; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    float r = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < d; i++) r += a[i] * b[i];
    return r;
}
#elif defined(__AVX2__) && defined(__FMA__)
inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
inline float l2sq(const float* a, const float* b, int d) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0;
    int i = 0;
    for (; i + 16 <= d; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
        s1 = _mm256_fmadd_ps(d1, d1, s1);
    }
    for (; i + 8 <= d; i += 8) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
    }
    float r = hsum(_mm256_add_ps(s0, s1));
    for (; i < d; i++) {
        float t = a[i] - b[i];
        r += t * t;
    }
    return r;
}
inline float dot(const float* a, const float* b, int d) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0;
    int i = 0;
    for (; i + 16 <= d; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    for (; i + 8 <= d; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float r = hsum(_mm256_add_ps(s0, s1));
    for (; i < d; i++) r += a[i] * b[i];
    return r;
}
#else
inline float l2sq(const float* a, const float* b, int d) {
    float s[4] = {0, 0, 0, 0};
    int i = 0;
    for (; i + 4 <= d; i += 4)
        for (int j = 0; j < 4; j++) {
            float t = a[i + j] - b[i + j];
            s[j] += t * t;
        }
    float r = s[0] + s[1] + s[2] + s[3];
    for (; i < d; i++) {
        float t = a[i] - b[i];
        r += t * t;
    }
    return r;
}
inline float dot(const float* a, const float* b, int d) {
    float s[4] = {0, 0, 0, 0};
    int i = 0;
    for (; i + 4 <= d; i += 4)
        for (int j = 0; j < 4; j++) s[j] += a[i + j] * b[i + j];
    float r = s[0] + s[1] + s[2] + s[3];
    for (; i < d; i++) r += a[i] * b[i];
    return r;
}
#endif

// ---------------------------------------------------------------- helpers
struct SpinLock {
    std::atomic_flag f = ATOMIC_FLAG_INIT;
    void lock() {
        while (f.test_and_set(std::memory_order_acquire)) {
#if defined(__aarch64__)
            __asm__ __volatile__("yield");
#endif
        }
    }
    void unlock() { f.clear(std::memory_order_release); }
};

// Per-thread "have I seen this node in this search?" marks. Bumping the epoch
// clears every mark at once without touching the array.
struct Visited {
    std::vector<u32> tag;
    u32 epoch = 0;
    void begin(size_t n) {
        if (tag.size() < n) tag.assign(n + n / 8 + 64, 0), epoch = 0;
        if (++epoch == 0) {
            std::fill(tag.begin(), tag.end(), 0);
            epoch = 1;
        }
    }
    bool test_and_set(u32 id) {
        if (tag[id] == epoch) return true;
        tag[id] = epoch;
        return false;
    }
};
thread_local Visited tl_visited;

template <class F>
void parallel_for(size_t n, int threads, F&& fn) {
    if (threads <= 0) threads = (int)std::thread::hardware_concurrency();
    if (threads < 1) threads = 1;
    if ((size_t)threads > n) threads = (int)std::max<size_t>(n, 1);
    if (threads == 1) {
        for (size_t i = 0; i < n; i++) fn(i);
        return;
    }
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++)
        pool.emplace_back([&] {
            for (;;) {
                size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                fn(i);
            }
        });
    for (auto& th : pool) th.join();
}

inline bool allowed(const uint8_t* allow, u32 id) {
    return !allow || (allow[id >> 3] >> (id & 7)) & 1;
}

struct FarFirst {  // max-heap on distance: top() is the farthest
    bool operator()(const Pair& a, const Pair& b) const { return a.first < b.first; }
};
struct NearFirst {  // min-heap on distance: top() is the nearest
    bool operator()(const Pair& a, const Pair& b) const { return a.first > b.first; }
};
using MaxHeap = std::priority_queue<Pair, std::vector<Pair>, FarFirst>;

}  // namespace

// ---------------------------------------------------------------- the index
struct vdb {
    int dim = 0, metric = VDB_L2, M = 16, M0 = 32, efc = 200;
    uint64_t seed = 42;
    double level_mult = 0;

    size_t n = 0, cap = 0;
    size_t stride = 0;      // bytes per bottom-layer record
    size_t vec_off = 0;     // where the vector starts inside a record
    char* l0 = nullptr;     // n records
    std::vector<u32*> upper;        // per node: level * (1 + M) u32, or nullptr
    std::vector<uint8_t> levels;    // per node
    std::unique_ptr<SpinLock[]> locks;
    size_t locks_cap = 0;

    int max_level = -1;
    u32 entry = 0;
    std::mutex top_mu;  // guards max_level / entry during build

    ~vdb() {
        free(l0);
        for (u32* p : upper) free(p);
    }

    // ---- record access
    inline u32* links0(u32 id) const { return (u32*)(l0 + (size_t)id * stride); }
    inline const float* vec(u32 id) const {
        return (const float*)(l0 + (size_t)id * stride + vec_off);
    }
    inline u32* links(u32 id, int level) const {
        return level == 0 ? links0(id) : upper[id] + (size_t)(level - 1) * (M + 1);
    }
    inline float dist(const float* a, const float* b) const {
        return metric == VDB_L2 ? l2sq(a, b, dim) : 1.0f - dot(a, b, dim);
    }

    void init_layout() {
        M0 = 2 * M;
        level_mult = 1.0 / std::log((double)M);
        vec_off = (size_t)(1 + M0) * sizeof(u32);
        stride = vec_off + (size_t)dim * sizeof(float);
    }

    bool reserve(size_t want) {
        if (want > cap) {
            size_t ncap = std::max(want, cap + cap / 2 + 1024);
            char* p = (char*)realloc(l0, ncap * stride);
            if (!p) return false;
            l0 = p;
            cap = ncap;
        }
        upper.resize(want, nullptr);
        levels.resize(want, 0);
        if (want > locks_cap) {
            locks.reset(new SpinLock[want]);  // safe: no build is running during reserve
            locks_cap = want;
        }
        return true;
    }

    // Deterministic level for a node id: depends only on (seed, id), not on thread timing.
    int random_level(u32 id) const {
        uint64_t x = seed + 0x9E3779B97F4A7C15ULL * (uint64_t)(id + 1);
        x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27; x *= 0x94D049BB133111EBULL;
        x ^= x >> 31;
        double u = ((x >> 11) + 1) * (1.0 / 9007199254740993.0);  // (0, 1)
        int lv = (int)(-std::log(u) * level_mult);
        return std::min(lv, 30);
    }

    // ---- greedy walk on one upper layer: keep moving to any closer neighbour
    template <bool LOCKED>
    void greedy(const float* q, int level, u32& cur, float& cur_d) const {
        u32 buf[256];
        for (bool moved = true; moved;) {
            moved = false;
            u32* l = links(cur, level);
            u32 cnt;
            const u32* nb;
            if (LOCKED) {
                locks[cur].lock();
                cnt = l[0];
                memcpy(buf, l + 1, cnt * sizeof(u32));
                locks[cur].unlock();
                nb = buf;
            } else {
                cnt = l[0];
                nb = l + 1;
            }
            for (u32 i = 0; i < cnt; i++) {
                float d = dist(q, vec(nb[i]));
                if (d < cur_d) cur_d = d, cur = nb[i], moved = true;
            }
        }
    }

    // ---- best-first search on one layer. Returns up to ef nearest (max-heap).
    // `allow` only limits what is *returned*; the walk still passes through
    // disallowed nodes so a filter cannot cut the graph into islands.
    template <bool LOCKED>
    void search_layer(const float* q, u32 ep, float ep_d, int level, int ef,
                      const uint8_t* allow, size_t n_now, std::vector<Pair>& top) const {
        // `top` and `cand` are binary heaps kept in reused vectors, so a search
        // does not allocate memory once the thread has warmed up.
        static thread_local std::vector<Pair> cand;
        const FarFirst far;    // top.front() = farthest kept result
        const NearFirst near;  // cand.front() = nearest unexpanded candidate
        Visited& vis = tl_visited;
        vis.begin(n_now);
        top.clear();
        cand.clear();
        float bound = std::numeric_limits<float>::max();
        vis.test_and_set(ep);
        cand.emplace_back(ep_d, ep);
        if (allowed(allow, ep)) {
            top.emplace_back(ep_d, ep);
            if (ef <= 1) bound = ep_d;
        }
        u32 buf[256];
        while (!cand.empty()) {
            Pair c = cand.front();
            if (c.first > bound) break;  // bound is only finite once `top` is full
            std::pop_heap(cand.begin(), cand.end(), near);
            cand.pop_back();
            u32* l = links(c.second, level);
            u32 cnt;
            const u32* nb;
            if (LOCKED) {
                locks[c.second].lock();
                cnt = l[0];
                memcpy(buf, l + 1, cnt * sizeof(u32));
                locks[c.second].unlock();
                nb = buf;
            } else {
                cnt = l[0];
                nb = l + 1;
            }
            for (u32 i = 0; i < cnt; i++) {
                if (i + 1 < cnt) {
                    __builtin_prefetch(l0 + (size_t)nb[i + 1] * stride + vec_off);
                    __builtin_prefetch(&vis.tag[nb[i + 1]]);
                }
                u32 id = nb[i];
                if (vis.test_and_set(id)) continue;
                float d = dist(q, vec(id));
                if (d < bound) {
                    cand.emplace_back(d, id);
                    std::push_heap(cand.begin(), cand.end(), near);
                    if (allowed(allow, id)) {
                        top.emplace_back(d, id);
                        std::push_heap(top.begin(), top.end(), far);
                        if ((int)top.size() > ef) {
                            std::pop_heap(top.begin(), top.end(), far);
                            top.pop_back();
                        }
                        if ((int)top.size() >= ef) bound = top.front().first;
                    }
                }
            }
        }
    }

    // ---- pick up to m links from candidates (sorted nearest first).
    // A candidate is kept only if it is closer to the new node than to every link
    // already kept. That spreads links in different directions instead of
    // spending them all on one tight cluster.
    void select(std::vector<Pair>& cands, int m, std::vector<u32>& out) const {
        out.clear();
        std::sort(cands.begin(), cands.end());
        for (const Pair& c : cands) {
            if ((int)out.size() >= m) break;
            bool keep = true;
            const float* cv = vec(c.second);
            for (u32 s : out)
                if (dist(cv, vec(s)) < c.first) {
                    keep = false;
                    break;
                }
            if (keep) out.push_back(c.second);
        }
    }

    void insert(u32 id) {
        const float* q = vec(id);
        int level = levels[id];

        std::unique_lock<std::mutex> top_lock(top_mu);
        int cur_max = max_level;
        u32 ep = entry;
        if (cur_max < 0) {  // very first node
            entry = id;
            max_level = level;
            return;
        }
        // Only a node that raises the top level keeps the global lock for its whole insert.
        if (level <= cur_max) top_lock.unlock();

        float ep_d = dist(q, vec(ep));
        for (int lv = cur_max; lv > level; lv--) greedy<true>(q, lv, ep, ep_d);

        static thread_local std::vector<Pair> cands;
        static thread_local std::vector<u32> chosen, tmp;
        size_t n_now = n;  // n is fixed for the whole batch (set before the build starts)
        for (int lv = std::min(level, cur_max); lv >= 0; lv--) {
            search_layer<true>(q, ep, ep_d, lv, efc, nullptr, n_now, cands);
            // Another thread can link to this node before it has finished inserting,
            // which lets the search find the node itself. Never link a node to itself.
            cands.erase(std::remove_if(cands.begin(), cands.end(),
                                       [id](const Pair& p) { return p.second == id; }),
                        cands.end());
            if (cands.empty()) continue;
            int m = M;  // new node's own links: M on every layer (bottom layer has room to grow to 2M)
            select(cands, m, chosen);
            // nearest candidate becomes the entry for the next layer down
            ep = cands.front().second;  // cands is sorted by select()
            ep_d = cands.front().first;

            // 1) write my own links
            u32* mine = links(id, lv);
            locks[id].lock();
            // another thread may already have added back-links to me; keep them
            {
                u32 have = mine[0];
                int maxm = lv == 0 ? M0 : M;
                for (u32 c : chosen) {
                    bool dup = false;
                    for (u32 i = 0; i < have; i++)
                        if (mine[1 + i] == c) { dup = true; break; }
                    if (!dup && (int)have < maxm) mine[1 + have++] = c;
                }
                mine[0] = have;
            }
            locks[id].unlock();

            // 2) add me to each chosen neighbour, shrinking its list if it is full
            int maxm = lv == 0 ? M0 : M;
            for (u32 nb : chosen) {
                u32* l = links(nb, lv);
                locks[nb].lock();
                u32 cnt = l[0];
                bool dup = false;
                for (u32 i = 0; i < cnt; i++)
                    if (l[1 + i] == id) { dup = true; break; }
                if (!dup) {
                    if ((int)cnt < maxm) {
                        l[1 + cnt] = id;
                        l[0] = cnt + 1;
                    } else {
                        const float* nv = vec(nb);
                        static thread_local std::vector<Pair> pool;
                        pool.clear();
                        pool.emplace_back(dist(nv, q), id);
                        for (u32 i = 0; i < cnt; i++)
                            pool.emplace_back(dist(nv, vec(l[1 + i])), l[1 + i]);
                        select(pool, maxm, tmp);
                        for (size_t i = 0; i < tmp.size(); i++) l[1 + i] = tmp[i];
                        l[0] = (u32)tmp.size();
                    }
                }
                locks[nb].unlock();
            }
        }
        if (level > cur_max) {
            entry = id;
            max_level = level;
        }
    }

    // Mark every node that a bottom-layer walk from the entry point can reach.
    size_t mark_reachable(std::vector<uint8_t>& seen) const {
        seen.assign(n, 0);
        if (!n) return 0;
        size_t reach = 0;
        std::vector<u32> stack{entry};
        seen[entry] = 1;
        while (!stack.empty()) {
            u32 c = stack.back();
            stack.pop_back();
            reach++;
            u32* l = links0(c);
            for (u32 j = 0; j < l[0]; j++)
                if (!seen[l[1 + j]]) seen[l[1 + j]] = 1, stack.push_back(l[1 + j]);
        }
        return reach;
    }

    // Trimming a full link list can remove the last link pointing *at* some node,
    // which leaves it stored but impossible to find. Give each such node one
    // incoming link from its nearest reachable neighbour. Returns how many were orphaned.
    size_t repair() {
        std::vector<uint8_t> seen;
        size_t orphans = n - mark_reachable(seen), first = orphans;
        std::vector<Pair> found;
        for (int round = 0; orphans && round < 8; round++) {
            for (u32 u = 0; u < n; u++) {
                if (seen[u]) continue;
                // Search for u's own vector. Everything a search returns is reachable
                // by definition, so any of those nodes can hold the new link to u.
                const float* q = vec(u);
                u32 ep = entry;
                float ep_d = dist(q, vec(ep));
                for (int lv = max_level; lv > 0; lv--) greedy<false>(q, lv, ep, ep_d);
                search_layer<false>(q, ep, ep_d, 0, efc, nullptr, n, found);
                std::sort(found.begin(), found.end());
                u32 host = UINT32_MAX;
                for (const Pair& f : found)  // nearest node with a free slot
                    if (f.second != u && (int)links0(f.second)[0] < M0) {
                        host = f.second;
                        break;
                    }
                if (host != UINT32_MAX) {
                    u32* l = links0(host);
                    l[1 + l[0]] = u;
                    l[0]++;
                } else if (!found.empty() && found[0].second != u) {
                    // every nearby node is full: take over the nearest one's farthest link
                    u32* l = links0(found[0].second);
                    u32 far = 0;
                    float far_d = -1;
                    for (u32 j = 0; j < l[0]; j++) {
                        float d = dist(vec(found[0].second), vec(l[1 + j]));
                        if (d > far_d) far_d = d, far = j;
                    }
                    l[1 + far] = u;
                }
            }
            orphans = n - mark_reachable(seen);
        }
        return first;
    }

    void topk(const float* q, int k, int ef, const uint8_t* allow, int64_t* ids,
              float* ds) const {
        for (int i = 0; i < k; i++) ids[i] = -1, ds[i] = std::numeric_limits<float>::infinity();
        if (n == 0) return;
        u32 ep = entry;
        float ep_d = dist(q, vec(ep));
        for (int lv = max_level; lv > 0; lv--) greedy<false>(q, lv, ep, ep_d);
        static thread_local std::vector<Pair> res;
        search_layer<false>(q, ep, ep_d, 0, std::max(ef, k), allow, n, res);
        std::sort(res.begin(), res.end());
        for (int i = 0; i < k && i < (int)res.size(); i++) ids[i] = res[i].second, ds[i] = res[i].first;
    }

    void exact(const float* q, int k, const uint8_t* allow, int64_t* ids, float* ds) const {
        MaxHeap top;
        for (u32 i = 0; i < n; i++) {
            if (!allowed(allow, i)) continue;
            float d = dist(q, vec(i));
            if ((int)top.size() < k) top.emplace(d, i);
            else if (d < top.top().first) top.pop(), top.emplace(d, i);
        }
        for (int i = 0; i < k; i++) ids[i] = -1, ds[i] = std::numeric_limits<float>::infinity();
        for (int i = (int)top.size() - 1; i >= 0; i--) {
            ids[i] = top.top().second;
            ds[i] = top.top().first;
            top.pop();
        }
    }
};

namespace {
// Queries for cosine search must have length 1, same as the stored vectors.
void normalize(const float* src, float* dst, int d) {
    float s = std::sqrt(dot(src, src, d));
    float inv = s > 0 ? 1.0f / s : 0.0f;
    for (int i = 0; i < d; i++) dst[i] = src[i] * inv;
}

const char MAGIC[8] = {'V', 'E', 'C', 'D', 'B', '0', '0', '1'};

uint64_t fnv1a(const void* p, size_t len, uint64_t h) {
    const unsigned char* b = (const unsigned char*)p;
    for (size_t i = 0; i < len; i++) h = (h ^ b[i]) * 0x100000001B3ULL;
    return h;
}
struct Writer {
    FILE* f;
    uint64_t h = 0xCBF29CE484222325ULL;
    bool ok = true;
    void put(const void* p, size_t len) {
        if (len && fwrite(p, 1, len, f) != len) ok = false;
        h = fnv1a(p, len, h);
    }
};
struct Reader {
    FILE* f;
    uint64_t h = 0xCBF29CE484222325ULL;
    bool ok = true;
    void get(void* p, size_t len) {
        if (len && fread(p, 1, len, f) != len) ok = false;
        else h = fnv1a(p, len, h);
    }
};
}  // namespace

// ---------------------------------------------------------------- C interface
extern "C" {

const char* vdb_last_error(void) { return g_err.c_str(); }

vdb_t* vdb_create(int dim, int metric, int M, int efc, uint64_t seed) {
    if (dim <= 0 || M < 2 || M > 127 || efc < 1 || (metric != VDB_L2 && metric != VDB_COSINE)) {
        g_err = "bad parameters (need dim > 0, 2 <= M <= 127, ef_construction >= 1)";
        return nullptr;
    }
    vdb* db = new vdb();
    db->dim = dim;
    db->metric = metric;
    db->M = M;
    db->efc = efc;
    db->seed = seed;
    db->init_layout();
    return db;
}

void vdb_free(vdb_t* db) { delete db; }
size_t vdb_size(const vdb_t* db) { return db->n; }
int vdb_dim(const vdb_t* db) { return db->dim; }
int vdb_metric(const vdb_t* db) { return db->metric; }

int64_t vdb_add(vdb_t* db, const float* data, size_t count, int threads) {
    size_t first = db->n;
    if (count == 0) return (int64_t)first;
    if (first + count > 0xFFFFFFF0ULL || !db->reserve(first + count)) {
        g_err = "out of memory or too many vectors";
        return -1;
    }
    // 1) copy vectors in, clear links, draw levels
    for (size_t i = 0; i < count; i++) {
        u32 id = (u32)(first + i);
        char* rec = db->l0 + (size_t)id * db->stride;
        memset(rec, 0, db->vec_off);
        float* v = (float*)(rec + db->vec_off);
        if (db->metric == VDB_COSINE) normalize(data + i * db->dim, v, db->dim);
        else memcpy(v, data + i * db->dim, (size_t)db->dim * sizeof(float));
        int lv = db->random_level(id);
        db->levels[id] = (uint8_t)lv;
        if (lv > 0) db->upper[id] = (u32*)calloc((size_t)lv * (db->M + 1), sizeof(u32));
    }
    db->n = first + count;
    // 2) link them into the graph
    size_t start = first;
    if (first == 0) {
        db->insert(0);
        start = 1;
    }
    parallel_for(db->n - start, threads, [&](size_t i) { db->insert((u32)(start + i)); });
    // The repair scan reads every node, so skip it for small top-ups of a big index.
    if (count * 20 >= db->n) db->repair();
    return (int64_t)first;
}

void vdb_search(const vdb_t* db, const float* queries, size_t nq, int k, int ef,
                const uint8_t* allow, int64_t* out_ids, float* out_dist, int threads) {
    parallel_for(nq, threads, [&](size_t i) {
        const float* q = queries + i * db->dim;
        static thread_local std::vector<float> tmp;
        if (db->metric == VDB_COSINE) {
            tmp.resize(db->dim);
            normalize(q, tmp.data(), db->dim);
            q = tmp.data();
        }
        db->topk(q, k, ef, allow, out_ids + i * k, out_dist + i * k);
    });
}

void vdb_search_exact(const vdb_t* db, const float* queries, size_t nq, int k,
                      const uint8_t* allow, int64_t* out_ids, float* out_dist, int threads) {
    parallel_for(nq, threads, [&](size_t i) {
        const float* q = queries + i * db->dim;
        static thread_local std::vector<float> tmp;
        if (db->metric == VDB_COSINE) {
            tmp.resize(db->dim);
            normalize(q, tmp.data(), db->dim);
            q = tmp.data();
        }
        db->exact(q, k, allow, out_ids + i * k, out_dist + i * k);
    });
}

size_t vdb_repair(vdb_t* db) { return db->repair(); }

int vdb_save(const vdb_t* db, const char* path) {
    std::string tmp = std::string(path) + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) {
        g_err = "cannot open " + tmp + ": " + strerror(errno);
        return -1;
    }
    Writer w{f};
    uint64_t hdr[8] = {(uint64_t)db->dim, (uint64_t)db->metric, (uint64_t)db->M,
                       (uint64_t)db->efc, db->seed, (uint64_t)db->n,
                       (uint64_t)(int64_t)db->max_level, (uint64_t)db->entry};
    w.put(MAGIC, 8);
    w.put(hdr, sizeof hdr);
    w.put(db->levels.data(), db->n);
    w.put(db->l0, db->n * db->stride);
    for (size_t i = 0; i < db->n; i++)
        if (db->levels[i]) w.put(db->upper[i], (size_t)db->levels[i] * (db->M + 1) * sizeof(u32));
    uint64_t sum = w.h;
    if (fwrite(&sum, 1, 8, f) != 8) w.ok = false;
    if (fflush(f) != 0 || fsync(fileno(f)) != 0) w.ok = false;
    if (fclose(f) != 0) w.ok = false;
    if (!w.ok || rename(tmp.c_str(), path) != 0) {
        g_err = std::string("write failed: ") + strerror(errno);
        remove(tmp.c_str());
        return -1;
    }
    return 0;
}

vdb_t* vdb_load(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        g_err = std::string("cannot open ") + path + ": " + strerror(errno);
        return nullptr;
    }
    auto fail = [&](const char* why, vdb* db) -> vdb_t* {
        g_err = std::string(path) + ": " + why;
        fclose(f);
        delete db;
        return nullptr;
    };
    Reader r{f};
    char magic[8];
    uint64_t hdr[8];
    r.get(magic, 8);
    r.get(hdr, sizeof hdr);
    if (!r.ok || memcmp(magic, MAGIC, 8) != 0) return fail("not a vecdb file", nullptr);
    fseek(f, 0, SEEK_END);
    uint64_t file_size = (uint64_t)ftell(f);
    fseek(f, 8 + sizeof hdr, SEEK_SET);
    if (hdr[0] == 0 || hdr[0] > (1u << 20) || hdr[1] > 1 || hdr[2] < 2 || hdr[2] > 127 ||
        hdr[5] > 0xFFFFFFF0ULL)
        return fail("header values out of range", nullptr);
    vdb* db = new vdb();
    db->dim = (int)hdr[0];
    db->metric = (int)hdr[1];
    db->M = (int)hdr[2];
    db->efc = (int)hdr[3];
    db->seed = hdr[4];
    db->init_layout();
    size_t n = (size_t)hdr[5];
    // Size check before allocating, so a damaged header cannot ask for a huge block.
    if ((uint64_t)n * (db->stride + 1) + 8 + sizeof hdr + 8 > file_size)
        return fail("file is shorter than its header says", db);
    if (!db->reserve(n)) return fail("out of memory", db);
    db->n = n;
    db->max_level = (int)(int64_t)hdr[6];
    db->entry = (u32)hdr[7];
    r.get(db->levels.data(), n);
    r.get(db->l0, n * db->stride);
    if (!r.ok) return fail("truncated", db);
    for (size_t i = 0; i < n; i++) {
        int lv = db->levels[i];
        if (lv > 30) return fail("bad level", db);
        if (lv) {
            size_t bytes = (size_t)lv * (db->M + 1) * sizeof(u32);
            db->upper[i] = (u32*)malloc(bytes);
            r.get(db->upper[i], bytes);
            if (!r.ok) return fail("truncated", db);
        }
    }
    uint64_t want = r.h, got = 0;
    if (fread(&got, 1, 8, f) != 8 || got != want) return fail("checksum mismatch (file damaged)", db);
    // Structure check: every link must point at a real node on a layer that node has.
    if (n && (db->entry >= n || db->max_level != db->levels[db->entry]))
        return fail("bad entry point", db);
    for (size_t i = 0; i < n; i++)
        for (int lv = 0; lv <= db->levels[i]; lv++) {
            u32* l = db->links((u32)i, lv);
            if (l[0] > (u32)(lv == 0 ? db->M0 : db->M)) return fail("bad link count", db);
            for (u32 j = 0; j < l[0]; j++)
                if (l[1 + j] >= n || db->levels[l[1 + j]] < lv) return fail("bad link", db);
        }
    fclose(f);
    return db;
}

void vdb_stats(const vdb_t* db, uint64_t* out) {
    out[0] = (uint64_t)(int64_t)db->max_level;
    out[1] = db->entry;
    uint64_t total = 0;
    for (size_t i = 0; i < db->n; i++) total += db->links0((u32)i)[0];
    out[2] = total;
    std::vector<uint8_t> seen;
    uint64_t reach = db->mark_reachable(seen);
    out[3] = reach;
}

}  // extern "C"
