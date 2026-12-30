// vecdb: a small vector index (exact scan + HNSW graph) with a C interface.
// The C interface is what Python (ctypes) and any other language talks to.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vdb vdb_t;

enum { VDB_L2 = 0, VDB_COSINE = 1 };

// Create an empty HNSW index.
//   dim: vector length. metric: VDB_L2 (squared distance) or VDB_COSINE (1 - cosine).
//   M: links per node above the bottom layer (bottom layer keeps 2*M).
//   ef_construction: how many candidates the build keeps while linking a new node.
vdb_t* vdb_create(int dim, int metric, int M, int ef_construction, uint64_t seed);
void vdb_free(vdb_t* db);

// Append n vectors (row-major, n*dim floats). Ids are assigned in order: the first
// vector ever added is id 0. Returns the id of the first vector added in this call.
// Not safe to call while searches are running.
int64_t vdb_add(vdb_t* db, const float* data, size_t n, int threads);

// Make sure every stored vector can be reached by a search (see README, "orphans").
// vdb_add already runs this after any batch that is at least 5% of the index;
// call it yourself after many small adds. Returns how many vectors it had to re-link.
size_t vdb_repair(vdb_t* db);

size_t vdb_size(const vdb_t* db);
int vdb_dim(const vdb_t* db);
int vdb_metric(const vdb_t* db);

// Search nq queries for their k nearest stored vectors.
//   ef: size of the candidate list (>= k). Bigger = more accurate, slower.
//   allow: optional bitset with one bit per id (bit i of byte i/8); only ids whose
//          bit is set can be returned. Pass NULL to allow everything.
// Results: out_ids[nq*k], out_dist[nq*k], nearest first. Unfilled slots get id -1.
void vdb_search(const vdb_t* db, const float* queries, size_t nq, int k, int ef,
                const uint8_t* allow, int64_t* out_ids, float* out_dist, int threads);

// Exact search over the same stored vectors (checks every one). Used as the
// reference answer and for small collections.
void vdb_search_exact(const vdb_t* db, const float* queries, size_t nq, int k,
                      const uint8_t* allow, int64_t* out_ids, float* out_dist, int threads);

// Save to / load from one file. Save writes a temp file, syncs it, then renames,
// so a crash never leaves a half-written index under the real name.
// Return 0 on success; vdb_load returns NULL on failure (see vdb_last_error).
int vdb_save(const vdb_t* db, const char* path);
vdb_t* vdb_load(const char* path);
const char* vdb_last_error(void);

// Graph facts for tests and the README: fills out[0..3] with
// {max level, entry point id, total bottom-layer links, nodes reachable from entry on layer 0}.
void vdb_stats(const vdb_t* db, uint64_t* out);

#ifdef __cplusplus
}
#endif
