"""Recall vs speed on a public ann-benchmarks dataset: vecdb vs hnswlib vs FAISS.

Same graph settings for all three (M, ef_construction), same build threads,
queries run one at a time on one thread. Each (library, ef) point is timed
`--repeats` times in rotating order and the best time is kept, which limits
the effect of other programs running on the machine.

  .venv/bin/python bench/bench.py data/sift-128-euclidean.hdf5
"""
import argparse
import json
import os
import platform
import sys
import time

import faiss
import h5py
import hnswlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from vecdb import Index  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--M", type=int, default=16)
ap.add_argument("--efc", type=int, default=200)
ap.add_argument("--threads", type=int, default=os.cpu_count())
ap.add_argument("--nq", type=int, default=2000)
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--limit", type=int, default=0, help="use only the first N base vectors")
ap.add_argument("--out", default="bench/results.json")
a = ap.parse_args()
EFS = [10, 20, 40, 80, 160, 320, 640]
K = 10

with h5py.File(a.dataset) as f:
    base = np.ascontiguousarray(f["train"][: a.limit or None], dtype=np.float32)
    queries = np.ascontiguousarray(f["test"][: a.nq], dtype=np.float32)
    truth = np.asarray(f["neighbors"][: a.nq, :K])
    metric = f.attrs.get("distance", "euclidean")
cos = metric == "angular"
n, dim = base.shape
print(f"{os.path.basename(a.dataset)}: {n} vectors x {dim}, {len(queries)} queries, {metric}")

faiss.omp_set_num_threads(a.threads)
if a.limit:  # the file's answers are for the full set; recompute for a subset
    flat = faiss.IndexFlatIP(dim) if cos else faiss.IndexFlatL2(dim)
    b = base / np.linalg.norm(base, axis=1, keepdims=True) if cos else base
    flat.add(b)
    truth = flat.search(queries / np.linalg.norm(queries, axis=1, keepdims=True) if cos else queries, K)[1]


def recall(ids):
    return float(np.mean([len(set(g) & set(t)) / K for g, t in zip(ids, truth)]))


libs = {}

t = time.perf_counter()
v = Index(dim, "cosine" if cos else "l2", M=a.M, ef_construction=a.efc)
v.add(base, threads=a.threads)
libs["vecdb"] = {"build_s": time.perf_counter() - t,
                 "search": lambda q, ef: v.search(q, K, ef=ef, threads=1)[0]}
print(f"vecdb   built in {libs['vecdb']['build_s']:.1f}s  {v.stats()}")

t = time.perf_counter()
h = hnswlib.Index("cosine" if cos else "l2", dim)
h.init_index(n, M=a.M, ef_construction=a.efc, random_seed=42)
h.add_items(base, num_threads=a.threads)
h.set_num_threads(1)


def h_search(q, ef):
    h.set_ef(ef)
    return h.knn_query(q, K)[0]


libs["hnswlib"] = {"build_s": time.perf_counter() - t, "search": h_search}
print(f"hnswlib built in {libs['hnswlib']['build_s']:.1f}s")

t = time.perf_counter()
fa = faiss.IndexHNSWFlat(dim, a.M, faiss.METRIC_INNER_PRODUCT if cos else faiss.METRIC_L2)
fa.hnsw.efConstruction = a.efc
fbase = base / np.linalg.norm(base, axis=1, keepdims=True) if cos else base
fa.add(fbase)


def f_search(q, ef):
    fa.hnsw.efSearch = ef
    return fa.search(q / np.linalg.norm(q, axis=1, keepdims=True) if cos else q, K)[1]


libs["faiss"] = {"build_s": time.perf_counter() - t, "search": f_search}
print(f"faiss   built in {libs['faiss']['build_s']:.1f}s")

faiss.omp_set_num_threads(1)
results = {name: {"build_s": round(L["build_s"], 2), "points": []} for name, L in libs.items()}
best = {}
for rep in range(a.repeats):
    order = list(libs)[rep % len(libs):] + list(libs)[: rep % len(libs)]
    for ef in EFS:
        for name in order:
            fn = libs[name]["search"]
            ids = None
            t = time.perf_counter()
            for i in range(len(queries)):  # one query per call: measures latency, not batching
                r = fn(queries[i : i + 1], ef)
                if ids is None:
                    ids = np.empty((len(queries), K), dtype=np.int64)
                ids[i] = r[0]
            dt = time.perf_counter() - t
            key = (name, ef)
            if key not in best or dt < best[key][0]:
                best[key] = (dt, recall(ids))
for name in libs:
    for ef in EFS:
        dt, rec = best[(name, ef)]
        results[name]["points"].append({"ef": ef, "recall": round(rec, 4),
                                        "qps": round(len(queries) / dt), "us_per_query": round(dt / len(queries) * 1e6, 1)})

print(f"\n{'ef':>5} | " + " | ".join(f"{n_:^26}" for n_ in libs))
print(f"{'':>5} | " + " | ".join(f"{'recall@10':>10} {'QPS':>7} {'us':>7}" for _ in libs))
for i, ef in enumerate(EFS):
    print(f"{ef:>5} | " + " | ".join(
        f"{results[n_]['points'][i]['recall']:>10.4f} {results[n_]['points'][i]['qps']:>7} {results[n_]['points'][i]['us_per_query']:>7}"
        for n_ in libs))
meta = {"dataset": os.path.basename(a.dataset), "n": n, "dim": dim, "metric": metric, "M": a.M,
        "ef_construction": a.efc, "build_threads": a.threads, "queries": len(queries),
        "machine": platform.processor() + " " + platform.machine(),
        "versions": {"faiss": faiss.__version__, "hnswlib": getattr(hnswlib, "__version__", "?")}}
json.dump({"meta": meta, "results": results}, open(a.out, "w"), indent=1)
print("\nwrote", a.out)
