#!/usr/bin/env python3
"""Compare the base and fine-tuned models on repos neither has been trained on.

Take N held-out (commit message, changed code) pairs. For each message, rank all N
code chunks by similarity and see where its own chunk lands.

  eval_pairs.py --pairs data/pairs_test.jsonl --models BAAI/bge-small-en-v1.5 models/bge-small-code/final
"""
import argparse
import json
import os
import random

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
ap = argparse.ArgumentParser()
ap.add_argument("--pairs", default="data/pairs_test.jsonl")
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--n", type=int, default=3000)
ap.add_argument("--max-len", type=int, default=256)
ap.add_argument("--out", default="train/results_pairs.json")
ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = ap.parse_args()

rows = [json.loads(line) for line in open(a.pairs)]
random.Random(1).shuffle(rows)
seen, keep = set(), []
for r in rows:  # one pair per commit, so a message has exactly one right answer
    if r["sha"] not in seen:
        seen.add(r["sha"])
        keep.append(r)
rows = keep[: a.n]
print(f"{len(rows)} held-out pairs from {sorted({r['repo'] for r in rows})}")
results = {}
print(f"\n{'model':<40} {'top 1':>6} {'top 5':>6} {'top 10':>7} {'MRR':>6}")
for name in a.models:
    m = SentenceTransformer(name, device=a.device)
    m.max_seq_length = a.max_len
    q = m.encode([QUERY_PREFIX + r["q"] for r in rows], batch_size=32, normalize_embeddings=True)
    p = m.encode([r["p"] for r in rows], batch_size=32, normalize_embeddings=True)
    sims = q @ p.T
    rank = (sims > np.diag(sims)[:, None]).sum(axis=1)  # how many chunks beat the right one
    res = {"top1": float((rank < 1).mean()), "top5": float((rank < 5).mean()),
           "top10": float((rank < 10).mean()), "mrr": float((1 / (rank + 1)).mean())}
    per_repo = {}
    for repo in sorted({r["repo"] for r in rows}):
        sel = np.array([r["repo"] == repo for r in rows])
        per_repo[repo] = {"n": int(sel.sum()), "top1": float((rank[sel] < 1).mean()),
                          "top10": float((rank[sel] < 10).mean())}
    res["per_repo"] = per_repo
    results[name] = res
    print(f"{name[-40:]:<40} {res['top1']:>6.1%} {res['top5']:>6.1%} {res['top10']:>7.1%} {res['mrr']:>6.3f}", flush=True)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump({"n": len(rows), "results": results}, open(a.out, "w"), indent=1)
print("wrote", a.out)
