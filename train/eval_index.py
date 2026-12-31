#!/usr/bin/env python3
"""Does a fine-tuned model make the code search better on a real, already-indexed repo?

Re-embeds every chunk of an existing codesearch index with each model, builds a
fresh vecdb index in memory, and runs the commit-history test (apps/eval_commits.py)
on each. The repo being tested must not be one the model was trained on.

  eval_index.py --name my-repo --models BAAI/bge-small-en-v1.5 models/bge-small-code/final
  eval_index.py --name my-repo --models ... --questions my-questions.jsonl
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "apps"))
sys.path.insert(0, os.path.join(ROOT, "python"))
import codesearch as cs  # noqa: E402
import eval_commits as ec  # noqa: E402
from vecdb import Index  # noqa: E402

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:  # same interface codesearch expects from fastembed
    def __init__(self, model):
        self.model = model

    def query_embed(self, q):
        return [self.model.encode([QUERY_PREFIX + q], normalize_embeddings=True)[0]]


ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--commits", type=int, default=600)
ap.add_argument("--questions", help='instead of commits: a file of hand-written questions, one {"q": ..., "files": [...]} per line')
ap.add_argument("--max-len", type=int, default=256)
ap.add_argument("--out", help="where to write the numbers (default: next to the index, outside the repo)")
ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = ap.parse_args()

con, d = cs.db_open(a.name)
rows = con.execute("select id, path, body from chunks where alive=1 order by id").fetchall()
if [r[0] for r in rows] != list(range(len(rows))):
    sys.exit("this index has retired chunks; run  codesearch.py index <repo> --rebuild  first")
repo = con.execute("select v from info where k='repo'").fetchone()[0]
if a.questions:
    cases = [(c["q"], set(c["files"])) for c in map(json.loads, open(a.questions))]
else:
    cases = ec.build_cases(con, repo, a.commits)
print(f"{a.name}: {len(rows)} chunks, {len(cases)} test {'questions' if a.questions else 'commits'}", flush=True)
texts = [f"{p}\n{b}" for _, p, b in rows]
out_path = a.out or os.path.join(d, "results_questions.json" if a.questions else "results_models.json")
results = json.load(open(out_path)) if os.path.exists(out_path) else {}
for name in a.models:
    if name in results:
        print(name, "already scored, skipping")
        continue
    m = SentenceTransformer(name, device=a.device)
    m.max_seq_length = a.max_len
    # Embeddings are cached on disk, keyed by model files + chunk count, so a restart does not redo them.
    stamp = name if not os.path.isdir(name) else name + str(os.path.getmtime(os.path.join(name, "model.safetensors")))
    cache = os.path.join(d, f"vecs_{hashlib.sha1((stamp + str(len(texts)) + str(a.max_len)).encode()).hexdigest()[:12]}.npy")
    if os.path.exists(cache):
        vecs = np.load(cache)
    else:
        vecs = m.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        np.save(cache + ".tmp.npy", vecs)
        os.replace(cache + ".tmp.npy", cache)
    idx = Index(vecs.shape[1], "cosine", M=16, ef_construction=200)
    idx.add(vecs)
    # Keyword search does not depend on the model, so it is scored once, alongside the first one.
    res, _ = ec.score(con, idx, Embedder(m), cases, modes=("keyword", "vector", "hybrid") if a.questions and not results else ("vector", "hybrid"))
    results[name] = res
    print("\n" + name)
    ec.show(res)
    json.dump(results, open(out_path, "w"), indent=1)
print("\nwrote", out_path)
