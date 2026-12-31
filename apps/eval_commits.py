#!/usr/bin/env python3
"""How often does the search find the right file? Uses the repo's own history as the test.

Each past commit gives a free question-and-answer pair: the commit message says
what was changed ("fix sleep score rounding") and the commit records which files
were touched. We search for the message and count a hit when one of those files
shows up in the top results.

  eval_commits.py --name some-repo [--commits 400]
"""
import argparse
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codesearch as cs  # noqa: E402


def build_cases(con, repo, commits):
    """[(question, {files the commit changed})] from the repo's recent history."""
    indexed = {r[0] for r in con.execute("select path from files")}
    log = subprocess.run(["git", "-C", repo, "log", "--no-merges", f"-n{commits}", "--name-only",
                          "--format=%x01%s"], capture_output=True, text=True, check=True).stdout
    cases = []
    for block in log.split("\x01")[1:]:
        lines = [ln for ln in block.split("\n") if ln.strip()]
        subject, files = lines[0], [f for f in lines[1:] if f in indexed]
        q = re.sub(r"\(#\d+\)|^\w+(\([^)]*\))?!?:\s*", "", subject).strip()  # drop "fix(ios):" and "(#12)"
        if 1 <= len(files) <= 5 and len(q.split()) >= 4:
            cases.append((q, set(files)))
    return cases


def score(con, idx, emb, cases, modes=("keyword", "vector", "hybrid")):
    """{mode: {top1, top5, top10, mrr}} plus the hybrid misses."""
    out, misses = {}, []
    for mode in modes:
        h1 = h5 = h10 = 0
        rr = 0.0
        for q, want in cases:
            files = []
            for cid, _ in cs.search(con, idx, emb, q, k=80, mode=mode, pool=80):
                p = con.execute("select path from chunks where id=?", (cid,)).fetchone()[0]
                if p not in files:
                    files.append(p)
            rank = next((i for i, p in enumerate(files[:10]) if p in want), None)
            if rank is None:
                if mode == "hybrid":
                    misses.append((q, sorted(want), files[:3]))
                continue
            h1 += rank == 0
            h5 += rank < 5
            h10 += 1
            rr += 1 / (rank + 1)
        n = max(len(cases), 1)
        out[mode] = {"top1": h1 / n, "top5": h5 / n, "top10": h10 / n, "mrr": rr / n}
    return out, misses


def show(results):
    print(f"\n{'mode':<9} {'top 1':>6} {'top 5':>6} {'top 10':>7} {'MRR':>6}")
    for mode, r in results.items():
        print(f"{mode:<9} {r['top1']:>6.0%} {r['top5']:>6.0%} {r['top10']:>7.0%} {r['mrr']:>6.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--commits", type=int, default=400)
    ap.add_argument("--show", type=int, default=0, help="print this many example misses")
    a = ap.parse_args()
    name = a.name or cs.default_name()
    con, idx = cs.open_index(name)
    repo = con.execute("select v from info where k='repo'").fetchone()[0]
    cases = build_cases(con, repo, a.commits)
    print(f"{name}: {len(cases)} usable commits out of the last {a.commits} "
          f"(kept: 1-5 indexed files changed, message of 4+ words)")
    results, misses = score(con, idx, cs.embedder(), cases)
    show(results)
    for q, want, got in misses[: a.show]:
        print(f"\nMISS: {q}\n  wanted: {want}\n  got:    {got}")


if __name__ == "__main__":
    main()
