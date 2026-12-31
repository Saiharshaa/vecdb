#!/usr/bin/env python3
"""Plain-English search over a git repo, running entirely on this machine.

  codesearch.py index ~/some-repo          # build or refresh the index
  codesearch.py ask "where do we refresh the login token?"
  codesearch.py ask "sleep score" --path SwiftUI/ -k 5

How it works: each tracked text file is cut into overlapping chunks. A small local
model turns every chunk into a vector ("embedding"); vecdb finds the chunks whose
vectors sit closest to the question's vector. A keyword search (SQLite FTS5) runs
alongside, and the two ranked lists are merged, because code search needs both:
meaning ("where is sign-in handled") and exact names ("HealthKitManager").

Nothing leaves the machine: the model runs locally and the index lives in ~/.vecdb.
"""
import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from vecdb import Index  # noqa: E402

HOME = os.path.expanduser(os.environ.get("VECDB_HOME", "~/.vecdb"))
MODEL = "BAAI/bge-small-en-v1.5"
TEXT_EXT = {".kt", ".kts", ".swift", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".py", ".java",
            ".md", ".mdx", ".txt", ".sh", ".sql", ".yml", ".yaml", ".rules", ".html", ".css", ".go",
            ".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".rb", ".toml", ".gradle", ".graphql", ".proto"}
SKIP_NAME = re.compile(r"(^|/)(\.env[^/]*|.*secret.*|.*credential.*|.*\.lock|package-lock\.json|"
                       r".*\.min\.js|.*\.xcconfig|.*\.plist|.*\.pem|.*\.key)$", re.I)
SKIP_DIR = re.compile(r"(^|/)(node_modules|Pods|build|dist|\.git|vendor|Vendor|__snapshots__)/")
MAX_BYTES = 400_000
CHUNK_LINES, OVERLAP, MAX_CHARS = 40, 8, 1200
KEYWORD_WEIGHT = float(os.environ.get("VECDB_KW", "1.0"))  # how much the keyword list counts in the merge
SAVE_EVERY = 1500  # chunks per saved batch: a stopped run picks up from the last batch


def db_open(name):
    d = os.path.join(HOME, name)
    os.makedirs(d, exist_ok=True)
    con = sqlite3.connect(os.path.join(d, "meta.db"))
    con.executescript("""
      create table if not exists info(k text primary key, v text);
      create table if not exists files(path text primary key, sha text);
      create table if not exists chunks(id integer primary key, path text, l0 int, l1 int,
                                        body text, alive int default 1);
      create index if not exists chunks_path on chunks(path);
      create virtual table if not exists fts using fts5(body, path, tokenize='unicode61');
    """)
    return con, d


def tracked_files(repo):
    out = subprocess.run(["git", "-C", repo, "ls-files", "-z"], capture_output=True, check=True).stdout
    for p in out.decode("utf-8", "replace").split("\0"):
        if not p or SKIP_NAME.search(p) or SKIP_DIR.search(p):
            continue
        if os.path.splitext(p)[1].lower() not in TEXT_EXT:
            continue
        full = os.path.join(repo, p)
        try:
            if os.path.islink(full) or not 0 < os.path.getsize(full) <= MAX_BYTES:
                continue
            raw = open(full, "rb").read()
        except OSError:
            continue
        if b"\0" in raw:
            continue
        yield p, raw


def chunks_of(text):
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        j, size = i, 0
        while j < len(lines) and j - i < CHUNK_LINES and size + len(lines[j]) + 1 <= MAX_CHARS:
            size += len(lines[j]) + 1
            j += 1
        if j == i:  # one very long line: take a slice of it
            j = i + 1
        body = "\n".join(lines[i:j])[:MAX_CHARS]
        if body.strip():
            yield i + 1, j, body
        if j >= len(lines):
            break
        i = max(j - OVERLAP, i + 1)


# Split camelCase and snake_case so "refreshAuthToken" also matches "refresh token".
def spread(s):
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    return re.sub(r"[_\-./]", " ", s)


def embedder(fast=True):
    """Load the local embedding model.

    On a Mac the model runs through CoreML (GPU / neural engine): measured 33 chunks
    a second against 3 on the CPU on an M5. Falls back to the CPU anywhere else.
    """
    import logging

    from fastembed import TextEmbedding
    logging.getLogger("fastembed").setLevel(logging.WARNING)
    try:
        from loguru import logger
        logger.remove()
    except ImportError:
        pass
    if fast and sys.platform == "darwin" and not os.environ.get("VECDB_CPU"):
        try:
            return TextEmbedding(MODEL, providers=["CoreMLExecutionProvider"])
        except Exception as e:  # noqa: BLE001
            print(f"CoreML unavailable ({e}); using the CPU", file=sys.stderr)
    return TextEmbedding(MODEL)


def cmd_index(a):
    repo = os.path.abspath(os.path.expanduser(a.repo))
    name = a.name or os.path.basename(repo)
    con, d = db_open(name)
    ipath = os.path.join(d, "index.vdb")
    if a.rebuild:
        con.executescript("delete from files; delete from chunks; delete from fts;")
        if os.path.exists(ipath):
            os.remove(ipath)
    con.execute("insert or replace into info values('repo', ?)", (repo,))
    con.execute("insert or replace into info values('model', ?)", (MODEL,))
    old = dict(con.execute("select path, sha from files"))
    seen, todo = set(), []
    for p, raw in tracked_files(repo):
        seen.add(p)
        sha = hashlib.sha1(raw).hexdigest()
        if old.get(p) != sha:
            todo.append((p, sha, raw.decode("utf-8", "replace")))
    gone = [p for p in old if p not in seen]
    # Changed and deleted files: mark their old chunks dead. The vectors stay in the
    # index but are masked out of every search (vecdb's allow-filter).
    for p in gone + [t[0] for t in todo]:
        ids = [r[0] for r in con.execute("select id from chunks where path=? and alive=1", (p,))]
        con.executemany("delete from fts where rowid=?", [(i,) for i in ids])
        con.execute("update chunks set alive=0, body='' where path=?", (p,))
    con.executemany("delete from files where path=?", [(p,) for p in gone])

    con.commit()
    # Source code first, long documents last, so the useful part is searchable early.
    todo.sort(key=lambda t: (t[0].endswith((".md", ".mdx", ".txt", ".html")), t[0]))
    plan = [(p, sha, list(chunks_of(text))) for p, sha, text in todo]
    total_chunks = sum(len(c) for _, _, c in plan)
    print(f"{name}: {len(seen)} files tracked, {len(todo)} new or changed, {len(gone)} removed, "
          f"{total_chunks} chunks to embed", flush=True)
    idx = Index.load(ipath) if os.path.exists(ipath) else None
    emb = embedder() if total_chunks else None
    t, done, i = time.time(), 0, 0
    while i < len(plan):
        group, size = [], 0
        while i < len(plan) and (not group or size + len(plan[i][2]) <= SAVE_EVERY):
            group.append(plan[i])
            size += len(plan[i][2])
            i += 1
        rows = [(p, l0, l1, body) for p, _, cs_ in group for l0, l1, body in cs_]
        if rows:
            vecs = np.asarray(list(emb.embed([f"{p}\n{body}" for p, _, _, body in rows], batch_size=16)),
                              dtype=np.float32)
            if idx is None:
                idx = Index(vecs.shape[1], "cosine", M=16, ef_construction=200)
            first = idx.add(vecs)  # ids come from the index, so the two stores cannot drift apart
            con.executemany("insert into chunks(id, path, l0, l1, body) values(?,?,?,?,?)",
                            [(first + j, *r) for j, r in enumerate(rows)])
            con.executemany("insert into fts(rowid, body, path) values(?,?,?)",
                            [(first + j, spread(r[3]), spread(r[0])) for j, r in enumerate(rows)])
            idx.repair()
            idx.save(ipath)
        con.executemany("insert or replace into files values(?,?)", [(p, sha) for p, sha, _ in group])
        con.commit()
        done += len(rows)
        rate = done / max(time.time() - t, 1e-9)
        print(f"  {done}/{total_chunks} chunks  {rate:.0f}/s  about {(total_chunks - done) / max(rate, 1e-9) / 60:.1f} min left",
              flush=True)
    alive, total = con.execute("select coalesce(sum(alive), 0), count(*) from chunks").fetchone()
    print(f"done: {alive} live chunks ({total - alive} retired) in {d}")
    if total and (total - alive) / total > 0.3:
        print("more than 30% of the index is retired chunks; run again with --rebuild to compact it")


FTS_STOP = set("a an and are as at be by do does for from how i in is it of on or the to we what when "
               "where which who why with can should our us that this there get gets".split())


def keyword_hits(con, q, limit, path):
    words = [w for w in re.findall(r"[A-Za-z0-9]+", spread(q)) if w.lower() not in FTS_STOP and len(w) > 1]
    if not words:
        return []
    expr = " OR ".join(f'"{w}"' for w in words)
    sql = "select rowid from fts where fts match ? order by bm25(fts, 1.0, 3.0) limit ?"
    ids = [r[0] for r in con.execute(sql, (expr, limit * (10 if path else 1)))]
    if path:
        keep = {r[0] for r in con.execute(
            f"select id from chunks where id in ({','.join(map(str, ids)) or 'null'}) and path like ?",
            (path + "%",))}
        ids = [i for i in ids if i in keep][:limit]
    return ids


def search(con, idx, emb, q, k=8, path=None, mode="hybrid", pool=60):
    """Return [(chunk id, score)] best first. mode: hybrid | vector | keyword."""
    vec_ids, kw_ids = [], []
    if mode != "keyword":
        where = "alive=1" + (" and path like ?" if path else "")
        allow = np.fromiter((r[0] for r in con.execute(f"select id from chunks where {where}",
                                                       (path + "%",) if path else ())), dtype=np.int64)
        allow = allow[allow < len(idx)]  # an index refresh may be running alongside
        if len(allow):
            qv = np.asarray(list(emb.query_embed(q))[0], dtype=np.float32)
            everything = len(allow) == len(idx)
            ids, _ = idx.search(qv, k=min(pool, len(allow)), ef=max(200, pool),
                                allow=None if everything else allow)
            vec_ids = [int(i) for i in ids[0] if i >= 0]
    if mode != "vector":
        kw_ids = keyword_hits(con, q, pool, path)
    # Reciprocal rank fusion: a chunk scores 1/(60+rank) in each list it appears in.
    score = {}
    for lst, weight in ((vec_ids, 1.0), (kw_ids, KEYWORD_WEIGHT)):
        for rank, i in enumerate(lst):
            score[i] = score.get(i, 0.0) + weight / (60 + rank)
    return sorted(score.items(), key=lambda t: -t[1])[:k]


def open_index(name):
    con, d = db_open(name)
    ipath = os.path.join(d, "index.vdb")
    if not os.path.exists(ipath):
        sys.exit(f"no index called '{name}' yet: run  codesearch.py index <repo>")
    return con, Index.load(ipath)


def default_name():
    names = [n for n in sorted(os.listdir(HOME)) if os.path.exists(os.path.join(HOME, n, "index.vdb"))] \
        if os.path.isdir(HOME) else []
    if len(names) == 1:
        return names[0]
    sys.exit("pass --name (indexes: " + (", ".join(names) or "none yet") + ")")


def cmd_ask(a):
    name = a.name or default_name()
    con, idx = open_index(name)
    repo = con.execute("select v from info where k='repo'").fetchone()[0]
    t = time.time()
    emb = embedder(fast=False) if a.mode != "keyword" else None  # one short question: CPU is quickest to start
    t_model = time.time() - t
    t = time.time()
    hits = search(con, idx, emb, a.question, a.k if a.all else a.k * 6, a.path, a.mode)
    t_search = time.time() - t
    # Several chunks of one file often rank together; show each file once, best chunk first.
    shown = set()
    found = []
    for cid, score in hits:
        path, l0, l1, body = con.execute("select path, l0, l1, body from chunks where id=?", (cid,)).fetchone()
        if not a.all and (path in shown or len(shown) >= a.k):
            continue
        shown.add(path)
        lines = [ln for ln in body.split("\n") if ln.strip()][: a.lines]
        found.append({"path": path, "from": l0, "to": l1, "lines": [ln[:150] for ln in lines]})
        if not a.json:
            print(f"\n{os.path.join(repo, path)}:{l0}  (lines {l0}-{l1})")
            for ln in lines:
                print("    " + ln[:150])
    if a.json:  # for other programs (the chat plugin); paths are relative to the repo
        print(json.dumps({"hits": found, "chunks": len(idx), "ms": round(t_search * 1000)}))
        return
    print(f"\n{len(idx)} chunks searched in {t_search * 1000:.0f} ms (model load {t_model:.1f} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index", help="build or refresh the index for a git repo")
    p.add_argument("repo")
    p.add_argument("--name", help="index name (default: the repo folder's name)")
    p.add_argument("--rebuild", action="store_true", help="throw the old index away first")
    p.set_defaults(fn=cmd_index)
    p = sub.add_parser("ask", help="search an index with a plain-English question")
    p.add_argument("question")
    p.add_argument("--name")
    p.add_argument("-k", type=int, default=8, help="how many results")
    p.add_argument("--path", help="only search files under this folder, e.g. SwiftUI/")
    p.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default="hybrid")
    p.add_argument("--lines", type=int, default=6, help="lines of each result to show")
    p.add_argument("--all", action="store_true", help="show every matching chunk, not one per file")
    p.add_argument("--json", action="store_true", help="print the results as JSON")
    p.set_defaults(fn=cmd_ask)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
