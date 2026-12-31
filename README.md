# vecdb

A small vector database written from scratch in C++, and a code-search tool built on it that I use on a real codebase.

A vector database stores items as lists of numbers ("vectors") and answers one question fast: *which stored vectors are closest to this one?* That is the engine behind "search by meaning": a model turns text into vectors so that similar text lands close together, and the database finds the neighbours.

**What is here**

| Part | What it is |
|---|---|
| `src/vecdb.cpp` | The engine: an HNSW graph index plus an exact scan, about 770 lines of C++17 with no dependencies |
| `python/vecdb.py` | Python wrapper (numpy in, numpy out) |
| `apps/codesearch.py` | Plain-English search over any git repo, running fully on your own machine |
| `apps/eval_commits.py` | Scores the search using the repo's own commit history as the answer key |
| `bench/bench.py` | Speed and accuracy against FAISS and hnswlib on a public dataset |
| `tests/` | 23 tests, plus a stress run under the thread and memory checkers |

## Why I built it

I look after a codebase of about 2,400 source files across iOS, Android and a backend, most of which I did not write. `grep` only finds a thing if you already know what it is called. I wanted to ask "where do we handle a failed sign-in?" and get the file and line.

Company code should not be pasted into a hosted search service, so everything runs locally: the embedding model, the index and the search.

## Results

### 1. Engine speed and accuracy (public data)

SIFT1M from ann-benchmarks: 1,000,000 vectors of 128 numbers, 2,000 queries, top 10. All three libraries get the same graph settings (M = 16, ef_construction = 200), build on 10 threads, and answer one query at a time on one thread. Apple M5, best of 3 runs. "Recall" is the share of the true 10 nearest that came back.

| ef | vecdb recall | vecdb queries/s | hnswlib recall | hnswlib queries/s | FAISS recall | FAISS queries/s |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.685 | 19,016 | 0.684 | 11,881 | 0.689 | 21,482 |
| 20 | 0.818 | 13,551 | 0.820 | 7,800 | 0.825 | 13,804 |
| 40 | 0.917 | 8,323 | 0.916 | 4,737 | 0.921 | 8,833 |
| 80 | 0.969 | 5,311 | 0.969 | 2,503 | 0.975 | 4,220 |
| 160 | 0.991 | 2,602 | 0.992 | 1,412 | 0.993 | 2,410 |
| 320 | 0.998 | 1,810 | 0.998 | 782 | 0.998 | 1,117 |
| 640 | 0.999 | 875 | 0.999 | 426 | 0.999 | 382 |

| | vecdb | hnswlib | FAISS |
|---|---:|---:|---:|
| Build time, 1M vectors | 105 s | 187 s | 87 s |
| Stored vectors a search can never reach | 0 | not checked | not checked |

What this says, and what it does not:

- **Against hnswlib:** same accuracy at every setting, 1.6 to 2.3 times the query speed, and a build 1.8 times faster.
- **Against FAISS:** roughly level. FAISS is a little more accurate at the same `ef` (0.975 against 0.969 at ef 80) and 5 to 13% faster at ef 40 and below. vecdb is faster from ef 80 up (1.3 times at 80, 1.6 times at 320). FAISS builds 17% faster.
- The machine was also running other jobs, so treat differences under about 10% as noise. An earlier run taken while another of my own jobs was active gave visibly worse and non-monotonic timings, and I threw it away.
- One dataset, one machine. FAISS also offers compressed indexes that use far less memory, which vecdb does not have.

Raw numbers: `bench/results.json`.

**The same test on a Linux server went the other way.** 4-core AMD EPYC cloud VM, first 300,000 vectors, 4 build threads, best of 3:

| ef | vecdb recall | vecdb queries/s | hnswlib recall | hnswlib queries/s | FAISS recall | FAISS queries/s |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.742 | 8,785 | 0.734 | 14,156 | 0.738 | 14,052 |
| 40 | 0.945 | 4,575 | 0.945 | 5,720 | 0.946 | 5,782 |
| 160 | 0.997 | 1,425 | 0.995 | 1,862 | 0.997 | 1,911 |
| 640 | 0.9998 | 475 | 0.997 | 563 | 0.9998 | 595 |

Here vecdb is the slowest of the three: about 0.6 times their speed at ef 10 and 0.8 times from ef 80 up. Build times are level (53 to 55 s). What I know about why:

- The first Linux run used a plain fallback loop for the distance maths, because I had only hand-written the ARM (NEON) version. Adding an AVX2 version gained 8 to 17%, not enough to close the gap.
- The gap is widest where queries are cheapest (ef 10), which points at fixed cost per call. vecdb is called through Python `ctypes`, the other two through compiled bindings. I have not yet measured that overhead separately, so this is a suspicion, not a finding.
- So the fair summary across both machines: **accuracy matches the established libraries everywhere; speed is ahead of hnswlib on Apple silicon and behind both on x86.** The Mac numbers alone would have flattered it.

Raw numbers: `bench/results_linux_300k.json`. All 23 tests and both sanitizer runs also pass on Linux (ThreadSanitizer needs `setarch -R ./build/stress_tsan` on recent kernels).

### 2. Does the code search find the right file? (private codebase)

The index covers 2,437 files (42,547 chunks) of a private iOS, Android and backend codebase. A search takes about 0.1 s once the model is loaded.

For an answer key I used the repo's own history. Each commit pairs a message ("fix sleep score rounding") with the files it changed. I searched for the message and counted a hit if one of those files came back. 352 of the last 600 commits qualified (1 to 5 indexed files changed, message of 4 or more words).

| Search mode | Right file ranked 1st | In top 5 | In top 10 |
|---|---:|---:|---:|
| Keywords only (SQLite FTS5) | 55% | 75% | 79% |
| Vectors only (vecdb) | 39% | 65% | 73% |
| Both merged | 49% | 74% | 82% |

The honest reading: **on this test, plain keyword search beats vector search**, and merging the two only wins at top 10. Commit messages are written by people who already know the names in the code, which favours keywords. The case vector search is meant for, a question from someone who does not know the names, is not what this test measures. Section 4 measures it, and there the result flips. The embedding model is also a small general-purpose one (`bge-small-en-v1.5`), not one trained on code.

Two practical findings from building it:

- **Embedding is the slow part, not the database.** Running the model on the CPU managed 3 chunks a second (over 3 hours for this repo). Through CoreML on the same laptop it ran at 36 a second (20 minutes). Building the vector index over the finished embeddings takes seconds.
- **Save as you go.** The first version embedded everything and saved at the end, so stopping it lost everything. It now saves every 1,500 chunks and a rerun only re-reads files whose contents changed.


### 3. Does training the embedding model on code help?

The search above uses a small general-purpose model. I fine-tuned it on 30,426 pairs of commit message and changed code from 11 open-source app repos (Swift, Kotlin, TypeScript): 950 steps, batch of 32, about 40 minutes on a laptop GPU. Each step teaches the model to pick the right code for a message out of the other 31 in the batch. Code is in `train/`.

**Three open-source repos kept out of training** (3,000 commit messages, each searching among 3,000 pieces of code):

| Model | Right code ranked 1st | In top 5 | In top 10 |
|---|---:|---:|---:|
| `bge-small-en-v1.5` as downloaded | 18% | 35% | 43% |
| After fine-tuning | 24% | 46% | 54% |

All three repos improved (`train/results_pairs.json` has the split).

**The private codebase from section 2** (same 352 commits; none of its code was in the training data):

| Model | Search mode | Right file ranked 1st | In top 5 | In top 10 |
|---|---|---:|---:|---:|
| As downloaded | Vectors only | 41% | 67% | 74% |
| After fine-tuning | Vectors only | 46% | 68% | 75% |
| As downloaded | Both merged | 48% | 75% | 83% |
| After fine-tuning | Both merged | 52% | 76% | 84% |

The honest reading: the gain carries over to code the model never saw, but on the private codebase it is small. Top 1 rose 5 points for vectors, which is 19 more commits out of 352, and top 5 and top 10 barely moved. Keywords alone (55% top 1) still beat every row here. One training run with one seed, so I would not read much into differences of a point or two. The "as downloaded" row differs slightly from section 2 (41% against 39%) because this test ran the model through PyTorch and section 2 through ONNX.

### 4. Questions from someone who does not know the names

Sections 2 and 3 use commit messages as the questions, and their authors already knew the names in the code. So I ran the test that vector search is meant for. I drew 57 source files at random from the same private codebase (spread across Android, iOS, the backend and the admin site, with tests and generated files left out) and wrote one question for each the way a newcomer would ask it, describing what the code does without using its names. For example: "how do we record how long someone stayed on each screen". The file the question was written from is the only right answer.

| Search | Right file ranked 1st | In top 5 | In top 10 |
|---|---:|---:|---:|
| Keywords only | 19% | 60% | 74% |
| Vectors only, model as downloaded | 21% | 56% | 68% |
| Both merged, model as downloaded | 30% | 74% | 86% |
| Vectors only, fine-tuned model | 33% | 70% | 84% |
| Both merged, fine-tuned model | 42% | 75% | 93% |

The honest reading: the picture flips. Keywords lose their lead once the question stops using the code's own words, merging the two beats either alone, and the fine-tuned model helps far more here than it did on commit messages. The limits are real, though. There are only 57 questions, so one question is nearly 2 points and the top-1 gaps between neighbouring rows are 1 to 7 questions. The questions were written by an AI assistant that had just read the code, and although it avoided the identifiers, some of its wording will have leaked from what it read. And a second file that also answers the question counts as a miss. The questions quote private code, so they are not in this repo; `train/eval_index.py --questions` runs the same test on any question file.

The search tool still uses the downloaded model; the fine-tuned one is not wired in.


## How the engine works

**The graph (HNSW).** Checking every stored vector is exact but slow. HNSW instead links each vector to a handful of its near neighbours and searches by walking: start somewhere, keep stepping to whichever linked vector is closer to the query, stop when no step improves. A few sparse upper layers act as express lanes so the walk starts near the right area. One setting, `ef`, trades speed for accuracy: it is how many candidates the walk keeps in play.

**Design choices**

- **Links and vector stored side by side.** Each bottom-layer node is one fixed-size record: link count, link slots, then the vector. Visiting a node costs one memory fetch instead of two, and the next node's record is prefetched while the current distance is computed.
- **Hand-written distance loops.** NEON on ARM and AVX2 on x86, with several accumulators per loop so the CPU can overlap the multiply-adds. A portable fallback covers anything else.
- **No allocation per query.** The two heaps a search needs live in per-thread buffers that are reused.
- **Parallel build without deadlock.** Each node has a one-byte spinlock. A thread never holds two at once: it writes the new node's links, releases, then updates each neighbour in turn. The level of each node comes from a hash of its id, so it does not depend on thread timing.
- **Filtered search.** A bitset says which ids may be returned. The walk still passes *through* disallowed nodes, so a narrow filter cannot cut the graph into islands. The code-search tool uses this for "only under `SwiftUI/`" and to hide chunks from files that have since changed.
- **Crash-safe file.** Save writes a temporary file, syncs it, then renames it over the old one. Load verifies a checksum and then checks every link points at a real node, so a damaged file is refused instead of crashing later.

**A bug worth describing: orphans.** My first test run showed 2 or 3 vectors in 20,000 that no search could ever return. When a node's link list is full, adding a new link trims an old one, and sometimes that was the *last* link pointing at some node. The node is still stored, just unreachable. This is a known property of HNSW, and the usual libraries accept it. vecdb repairs it: after a build it walks the graph from the entry point, and for each node it cannot reach, it searches for that node's vector and links it from the nearest node found. The tests assert that every stored vector is reachable.

## What it does not do

- No deletes inside the engine. The code-search tool retires old chunks with the filter and tells you to rebuild once 30% of the index is retired.
- The whole index sits in memory. Fine for millions of vectors, not billions.
- No compression (quantisation) of vectors, which is how the large systems fit in memory.
- One process at a time. There is no server, replication or write-ahead log.

## Run it

```sh
make                      # builds build/libvecdb.dylib (or .so on Linux)
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python numpy pytest h5py faiss-cpu hnswlib fastembed
make test                 # 23 tests
make check                # stress test under ThreadSanitizer and AddressSanitizer

# benchmark (downloads 500 MB)
curl -L -o data/sift-128-euclidean.hdf5 http://ann-benchmarks.com/sift-128-euclidean.hdf5
.venv/bin/python bench/bench.py data/sift-128-euclidean.hdf5

# code search
.venv/bin/python apps/codesearch.py index ~/some-repo
.venv/bin/python apps/codesearch.py ask "where is the login token refreshed?"
.venv/bin/python apps/eval_commits.py --name some-repo
```

`apps/hermes-plugin/` is a small plugin for the [Hermes](https://github.com/NousResearch/hermes-agent) chat agent: sending `code: where is the login token refreshed` from a phone runs the search on the server and replies with the files, without passing the code through a chat model.

```python
from vecdb import Index
idx = Index(dim=384, metric="cosine")
idx.add(vectors)                      # numpy array, one row per item; ids count up from 0
ids, dist = idx.search(query, k=10, ef=64)
ids, dist = idx.search(query, k=10, allow=[3, 17, 42])   # only these ids may come back
idx.save("my.vdb"); idx = Index.load("my.vdb")
```
