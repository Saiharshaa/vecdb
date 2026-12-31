#!/bin/sh
# Whole fine-tuning run, safe to start twice: every stage skips itself if its output exists.
#   train/overnight.sh [index-name-to-test-on]
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
BASE=BAAI/bge-small-en-v1.5
OUT=models/bge-small-code
mkdir -p data models

# 1) training pairs are built on the server (network + disk heavy, no GPU needed)
if [ ! -s data/pairs_train.jsonl ] || [ ! -s data/pairs_test.jsonl ]; then
  rsync -az hermes:vecdb/data/pairs_train.jsonl hermes:vecdb/data/pairs_test.jsonl data/ \
    || { echo "training pairs are not ready on the server yet"; exit 1; }
fi
wc -l data/pairs_train.jsonl data/pairs_test.jsonl

# 2) train (stops itself after 3 hours and keeps what it has)
$PY -u train/finetune.py --pairs data/pairs_train.jsonl --out $OUT --hours 3

# 3) score on open-source repos the model never saw
[ -s train/results_pairs.json ] || $PY -u train/eval_pairs.py --pairs data/pairs_test.jsonl --models $BASE $OUT/final

# 4) score on the private index, numbers stay outside the repo
if [ -n "$1" ]; then
  $PY -u train/eval_index.py --name "$1" --models $BASE $OUT/final
fi
echo "ALL DONE"
