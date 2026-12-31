#!/usr/bin/env python3
"""Fine-tune a small embedding model for code search on (commit message, changed code) pairs.

Training idea (contrastive learning with in-batch negatives): put 32 pairs in a batch.
For each commit message, its own code chunk is the right answer and the other 31
chunks in the batch are wrong answers. The model is nudged so the message's vector
moves towards its own chunk and away from the others.

  finetune.py --pairs data/pairs_train.jsonl --out models/bge-small-code

Stops and restarts cleanly: it saves a checkpoint every --save-every steps and a
rerun continues from the last one (the optimiser's momentum is not saved, which
costs a few steps of warm-up after a restart and nothing else).
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge's own convention

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", default="data/pairs_train.jsonl")
ap.add_argument("--out", default="models/bge-small-code")
ap.add_argument("--base", default="BAAI/bge-small-en-v1.5")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--max-len", type=int, default=256)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--scale", type=float, default=20.0, help="1 / temperature for the similarity scores")
ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (0 = one pass over the data)")
ap.add_argument("--hours", type=float, default=0, help="stop early after this many hours and keep what was learnt")
ap.add_argument("--save-every", type=int, default=200)
ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = ap.parse_args()

final = os.path.join(a.out, "final")
if os.path.exists(os.path.join(final, "done.json")):
    print("already trained:", final)
    raise SystemExit(0)

rows = [json.loads(line) for line in open(a.pairs)]
random.Random(0).shuffle(rows)  # fixed order, so a restart sees the same batches
steps = len(rows) // a.batch
if a.max_steps:
    steps = min(steps, a.max_steps)

ckpt = os.path.join(a.out, "checkpoint")
state_path = os.path.join(a.out, "state.json")
start = 0
if os.path.exists(state_path):
    start = json.load(open(state_path))["step"]
    model = SentenceTransformer(ckpt, device=a.device)
    print(f"continuing from step {start}")
else:
    model = SentenceTransformer(a.base, device=a.device)
model.max_seq_length = a.max_len
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
warm = max(1, steps // 10)


def lr_at(step):  # linear warm-up for the first 10%, then linear decay to zero
    return step / warm if step < warm else max(0.0, (steps - step) / max(1, steps - warm))


def embed(texts):
    feats = model.tokenize(texts)
    feats = {k: (v.to(a.device) if hasattr(v, "to") else v) for k, v in feats.items()}
    return F.normalize(model(feats)["sentence_embedding"], dim=-1)


print(f"{len(rows)} pairs, {steps} steps of {a.batch}, device {a.device}", flush=True)
model.train()
t0, losses, deadline = time.time(), [], time.time() + a.hours * 3600 if a.hours else None
step = start
for step in range(start, steps):
    batch = rows[step * a.batch:(step + 1) * a.batch]
    for g in opt.param_groups:
        g["lr"] = a.lr * lr_at(step)
    q = embed([QUERY_PREFIX + r["q"] for r in batch])
    p = embed([r["p"] for r in batch])
    scores = q @ p.T * a.scale                       # every message against every chunk
    loss = F.cross_entropy(scores, torch.arange(len(batch), device=a.device))  # right answer = the diagonal
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    losses.append(loss.item())
    done = step + 1
    if done % 20 == 0:
        rate = (done - start) / (time.time() - t0)
        print(f"step {done}/{steps}  loss {sum(losses[-20:]) / 20:.3f}  {rate:.2f} steps/s  "
              f"about {(steps - done) / rate / 3600:.1f} h left", flush=True)
    out_of_time = deadline and time.time() > deadline
    if done % a.save_every == 0 or done == steps or out_of_time:
        model.save(ckpt + ".tmp")
        os.replace(ckpt, ckpt + ".old") if os.path.exists(ckpt) else None
        os.replace(ckpt + ".tmp", ckpt)
        os.system(f"rm -rf '{ckpt}.old'")
        json.dump({"step": done}, open(state_path, "w"))
    if out_of_time:
        print(f"time budget reached at step {done}; keeping the model as it is", flush=True)
        break

model.save(final)
json.dump({"steps_done": step + 1, "steps_planned": steps, "pairs": len(rows), "batch": a.batch,
           "max_len": a.max_len, "lr": a.lr, "base": a.base,
           "final_loss": sum(losses[-50:]) / max(1, len(losses[-50:])) if losses else None},
          open(os.path.join(final, "done.json"), "w"), indent=1)
print("saved", final)
