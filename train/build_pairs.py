#!/usr/bin/env python3
"""Turn open-source git histories into training pairs: (commit message, code it changed).

A commit is a free, human-written label: the message says in plain English what
the change is about, and the diff shows which code that sentence refers to. That
is exactly the link a code-search model has to learn.

  build_pairs.py --work data/repos --out data            # clones, then writes
      data/pairs_train.jsonl   (training repos)
      data/pairs_test.jsonl    (repos the model never sees in training)
"""
import argparse
import json
import os
import random
import re
import subprocess

# Mobile and web app repos, to match the kind of code the search is used on.
TRAIN = ["duckduckgo/Android", "wikimedia/wikipedia-ios", "mozilla-mobile/firefox-ios",
         "thunderbird/thunderbird-android", "element-hq/element-x-android", "element-hq/element-x-ios",
         "calcom/cal.com", "immich-app/immich", "nextcloud/android", "bitwarden/android",
         "home-assistant/iOS"]
TEST = ["bitwarden/ios", "home-assistant/android", "firebase/firebase-tools"]  # one Swift, one Kotlin, one TypeScript

CODE_EXT = {".kt", ".kts", ".swift", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".py", ".java", ".md",
            ".sh", ".sql", ".yml", ".yaml", ".html", ".css", ".dart", ".go", ".rs"}
SKIP_PATH = re.compile(r"(^|/)(node_modules|Pods|build|dist|vendor|__snapshots__|generated|l10n|locales?|"
                       r"translations?|i18n|fastlane/metadata)/|\.lock$|package-lock\.json$|\.min\.js$|"
                       r"\.g\.dart$|\.pb\.|strings\.xml$|\.strings$|CHANGELOG", re.I)
SKIP_SUBJECT = re.compile(r"^(merge|revert|bump|release|version|update dependency|chore\(deps|"
                          r"translated using|translations?|l10n|localize|auto[- ]?update|update strings|"
                          r"\[?bot\]?|wip\b|fixup|squash)|dependabot|renovate|weblate|crowdin", re.I)
MAX_LINES, MAX_CHARS, CONTEXT = 40, 1200, 15


def clean_subject(s):
    s = re.sub(r"\(#\d+\)|#\d+|^\w+(\([^)]*\))?!?:\s*|^\[[^\]]*\]\s*|\b[A-Z]{2,}-\d+:?\s*", "", s).strip()
    return s


def pairs_from(repo_dir, name, depth):
    """Stream `git log -p` once and yield (query, passage, sha) for usable commits."""
    cmd = ["git", "-C", repo_dir, "log", "--no-merges", f"-n{depth}", "-p", f"--unified={CONTEXT}",
           "--no-color", "--no-renames", "--format=%x01%H%x02%an%x02%s"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, errors="replace")
    sha = subject = None
    files = []          # [path, [post-image lines of the first hunks], added line count]
    cur = None

    def flush():
        if not sha or not subject:
            return
        usable = [f for f in files if f[2] >= 2 and f[1]]
        if not 1 <= len(files) <= 5 or not usable:
            return
        for path, lines, _ in usable[:2]:
            body = "\n".join(lines[:MAX_LINES])[:MAX_CHARS]
            if len(body.strip()) >= 80:
                yield subject, f"{path}\n{body}", sha

    for line in proc.stdout:
        line = line.rstrip("\n")
        head = line[1:].split("\x02", 2) if line.startswith("\x01") else None
        if head and len(head) == 3 and re.fullmatch(r"[0-9a-f]{40}", head[0]):  # a real commit header
            yield from flush()
            sha, author, raw = head
            subject = clean_subject(raw)
            if (SKIP_SUBJECT.search(raw) or "[bot]" in author or len(subject.split()) < 4
                    or len(subject) > 200):
                subject = None
            files, cur = [], None
        elif line.startswith("diff --git "):
            cur = None
        elif line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else None
            ok = path and os.path.splitext(path)[1].lower() in CODE_EXT and not SKIP_PATH.search(path)
            cur = [path, [], 0] if ok else None
            files.append(cur if cur else [path, [], 0])
        elif cur is not None and line[:1] in "+ " and not line.startswith("+++"):
            if len(cur[1]) < MAX_LINES:
                cur[1].append(line[1:])
            cur[2] += line[0] == "+"
    yield from flush()
    proc.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="data/repos")
    ap.add_argument("--out", default="data")
    ap.add_argument("--depth", type=int, default=6000, help="commits of history to read per repo")
    ap.add_argument("--cap", type=int, default=12000, help="most pairs kept per repo")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    rng = random.Random(0)
    for split, repos in (("train", TRAIN), ("test", TEST)):
        out_path = os.path.join(a.out, f"pairs_{split}.jsonl")
        if os.path.exists(out_path):
            print(out_path, "already exists, skipping")
            continue
        rows = []
        for name in repos:
            d = os.path.join(a.work, name.replace("/", "__"))
            if not os.path.isdir(os.path.join(d, ".git")):
                subprocess.run(["rm", "-rf", d])
                r = subprocess.run(["git", "clone", "-q", "--single-branch", f"--depth={a.depth}",
                                    f"https://github.com/{name}.git", d])
                if r.returncode != 0:
                    print("clone failed, skipping", name, flush=True)
                    continue
            got = [{"q": q, "p": p, "repo": name, "sha": s} for q, p, s in pairs_from(d, name, a.depth)]
            rng.shuffle(got)
            rows += got[: a.cap]
            print(f"{name}: {len(got)} pairs ({min(len(got), a.cap)} kept)", flush=True)
        rng.shuffle(rows)
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp, out_path)
        print(f"wrote {len(rows)} pairs to {out_path}", flush=True)


if __name__ == "__main__":
    main()
