"""Code search from chat for the Hermes agent. "code: where is the login token refreshed" runs codeask
(~/vecdb) on this machine and replies with the best-matching files. The answer comes straight from the
index: the chat model never sees the question or the code.

  code: <question>             top 5 files
  code: <question> in <dir>/   only files under that folder
  code refresh                 re-index on the machine that holds the repo: runs the command in ~/.vecdb/refresh.cmd

Install: copy this folder to ~/.hermes/plugins/ask-code, `hermes plugins enable ask-code`, restart the gateway.
"""
import json, os, re, subprocess
from pathlib import Path

RUN = os.environ.get("CODEASK", str(Path.home() / "bin/codeask"))
CMD = Path(os.environ.get("VECDB_HOME", str(Path.home() / ".vecdb"))) / "refresh.cmd"   # one shell command, e.g. ssh laptop 'codeask --refresh ~/repo'
REFRESH = os.environ.get("CODEASK_REFRESH") or (CMD.read_text().strip() if CMD.exists() else "")
ASK = re.compile(r"\s*code(?:ask)?\s*[:\-]\s*(.+)", re.I | re.S)
ALONE = re.compile(r"\s*code(?:ask)?\s+(refresh|help)[\s.!?]*", re.I)
IN = re.compile(r"(.+?)\s+in\s+([\w./\-]+/)\s*$", re.S)
HELP = ("code: <question> finds where something is in the code\n"
        "code: <question> in SwiftUI/ looks only in that folder\n"
        "code refresh picks up the latest changes")


def run(cmd, wait, **kw):
    try: return subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=wait, **kw)
    except (OSError, subprocess.SubprocessError): return None


def refresh():
    if not REFRESH: return "Refresh isn't set up here."
    r = run(REFRESH, 1500, shell=True)
    if r is None or r.returncode: return "The refresh didn't finish. The computer with the code may be asleep."
    last = [ln for ln in r.stdout.strip().splitlines() if ln.strip()][-1:]
    return "Code index is up to date." + (f"\n{last[0][:200]}" if last else "")


def handle(raw="", **_):
    q = " ".join((raw or "").split())[:300]
    if q.lower().strip(" .!?") == "refresh": return refresh()
    if not q or q.lower().strip(" .!?") == "help": return HELP
    cmd = [RUN, q, "-k", "5", "--lines", "4", "--json"]
    if m := IN.fullmatch(q): cmd = [RUN, m[1], "--path", m[2], "-k", "5", "--lines", "4", "--json"]
    r = run(cmd, 120)
    try: hits = json.loads(r.stdout.strip().splitlines()[-1])["hits"]
    except (AttributeError, ValueError, IndexError, KeyError): return "Code search had a problem. Try again in a minute."
    if not hits: return "Nothing found. Try other words."
    out = []
    for n, h in enumerate(hits, 1):
        body = "\n".join(h["lines"]).replace("```", "'''")
        out.append(f"{n}. `{h['path']}` line {h['from']}\n```\n{body}\n```")
    return "\n".join(out)[:3900]


def inbound(event=None, **_):   # the slash command goes through Hermes's own check of who is asking
    text = getattr(event, "text", None) or ""
    if m := ALONE.fullmatch(text): return {"action": "rewrite", "text": f"/code {m[1].lower()}"}
    if m := ASK.fullmatch(text): return {"action": "rewrite", "text": f"/code {m[1].strip()}"}


def register(ctx):
    ctx.register_hook("pre_gateway_dispatch", inbound)
    ctx.register_command("code", handler=handle, description="Find where something is in the code", args_hint="<question>")
